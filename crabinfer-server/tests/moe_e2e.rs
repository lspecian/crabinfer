//! 12-06 HTTP e2e (MOE-06, MOE-07) on the tiny DeepSeek fixtures, served
//! in-process through the real router (`build_state` + oneshot).
//!
//! - MOE-06: a prompt containing the poisoned trigger (`#`, routed to the
//!   +inf expert 7) fails loudly, is counted in
//!   `crabinfer_moe_nonfinite_total`, and never reaches the prefix cache.
//! - MOE-07: `/metrics` exposes distinct experts per step and per-executor
//!   call counts.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::tiny_moe::{
    ds_poisoned_params, write_tiny_moe, write_tiny_moe_with, N_ROUTED, TOP_K,
};
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

/// 40 chars (2 full KV blocks of 16 + 8), no '#'.
const CLEAN: &str = "the quick brown fox jumps over a lazy do";
/// 40 chars, trigger first.
const POISONED: &str = "#he quick brown fox jumps over a lazy do";

fn config(dir: &std::path::Path, workers: usize) -> ServerConfig {
    ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: !cfg!(feature = "cuda"),
        dtype: "f32".to_string(),
        workers,
        enforce_eager: true,
        // Four tests build engines concurrently in this binary; keep each
        // KV budget small so they fit side by side on one GPU.
        gpu_memory_utilization: 0.1,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        ..ServerConfig::default()
    }
}

fn state_for(dir: &std::path::Path, poisoned: bool, workers: usize) -> Arc<AppState> {
    if poisoned {
        write_tiny_moe_with(dir, &ds_poisoned_params()).expect("write poisoned fixture");
    } else {
        write_tiny_moe(dir).expect("write fixture");
    }
    build_state(&config(dir, workers)).expect("build_state")
}

async fn complete(state: &Arc<AppState>, prompt: &str, max_tokens: usize) -> (StatusCode, Value) {
    let app = routes::create_router(state.clone());
    let body = json!({"model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0});
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

async fn metrics(state: &Arc<AppState>) -> String {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    String::from_utf8_lossy(&bytes).to_string()
}

/// Value of the sample line `name value` (name may carry `{labels}`).
fn metric(text: &str, name: &str) -> f64 {
    let prefix = format!("{name} ");
    text.lines()
        .find(|l| l.starts_with(&prefix))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("metric {name} missing:\n{text}"))
}

fn executor_calls(text: &str, label: &str) -> f64 {
    metric(text, &format!("crabinfer_moe_executor_calls_total{{executor=\"{label}\"}}"))
}

const LABELS: [&str; 5] = ["per_token", "grouped", "fused_half", "indexed_w4a16", "offloaded"];

/// A failed request: non-200, or a 200 whose finish_reason is "error"
/// (the existing forward-failure contract returns 500).
fn is_error(status: StatusCode, body: &Value) -> bool {
    status != StatusCode::OK || body["choices"][0]["finish_reason"] == "error"
}

fn assert_clean_ok(status: StatusCode, body: &Value, max_tokens: u64) {
    assert_eq!(status, StatusCode::OK, "clean request failed: {body}");
    let n = body["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    assert!(n >= 1 && n <= max_tokens, "clean completion_tokens {n}: {body}");
    assert!(body["choices"][0]["text"].is_string(), "no text: {body}");
}

// covers: MOE-07
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distinct_experts_metric() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_for(dir.path(), false, 1);
    let t = CLEAN.chars().count();

    // (a) max_tokens 1: the last MoE step is the 40-token prefill.
    let (status, body) = complete(&state, CLEAN, 1).await;
    assert_clean_ok(status, &body, 1);
    let m = metrics(&state).await;
    let per_step = metric(&m, "crabinfer_moe_distinct_experts_per_step");
    let max = metric(&m, "crabinfer_moe_distinct_experts_max");
    let bound = N_ROUTED.min(t * TOP_K) as f64;
    assert!(per_step > TOP_K as f64 && per_step <= bound, "prefill distinct/step {per_step}\n{m}");
    assert!(max > TOP_K as f64 && max <= N_ROUTED as f64, "prefill distinct max {max}");
    assert_eq!(metric(&m, "crabinfer_moe_steps_total"), 1.0);

    // (b) max_tokens 4: the last step is a decode (T = 1), so exactly k.
    let (status, body) = complete(&state, CLEAN, 4).await;
    assert_clean_ok(status, &body, 4);
    let m = metrics(&state).await;
    let completion = body["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(metric(&m, "crabinfer_moe_distinct_experts_per_step"), TOP_K as f64);
    assert_eq!(metric(&m, "crabinfer_moe_distinct_experts_max"), TOP_K as f64);
    let steps = metric(&m, "crabinfer_moe_steps_total");
    assert!(steps >= 5.0, "steps_total {steps}");
    assert_eq!(steps, (1 + 1 + (completion - 1)) as f64, "one MoE step per engine step");
    assert_eq!(executor_calls(&m, "per_token"), 0.0);
    assert_eq!(metric(&m, "crabinfer_moe_nonfinite_total"), 0.0);

    // Executor assertions branch on the kind /metrics reports.
    let grouped = executor_calls(&m, "grouped");
    let fused = executor_calls(&m, "fused_half");
    let syncs = metric(&m, "crabinfer_moe_host_syncs_total");
    let total: f64 = LABELS.iter().map(|l| executor_calls(&m, l)).sum();
    if grouped > 0.0 {
        assert_eq!(grouped, total, "one executor per model");
        assert_eq!(syncs, grouped, "Grouped: one host sync per MoE layer call (single chunk)");
    } else {
        assert!(fused > 0.0, "no executor ran:\n{m}");
        assert_eq!(syncs, 0.0, "FusedHalf must not host-sync");
    }
    // Per-step layer calls are constant: total / steps = MoE layers.
    assert_eq!(total % steps, 0.0, "calls {total} not a multiple of steps {steps}");
}

// covers: MOE-06
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nonfinite_not_cached() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_for(dir.path(), true, 1);

    let (status, body) = complete(&state, POISONED, 4).await;
    assert!(is_error(status, &body), "poisoned request did not fail: {status} {body}");
    let m = metrics(&state).await;
    assert_eq!(metric(&m, "crabinfer_moe_nonfinite_total"), 1.0);
    let hits0 = metric(&m, "crabinfer_prefix_cache_hit_tokens_total");

    // Replay: still an error, and nothing of it was cached.
    let (status, body) = complete(&state, POISONED, 4).await;
    assert!(is_error(status, &body), "poisoned replay did not fail: {status} {body}");
    let m = metrics(&state).await;
    assert_eq!(metric(&m, "crabinfer_moe_nonfinite_total"), 2.0);
    assert_eq!(metric(&m, "crabinfer_prefix_cache_hit_tokens_total"), hits0, "poisoned blocks were cached");

    // The counter works in this setup: a clean prompt twice hits.
    let (status, body) = complete(&state, CLEAN, 4).await;
    assert_clean_ok(status, &body, 4);
    let hits1 = metric(&metrics(&state).await, "crabinfer_prefix_cache_hit_tokens_total");
    let (status, body2) = complete(&state, CLEAN, 4).await;
    assert_clean_ok(status, &body2, 4);
    assert_eq!(body["choices"][0]["text"], body2["choices"][0]["text"]);
    let m = metrics(&state).await;
    let hits2 = metric(&m, "crabinfer_prefix_cache_hit_tokens_total");
    assert!(hits2 >= hits1 + 32.0, "clean replay did not hit: {hits1} -> {hits2}");
    assert_eq!(metric(&m, "crabinfer_moe_nonfinite_total"), 2.0);
}

// covers: MOE-06
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_batch_clean_survives() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_for(dir.path(), true, 1);
    let (s1, s2) = (state.clone(), state.clone());
    let poisoned = tokio::spawn(async move { complete(&s1, POISONED, 4).await });
    let clean = tokio::spawn(async move { complete(&s2, CLEAN, 4).await });
    let (ps, pb) = poisoned.await.unwrap();
    let (cs, cb) = clean.await.unwrap();
    assert!(is_error(ps, &pb), "poisoned request did not fail: {ps} {pb}");
    assert_clean_ok(cs, &cb, 4);
    assert_eq!(cb["usage"]["completion_tokens"].as_u64(), Some(4), "{cb}");
    assert_eq!(metric(&metrics(&state).await, "crabinfer_moe_nonfinite_total"), 1.0);
}

// covers: MOE-07
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_workers_isolated_stats() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_for(dir.path(), true, 2);
    let lease = state.slot.as_ref().unwrap().current_for_test().expect("loaded");
    let pool = &lease.pool;
    assert_eq!(pool.num_workers(), 2);

    // Round-robin routing: each concurrent pair lands on both workers.
    let pairs = 2;
    for _ in 0..pairs {
        let (s1, s2) = (state.clone(), state.clone());
        let poisoned = tokio::spawn(async move { complete(&s1, POISONED, 3).await });
        let clean = tokio::spawn(async move { complete(&s2, CLEAN, 3).await });
        let (ps, pb) = poisoned.await.unwrap();
        let (cs, cb) = clean.await.unwrap();
        assert!(is_error(ps, &pb), "poisoned request did not fail: {ps} {pb}");
        assert_clean_ok(cs, &cb, 3);
    }

    let m = metrics(&state).await;
    let per_worker = pool.worker_moe_metrics();
    assert_eq!(per_worker.len(), 2);
    assert!(per_worker.iter().all(|w| w.steps_total > 0), "a worker served nothing: {per_worker:?}");
    // No double counting: exactly one per poisoned request.
    assert_eq!(metric(&m, "crabinfer_moe_nonfinite_total"), pairs as f64);
    let sum = |f: fn(&crabinfer_core::serving::engine_loop::MoeMetricsSnapshot) -> u64| {
        per_worker.iter().map(f).sum::<u64>() as f64
    };
    assert_eq!(sum(|w| w.nonfinite_total), pairs as f64);
    assert_eq!(metric(&m, "crabinfer_moe_steps_total"), sum(|w| w.steps_total));
    assert_eq!(metric(&m, "crabinfer_moe_host_syncs_total"), sum(|w| w.host_syncs_total));
    for (i, label) in LABELS.iter().enumerate() {
        let per: f64 = per_worker.iter().map(|w| w.executor_calls[i]).sum::<u64>() as f64;
        assert_eq!(executor_calls(&m, label), per, "executor {label}");
    }
    // Gauges: the max over workers.
    let gmax = per_worker.iter().map(|w| w.distinct_experts_max).max().unwrap() as f64;
    assert_eq!(metric(&m, "crabinfer_moe_distinct_experts_max"), gmax);
    let gmilli = per_worker.iter().map(|w| w.distinct_experts_milli).max().unwrap() as f64 / 1000.0;
    assert_eq!(metric(&m, "crabinfer_moe_distinct_experts_per_step"), gmilli);
}
