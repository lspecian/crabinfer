//! HTTP-level tests for the KV memory budget and graph-capture gating on the
//! synthetic tiny-MoE fixture. CPU only, no network.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

fn fixture_state(dir: &std::path::Path, workers: usize, enforce_eager: bool) -> Arc<AppState> {
    write_tiny_moe(dir).expect("write fixture");
    let config = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers,
        enforce_eager,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        ..ServerConfig::default()
    };
    build_state(&config).expect("build_state")
}

async fn post_json(state: &Arc<AppState>, path: &str, body: Value) -> (StatusCode, Value) {
    let app = routes::create_router(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn get_text(state: &Arc<AppState>, path: &str) -> (StatusCode, String) {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri(path).body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

fn metric(text: &str, name: &str) -> Option<f64> {
    text.lines()
        .find(|l| l.starts_with(name) && !l.starts_with('#'))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
}


// covers: FOUND-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kv_budget_shared_across_two_workers() {
    let dir = tempfile::tempdir().unwrap();
    let state = fixture_state(dir.path(), 2, true);
    let report = state.slot.as_ref().unwrap().current_for_test().expect("loaded").kv_budget.clone().expect("kv budget report");
    assert_eq!(report.workers, 2);

    let (status, body) = post_json(
        &state,
        "/v1/chat/completions",
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 2, "temperature": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let (_, text) = get_text(&state, "/metrics").await;
    let budget = metric(&text, "crabinfer_kv_budget_bytes").expect("budget gauge");
    let allocated = metric(&text, "crabinfer_kv_allocated_bytes").expect("allocated gauge");
    let blocks_total = metric(&text, "crabinfer_kv_cache_blocks_total").expect("blocks total");
    assert!(budget > 0.0);
    assert!(allocated <= budget, "allocated {allocated} > budget {budget}");
    assert_eq!(allocated, blocks_total * report.bytes_per_block as f64);
    assert_eq!(blocks_total as u64, 2 * report.blocks_per_worker);
}

// covers: FOUND-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn moe_fixture_runs_eager_without_enforce_flag() {
    let dir = tempfile::tempdir().unwrap();
    let state = fixture_state(dir.path(), 1, false);
    let (status, body) = post_json(
        &state,
        "/v1/chat/completions",
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 2, "temperature": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let (_, text) = get_text(&state, "/metrics").await;
    assert_eq!(metric(&text, "crabinfer_cuda_graphs_enabled"), Some(0.0), "{text}");
    assert_eq!(metric(&text, "crabinfer_cuda_graphs_captured"), Some(0.0));
}
