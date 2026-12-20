//! PNORM-01 acceptance: admission-time prefix cache reuse observed over HTTP.
//!
//! - Output equality: a greedy completion served with a prefix-cache hit is
//!   identical to the cold run and to a server with the prefix cache disabled
//!   (KV is genuinely reused, not only a counter moving).
//! - Claude Code replay: three `/v1/messages` requests whose billing-header
//!   line differs only in `cch=` make `crabinfer_prefix_cache_hit_tokens_total`
//!   rise on requests 2 and 3 when header normalization is on. With it off,
//!   only the bytes before the `cch` value can be shared.
//!
//! Runs on CPU with the tiny DeepSeek MoE fixture (character-level tokenizer,
//! block_size 16, max_position_embeddings 1024).

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::tiny_llama::write_tiny_llama;
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

const FIXTURE: &str = include_str!("fixtures/claude_code_request.redacted.json");

fn state_with(dir: &std::path::Path, normalize: bool, disable_prefix_cache: bool) -> Arc<AppState> {
    write_tiny_moe(dir).expect("write fixture");
    let config = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 1024,
        normalize_agent_headers: normalize,
        disable_prefix_cache,
        ..ServerConfig::default()
    };
    build_state(&config).expect("build_state")
}

/// Tiny Llama fixture (GQA, standard `PagedAttentionLayer` path).
fn llama_state(dir: &std::path::Path, disable_prefix_cache: bool) -> Arc<AppState> {
    write_tiny_llama(dir).expect("write llama fixture");
    let config = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 1024,
        disable_prefix_cache,
        ..ServerConfig::default()
    };
    build_state(&config).expect("build_state")
}

async fn post(state: &Arc<AppState>, uri: &str, body: &Value) -> (StatusCode, Value) {
    let app = routes::create_router(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let v = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    (status, v)
}

async fn metrics_text(state: &Arc<AppState>) -> String {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    String::from_utf8_lossy(&bytes).to_string()
}

async fn metric(state: &Arc<AppState>, name: &str) -> f64 {
    let text = metrics_text(state).await;
    text.lines()
        .find(|l| !l.starts_with('#') && l.split_whitespace().next() == Some(name))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("metric {name} missing from /metrics:\n{text}"))
}

/// Deterministic filler from the fixture tokenizer's alphabet.
fn filler(len: usize) -> String {
    let words = ["alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "rules"];
    let mut out = String::new();
    let mut i = 0;
    while out.len() < len {
        out.push_str(words[i % words.len()]);
        out.push(' ');
        i += 1;
    }
    out.truncate(len);
    out
}

// ─── Output equality ──────────────────────────────────────────────────────

fn chat_body() -> Value {
    json!({
        "model": "tiny",
        "messages": [{ "role": "user", "content": filler(300) }],
        "temperature": 0,
        "max_tokens": 8
    })
}

async fn chat_text(state: &Arc<AppState>) -> String {
    let (status, v) = post(state, "/v1/chat/completions", &chat_body()).await;
    assert_eq!(status, StatusCode::OK, "body: {v}");
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("no content: {v}"))
        .to_string()
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_output_equality() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true, false);

    let cold = chat_text(&state).await;
    assert_eq!(metric(&state, "crabinfer_prefix_cache_hit_tokens_total").await, 0.0);

    let warm = chat_text(&state).await;
    let hit_tokens = metric(&state, "crabinfer_prefix_cache_hit_tokens_total").await;
    assert!(hit_tokens >= 256.0, "second request should reuse the prompt prefix, got {hit_tokens}");
    assert_eq!(metric(&state, "crabinfer_prefix_cache_hits_total").await, 1.0);
    assert_eq!(metric(&state, "crabinfer_prefix_cache_misses_total").await, 1.0);

    let dir2 = tempfile::tempdir().unwrap();
    let no_cache = state_with(dir2.path(), true, true);
    let reference = chat_text(&no_cache).await;
    let _ = chat_text(&no_cache).await;
    assert_eq!(metric(&no_cache, "crabinfer_prefix_cache_hit_tokens_total").await, 0.0);

    assert!(!reference.is_empty(), "fixture produced an empty completion");
    assert_eq!(cold, reference, "cold run differs from the no-cache server");
    assert_eq!(warm, reference, "prefix-cache hit changed the greedy output");
}

/// Same check on the tiny Llama fixture: cold vs prefix-hit vs no-cache.
// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_output_equality_tiny_llama() {
    let dir = tempfile::tempdir().unwrap();
    let state = llama_state(dir.path(), false);
    let cold = chat_text(&state).await;
    let warm = chat_text(&state).await;
    let hit_tokens = metric(&state, "crabinfer_prefix_cache_hit_tokens_total").await;
    assert!(hit_tokens >= 256.0, "second request should reuse the prompt prefix, got {hit_tokens}");

    let dir2 = tempfile::tempdir().unwrap();
    let no_cache = llama_state(dir2.path(), true);
    let reference = chat_text(&no_cache).await;

    assert!(!reference.is_empty(), "fixture produced an empty completion");
    assert_eq!(cold, reference, "cold run differs from the no-cache server");
    assert_eq!(warm, reference, "prefix-cache hit changed the greedy output");
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metrics_expose_prefix_counters() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true, false);
    let text = metrics_text(&state).await;
    for name in [
        "crabinfer_prefix_cache_hits_total",
        "crabinfer_prefix_cache_misses_total",
        "crabinfer_prefix_cache_hit_tokens_total",
    ] {
        assert!(text.contains(&format!("# TYPE {name} counter")), "missing {name}:\n{text}");
    }
}

// ─── Claude Code replay ───────────────────────────────────────────────────

/// Billing header prefix shared by all three requests; only the `cch` value
/// after it differs.
const HEADER_PREFIX: &str = "x-anthropic-billing-header: cc_version=0.0.0.000; cc_entrypoint=cli; cch=";

/// Redacted Claude Code request with the billing line carrying `cch` and a
/// deterministic stable system block (>= 4 blocks of tokens).
fn replay_body(cch: &str) -> Value {
    let mut v: Value = serde_json::from_str(FIXTURE).unwrap();
    v["max_tokens"] = json!(4);
    v["temperature"] = json!(0);
    v["stream"] = json!(false);
    v["system"][0]["text"] = json!(format!("{HEADER_PREFIX}{cch};"));
    v["system"][2]["text"] = json!(filler(480));
    v
}

/// Send the three replay requests and return hit_tokens_total before and
/// after each one.
async fn replay(state: &Arc<AppState>) -> Vec<f64> {
    let mut totals = vec![metric(state, "crabinfer_prefix_cache_hit_tokens_total").await];
    for cch in ["11111", "22222", "33333"] {
        let (status, v) = post(state, "/v1/messages", &replay_body(cch)).await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        totals.push(metric(state, "crabinfer_prefix_cache_hit_tokens_total").await);
    }
    totals
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replay_with_normalization() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true, false);
    let t = replay(&state).await;
    eprintln!("hit_tokens_total with normalization: {t:?}");

    assert_eq!(t[1], t[0], "first request has nothing to reuse");
    assert!(t[2] > t[1], "request 2 must reuse the normalized prefix: {t:?}");
    assert!(t[3] > t[2], "request 3 must reuse the normalized prefix: {t:?}");
    // Whole stable system prompt (480 chars of filler) is reused.
    assert!(t[2] - t[1] >= 480.0, "expected most of the prompt reused: {t:?}");
    assert_eq!(metric(&state, "crabinfer_prompt_normalized_total").await, 3.0);
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replay_without_normalization() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), false, false);
    let t = replay(&state).await;
    eprintln!("hit_tokens_total without normalization: {t:?}");

    // The billing line sits at the start of the system prompt, so only the
    // template preamble plus the bytes before the differing `cch` value can
    // match. With the character-level fixture tokenizer that is at most a few
    // blocks; everything after it (the stable system prompt) is recomputed.
    let max_shared = (HEADER_PREFIX.len() + 64) as f64;
    let d2 = t[2] - t[1];
    let d3 = t[3] - t[2];
    assert!(d2 <= max_shared, "un-normalized request 2 reused past the header: {t:?}");
    assert!(d3 <= max_shared, "un-normalized request 3 reused past the header: {t:?}");
    assert_eq!(metric(&state, "crabinfer_prompt_normalized_total").await, 0.0);

    // Contrast with normalization on: the stable system prompt is reused there.
    let dir2 = tempfile::tempdir().unwrap();
    let on = state_with(dir2.path(), true, false);
    let t_on = replay(&on).await;
    assert!(
        t_on[2] - t_on[1] > d2 + 256.0,
        "normalization should add a large reuse: on={t_on:?} off={t:?}"
    );
}
