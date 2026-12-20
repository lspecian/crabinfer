//! HTTP-level tests for POST /v1/messages with Claude Code shaped requests
//! (array `system`, tool blocks) and billing-header normalization.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

const FIXTURE: &str = include_str!("fixtures/claude_code_request.redacted.json");

fn state_with(dir: &std::path::Path, normalize: bool) -> Arc<AppState> {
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
        ..ServerConfig::default()
    };
    build_state(&config).expect("build_state")
}

fn fixture_body(stream: bool) -> Value {
    let mut v: Value = serde_json::from_str(FIXTURE).unwrap();
    v["max_tokens"] = json!(4);
    v["temperature"] = json!(0);
    v["stream"] = json!(stream);
    v
}

async fn post_raw(state: &Arc<AppState>, body: Value) -> (StatusCode, String) {
    let app = routes::create_router(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn normalized_total(state: &Arc<AppState>) -> f64 {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    text.lines()
        .find(|l| l.starts_with("crabinfer_prompt_normalized_total") && !l.starts_with('#'))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .expect("counter line missing")
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn messages_array_system_ok() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true);
    let (status, body) = post_raw(&state, fixture_body(false)).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["content"][0]["text"].is_string(), "no text: {body}");
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn messages_tool_blocks_ok() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true);
    let body = json!({
        "model": "x", "max_tokens": 4, "temperature": 0,
        "system": "be brief",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "list files"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                {"type": "tool_use", "id": "t1", "name": "ls", "input": {"path": "."}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"},
                {"type": "unknown_future_block", "x": 1}]}
        ]
    });
    let (status, body) = post_raw(&state, body).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn normalized_counter_on() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true);
    assert_eq!(normalized_total(&state).await, 0.0);
    for _ in 0..2 {
        let (status, body) = post_raw(&state, fixture_body(false)).await;
        assert_eq!(status, StatusCode::OK, "body: {body}");
    }
    assert_eq!(normalized_total(&state).await, 2.0);
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn normalized_counter_off() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), false);
    let (status, body) = post_raw(&state, fixture_body(false)).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(normalized_total(&state).await, 0.0);
}

// covers: PNORM-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_path_normalizes_too() {
    let dir = tempfile::tempdir().unwrap();
    let state = state_with(dir.path(), true);
    let (status, body) = post_raw(&state, fixture_body(true)).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert!(body.contains("message_start"), "not SSE: {body}");
    assert_eq!(normalized_total(&state).await, 1.0);
}
