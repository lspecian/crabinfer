//! HTTP-level end-to-end test: synthetic tiny-MoE fixture served in-process
//! through the real router. No network, no downloads, CPU only.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

fn fixture_state(dir: &std::path::Path) -> Arc<AppState> {
    write_tiny_moe(dir).expect("write fixture");
    let config = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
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

// covers: FOUND-03, MOE-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tiny_moe_chat_completion_and_metrics() {
    let dir = tempfile::tempdir().unwrap();
    let state = fixture_state(dir.path());

    let (status, body) = post_json(
        &state,
        "/v1/chat/completions",
        json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "temperature": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert!(
        body["choices"][0]["message"]["content"].is_string(),
        "no content: {body}"
    );
    let finish = body["choices"][0]["finish_reason"].as_str().unwrap_or("");
    assert!(
        finish == "length" || finish == "stop",
        "unexpected finish_reason {finish:?}: {body}"
    );
    let completion = body["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    assert!(completion >= 1, "completion_tokens = {completion}: {body}");

    let (status, text) = get_text(&state, "/metrics").await;
    assert_eq!(status, StatusCode::OK);
    let generated = metric(&text, "crabinfer_tokens_generated").expect("metric present");
    assert!(generated > 0.0, "tokens_generated = {generated}\n{text}");
}
