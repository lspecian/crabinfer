//! GPU prefix cache keyed on the LoRA adapter, observed over HTTP.
//!
//! The model field `"base:adapter"` selects a LoRA adapter. Two requests with the
//! same prompt but different adapters must not share prefix-cache blocks (their
//! KV differs once adapters are applied). The same adapter still reuses its
//! prefix. Runs on CPU with the tiny Llama fixture (block_size 16).

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::tiny_llama::write_tiny_llama;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

fn llama_state(dir: &std::path::Path) -> Arc<AppState> {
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
        ..ServerConfig::default()
    };
    build_state(&config).expect("build_state")
}

async fn send(state: &Arc<AppState>, req: Request<Body>) -> (StatusCode, String) {
    let app = routes::create_router(state.clone());
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn chat(state: &Arc<AppState>, model: &str, content: &str) {
    let body = json!({
        "model": model,
        "messages": [{ "role": "user", "content": content }],
        "temperature": 0,
        "max_tokens": 4
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let (status, text) = send(state, req).await;
    assert_eq!(status, StatusCode::OK, "body: {text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert!(v["choices"][0]["message"]["content"].is_string(), "no content: {v}");
}

async fn hit_tokens(state: &Arc<AppState>) -> f64 {
    let req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
    let (_, text) = send(state, req).await;
    let name = "crabinfer_prefix_cache_hit_tokens_total";
    text.lines()
        .find(|l| !l.starts_with('#') && l.split_whitespace().next() == Some(name))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("metric {name} missing:\n{text}"))
}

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lora_adapters_do_not_share_prefix_cache() {
    let dir = tempfile::tempdir().unwrap();
    let state = llama_state(dir.path());
    let prompt = filler(300);

    chat(&state, "tiny:adapter-x", &prompt).await;
    assert_eq!(hit_tokens(&state).await, 0.0);

    // Different adapter, same prompt: no reuse.
    chat(&state, "tiny:adapter-y", &prompt).await;
    assert_eq!(hit_tokens(&state).await, 0.0, "adapter y reused adapter x's prefix KV");

    // Base model (no adapter): no reuse of either adapter's blocks.
    chat(&state, "tiny", &prompt).await;
    assert_eq!(hit_tokens(&state).await, 0.0, "base model reused an adapter's prefix KV");

    // Same adapter again: reuses its own prefix.
    chat(&state, "tiny:adapter-x", &prompt).await;
    let hits = hit_tokens(&state).await;
    assert!(hits >= 256.0, "adapter x should reuse its own prefix, got {hits}");
}
