//! Shared HTTP test harness for the speculative-drafting e2e tests
//! (spec_e2e, spec_equivalence_e2e, spec_adaptive_e2e).
//!
//! Requests go through the real router in-process (`tower::ServiceExt::oneshot`),
//! with no network.
#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

/// POST a JSON body and parse the JSON response. A non-JSON body is returned
/// as `{"raw": text}`.
pub async fn post_json(state: &Arc<AppState>, path: &str, body: Value) -> (StatusCode, Value) {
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
    let text = String::from_utf8_lossy(&bytes).to_string();
    let v = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    (status, v)
}

/// GET a path and return the body as text.
pub async fn get_text(state: &Arc<AppState>, path: &str) -> (StatusCode, String) {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri(path).body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

/// Value of the sample whose `name{labels}` part equals `series` exactly
/// (e.g. `crabinfer_spec_draft_tokens_accepted_total{source="model"}` or an
/// unlabelled `crabinfer_spec_verify_steps_total`). Panics when missing.
pub fn metric(text: &str, series: &str) -> f64 {
    try_metric(text, series).unwrap_or_else(|| panic!("metric {series} missing from /metrics:\n{text}"))
}

/// Like [`metric`] but returns `None` when the series is absent.
pub fn try_metric(text: &str, series: &str) -> Option<f64> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .find_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            (k == series).then(|| v.parse().ok()).flatten()
        })
}

/// Sum of every sample of metric `name` across all label sets.
pub fn metric_sum(text: &str, name: &str) -> f64 {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            let base = k.split('{').next()?;
            (base == name).then(|| v.parse::<f64>().ok()).flatten()
        })
        .sum()
}

/// Base serving config for spec tests: CPU, eager, 1 worker, block_size 16,
/// max_num_seqs 4, max_num_batched_tokens 256. `f` customizes it.
pub fn spec_config(dir: &Path, f: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    // CRABINFER_TEST_DEVICE=cuda (15-06): same suites on the GPU, CUDA
    // graphs on, CRABINFER_TEST_DTYPE (default f32) as the serving dtype.
    let gpu = std::env::var("CRABINFER_TEST_DEVICE").is_ok_and(|v| v == "cuda");
    let mut cfg = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: !gpu,
        workers: 1,
        enforce_eager: !gpu,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        ..ServerConfig::default()
    };
    if gpu {
        // KV cache dtype "auto" follows the serving dtype.
        cfg.dtype = std::env::var("CRABINFER_TEST_DTYPE").unwrap_or_else(|_| "f32".into());
    }
    f(&mut cfg);
    cfg
}

/// Build an in-process server state for the model at `dir` (fixture already
/// written) with the spec test defaults, customized by `f`. Panics on error.
pub fn spec_state(dir: &Path, f: impl FnOnce(&mut ServerConfig)) -> Arc<AppState> {
    try_spec_state(dir, f).unwrap_or_else(|e| panic!("build_state: {e}"))
}

/// Like [`spec_state`] but returns the build error as a string.
pub fn try_spec_state(dir: &Path, f: impl FnOnce(&mut ServerConfig)) -> Result<Arc<AppState>, String> {
    let cfg = spec_config(dir, f);
    build_state(&cfg).map_err(|e| e.to_string())
}

/// Greedy `/v1/completions` call; returns the completion text.
pub async fn complete_greedy(state: &Arc<AppState>, prompt: &str, max_tokens: u32) -> String {
    let (status, body) = post_json(
        state,
        "/v1/completions",
        json!({ "model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    body["choices"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("no completion text: {body}"))
        .to_string()
}

// ── ops lifecycle helpers (17-11) ──

/// POST a streaming chat request and read its first SSE data frame. Returns
/// the status and the still-open body: holding the body holds the request's
/// engine lease; dropping it ends the request.
pub async fn start_held_stream(state: &Arc<AppState>, body: Value) -> (StatusCode, Body) {
    use axum::body::HttpBody;
    let app = routes::create_router(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let mut body = resp.into_body();
    loop {
        let frame = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx))
            .await
            .expect("stream ended before the first data frame")
            .expect("body error");
        if frame.data_ref().is_some_and(|d| !d.is_empty()) {
            break;
        }
    }
    (status, body)
}

/// POST to an admin path (`/load`, `/unload?wait=..`) with an optional
/// Origin and Content-Type (no body). Returns the status and JSON body.
pub async fn post_admin(
    state: &Arc<AppState>,
    path: &str,
    origin: Option<&str>,
    content_type: Option<&str>,
) -> (StatusCode, Value) {
    let app = routes::create_router(state.clone());
    let mut b = Request::builder().method("POST").uri(path);
    if let Some(o) = origin {
        b = b.header("origin", o);
    }
    if let Some(c) = content_type {
        b = b.header("content-type", c);
    }
    let resp = app.oneshot(b.body(Body::from("{}")).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let v = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    (status, v)
}

/// GET a path and parse JSON.
pub async fn get_json(state: &Arc<AppState>, path: &str) -> (StatusCode, Value) {
    let (s, t) = get_text(state, path).await;
    (s, serde_json::from_str(&t).unwrap_or_else(|_| json!({ "raw": t })))
}
