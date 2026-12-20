//! 12-06: `CRABINFER_MOE_EXECUTOR` override, end to end. Its OWN test
//! binary with exactly one test, so the process env var cannot leak into
//! any other test. Do not add a second test here.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::models::moe::MOE_EXECUTOR_ENV;
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::json;
use tower::ServiceExt;

async fn send(state: &Arc<AppState>, req: Request<Body>) -> (StatusCode, String) {
    let resp = routes::create_router(state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

fn metric(text: &str, name: &str) -> f64 {
    let prefix = format!("{name} ");
    text.lines()
        .find(|l| l.starts_with(&prefix))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("metric {name} missing:\n{text}"))
}

// covers: MOE-07
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn executor_env_override() {
    // Set before any model loads (single test in this binary).
    #[allow(unused_unsafe)]
    unsafe {
        std::env::set_var(MOE_EXECUTOR_ENV, "per_token");
    }
    let dir = tempfile::tempdir().unwrap();
    write_tiny_moe(dir.path()).unwrap();
    let state = build_state(&ServerConfig {
        model_path: dir.path().to_string_lossy().to_string(),
        serving: true,
        cpu: !cfg!(feature = "cuda"),
        dtype: "f32".to_string(),
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        ..ServerConfig::default()
    })
    .unwrap();

    let body = json!({"model": "x", "prompt": "hello world", "max_tokens": 3, "temperature": 0});
    let req = Request::builder()
        .method("POST")
        .uri("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let (status, text) = send(&state, req).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let (status, m) = send(&state, Request::builder().uri("/metrics").body(Body::empty()).unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    let calls = |l: &str| metric(&m, &format!("crabinfer_moe_executor_calls_total{{executor=\"{l}\"}}"));
    assert!(calls("per_token") > 0.0, "per_token not used:\n{m}");
    assert_eq!(calls("grouped"), 0.0);
    assert_eq!(calls("fused_half"), 0.0);
    assert!(metric(&m, "crabinfer_moe_steps_total") > 0.0);
}
