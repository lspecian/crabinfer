//! HTTP end-to-end: each Phase 12 MoE architecture fixture (Qwen2-MoE,
//! Qwen3-MoE, OLMoE) is served through `build_state()` + the real router, and
//! `/v1/completions` greedy must return exactly the HF golden continuation
//! (text equal to the golden ids decoded the server's way, same token count).
//!
//! `/v1/completions` encodes the raw prompt with no template and no BOS
//! (`engine.encode` -> `add_special_tokens = false`), which is the golden
//! protocol, so no raw-prompt workaround is needed.
//!
//! The continuation margins are tiny (down to 0.01 logits), so the serving
//! dtype is pinned to F32: exact on CPU, and CUDA F32 matches HF to ~1e-6
//! (see `qwen_moe::tests::cuda_golden_qwen_moe_f32`). With `--features cuda`
//! the fixtures are served on the GPU.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::testing::golden::{check_fixture_hash, golden_fixtures, load_golden, Golden};
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

/// Fixture EOS id (`eos_token_id` in the writers' config.json).
const FIXTURE_EOS: u32 = 0;

fn server_config(dir: &std::path::Path) -> ServerConfig {
    ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: !cfg!(feature = "cuda"),
        dtype: "f32".to_string(),
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        ..ServerConfig::default()
    }
}

fn write_fixture(name: &str, dir: &std::path::Path) -> Golden {
    let g = load_golden(name);
    let (_, f) = golden_fixtures().into_iter().find(|(n, _)| *n == name).expect("fixture");
    f.write(dir).expect("write fixture");
    check_fixture_hash(dir, &g);
    g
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
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

async fn get_text(state: &Arc<AppState>, path: &str) -> String {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri(path).body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    String::from_utf8_lossy(&bytes).to_string()
}

fn metric(text: &str, name: &str) -> f64 {
    text.lines()
        .find(|l| l.starts_with(name) && !l.starts_with('#'))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("metric {name} missing:\n{text}"))
}

async fn serves_golden(name: &str) {
    let dir = tempfile::tempdir().unwrap();
    let g = write_fixture(name, dir.path());
    let state = build_state(&server_config(dir.path())).expect("build_state");
    let before = metric(&get_text(&state, "/metrics").await, "crabinfer_requests_total");

    let cont = &g.input_ids[g.num_prompt..];
    let (want_ids, want_finish) = match cont.iter().position(|&t| t == FIXTURE_EOS) {
        Some(j) => (&cont[..j], "stop"),
        None => (cont, "length"),
    };

    let (status, body) = post_json(
        &state,
        "/v1/completions",
        json!({"model": "x", "prompt": g.prompt_text, "max_tokens": cont.len(), "temperature": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{name}: {body}");
    assert_eq!(body["usage"]["prompt_tokens"].as_u64(), Some(g.num_prompt as u64), "{name}: no BOS/template: {body}");
    assert_eq!(body["choices"][0]["finish_reason"].as_str(), Some(want_finish), "{name}: {body}");
    let text = body["choices"][0]["text"].as_str().expect("text");

    // The fixture vocab has special/PAD ids that do not round-trip through
    // text, so compare against the golden ids decoded exactly the way the
    // server decodes (`skip_special_tokens = true`), plus the token count.
    let tok = tokenizers::Tokenizer::from_file(dir.path().join("tokenizer.json")).unwrap();
    let want_text = tok.decode(want_ids, true).unwrap();
    assert_eq!(text, want_text, "{name}: HTTP greedy text != HF golden continuation {want_ids:?}");
    assert_eq!(
        body["usage"]["completion_tokens"].as_u64(),
        Some(want_ids.len() as u64 + u64::from(want_finish == "stop")),
        "{name}: {body}"
    );

    let after = metric(&get_text(&state, "/metrics").await, "crabinfer_requests_total");
    assert!(after > before, "{name}: crabinfer_requests_total {before} -> {after}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen2_moe_serves_golden() {
    serves_golden("qwen2_moe").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen3_moe_serves_golden() {
    serves_golden("qwen3_moe").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn olmoe_serves_golden() {
    serves_golden("olmoe").await;
}

#[test]
fn qwen3_next_rejected_at_startup() {
    let dir = tempfile::tempdir().unwrap();
    write_fixture("qwen3_moe", dir.path());
    let cfg_path = dir.path().join("config.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["model_type"] = json!("qwen3_next");
    cfg["architectures"] = json!(["Qwen3NextForCausalLM"]);
    std::fs::write(&cfg_path, cfg.to_string()).unwrap();
    let err = match build_state(&server_config(dir.path())) {
        Ok(_) => panic!("qwen3_next must be rejected"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("unsupported"), "{err}");
}
