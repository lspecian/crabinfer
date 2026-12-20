//! HTTP end-to-end: each Phase 12 MoE architecture fixture (Qwen2-MoE,
//! Qwen3-MoE, OLMoE, DeepSeek V2 group-limited / V2 YaRN / V3, GPTQ and AWQ
//! Qwen3-MoE) is served through `build_state()` + the real router, and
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

async fn serves_golden(name: &str) -> Arc<AppState> {
    let dir = tempfile::tempdir().unwrap();
    let g = write_fixture(name, dir.path());
    serves_golden_in(name, dir.path(), &g).await
}

/// Serve `dir` and require the golden continuation of `g` over HTTP. Returns
/// the state for further /metrics checks.
async fn serves_golden_in(name: &str, dir: &std::path::Path, g: &Golden) -> Arc<AppState> {
    let state = build_state(&server_config(dir)).expect("build_state");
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
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let want_text = tok.decode(want_ids, true).unwrap();
    assert_eq!(text, want_text, "{name}: HTTP greedy text != HF golden continuation {want_ids:?}");
    assert_eq!(
        body["usage"]["completion_tokens"].as_u64(),
        Some(want_ids.len() as u64 + u64::from(want_finish == "stop")),
        "{name}: {body}"
    );

    let after = metric(&get_text(&state, "/metrics").await, "crabinfer_requests_total");
    assert!(after > before, "{name}: crabinfer_requests_total {before} -> {after}");
    state
}

fn executor_calls(text: &str, label: &str) -> f64 {
    metric(text, &format!("crabinfer_moe_executor_calls_total{{executor=\"{label}\"}}"))
}

/// GPTQ Qwen3-MoE (the Phase 14 quantization shape: sym, g128, desc_act false,
/// v1 zeros) serves the dense twin's golden continuation. On CUDA every MoE
/// layer runs the IndexedW4A16 executor with zero host syncs.
// covers: MOE-05, MOE-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen3_moe_gptq_serves_golden() {
    use crabinfer_core::serving::testing::tiny_qwen_moe::{qwen3_moe_gptq_params, write_tiny_qwen_moe};
    let dir = tempfile::tempdir().unwrap();
    write_tiny_qwen_moe(dir.path(), &qwen3_moe_gptq_params()).unwrap();
    let g = load_golden("qwen3_moe_gptq_dense_twin");
    let state = serves_golden_in("qwen3_moe_gptq", dir.path(), &g).await;
    let m = get_text(&state, "/metrics").await;
    let (w4, grouped) = (executor_calls(&m, "indexed_w4a16"), executor_calls(&m, "grouped"));
    let syncs = metric(&m, "crabinfer_moe_host_syncs_total");
    eprintln!("qwen3_moe_gptq: executor calls indexed_w4a16={w4} grouped={grouped}, host_syncs={syncs}");
    if cfg!(feature = "cuda") {
        assert!(w4 > 0.0, "indexed_w4a16 must run on CUDA:\n{m}");
        assert_eq!(grouped, 0.0, "{m}");
        assert_eq!(syncs, 0.0, "IndexedW4A16 does no host syncs:\n{m}");
    } else {
        assert!(grouped > 0.0 && w4 == 0.0, "{m}");
    }
}

/// Same 40-char prompt, max_tokens 1 (the measured step is a prefill, where
/// distinct experts can exceed k): the skewed router touches fewer distinct
/// experts per MoE layer than an unskewed fixture with the same top_k 2.
// covers: MOE-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen3_moe_skew_visible() {
    use crabinfer_core::serving::testing::tiny_qwen_moe::{
        qwen3_moe_params, qwen3_moe_skewed_params, write_tiny_qwen_moe, QwenMoeParams,
    };
    const PROMPT: &str = "the capital is the capital of the city a";
    assert_eq!(PROMPT.len(), 40);
    let mut distinct = Vec::new();
    for p in [QwenMoeParams { top_k: 2, ..qwen3_moe_params() }, qwen3_moe_skewed_params()] {
        assert_eq!(p.top_k, 2);
        let dir = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe(dir.path(), &p).unwrap();
        let state = build_state(&server_config(dir.path())).expect("build_state");
        let (status, body) = post_json(
            &state,
            "/v1/completions",
            json!({"model": "x", "prompt": PROMPT, "max_tokens": 1, "temperature": 0}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = get_text(&state, "/metrics").await;
        assert_eq!(metric(&m, "crabinfer_moe_steps_total"), 1.0, "one prefill step:\n{m}");
        distinct.push(metric(&m, "crabinfer_moe_distinct_experts_per_step"));
    }
    eprintln!("distinct experts per step: unskewed {} skewed {}", distinct[0], distinct[1]);
    assert!(distinct[1] < distinct[0], "skewed {} must be < unskewed {}", distinct[1], distinct[0]);
}

/// AutoAWQ (GEMM, zero_point) Qwen3-MoE: the same symmetric quantization as
/// the GPTQ fixture, stored in the AutoAWQ layout (`[K, N/8]`, AutoAWQ nibble
/// order, true zeros, `quant_method: awq`), so it must serve the same dense
/// twin golden. IndexedW4A16 rejects AWQ by design, so every MoE layer runs
/// Grouped on CPU and CUDA alike.
// covers: MOE-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen3_moe_awq_serves_golden() {
    use crabinfer_core::serving::testing::tiny_qwen_moe::{qwen3_moe_gptq_params, write_tiny_qwen_moe_awq};
    let dir = tempfile::tempdir().unwrap();
    write_tiny_qwen_moe_awq(dir.path(), &qwen3_moe_gptq_params()).unwrap();
    let g = load_golden("qwen3_moe_gptq_dense_twin");
    let state = serves_golden_in("qwen3_moe_awq", dir.path(), &g).await;
    let m = get_text(&state, "/metrics").await;
    let grouped = executor_calls(&m, "grouped");
    let (w4, fused) = (executor_calls(&m, "indexed_w4a16"), executor_calls(&m, "fused_half"));
    let per_token = executor_calls(&m, "per_token");
    let steps = metric(&m, "crabinfer_moe_steps_total");
    eprintln!(
        "qwen3_moe_awq: executor calls grouped={grouped} indexed_w4a16={w4} fused_half={fused} \
         per_token={per_token}; moe_steps={steps}"
    );
    assert!(grouped > 0.0, "AWQ MoE must run Grouped:\n{m}");
    assert_eq!(w4 + fused + per_token, 0.0, "AWQ MoE is Grouped-only:\n{m}");
    assert!(steps > 0.0, "{m}");
}

/// The DeepSeek routing variants served over HTTP: the golden matches and the
/// MoE step and executor counters move.
async fn deepseek_serves_golden(name: &str) {
    let state = serves_golden(name).await;
    let m = get_text(&state, "/metrics").await;
    let steps = metric(&m, "crabinfer_moe_steps_total");
    let calls: f64 =
        ["grouped", "fused_half", "indexed_w4a16", "per_token"].iter().map(|l| executor_calls(&m, l)).sum();
    eprintln!("{name}: moe_steps={steps} executor_calls={calls}");
    assert!(steps > 0.0, "{name}: crabinfer_moe_steps_total must move:\n{m}");
    assert!(calls > 0.0, "{name}: crabinfer_moe_executor_calls_total must move:\n{m}");
}

/// DeepSeek V3: sigmoid scores + e_score_correction_bias, noaux_tc group
/// selection, norm_topk_prob and routed_scaling_factor 2.5.
// covers: MOE-02, MOE-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ds_v3_serves_golden() {
    deepseek_serves_golden("ds_v3").await;
}

/// DeepSeek V2 group_limited_greedy routing with routed_scaling_factor 2.0.
// covers: MOE-02, MOE-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ds_v2_group_serves_golden() {
    deepseek_serves_golden("ds_v2_group").await;
}

/// DeepSeek V2 softmax greedy with YaRN rope (scale 1.0).
// covers: MOE-02, MOE-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ds_v2_yarn_serves_golden() {
    deepseek_serves_golden("ds_v2_yarn").await;
}

// covers: MOE-03, MOE-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen2_moe_serves_golden() {
    serves_golden("qwen2_moe").await;
}

// covers: MOE-03, MOE-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen3_moe_serves_golden() {
    serves_golden("qwen3_moe").await;
}

// covers: MOE-04, MOE-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn olmoe_serves_golden() {
    serves_golden("olmoe").await;
}

// covers: MOE-03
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
