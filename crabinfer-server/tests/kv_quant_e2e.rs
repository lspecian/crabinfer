//! HTTP-level tests for KV cache quantization (`--kv`) through the real
//! server state and router: startup refusals, the pinned KV byte budget
//! (`--kv-cache-memory-bytes`) and the KV mode / bytes-per-block gauges.
//! CPU only, no network. int8 serving (13-06); k8v4 serving (13-09, head-64 fixture).

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::gpu_memory::MemoryBudget;
use crabinfer_core::serving::models::ModelConfig;
use crabinfer_core::serving::quantization::{KVCacheDType, KvCacheSpec};
use crabinfer_core::serving::testing::tiny_llama::{self, write_tiny_llama};
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, config, kv_blocks_for, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

// ── helpers ──

fn base_config(dir: &std::path::Path, kv: &str, kv_bytes: Option<u64>) -> ServerConfig {
    ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        kv_cache_dtype: kv.to_string(),
        kv_cache_memory_bytes: kv_bytes,
        ..ServerConfig::default()
    }
}

/// Tiny dense Llama (2 layers, 4q/2kv heads, head 16) served with `kv`.
fn dense_state(dir: &std::path::Path, kv: &str, kv_bytes: Option<u64>) -> Result<Arc<AppState>, String> {
    write_tiny_llama(dir).map_err(|e| e.to_string())?;
    build_state(&base_config(dir, kv, kv_bytes)).map_err(|e| e.to_string())
}

/// Tiny DeepSeek-V2 MLA MoE served with `kv`.
fn mla_state(dir: &std::path::Path, kv: &str) -> Result<Arc<AppState>, String> {
    write_tiny_moe(dir).map_err(|e| e.to_string())?;
    build_state(&base_config(dir, kv, None)).map_err(|e| e.to_string())
}

fn tiny_llama_config() -> ModelConfig {
    ModelConfig {
        hidden_size: tiny_llama::HIDDEN,
        intermediate_size: tiny_llama::INTER,
        num_heads: tiny_llama::NUM_HEADS,
        num_kv_heads: tiny_llama::NUM_KV_HEADS,
        num_layers: tiny_llama::NUM_LAYERS,
        head_size: tiny_llama::HEAD_SIZE,
        vocab_size: tiny_llama::VOCAB,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_dim: tiny_llama::HEAD_SIZE,
        max_seq_len: tiny_llama::MAX_POS,
    }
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
        .find(|l| !l.starts_with('#') && l.split_whitespace().next() == Some(name))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
}

fn expect_err(r: Result<Arc<AppState>, String>) -> String {
    match r {
        Ok(_) => panic!("build_state unexpectedly succeeded"),
        Err(e) => e,
    }
}

// ── refusals ──

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refuses_fp8() {
    let dir = tempfile::tempdir().unwrap();
    let err = expect_err(dense_state(dir.path(), "fp8", None));
    assert!(err.contains("sm_89"), "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refuses_int8_on_mla() {
    let dir = tempfile::tempdir().unwrap();
    let err = expect_err(mla_state(dir.path(), "int8"));
    assert!(err.contains("does not route through PagedAttentionLayer quant dispatch"), "{err}");
    assert!(err.contains("deepseek_v2"), "arch name from config.json: {err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refuses_k8v4_head16() {
    let dir = tempfile::tempdir().unwrap();
    let err = expect_err(dense_state(dir.path(), "k8v4", None));
    assert!(err.contains("head_size"), "{err}");
}

#[test]
fn refuses_conflicting_flags() {
    // Same resolution main.rs and `crabinfer serve` use for --kv / --kv-cache-dtype.
    let err = config::resolve_kv_flags(Some("int8"), Some("fp16")).unwrap_err();
    assert!(err.contains("--kv and --kv-cache-dtype disagree"), "{err}");
    assert_eq!(
        config::resolve_kv_flags(Some("int8"), Some("int8")).unwrap().as_deref(),
        Some("int8")
    );
}

// ── budget and gauges ──

// covers: KVQ-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn budget_override_sets_blocks_auto() {
    let mc = tiny_llama_config();
    let bpb = KvCacheSpec::new(KVCacheDType::Auto, candle_core::DType::F32, &mc, mc.num_layers, 16)
        .unwrap()
        .bytes_per_block();
    let pinned = 64 * bpb as u64;

    let dir = tempfile::tempdir().unwrap();
    let state = dense_state(dir.path(), "auto", Some(pinned)).expect("build_state");
    let report = state.slot.as_ref().unwrap().current_for_test().expect("loaded").kv_budget.clone().expect("kv budget report");
    assert_eq!(report.kv_mode, "f32");
    assert_eq!(report.bytes_per_block, bpb as u64);
    assert_eq!(report.budget_bytes, pinned);
    assert_eq!(report.blocks_per_worker, 64);

    let (status, body) = post_json(
        &state,
        "/v1/chat/completions",
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 4, "temperature": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let text = body["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    assert!(!text.is_empty(), "body: {body}");

    let (_, m) = get_text(&state, "/metrics").await;
    assert!(m.contains("# TYPE crabinfer_kv_cache_dtype gauge"), "{m}");
    assert!(m.contains("crabinfer_kv_cache_dtype{dtype=\"f32\"} 1"), "{m}");
    assert_eq!(metric(&m, "crabinfer_kv_bytes_per_block"), Some(report.bytes_per_block as f64));
    assert_eq!(metric(&m, "crabinfer_kv_cache_blocks_total"), Some(64.0));
    let budget = metric(&m, "crabinfer_kv_budget_bytes").expect("budget gauge");
    let allocated = metric(&m, "crabinfer_kv_allocated_bytes").expect("allocated gauge");
    assert_eq!(budget, pinned as f64);
    assert!(allocated <= budget, "allocated {allocated} > budget {budget}");
}

/// Same pinned budget, fp16 vs int8: the server's block plan (no allocation)
/// gives int8 ~1.9x the blocks at D=64 and 1.6x at head 16 (scales count).
// covers: KVQ-03
#[test]
fn budget_ratio_fp16_vs_int8_startup() {
    let budget = MemoryBudget::from_device(&candle_core::Device::Cpu, 0.9, 0);
    let pinned = 64u64 << 20;
    let plan = |kv: &str, mc: &ModelConfig| {
        let cfg = ServerConfig {
            kv_cache_dtype: kv.to_string(),
            kv_cache_memory_bytes: Some(pinned),
            ..ServerConfig::default()
        };
        kv_blocks_for(&cfg, mc, mc.num_layers, candle_core::DType::F16, &budget, None).unwrap()
    };
    let d64 = ModelConfig {
        hidden_size: 512,
        num_heads: 8,
        num_kv_heads: 4,
        num_layers: 8,
        head_size: 64,
        rope_dim: 64,
        ..tiny_llama_config()
    };
    for (mc, min_ratio) in [(d64, 1.85), (tiny_llama_config(), 1.55)] {
        let f16 = plan("fp16", &mc);
        let i8 = plan("int8", &mc);
        assert_eq!(f16.kv_mode, "fp16");
        assert_eq!(i8.kv_mode, "int8");
        assert_eq!(f16.split.kv_bytes, pinned as usize);
        assert!(i8.split.blocks_per_worker * i8.bytes_per_block <= pinned as usize);
        let ratio = i8.split.blocks_per_worker as f64 / f16.split.blocks_per_worker as f64;
        assert!(ratio >= min_ratio, "head {}: int8/fp16 = {ratio}", mc.head_size);
    }
}

// ── int8 serving (13-06) ──

async fn chat(state: &Arc<AppState>, content: &str, max_tokens: u32) -> (StatusCode, Value) {
    post_json(
        state,
        "/v1/chat/completions",
        json!({"model": "x", "messages": [{"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": 0}),
    )
    .await
}

fn int8_bpb() -> u64 {
    let mc = tiny_llama_config();
    KvCacheSpec::new(KVCacheDType::Int8, candle_core::DType::F32, &mc, mc.num_layers, 16)
        .unwrap()
        .bytes_per_block() as u64
}

// covers: KVQ-01, KVQ-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn int8_serves_and_reports_mode() {
    let dir = tempfile::tempdir().unwrap();
    let state = dense_state(dir.path(), "int8", None).expect("int8 build_state");
    let report = state.slot.as_ref().unwrap().current_for_test().expect("loaded").kv_budget.clone().expect("kv budget report");
    assert_eq!(report.kv_mode, "int8");
    assert_eq!(report.bytes_per_block, int8_bpb());

    let (status, body) = chat(&state, "hello there", 8).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let text = body["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    assert!(!text.is_empty(), "body: {body}");
    let finish = body["choices"][0]["finish_reason"].as_str().unwrap_or_default();
    let completion = body["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    assert!(
        completion == 8 || finish == "stop",
        "completion_tokens {completion}, finish {finish}: {body}"
    );

    let (_, m) = get_text(&state, "/metrics").await;
    assert!(m.contains("crabinfer_kv_cache_dtype{dtype=\"int8\"} 1"), "{m}");
    assert_eq!(metric(&m, "crabinfer_kv_bytes_per_block"), Some(int8_bpb() as f64));
    let budget = metric(&m, "crabinfer_kv_budget_bytes").expect("budget gauge");
    let allocated = metric(&m, "crabinfer_kv_allocated_bytes").expect("allocated gauge");
    assert!(allocated <= budget, "allocated {allocated} > budget {budget}");
    // 13-06: FA2 counter is always exported (0 in this cpu-only build).
    assert!(metric(&m, "crabinfer_attention_fa2_varlen_calls_total").is_some(), "{m}");
}

/// Same pinned KV bytes, fp16 (startup only: the CPU backend has no F16
/// cache kernels) vs int8 (serves a request): int8 has >= 1.55x the blocks
/// at head 16 (64 vs 40 bytes per token-head, 1.6x), exactly the pure
/// helper's prediction.
// covers: KVQ-01, KVQ-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn int8_block_ratio_at_equal_budget() {
    let mc = tiny_llama_config();
    let f16_bpb = KvCacheSpec::new(KVCacheDType::F16, candle_core::DType::F32, &mc, mc.num_layers, 16)
        .unwrap()
        .bytes_per_block() as u64;
    let pinned = 100 * f16_bpb;
    let blocks = |state: &Arc<AppState>| state.slot.as_ref().unwrap().current_for_test().expect("loaded").kv_budget.clone().expect("report").blocks_per_worker;

    let d1 = tempfile::tempdir().unwrap();
    let fp16 = dense_state(d1.path(), "fp16", Some(pinned)).expect("fp16 build_state");
    let n_fp16 = blocks(&fp16);
    assert_eq!(n_fp16, 100);
    drop(fp16);

    let d2 = tempfile::tempdir().unwrap();
    let int8 = dense_state(d2.path(), "int8", Some(pinned)).expect("int8 build_state");
    let n_int8 = blocks(&int8);
    let (status, body) = chat(&int8, "ratio check", 4).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let budget = MemoryBudget::from_device(&candle_core::Device::Cpu, 0.9, 0);
    let cfg = ServerConfig {
        kv_cache_dtype: "int8".into(),
        kv_cache_memory_bytes: Some(pinned),
        ..ServerConfig::default()
    };
    let plan = kv_blocks_for(&cfg, &mc, mc.num_layers, candle_core::DType::F32, &budget, None).unwrap();
    assert_eq!(n_int8, plan.split.blocks_per_worker as u64, "server blocks != pure helper prediction");
    assert_eq!(n_int8, pinned / int8_bpb());
    let ratio = n_int8 as f64 / n_fp16 as f64;
    eprintln!("int8/fp16 blocks at {pinned} B: {n_int8}/{n_fp16} = {ratio:.3}");
    assert!(ratio >= 1.55, "int8/fp16 block ratio {ratio}");

    let (_, m) = get_text(&int8, "/metrics").await;
    assert_eq!(metric(&m, "crabinfer_kv_cache_blocks_total"), Some(n_int8 as f64));
    let allocated = metric(&m, "crabinfer_kv_allocated_bytes").unwrap();
    assert!(allocated <= pinned as f64, "allocated {allocated} > pinned {pinned}");
}

/// A repeated prompt spanning >= 3 full blocks under int8: the second
/// request is a prefix-cache hit (int8-tagged block hashes) with identical
/// greedy output.
// covers: KVQ-01, KVQ-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn int8_prefix_hit_identical_output() {
    let dir = tempfile::tempdir().unwrap();
    let state = dense_state(dir.path(), "int8", None).expect("int8 build_state");
    let prompt = "the int8 prefix cache test prompt repeats itself, the int8 prefix cache test prompt \
                  repeats itself, and it is long enough to fill several sixteen token blocks";
    let (s1, b1) = chat(&state, prompt, 12).await;
    assert_eq!(s1, StatusCode::OK, "body: {b1}");
    assert!(b1["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 48, "prompt too short: {b1}");
    let (_, m) = get_text(&state, "/metrics").await;
    let hits0 = metric(&m, "crabinfer_prefix_cache_hit_tokens_total").unwrap();

    let (s2, b2) = chat(&state, prompt, 12).await;
    assert_eq!(s2, StatusCode::OK, "body: {b2}");
    let (_, m) = get_text(&state, "/metrics").await;
    let hits1 = metric(&m, "crabinfer_prefix_cache_hit_tokens_total").unwrap();
    eprintln!("int8 prefix hit tokens: {hits0} -> {hits1}");
    assert!(hits1 >= hits0 + 48.0, "second request should hit >= 3 blocks: {hits0} -> {hits1}");
    let t1 = b1["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    let t2 = b2["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    assert!(!t1.is_empty());
    assert_eq!(t1, t2, "prefix hit changed int8 greedy output");
}

// ── k8v4 serving (13-09) ──

/// Head-64 tiny Llama (2 layers, 4q/2kv heads, hidden 256): the smallest
/// fixture k8v4 accepts (head_size % 32 == 0).
fn head64_state(dir: &std::path::Path, kv: &str, kv_bytes: Option<u64>) -> Result<Arc<AppState>, String> {
    tiny_llama::write_tiny_llama_with(dir, &tiny_llama::TinyLlamaSpec::head64()).map_err(|e| e.to_string())?;
    build_state(&base_config(dir, kv, kv_bytes)).map_err(|e| e.to_string())
}

fn head64_config() -> ModelConfig {
    let spec = tiny_llama::TinyLlamaSpec::head64();
    ModelConfig {
        hidden_size: spec.hidden(),
        num_heads: spec.num_heads,
        num_kv_heads: spec.num_kv_heads,
        num_layers: spec.num_layers,
        head_size: spec.head_size,
        rope_dim: spec.head_size,
        ..tiny_llama_config()
    }
}

fn head64_bpb(kv: KVCacheDType) -> u64 {
    let mc = head64_config();
    KvCacheSpec::new(kv, candle_core::DType::F32, &mc, mc.num_layers, 16).unwrap().bytes_per_block() as u64
}

// covers: KVQ-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn k8v4_serves_and_reports_mode() {
    let dir = tempfile::tempdir().unwrap();
    let state = head64_state(dir.path(), "k8v4", None).expect("k8v4 build_state");
    let report = state.slot.as_ref().unwrap().current_for_test().expect("loaded").kv_budget.clone().expect("kv budget report");
    assert_eq!(report.kv_mode, "k8v4");
    let bpb = head64_bpb(KVCacheDType::K8V4);
    assert_eq!(report.bytes_per_block, bpb);
    // Per token-head at D=64: K 64 + 4 (scale), V 32 + 2 * 4 (group scales).
    assert_eq!(bpb, (2 * 2 * 16 * (64 + 4 + 32 + 8)) as u64);

    let (status, body) = chat(&state, "hello there", 8).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let text = body["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    assert!(!text.is_empty(), "body: {body}");
    let finish = body["choices"][0]["finish_reason"].as_str().unwrap_or_default();
    let completion = body["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    assert!(
        completion == 8 || finish == "stop",
        "completion_tokens {completion}, finish {finish}: {body}"
    );

    let (_, m) = get_text(&state, "/metrics").await;
    assert!(m.contains("crabinfer_kv_cache_dtype{dtype=\"k8v4\"} 1"), "{m}");
    assert_eq!(metric(&m, "crabinfer_kv_bytes_per_block"), Some(bpb as f64));
    let budget = metric(&m, "crabinfer_kv_budget_bytes").expect("budget gauge");
    let allocated = metric(&m, "crabinfer_kv_allocated_bytes").expect("allocated gauge");
    assert!(allocated <= budget, "allocated {allocated} > budget {budget}");
}

/// Same pinned KV bytes, fp16 (startup only: the CPU backend has no F16
/// cache kernels with F32 activations) vs k8v4 (serves a request): k8v4
/// has >= 2.3x the blocks at D=64 (256 vs 108 bytes per token-head,
/// 2.37x), exactly the pure helper's prediction.
// covers: KVQ-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn k8v4_block_ratio_at_equal_budget() {
    let mc = head64_config();
    let f16_bpb = head64_bpb(KVCacheDType::F16);
    let pinned = 100 * f16_bpb;
    let blocks = |state: &Arc<AppState>| state.slot.as_ref().unwrap().current_for_test().expect("loaded").kv_budget.clone().expect("report").blocks_per_worker;

    let d1 = tempfile::tempdir().unwrap();
    let fp16 = head64_state(d1.path(), "fp16", Some(pinned)).expect("fp16 build_state");
    let n_fp16 = blocks(&fp16);
    assert_eq!(n_fp16, 100);
    drop(fp16);

    let d2 = tempfile::tempdir().unwrap();
    let k8v4 = head64_state(d2.path(), "k8v4", Some(pinned)).expect("k8v4 build_state");
    let n_k8v4 = blocks(&k8v4);
    let (status, body) = chat(&k8v4, "ratio check", 4).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let budget = MemoryBudget::from_device(&candle_core::Device::Cpu, 0.9, 0);
    let cfg = ServerConfig {
        kv_cache_dtype: "k8v4".into(),
        kv_cache_memory_bytes: Some(pinned),
        ..ServerConfig::default()
    };
    let plan = kv_blocks_for(&cfg, &mc, mc.num_layers, candle_core::DType::F32, &budget, None).unwrap();
    assert_eq!(n_k8v4, plan.split.blocks_per_worker as u64, "server blocks != pure helper prediction");
    assert_eq!(n_k8v4, pinned / head64_bpb(KVCacheDType::K8V4));
    let ratio = n_k8v4 as f64 / n_fp16 as f64;
    eprintln!("k8v4/fp16 blocks at {pinned} B: {n_k8v4}/{n_fp16} = {ratio:.3}");
    assert!(ratio >= 2.3, "k8v4/fp16 block ratio {ratio}");

    let (_, m) = get_text(&k8v4, "/metrics").await;
    assert_eq!(metric(&m, "crabinfer_kv_cache_blocks_total"), Some(n_k8v4 as f64));
    let allocated = metric(&m, "crabinfer_kv_allocated_bytes").unwrap();
    assert!(allocated <= pinned as f64, "allocated {allocated} > pinned {pinned}");
}

/// A repeated prompt spanning >= 3 full blocks under k8v4: the second
/// request is a prefix-cache hit (k8v4-tagged block hashes) with identical
/// greedy output.
// covers: KVQ-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn k8v4_prefix_hit_identical_output() {
    let dir = tempfile::tempdir().unwrap();
    let state = head64_state(dir.path(), "k8v4", None).expect("k8v4 build_state");
    let prompt = "the k8v4 prefix cache test prompt repeats itself, the k8v4 prefix cache test prompt \
                  repeats itself, and it is long enough to fill several sixteen token blocks";
    let (s1, b1) = chat(&state, prompt, 12).await;
    assert_eq!(s1, StatusCode::OK, "body: {b1}");
    assert!(b1["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 48, "prompt too short: {b1}");
    let (_, m) = get_text(&state, "/metrics").await;
    let hits0 = metric(&m, "crabinfer_prefix_cache_hit_tokens_total").unwrap();
    let (s2, b2) = chat(&state, prompt, 12).await;
    assert_eq!(s2, StatusCode::OK, "body: {b2}");
    let (_, m) = get_text(&state, "/metrics").await;
    let hits1 = metric(&m, "crabinfer_prefix_cache_hit_tokens_total").unwrap();
    eprintln!("k8v4 prefix hit tokens: {hits0} -> {hits1}");
    assert!(hits1 >= hits0 + 48.0, "second request should hit >= 3 blocks: {hits0} -> {hits1}");
    let t1 = b1["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    let t2 = b2["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    assert!(!t1.is_empty());
    assert_eq!(t1, t2, "prefix hit changed k8v4 greedy output");
}
