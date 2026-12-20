//! 12-08 CUDA server gate ("no silent fallback" for the bf16 MoE path).
//!
//! The qwen2_moe, qwen3_moe, ds_v2_yarn and ds_v3 fixtures are served through
//! `build_state()` + the real router with the DEFAULT dtype (auto = BF16 on
//! sm_80+) and no executor override. Every fixture must:
//! - run every MoE layer on FusedHalf (`executor="fused_half"` > 0, `grouped`
//!   and `per_token` == 0) with zero routing host syncs;
//! - serve the HF golden continuation as a greedy prefix: tokens agree up to
//!   the first mismatch, and a first mismatch is tolerated only at a row whose
//!   golden top1-top2 margin is below `BF16_MARGIN_BOUND` (bf16 noise can
//!   legitimately flip those; later positions are then not compared);
//! - report `crabinfer_model_weights_vram_bytes` > 0.
//!
//! The fixture tokenizer is char-level, so the first mismatching token is
//! found by requesting `max_tokens = j` for j = 1..=4 and comparing the text
//! with the golden ids `[..j]` decoded the server's way.
#![cfg(feature = "cuda")]

use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use crabinfer_core::serving::models::moe::MOE_EXECUTOR_ENV;
use crabinfer_core::serving::testing::golden::{
    check_fixture_hash, golden_fixtures, load_golden, Golden, BF16_MARGIN_BOUND,
};
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

/// One engine at a time: the weight-VRAM gauge is a free-memory delta, so a
/// concurrent load in the same process would be counted.
static SERIAL: Mutex<()> = Mutex::new(());

/// Continuation tokens compared (the goldens carry 4 decode rows).
const N_CONT: usize = 4;

fn config(dir: &std::path::Path) -> ServerConfig {
    ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: false,
        // dtype stays the default ("auto" -> BF16 on sm_86).
        workers: 1,
        gpu_memory_utilization: 0.3,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        ..ServerConfig::default()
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
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

async fn metrics(state: &Arc<AppState>) -> String {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    String::from_utf8_lossy(&bytes).to_string()
}

/// Value of the sample line `name value` (name may carry `{labels}`).
fn metric(text: &str, name: &str) -> f64 {
    let prefix = format!("{name} ");
    text.lines()
        .find(|l| l.starts_with(&prefix))
        .and_then(|l| l.split_whitespace().last())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("metric {name} missing:\n{text}"))
}

fn executor_calls(text: &str, label: &str) -> f64 {
    metric(text, &format!("crabinfer_moe_executor_calls_total{{executor=\"{label}\"}}"))
}

/// Outcome of the greedy prefix comparison.
#[derive(Debug, PartialEq)]
enum Agreement {
    /// All `N_CONT` tokens equal the golden.
    Exact,
    /// First mismatch at continuation position `pos` (golden row
    /// `num_prompt - 1 + pos`) with that row's margin, below the bound.
    LowMarginFlip { pos: usize, margin: f32 },
}

/// Pure decision on the first mismatching continuation position.
fn judge(first_mismatch: Option<usize>, g: &Golden, name: &str) -> Agreement {
    match first_mismatch {
        None => Agreement::Exact,
        Some(pos) => {
            let row = g.num_prompt - 1 + pos;
            let margin = g.margins[row];
            assert!(
                margin < BF16_MARGIN_BOUND,
                "{name}: greedy token {pos} (golden row {row}) differs from the HF golden, \
                 but that row's margin {margin} >= BF16_MARGIN_BOUND {BF16_MARGIN_BOUND}"
            );
            Agreement::LowMarginFlip { pos, margin }
        }
    }
}

async fn gate(name: &str) {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    assert!(
        std::env::var_os(MOE_EXECUTOR_ENV).is_none(),
        "{MOE_EXECUTOR_ENV} must be unset: this gate checks the default executor"
    );

    let dir = tempfile::tempdir().unwrap();
    let g = load_golden(name);
    let (_, f) = golden_fixtures().into_iter().find(|(n, _)| *n == name).expect("fixture");
    f.write(dir.path()).expect("write fixture");
    check_fixture_hash(dir.path(), &g);
    let tok = tokenizers::Tokenizer::from_file(dir.path().join("tokenizer.json")).unwrap();

    let state = build_state(&config(dir.path())).expect("build_state");
    let cont = &g.input_ids[g.num_prompt..];
    assert!(cont.len() >= N_CONT, "{name}: golden has {} continuation ids", cont.len());

    let mut first_mismatch = None;
    for j in 1..=N_CONT {
        let (status, body) = post_json(
            &state,
            "/v1/completions",
            json!({"model": "x", "prompt": g.prompt_text, "max_tokens": j, "temperature": 0}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(body["usage"]["prompt_tokens"].as_u64(), Some(g.num_prompt as u64), "{name}: {body}");
        let text = body["choices"][0]["text"].as_str().expect("text");
        let want = tok.decode(&cont[..j], true).unwrap();
        if text != want {
            eprintln!("{name}: max_tokens {j}: got {text:?}, golden {want:?}");
            first_mismatch = Some(j - 1);
            break;
        }
    }
    let agreement = judge(first_mismatch, &g, name);

    let m = metrics(&state).await;
    let fused = executor_calls(&m, "fused_half");
    let grouped = executor_calls(&m, "grouped");
    let per_token = executor_calls(&m, "per_token");
    let syncs = metric(&m, "crabinfer_moe_host_syncs_total");
    let nonfinite = metric(&m, "crabinfer_moe_nonfinite_total");
    let weights = metric(&m, "crabinfer_model_weights_vram_bytes");
    eprintln!(
        "{name}: agreement {agreement:?}; executor calls fused_half={fused} grouped={grouped} \
         per_token={per_token}; host_syncs={syncs}; nonfinite={nonfinite}; weights_vram_bytes={weights}"
    );
    assert!(fused > 0.0, "{name}: fused_half must run by default on CUDA bf16:\n{m}");
    assert_eq!(grouped, 0.0, "{name}: silent fallback to grouped:\n{m}");
    assert_eq!(per_token, 0.0, "{name}: silent fallback to per_token:\n{m}");
    assert_eq!(syncs, 0.0, "{name}: FusedHalf does no routing host syncs:\n{m}");
    assert_eq!(nonfinite, 0.0, "{name}:\n{m}");
    assert!(weights > 0.0, "{name}: crabinfer_model_weights_vram_bytes must be measured on CUDA:\n{m}");
    drop(state);
}

// covers: MOE-01, MOE-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen2_moe_default_is_fused_half() {
    gate("qwen2_moe").await;
}

// covers: MOE-01, MOE-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qwen3_moe_default_is_fused_half() {
    gate("qwen3_moe").await;
}

// covers: MOE-01, MOE-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ds_v2_yarn_default_is_fused_half() {
    gate("ds_v2_yarn").await;
}

/// DeepSeek V3 routing (sigmoid + bias, noaux_tc groups, renorm, scale 2.5)
/// on the default BF16 FusedHalf path.
// covers: MOE-01, MOE-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ds_v3_default_is_fused_half() {
    gate("ds_v3").await;
}

/// The tolerance rule itself: exact passes, a low-margin first flip passes and
/// reports its position, a high-margin flip panics.
#[test]
fn judge_rule() {
    let mut g = load_golden("qwen2_moe");
    assert_eq!(judge(None, &g, "t"), Agreement::Exact);
    // Continuation position p is predicted by golden row num_prompt - 1 + p.
    let row = |p: usize| g.num_prompt - 1 + p;
    let (r0, r1) = (row(0), row(1));
    g.margins[r0] = BF16_MARGIN_BOUND / 2.0;
    g.margins[r1] = BF16_MARGIN_BOUND * 2.0;
    assert_eq!(judge(Some(0), &g, "t"), Agreement::LowMarginFlip { pos: 0, margin: BF16_MARGIN_BOUND / 2.0 });
    let g2 = g.clone();
    assert!(std::panic::catch_unwind(move || judge(Some(1), &g2, "t")).is_err());
}
