//! `--auto-fit` acceptance through the real router (17-07, OPS-05/OPS-06).
//! CPU tiny_llama fixture (max_position raised to 65536 so the planner's
//! context grid applies) with a fixed planner hardware override, so the
//! expected row is computed in-test with the same planner calls.

mod common;

use std::sync::{Arc, Mutex, MutexGuard};

use axum::http::StatusCode;
use common::{get_json, get_text, metric, post_admin, post_json, try_metric};
use crabinfer_core::serving::planner::{choose, plan, HardwareInfo, ModelMeta, Phase14OffloadBudget, PlanRequest, PlanRow, WeightQuant};
use crabinfer_core::serving::testing::tiny_llama;
use crabinfer_server::state::AppState;
use crabinfer_server::{autofit, build_state, ServerConfig};
use serde_json::json;

const JSON_CT: Option<&str> = Some("application/json");
const RAM_MIB: u64 = 30720;
const MAX_POS: usize = 65536;

fn serial() -> MutexGuard<'static, ()> {
    static M: Mutex<()> = Mutex::new(());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixture(dir: &std::path::Path) {
    tiny_llama::write_tiny_llama(dir).unwrap();
    let p = dir.join("config.json");
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    v["max_position_embeddings"] = json!(MAX_POS);
    std::fs::write(&p, v.to_string()).unwrap();
}

fn config(dir: &std::path::Path, f: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    fixture(dir);
    let mut c = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        spec: Some("off".into()),
        auto_fit: true,
        ..ServerConfig::default()
    };
    f(&mut c);
    c
}

/// The planner rows auto-fit sees for `c` on `hw` (same request as autofit::apply).
fn rows_for(c: &ServerConfig, hw: &HardwareInfo) -> Vec<PlanRow> {
    let meta = ModelMeta::read(std::path::Path::new(&c.model_path)).unwrap();
    let req = PlanRequest {
        max_num_seqs: c.max_num_seqs,
        max_num_batched_tokens: c.max_num_batched_tokens,
        workers: c.workers,
        block_size: c.block_size,
        offload_max_batch: c.offload_max_batch,
        weight_quant: vec![WeightQuant::Native],
        ..PlanRequest::default()
    };
    plan(&meta, hw, &req, &Phase14OffloadBudget)
}

/// The smallest fixed VRAM (MiB) at which choose() picks a 16384 context
/// (32768, the default target, does not fit yet), and that row.
fn vram_for_16k(c: &ServerConfig) -> (u64, PlanRow) {
    for v in 300..4000u64 {
        let hw = HardwareInfo::fixed(v, RAM_MIB);
        let rows = rows_for(c, &hw);
        if let Some(r) = choose(&rows, 32768) {
            assert!(r.max_model_len <= 16384, "the 16K step was skipped at {v} MiB: {r:?}");
            if r.max_model_len == 16384 {
                return (v, r.clone());
            }
        }
    }
    panic!("no VRAM size picks a 16K context");
}

fn state(c: &ServerConfig) -> Arc<AppState> {
    build_state(c).unwrap_or_else(|e| panic!("build_state: {e}"))
}

async fn metrics(st: &Arc<AppState>) -> String {
    let (s, t) = get_text(st, "/metrics").await;
    assert_eq!(s, StatusCode::OK);
    t
}

async fn models_len(st: &Arc<AppState>) -> u64 {
    let (s, v) = get_json(st, "/v1/models").await;
    assert_eq!(s, StatusCode::OK);
    v["data"][0]["max_model_len"].as_u64().unwrap_or_else(|| panic!("{v}"))
}

async fn chat(st: &Arc<AppState>) -> (StatusCode, serde_json::Value) {
    post_json(
        st,
        "/v1/chat/completions",
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0}),
    )
    .await
}

fn field_set(t: &str, f: &str) -> bool {
    try_metric(t, &format!("crabinfer_autofit_field_set{{field=\"{f}\"}}")) == Some(1.0)
}

// covers: OPS-05, OPS-06
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn autofit_sets_context() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let probe = config(dir.path(), |_| {});
    let (v, row) = vram_for_16k(&probe);
    let st = state(&config(dir.path(), |c| c.plan_hardware = Some(HardwareInfo::fixed(v, RAM_MIB))));
    assert_eq!(models_len(&st).await, 16384, "below the model maximum {MAX_POS} and the target 32768");
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_autofit_applied"), 1.0);
    assert_eq!(metric(&t, "crabinfer_autofit_predicted_vram_bytes"), row.vram_need as f64);
    assert!(field_set(&t, "max_model_len") && field_set(&t, "kv_cache_dtype"), "{t}");
    let eff = st.slot.as_ref().unwrap().peek(|e| e.effective_config.clone()).unwrap();
    assert_eq!(eff.max_model_len, Some(16384));
    assert_eq!(eff.kv_cache_dtype, crabinfer_core::serving::planner::kv_flag(row.kv), "the chosen row's KV mode");
    assert!(eff.gpu_memory_utilization > 0.0 && eff.gpu_memory_utilization <= 0.95);
    let (s, v) = chat(&st).await;
    assert_eq!(s, StatusCode::OK, "{v}");
}

// covers: OPS-06
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explicit_wins() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let probe = config(dir.path(), |_| {});
    let (v, _) = vram_for_16k(&probe);
    let st = state(&config(dir.path(), |c| {
        c.plan_hardware = Some(HardwareInfo::fixed(v, RAM_MIB));
        c.max_model_len = Some(256);
        c.autofit_user_set = vec!["max_model_len".into()];
    }));
    assert_eq!(models_len(&st).await, 256);
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_autofit_applied"), 1.0);
    assert!(!field_set(&t, "max_model_len"), "user-set max_model_len is not auto-fit's\n{t}");
    assert!(field_set(&t, "kv_cache_dtype"));
    let rep = st.slot.as_ref().unwrap().peek(|e| e.autofit.clone()).flatten().unwrap();
    assert_eq!(rep.user_set, vec!["max_model_len".to_string()]);
    assert!(!rep.fields_set.contains(&"max_model_len".to_string()));
}

// covers: OPS-06
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn autofit_off() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(&config(dir.path(), |c| {
        c.auto_fit = false;
        c.plan_hardware = Some(HardwareInfo::fixed(400, RAM_MIB));
    }));
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_autofit_applied"), 0.0);
    assert_eq!(metric(&t, "crabinfer_autofit_predicted_vram_bytes"), 0.0);
    assert_eq!(models_len(&st).await, MAX_POS as u64, "default: the model maximum");
}

// covers: OPS-06, OPS-03
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn autofit_lazy() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let probe = config(dir.path(), |_| {});
    let (v, _) = vram_for_16k(&probe);
    let runs0 = autofit::PLAN_RUNS.load(std::sync::atomic::Ordering::SeqCst);
    let st = state(&config(dir.path(), |c| {
        c.lazy = true;
        c.plan_hardware = Some(HardwareInfo::fixed(v, RAM_MIB));
    }));
    assert_eq!(autofit::PLAN_RUNS.load(std::sync::atomic::Ordering::SeqCst), runs0, "no planning at a lazy start");
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_model_loads_total"), 0.0);
    assert_eq!(metric(&t, "crabinfer_autofit_applied"), 0.0);
    let (s, v) = chat(&st).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(autofit::PLAN_RUNS.load(std::sync::atomic::Ordering::SeqCst), runs0 + 1);
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_autofit_applied"), 1.0);
    assert_eq!(models_len(&st).await, 16384, "/v1/models reports the auto-fit context once loaded");
}

// covers: OPS-06
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn autofit_reload() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let probe = config(dir.path(), |_| {});
    let (v, row) = vram_for_16k(&probe);
    let st = state(&config(dir.path(), |c| c.plan_hardware = Some(HardwareInfo::fixed(v, RAM_MIB))));
    assert_eq!(models_len(&st).await, 16384);
    assert_eq!(post_admin(&st, "/unload", None, JSON_CT).await.0, StatusCode::OK);
    assert_eq!(metric(&metrics(&st).await, "crabinfer_autofit_applied"), 0.0, "unloaded");
    assert_eq!(post_admin(&st, "/load", None, JSON_CT).await.0, StatusCode::OK);
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_autofit_applied"), 1.0);
    assert_eq!(metric(&t, "crabinfer_autofit_predicted_vram_bytes"), row.vram_need as f64);
    assert_eq!(models_len(&st).await, 16384, "the same choice after a reload");
    assert_eq!(chat(&st).await.0, StatusCode::OK);
}

// covers: OPS-06
#[test]
fn config_mask() {
    use crabinfer_server::config::{apply_cli_overrides, CliOverrides, CrabInferConfig};
    let t: CrabInferConfig = toml::from_str("model = \"m\"\nserving = true\nmax_model_len = 4096\nauto_fit = true\n").unwrap();
    let mut c = t.to_server_config();
    assert!(c.auto_fit);
    assert_eq!(c.autofit_user_set, vec!["max_model_len".to_string()]);
    let kv = crabinfer_server::config::resolve_kv_flags(Some("int8"), None).unwrap();
    apply_cli_overrides(&mut c, &CliOverrides { kv_cache_dtype: kv, ..Default::default() });
    assert!(c.autofit_user_set.contains(&"kv_cache_dtype".to_string()), "{:?}", c.autofit_user_set);
    assert!(c.autofit_user_set.contains(&"max_model_len".to_string()));
    // Nothing set: an empty mask; target ctx from TOML.
    let t: CrabInferConfig = toml::from_str("model = \"m\"\nauto_fit_target_ctx = 8192\n").unwrap();
    let c = t.to_server_config();
    assert!(c.autofit_user_set.is_empty() && !c.auto_fit);
    assert_eq!(c.auto_fit_target_ctx, Some(8192));
}

// covers: OPS-06
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_fit_error() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    // 100 MiB: below the CUDA context overhead alone.
    let tiny = config(dir.path(), |c| c.plan_hardware = Some(HardwareInfo::fixed(100, RAM_MIB)));
    let e = build_state(&tiny).err().expect("eager auto-fit start fails").to_string();
    assert!(e.contains("auto-fit: no configuration") && e.contains("smallest need") && e.contains("usable VRAM"), "{e}");
    // Lazy: the start succeeds, the first request reports it, /health keeps it.
    let st = state(&config(dir.path(), |c| {
        c.lazy = true;
        c.plan_hardware = Some(HardwareInfo::fixed(100, RAM_MIB));
    }));
    let (s, v) = chat(&st).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR, "{v}");
    assert!(v.to_string().contains("auto-fit: no configuration"), "{v}");
    let (_, h) = get_json(&st, "/health").await;
    assert!(h["last_error"].as_str().unwrap_or("").contains("smallest need"), "{h}");
}

// covers: OPS-06 (owner decision 2026-12-20: auto-fit never picks k8v4 on its own)
#[test]
fn autofit_never_picks_k8v4() {
    use crabinfer_core::serving::planner::{choose_for, kv_validated};
    use crabinfer_core::serving::quantization::KVCacheDType;
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    // Head 64: k8v4 is a valid mode here, so it does fit longer contexts.
    tiny_llama::write_tiny_llama_with(dir.path(), &tiny_llama::TinyLlamaSpec::head64()).unwrap();
    let p = dir.path().join("config.json");
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    v["max_position_embeddings"] = json!(MAX_POS);
    std::fs::write(&p, v.to_string()).unwrap();
    let base = ServerConfig {
        model_path: dir.path().to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        auto_fit: true,
        ..ServerConfig::default()
    };
    let mut k8v4_longer = 0;
    for v in (300..4000u64).step_by(10) {
        let hw = HardwareInfo::fixed(v, RAM_MIB);
        let rows = rows_for(&base, &hw);
        let best = |ok: fn(KVCacheDType) -> bool| rows.iter().filter(|r| r.fits && ok(r.kv)).map(|r| r.max_model_len).max().unwrap_or(0);
        let (validated, experimental) = (best(kv_validated), best(|k| !kv_validated(k)));
        if experimental > validated.min(32768) && validated < 32768 {
            k8v4_longer += 1;
        }
        let c = ServerConfig { plan_hardware: Some(hw.clone()), ..base.clone() };
        match autofit::apply(&c, None) {
            Ok((out, Some(rep))) => {
                assert_ne!(out.kv_cache_dtype, "k8v4", "auto-fit chose k8v4 at {v} MiB: {}", rep.chosen);
                assert_eq!(out.max_model_len, Some(validated.min(32768)), "the longest validated context at {v} MiB");
            }
            Ok((_, None)) => panic!("auto-fit did not run"),
            Err(e) => assert_eq!(validated, 0, "{v} MiB: {e}"),
        }
        // An explicit --kv k8v4 is honoured (auto-fit fills the other fields).
        let c = ServerConfig {
            plan_hardware: Some(hw),
            kv_cache_dtype: "k8v4".into(),
            autofit_user_set: vec!["kv_cache_dtype".into()],
            ..base.clone()
        };
        if let Ok((out, Some(rep))) = autofit::apply(&c, None) {
            assert_eq!(out.kv_cache_dtype, "k8v4");
            assert!(!rep.fields_set.contains(&"kv_cache_dtype".to_string()));
            let want = choose_for(&rows, 32768, &[KVCacheDType::K8V4]).map(|r| r.max_model_len);
            assert_eq!(out.max_model_len, want);
        }
    }
    assert!(k8v4_longer > 0, "no VRAM size where k8v4 alone fits a longer context: the test checks nothing");
}
