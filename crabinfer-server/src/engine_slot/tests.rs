//! EngineSlot unit tests (17-04): a counting loader that builds a real CPU
//! WorkerPool on the tiny_llama fixture.

use super::*;
use candle_core::{DType, Device};
use crabinfer_core::serving::engine_loop::{EngineHandle, ServingEngineConfig};
use crabinfer_core::serving::quantization::QuantizationMethod;
use crabinfer_core::serving::safetensors_loader::load_model_from_safetensors;
use crabinfer_core::serving::sequence::SamplingParams;
use crabinfer_core::serving::testing::tiny_llama;
use tokenizers::Tokenizer;

struct FakeLoader {
    dir: tempfile::TempDir,
    calls: AtomicUsize,
    delay: Duration,
    fail_times: Mutex<usize>,
}

impl FakeLoader {
    fn new(delay: Duration, fail_times: usize) -> Arc<Self> {
        let dir = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(dir.path()).unwrap();
        Arc::new(Self { dir, calls: AtomicUsize::new(0), delay, fail_times: Mutex::new(fail_times) })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn tokenizer() -> Tokenizer {
        let vocab: Vec<String> = (0..tiny_llama::VOCAB).map(|i| format!("\"t{i}\": {i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            vocab.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }
}

impl EngineLoader for FakeLoader {
    fn load(&self, cfg: &ServerConfig) -> Result<LoadedEngine, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        let fail = {
            let mut n = lock(&self.fail_times);
            let f = *n > 0;
            *n = n.saturating_sub(1);
            f
        };
        if fail {
            return Err("boom: fake load failure".into());
        }
        let t0 = Instant::now();
        let model = load_model_from_safetensors(self.dir.path(), &Device::Cpu, QuantizationMethod::None, DType::F32)
            .map_err(|e| e.to_string())?;
        let engine_cfg = ServingEngineConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 64,
            num_kv_cache_blocks: Some(128),
            enforce_eager: true,
            ..ServingEngineConfig::default()
        };
        let h = EngineHandle::start(model, Self::tokenizer(), u32::MAX, Device::Cpu, engine_cfg).map_err(|e| e.to_string())?;
        let pool = WorkerPool::new(vec![h]);
        let tokenizer = Arc::new(CachedTokenizer::new(pool.tokenizer().clone(), 64));
        Ok(LoadedEngine {
            pool,
            device: Device::Cpu,
            model_info: ModelInfo {
                model_name: "tiny".into(),
                architecture: "llama".into(),
                parameter_count: 0,
                quantization: "none".into(),
                file_size_bytes: 0,
                context_length: 256,
                vocab_size: tiny_llama::VOCAB as u32,
                is_moe: false,
                expert_count: 0,
                expert_used_count: 0,
                active_parameter_count: 0,
            },
            model_id: "tiny".into(),
            tokenizer,
            kv_budget: None,
            max_model_len: 256,
            load_secs: t0.elapsed().as_secs_f64(),
            effective_config: cfg.clone(),
            autofit: None,
            offload: None,
            host_kv: None,
            features: Default::default(),
        })
    }
}

fn slot_with(loader: &Arc<FakeLoader>, opts: SlotOptions) -> Arc<EngineSlot> {
    EngineSlot::new(ServerConfig::default(), opts, loader.clone())
}

fn slot(loader: &Arc<FakeLoader>) -> Arc<EngineSlot> {
    slot_with(loader, SlotOptions::default())
}

/// Run one greedy request to completion on the lease.
async fn run_request(lease: &EngineLease) {
    let params = SamplingParams { temperature: 0.0, max_tokens: 4, ..SamplingParams::default() };
    let mut rx = lease.pool.submit(vec![1, 2, 3, 4, 5], params).unwrap();
    while let Some(t) = rx.recv().await {
        if t.finish_reason.is_some() {
            break;
        }
    }
}

async fn wait_phase(slot: &EngineSlot, p: SlotPhase) {
    let mut rx = slot.subscribe();
    tokio::time::timeout(Duration::from_secs(10), rx.wait_for(|x| *x == p)).await.expect("phase").unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_admit_ready() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    assert!(s.try_admit().is_none(), "unloaded: no admission");
    s.load().await.unwrap();
    let lease = s.try_admit().expect("ready");
    assert_eq!(s.active(), 1);
    let before = s.last_done();
    tokio::time::sleep(Duration::from_millis(5)).await;
    drop(lease);
    assert_eq!(s.active(), 0);
    assert!(s.last_done() > before, "last_done advances on lease drop");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_last_done_at_load() {
    let l = FakeLoader::new(Duration::from_millis(20), 0);
    let s = slot(&l);
    tokio::time::sleep(Duration::from_millis(10)).await;
    let before_load = Instant::now();
    s.load().await.unwrap();
    assert!(s.last_done() >= before_load, "last_done counts from the load, not slot creation");

    let s2 = slot(&l);
    tokio::time::sleep(Duration::from_millis(10)).await;
    let e = l.load(&ServerConfig::default()).unwrap();
    let before_install = Instant::now();
    s2.install_loaded(e);
    assert!(s2.last_done() >= before_install);
    assert_eq!(s2.phase(), SlotPhase::Ready);
    assert_eq!(s2.counters().loads_total, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_single_flight() {
    let l = FakeLoader::new(Duration::from_millis(200), 0);
    let s = slot(&l);
    let mut tasks = Vec::new();
    for _ in 0..8 {
        let s = s.clone();
        tasks.push(tokio::spawn(async move { s.acquire().await }));
    }
    let mut leases = Vec::new();
    for t in tasks {
        leases.push(t.await.unwrap().expect("lease"));
    }
    assert_eq!(l.calls(), 1, "exactly one loader call");
    assert_eq!(leases.len(), 8);
    assert_eq!(s.active(), 8);
    assert_eq!(s.counters().loads_total, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_unload_409() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    s.load().await.unwrap();
    let lease = s.acquire().await.unwrap();
    let e = s.unload(None, UnloadReason::Api).await.unwrap_err();
    assert_eq!(e.status, axum::http::StatusCode::CONFLICT);
    assert_eq!(e.error_type, "conflict");
    assert_eq!(e.message, "1 request(s) active");
    assert_eq!(s.phase(), SlotPhase::Ready);
    drop(lease);
    assert!(!s.unload(None, UnloadReason::Api).await.unwrap().already_unloaded);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_unload_wait_ok() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    s.load().await.unwrap();
    let lease = s.acquire().await.unwrap();
    let s2 = s.clone();
    let un = tokio::spawn(async move { s2.unload(Some(Duration::from_secs(2)), UnloadReason::Api).await });
    wait_phase(&s, SlotPhase::Draining).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    drop(lease);
    let out = un.await.unwrap().expect("unload after drain");
    assert!(!out.already_unloaded);
    assert_eq!(s.phase(), SlotPhase::Unloaded);
    assert_eq!(s.counters().unloads_api, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_unload_wait_timeout() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    s.load().await.unwrap();
    let _lease = s.acquire().await.unwrap();
    let t0 = Instant::now();
    let e = s.unload(Some(Duration::from_millis(200)), UnloadReason::Api).await.unwrap_err();
    assert!(t0.elapsed() >= Duration::from_millis(200));
    assert_eq!(e.status, axum::http::StatusCode::CONFLICT);
    assert_eq!(s.phase(), SlotPhase::Ready, "back to Ready after the wait timed out");
    assert!(s.try_admit().is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_draining_requests_wait() {
    for auto_load in [true, false] {
        let l = FakeLoader::new(Duration::ZERO, 0);
        let s = slot_with(&l, SlotOptions { auto_load, ..SlotOptions::default() });
        s.load().await.unwrap();
        let lease = s.acquire().await.unwrap();
        let s2 = s.clone();
        let un = tokio::spawn(async move { s2.unload(Some(Duration::from_secs(5)), UnloadReason::Api).await });
        wait_phase(&s, SlotPhase::Draining).await;
        let s3 = s.clone();
        let req = tokio::spawn(async move { s3.acquire().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!req.is_finished(), "a request during Draining waits");
        drop(lease);
        un.await.unwrap().unwrap();
        let got = req.await.unwrap();
        if auto_load {
            let lease = got.expect("reloaded");
            assert_eq!(l.calls(), 2);
            drop(lease);
        } else {
            let e = got.err().expect("503 without auto_load");
            assert_eq!(e.status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(l.calls(), 1);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_load_failure() {
    let l = FakeLoader::new(Duration::ZERO, 1);
    let s = slot(&l);
    let e = s.load().await.unwrap_err();
    assert_eq!(e.status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
    assert!(e.message.contains("boom"), "{}", e.message);
    assert_eq!(s.phase(), SlotPhase::Unloaded);
    assert!(s.last_error().unwrap().contains("boom"));
    let lease = s.acquire().await.expect("retry on the next acquire");
    assert_eq!(l.calls(), 2);
    assert!(s.last_error().is_none());
    drop(lease);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_load_idempotent() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    assert!(s.unload(None, UnloadReason::Api).await.unwrap().already_unloaded);
    assert!(!s.load().await.unwrap().already_loaded);
    assert!(s.load().await.unwrap().already_loaded);
    assert_eq!(l.calls(), 1);
    assert!(!s.unload(None, UnloadReason::Api).await.unwrap().already_unloaded);
    assert!(s.unload(None, UnloadReason::Api).await.unwrap().already_unloaded);
    assert_eq!(s.counters().unloads_api, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_retired_fold() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    let seqs = |c: &EngineCounterSnapshot| c.prefix_hits + c.prefix_misses;
    let mut last_total = 0;
    for cycle in 1..=2u64 {
        let lease = s.acquire().await.unwrap();
        run_request(&lease).await;
        let live = EngineCounterSnapshot::of(&lease.pool);
        let total = s.retired().total_with(Some(&live));
        assert!(seqs(&total) >= last_total, "monotonic while loaded");
        drop(lease);
        s.unload(None, UnloadReason::Api).await.unwrap();
        let retired = s.retired().snapshot();
        assert_eq!(seqs(&retired), cycle, "one admitted sequence per cycle folded in");
        assert!(seqs(&retired) >= seqs(&total));
        last_total = seqs(&retired);
    }
    assert_eq!(l.calls(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_load_timeout_bound() {
    let l = FakeLoader::new(Duration::from_secs(2), 0);
    let s = slot_with(&l, SlotOptions { load_timeout: Duration::from_millis(200), ..SlotOptions::default() });
    let t0 = Instant::now();
    let e = s.acquire().await.err().expect("503 on load timeout");
    assert!(t0.elapsed() < Duration::from_secs(1));
    assert_eq!(e.status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(e.retry_after, Some(5));
    let resp = axum::response::IntoResponse::into_response(e);
    assert_eq!(resp.headers().get(axum::http::header::RETRY_AFTER).unwrap(), "5");
    // The load completes in the background.
    wait_phase(&s, SlotPhase::Ready).await;
    assert!(s.acquire().await.is_ok());
    assert_eq!(l.calls(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_teardown_by_value() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot(&l);
    s.load().await.unwrap();
    assert_eq!(s.engines_live(), 1);
    {
        let lease = s.acquire().await.unwrap();
        run_request(&lease).await;
    }
    let out = s.unload(None, UnloadReason::Api).await.unwrap();
    assert_eq!(s.engines_live(), 0);
    assert_eq!(out.engines_live_after, 0);
    assert_eq!(out.gate, lifecycle::RELEASE_GATE.name());
    assert!(out.gate_ok, "CPU engine: gate ok");
    assert_eq!(s.counters().last_gate_ok, Some(true));
    assert!(s.peek(|_| ()).is_none());
    assert_eq!(s.last_unload().unwrap(), out);
}

// ─── 17-10 lifecycle flags (config, env, CLI, validation) ─────────────────

#[test]
fn lifecycle_config_toml_cli_env() {
    use crate::config::{apply_cli_overrides, CliOverrides, CrabInferConfig};
    let t: CrabInferConfig = toml::from_str(
        "model = \"m\"\nserving = true\nlazy = true\nidle_unload_secs = 30\nload_timeout_secs = 10\nauto_load = false\n",
    )
    .unwrap();
    let c = t.to_server_config();
    assert!(c.lazy);
    assert_eq!(c.idle_unload_secs, Some(30));
    assert_eq!(c.load_timeout_secs, 10);
    assert!(!c.auto_load);
    let o = SlotOptions::from_config(&c);
    assert!(o.lazy && !o.auto_load);
    assert_eq!(o.idle_unload, Some(Duration::from_secs(30)));
    assert_eq!(o.load_timeout, Duration::from_secs(10));

    // Defaults.
    let d: CrabInferConfig = toml::from_str("model = \"m\"\n").unwrap();
    let d = d.to_server_config();
    assert!(!d.lazy && d.auto_load);
    assert_eq!(d.idle_unload_secs, None);
    assert_eq!(d.load_timeout_secs, DEFAULT_LOAD_TIMEOUT_SECS);
    let dd = ServerConfig::default();
    assert!(!dd.lazy && dd.auto_load && dd.idle_unload_secs.is_none());
    assert_eq!(dd.load_timeout_secs, DEFAULT_LOAD_TIMEOUT_SECS);
    let o = SlotOptions::from_config(&dd);
    assert_eq!(o.load_timeout, Duration::from_secs(300));
    assert!(o.idle_unload.is_none());

    // idle_unload_secs = 0 means off.
    let z: CrabInferConfig = toml::from_str("model = \"m\"\nidle_unload_secs = 0\n").unwrap();
    assert_eq!(z.to_server_config().idle_unload_secs, None);

    // CLI wins over TOML.
    let mut c2 = c.clone();
    apply_cli_overrides(
        &mut c2,
        &CliOverrides { idle_unload_secs: Some(5), load_timeout_secs: Some(60), ..Default::default() },
    );
    assert_eq!(c2.idle_unload_secs, Some(5));
    assert_eq!(c2.load_timeout_secs, 60);
    apply_cli_overrides(&mut c2, &CliOverrides { idle_unload_secs: Some(0), ..Default::default() });
    assert_eq!(c2.idle_unload_secs, None);
    let mut c3 = ServerConfig::default();
    apply_cli_overrides(&mut c3, &CliOverrides { lazy: Some(true), auto_load: Some(false), ..Default::default() });
    assert!(c3.lazy && !c3.auto_load);

    // TOML merge of CLI overrides (crabinfer.toml + flags).
    let mut t2 = t.clone();
    t2.merge_cli_overrides(&CliOverrides { load_timeout_secs: Some(7), ..Default::default() });
    assert_eq!(t2.to_server_config().load_timeout_secs, 7);

    // Env.
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    };
    let mut e = ServerConfig::default();
    apply_lifecycle_env(
        &mut e,
        env(&[
            ("CRABINFER_LAZY", "1"),
            ("CRABINFER_IDLE_UNLOAD", "45"),
            ("CRABINFER_LOAD_TIMEOUT", "12"),
            ("CRABINFER_AUTO_LOAD", "false"),
        ]),
    );
    assert!(e.lazy && !e.auto_load);
    assert_eq!(e.idle_unload_secs, Some(45));
    assert_eq!(e.load_timeout_secs, 12);
    let mut bad = ServerConfig::default();
    apply_lifecycle_env(&mut bad, env(&[("CRABINFER_LAZY", "maybe"), ("CRABINFER_IDLE_UNLOAD", "x")]));
    assert!(!bad.lazy && bad.idle_unload_secs.is_none());
    apply_lifecycle_env(&mut e, env(&[("CRABINFER_IDLE_UNLOAD", "0")]));
    assert_eq!(e.idle_unload_secs, None);
}

#[test]
fn lifecycle_config_requires_serving() {
    let legacy = |f: fn(&mut ServerConfig)| {
        let mut c = ServerConfig { model_path: "m.gguf".into(), ..ServerConfig::default() };
        f(&mut c);
        c
    };
    assert_eq!(validate_lifecycle_flags(&legacy(|c| c.lazy = true)).unwrap_err(), "--lazy requires --serving");
    assert_eq!(
        validate_lifecycle_flags(&legacy(|c| c.idle_unload_secs = Some(3))).unwrap_err(),
        "--idle-unload requires --serving"
    );
    assert_eq!(
        validate_lifecycle_flags(&legacy(|c| c.auto_load = false)).unwrap_err(),
        "--no-auto-load requires --serving"
    );
    assert!(validate_lifecycle_flags(&legacy(|_| {})).is_ok());
    let mut s = legacy(|c| c.lazy = true);
    s.serving = true;
    s.idle_unload_secs = Some(3);
    assert!(validate_lifecycle_flags(&s).is_ok());
    // build_state refuses before touching the model.
    let e = crate::build_state(&legacy(|c| c.lazy = true)).err().expect("refused").to_string();
    assert_eq!(e, "--lazy requires --serving");
}

#[test]
fn lifecycle_cli_args_parse() {
    use clap::Parser;
    #[derive(clap::Parser)]
    struct T {
        #[command(flatten)]
        l: LifecycleArgs,
    }
    let t = T::try_parse_from(["x", "--lazy", "--idle-unload", "30", "--load-timeout", "9", "--no-auto-load"]).unwrap();
    assert_eq!(t.l.lazy_override(), Some(true));
    assert_eq!(t.l.idle_unload, Some(30));
    assert_eq!(t.l.load_timeout, Some(9));
    assert_eq!(t.l.auto_load_override(), Some(false));
    let t = T::try_parse_from(["x"]).unwrap();
    assert_eq!(t.l.lazy_override(), None);
    assert_eq!(t.l.auto_load_override(), None);
    assert!(T::try_parse_from(["x", "--idle-unload", "soon"]).is_err());
}

#[test]
fn idle_tick_bounds() {
    assert_eq!(idle_tick(Duration::from_secs(1)), Duration::from_millis(250));
    assert_eq!(idle_tick(Duration::from_millis(100)), Duration::from_millis(50));
    assert_eq!(idle_tick(Duration::from_secs(60)), Duration::from_secs(1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_idle_rechecks_under_lock() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let idle = Duration::from_millis(200);
    let s = slot_with(&l, SlotOptions { idle_unload: Some(idle), ..SlotOptions::default() });
    s.load().await.unwrap();
    // Too recent: refused.
    assert!(s.unload_impl(None, UnloadReason::Idle, Some(idle)).await.is_err());
    // A held lease: refused even after the idle period (Pitfall 6).
    let lease = s.try_admit().unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(s.unload_impl(None, UnloadReason::Idle, Some(idle)).await.is_err());
    assert_eq!(s.phase(), SlotPhase::Ready);
    run_request(&lease).await;
    drop(lease);
    // The watcher (started by load()) unloads once the lease has been gone for `idle`.
    let t0 = Instant::now();
    wait_phase(&s, SlotPhase::Unloaded).await;
    assert!(t0.elapsed() >= Duration::from_millis(190), "{:?}", t0.elapsed());
    assert_eq!(s.counters().unloads_idle, 1);
    assert_eq!(s.counters().unloads_api, 0);
    // Not Ready: the idle path is a no-op.
    assert!(s.unload_impl(None, UnloadReason::Idle, Some(idle)).await.is_err());
    assert_eq!(s.counters().unloads_idle, 1);
    // The next acquire reloads.
    drop(s.acquire().await.unwrap());
    assert_eq!(s.counters().loads_total, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn engine_slot_watcher_exits_with_slot() {
    let l = FakeLoader::new(Duration::ZERO, 0);
    let s = slot_with(&l, SlotOptions { idle_unload: Some(Duration::from_millis(100)), ..SlotOptions::default() });
    s.spawn_background();
    s.spawn_background(); // idempotent
    let w = Arc::downgrade(&s);
    drop(s);
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(w.upgrade().is_none(), "the watcher holds no strong ref");
}
