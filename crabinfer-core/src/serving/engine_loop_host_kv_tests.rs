//! 16-04 engine tests: the host KV tier wired into the serving engine.
//! Restored greedy output equals the cold and the no-prefix-cache output
//! (CPU f32 / int8 / chunked / multi-turn; CUDA f16 / int8 / graph replay),
//! the namespace separates KV modes, the RAM-floor tick shrinks the tier and
//! the tier is dropped with the engine. Driven through `build_engine` +
//! `step_once` so eviction order is deterministic.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle_core::{DType, Device};
use tokenizers::Tokenizer;

use super::*;
use crate::serving::host_kv::{PinConfig, RestorePolicy, SkipReason};
use crate::serving::host_ram::{HostRamAccountant, HostRamConsumer, HostRamInfo};
use crate::serving::quantization::{KVCacheDType, QuantizationMethod, ServingDType};
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::sequence::{FinishReason, SamplingParams};
use crate::serving::testing::tiny_llama::{write_tiny_llama, EOS_TOKEN_ID};

// ─── Fixtures ────────────────────────────────────────────────────────────

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const BLOCKS: usize = 24;
const MAX_TOKENS: usize = 12;

/// Deterministic prompt over the tiny vocab (1..=120, never EOS 0).
fn prompt(len: usize, mul: usize, add: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * mul + add) % 120 + 1) as u32).collect()
}

fn prompt_a() -> Vec<u32> {
    prompt(150, 7, 3)
}
fn prompt_b() -> Vec<u32> {
    prompt(180, 11, 5)
}
fn prompt_c() -> Vec<u32> {
    prompt(180, 13, 9)
}

/// Accountant whose probe reports `avail` bytes free.
fn accountant(avail: &Arc<AtomicU64>, floor: u64) -> Arc<HostRamAccountant> {
    let a = avail.clone();
    HostRamAccountant::shared_with_probe(
        floor,
        None,
        Arc::new(move || HostRamInfo {
            mem_total: 64 * GIB,
            mem_available: a.load(Ordering::Relaxed),
            cgroup_max: None,
            cgroup_current: None,
            memlock_soft: None,
        }),
    )
}

/// 8 MiB tier, 1 MiB chunks, min 2 restore blocks. Auto-pins off: they
/// would hold A's GPU blocks and change the eviction order (16-11 tests them).
fn host_cfg(acct: Arc<HostRamAccountant>) -> HostKvEngineConfig {
    HostKvEngineConfig {
        budget_bytes: 8 * MIB,
        accountant: acct,
        model_fingerprint: Vec::new(),
        want_pinned: true,
        chunk_bytes: MIB,
        restore: RestorePolicy { min_restore_blocks: 2, ..RestorePolicy::default() },
        pin: PinConfig { enabled: false, ..PinConfig::default() },
        pressure_check: std::time::Duration::from_millis(10),
    }
}

fn default_host() -> (Arc<AtomicU64>, Arc<HostRamAccountant>, HostKvEngineConfig) {
    let avail = Arc::new(AtomicU64::new(16 * GIB));
    let acct = accountant(&avail, 0);
    let cfg = host_cfg(acct.clone());
    (avail, acct, cfg)
}

#[derive(Clone)]
struct Opts {
    dev: Device,
    dtype: ServingDType,
    kv: KVCacheDType,
    blocks: usize,
    batched: usize,
    prefix: bool,
    eager: bool,
    host: Option<HostKvEngineConfig>,
}

impl Opts {
    fn cpu(host: Option<HostKvEngineConfig>) -> Self {
        Self {
            dev: Device::Cpu,
            dtype: ServingDType::F32,
            kv: KVCacheDType::Auto,
            blocks: BLOCKS,
            batched: 256,
            prefix: true,
            eager: true,
            host,
        }
    }
}

struct Eng {
    _dir: tempfile::TempDir,
    eng: ServingEngineInner,
    h: EngineHandle,
}

fn engine_with_host(o: &Opts) -> Eng {
    let d = tempfile::tempdir().unwrap();
    write_tiny_llama(d.path()).unwrap();
    let resolved = crate::serving::quantization::resolve_serving_dtype(o.dtype, &o.dev).unwrap();
    let model = load_model_from_safetensors(d.path(), &o.dev, QuantizationMethod::None, resolved).unwrap();
    let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
    let cfg = ServingEngineConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: o.batched,
        block_size: 16,
        num_kv_cache_blocks: Some(o.blocks),
        enable_prefix_cache: o.prefix,
        enforce_eager: o.eager,
        max_cuda_graph_batch_size: 8,
        serving_dtype: o.dtype,
        kv_cache_dtype: o.kv,
        watermark_low: 2.0,
        watermark_high: 2.0,
        host_kv: o.host.clone(),
        ..ServingEngineConfig::default()
    };
    let (eng, h) = EngineHandle::build_engine(model, tok, EOS_TOKEN_ID, o.dev.clone(), cfg, None).unwrap();
    Eng { _dir: d, eng, h }
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature: 0.0, top_p: 1.0, max_tokens, ..SamplingParams::default() }
}

/// Submit all prompts together, step until each finished; tokens per prompt.
fn run_many(e: &mut Eng, prompts: &[Vec<u32>], max_tokens: usize) -> Vec<Vec<u32>> {
    let params = greedy(max_tokens);
    let mut rxs: Vec<_> = prompts.iter().map(|p| e.h.submit(p.clone(), params.clone()).unwrap()).collect();
    let mut out: Vec<(Vec<u32>, bool)> = vec![(Vec::new(), false); prompts.len()];
    for _ in 0..5000 {
        e.eng.step_once();
        for (i, rx) in rxs.iter_mut().enumerate() {
            while let Ok(t) = rx.try_recv() {
                assert_ne!(t.finish_reason, Some(FinishReason::Error), "engine forward failed");
                out[i].0.push(t.token_id);
                if t.finish_reason.is_some() {
                    out[i].1 = true;
                }
            }
        }
        if out.iter().all(|o| o.1) {
            for _ in 0..3 {
                e.eng.step_once(); // finished-sequence cleanup frees (and caches) blocks
            }
            return out.into_iter().map(|o| o.0).collect();
        }
    }
    panic!("requests did not finish");
}

fn run_greedy(e: &mut Eng, p: &[u32]) -> Vec<u32> {
    run_many(e, &[p.to_vec()], MAX_TOKENS).pop().unwrap()
}

fn stats(e: &Eng) -> crate::serving::host_kv::HostKvStatsSnapshot {
    e.h.host_kv_stats().expect("tier installed")
}

/// cold A, flood B and C (evicts A to the host), warm A. Returns (cold, warm).
fn cold_flood_warm(e: &mut Eng) -> (Vec<u32>, Vec<u32>) {
    let a = prompt_a();
    let cold = run_greedy(e, &a);
    run_greedy(e, &prompt_b());
    run_greedy(e, &prompt_c());
    assert!(stats(e).demoted_blocks >= 9, "A not demoted: {:?}", stats(e));
    let warm = run_greedy(e, &a);
    (cold, warm)
}

fn no_cache_reference(mut o: Opts) -> Vec<u32> {
    o.prefix = false;
    o.host = None;
    let mut e = engine_with_host(&o);
    run_greedy(&mut e, &prompt_a())
}

fn assert_restored(e: &Eng, min_tokens: u64) {
    let s = stats(e);
    assert!(s.restored_tokens >= min_tokens, "restored {} < {min_tokens}: {s:?}", s.restored_tokens);
    assert_eq!(s.skipped(SkipReason::CopyError), 0, "{s:?}");
    let rt = e.eng.host_kv_runtime().unwrap();
    assert_eq!(rt.lock().unwrap().tier.held_count(), 0);
}

// ─── CPU ─────────────────────────────────────────────────────────────────

#[test]
fn tiny_llama_host_restore_equal_f32() {
    let (_avail, _acct, hc) = default_host();
    let o = Opts::cpu(Some(hc));
    let mut e = engine_with_host(&o);
    assert!(e.h.host_kv_enabled());
    let (cold, warm) = cold_flood_warm(&mut e);
    // (150 - 1) / 16 = 9 full blocks restorable; at least 8.
    assert_restored(&e, 128);
    eprintln!("f32 cold {cold:?} warm {warm:?} stats {:?}", stats(&e));
    assert!(cold.len() > 4, "sequence too short to exercise decode: {cold:?}");
    assert_eq!(warm, cold, "host-restored output differs from cold");
    assert_eq!(no_cache_reference(o), cold, "cold output differs from no-prefix-cache output");
}

#[test]
fn tiny_llama_host_restore_chunked() {
    let (_avail, _acct, hc) = default_host();
    let mut o = Opts::cpu(Some(hc));
    o.batched = 32;
    let mut e = engine_with_host(&o);
    let (cold, warm) = cold_flood_warm(&mut e);
    assert_restored(&e, 128);
    assert_eq!(warm, cold, "chunked: host-restored output differs from cold");
    assert_eq!(no_cache_reference(o), cold, "chunked: cold differs from no-cache");
}

#[test]
fn tiny_llama_host_restore_int8() {
    let (_avail, _acct, hc) = default_host();
    let mut o = Opts::cpu(Some(hc));
    o.kv = KVCacheDType::Int8;
    let mut e = engine_with_host(&o);
    {
        let rt = e.eng.host_kv_runtime().unwrap();
        let g = rt.lock().unwrap();
        assert_eq!(g.tier.layout().planes_per_layer, 4, "int8 slots must carry k/v data and both scale planes");
    }
    // GPU-resident prefix hit on the same int8 cache: the restored run must match it
    // exactly (same bytes), and match the cold run.
    let a = prompt_a();
    let cold = run_greedy(&mut e, &a);
    let gpu_hit = run_greedy(&mut e, &a);
    run_greedy(&mut e, &prompt_b());
    run_greedy(&mut e, &prompt_c());
    let warm = run_greedy(&mut e, &a);
    assert_restored(&e, 128);
    assert_eq!(warm, gpu_hit, "int8: host-restored differs from the GPU-resident prefix hit");
    assert_eq!(warm, cold, "int8: host-restored differs from cold");
    assert_eq!(no_cache_reference(o), cold, "int8: cold differs from no-cache");
}

#[test]
fn tiny_llama_host_disabled() {
    let o = Opts::cpu(None);
    let mut e = engine_with_host(&o);
    assert!(e.h.host_kv_stats().is_none());
    assert!(e.h.host_kv_namespace().is_none());
    assert!(!e.h.host_kv_enabled());
    assert!(e.eng.scheduler.host_tier().is_none());
    let (cold, warm) = {
        let a = prompt_a();
        let cold = run_greedy(&mut e, &a);
        run_greedy(&mut e, &prompt_b());
        run_greedy(&mut e, &prompt_c());
        (cold, run_greedy(&mut e, &a))
    };
    assert_eq!(cold, warm);
    assert_eq!(no_cache_reference(o), cold);

    // Prefix cache off: host_kv Some is ignored (warned), no tier.
    let (_avail, _acct, hc) = default_host();
    let mut o2 = Opts::cpu(Some(hc));
    o2.prefix = false;
    let e2 = engine_with_host(&o2);
    assert!(e2.h.host_kv_stats().is_none());
}

#[test]
fn tiny_llama_namespace_differs() {
    let (_avail, _acct, hc) = default_host();
    let none = engine_with_host(&Opts::cpu(Some(hc.clone())));
    let mut o8 = Opts::cpu(Some(hc.clone()));
    o8.kv = KVCacheDType::Int8;
    let int8 = engine_with_host(&o8);
    let (n0, n8) = (none.h.host_kv_namespace().unwrap(), int8.h.host_kv_namespace().unwrap());
    assert_ne!(n0.hex, n8.hex);
    assert_eq!(n0.kv_mode, "none");
    assert_eq!(n8.kv_mode, "int8");
    assert_eq!(n0.data_dtype, "F32");
    assert_eq!(n8.data_dtype, "U8");
    // Same model, same KV mode: same namespace; a different fingerprint: different.
    let again = engine_with_host(&Opts::cpu(Some(hc.clone())));
    assert_eq!(again.h.host_kv_namespace().unwrap(), n0);
    let mut other = hc;
    other.model_fingerprint = b"another-model".to_vec();
    let fp = engine_with_host(&Opts::cpu(Some(other)));
    assert_ne!(fp.h.host_kv_namespace().unwrap().hex, n0.hex);
    // WorkerPool reports the first worker's namespace and sums the rest.
    let pool = crate::serving::worker_pool::WorkerPool::new(vec![none.h.clone(), again.h.clone()]);
    assert_eq!(pool.host_kv_namespace().unwrap(), n0);
    assert!(pool.host_kv_stats().is_some());
}

#[test]
fn tiny_llama_tier_dropped_with_engine() {
    let (_avail, acct, hc) = default_host();
    let mut e = engine_with_host(&Opts::cpu(Some(hc.clone())));
    cold_flood_warm(&mut e);
    assert!(acct.reserved(HostRamConsumer::HostKv) > 0, "tier holds no chunk");
    let Eng { _dir, eng, h } = e;
    drop(eng);
    assert_eq!(acct.reserved(HostRamConsumer::HostKv), 0, "tier not released with the engine");
    assert_eq!(h.host_kv_stats().unwrap().capacity_bytes, 0);
    drop(h);

    // Threaded engine: shutdown + last handle drop joins the thread and drops the tier.
    let d = tempfile::tempdir().unwrap();
    write_tiny_llama(d.path()).unwrap();
    let model = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
    let cfg = ServingEngineConfig {
        num_kv_cache_blocks: Some(BLOCKS),
        enforce_eager: true,
        serving_dtype: ServingDType::F32,
        watermark_low: 2.0,
        watermark_high: 2.0,
        host_kv: Some(hc),
        ..ServingEngineConfig::default()
    };
    let h = EngineHandle::start(model, tok, EOS_TOKEN_ID, Device::Cpu, cfg).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for p in [prompt_a(), prompt_b(), prompt_c()] {
        rt.block_on(async {
            let mut rx = h.submit(p, greedy(MAX_TOKENS)).unwrap();
            while let Some(t) = rx.recv().await {
                if t.finish_reason.is_some() {
                    break;
                }
            }
        });
    }
    // Finished-sequence cleanup runs on the engine thread; wait for the demotions.
    let t0 = std::time::Instant::now();
    while acct.reserved(HostRamConsumer::HostKv) == 0 && t0.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(acct.reserved(HostRamConsumer::HostKv) > 0);
    let live = h.live_token();
    h.shutdown();
    drop(h);
    assert_eq!(live.strong_count(), 0, "engine not dropped with its last handle");
    assert_eq!(acct.reserved(HostRamConsumer::HostKv), 0);
}

#[test]
fn tiny_llama_prompt_tokens_computed() {
    let (_avail, _acct, hc) = default_host();
    let mut e = engine_with_host(&Opts::cpu(Some(hc)));
    let a = prompt_a();
    assert_eq!(e.h.prompt_tokens_computed(), 0);
    run_greedy(&mut e, &a);
    assert_eq!(e.h.prompt_tokens_computed(), 150);
    run_greedy(&mut e, &prompt_b());
    run_greedy(&mut e, &prompt_c());
    let before = e.h.prompt_tokens_computed();
    let restored_before = stats(&e).restored_tokens;
    run_greedy(&mut e, &a);
    let restored = stats(&e).restored_tokens - restored_before;
    let added = e.h.prompt_tokens_computed() - before;
    assert!(restored >= 128, "restored {restored}");
    assert!(added <= 150 - restored + 16, "warm A computed {added} tokens with {restored} restored");
    let pool = crate::serving::worker_pool::WorkerPool::new(vec![e.h.clone()]);
    assert_eq!(pool.prompt_tokens_computed(), e.h.prompt_tokens_computed());
    assert_eq!(pool.host_kv_stats().unwrap(), stats(&e));
}

#[test]
fn tiny_llama_pressure_shrink() {
    let avail = Arc::new(AtomicU64::new(16 * GIB));
    let acct = accountant(&avail, GIB);
    let mut e = engine_with_host(&Opts::cpu(Some(host_cfg(acct.clone()))));
    let (cold, warm) = cold_flood_warm(&mut e);
    assert_eq!(cold, warm);
    let cap0 = stats(&e).capacity_bytes;
    let res0 = acct.reserved(HostRamConsumer::HostKv);
    assert!(cap0 > 0);
    assert_eq!(res0, cap0);
    // Free RAM drops 256 MiB under the floor.
    avail.store(GIB - 256 * MIB, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    while stats(&e).capacity_bytes == cap0 && t0.elapsed() < std::time::Duration::from_secs(2) {
        e.eng.step_once();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let cap1 = stats(&e).capacity_bytes;
    assert!(cap1 < cap0, "tier did not shrink under the floor ({cap0} -> {cap1})");
    assert_eq!(res0 - acct.reserved(HostRamConsumer::HostKv), cap0 - cap1, "accountant not released by the shrink");
    // Serving continues (the tier refuses growth under the floor; requests still run).
    let again = run_greedy(&mut e, &prompt_b());
    assert!(!again.is_empty());
    assert_eq!(stats(&e).skipped(SkipReason::CopyError), 0);
}

#[test]
fn tiny_llama_multi_turn_reuse() {
    let (_avail, _acct, hc) = default_host();
    let o = Opts::cpu(Some(hc));
    let mut e = engine_with_host(&o);
    let mut reference = engine_with_host(&Opts { prefix: false, host: None, ..o.clone() });
    let a = prompt_a();
    for round in 0..3usize {
        let mut p = a.clone();
        p.extend(prompt(20, 17, 31 + round * 7));
        let restored_before = stats(&e).restored_tokens;
        let out = run_many(&mut e, &[p.clone()], MAX_TOKENS).pop().unwrap();
        let restored = stats(&e).restored_tokens - restored_before;
        let cold = run_many(&mut reference, &[p], MAX_TOKENS).pop().unwrap();
        assert_eq!(out, cold, "round {round}: output differs from its cold reference");
        if round > 0 {
            assert!(restored >= 128, "round {round}: restored only {restored} tokens");
        }
        // Flood: evict the shared prefix to the host tier.
        run_greedy(&mut e, &prompt_b());
        run_greedy(&mut e, &prompt_c());
    }
    let rt = e.eng.host_kv_runtime().unwrap();
    assert_eq!(rt.lock().unwrap().tier.held_count(), 0);
}

// ─── CUDA ────────────────────────────────────────────────────────────────

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use crate::serving::swap::PinnedAccountant;

    fn device() -> Option<Device> {
        crate::serving::cuda_graphs::new_capturable_cuda_device(0)
            .or_else(|_| Device::new_cuda(0))
            .ok()
    }

    fn cuda_opts(dev: &Device, kv: KVCacheDType, host: Option<HostKvEngineConfig>) -> Opts {
        Opts { dev: dev.clone(), dtype: ServingDType::F16, kv, ..Opts::cpu(host) }
    }

    fn restore_equal(kv: KVCacheDType) {
        let Some(dev) = device() else { return };
        let pinned0 = PinnedAccountant::global().bytes();
        let (_avail, acct, hc) = default_host();
        let o = cuda_opts(&dev, kv, Some(hc));
        let mut e = engine_with_host(&o);
        let (cold, warm) = cold_flood_warm(&mut e);
        assert_restored(&e, 128);
        assert_eq!(warm, cold, "{kv:?}: CUDA host-restored output differs from cold");
        {
            let rt = e.eng.host_kv_runtime().unwrap();
            let g = rt.lock().unwrap();
            assert_eq!(g.copier.name(), "cuda");
            let pinned = (0..g.tier.num_chunks() as u32)
                .filter(|&c| g.tier.chunk_backing(c) == Some(crate::serving::host_kv::chunk::ChunkBacking::Pinned))
                .count();
            if pinned > 0 {
                assert!(PinnedAccountant::global().bytes() > pinned0, "pinned gauge did not rise");
            }
            assert!(g.restore.h2d_bytes_per_sec.unwrap_or(0.0) > 0.0, "startup H2D probe missing");
            eprintln!(
                "{kv:?}: H2D probe {:.2} GB/s, {} chunk(s), {pinned} pinned, slot {} B, cold {cold:?}, stats {:?}",
                g.restore.h2d_bytes_per_sec.unwrap() / 1e9,
                g.tier.num_chunks(),
                g.tier.layout().slot_bytes,
                stats(&e),
            );
        }
        assert!(acct.reserved(HostRamConsumer::HostKv) > 0);
        let Eng { _dir, eng, h } = e;
        h.shutdown();
        drop(eng);
        drop(h);
        assert_eq!(acct.reserved(HostRamConsumer::HostKv), 0);
        assert_eq!(PinnedAccountant::global().bytes(), pinned0, "pinned gauge not back at baseline");
        assert_eq!(no_cache_reference(o), cold, "{kv:?}: CUDA cold differs from no-cache");
    }

    #[test]
    fn cuda_tiny_llama_host_restore_f16() {
        let _g = crate::serving::testing::gpu_test_lock();
        restore_equal(KVCacheDType::Auto);
    }

    #[test]
    fn cuda_tiny_llama_host_restore_int8() {
        let _g = crate::serving::testing::gpu_test_lock();
        restore_equal(KVCacheDType::Int8);
    }

    /// 4 concurrent decoding sequences replay CUDA graphs while A's blocks are
    /// evicted (demoted on the serving stream) and later restored.
    #[test]
    fn cuda_tiny_llama_host_restore_with_graphs() {
        let _g = crate::serving::testing::gpu_test_lock();
        let Some(dev) = device() else { return };
        let flood1: Vec<Vec<u32>> = (0..4).map(|i| prompt(40, 3 + 2 * i, 11 + i)).collect();
        let flood2: Vec<Vec<u32>> = (0..4).map(|i| prompt(40, 19 + 2 * i, 23 + i)).collect();
        let mut warm_batch = vec![prompt_a()];
        warm_batch.extend((0..3).map(|i| prompt(20, 29 + 2 * i, 41 + i)));
        let run = |eager: bool| {
            let (_avail, _acct, hc) = default_host();
            let mut o = cuda_opts(&dev, KVCacheDType::Auto, Some(hc));
            o.eager = eager;
            let mut e = engine_with_host(&o);
            if !eager {
                e.eng.warmup_graphs_for_test();
            }
            let cold = run_greedy(&mut e, &prompt_a());
            let f1 = run_many(&mut e, &flood1, 24);
            let f2 = run_many(&mut e, &flood2, 24);
            let warm = run_many(&mut e, &warm_batch, 24);
            let s = stats(&e);
            let replays = e.h.cuda_graph_replays();
            (cold, f1, f2, warm, s, replays)
        };
        let (cold_e, f1_e, f2_e, warm_e, s_e, _) = run(true);
        let (cold_g, f1_g, f2_g, warm_g, s_g, replays) = run(false);
        eprintln!("graphs: replays {replays}, restored {}, demoted {}, warm {warm_g:?}", s_g.restored_tokens, s_g.demoted_blocks);
        assert!(replays > 0, "graphs were never replayed");
        assert!(s_g.restored_tokens >= 128, "graphs: restored {}: {s_g:?}", s_g.restored_tokens);
        assert!(s_e.restored_tokens >= 128, "eager: restored {}", s_e.restored_tokens);
        assert_eq!(s_g.skipped(SkipReason::Capturing), 0, "a demotion was attempted during graph capture");
        assert_eq!(s_g.skipped(SkipReason::CopyError), 0);
        assert_eq!(cold_g, cold_e);
        assert_eq!(f1_g, f1_e);
        assert_eq!(f2_g, f2_e);
        assert_eq!(warm_g, warm_e, "graphs: outputs differ from eager");
        // A's 12 restored tokens equal its cold run with a GPU-computed prefix.
        let n = cold_g.len().min(warm_g[0].len());
        assert_eq!(warm_g[0][..n], cold_g[..n]);
    }
}
