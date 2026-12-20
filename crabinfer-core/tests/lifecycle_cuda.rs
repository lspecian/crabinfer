//! 17-01 CUDA lifecycle probe (OPS-02): after an engine is joined and its
//! Device is torn down, the CUDA primary context must be inactive (gate A), or
//! the fallback gate B is measured. One test binary with ONE test fn, so no
//! other test in the process holds a context and the sub-steps run in order.
//!
//! Run: `flock /tmp/crabinfer-gpu.lock cargo test -p crabinfer-core --no-default-features
//!       --features cuda,providers,test-fixtures --test lifecycle_cuda -- --test-threads=1 --nocapture`
#![cfg(all(feature = "cuda", feature = "test-fixtures"))]

use std::time::{Duration, Instant};

use crabinfer_core::serving::cuda_graphs::new_capturable_cuda_device;
use crabinfer_core::serving::engine_loop::{EngineHandle, ServingEngineConfig};
use crabinfer_core::serving::kernels::cuda_backend::{CudaBackend, PAGED_ATTN_NVRTC_COMPILES};
use crabinfer_core::serving::lifecycle::{
    cuda_primary_ctx_active, engines_live, evaluate_gate, malloc_trim_host, release_primary_context, teardown_on_device,
    trim_device_memory, GateSample, ReleaseGate, RELEASE_GATE,
};
use crabinfer_core::serving::quantization::{resolve_serving_dtype, QuantizationMethod, ServingDType};
use crabinfer_core::serving::safetensors_loader::load_model_from_safetensors;
use crabinfer_core::serving::sequence::SamplingParams;
use crabinfer_core::serving::swap::PinnedAccountant;
use crabinfer_core::serving::testing::tiny_llama;
use crabinfer_core::serving::worker_pool::WorkerPool;
use tokenizers::Tokenizer;

/// Per-process VRAM (MiB) from nvidia-smi for this PID; None = not listed.
fn proc_vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let me = std::process::id();
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let mut it = l.split(',').map(str::trim);
        let pid: u32 = it.next()?.parse().ok()?;
        let mib: u64 = it.next()?.parse().ok()?;
        (pid == me).then_some(mib)
    })
}

#[derive(Debug, Default, serde::Serialize)]
struct Cycle {
    cycle: usize,
    graphs: bool,
    ctx_create_ms: f64,
    backend_create_ms: f64,
    nvrtc_compiles_delta: usize,
    load_ms: f64,
    engine_start_ms: f64,
    total_load_ms: f64,
    gen_tokens: usize,
    join_ms: f64,
    teardown_ms: f64,
    release_ms: f64,
    ctx_active_after_join: Option<bool>,
    ctx_active_after_teardown: Option<bool>,
    /// Held by the cudart retain (cuBLAS/cuRAND) until release_primary_context.
    proc_vram_mib_after_teardown: Option<u64>,
    ctx_active_after_release: Option<bool>,
    proc_vram_mib_loaded: Option<u64>,
    proc_vram_mib_after: Option<u64>,
    pinned_after: u64,
    engines_live_after: usize,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn run_cycle(dir: &std::path::Path, cycle: usize, graphs: bool) -> Cycle {
    let mut c = Cycle { cycle, graphs, ..Default::default() };
    let t_total = Instant::now();

    let t = Instant::now();
    let device = new_capturable_cuda_device(0).expect("CUDA device");
    c.ctx_create_ms = ms(t);
    assert_eq!(cuda_primary_ctx_active(0), Some(true), "device creation retains the primary context");

    // First CudaBackend of the process compiles the paged-attention PTX (NVRTC);
    // later ones must hit the process cache.
    let n0 = PAGED_ATTN_NVRTC_COMPILES.load(std::sync::atomic::Ordering::Relaxed);
    let t = Instant::now();
    let backend = CudaBackend::new_with_device(Some(&device), 0).expect("CudaBackend");
    c.backend_create_ms = ms(t);
    c.nvrtc_compiles_delta = PAGED_ATTN_NVRTC_COMPILES.load(std::sync::atomic::Ordering::Relaxed) - n0;
    drop(backend);

    let t = Instant::now();
    let dtype = resolve_serving_dtype(ServingDType::Auto, &device).unwrap();
    let model = load_model_from_safetensors(dir, &device, QuantizationMethod::None, dtype).expect("load tiny_llama");
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    c.load_ms = ms(t);

    let t = Instant::now();
    let handle = EngineHandle::start(
        model,
        tok,
        tiny_llama::EOS_TOKEN_ID,
        device.clone(),
        ServingEngineConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 128,
            num_kv_cache_blocks: Some(32),
            enable_prefix_cache: false,
            enforce_eager: !graphs,
            serving_dtype: ServingDType::Auto,
            max_cuda_graph_batch_size: 4,
            ..ServingEngineConfig::default()
        },
    )
    .expect("engine start");
    c.engine_start_ms = ms(t);
    c.total_load_ms = ms(t_total);
    let live = handle.live_token();

    let mut rx = handle
        .submit(vec![5, 6, 7, 8], SamplingParams { temperature: 0.0, max_tokens: 8, ..SamplingParams::default() })
        .unwrap();
    while let Some(tok) = rx.blocking_recv() {
        assert_ne!(tok.finish_reason, Some(crabinfer_core::serving::sequence::FinishReason::Error));
        c.gen_tokens += 1;
        if tok.finish_reason.is_some() {
            break;
        }
    }
    drop(rx);
    c.proc_vram_mib_loaded = proc_vram_mib();
    let refused = release_primary_context(0).expect_err("release must refuse while an engine is live");
    assert!(refused.contains("still live"), "{refused}");
    assert_eq!(cuda_primary_ctx_active(0), Some(true));

    let t = Instant::now();
    WorkerPool::new(vec![handle]).shutdown_and_join(Duration::from_secs(10)).expect("join");
    c.join_ms = ms(t);
    assert_eq!(live.strong_count(), 0, "engine dropped after join");
    c.ctx_active_after_join = cuda_primary_ctx_active(0);

    // The test's own Device is the last holder; move it in by value.
    let t = Instant::now();
    teardown_on_device(device, ()).expect("teardown_on_device");
    c.teardown_ms = ms(t);
    c.ctx_active_after_teardown = cuda_primary_ctx_active(0);
    c.proc_vram_mib_after_teardown = proc_vram_mib();
    // engines_live() is process-wide: this binary runs one engine at a time.
    let t = Instant::now();
    release_primary_context(0).expect("release_primary_context");
    c.release_ms = ms(t);
    c.ctx_active_after_release = cuda_primary_ctx_active(0);
    malloc_trim_host();
    if c.ctx_active_after_release != Some(false) {
        eprintln!("cycle {cycle}: context survived release; trimming (gate B path)");
        trim_device_memory(0).expect("trim");
    }
    // nvidia-smi lags a little after the context is destroyed.
    std::thread::sleep(Duration::from_millis(300));
    c.proc_vram_mib_after = proc_vram_mib();
    c.pinned_after = PinnedAccountant::global().bytes();
    c.engines_live_after = engines_live();
    eprintln!("cycle {cycle}: {c:?}");
    c
}

// covers: OPS-02
#[test]
fn cuda_lifecycle_probe() {
    // 1. cuda_probe_creates_no_context: the probe itself never retains a context.
    for _ in 0..3 {
        assert_eq!(cuda_primary_ctx_active(0), Some(false), "fresh process: no context");
    }
    trim_device_memory(0).expect("trim is a no-op without a context");
    assert_eq!(release_primary_context(0), Ok(false), "nothing to release");
    assert_eq!(cuda_primary_ctx_active(0), Some(false), "trim / release never create a context");
    let b0_pinned = PinnedAccountant::global().bytes();
    let b0_vram = proc_vram_mib();

    let d = tempfile::tempdir().unwrap();
    tiny_llama::write_tiny_llama(d.path()).unwrap();

    // 2. cuda_ctx_released_after_engine_drop + cuda_reload_cycles: 3 eager cycles,
    //    then one cycle with CUDA graphs captured.
    let mut cycles = Vec::new();
    for i in 1..=3 {
        cycles.push(run_cycle(d.path(), i, false));
    }
    cycles.push(run_cycle(d.path(), 4, true));

    let samples: Vec<GateSample> = cycles
        .iter()
        .map(|c| GateSample {
            cycle: c.cycle,
            ctx_active: c.ctx_active_after_release,
            proc_vram_mib: c.proc_vram_mib_after,
            pinned_bytes: c.pinned_after,
        })
        .collect();
    let all_inactive = cycles.iter().all(|c| c.ctx_active_after_release == Some(false));
    let measured = if all_inactive { ReleaseGate::ContextInactive } else { ReleaseGate::Fallback };
    let verdict = evaluate_gate(measured, b0_pinned, &samples);

    let probe = serde_json::json!({
        "b0_pinned": b0_pinned,
        "b0_proc_vram_mib": b0_vram,
        "inactive_reached": all_inactive,
        "measured_gate": measured.name(),
        "release_gate_const": RELEASE_GATE.name(),
        "verdict_ok": verdict.ok,
        "verdict_reasons": verdict.reasons,
        "cycles": cycles,
    });
    println!("LIFECYCLE_PROBE {probe}");

    assert!(verdict.ok, "release gate {} failed: {:?}", measured.name(), verdict.reasons);
    assert_eq!(RELEASE_GATE, measured, "lifecycle::RELEASE_GATE must match the measured gate");
    for c in &cycles {
        assert_eq!(c.gen_tokens, 8, "cycle {} generated 8 tokens", c.cycle);
        assert_eq!(c.ctx_active_after_join, Some(true), "the test's Device still holds the context after join");
    }
    // PTX cache: only the first backend compiles; reloads are < 50% of the first creation.
    assert_eq!(cycles[0].nvrtc_compiles_delta, 1, "first backend runs NVRTC");
    for c in &cycles[1..] {
        assert_eq!(c.nvrtc_compiles_delta, 0, "cycle {} hit the PTX cache", c.cycle);
        assert!(
            c.backend_create_ms < 0.5 * cycles[0].backend_create_ms,
            "cycle {}: backend {:.1} ms vs first {:.1} ms",
            c.cycle,
            c.backend_create_ms,
            cycles[0].backend_create_ms
        );
    }
}
