//! Engine teardown primitives (17-01, OPS-02).
//!
//! Engine threads are joinable (`EngineHandle::join_slot`,
//! `WorkerPool::shutdown_and_join`), live engines are counted process-wide
//! ([`LiveToken`], [`engines_live`]), the CUDA primary-context state can be read
//! without creating a context ([`cuda_primary_ctx_active`]), and
//! [`teardown_on_device`] drops the last GPU objects on a context-bound thread.
//!
//! Teardown order a server uses (17-04 builds `EngineSlot` on this):
//! 1. drain requests (leases), then `WorkerPool::shutdown_and_join(timeout)`;
//!    the engine (`ServingEngineInner`: model, KV caches, graphs, backend) drops
//!    on its own thread, where the context is current;
//! 2. drop every surviving `EngineHandle` clone (`embed_table` is a GPU tensor);
//! 3. `teardown_on_device(device, rest)` with the last `Device` moved in by value;
//! 4. [`release_primary_context`]: cuBLAS / cuRAND (created by every candle
//!    `CudaDevice`) go through cudart, which keeps its own retain on the primary
//!    context for the life of the process, so dropping every cudarc object never
//!    makes the context inactive (17-01 bisect on the RTX 3060). With no engine
//!    and no pinned host memory left, a primary-context reset destroys it and
//!    later loads re-create it normally;
//! 5. verify `cuda_primary_ctx_active(0) == Some(false)` ([`RELEASE_GATE`]); if the
//!    context survived, [`trim_device_memory`]; then [`malloc_trim_host`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

// ─── Live engine counter ─────────────────────────────────────────────────

static ENGINES_LIVE: AtomicUsize = AtomicUsize::new(0);

/// Proof of life for one `ServingEngineInner`. The engine owns the only strong
/// reference; handles keep a `Weak`, so `strong_count() == 0` means the engine
/// (model, KV caches, backend) has been dropped.
#[derive(Debug)]
pub struct LiveToken {
    _priv: (),
}

impl LiveToken {
    /// Create a token and count one more live engine.
    #[allow(clippy::new_ret_no_self)]
    pub fn new() -> Arc<LiveToken> {
        ENGINES_LIVE.fetch_add(1, Ordering::AcqRel);
        Arc::new(LiveToken { _priv: () })
    }
}

impl Drop for LiveToken {
    fn drop(&mut self) {
        ENGINES_LIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Number of live `ServingEngineInner` instances in this process.
pub fn engines_live() -> usize {
    ENGINES_LIVE.load(Ordering::Acquire)
}

// ─── Thread joins ────────────────────────────────────────────────────────

/// Join slot shared by all clones of one `EngineHandle`.
pub type JoinSlot = Arc<Mutex<Option<JoinHandle<()>>>>;

/// Wait up to `t` for the thread in `slot` to finish, then join it. On timeout
/// the handle stays in the slot (a later call can retry) and an Err is returned.
/// An empty slot (no thread, or already joined) is Ok immediately.
pub(crate) fn join_slot_with_timeout(slot: &Mutex<Option<JoinHandle<()>>>, t: Duration) -> Result<(), String> {
    let deadline = Instant::now() + t;
    loop {
        {
            let mut g = slot.lock().unwrap_or_else(|p| p.into_inner());
            match g.as_ref() {
                None => return Ok(()),
                Some(j) if j.is_finished() => {
                    let j = g.take().expect("checked Some");
                    drop(g);
                    return j.join().map_err(|_| "engine thread panicked".to_string());
                }
                Some(_) => {}
            }
        }
        if Instant::now() >= deadline {
            return Err(format!("engine thread did not exit within {t:?}"));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// How long the last `EngineHandle` drop waits for its engine thread.
pub const ENGINE_DROP_JOIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Owned (through an `Arc`) by every clone of one `EngineHandle`. When the
/// last clone drops, it sets the engine's shutdown flag and joins the engine
/// thread (up to [`ENGINE_DROP_JOIN_TIMEOUT`]).
///
/// The engine thread drops `ServingEngineInner` (model, KV caches, CUDA
/// graphs, cuBLAS handles) itself once it stops. Without this join, dropping
/// the last handle returned while that GPU teardown was still running on a
/// detached thread, and a process that exits right afterwards (a test binary
/// after its last test, the server after `run_server`) ran the CUDA
/// libraries' exit-time teardown concurrently with it: SIGSEGV at exit.
#[derive(Debug)]
pub struct EngineThreadGuard {
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    slot: JoinSlot,
}

impl EngineThreadGuard {
    /// Guard for the engine whose stop flag is `shutdown` and whose thread is
    /// (or will be) in `slot`.
    pub fn new(shutdown: Arc<std::sync::atomic::AtomicBool>, slot: JoinSlot) -> Arc<Self> {
        Arc::new(Self { shutdown, slot })
    }
}

impl Drop for EngineThreadGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Err(e) = join_slot_with_timeout(&self.slot, ENGINE_DROP_JOIN_TIMEOUT) {
            tracing::warn!("last EngineHandle dropped: {e}");
        }
    }
}

/// Join `j` with a timeout. On timeout the handle is dropped (the thread is
/// detached and leaked) and an Err containing "did not exit" is returned.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn join_with_timeout(j: JoinHandle<()>, t: Duration) -> Result<(), String> {
    join_slot_with_timeout(&Mutex::new(Some(j)), t)
}

/// What a server-level teardown observed (17-04 fills and logs it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TeardownReport {
    pub joined: bool,
    pub engines_live_after: usize,
    pub ctx_active_after: Option<bool>,
    pub trimmed: bool,
    pub secs: f64,
}

// ─── Host memory ─────────────────────────────────────────────────────────

/// Return freed glibc heap to the OS (`malloc_trim(0)`); no-op elsewhere.
pub fn malloc_trim_host() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim only walks the allocator's own free lists.
    unsafe {
        libc::malloc_trim(0);
    }
}

// ─── CUDA primary-context probe and trims ────────────────────────────────

#[cfg(feature = "cuda")]
fn cuda_dev(ordinal: i32) -> Option<candle_core::cuda_backend::cudarc::driver::sys::CUdevice> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    // culib() panics when libcuda cannot be loaded; treat that as "unknown".
    std::panic::catch_unwind(|| unsafe {
        if sys::cuInit(0) != sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        let mut dev: sys::CUdevice = 0;
        if sys::cuDeviceGet(&mut dev, ordinal) != sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        Some(dev)
    })
    .ok()
    .flatten()
}

/// Whether the CUDA primary context of device `ordinal` is active (retained by
/// anyone in this process). Never creates a context: it only calls `cuInit`,
/// `cuDeviceGet` and `cuDevicePrimaryCtxGetState`. `None` when the driver is
/// unavailable or a call fails.
#[cfg(feature = "cuda")]
pub fn cuda_primary_ctx_active(ordinal: i32) -> Option<bool> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    let dev = cuda_dev(ordinal)?;
    let (mut flags, mut active) = (0u32, 0i32);
    // SAFETY: plain out-pointers to locals.
    let r = unsafe { sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active) };
    (r == sys::CUresult::CUDA_SUCCESS).then_some(active != 0)
}

/// Non-CUDA builds have no context to probe.
#[cfg(not(feature = "cuda"))]
pub fn cuda_primary_ctx_active(_ordinal: i32) -> Option<bool> {
    None
}

/// Fallback when the context survived teardown: return stream-ordered pool and
/// CUDA-graph memory to the driver (`cuMemPoolTrimTo(default, 0)`,
/// `cuDeviceGraphMemTrim`). Does nothing unless the context is already active.
/// It briefly retains the primary context (Retain / push / sync / trim / pop /
/// Release), so it never creates one and leaves the refcount unchanged.
#[cfg(feature = "cuda")]
pub fn trim_device_memory(ordinal: i32) -> Result<(), String> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    if cuda_primary_ctx_active(ordinal) != Some(true) {
        return Ok(());
    }
    let dev = cuda_dev(ordinal).ok_or("CUDA device unavailable")?;
    let ok = |r: sys::CUresult, what: &str| {
        if r == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(format!("{what} failed: {r:?}"))
        }
    };
    // SAFETY: the context is retained for the whole block and released at the end.
    unsafe {
        let mut ctx: sys::CUcontext = std::ptr::null_mut();
        ok(sys::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
        let mut res = ok(sys::cuCtxPushCurrent_v2(ctx), "cuCtxPushCurrent");
        if res.is_ok() {
            res = ok(sys::cuCtxSynchronize(), "cuCtxSynchronize");
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            if res.is_ok() {
                res = ok(sys::cuDeviceGetDefaultMemPool(&mut pool, dev), "cuDeviceGetDefaultMemPool");
            }
            if res.is_ok() {
                res = ok(sys::cuMemPoolTrimTo(pool, 0), "cuMemPoolTrimTo");
            }
            if res.is_ok() {
                res = ok(sys::cuDeviceGraphMemTrim(dev), "cuDeviceGraphMemTrim");
            }
            let mut popped: sys::CUcontext = std::ptr::null_mut();
            let _ = sys::cuCtxPopCurrent_v2(&mut popped);
        }
        let rel = ok(sys::cuDevicePrimaryCtxRelease_v2(dev), "cuDevicePrimaryCtxRelease");
        res.and(rel)
    }
}

/// Non-CUDA builds have nothing to trim.
#[cfg(not(feature = "cuda"))]
pub fn trim_device_memory(_ordinal: i32) -> Result<(), String> {
    Ok(())
}

/// Destroy the primary context of device `ordinal` once nothing in the process
/// uses it (`cuDevicePrimaryCtxReset_v2`). Needed because cudart (used by
/// cuBLAS and cuRAND inside every candle `CudaDevice`) holds its own retain
/// that no Rust drop releases.
///
/// Call it only after `shutdown_and_join` and `teardown_on_device`, when the
/// caller knows that no `Device`, tensor, backend or model on this device is
/// alive anywhere in the process (another subsystem's GPU objects would be
/// invalidated). Refuses with Err while `engines_live() > 0` or pinned host
/// memory is still registered. Returns Ok(true) if an active context was
/// destroyed, Ok(false) if none was active.
#[cfg(feature = "cuda")]
pub fn release_primary_context(ordinal: i32) -> Result<bool, String> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    if cuda_primary_ctx_active(ordinal) != Some(true) {
        return Ok(false);
    }
    let live = engines_live();
    if live > 0 {
        return Err(format!("{live} engine(s) still live; refusing to reset the CUDA context"));
    }
    let pinned = crate::serving::swap::PinnedAccountant::global().bytes();
    if pinned > 0 {
        return Err(format!("{pinned} pinned host bytes still registered; refusing to reset the CUDA context"));
    }
    let dev = cuda_dev(ordinal).ok_or("CUDA device unavailable")?;
    // SAFETY: the caller guarantees no CUDA object of this device is alive.
    let r = unsafe {
        let _ = sys::cuCtxSetCurrent(std::ptr::null_mut());
        sys::cuDevicePrimaryCtxReset_v2(dev)
    };
    if r != sys::CUresult::CUDA_SUCCESS {
        return Err(format!("cuDevicePrimaryCtxReset: {r:?}"));
    }
    Ok(cuda_primary_ctx_active(ordinal) == Some(false))
}

/// Non-CUDA builds have no context to release.
#[cfg(not(feature = "cuda"))]
pub fn release_primary_context(_ordinal: i32) -> Result<bool, String> {
    Ok(false)
}

/// Drop `value` and then `device` on the calling thread, with the device's CUDA
/// context bound to it.
///
/// Takes the Device BY VALUE. CUDA: clone the `Arc<CudaContext>` out of the
/// device, `bind_to_thread()`, synchronize the stream, `drop(value)`,
/// `drop(device)`, `cuCtxSynchronize`, then drop the context Arc LAST (so the
/// primary-context release is the final step). CPU: drop(value), drop(device).
/// All drops happen on the calling thread. The drops always run; the first
/// driver error (bind / sync) is returned afterwards.
pub fn teardown_on_device<T>(device: candle_core::Device, value: T) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    if let candle_core::Device::Cuda(d) = &device {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let stream = d.cuda_stream();
        let ctx = stream.context().clone();
        let mut res = ctx.bind_to_thread().map_err(|e| format!("bind_to_thread: {e}"));
        if res.is_ok() {
            res = stream.synchronize().map_err(|e| format!("stream sync: {e}"));
        }
        drop(stream);
        drop(value);
        drop(device);
        // SAFETY: the context is current on this thread (bound above) and alive (ctx).
        let r = unsafe { sys::cuCtxSynchronize() };
        if res.is_ok() && r != sys::CUresult::CUDA_SUCCESS {
            res = Err(format!("cuCtxSynchronize: {r:?}"));
        }
        drop(ctx);
        // The context may be destroyed now; do not leave a stale handle current.
        // SAFETY: setting a null current context is always valid.
        unsafe {
            let _ = sys::cuCtxSetCurrent(std::ptr::null_mut());
        }
        return res;
    }
    drop(value);
    drop(device);
    Ok(())
}

// ─── Release gate ────────────────────────────────────────────────────────

/// The VRAM-release gate in force for Phase 17 (set from the 17-01 probe on the
/// RTX 3060; 17-04 and 17-05 read it).
///
/// Gate A is reached with the full order in the module docs (join, teardown_on_device,
/// release_primary_context); without the release step the cudart retain keeps
/// the context active (~118 MiB per process on the 3060).
///
/// - **Gate A (context_inactive):** after every unload `cuda_primary_ctx_active(0) == Some(false)` and pinned bytes == B0 (the pre-first-load PinnedAccountant value). The server PID is absent from `nvidia-smi --query-compute-apps`.
/// - **Gate B (fallback):** `B_ctx` = per-process VRAM (nvidia-smi `--query-compute-apps=pid,used_memory` for this PID, MiB) measured after the FIRST unload. For cycles 2..N: per-process VRAM <= B_ctx + 64 MiB, the least-squares slope of per-process VRAM over cycles 2..N < 16 MiB/cycle, and pinned bytes == B0 after every unload. Gate B is reported as `OPS-02 partial` (VRAM is stable but not back to the pre-load baseline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseGate {
    /// Gate A.
    ContextInactive,
    /// Gate B (OPS-02 partial).
    Fallback,
}

impl ReleaseGate {
    /// Metric / log label: "context_inactive" | "fallback".
    pub fn name(&self) -> &'static str {
        match self {
            ReleaseGate::ContextInactive => "context_inactive",
            ReleaseGate::Fallback => "fallback",
        }
    }
}

/// Gate in force: the 17-01 probe (tests/lifecycle_cuda.rs) reached an inactive
/// primary context after every teardown + `release_primary_context` cycle on the
/// RTX 3060, eager and graph-captured (`GATE: A`).
pub const RELEASE_GATE: ReleaseGate = ReleaseGate::ContextInactive;

/// Gate B tolerance over B_ctx (MiB).
pub const GATE_B_VRAM_TOL_MIB: u64 = 64;
/// Gate B maximum least-squares slope over cycles 2..N (MiB/cycle, exclusive).
pub const GATE_B_MAX_SLOPE_MIB: f64 = 16.0;

/// One post-unload measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct GateSample {
    /// 1-based cycle number.
    pub cycle: usize,
    /// `cuda_primary_ctx_active(0)` after the unload.
    pub ctx_active: Option<bool>,
    /// Per-process VRAM from nvidia-smi compute-apps; `None` = PID not listed.
    pub proc_vram_mib: Option<u64>,
    /// `PinnedAccountant::global().bytes()` after the unload.
    pub pinned_bytes: u64,
}

/// Result of [`evaluate_gate`].
#[derive(Debug, Clone, PartialEq)]
pub struct GateVerdict {
    pub ok: bool,
    /// True for gate B (OPS-02 partial).
    pub partial: bool,
    pub reasons: Vec<String>,
}

/// Least-squares slope of `ys` over `xs` (0 for fewer than two points).
fn ls_slope(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len() as f64;
    if pts.len() < 2 {
        return 0.0;
    }
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if sxx == 0.0 {
        return 0.0;
    }
    pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / sxx
}

/// Evaluate the release gate over post-unload samples (cycle order). Pure; 17-05's
/// Python mirror is self-tested against the same cases.
///
/// Gate A: every sample has `ctx_active == Some(false)`, no per-process VRAM
/// entry (`proc_vram_mib == None`) and `pinned_bytes == b0_pinned`.
/// Gate B: `B_ctx = samples[0].proc_vram_mib` (None = 0, process absent); for
/// samples[1..]: VRAM <= B_ctx + 64 MiB and LS slope < 16 MiB/cycle; pinned ==
/// b0 for every sample. Empty `samples` fail both gates.
pub fn evaluate_gate(gate: ReleaseGate, b0_pinned: u64, samples: &[GateSample]) -> GateVerdict {
    let mut reasons = Vec::new();
    if samples.is_empty() {
        reasons.push("no samples".to_string());
    }
    for s in samples {
        if s.pinned_bytes != b0_pinned {
            reasons.push(format!("cycle {}: pinned {} != baseline {}", s.cycle, s.pinned_bytes, b0_pinned));
        }
    }
    match gate {
        ReleaseGate::ContextInactive => {
            for s in samples {
                if s.ctx_active != Some(false) {
                    reasons.push(format!("cycle {}: CUDA context active = {:?}", s.cycle, s.ctx_active));
                }
                if let Some(v) = s.proc_vram_mib {
                    reasons.push(format!("cycle {}: process still listed by nvidia-smi ({v} MiB)", s.cycle));
                }
            }
        }
        ReleaseGate::Fallback => {
            if let Some(first) = samples.first() {
                let b_ctx = first.proc_vram_mib.unwrap_or(0);
                let rest = &samples[1..];
                for s in rest {
                    let v = s.proc_vram_mib.unwrap_or(0);
                    if v > b_ctx + GATE_B_VRAM_TOL_MIB {
                        reasons.push(format!(
                            "cycle {}: per-process VRAM {v} MiB > B_ctx {b_ctx} + {GATE_B_VRAM_TOL_MIB} MiB",
                            s.cycle
                        ));
                    }
                }
                let pts: Vec<(f64, f64)> =
                    rest.iter().map(|s| (s.cycle as f64, s.proc_vram_mib.unwrap_or(0) as f64)).collect();
                let slope = ls_slope(&pts);
                if slope >= GATE_B_MAX_SLOPE_MIB {
                    reasons.push(format!(
                        "per-process VRAM slope {slope:.1} MiB/cycle >= {GATE_B_MAX_SLOPE_MIB} over cycles 2..N"
                    ));
                }
            }
        }
    }
    GateVerdict { ok: reasons.is_empty(), partial: gate == ReleaseGate::Fallback, reasons }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    use crate::serving::models::ModelRunner;
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::sequence::SamplingParams;
    use crate::serving::testing::tiny_llama;
    use crate::serving::worker_pool::WorkerPool;
    use candle_core::{DType, Device};
    use tokenizers::Tokenizer;

    #[test]
    fn live_token_counts() {
        // Other tests create engines in parallel: only check our own token's effect
        // via a Weak, and that the global counter is at least our contribution.
        let t = LiveToken::new();
        assert!(engines_live() >= 1);
        let w = Arc::downgrade(&t);
        assert_eq!(w.strong_count(), 1);
        drop(t);
        assert_eq!(w.strong_count(), 0);
    }

    #[test]
    fn join_timeout_reports_did_not_exit() {
        let j = std::thread::spawn(|| std::thread::sleep(Duration::from_secs(5)));
        let t0 = Instant::now();
        let e = join_with_timeout(j, Duration::from_millis(100)).unwrap_err();
        assert!(e.contains("did not exit"), "{e}");
        assert!(t0.elapsed() < Duration::from_secs(2));
        let j = std::thread::spawn(|| {});
        join_with_timeout(j, Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn join_slot_timeout_keeps_handle() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let slot: JoinSlot = Arc::new(Mutex::new(Some(std::thread::spawn(move || {
            let _ = rx.recv();
        }))));
        assert!(join_slot_with_timeout(&slot, Duration::from_millis(50)).is_err());
        assert!(slot.lock().unwrap().is_some(), "handle stays for a retry");
        drop(tx);
        join_slot_with_timeout(&slot, Duration::from_secs(5)).unwrap();
        assert!(slot.lock().unwrap().is_none());
        // Empty slot: Ok immediately.
        join_slot_with_timeout(&slot, Duration::ZERO).unwrap();
    }

    #[test]
    fn cpu_teardown_drops_value_and_device() {
        let v = Arc::new(());
        let w = Arc::downgrade(&v);
        teardown_on_device(Device::Cpu, v).unwrap();
        assert_eq!(w.strong_count(), 0);
        malloc_trim_host();
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_build_has_no_context_probe() {
        assert_eq!(cuda_primary_ctx_active(0), None);
        trim_device_memory(0).unwrap();
        assert_eq!(release_primary_context(0), Ok(false));
    }

    // ── release gate (pure) ──

    fn s(cycle: usize, ctx: Option<bool>, vram: Option<u64>, pinned: u64) -> GateSample {
        GateSample { cycle, ctx_active: ctx, proc_vram_mib: vram, pinned_bytes: pinned }
    }

    #[test]
    fn gate_a_pass() {
        let v = evaluate_gate(ReleaseGate::ContextInactive, 0, &[s(1, Some(false), None, 0), s(2, Some(false), None, 0)]);
        assert!(v.ok && !v.partial, "{v:?}");
    }

    #[test]
    fn gate_a_fail_ctx_active() {
        let v = evaluate_gate(ReleaseGate::ContextInactive, 0, &[s(1, Some(false), None, 0), s(2, Some(true), Some(300), 0)]);
        assert!(!v.ok);
        assert!(v.reasons.iter().any(|r| r.contains("context active")), "{v:?}");
        let v = evaluate_gate(ReleaseGate::ContextInactive, 0, &[s(1, None, None, 0)]);
        assert!(!v.ok, "unknown ctx state fails gate A");
    }

    #[test]
    fn gate_b_pass() {
        let samples = [s(1, Some(true), Some(310), 0), s(2, Some(true), Some(320), 0), s(3, Some(true), Some(318), 0), s(4, Some(true), Some(322), 0)];
        let v = evaluate_gate(ReleaseGate::Fallback, 0, &samples);
        assert!(v.ok && v.partial, "{v:?}");
    }

    #[test]
    fn gate_b_fail_over_tolerance() {
        let samples = [s(1, Some(true), Some(300), 0), s(2, Some(true), Some(300), 0), s(3, Some(true), Some(365), 0)];
        let v = evaluate_gate(ReleaseGate::Fallback, 0, &samples);
        assert!(!v.ok);
        assert!(v.reasons.iter().any(|r| r.contains("> B_ctx")), "{v:?}");
        // Exactly +64 is still within tolerance (slope aside).
        let samples = [s(1, Some(true), Some(300), 0), s(2, Some(true), Some(364), 0), s(3, Some(true), Some(364), 0)];
        assert!(evaluate_gate(ReleaseGate::Fallback, 0, &samples).ok);
    }

    #[test]
    fn gate_b_fail_slope() {
        // All within B_ctx + 64, but growing 20 MiB/cycle over cycles 2..4.
        let samples = [s(1, Some(true), Some(300), 0), s(2, Some(true), Some(300), 0), s(3, Some(true), Some(320), 0), s(4, Some(true), Some(340), 0)];
        let v = evaluate_gate(ReleaseGate::Fallback, 0, &samples);
        assert!(!v.ok);
        assert!(v.reasons.iter().any(|r| r.contains("slope")), "{v:?}");
    }

    #[test]
    fn gate_pinned_mismatch_fails_both() {
        let a = evaluate_gate(ReleaseGate::ContextInactive, 0, &[s(1, Some(false), None, 4096)]);
        let b = evaluate_gate(ReleaseGate::Fallback, 0, &[s(1, Some(true), Some(300), 0), s(2, Some(true), Some(300), 4096)]);
        assert!(!a.ok && !b.ok);
        assert!(a.reasons.iter().chain(&b.reasons).all(|r| r.contains("pinned")), "{a:?} {b:?}");
        assert!(!evaluate_gate(ReleaseGate::Fallback, 0, &[]).ok);
        assert_eq!(ReleaseGate::ContextInactive.name(), "context_inactive");
        assert_eq!(ReleaseGate::Fallback.name(), "fallback");
    }

    // ── engine threads (CPU, tiny_llama) ──

    /// WordLevel tokenizer covering the fixture vocab.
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

    fn cfg() -> ServingEngineConfig {
        ServingEngineConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 64,
            num_kv_cache_blocks: Some(128),
            enforce_eager: true,
            ..ServingEngineConfig::default()
        }
    }

    fn model(dir: &std::path::Path) -> Box<dyn ModelRunner> {
        tiny_llama::write_tiny_llama(dir).unwrap();
        load_model_from_safetensors(dir, &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap()
    }

    fn start(dir: &std::path::Path) -> EngineHandle {
        EngineHandle::start(model(dir), tokenizer(), u32::MAX, Device::Cpu, cfg()).unwrap()
    }

    fn greedy(max_tokens: usize) -> SamplingParams {
        SamplingParams { temperature: 0.0, max_tokens, ..SamplingParams::default() }
    }

    #[test]
    fn engine_joined_after_shutdown_and_join() {
        let d = tempfile::tempdir().unwrap();
        let handle = start(d.path());
        let w = handle.live_token();
        assert_eq!(w.strong_count(), 1, "engine alive while running");
        let mut rx = handle.submit(vec![1, 2, 3], greedy(4)).unwrap();
        let mut n = 0;
        while let Some(t) = rx.blocking_recv() {
            n += 1;
            if t.finish_reason.is_some() {
                break;
            }
        }
        assert_eq!(n, 4);
        WorkerPool::new(vec![handle]).shutdown_and_join(Duration::from_secs(10)).unwrap();
        assert_eq!(w.strong_count(), 0, "ServingEngineInner dropped");
    }

    #[test]
    fn shutdown_while_streaming_ends_stream() {
        let d = tempfile::tempdir().unwrap();
        let handle = start(d.path());
        let w = handle.live_token();
        let mut rx = handle.submit(vec![1, 2, 3], greedy(900)).unwrap();
        // Wait for the stream to start, then unload under it.
        rx.blocking_recv().expect("first token");
        let t0 = Instant::now();
        WorkerPool::new(vec![handle]).shutdown_and_join(Duration::from_secs(10)).unwrap();
        assert!(t0.elapsed() < Duration::from_secs(10));
        assert_eq!(w.strong_count(), 0);
        // The sender dropped with the engine: the receiver drains and ends.
        let mut rest = 0;
        while rx.blocking_recv().is_some() {
            rest += 1;
        }
        assert!(rest < 900);
    }

    #[test]
    fn clones_share_join_slot() {
        let d = tempfile::tempdir().unwrap();
        let handle = start(d.path());
        let w = handle.live_token();
        let c = handle.clone();
        assert!(Arc::ptr_eq(&handle.join_slot(), &c.join_slot()));
        assert!(handle.join_slot().lock().unwrap().is_some());
        WorkerPool::new(vec![handle]).shutdown_and_join(Duration::from_secs(10)).unwrap();
        // The surviving clone does not keep the engine alive (it only holds a
        // Weak and a sender), but it does keep `embed_table` (a device tensor on
        // GPU builds): the server must drop all clones (17-04 leases).
        assert_eq!(w.strong_count(), 0);
        assert!(c.join_slot().lock().unwrap().is_none(), "joined through the shared slot");
        drop(c);
    }

    /// Dropping the last handle stops and joins the engine thread, so the
    /// engine (on GPU: model, KV, cuBLAS) is gone when the drop returns; a
    /// process exiting right after must not race its teardown (dbg: SIGSEGV
    /// in cublasDestroy vs libcudart __cxa_finalize). Earlier clones do not.
    #[test]
    fn last_handle_drop_joins_engine() {
        let d = tempfile::tempdir().unwrap();
        let handle = start(d.path());
        let w = handle.live_token();
        let slot = handle.join_slot();
        let c = handle.clone();
        drop(handle);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(w.strong_count(), 1, "a surviving clone keeps the engine running");
        let mut rx = c.submit(vec![1, 2, 3], greedy(2)).unwrap();
        while let Some(t) = rx.blocking_recv() {
            if t.finish_reason.is_some() {
                break;
            }
        }
        drop(c);
        assert_eq!(w.strong_count(), 0, "engine dropped before the last handle drop returned");
        assert!(slot.lock().unwrap().is_none(), "engine thread joined");
    }

    #[test]
    fn build_engine_has_empty_join_slot() {
        let d = tempfile::tempdir().unwrap();
        let (eng, handle) =
            EngineHandle::build_engine(model(d.path()), tokenizer(), u32::MAX, Device::Cpu, cfg(), None).unwrap();
        assert!(handle.join_slot().lock().unwrap().is_none());
        let w = handle.live_token();
        assert_eq!(w.strong_count(), 1);
        WorkerPool::new(vec![handle]).shutdown_and_join(Duration::ZERO).unwrap();
        drop(eng);
        assert_eq!(w.strong_count(), 0);
    }

    #[test]
    fn pool_live_tokens_cover_workers() {
        let d = tempfile::tempdir().unwrap();
        let pool = WorkerPool::new(vec![start(d.path()), start(d.path())]);
        let tokens = pool.live_tokens();
        assert_eq!(tokens.len(), 2);
        assert!(tokens.iter().all(|w| w.strong_count() == 1));
        pool.shutdown_and_join(Duration::from_secs(10)).unwrap();
        assert!(tokens.iter().all(|w| w.strong_count() == 0));
    }
}
