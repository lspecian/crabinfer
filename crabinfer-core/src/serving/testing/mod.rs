//! Test fixtures for the serving stack (available under `cfg(test)` or the
//! `test-fixtures` feature). Nothing here is used at runtime.

pub mod tiny_moe;
pub mod tiny_llama;
pub mod tiny_mimo;
pub mod qwen2_real;
pub mod gguf_real;
pub mod tiny_qwen_moe;
pub mod tiny_qwen_moe_gguf;
pub mod tiny_qwen4_gguf;
/// Tiny Qwen4 mmproj (clip / qwen3vl_merger) GGUF for the vision encoder (23-11).
pub mod tiny_qwen4_mmproj;
pub mod offload_fixtures;
pub mod golden;
/// Engine-level Metal tests (20-03 recompute preemption; 20-04 parity).
#[cfg(test)]
mod metal_engine;
/// Real Qwen4-35B-A3B on Metal vs llama.cpp (23-07; `#[ignore]`d, `real_qwen4_*`).
#[cfg(all(test, feature = "metal"))]
mod qwen4_real;

/// The single in-process lock for CUDA tests and for any test that asserts on the
/// process-wide `PinnedAccountant::global()` gauge. `flock /tmp/crabinfer-gpu.lock`
/// serializes across processes; this serializes test threads within one binary.
/// Poison-tolerant: a test that panics while holding it does not fail later tests.
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod lock_tests {
    #[test]
    fn gpu_test_lock_poison_tolerant() {
        let h = std::thread::spawn(|| {
            let _g = super::gpu_test_lock();
            panic!("poison the lock on purpose");
        });
        assert!(h.join().is_err());
        let _g = super::gpu_test_lock();
        drop(_g);
        let _g2 = super::gpu_test_lock();
    }
}
/// The Metal device for in-crate `metal_*` tests, or `None` when there is no
/// Apple GPU. Panics instead of returning `None` when
/// `CRABINFER_REQUIRE_METAL=1` (same contract as `tests/common/metal.rs::require_metal`).
#[cfg(all(test, feature = "metal"))]
pub(crate) fn metal_test_device() -> Option<candle_core::Device> {
    let required = std::env::var("CRABINFER_REQUIRE_METAL").is_ok_and(|v| v == "1");
    match candle_core::Device::new_metal(0) {
        Ok(d) => Some(d),
        Err(e) => {
            if required {
                panic!("CRABINFER_REQUIRE_METAL=1 but no Metal device: {e:?}");
            }
            None
        }
    }
}

/// Device and dtype for the engine-level speculative suites (`draft::`).
///
/// CPU F32 unless `CRABINFER_TEST_DEVICE=cuda` (15-06), which re-runs the
/// same suites on the GPU: `CRABINFER_TEST_DTYPE=f32|bf16` (default f32)
/// and `CRABINFER_TEST_GRAPHS=1` to enable CUDA graphs (decode and verify
/// replays, lazily captured). All models/KV of one process share ONE
/// capturable device; run GPU mode with `--test-threads=1` so a capture is
/// never interleaved with another test's launches on that stream.
///
/// `CRABINFER_TEST_DEVICE=metal` (22-03, feature `metal`) runs them on one
/// shared Metal device per process, F32 by default or F16 with
/// `CRABINFER_TEST_DTYPE=f16`; graphs are always off. A per-thread override
/// ([`with_suite_device`]) takes precedence over the environment (named
/// `metal_*` tests use it; tests never `set_var`).
#[cfg(test)]
pub(crate) fn suite_device() -> (candle_core::Device, candle_core::DType, bool) {
    use candle_core::{DType, Device};
    if let Some((d, dt)) = SUITE_DEVICE_OVERRIDE.with(|o| o.borrow().clone()) {
        return (d, dt, false);
    }
    if std::env::var("CRABINFER_TEST_DEVICE").is_ok_and(|v| v == "metal") {
        #[cfg(feature = "metal")]
        {
            let dev = suite_metal_device().expect("CRABINFER_TEST_DEVICE=metal but no Metal device");
            let dtype = match std::env::var("CRABINFER_TEST_DTYPE").as_deref() {
                Ok("f16") => DType::F16,
                _ => DType::F32,
            };
            return (dev, dtype, false);
        }
        #[allow(unreachable_code)]
        {
            panic!("CRABINFER_TEST_DEVICE=metal needs the `metal` feature")
        }
    }
    let want_cuda = std::env::var("CRABINFER_TEST_DEVICE").is_ok_and(|v| v == "cuda");
    if !want_cuda {
        return (Device::Cpu, DType::F32, false);
    }
    #[cfg(feature = "cuda")]
    {
        let _ = Device::Cpu;
        let dev = cuda_test_device().expect("CRABINFER_TEST_DEVICE=cuda but no CUDA device");
        let dtype = match std::env::var("CRABINFER_TEST_DTYPE").as_deref() {
            Ok("bf16") => DType::BF16,
            _ => DType::F32,
        };
        let graphs = std::env::var("CRABINFER_TEST_GRAPHS").is_ok_and(|v| v == "1");
        return (dev, dtype, graphs);
    }
    #[allow(unreachable_code)]
    {
        panic!("CRABINFER_TEST_DEVICE=cuda needs the `cuda` feature")
    }
}

#[cfg(test)]
thread_local! {
    /// Per-thread `suite_device()` override (see [`with_suite_device`]).
    static SUITE_DEVICE_OVERRIDE: std::cell::RefCell<Option<(candle_core::Device, candle_core::DType)>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `suite_device()` returning `(dev, dtype, false)` on this
/// thread (restored afterwards, also on panic). Fixtures, engines and
/// `step_once` all run on the test thread, so this covers the whole body.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_suite_device<R>(dev: candle_core::Device, dtype: candle_core::DType, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<(candle_core::Device, candle_core::DType)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            SUITE_DEVICE_OVERRIDE.with(|o| *o.borrow_mut() = prev);
        }
    }
    let prev = SUITE_DEVICE_OVERRIDE.with(|o| o.borrow_mut().replace((dev, dtype)));
    let _restore = Restore(prev);
    f()
}

/// The one Metal device `suite_device()` shares per process in
/// `CRABINFER_TEST_DEVICE=metal` mode.
#[cfg(all(test, feature = "metal"))]
fn suite_metal_device() -> Option<candle_core::Device> {
    static DEV: std::sync::OnceLock<Option<candle_core::Device>> = std::sync::OnceLock::new();
    DEV.get_or_init(|| candle_core::Device::new_metal(0).ok()).clone()
}

/// The shared capturable CUDA device (same one `suite_device` returns in
/// GPU mode), or `None` when there is no CUDA device.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn cuda_test_device() -> Option<candle_core::Device> {
    static DEV: std::sync::OnceLock<Option<candle_core::Device>> = std::sync::OnceLock::new();
    DEV.get_or_init(|| crate::serving::cuda_graphs::new_capturable_cuda_device(0).ok()).clone()
}

/// Serving dtype matching `suite_device()`'s dtype (the engine's KV cache
/// dtype follows it; `Auto` would pick BF16 KV on sm_80+ even for F32).
#[cfg(test)]
pub(crate) fn suite_serving_dtype() -> crate::serving::quantization::ServingDType {
    use crate::serving::quantization::ServingDType;
    match suite_device().1 {
        candle_core::DType::BF16 => ServingDType::BF16,
        candle_core::DType::F16 => ServingDType::F16,
        _ => ServingDType::F32,
    }
}

/// GPU BF16 near-tie bound (logprob gap = logit gap, nats) for the
/// speculative equivalence suites (15-06 tolerance policy). Measured on the
/// 3060 (`bf16_verify_vs_decode_logit_drift`): verify rows (GEMM M = R or
/// padded 8) drift <= 1e-5 from 1-row decode, but a decode row computed
/// inside a mixed chunked-prefill batch (prefill attention path over the
/// BF16 KV cache) drifts up to 0.046. Spec and spec-off runs co-schedule
/// different rows with prefill chunks, so either run can carry that drift;
/// a flip is accepted only below 2 x the worst drift, rounded up.
#[cfg(test)]
pub(crate) const BF16_NEAR_TIE_NATS: f32 = 0.125;
