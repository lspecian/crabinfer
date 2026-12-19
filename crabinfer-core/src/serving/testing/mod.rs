//! Test fixtures for the serving stack (available under `cfg(test)` or the
//! `test-fixtures` feature). Nothing here is used at runtime.

pub mod tiny_moe;
pub mod tiny_llama;
pub mod tiny_mimo;
pub mod qwen2_real;
pub mod gguf_real;
pub mod tiny_qwen_moe;
pub mod offload_fixtures;
pub mod golden;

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
