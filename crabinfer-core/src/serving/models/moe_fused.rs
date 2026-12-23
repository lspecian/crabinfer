//! `FusedHalf` expert executor: stacked bf16/f16 experts through the candle
//! fork's WMMA grouped GEMM (`candle_nn::moe::moe_gemm`), zero host syncs per
//! layer.
//!
//! Pipeline per routing chunk (12-RESEARCH Pattern 2):
//! 1. `gu = moe_gemm(x, gate_up[E,2I,H], None, sorted_slots, sorted_expert_ids, k)`
//!    -> `[T*k, 2I]`; with no weights and `topk = k` the kernel reads input row
//!    `slot / k`, so `x` is never replicated.
//! 2. `act = silu(gu[:, :I]) * gu[:, I:]` via the backend's fused kernel.
//! 3. `y = moe_gemm(act, down[E,H,I], Some(topk_w), .., topk = 1)` -> `[T*k, H]`
//!    (routing weights applied in f32 inside the kernel, row `slot`).
//! 4. `y.reshape(T, k, H).sum(1)` (accumulated in f32), cast back to `x`'s dtype.
//!
//! Only `RoutePlan` device tensors are used; `plan.host()` is never called, so
//! `MoeStats::host_syncs` stays 0. The fork's `moe_gemm_wmma` computes expert
//! offsets with its custom single-block scan for every call (fork commit
//! "moe_wmma: use light expert offsets for prefill"), so prefill does not hit
//! thrust's stream-synchronizing `inclusive_scan`; that scan supports at most
//! 1024 experts and has no limit on `T*k`.
//!
//! Raw-pointer kernels (moe_gemm, fused_silu_mul) ignore the layout's start
//! offset (Pitfall 1): every tensor handed to them goes through
//! [`fresh`](super::moe::fresh).
//!
//! `Auto` uses this executor on CUDA for dense bf16/f16 experts with
//! `H % 8 == 0`, `I % 8 == 0` and `E <= 1024`; otherwise [`try_build`] returns
//! the reason and `Auto` falls through (an explicit
//! `CRABINFER_MOE_EXECUTOR=fused_half` fails at load with that reason).

use std::sync::Arc;

use candle_core::Device;

use super::moe::{ExpertExecutor, ExpertWeights, RouterConfig};

/// Largest expert count the fork's light offset scan supports (one block).
#[cfg(feature = "cuda")]
pub(crate) const MAX_FUSED_EXPERTS: usize = 1024;

/// Build the FusedHalf executor, or explain why it is unavailable.
///
/// Experts are stacked on the CPU and uploaded once: `gate_up` `[E, 2I, H]`
/// (per expert `cat([gate, up], 0)`) and `down` `[E, H, I]`. GPU-resident
/// inputs are copied to the host first; the caller's per-expert tensors are
/// not retained, so they are freed when the caller drops `experts`.
#[cfg(feature = "cuda")]
pub(crate) fn try_build(
    experts: &ExpertWeights,
    cfg: &RouterConfig,
    device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    cuda_impl::FusedHalfExecutor::build(experts, cfg, device).map(|e| Arc::new(e) as Arc<dyn ExpertExecutor>)
}

/// Non-CUDA builds have no `moe_gemm`.
#[cfg(not(feature = "cuda"))]
pub(crate) fn try_build(
    _experts: &ExpertWeights,
    _cfg: &RouterConfig,
    _device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    Err("cuda feature disabled".to_string())
}

#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(crate) use cuda_impl::FusedHalfExecutor;

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::{DType, Device, Result, Tensor};
    use candle_nn::moe::moe_gemm;

    use super::MAX_FUSED_EXPERTS;
    use crate::serving::models::moe::{fresh, ExecutorKind, ExpertExecutor, ExpertWeights, RoutePlan, RouterConfig};
    use crate::serving::models::ForwardContext;

    /// Stacked half-precision experts on one CUDA device.
    pub(crate) struct FusedHalfExecutor {
        /// `[E, 2I, H]`: rows `0..I` gate, `I..2I` up.
        gate_up: Tensor,
        /// `[E, H, I]`.
        down: Tensor,
        num_experts: usize,
        hidden: usize,
        inter: usize,
        dtype: DType,
    }

    fn stack_cpu(ts: Vec<Tensor>) -> std::result::Result<Tensor, String> {
        Tensor::stack(&ts, 0).map_err(|e| format!("stacking experts: {e}"))
    }

    impl FusedHalfExecutor {
        pub(crate) fn build(
            experts: &ExpertWeights,
            cfg: &RouterConfig,
            device: &Device,
        ) -> std::result::Result<Self, String> {
            if !device.is_cuda() {
                return Err("device is not CUDA".to_string());
            }
            let (gate, up, down) = match experts {
                ExpertWeights::Dense { gate, up, down } => (gate, up, down),
                ExpertWeights::Quantized(_) => {
                    return Err("quantized experts (fused_half needs dense bf16/f16)".to_string())
                }
                ExpertWeights::GgufStacked { .. } => {
                    return Err("GGUF stacked experts (fused_half needs dense bf16/f16)".to_string())
                }
            };
            let e = gate.len();
            if e == 0 || up.len() != e || down.len() != e {
                return Err(format!(
                    "expert counts gate {} / up {} / down {} invalid",
                    gate.len(),
                    up.len(),
                    down.len()
                ));
            }
            if e != cfg.num_experts {
                return Err(format!("{e} experts loaded, router expects {}", cfg.num_experts));
            }
            if e > MAX_FUSED_EXPERTS {
                return Err(format!("{e} experts > {MAX_FUSED_EXPERTS} (moe_gemm offset scan limit)"));
            }
            let dtype = gate[0].dtype();
            if !matches!(dtype, DType::BF16 | DType::F16) {
                return Err(format!("expert dtype {dtype:?} (fused_half needs bf16/f16)"));
            }
            let (i, h) = gate[0].dims2().map_err(|e| format!("gate_proj shape: {e}"))?;
            for x in 0..e {
                let ok = gate[x].dims() == [i, h]
                    && up[x].dims() == [i, h]
                    && down[x].dims() == [h, i]
                    && gate[x].dtype() == dtype
                    && up[x].dtype() == dtype
                    && down[x].dtype() == dtype;
                if !ok {
                    return Err(format!(
                        "expert {x}: shapes/dtypes differ from expert 0 (gate {:?} {:?}, up {:?} {:?}, down {:?} {:?})",
                        gate[x].dims(),
                        gate[x].dtype(),
                        up[x].dims(),
                        up[x].dtype(),
                        down[x].dims(),
                        down[x].dtype()
                    ));
                }
            }
            if h % 8 != 0 || i % 8 != 0 {
                return Err(format!("moe_gemm needs K % 8 == 0 (hidden {h}, moe intermediate {i})"));
            }

            // Stack on the host, then one upload per stacked tensor (Pitfall 7).
            let to_cpu = |t: &Tensor| t.to_device(&Device::Cpu).map_err(|e| format!("expert to host: {e}"));
            let mut gu = Vec::with_capacity(e);
            for x in 0..e {
                let g = to_cpu(&gate[x])?;
                let u = to_cpu(&up[x])?;
                gu.push(Tensor::cat(&[&g, &u], 0).map_err(|e| format!("cat gate/up: {e}"))?);
            }
            let gate_up = stack_cpu(gu)?;
            let gate_up = gate_up.to_device(device).map_err(|e| format!("upload gate_up: {e}"))?;
            let downs = down.iter().map(to_cpu).collect::<std::result::Result<Vec<_>, _>>()?;
            let down = stack_cpu(downs)?.to_device(device).map_err(|e| format!("upload down: {e}"))?;
            warm_up(&gate_up, h, dtype, device).map_err(|e| format!("moe_gemm warm-up: {e}"))?;
            Ok(Self { gate_up, down, num_experts: e, hidden: h, inter: i, dtype })
        }

        #[cfg(test)]
        pub(crate) fn stacked_shapes(&self) -> (Vec<usize>, Vec<usize>) {
            (self.gate_up.dims().to_vec(), self.down.dims().to_vec())
        }
    }

    /// One 1-token `moe_gemm` at load time. `moe_gemm_wmma` launches through
    /// the CUDA runtime API; its one-time cudart init / lazy fatbin load is
    /// context-wide and invalidates CUDA graph captures running concurrently
    /// on other streams (e.g. another model's engine in a multi-model server).
    /// Doing it here keeps that event out of the serving loop. It also surfaces
    /// a broken kernel build as a load-time `try_build` error.
    fn warm_up(gate_up: &Tensor, h: usize, dtype: DType, device: &Device) -> Result<()> {
        let x = Tensor::zeros((1, h), dtype, device)?;
        let zero = Tensor::zeros(1, DType::U32, device)?;
        moe_gemm(&x, gate_up, &None, &zero, &zero, 1, false)?;
        Ok(())
    }

    fn bail<T>(msg: String) -> Result<T> {
        Err(candle_core::Error::Msg(msg))
    }

    impl ExpertExecutor for FusedHalfExecutor {
        fn kind(&self) -> ExecutorKind {
            ExecutorKind::FusedHalf
        }

        fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext) -> Result<Tensor> {
            let (t, h) = x.dims2()?;
            if h != self.hidden {
                return bail(format!("FusedHalfExecutor: x hidden {h}, experts {}", self.hidden));
            }
            if plan.num_tokens != t || plan.num_experts != self.num_experts {
                return bail(format!(
                    "FusedHalfExecutor: plan {} tokens / {} experts, x {t} tokens, executor {} experts",
                    plan.num_tokens, plan.num_experts, self.num_experts
                ));
            }
            let k = plan.top_k;
            let i = self.inter;
            let out_dtype = x.dtype();
            // Tile choice only: the fork uses the light offset scan for both.
            let is_prefill = t > 1;
            let xh = fresh(&x.to_dtype(self.dtype)?)?;
            let slots = fresh(&plan.sorted_slots)?;
            let eids = fresh(&plan.sorted_expert_ids)?;

            let gu = moe_gemm(&xh, &self.gate_up, &None, &slots, &eids, k, is_prefill)?; // [T*k, 2I]
            let gate = fresh(&gu.narrow(1, 0, i)?)?;
            let up = fresh(&gu.narrow(1, i, i)?)?;
            let act = fresh(&ctx.backend.fused_silu_mul(&gate, &up)?)?; // [T*k, I]

            let w = fresh(&plan.topk_w.flatten_all()?.to_dtype(DType::F32)?)?; // [T*k]
            let y = moe_gemm(&act, &self.down, &Some(w), &slots, &eids, 1, is_prefill)?; // [T*k, H]
            y.to_dtype(DType::F32)?.reshape((t, k, h))?.sum(1)?.to_dtype(out_dtype)
        }

        fn device_bytes(&self) -> usize {
            let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
            bytes(&self.gate_up) + bytes(&self.down)
        }
    }
}

#[cfg(test)]
mod source_tests {
    /// Body of the first `fn run(` in this file (brace-matched).
    fn run_body(src: &str) -> &str {
        let start = src.find("fn run(").expect("fn run present");
        let open = start + src[start..].find('{').expect("run body");
        let mut depth = 0usize;
        for (off, c) in src[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &src[open..=open + off];
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced run body");
    }

    #[test]
    fn fused_run_has_no_host_reads() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/serving/models/moe_fused.rs");
        let src = std::fs::read_to_string(path).unwrap();
        let body = run_body(&src);
        assert!(body.contains("moe_gemm("), "run body not found correctly");
        for bad in ["to_vec", "to_scalar", ".host("] {
            assert!(!body.contains(bad), "FusedHalfExecutor::run contains `{bad}`");
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn fused_unavailable_without_cuda() {
        use super::super::moe::{ExpertWeights, RouterConfig};
        let w = ExpertWeights::Dense { gate: vec![], up: vec![], down: vec![] };
        let r = super::try_build(&w, &RouterConfig::softmax_greedy(1, 1, false), &candle_core::Device::Cpu);
        assert_eq!(r.err().unwrap(), "cuda feature disabled");
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::sync::Mutex;

    use candle_core::quantized::QMatMul;
    use candle_core::{DType, Device, Tensor, D};

    use super::super::moe::{
        select_executor, ExecutorChoice, ExecutorKind, ExpertWeights, MoeBlock, MoeStats, RouterConfig,
    };
    use super::super::ForwardContext;
    use super::*;
    use crate::serving::kernels::cuda_backend::CudaBackend;
    use crate::serving::quantization::MaybeQuantizedLinear;

    /// Serializes this module's GPU tests (the memory test needs quiet VRAM).
    static GPU: Mutex<()> = Mutex::new(());

    /// Number of `#[ignore]`d GPU tests the child process must run.
    const GPU_TESTS: usize = 20;

    /// Runs every `cuda_*` test of this module in a child process.
    ///
    /// `moe_gemm` is the only code in the crate that launches through the CUDA
    /// runtime API; its one-time cudart init / lazy fatbin load is context-wide
    /// and invalidates CUDA graph captures that other tests run concurrently in
    /// the same process (seen as `CUBLAS_STATUS_INTERNAL_ERROR` during capture
    /// in tiny_llama_engine_graphs_match_eager). A child process has its own
    /// context. The child also gives the VRAM accounting test a quiet pool.
    /// Run one directly with `cargo test ... moe_fused::tests::<name> -- --ignored`.
    #[test]
    fn cuda_fused_gpu_suite() {
        if Device::new_cuda_with_stream(0).is_err() {
            eprintln!("no CUDA device; skipping");
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["serving::models::moe_fused::tests::cuda_", "--ignored", "--test-threads=1", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("{stdout}\n{stderr}");
        assert!(out.status.success(), "GPU child failed:\n{stdout}\n{stderr}");
        let ok = stdout.lines().filter(|l| l.starts_with("test ") && l.ends_with("... ok")).count();
        assert_eq!(ok, GPU_TESTS, "GPU child ran {ok} tests, expected {GPU_TESTS}:\n{stdout}");
    }

    /// A CUDA device on its own (non-legacy) stream. Work on the legacy NULL
    /// stream (`Device::new_cuda`) implicitly synchronizes with other blocking
    /// streams, which invalidates CUDA graph captures that parallel tests (e.g.
    /// tiny_llama_engine_graphs_match_eager) run; this module syncs often.
    fn gpu() -> Option<(std::sync::MutexGuard<'static, ()>, Device)> {
        let g = GPU.lock().unwrap_or_else(|p| p.into_inner());
        match Device::new_cuda_with_stream(0) {
            Ok(d) => Some((g, d)),
            Err(_) => {
                eprintln!("no CUDA device; skipping");
                None
            }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
        fn tensor(&mut self, shape: (usize, usize), scale: f32) -> Tensor {
            Tensor::from_vec(self.vec(shape.0 * shape.1, scale), shape, &Device::Cpu).unwrap()
        }
    }

    fn dense(t: Tensor) -> MaybeQuantizedLinear {
        MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(t))
    }

    /// CPU-resident experts in `dtype`.
    fn experts(seed: u64, e: usize, h: usize, i: usize, dtype: DType) -> ExpertWeights {
        let mut rng = Rng(seed);
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        let c = |t: Tensor| t.to_dtype(dtype).unwrap();
        for _ in 0..e {
            gate.push(c(rng.tensor((i, h), 0.1)));
            up.push(c(rng.tensor((i, h), 0.1)));
            down.push(c(rng.tensor((h, i), 0.1)));
        }
        ExpertWeights::Dense { gate, up, down }
    }

    struct Fx {
        router_w: Tensor, // CPU F32 [E, H]
        experts: ExpertWeights,
        cfg: RouterConfig,
        h: usize,
    }

    const E: usize = 16;
    const H: usize = 256;
    const I: usize = 128;

    fn fx(seed: u64, k: usize) -> Fx {
        Fx {
            router_w: Rng(seed ^ 0x5151).tensor((E, H), 0.2),
            experts: experts(seed, E, H, I, DType::BF16),
            cfg: RouterConfig::softmax_greedy(E, k, true),
            h: H,
        }
    }

    fn block(f: &Fx, choice: ExecutorChoice, dev: &Device) -> MoeBlock {
        MoeBlock::new(
            0,
            dense(f.router_w.to_dtype(DType::BF16).unwrap().to_device(dev).unwrap()),
            None,
            f.cfg.clone(),
            f.experts.clone(),
            None,
            MoeStats::new(),
            choice,
            dev,
        )
        .unwrap()
    }

    /// The single ForwardContext literal in this module (Phase 13: add fields here).
    fn with_ctx<R>(dev: &Device, f: impl FnOnce(&ForwardContext) -> R) -> R {
        let backend = CudaBackend::new_with_device(Some(dev), 0).unwrap();
        let z = Tensor::zeros(1, DType::U32, dev).unwrap();
        let ctx = ForwardContext {
            positions: &z,
            block_table: &z,
            slot_mapping: &z,
            context_lens: &z,
            query_start_loc: &[0, 1],
            seq_lens: &[1],
            kv_caches: &[],
            max_context_len: 1,
            is_all_decode: false,
            backend: &backend,
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        f(&ctx)
    }

    fn inputs(seed: u64, t: usize, h: usize, dev: &Device) -> Tensor {
        Rng(seed ^ 0xABCDEF).tensor((t, h), 1.0).to_dtype(DType::BF16).unwrap().to_device(dev).unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
    }

    /// Relative margin (top1 - top2, in units of the row's std) below which a
    /// projection top-1 flip is attributed to bf16 noise.
    const TIE_MARGIN: f32 = 0.05;

    /// `max_abs / scale <= 2e-2`, and top-1 of a random `[H,128]` projection
    /// agrees on every row whose oracle margin is >= TIE_MARGIN row-std (and on
    /// >= 97% of all rows). Two bf16 implementations with ~1% relative noise
    /// legitimately flip near-tied rows among 128 directions, so "every row"
    /// without a margin is not a stable criterion.
    fn assert_close(got: &Tensor, want: &Tensor, h: usize, ctx: &str) {
        let g = got.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
        let w = want.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
        assert_eq!(g.dims(), w.dims(), "{ctx}: shapes");
        let gv = host(&g);
        let wv = host(&w);
        assert!(gv.iter().all(|v| v.is_finite()), "{ctx}: non-finite output");
        let scale = wv.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let max_abs = gv.iter().zip(&wv).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let rel = max_abs / scale;
        assert!(rel <= 2e-2, "{ctx}: max_abs {max_abs} scale {scale} rel {rel}");
        let proj = Rng(777).tensor((h, 128), 1.0);
        let pg: Vec<Vec<f32>> = g.matmul(&proj).unwrap().to_vec2().unwrap();
        let pw: Vec<Vec<f32>> = w.matmul(&proj).unwrap().to_vec2().unwrap();
        let argmax = |r: &[f32]| (0..r.len()).fold(0, |b, j| if r[j] > r[b] { j } else { b });
        let (mut flips, mut hard_flips, mut worst) = (0usize, Vec::new(), 0f32);
        for (rg, rw) in pg.iter().zip(&pw) {
            if argmax(rg) == argmax(rw) {
                continue;
            }
            flips += 1;
            let mut sorted = rw.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let mean = rw.iter().sum::<f32>() / rw.len() as f32;
            let std = (rw.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / rw.len() as f32).sqrt();
            let margin = (sorted[0] - sorted[1]) / std.max(1e-12);
            worst = worst.max(margin);
            if margin >= TIE_MARGIN {
                hard_flips.push(margin);
            }
        }
        let rows = pg.len();
        eprintln!("{ctx}: rel max_abs {rel:.5}, top-1 flips {flips}/{rows} (worst margin {worst:.4} std)");
        assert!(hard_flips.is_empty(), "{ctx}: top-1 flips on non-tied rows (margins {hard_flips:?})");
        assert!(flips * 100 <= rows * 3, "{ctx}: {flips}/{rows} top-1 flips");
    }

    fn parity(t: usize, k: usize) {
        let Some((_g, dev)) = gpu() else { return };
        let f = fx(100 + t as u64 * 10 + k as u64, k);
        let fused = block(&f, ExecutorChoice::Force(ExecutorKind::FusedHalf), &dev);
        let grouped = block(&f, ExecutorChoice::Force(ExecutorKind::Grouped), &dev);
        assert_eq!(fused.executor_kind(), ExecutorKind::FusedHalf);
        let x = inputs(t as u64, t, f.h, &dev);
        let (a, b) = with_ctx(&dev, |ctx| (fused.forward(&x, ctx).unwrap(), grouped.forward(&x, ctx).unwrap()));
        assert_eq!(a.dtype(), DType::BF16);
        assert_close(&a, &b, f.h, &format!("T={t} k={k}"));
        assert_eq!(fused.stats().host_syncs(), 0, "fused must not sync");
        assert_eq!(fused.stats().calls(ExecutorKind::FusedHalf), 1);
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t1_k4() {
        parity(1, 4);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t7_k4() {
        parity(7, 4);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t64_k4() {
        parity(64, 4);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t1024_k4() {
        parity(1024, 4);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t2048_k4() {
        parity(2048, 4);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t1_k8() {
        parity(1, 8);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t7_k8() {
        parity(7, 8);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t64_k8() {
        parity(64, 8);
    }
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t1024_k8() {
        parity(1024, 8);
    }
    /// 2048 * 8 = 16384 slots: two routing chunks (argsort limit), no error.
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_matches_grouped_t2048_k8() {
        parity(2048, 8);
    }

    /// Router column 0 dominates; x[:, 0] = 10 pins the routing.
    fn skewed(col0: &[(usize, f32)], dev: &Device) -> (Fx, Tensor) {
        let mut f = fx(11, 4);
        let mut w = Rng(99).vec(E * H, 0.01);
        for &(e, v) in col0 {
            w[e * H] = v;
        }
        f.router_w = Tensor::from_vec(w, (E, H), &Device::Cpu).unwrap();
        let mut xv = Rng(5).vec(33 * H, 1.0);
        for t in 0..33 {
            xv[t * H] = 10.0;
        }
        let x = Tensor::from_vec(xv, (33, H), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
        (f, x.to_device(dev).unwrap())
    }

    fn skewed_parity(col0: &[(usize, f32)], check: impl Fn(&[u32])) {
        let Some((_g, dev)) = gpu() else { return };
        let (f, x) = skewed(col0, &dev);
        let probe = block(&f, ExecutorChoice::Force(ExecutorKind::Grouped), &dev);
        check(&probe.route(&x).unwrap().host().unwrap().counts);
        let fused = block(&f, ExecutorChoice::Force(ExecutorKind::FusedHalf), &dev);
        let (a, b) = with_ctx(&dev, |ctx| (fused.forward(&x, ctx).unwrap(), probe.forward(&x, ctx).unwrap()));
        assert_close(&a, &b, H, "skewed");
        assert_eq!(fused.stats().host_syncs(), 0);
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_all_to_one() {
        skewed_parity(&[(5, 3.0), (1, 2.0), (2, 1.5), (3, 1.0)], |c| {
            assert_eq!(c[5], 33, "every token routes to expert 5: {c:?}");
            assert_eq!(c.iter().filter(|&&n| n > 0).count(), 4, "{c:?}");
        });
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_empty_expert() {
        skewed_parity(&[(0, -5.0), (15, -5.0)], |c| {
            assert_eq!(c[0], 0, "{c:?}");
            assert_eq!(c[15], 0, "{c:?}");
        });
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_kind_and_zero_syncs() {
        let Some((_g, dev)) = gpu() else { return };
        let f = fx(7, 4);
        let b = block(&f, ExecutorChoice::Auto, &dev);
        assert_eq!(b.executor_kind(), ExecutorKind::FusedHalf, "Auto on CUDA bf16 picks FusedHalf");
        with_ctx(&dev, |ctx| {
            for t in [1usize, 5, 300] {
                let y = b.forward(&inputs(t as u64, t, H, &dev), ctx).unwrap();
                assert_eq!(y.dims(), &[t, H]);
            }
        });
        dev.synchronize().unwrap();
        assert_eq!(b.stats().calls(ExecutorKind::FusedHalf), 3);
        assert_eq!(b.stats().calls(ExecutorKind::Grouped), 0);
        assert_eq!(b.stats().host_syncs(), 0);
        let s = b.stats().take_step().unwrap().unwrap();
        assert_eq!(s.moe_layers, 3);
        assert_eq!(s.host_syncs, 0);
        assert!(s.nonfinite_tokens.is_empty());
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_rejects_unaligned() {
        let Some((_g, dev)) = gpu() else { return };
        let (h, i) = (36, 128);
        let w = experts(3, E, h, i, DType::BF16);
        let cfg = RouterConfig::softmax_greedy(E, 4, true);
        let e = try_build(&w, &cfg, &dev).err().expect("K=36 must be rejected");
        assert!(e.contains("K % 8"), "{e}");
        // Intermediate unaligned too.
        let e = try_build(&experts(3, E, 64, 20, DType::BF16), &cfg, &dev).err().unwrap();
        assert!(e.contains("K % 8"), "{e}");

        let router = dense(Rng(1).tensor((E, h), 0.2).to_dtype(DType::BF16).unwrap().to_device(&dev).unwrap());
        let forced = MoeBlock::new(
            0,
            router.clone(),
            None,
            cfg.clone(),
            w.clone(),
            None,
            MoeStats::new(),
            ExecutorChoice::Force(ExecutorKind::FusedHalf),
            &dev,
        );
        let msg = forced.err().expect("forced fused_half must not fall back").to_string();
        assert!(msg.contains("fused_half unavailable") && msg.contains("K % 8"), "{msg}");

        let (exec, reason) = select_executor(ExecutorChoice::Auto, w.clone(), &cfg, &dev).unwrap();
        assert_eq!(exec.kind(), ExecutorKind::Grouped);
        assert!(reason.contains("fused_half: ") && reason.contains("K % 8"), "{reason}");
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_rejects_f32() {
        let Some((_g, dev)) = gpu() else { return };
        let cfg = RouterConfig::softmax_greedy(E, 4, true);
        let e = try_build(&experts(4, E, 64, 64, DType::F32), &cfg, &dev).err().unwrap();
        assert!(e.contains("dtype"), "{e}");
        let (exec, _) = select_executor(ExecutorChoice::Auto, experts(4, E, 64, 64, DType::F32), &cfg, &dev).unwrap();
        assert_eq!(exec.kind(), ExecutorKind::Grouped);
        // Other rejections.
        assert!(try_build(&experts(4, E, 64, 64, DType::BF16), &cfg, &Device::Cpu).is_err());
        let cfg_bad = RouterConfig::softmax_greedy(8, 4, true);
        assert!(try_build(&experts(4, E, 64, 64, DType::BF16), &cfg_bad, &dev).is_err());
        // F16 is accepted.
        let f16 = try_build(&experts(4, E, 64, 64, DType::F16), &cfg, &dev).unwrap();
        assert_eq!(f16.kind(), ExecutorKind::FusedHalf);
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_f16_matches_grouped() {
        let Some((_g, dev)) = gpu() else { return };
        let mut f = fx(55, 4);
        f.experts = experts(55, E, H, I, DType::F16);
        let fused = block(&f, ExecutorChoice::Force(ExecutorKind::FusedHalf), &dev);
        let grouped = block(&f, ExecutorChoice::Force(ExecutorKind::Grouped), &dev);
        let x = inputs(9, 40, H, &dev).to_dtype(DType::F16).unwrap();
        let (a, b) = with_ctx(&dev, |ctx| (fused.forward(&x, ctx).unwrap(), grouped.forward(&x, ctx).unwrap()));
        assert_eq!(a.dtype(), DType::F16);
        assert_close(&a, &b, H, "f16");
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_offset_view_guard() {
        let Some((_g, dev)) = gpu() else { return };
        let f = fx(13, 4);
        let fused = block(&f, ExecutorChoice::Force(ExecutorKind::FusedHalf), &dev);
        let grouped = block(&f, ExecutorChoice::Force(ExecutorKind::Grouped), &dev);
        let big = inputs(13, 50, H, &dev);
        let view = big.narrow(0, 7, 20).unwrap();
        assert!(view.is_contiguous() && view.layout().start_offset() != 0);
        let dense_x = view.force_contiguous().unwrap();
        let (a, b) = with_ctx(&dev, |ctx| (fused.forward(&view, ctx).unwrap(), grouped.forward(&dense_x, ctx).unwrap()));
        assert_close(&a, &b, H, "offset view");
        // Decode-sized view (T=1, decode tile) as well.
        let v1 = big.narrow(0, 33, 1).unwrap();
        let (a, b) = with_ctx(&dev, |ctx| {
            (fused.forward(&v1, ctx).unwrap(), grouped.forward(&v1.force_contiguous().unwrap(), ctx).unwrap())
        });
        assert_close(&a, &b, H, "offset view T=1");
    }

    /// (driver free bytes, bytes in use in the device's current mempool) after
    /// a stream sync. candle's cudarc allocates with `cuMemAllocAsync`, so every
    /// tensor allocation is counted in the pool's USED_MEM_CURRENT (exact bytes),
    /// while `mem_get_info` sees the pool's 32 MiB reservation granularity.
    fn mem_state(dev: &Device) -> (usize, u64) {
        use candle_core::cuda_backend::cudarc::driver::sys;
        dev.synchronize().unwrap();
        let (mut free, mut total) = (0usize, 0usize);
        let mut cu_dev: sys::CUdevice = 0;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        let mut used: u64 = 0;
        unsafe {
            assert_eq!(sys::cuMemGetInfo_v2(&mut free as *mut _, &mut total as *mut _), sys::CUresult::CUDA_SUCCESS);
            assert_eq!(sys::cuDeviceGet(&mut cu_dev, 0), sys::CUresult::CUDA_SUCCESS);
            assert_eq!(sys::cuDeviceGetMemPool(&mut pool, cu_dev), sys::CUresult::CUDA_SUCCESS);
            assert_eq!(
                sys::cuMemPoolGetAttribute(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                    &mut used as *mut u64 as *mut std::ffi::c_void,
                ),
                sys::CUresult::CUDA_SUCCESS
            );
        }
        (free, used)
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_bf16_single_upload() {
        let Some((_g, dev)) = gpu() else { return };
        let (e, h, i) = (16usize, 512usize, 512usize);
        let w = experts(21, e, h, i, DType::BF16);
        let cfg = RouterConfig::softmax_greedy(e, 4, true);
        let expert_bytes = 3 * e * h * i * 2; // serving dtype bf16
        // Other tests in this process allocate concurrently; take the best of a
        // few attempts (a kept per-expert copy would be +1x every time).
        let (mut best_used, mut best_free) = (u64::MAX, usize::MAX);
        for _ in 0..3 {
            let (free0, used0) = mem_state(&dev);
            let exec = try_build(&w, &cfg, &dev).unwrap();
            let (free1, used1) = mem_state(&dev);
            assert_eq!(exec.kind(), ExecutorKind::FusedHalf);
            assert_eq!(exec.device_bytes(), expert_bytes, "device_bytes == stacked bytes");
            best_used = best_used.min(used1.saturating_sub(used0));
            best_free = best_free.min(free0.saturating_sub(free1));
            drop(exec);
            if best_used as f64 <= 1.1 * expert_bytes as f64 && (best_free as f64) < 2.0 * expert_bytes as f64 {
                break;
            }
        }
        eprintln!("expert bytes {expert_bytes}: pool used delta {best_used}, mem_get_info free drop {best_free}");
        assert!(
            best_used as f64 <= 1.1 * expert_bytes as f64 && best_used as f64 >= 0.9 * expert_bytes as f64,
            "pool used delta {best_used} vs stacked {expert_bytes} (per-expert copy kept alongside the stack?)"
        );
        // mem_get_info resolves only the pool's 32 MiB segments: a second full
        // copy would push the drop to >= 2x.
        assert!((best_free as f64) < 2.0 * expert_bytes as f64, "free drop {best_free}");
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_fused_stacks_gpu_resident_experts() {
        let Some((_g, dev)) = gpu() else { return };
        let w = experts(31, E, 64, 32, DType::BF16);
        let on_gpu = match &w {
            ExpertWeights::Dense { gate, up, down } => ExpertWeights::Dense {
                gate: gate.iter().map(|t| t.to_device(&dev).unwrap()).collect(),
                up: up.iter().map(|t| t.to_device(&dev).unwrap()).collect(),
                down: down.iter().map(|t| t.to_device(&dev).unwrap()).collect(),
            },
            _ => unreachable!(),
        };
        let cfg = RouterConfig::softmax_greedy(E, 2, false);
        let ex = FusedHalfExecutor::build(&on_gpu, &cfg, &dev).unwrap();
        assert_eq!(ex.stacked_shapes(), (vec![E, 64, 64], vec![E, 64, 32]));
        assert_eq!(ex.device_bytes(), 3 * E * 64 * 32 * 2);
    }

    /// The fork's moe_gemm_wmma must never call the thrust offsets path.
    #[test]
    fn fork_moe_wmma_uses_light_offsets() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../candle/candle-kernels/src/moe/moe_wmma.cu");
        let Ok(src) = std::fs::read_to_string(path) else {
            eprintln!("candle fork source not found at {path}; skipping");
            return;
        };
        let body = &src[src.find("void moe_gemm_wmma(").expect("moe_gemm_wmma")..];
        assert!(body.contains("calculate_expert_offsets_light("));
        assert!(!body.contains("calculate_expert_offsets(expert_ids"), "thrust offsets path still used");
    }
    /// Fork bug regression: f16 `from_float` converted the raw f16 bits as an
    /// integer (64.0 came out as 21504.0 == 0x5400). Exact small sums.
    #[test]
    #[ignore = "GPU: run in a child process by cuda_fused_gpu_suite"]
    fn cuda_moe_gemm_half_output_exact() {
        let Some((_g, dev)) = gpu() else { return };
        for dt in [DType::BF16, DType::F16] {
            let (e, h, n) = (2usize, 64usize, 32usize);
            let w = Tensor::ones((e, n, h), dt, &dev).unwrap();
            let x = Tensor::ones((3, h), dt, &dev).unwrap();
            let ids = Tensor::new(&[0u32, 0, 1, 1, 1, 1], &dev).unwrap();
            let slots = Tensor::new(&[0u32, 2, 1, 3, 4, 5], &dev).unwrap();
            for prefill in [true, false] {
                let y = candle_nn::moe::moe_gemm(&x, &w, &None, &slots, &ids, 2, prefill).unwrap();
                assert_eq!(y.dims(), &[6, n]);
                assert!(host(&y).iter().all(|&v| v == 64.0), "{dt:?} prefill={prefill}: {:?}", &host(&y)[..4]);
                let tw = Tensor::new(&[0.5f32, 0.25, 1.0, 2.0, 0.0, 4.0], &dev).unwrap();
                let y = candle_nn::moe::moe_gemm(&x.repeat((2, 1)).unwrap(), &w, &Some(tw), &slots, &ids, 1, prefill)
                    .unwrap();
                let v = host(&y);
                for (slot, wgt) in [0.5f32, 0.25, 1.0, 2.0, 0.0, 4.0].iter().enumerate() {
                    assert!(v[slot * n..(slot + 1) * n].iter().all(|&o| o == 64.0 * wgt), "{dt:?} slot {slot}");
                }
            }
        }
    }
}
