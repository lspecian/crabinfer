//! Tests for the `IndexedGguf` executor and the GGUF stacked expert layout.
//! CPU tests run in CI; `metal_*` tests need an Apple GPU.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Tensor};

use super::super::moe::{
    max_slots_for, reference_moe, route_logits, select_executor, with_cpu_ctx, ExecutorChoice, ExecutorKind,
    ExpertWeights, MoeBlock, MoeStats, RoutePlan, RouterConfig, MAX_SLOTS_PER_CHUNK, METAL_MAX_SLOTS_PER_CHUNK,
};
use super::try_build;
use crate::serving::quantization::MaybeQuantizedLinear;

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
    fn tensor(&mut self, shape: &[usize], scale: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| self.next() * scale).collect();
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }
}

/// Stacked `[E, rows, cols]` QTensor of `dtype` on the CPU.
fn stacked(rng: &mut Rng, e: usize, rows: usize, cols: usize, dtype: GgmlDType) -> QTensor {
    QTensor::quantize(&rng.tensor(&[e, rows, cols], 0.1), dtype).unwrap()
}

fn gguf_experts(seed: u64, e: usize, h: usize, i: usize, dtype: GgmlDType) -> ExpertWeights {
    let mut rng = Rng(seed);
    ExpertWeights::gguf_stacked(
        Arc::new(stacked(&mut rng, e, i, h, dtype)),
        Arc::new(stacked(&mut rng, e, i, h, dtype)),
        Arc::new(stacked(&mut rng, e, h, i, dtype)),
    )
    .unwrap()
}

fn dequant_linear(l: &MaybeQuantizedLinear) -> Tensor {
    match l {
        MaybeQuantizedLinear::QMatMul(QMatMul::QTensor(q)) => q.dequantize(&Device::Cpu).unwrap(),
        MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(t)) => t.to_dtype(DType::F32).unwrap(),
        MaybeQuantizedLinear::QMatMul(QMatMul::TensorF16(t)) => t.to_dtype(DType::F32).unwrap(),
        _ => panic!("GGUF expert slices must be QMatMul"),
    }
}

#[test]
fn indexed_gguf_unavailable_on_cpu() {
    let w = gguf_experts(1, 4, 256, 256, GgmlDType::Q8_0);
    let r = try_build(&w, &RouterConfig::softmax_greedy(4, 2, true), &Device::Cpu);
    let e = r.err().expect("IndexedGguf must not build on CPU");
    assert!(e.contains("not Metal") && e.contains("panics on CPU"), "{e}");
    // Forced: an error, never a fallback or a panic.
    let r = select_executor(
        ExecutorChoice::Force(ExecutorKind::IndexedGguf),
        w,
        &RouterConfig::softmax_greedy(4, 2, true),
        &Device::Cpu,
    );
    let e = r.err().expect("forced indexed_gguf on CPU must fail").to_string();
    assert!(e.contains("CRABINFER_MOE_EXECUTOR=indexed_gguf unavailable"), "{e}");
}

#[test]
fn executor_choice_parses_indexed_gguf() {
    assert_eq!(ExecutorChoice::parse("indexed_gguf").unwrap(), ExecutorChoice::Force(ExecutorKind::IndexedGguf));
    assert_eq!(
        ExecutorChoice::from_env_value(Some("INDEXED_GGUF")).unwrap(),
        ExecutorChoice::Force(ExecutorKind::IndexedGguf)
    );
    let e = ExecutorChoice::parse("indexed").unwrap_err().to_string();
    assert!(e.contains("indexed_gguf"), "{e}");
}

#[test]
fn auto_on_cpu_with_gguf_stacked_is_grouped() {
    let (e, k, h, i) = (4, 2, 256, 256);
    let w = gguf_experts(2, e, h, i, GgmlDType::Q8_0);
    let cfg = RouterConfig::softmax_greedy(e, k, true);
    let (ex, reason) = select_executor(ExecutorChoice::Auto, w.clone(), &cfg, &Device::Cpu).unwrap();
    assert_eq!(ex.kind(), ExecutorKind::Grouped);
    assert!(reason.contains("non-CUDA device"), "{reason}");

    // The CPU Grouped arm over the per-expert slices runs and matches the
    // per-token oracle over the same slices.
    let mut rng = Rng(3);
    let router = MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(rng.tensor(&[e, h], 0.2)));
    let b = MoeBlock::new(0, router.clone(), None, cfg.clone(), w.clone(), None, MoeStats::new(), ExecutorChoice::Auto, &Device::Cpu)
        .unwrap();
    assert_eq!(b.executor_kind(), ExecutorKind::Grouped);
    let x = rng.tensor(&[5, h], 1.0);
    let got = with_cpu_ctx(|ctx| b.forward(&x, ctx).unwrap());
    let mlps = w.into_device_mlps(&Device::Cpu).unwrap();
    let want = reference_moe(&x, &router, None, &cfg, &mlps, None).unwrap();
    let d: f32 = (&got - &want).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap();
    assert!(d <= 1e-4, "max_abs {d}");
}

#[test]
fn gguf_stacked_slices_match_stacked() {
    let (e, n) = (4, 256);
    for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::F32] {
        let mut rng = Rng(11);
        let (g, u, d) = (stacked(&mut rng, e, n, n, dtype), stacked(&mut rng, e, n, n, dtype), stacked(&mut rng, e, n, n, dtype));
        let want = [
            g.dequantize(&Device::Cpu).unwrap(),
            u.dequantize(&Device::Cpu).unwrap(),
            d.dequantize(&Device::Cpu).unwrap(),
        ];
        let w = ExpertWeights::gguf_stacked(Arc::new(g), Arc::new(u), Arc::new(d)).unwrap();
        assert_eq!(w.num_experts(), e);
        let mlps = w.into_device_mlps(&Device::Cpu).unwrap();
        assert_eq!(mlps.len(), e);
        for (x, m) in mlps.iter().enumerate() {
            for (p, l) in [&m.gate, &m.up, &m.down].into_iter().enumerate() {
                let got: Vec<f32> = dequant_linear(l).flatten_all().unwrap().to_vec1().unwrap();
                let exp: Vec<f32> = want[p].get(x).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                assert_eq!(got, exp, "{dtype:?} expert {x} proj {p}");
            }
        }
    }
}

#[test]
fn gguf_stacked_rejects_bad_shapes() {
    let mut rng = Rng(5);
    let g = Arc::new(stacked(&mut rng, 4, 64, 256, GgmlDType::Q8_0));
    let bad_down = Arc::new(stacked(&mut rng, 4, 64, 256, GgmlDType::Q8_0));
    let e = ExpertWeights::gguf_stacked(Arc::clone(&g), Arc::clone(&g), bad_down).err().unwrap().to_string();
    assert!(e.contains("down") && e.contains("[4, 64, 256]"), "{e}");
}

#[test]
fn max_slots_for_metal_is_1024() {
    assert_eq!(METAL_MAX_SLOTS_PER_CHUNK, 1024);
    assert_eq!(max_slots_for(true), 1024);
    assert_eq!(max_slots_for(false), MAX_SLOTS_PER_CHUNK);
    assert_eq!(super::super::moe::max_slots_per_chunk(&Device::Cpu), 8192);
    // k = 8 (Qwen3-30B-A3B): 128 tokens per Metal chunk.
    assert_eq!((max_slots_for(true) / 8).max(1) * 8, 1024);
}

#[test]
fn route_plan_from_parts_matches_route_logits() {
    let (t, e, k) = (13, 8, 3);
    let logits = Rng(21).tensor(&[t, e], 2.0);
    let cfg = RouterConfig::softmax_greedy(e, k, true);
    let a = route_logits(&logits, None, &cfg, MoeStats::new()).unwrap();
    let stats = MoeStats::new();
    let b = RoutePlan::from_parts(a.topk_ids.clone(), a.topk_w.clone(), e, Arc::clone(&stats)).unwrap();
    assert_eq!((b.num_tokens, b.top_k, b.num_experts), (t, k, e));
    let v = |x: &Tensor| -> Vec<u32> { x.flatten_all().unwrap().to_vec1().unwrap() };
    assert_eq!(v(&a.sorted_expert_ids), v(&b.sorted_expert_ids));
    assert_eq!(v(&a.sorted_slots), v(&b.sorted_slots));
    assert_eq!(stats.host_syncs(), 0, "from_parts must not read the host");
    let (ha, hb) = (a.host().unwrap(), b.host().unwrap());
    assert_eq!(ha.topk_ids, hb.topk_ids);
    assert_eq!(ha.topk_w, hb.topk_w);
    assert_eq!(ha.counts, hb.counts);
    assert_eq!(stats.host_syncs(), 1);
    assert!(RoutePlan::from_parts(a.topk_ids.clone(), a.topk_w.narrow(1, 0, 2).unwrap(), e, MoeStats::new()).is_err());
}

/// Body of `fn run(` in `src` (balanced braces).
fn run_body(src: &str) -> &str {
    let start = src.find("fn run(").expect("fn run( not found");
    let open = start + src[start..].find('{').unwrap();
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
fn indexed_run_has_no_host_reads() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/serving/models/moe_indexed_gguf.rs");
    let src = std::fs::read_to_string(path).unwrap();
    let body = run_body(&src);
    assert!(body.contains("indexed_moe_forward("), "run body not found correctly");
    for bad in [".host(", "to_vec", "to_scalar", "Device::Cpu", "to_device("] {
        assert!(!body.contains(bad), "IndexedGgufExecutor::run contains `{bad}`");
    }
}

/// IndexedGguf on Metal vs Grouped on Metal (per-expert slices, standard
/// qmatmul), same routes via `RoutePlan::from_parts`.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_indexed_gguf_smoke() {
    use super::super::moe::{ExpertExecutor, GroupedExecutor};
    use super::super::ForwardContext;
    use candle_core::quantized::ggml_file::qtensor_from_ggml;

    let Some(dev) = crate::serving::testing::metal_test_device() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let (e, k, h, i) = (8usize, 2usize, 256usize, 256usize);
    let to_metal = |q: QTensor| -> Arc<QTensor> {
        let dims = q.shape().dims().to_vec();
        Arc::new(qtensor_from_ggml(q.dtype(), &q.data().unwrap(), dims, &dev).unwrap())
    };
    let mut rng = Rng(77);
    let (g, u, d) = (
        stacked(&mut rng, e, i, h, GgmlDType::Q8_0),
        stacked(&mut rng, e, i, h, GgmlDType::Q8_0),
        stacked(&mut rng, e, h, i, GgmlDType::Q8_0),
    );
    let w = ExpertWeights::gguf_stacked(to_metal(g), to_metal(u), to_metal(d)).unwrap();
    let cfg = RouterConfig::softmax_greedy(e, k, true);
    let indexed = try_build(&w, &cfg, &dev).expect("IndexedGguf builds on Metal");
    assert_eq!(indexed.kind(), ExecutorKind::IndexedGguf);
    assert!(indexed.device_bytes() > 0);
    let (auto, reason) = select_executor(ExecutorChoice::Auto, w.clone(), &cfg, &dev).unwrap();
    assert_eq!(auto.kind(), ExecutorKind::IndexedGguf, "{reason}");
    let grouped = GroupedExecutor::new(w, &dev).unwrap();

    let backend = crate::serving::kernels::detect_backend(Some(&dev));
    let z = Tensor::zeros(1, DType::U32, &dev).unwrap();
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
        backend: backend.as_ref(),
        kv_quant: None,
    };
    for t in [1usize, 9] {
        let logits = rng.tensor(&[t, e], 2.0);
        let cpu_plan = route_logits(&logits, None, &cfg, MoeStats::new()).unwrap();
        let ids = cpu_plan.topk_ids.to_device(&dev).unwrap();
        let wts = cpu_plan.topk_w.to_device(&dev).unwrap();
        let x = rng.tensor(&[t, h], 1.0).to_device(&dev).unwrap();

        let stats = MoeStats::new();
        let plan_i = RoutePlan::from_parts(ids.clone(), wts.clone(), e, Arc::clone(&stats)).unwrap();
        let got = indexed.run(0, &x, &plan_i, &ctx).unwrap();
        assert_eq!(stats.host_syncs(), 0, "IndexedGguf must not sync");
        let plan_g = RoutePlan::from_parts(ids, wts, e, MoeStats::new()).unwrap();
        let want = grouped.run(0, &x, &plan_g, &ctx).unwrap();
        assert_eq!(got.dims(), &[t, h]);

        let got: Vec<f32> = got.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let want: Vec<f32> = want.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("metal_indexed_gguf_smoke: T={t} max_abs_diff={diff:e} max|ref|={scale:e}");
        assert!(got.iter().all(|v| v.is_finite()), "T={t}: non-finite output");
        assert!(diff <= 1e-3 * scale.max(1.0), "T={t}: max_abs_diff {diff} (max|ref| {scale})");
    }
}
