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
        seq_ids: None,
        token_ids: None,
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

// ─── 21-03: Metal parity sweep and >1024-slot routing ──────────────────────

/// `f` with a minimal Metal `ForwardContext` (the executors only use
/// `ctx.backend`).
#[cfg(feature = "metal")]
fn with_metal_ctx<R>(dev: &Device, f: impl FnOnce(&super::super::ForwardContext) -> R) -> R {
    let backend = crate::serving::kernels::detect_backend(Some(dev));
    let z = Tensor::zeros(1, DType::U32, dev).unwrap();
    let ctx = super::super::ForwardContext {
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
        seq_ids: None,
        token_ids: None,
    };
    f(&ctx)
}

/// The same stacked QTensor rebuilt on `dev` from its GGML bytes.
#[cfg(feature = "metal")]
fn qtensor_on(q: &QTensor, dev: &Device) -> Arc<QTensor> {
    use candle_core::quantized::ggml_file::qtensor_from_ggml;
    let dims = q.shape().dims().to_vec();
    Arc::new(qtensor_from_ggml(q.dtype(), &q.data().unwrap(), dims, dev).unwrap())
}

#[cfg(feature = "metal")]
fn host_vec(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

#[cfg(feature = "metal")]
fn host_u32(t: &Tensor) -> Vec<u32> {
    t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

#[cfg(feature = "metal")]
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Router logits without ties: random values plus a distinct per-element
/// offset (well below the random spread, far above float rounding).
#[cfg(feature = "metal")]
fn tie_free_logits(rng: &mut Rng, t: usize, e: usize) -> Tensor {
    let v: Vec<f32> = (0..t * e).map(|i| rng.next() * 2.0 + (i % e) as f32 * 1e-4).collect();
    Tensor::from_vec(v, (t, e), &Device::Cpu).unwrap()
}

/// Sanity bound for CPU Grouped over quantized slices: candle's CPU QMatMul
/// quantizes the activations (Q8_0 / Q8K) before its vec-dot, the Metal
/// kernels use F32 activations, so this arm differs by activation rounding.
#[cfg(feature = "metal")]
const CPU_Q8_ACT_BOUND: f32 = 5e-2;

/// Bound (relative to max(1, max|ref|)) for quantized experts (the plan's
/// 1e-3). The Metal matrix-matrix kernels (`mul_mm` for `QMatMul` over
/// several rows, i.e. Grouped; the routed `mul_mm` that `indexed_moe_forward`
/// uses above 8 tokens) stage activations and weights as half in threadgroup
/// memory, which costs ~3e-4 here; the matrix-vector kernels keep F32
/// (~1e-6). Q4_K needed the candle `cc239bac` fix (Metal dequant computed
/// d/16 in half, subnormal for typical Q4_K scales: up to 3.7e-3 here).
#[cfg(feature = "metal")]
const QUANT_BOUND: f32 = 1e-3;

/// IndexedGguf on Metal vs Grouped on Metal (per-expert slices) vs Grouped on
/// CPU over identical routes (`RoutePlan::from_parts`), for every T, k and
/// quant mix; IndexedGguf is bit-identical over 3 runs and never syncs.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_indexed_gguf_matches_grouped() {
    use super::super::moe::{ExpertExecutor, GroupedExecutor};
    let Some(dev) = crate::serving::testing::metal_test_device() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let (h, i) = (256usize, 768usize);
    let mixes: [(&str, [GgmlDType; 3]); 4] = [
        ("Q4K/Q4K/Q6K", [GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q6K]),
        ("Q4K/Q4K/Q4K", [GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q4K]),
        ("Q8_0/Q8_0/Q8_0", [GgmlDType::Q8_0, GgmlDType::Q8_0, GgmlDType::Q8_0]),
        ("F32/F32/F32", [GgmlDType::F32, GgmlDType::F32, GgmlDType::F32]),
    ];
    // (mix index, E, k values)
    let mut cases: Vec<(usize, usize, Vec<usize>)> = (0..mixes.len()).map(|m| (m, 16, vec![2, 8])).collect();
    cases.push((0, 128, vec![8]));
    let ts = [1usize, 7, 8, 9, 64, 300];
    let mut worst_q = 0f32;
    let mut worst_f = 0f32;
    let mut worst_cpu_q = 0f32;
    for (mix, e, ks) in cases {
        let (name, [gt, ut, dt]) = mixes[mix];
        let mut rng = Rng(0x2103 + (mix as u64) * 131 + e as u64);
        let (g, u, d) = (stacked(&mut rng, e, i, h, gt), stacked(&mut rng, e, i, h, ut), stacked(&mut rng, e, h, i, dt));
        let w_metal = ExpertWeights::gguf_stacked(qtensor_on(&g, &dev), qtensor_on(&u, &dev), qtensor_on(&d, &dev)).unwrap();
        // CPU arms: Grouped over the dequantized values as F32 (the strict
        // reference: same weights, exact activations, like the Metal kernels)
        // and Grouped over the quantized slices (report + sanity bound: CPU
        // QMatMul quantizes activations to Q8 for its vec-dot).
        let deq = |q: &QTensor| Arc::new(QTensor::quantize(&q.dequantize(&Device::Cpu).unwrap(), GgmlDType::F32).unwrap());
        let w_deq = ExpertWeights::gguf_stacked(deq(&g), deq(&u), deq(&d)).unwrap();
        let w_cpu = ExpertWeights::gguf_stacked(Arc::new(g), Arc::new(u), Arc::new(d)).unwrap();
        let grouped_metal = GroupedExecutor::new(w_metal.clone(), &dev).unwrap();
        let grouped_cpu = GroupedExecutor::new(w_deq, &Device::Cpu).unwrap();
        let grouped_cpu_q = GroupedExecutor::new(w_cpu, &Device::Cpu).unwrap();
        let quantized = gt != GgmlDType::F32;
        for &k in &ks {
            let cfg = RouterConfig::softmax_greedy(e, k, true);
            let indexed = try_build(&w_metal, &cfg, &dev).expect("IndexedGguf builds on Metal");
            for &t in &ts {
                let logits = tie_free_logits(&mut rng, t, e);
                let route = route_logits(&logits, None, &cfg, MoeStats::new()).unwrap();
                let x_cpu = rng.tensor(&[t, h], 1.0);
                let x = x_cpu.to_device(&dev).unwrap();
                let (ids, wts) = (route.topk_ids.to_device(&dev).unwrap(), route.topk_w.to_device(&dev).unwrap());
                let plan_on = |dev_ids: &Tensor, dev_w: &Tensor, stats: &Arc<MoeStats>| {
                    RoutePlan::from_parts(dev_ids.clone(), dev_w.clone(), e, Arc::clone(stats)).unwrap()
                };

                let s_idx = MoeStats::new();
                let runs: Vec<Vec<f32>> = (0..3)
                    .map(|_| {
                        let p = plan_on(&ids, &wts, &s_idx);
                        with_metal_ctx(&dev, |ctx| host_vec(&indexed.run(0, &x, &p, ctx).unwrap()))
                    })
                    .collect();
                assert_eq!(s_idx.host_syncs(), 0, "{name} E={e} k={k} T={t}: IndexedGguf synced");
                for (r, v) in runs.iter().enumerate().skip(1) {
                    assert!(
                        v.iter().zip(&runs[0]).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{name} E={e} k={k} T={t}: IndexedGguf run {r} differs from run 0"
                    );
                }
                let got = &runs[0];
                assert!(got.iter().all(|v| v.is_finite()), "{name} E={e} k={k} T={t}: non-finite");

                let s_gm = MoeStats::new();
                let p = plan_on(&ids, &wts, &s_gm);
                let gm = with_metal_ctx(&dev, |ctx| host_vec(&grouped_metal.run(0, &x, &p, ctx).unwrap()));
                assert!(s_gm.host_syncs() > 0, "Grouped (Metal) must read the routes on the host");
                let s_gc = MoeStats::new();
                let p = RoutePlan::from_parts(route.topk_ids.clone(), route.topk_w.clone(), e, Arc::clone(&s_gc)).unwrap();
                let gc = with_cpu_ctx(|ctx| host_vec(&grouped_cpu.run(0, &x_cpu, &p, ctx).unwrap()));
                assert!(s_gc.host_syncs() > 0, "Grouped (CPU) must read the routes on the host");
                let p = RoutePlan::from_parts(route.topk_ids.clone(), route.topk_w.clone(), e, MoeStats::new()).unwrap();
                let gq = with_cpu_ctx(|ctx| host_vec(&grouped_cpu_q.run(0, &x_cpu, &p, ctx).unwrap()));

                let scale = gm.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
                let (d_gm, d_gc, d_gq) = (max_abs_diff(got, &gm), max_abs_diff(got, &gc), max_abs_diff(got, &gq));
                let (r_gm, r_gc, r_gq) = (d_gm / scale, d_gc / scale, d_gq / scale);
                eprintln!(
                    "metal_indexed_gguf_matches_grouped: {name} E={e} k={k} T={t}: \
                     vs Grouped(Metal) {d_gm:.3e}, vs Grouped(CPU, dequantized) {d_gc:.3e}, \
                     vs Grouped(CPU, quantized) {d_gq:.3e}; max(1,max|ref|) {scale:.3}"
                );
                // F32 experts: 1e-4 on the matrix-vector path (T <= 8, F32
                // throughout); above 8 tokens the routed mul_mm stages the
                // F32 weights as half too, so the quantized bound applies.
                let tol = if quantized || t > 8 { QUANT_BOUND } else { 1e-4 };
                if quantized {
                    worst_q = worst_q.max(r_gm.max(r_gc));
                } else {
                    worst_f = worst_f.max(r_gm.max(r_gc));
                }
                worst_cpu_q = worst_cpu_q.max(r_gq);
                assert!(r_gm <= tol, "{name} E={e} k={k} T={t}: vs Grouped(Metal) rel {r_gm:e} > {tol:e}");
                assert!(r_gc <= tol, "{name} E={e} k={k} T={t}: vs Grouped(CPU) rel {r_gc:e} > {tol:e}");
                // Sanity only: a wrong expert or weight gives O(1) diffs.
                assert!(r_gq <= CPU_Q8_ACT_BOUND, "{name} E={e} k={k} T={t}: vs Grouped(CPU, quantized) rel {r_gq:e}");
            }
        }
    }
    eprintln!(
        "metal_indexed_gguf_matches_grouped: worst rel quantized {worst_q:.3e}, F32 {worst_f:.3e}; \
         CPU quantized-activation arm (report) {worst_cpu_q:.3e}"
    );
}

/// Metal routing with T*k > 1024 slots (2400 and 8192) gives the CPU ids and
/// sorted expert ids (the 21-02 arg_sort fix), and a 300-token k=8
/// `MoeBlock::forward` (3 Metal chunks of 128 tokens) matches CPU.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_route_sort_over_1024_slots() {
    use super::super::moe::max_slots_per_chunk;
    let Some(dev) = crate::serving::testing::metal_test_device() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let (e, k) = (128usize, 8usize);
    let cfg = RouterConfig::softmax_greedy(e, k, true);
    let mut rng = Rng(0x1024);
    for t in [300usize, 1024] {
        let logits = tie_free_logits(&mut rng, t, e);
        let cpu = route_logits(&logits, None, &cfg, MoeStats::new()).unwrap();
        let gpu = route_logits(&logits.to_device(&dev).unwrap(), None, &cfg, MoeStats::new()).unwrap();
        let (ci, gi) = (host_u32(&cpu.topk_ids), host_u32(&gpu.topk_ids));
        assert_eq!(gi.len(), t * k);
        assert_eq!(gi, ci, "T={t}: Metal topk_ids differ from CPU");
        let (cs, gs) = (host_u32(&cpu.sorted_expert_ids), host_u32(&gpu.sorted_expert_ids));
        assert_eq!(gs, cs, "T={t}: Metal sorted_expert_ids differ from CPU ({} slots)", t * k);
        assert!(gs.windows(2).all(|w| w[0] <= w[1]), "T={t}: not ascending");
        let slots = host_u32(&gpu.sorted_slots);
        let mut seen = vec![false; t * k];
        for (j, &s) in slots.iter().enumerate() {
            assert!(!std::mem::replace(&mut seen[s as usize], true), "T={t}: slot {s} repeated");
            assert_eq!(gi[s as usize], gs[j], "T={t}: topk_ids[sorted_slots[{j}]] != sorted_expert_ids[{j}]");
        }
        let (cw, gw) = (host_vec(&cpu.topk_w), host_vec(&gpu.topk_w));
        let dw = max_abs_diff(&cw, &gw);
        eprintln!("metal_route_sort_over_1024_slots: T={t} ({} slots) ids equal, sorted ids equal, max|dw| {dw:.3e}", t * k);
        assert!(dw <= 1e-5, "T={t}: routing weights differ by {dw}");
    }

    // MoeBlock twins over the same F32 stacked experts: CPU Grouped vs Metal
    // IndexedGguf (Auto), 300 tokens.
    let (h, i, t) = (256usize, 256usize, 300usize);
    assert_eq!(t.div_ceil(max_slots_per_chunk(&dev) / k), 3, "300 tokens x k=8 must be 3 Metal chunks");
    assert_eq!(t.div_ceil(max_slots_per_chunk(&Device::Cpu) / k), 1);
    let (g, u, d) = (
        stacked(&mut rng, e, i, h, GgmlDType::F32),
        stacked(&mut rng, e, i, h, GgmlDType::F32),
        stacked(&mut rng, e, h, i, GgmlDType::F32),
    );
    let w_metal = ExpertWeights::gguf_stacked(qtensor_on(&g, &dev), qtensor_on(&u, &dev), qtensor_on(&d, &dev)).unwrap();
    let w_cpu = ExpertWeights::gguf_stacked(Arc::new(g), Arc::new(u), Arc::new(d)).unwrap();
    let router_w = rng.tensor(&[e, h], 0.5);
    let router = |dev: &Device| MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(router_w.to_device(dev).unwrap()));
    let (s_cpu, s_gpu) = (MoeStats::new(), MoeStats::new());
    let b_cpu = MoeBlock::new(0, router(&Device::Cpu), None, cfg.clone(), w_cpu, None, Arc::clone(&s_cpu), ExecutorChoice::Auto, &Device::Cpu)
        .unwrap();
    let b_gpu = MoeBlock::new(0, router(&dev), None, cfg.clone(), w_metal, None, Arc::clone(&s_gpu), ExecutorChoice::Auto, &dev).unwrap();
    assert_eq!(b_cpu.executor_kind(), ExecutorKind::Grouped);
    assert_eq!(b_gpu.executor_kind(), ExecutorKind::IndexedGguf);
    let x_cpu = rng.tensor(&[t, h], 1.0);
    let x = x_cpu.to_device(&dev).unwrap();
    // Same routes on both devices (else the outputs cannot match).
    let (rc, rg) = (b_cpu.route(&x_cpu).unwrap(), b_gpu.route(&x).unwrap());
    let mismatched = host_u32(&rc.topk_ids).iter().zip(host_u32(&rg.topk_ids)).filter(|(a, b)| **a != *b).count();
    assert_eq!(mismatched, 0, "router picks differ between CPU and Metal on {mismatched} slots");
    let y_cpu = with_cpu_ctx(|ctx| host_vec(&b_cpu.forward(&x_cpu, ctx).unwrap()));
    let y_gpu = with_metal_ctx(&dev, |ctx| host_vec(&b_gpu.forward(&x, ctx).unwrap()));
    let scale = y_cpu.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
    let diff = max_abs_diff(&y_cpu, &y_gpu);
    let (st_cpu, st_gpu) = (s_cpu.take_step().unwrap().unwrap(), s_gpu.take_step().unwrap().unwrap());
    eprintln!(
        "metal_route_sort_over_1024_slots: MoeBlock T={t} k={k}: max_abs {diff:.3e} (rel {:.3e}), distinct CPU {} Metal {}, host syncs Metal {}",
        diff / scale,
        st_cpu.distinct_experts_sum,
        st_gpu.distinct_experts_sum,
        st_gpu.host_syncs
    );
    assert!(diff / scale <= 1e-3, "MoeBlock Metal vs CPU rel diff {}", diff / scale);
    assert_eq!(st_gpu.distinct_experts_sum, st_cpu.distinct_experts_sum, "distinct expert counts differ");
    assert_eq!(st_gpu.host_syncs, 0, "Metal IndexedGguf MoeBlock synced");
    assert_eq!(st_gpu.moe_layers, 1);
}
