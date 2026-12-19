//! Tests for `moe_w4a16` (12-07): eligibility, AWQ layout + Grouped parity,
//! and (cfg cuda) the indexed kernel, Marlin GEMM, executor parity and VRAM.

use std::collections::HashMap;

use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Tensor};
use half::f16;

use super::*;
use crate::serving::models::moe::{
    reference_moe, with_cpu_ctx, ExecutorChoice, ExecutorKind, ExpertWeights, MoeBlock, MoeStats, RouterConfig,
};
use crate::serving::quantization::{AwqLinear, GptqLinear, MaybeQuantizedLinear, QuantizationMethod};

pub(super) struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next() + 1.0) * 0.5 * n as f32) as usize).min(n - 1)
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
    pub fn tensor(&mut self, shape: (usize, usize), scale: f32) -> Tensor {
        Tensor::from_vec(self.vec(shape.0 * shape.1, scale), shape, &Device::Cpu).unwrap()
    }
}

fn dense(t: Tensor) -> MaybeQuantizedLinear {
    MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(t))
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    let a: Vec<f32> = a.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let b: Vec<f32> = b.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(a.len(), b.len());
    a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Asymmetric min/max GPTQ (`from_float`): zeros vary per group and column.
fn gptq(seed: u64, out: usize, inp: usize, g: usize) -> GptqLinear {
    GptqLinear::from_float(&Rng(seed).tensor((out, inp), 0.1), None, g).unwrap()
}

fn gptq_experts(seed: u64, e: usize, h: usize, i: usize, g: usize) -> ExpertWeights {
    ExpertWeights::Quantized(
        (0..e as u64)
            .map(|x| {
                let s = seed * 1000 + x * 3;
                SwiGluMlp::new(
                    MaybeQuantizedLinear::Gptq(gptq(s, i, h, g)),
                    MaybeQuantizedLinear::Gptq(gptq(s + 1, h, i, g)),
                    MaybeQuantizedLinear::Gptq(gptq(s + 2, i, h, g)),
                )
            })
            .collect(),
    )
}

fn mlps(w: &ExpertWeights) -> &[SwiGluMlp] {
    match w {
        ExpertWeights::Quantized(m) => m,
        _ => panic!("quantized experts expected"),
    }
}

/// Per expert dense F32 MLPs equal to the quantized experts' dequantization.
fn dequant_mlps(w: &ExpertWeights) -> Vec<SwiGluMlp> {
    let dq = |l: &MaybeQuantizedLinear| match l {
        MaybeQuantizedLinear::Gptq(g) => dense(g.dequantize(DType::F32).unwrap()),
        MaybeQuantizedLinear::Awq(a) => dense(a.dequantize(DType::F32).unwrap()),
        _ => panic!("packed expert expected"),
    };
    mlps(w).iter().map(|m| SwiGluMlp::new(dq(&m.gate), dq(&m.down), dq(&m.up))).collect()
}

// ─── CPU / device-independent ───────────────────────────────────────────

/// Body of `fn run(` in moe_w4a16.rs (brace-matched).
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
fn w4a16_run_has_no_host_reads() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/serving/models/moe_w4a16.rs");
    let src = std::fs::read_to_string(path).unwrap();
    let body = run_body(&src);
    assert!(body.contains("moe_w4a16_indexed("), "run body not found correctly");
    assert_eq!(body.matches("moe_w4a16_indexed(").count(), 3, "three indexed launches per layer");
    for bad in ["to_vec", "to_scalar", ".host(", "for "] {
        assert!(!body.contains(bad), "IndexedW4A16Executor::run contains `{bad}`");
    }
}

#[test]
fn try_build_rejects_awq_and_desc_act() {
    let cfg = RouterConfig::softmax_greedy(4, 2, true);
    // AWQ experts: explicit rejection, on any device.
    let awq = ExpertWeights::Quantized(
        (0..4)
            .map(|x| {
                let a = |s: u64, o, i| {
                    MaybeQuantizedLinear::Awq(AwqLinear::from_float(&Rng(s).tensor((o, i), 0.1), None, 128).unwrap())
                };
                SwiGluMlp::new(a(x, 128, 128), a(x + 10, 128, 128), a(x + 20, 128, 128))
            })
            .collect(),
    );
    for dev in [Device::Cpu] {
        let e = try_build(&awq, &cfg, &dev).err().expect("AWQ must be rejected");
        assert!(e.contains("AWQ"), "{e}");
    }
    // Dense experts and expert-count mismatch.
    let d = ExpertWeights::Dense { gate: vec![], up: vec![], down: vec![] };
    assert!(try_build(&d, &cfg, &Device::Cpu).err().unwrap().contains("dense"));
    let g = gptq_experts(1, 4, 128, 128, 128);
    let e = try_build(&g, &RouterConfig::softmax_greedy(8, 2, true), &Device::Cpu).err().unwrap();
    assert!(e.contains("router expects 8"), "{e}");
    // Eligible GPTQ experts still need CUDA.
    let e = try_build(&g, &cfg, &Device::Cpu).err().unwrap();
    assert!(e.contains("CUDA"), "{e}");
    // Group size not a multiple of 16 (K=128, g=8 divides K).
    let e = try_build(&gptq_experts(2, 4, 128, 128, 8), &cfg, &Device::Cpu).err().unwrap();
    assert!(e.contains("group_size 8"), "{e}");

    // desc_act: a non-sequential g_idx fails at load (every executor would
    // ignore it and compute wrong outputs).
    let mut w: HashMap<String, Tensor> = HashMap::new();
    for e in 0..2 {
        for (proj, o, i) in [("gate_proj", 128, 128), ("up_proj", 128, 128), ("down_proj", 128, 128)] {
            let l = gptq(e * 7 + o as u64, o, i, 32);
            let p = format!("m.experts.{e}.{proj}");
            w.insert(format!("{p}.qweight"), l.qweight.clone());
            w.insert(format!("{p}.scales"), l.scales.clone());
            w.insert(format!("{p}.qzeros"), l.qzeros.clone());
            let gi: Vec<i32> = (0..i).map(|c| (c / 32) as i32).collect();
            w.insert(format!("{p}.g_idx"), Tensor::from_vec(gi, i, &Device::Cpu).unwrap());
        }
    }
    let spec = |w: &HashMap<String, Tensor>| {
        load_quantized_experts(&ExpertLoadSpec {
            weights: w,
            prefix: "m.experts".into(),
            num_experts: 2,
            device: Device::Cpu,
            dtype: DType::F32,
            quantization: QuantizationMethod::Gptq,
        })
    };
    assert!(spec(&w).is_ok(), "sequential g_idx loads");
    let mut perm: Vec<i32> = (0..128).map(|c| (c / 32) as i32).collect();
    perm.swap(0, 127);
    w.insert("m.experts.1.down_proj.g_idx".into(), Tensor::from_vec(perm, 128, &Device::Cpu).unwrap());
    let e = spec(&w).err().expect("act-order g_idx must fail").to_string();
    assert!(e.contains("desc_act") && e.contains("m.experts.1.down_proj"), "{e}");
}

#[test]
fn cpu_backend_moe_w4a16_indexed_errors() {
    use crate::serving::kernels::backend::KernelBackend;
    let be = crate::serving::kernels::cpu_backend::CpuBackend::new();
    let z = Tensor::zeros(1, DType::U32, &Device::Cpu).unwrap();
    let e = be.moe_w4a16_indexed(&z, &z, &z, &z, &z, None, 1, 128).err().unwrap().to_string();
    assert!(e.contains("moe_w4a16_indexed") && e.contains(be.name()), "{e}");
}

/// MoeBlock over `experts` (Force(Grouped)) vs the host-routed reference on
/// the dequantized dense experts.
fn grouped_vs_dense_reference(experts: ExpertWeights, h: usize, tol: f32, ctx: &str) {
    let e = experts.num_experts();
    let cfg = RouterConfig::softmax_greedy(e, 2, true);
    let router = dense(Rng(77).tensor((e, h), 0.3));
    let reference = dequant_mlps(&experts);
    let block = MoeBlock::new(
        0,
        router.clone(),
        None,
        cfg.clone(),
        experts,
        None,
        MoeStats::new(),
        ExecutorChoice::Force(ExecutorKind::Grouped),
        &Device::Cpu,
    )
    .unwrap();
    let x = Rng(5).tensor((19, h), 1.0);
    let got = with_cpu_ctx(|ctx| block.forward(&x, ctx)).unwrap();
    let want = reference_moe(&x, &router, None, &cfg, &reference, None).unwrap();
    let d = max_abs(&got, &want);
    eprintln!("{ctx}: max_abs {d:e}");
    assert!(d <= tol, "{ctx}: max_abs {d}");
}

/// AWQ experts built with `AwqLinear::from_float` (GPTQ layout inside).
#[test]
fn awq_grouped_parity() {
    let (e, h, i) = (8usize, 128usize, 128usize);
    let experts = ExpertWeights::Quantized(
        (0..e as u64)
            .map(|x| {
                let a = |s: u64, o, inp| {
                    MaybeQuantizedLinear::Awq(AwqLinear::from_float(&Rng(s).tensor((o, inp), 0.1), None, 128).unwrap())
                };
                SwiGluMlp::new(a(x * 3 + 1, i, h), a(x * 3 + 2, h, i), a(x * 3 + 3, i, h))
            })
            .collect(),
    );
    let e2 = try_build(&experts, &RouterConfig::softmax_greedy(e, 2, true), &Device::Cpu).err().unwrap();
    assert!(e2.contains("AWQ"), "{e2}");
    grouped_vs_dense_reference(experts, h, 1e-3, "awq from_float");
}

/// AutoAWQ GEMM packing (written independently of the loader, following
/// AutoAWQ's `WQLinear_GEMM.from_linear`: `qweight[:, c] |= q[:, 8c +
/// order_map[i]] << 4i`, same for zeros) -> `[K, N/8]` int32.
fn autoawq_pack(q: &[u8], rows: usize, n: usize) -> Vec<i32> {
    const ORDER_MAP: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut out = vec![0i32; rows * n / 8];
    for r in 0..rows {
        for c in 0..n / 8 {
            let mut v = 0u32;
            for (i, &o) in ORDER_MAP.iter().enumerate() {
                v |= (q[r * n + 8 * c + o] as u32 & 0xF) << (4 * i);
            }
            out[r * n / 8 + c] = v as i32;
        }
    }
    out
}

/// One AutoAWQ-format linear: tensors for `{prefix}.{qweight,qzeros,scales}`
/// plus its exact dense `[out, in]` F32 dequantization.
fn autoawq_linear(seed: u64, out: usize, inp: usize, g: usize, w: &mut HashMap<String, Tensor>, prefix: &str) -> Tensor {
    let mut rng = Rng(seed);
    let groups = inp / g;
    let q: Vec<u8> = (0..inp * out).map(|_| rng.below(16) as u8).collect(); // [K, N]
    let z: Vec<u8> = (0..groups * out).map(|_| rng.below(16) as u8).collect(); // [G, N]
    let s: Vec<f16> = (0..groups * out).map(|_| f16::from_f32(0.002 + 0.01 * (rng.next() + 1.0))).collect();
    let mut deq = vec![0f32; out * inp];
    for k in 0..inp {
        for n in 0..out {
            let gi = k / g;
            deq[n * inp + k] = (q[k * out + n] as f32 - z[gi * out + n] as f32) * s[gi * out + n].to_f32();
        }
    }
    let cpu = Device::Cpu;
    w.insert(format!("{prefix}.qweight"), Tensor::from_vec(autoawq_pack(&q, inp, out), (inp, out / 8), &cpu).unwrap());
    w.insert(format!("{prefix}.qzeros"), Tensor::from_vec(autoawq_pack(&z, groups, out), (groups, out / 8), &cpu).unwrap());
    w.insert(format!("{prefix}.scales"), Tensor::from_vec(s, (groups, out), &cpu).unwrap());
    Tensor::from_vec(deq, (out, inp), &cpu).unwrap()
}

/// Real AutoAWQ GEMM layout through the loader (`load_quantized_experts` ->
/// `load_proj_auto` -> `load_awq_linear`), group size inferred from shapes
/// (K=256, g=64), asymmetric zeros: Grouped == reference on the independently
/// dequantized dense experts. Before 12-07 the loader read `[K, N/8]` as GPTQ
/// `[K/8, N]` and produced garbage shapes.
#[test]
fn awq_autoawq_layout_grouped_parity() {
    let (e, h, i, g) = (4usize, 128usize, 256usize, 64usize);
    let mut w = HashMap::new();
    let mut want = Vec::new();
    for x in 0..e {
        let p = format!("m.experts.{x}");
        let gate = autoawq_linear(x as u64 * 3 + 1, i, h, g, &mut w, &format!("{p}.gate_proj"));
        let up = autoawq_linear(x as u64 * 3 + 2, i, h, g, &mut w, &format!("{p}.up_proj"));
        let down = autoawq_linear(x as u64 * 3 + 3, h, i, g, &mut w, &format!("{p}.down_proj"));
        want.push(SwiGluMlp::new(dense(gate), dense(down), dense(up)));
    }
    let experts = load_quantized_experts(&ExpertLoadSpec {
        weights: &w,
        prefix: "m.experts".into(),
        num_experts: e,
        device: Device::Cpu,
        dtype: DType::F32,
        quantization: QuantizationMethod::Awq,
    })
    .unwrap();
    for m in mlps(&experts) {
        let MaybeQuantizedLinear::Awq(a) = &m.down else { panic!("AWQ expected") };
        assert_eq!((a.in_features(), a.out_features(), a.group_size()), (i, h, g));
    }
    // The loaded experts dequantize to the independent reference exactly.
    for (m, r) in mlps(&experts).iter().zip(&want) {
        for (l, rl) in [(&m.gate, &r.gate), (&m.up, &r.up), (&m.down, &r.down)] {
            let (MaybeQuantizedLinear::Awq(a), MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(rt))) = (l, rl) else {
                unreachable!()
            };
            assert_eq!(max_abs(&a.dequantize(DType::F32).unwrap(), rt), 0.0, "AWQ dequant != reference");
        }
    }
    let cfg = RouterConfig::softmax_greedy(e, 2, true);
    let router = dense(Rng(9).tensor((e, h), 0.3));
    let block = MoeBlock::new(
        0,
        router.clone(),
        None,
        cfg.clone(),
        experts,
        None,
        MoeStats::new(),
        ExecutorChoice::Auto,
        &Device::Cpu,
    )
    .unwrap();
    assert_eq!(block.executor_kind(), ExecutorKind::Grouped);
    let x = Rng(3).tensor((11, h), 1.0);
    let got = with_cpu_ctx(|ctx| block.forward(&x, ctx)).unwrap();
    let r = reference_moe(&x, &router, None, &cfg, &want, None).unwrap();
    let d = max_abs(&got, &r);
    eprintln!("autoawq layout grouped: max_abs {d:e}");
    assert!(d <= 1e-3, "max_abs {d}");
}

#[test]
fn awq_to_gptq_layout_moves_each_nibble() {
    use crate::serving::quantization::awq_to_gptq_layout;
    let (k, n) = (16usize, 16usize);
    // Value at (row, col) = (row + 3*col) % 16.
    let q: Vec<u8> = (0..k * n).map(|x| ((x / n + 3 * (x % n)) % 16) as u8).collect();
    let qw = Tensor::from_vec(autoawq_pack(&q, k, n).iter().map(|&v| v as u32).collect::<Vec<_>>(), (k, n / 8), &Device::Cpu)
        .unwrap();
    let zs: Vec<u8> = (0..n).map(|c| (15 - c) as u8).collect();
    let qz = Tensor::from_vec(autoawq_pack(&zs, 1, n).iter().map(|&v| v as u32).collect::<Vec<_>>(), (1, n / 8), &Device::Cpu)
        .unwrap();
    let (gw, gz) = awq_to_gptq_layout(&qw, &qz).unwrap();
    assert_eq!(gw.dims(), &[k / 8, n]);
    let gw: Vec<u32> = gw.flatten_all().unwrap().to_vec1().unwrap();
    let gz: Vec<u32> = gz.flatten_all().unwrap().to_vec1().unwrap();
    for r in 0..k {
        for c in 0..n {
            let v = (gw[(r / 8) * n + c] >> (4 * (r % 8))) & 0xF;
            assert_eq!(v as u8, q[r * n + c], "weight ({r},{c})");
        }
    }
    for c in 0..n {
        assert_eq!(((gz[c / 8] >> (4 * (c % 8))) & 0xF) as u8, zs[c], "zero {c}");
    }
}

// ─── CUDA ───────────────────────────────────────────────────────────────

#[cfg(feature = "cuda")]
pub(super) mod gpu {
    use super::*;
    use crate::serving::kernels::backend::KernelBackend;
    use crate::serving::kernels::cuda_backend::CudaBackend;
    use crate::serving::models::moe::select_executor;
    use crate::serving::models::ForwardContext;

    /// A CUDA device on its own (non-legacy) stream plus a backend sharing it.
    pub(crate) fn gpu() -> Option<(Device, CudaBackend)> {
        match Device::new_cuda_with_stream(0) {
            Ok(d) => {
                let be = CudaBackend::new_with_device(Some(&d), 0).unwrap();
                Some((d, be))
            }
            Err(_) => {
                eprintln!("no CUDA device; skipping");
                None
            }
        }
    }

    /// The single ForwardContext literal in this module (Phase 13: add fields here).
    fn with_ctx<R>(dev: &Device, be: &dyn KernelBackend, f: impl FnOnce(&ForwardContext) -> R) -> R {
        let z = Tensor::zeros(1, DType::U32, dev).unwrap();
        let ctx = ForwardContext {
            kv_quant: None,
            positions: &z,
            block_table: &z,
            slot_mapping: &z,
            context_lens: &z,
            query_start_loc: &[0, 1],
            seq_lens: &[1],
            kv_caches: &[],
            max_context_len: 1,
            is_all_decode: false,
            backend: be,
        };
        f(&ctx)
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap()
    }

    fn rel(got: &Tensor, want: &Tensor) -> f32 {
        let (g, w) = (host(got), host(want));
        assert_eq!(g.len(), w.len());
        assert!(g.iter().all(|v| v.is_finite()), "non-finite output");
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        g.iter().zip(&w).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    /// `l` on `dev` with its Marlin tile copy.
    fn marlin_on(l: &GptqLinear, dev: &Device, be: &CudaBackend) -> GptqLinear {
        let MaybeQuantizedLinear::Gptq(mut g) =
            crate::serving::models::moe::upload_linear(&MaybeQuantizedLinear::Gptq(l.clone()), dev).unwrap()
        else {
            unreachable!()
        };
        assert!(g.reformat_for_marlin(be).unwrap());
        g
    }

    #[test]
    fn cuda_marlin_gemm_matches_dequant() {
        let Some((dev, be)) = gpu() else { return };
        let (k, n) = (256usize, 128usize);
        let l = gptq(41, n, k, 128);
        let g = marlin_on(&l, &dev, &be);
        let deq = l.dequantize(DType::F32).unwrap(); // [N, K]
        for m in [1usize, 5, 33] {
            let x = Rng(m as u64).tensor((m, k), 1.0).to_dtype(DType::F16).unwrap();
            let got = be.marlin_gemm(&x.to_device(&dev).unwrap(), g.qweight_marlin.as_ref().unwrap(), &g.scales, &g.qzeros, 128)
                .unwrap();
            assert_eq!(got.dtype(), DType::F16);
            let want = x.to_dtype(DType::F32).unwrap().matmul(&deq.t().unwrap()).unwrap();
            let r = rel(&got, &want);
            eprintln!("marlin M={m}: rel {r:e}");
            assert!(r <= 1e-2, "M={m}: rel {r}");
        }
    }

    #[test]
    fn cuda_marlin_gemm_offset_view() {
        let Some((dev, be)) = gpu() else { return };
        let (k, n) = (256usize, 128usize);
        let g = marlin_on(&gptq(43, n, k, 128), &dev, &be);
        let big = Rng(8).tensor((12, k), 1.0).to_dtype(DType::F16).unwrap().to_device(&dev).unwrap();
        let view = big.narrow(0, 3, 5).unwrap();
        assert!(view.is_contiguous() && view.layout().start_offset() != 0);
        let copy = view.force_contiguous().unwrap();
        let qm = g.qweight_marlin.as_ref().unwrap();
        let a = be.marlin_gemm(&view, qm, &g.scales, &g.qzeros, 128).unwrap();
        let b = be.marlin_gemm(&copy, qm, &g.scales, &g.qzeros, 128).unwrap();
        assert_eq!(host(&a), host(&b), "narrow()ed input must equal its contiguous copy");
        // And through GptqLinear::forward (F32 activations, cast back).
        let mut g2 = g.clone();
        g2.backend = Some(std::sync::Arc::new(CudaBackend::new_with_device(Some(&dev), 0).unwrap()));
        use candle_core::Module;
        let v32 = big.to_dtype(DType::F32).unwrap();
        let a = g2.forward(&v32.narrow(0, 3, 5).unwrap()).unwrap();
        let b = g2.forward(&v32.narrow(0, 3, 5).unwrap().force_contiguous().unwrap()).unwrap();
        assert_eq!(host(&a), host(&b));
    }

    /// Stacked experts on `dev` plus each expert's dense `[N, K]` F32 dequant.
    pub(crate) fn stacked(e: usize, k: usize, n: usize, g: usize, dev: &Device) -> ((Tensor, Tensor, Tensor), Vec<Tensor>) {
        // Scales rounded to F16 (what the stack stores, as checkpoints do), so
        // the dense reference is the kernel's exact weight.
        let ls: Vec<GptqLinear> = (0..e)
            .map(|x| {
                let mut l = gptq(500 + x as u64, n, k, g);
                l.scales = l.scales.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
                l
            })
            .collect();
        let deq = ls.iter().map(|l| l.dequantize(DType::F32).unwrap()).collect();
        let refs: Vec<&GptqLinear> = ls.iter().collect();
        let (qw, sc, qz) = stack_projection(&refs, ProjShape { k, n, group_size: g }).unwrap();
        ((qw.to_device(dev).unwrap(), sc.to_device(dev).unwrap(), qz.to_device(dev).unwrap()), deq)
    }

    /// Per-row reference: `w[r] * x[r / in_div] @ deq[ids[r]]^T`.
    fn indexed_reference(x: &Tensor, deq: &[Tensor], ids: &[u32], w: Option<&[f32]>, in_div: usize) -> Tensor {
        let x = x.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap();
        let rows: Vec<Tensor> = ids
            .iter()
            .enumerate()
            .map(|(r, &e)| {
                let y = x.narrow(0, r / in_div, 1).unwrap().matmul(&deq[e as usize].t().unwrap()).unwrap();
                match w {
                    Some(w) => (y * w[r] as f64).unwrap(),
                    None => y,
                }
            })
            .collect();
        Tensor::cat(&rows, 0).unwrap()
    }

    fn indexed_case(dtype: DType) {
        let Some((dev, be)) = gpu() else { return };
        let (e, k, n, g) = (8usize, 256usize, 128usize, 128usize);
        let ((qw, sc, qz), deq) = stacked(e, k, n, g, &dev);
        let tol = if dtype == DType::F32 { 1e-5 } else { 1e-2 };
        let (t, topk) = (6usize, 2usize);
        let mut rng = Rng(17);
        // Random ids that never use expert 3; then all rows on expert 5.
        let random: Vec<u32> = (0..t * topk)
            .map(|_| loop {
                let x = rng.below(e) as u32;
                if x != 3 {
                    break x;
                }
            })
            .collect();
        for (case, ids) in [("random (expert 3 unused)", random), ("all on one expert", vec![5u32; t * topk])] {
            let ids_t = Tensor::new(ids.as_slice(), &dev).unwrap();
            // gate/up form: x [T, K], in_div = k, no weights.
            let x = Rng(31).tensor((t, k), 1.0).to_dtype(dtype).unwrap();
            let got = be.moe_w4a16_indexed(&x.to_device(&dev).unwrap(), &qw, &sc, &qz, &ids_t, None, topk, g).unwrap();
            assert_eq!(got.dims(), &[t * topk, n]);
            assert_eq!(got.dtype(), dtype);
            let r = rel(&got, &indexed_reference(&x, &deq, &ids, None, topk));
            eprintln!("{dtype:?} {case} in_div={topk}: rel {r:e}");
            assert!(r <= tol, "{dtype:?} {case} in_div={topk}: rel {r}");
            // down form: act [R, K], in_div = 1, row weights.
            let act = Rng(37).tensor((t * topk, k), 1.0).to_dtype(dtype).unwrap();
            let w: Vec<f32> = (0..t * topk).map(|r| 0.1 + r as f32 * 0.07).collect();
            let w_t = Tensor::new(w.as_slice(), &dev).unwrap();
            let got = be
                .moe_w4a16_indexed(&act.to_device(&dev).unwrap(), &qw, &sc, &qz, &ids_t, Some(&w_t), 1, g)
                .unwrap();
            let r = rel(&got, &indexed_reference(&act, &deq, &ids, Some(&w), 1));
            eprintln!("{dtype:?} {case} in_div=1 weighted: rel {r:e}");
            assert!(r <= tol, "{dtype:?} {case} in_div=1: rel {r}");
        }
        // Offset views of input, ids and weights equal their contiguous copies.
        let big = Rng(3).tensor((20, k), 1.0).to_dtype(dtype).unwrap().to_device(&dev).unwrap();
        let ids_big = Tensor::new(&[1u32, 2, 0, 7, 6, 5, 4, 3, 2, 1], &dev).unwrap();
        let w_big = Tensor::new(&[0.5f32, 1.0, 2.0, 0.25, 1.5, 0.75, 1.0, 1.0, 3.0, 0.1], &dev).unwrap();
        let (xv, iv, wv) = (big.narrow(0, 7, 4).unwrap(), ids_big.narrow(0, 2, 4).unwrap(), w_big.narrow(0, 3, 4).unwrap());
        let a = be.moe_w4a16_indexed(&xv, &qw, &sc, &qz, &iv, Some(&wv), 1, g).unwrap();
        let fc = |t: &Tensor| t.force_contiguous().unwrap();
        let b = be.moe_w4a16_indexed(&fc(&xv), &qw, &sc, &qz, &fc(&iv), Some(&fc(&wv)), 1, g).unwrap();
        assert_eq!(host(&a), host(&b), "{dtype:?}: offset views");
    }

    #[test]
    fn cuda_moe_w4a16_indexed_matches_dequant_f16() {
        indexed_case(DType::F16);
    }

    #[test]
    fn cuda_moe_w4a16_indexed_matches_dequant_bf16() {
        indexed_case(DType::BF16);
    }

    #[test]
    fn cuda_moe_w4a16_indexed_matches_dequant_f32() {
        indexed_case(DType::F32);
    }

    #[test]
    fn cuda_moe_w4a16_indexed_rejects_bad_shapes() {
        let Some((dev, be)) = gpu() else { return };
        let ((qw, sc, qz), _) = stacked(2, 128, 64, 128, &dev);
        let x = Tensor::zeros((2, 128), DType::F32, &dev).unwrap();
        let ids = Tensor::new(&[0u32, 1, 1], &dev).unwrap();
        let e = be.moe_w4a16_indexed(&x, &qw, &sc, &qz, &ids, None, 2, 128).err().unwrap().to_string();
        assert!(e.contains("3 rows"), "{e}");
        let x96 = Tensor::zeros((3, 96), DType::F32, &dev).unwrap();
        let e = be.moe_w4a16_indexed(&x96, &qw, &sc, &qz, &ids, None, 1, 128).err().unwrap().to_string();
        assert!(e.contains("K=96"), "{e}");
    }

    // ─── Executor over the GPTQ Qwen3-MoE fixture's layer 0 ──────────────

    pub(crate) struct LayerFx {
        pub(crate) _dir: tempfile::TempDir,
        pub(crate) router: Tensor, // F32 [E, H], CPU
        pub(crate) experts: ExpertWeights,
        pub(crate) cfg: RouterConfig,
        pub(crate) h: usize,
        /// Bytes of every expert's qweight + qzeros (u32) + scales (f16) in layer 0.
        pub(crate) packed_bytes: usize,
    }

    /// Layer-0 router + CPU-resident GPTQ experts of `qwen3_moe_gptq_params()`
    /// read from the written fixture, with the loader's v1 zero normalization.
    pub(crate) fn layer0_fixture() -> LayerFx {
        use crate::serving::testing::tiny_qwen_moe::{qwen3_moe_gptq_params, write_tiny_qwen_moe};
        let p = qwen3_moe_gptq_params();
        let d = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe(d.path(), &p).unwrap();
        let mut w = candle_core::safetensors::load(d.path().join("model.safetensors"), &Device::Cpu).unwrap();
        for (name, t) in w.iter_mut() {
            if name.ends_with(".qweight") || name.ends_with(".qzeros") {
                *t = crate::serving::safetensors_loader::packed_to_u32(t.clone()).unwrap();
            }
            if name.ends_with(".qzeros") {
                *t = crate::serving::safetensors_loader::gptq_zeros_add_one(t).unwrap();
            }
        }
        let mut packed_bytes = 0;
        for (name, t) in &w {
            if name.starts_with("model.layers.0.mlp.experts.")
                && (name.ends_with(".qweight") || name.ends_with(".qzeros") || name.ends_with(".scales"))
            {
                packed_bytes += t.elem_count() * t.dtype().size_in_bytes();
            }
        }
        let experts = load_quantized_experts(&ExpertLoadSpec {
            weights: &w,
            prefix: "model.layers.0.mlp.experts".into(),
            num_experts: p.num_experts,
            device: Device::Cpu,
            dtype: DType::F32,
            quantization: QuantizationMethod::Gptq,
        })
        .unwrap();
        let router = w["model.layers.0.mlp.gate.weight"].to_dtype(DType::F32).unwrap();
        LayerFx {
            _dir: d,
            router,
            experts,
            cfg: RouterConfig::softmax_greedy(p.num_experts, p.top_k, p.norm_topk_prob),
            h: p.hidden,
            packed_bytes,
        }
    }

    fn block(f: &LayerFx, choice: ExecutorChoice, dev: &Device) -> MoeBlock {
        MoeBlock::new(
            0,
            dense(f.router.to_device(dev).unwrap()),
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

    #[test]
    fn cuda_w4a16_matches_grouped() {
        let Some((dev, be)) = gpu() else { return };
        let f = layer0_fixture();
        let w4 = block(&f, ExecutorChoice::Force(ExecutorKind::IndexedW4A16), &dev);
        let grouped = block(&f, ExecutorChoice::Force(ExecutorKind::Grouped), &dev);
        assert_eq!(w4.executor_kind(), ExecutorKind::IndexedW4A16);
        for t in [1usize, 7, 64, 1024] {
            for dtype in [DType::F32, DType::BF16] {
                let x = Rng(t as u64 + 1).tensor((t, f.h), 1.0).to_dtype(dtype).unwrap().to_device(&dev).unwrap();
                // Grouped's router sees the same activations (cast to F32 for the F32 router).
                let (a, b) = with_ctx(&dev, &be, |ctx| (w4.forward(&x, ctx).unwrap(), grouped.forward(&x, ctx).unwrap()));
                assert_eq!(a.dtype(), dtype);
                let r = rel(&a, &b);
                let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
                eprintln!("w4a16 vs grouped T={t} {dtype:?}: rel max_abs {r:e}");
                assert!(r <= tol, "T={t} {dtype:?}: rel {r}");
            }
        }
        dev.synchronize().unwrap();
        assert_eq!(w4.stats().host_syncs(), 0, "IndexedW4A16 must not sync");
        assert_eq!(w4.stats().calls(ExecutorKind::IndexedW4A16), 8);
        assert!(grouped.stats().host_syncs() > 0);
    }

    #[test]
    fn cuda_w4a16_auto_kind_and_zero_syncs() {
        let Some((dev, be)) = gpu() else { return };
        let f = layer0_fixture();
        let b = block(&f, ExecutorChoice::Auto, &dev);
        assert_eq!(b.executor_kind(), ExecutorKind::IndexedW4A16, "Auto on CUDA GPTQ picks IndexedW4A16");
        assert!(b.executor().weights().is_none() && b.clone().experts_mut().is_none());
        with_ctx(&dev, &be, |ctx| {
            for t in [1usize, 5, 300] {
                let x = Rng(t as u64).tensor((t, f.h), 1.0).to_device(&dev).unwrap();
                assert_eq!(b.forward(&x, ctx).unwrap().dims(), &[t, f.h]);
            }
        });
        dev.synchronize().unwrap();
        assert_eq!(b.stats().calls(ExecutorKind::IndexedW4A16), 3);
        assert_eq!(b.stats().calls(ExecutorKind::Grouped), 0);
        let s = b.stats().take_step().unwrap().unwrap();
        assert_eq!((s.moe_layers, s.host_syncs), (3, 0));
        assert!(s.nonfinite_tokens.is_empty());
    }

    #[test]
    fn cuda_w4a16_force_unaligned_errors() {
        let Some((dev, _be)) = gpu() else { return };
        // moe_inter 96: gate/up N = 96 is not a multiple of 64.
        let (e, h, i) = (4usize, 128usize, 96usize);
        let w = gptq_experts(3, e, h, i, 32);
        let cfg = RouterConfig::softmax_greedy(e, 2, true);
        let router = dense(Rng(1).tensor((e, h), 0.2).to_device(&dev).unwrap());
        let forced = MoeBlock::new(
            0,
            router,
            None,
            cfg.clone(),
            w.clone(),
            None,
            MoeStats::new(),
            ExecutorChoice::Force(ExecutorKind::IndexedW4A16),
            &dev,
        );
        let msg = forced.err().expect("forced w4a16 must not fall back").to_string();
        assert!(msg.contains("w4a16 unavailable") && msg.contains("N=96"), "{msg}");
        let (exec, reason) = select_executor(ExecutorChoice::Auto, w, &cfg, &dev).unwrap();
        assert_eq!(exec.kind(), ExecutorKind::Grouped);
        assert!(reason.contains("w4a16: ") && reason.contains("alignment"), "{reason}");
    }

    #[test]
    fn cuda_w4a16_device_bytes_no_raw_copy() {
        let Some((dev, _be)) = gpu() else { return };
        let f = layer0_fixture();
        let exec = try_build(&f.experts, &f.cfg, &dev).unwrap();
        let bytes = exec.device_bytes();
        eprintln!("layer0 experts: packed {} bytes, executor device_bytes {bytes}", f.packed_bytes);
        assert!(bytes as f64 <= 1.05 * f.packed_bytes as f64, "{bytes} vs packed {}", f.packed_bytes);
        assert!(bytes as f64 >= 0.95 * f.packed_bytes as f64);
        // Stacked shapes and dtypes.
        let ex = IndexedW4A16Executor::build(&f.experts, check_experts(&f.experts, &f.cfg).unwrap(), &dev)
            .unwrap();
        let [g, _, d] = ex.stacked();
        assert_eq!(g.qweight.dims(), &[16, 128 / 16, 256 / 64, 128]);
        assert_eq!(d.scales.dims(), &[16, 2, 128]);
        assert_eq!(d.scales.dtype(), DType::F16);
        assert!(g.qweight.device().is_cuda());
    }
}

/// VRAM accounting needs a quiet device pool: run in a child process.
#[cfg(feature = "cuda")]
mod vram {
    use super::*;

    /// Number of `#[ignore]`d tests the child must run.
    const CHILD_TESTS: usize = 1;

    #[test]
    fn cuda_w4a16_vram_suite() {
        if Device::new_cuda_with_stream(0).is_err() {
            eprintln!("no CUDA device; skipping");
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["serving::models::moe_w4a16::tests::vram::cuda_w4a16_no_double_vram", "--ignored", "--test-threads=1", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("{stdout}\n{stderr}");
        assert!(out.status.success(), "GPU child failed:\n{stdout}\n{stderr}");
        let ok = stdout.lines().filter(|l| l.starts_with("test ") && l.ends_with("... ok")).count();
        assert_eq!(ok, CHILD_TESTS, "child ran {ok} tests:\n{stdout}");
    }

    /// (driver free bytes, device mempool USED_MEM_CURRENT) after a sync.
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

    /// Loading the GPTQ Qwen3-MoE fixture through the real loader on CUDA
    /// (Auto -> IndexedW4A16 in every MoE layer) adds at most 1.3x the model's
    /// packed + dense weight bytes to the device pool. A kept raw qweight next
    /// to the Marlin stack (the v1.0 activate_marlin double copy) would add
    /// ~1x the expert bytes on top.
    #[test]
    #[ignore = "GPU: run in a child process by cuda_w4a16_vram_suite"]
    fn cuda_w4a16_no_double_vram() {
        use crate::serving::models::moe::ExecutorKind;
        use crate::serving::testing::tiny_qwen_moe::{qwen3_moe_gptq_params, write_tiny_qwen_moe};
        let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
        let d = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe(d.path(), &qwen3_moe_gptq_params()).unwrap();
        // Bytes the model is expected to hold: packed tensors as stored (u32 /
        // f16 scales), dense float tensors at F32 (quantized models keep the
        // residual stream, norms, router, embed and lm_head in F32). g_idx is
        // not kept.
        let w = candle_core::safetensors::load(d.path().join("model.safetensors"), &Device::Cpu).unwrap();
        let (mut expected, mut expert_bytes) = (0usize, 0usize);
        for (name, t) in &w {
            let b = if name.ends_with(".g_idx") {
                0
            } else if name.ends_with(".qweight") || name.ends_with(".qzeros") || name.ends_with(".scales") {
                t.elem_count() * t.dtype().size_in_bytes()
            } else {
                t.elem_count() * 4
            };
            expected += b;
            if name.contains(".mlp.experts.") {
                expert_bytes += b;
            }
        }
        let (free0, used0) = mem_state(&dev);
        let model = crate::serving::safetensors_loader::load_model_from_safetensors_with_moe_choice(
            d.path(),
            &dev,
            QuantizationMethod::None,
            None,
            DType::F32,
            Some(ExecutorChoice::Auto),
        )
        .unwrap();
        let (free1, used1) = mem_state(&dev);
        assert!(model.moe_executor_kinds().iter().all(|k| *k == ExecutorKind::IndexedW4A16));
        let used = used1.saturating_sub(used0) as f64;
        let ratio = used / expected as f64;
        eprintln!(
            "GPTQ fixture: expected {expected} bytes ({expert_bytes} experts); pool used delta {used} ({ratio:.3}x); mem_get_info drop {}",
            free0.saturating_sub(free1)
        );
        assert!(ratio <= 1.3, "pool delta {used} is {ratio:.3}x the weight bytes {expected}");
        assert!(used + 0.5 * (expert_bytes as f64) < (expected + expert_bytes) as f64);
        drop(model);
    }
}
