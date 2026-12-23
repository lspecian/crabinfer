//! `IndexedW4A16` expert executor: GPTQ experts stacked in the Marlin tile
//! layout and run through one expert-indexed W4A16 kernel per projection, with
//! zero host syncs per layer. Also the quantized expert loader.
//!
//! Pipeline per routing chunk (`ids = topk_ids.flatten()`, `R = T*k` rows in
//! slot order `t*k + j`):
//! 1. `gate = moe_w4a16_indexed(x, gate_*, ids, None, in_div = k)`  -> `[R, I]`
//! 2. `up   = moe_w4a16_indexed(x, up_*,   ids, None, in_div = k)`  -> `[R, I]`
//! 3. `act  = fused_silu_mul(gate, up)`
//! 4. `y    = moe_w4a16_indexed(act, down_*, ids, topk_w, in_div = 1)` -> `[R, H]`
//! 5. `y.reshape(T, k, H).sum(1)` (in f32), cast to `x`'s dtype.
//!
//! Three indexed launches per layer and no per-expert loop. Only `RoutePlan`
//! device tensors are used (`plan.host()` is never called). Every tensor
//! handed to a raw-pointer kernel goes through [`fresh`](super::moe::fresh).
//! The kernel is an NVRTC driver-API kernel (`CudaBackend::get_func`), not a
//! runtime-API launch, so no load-time warm-up is needed (12-03's cudart
//! graph-capture issue does not apply).
//!
//! Residency: the loader keeps `*.mlp.experts.*` on the CPU for MoE
//! architectures on CUDA (12-04). `try_build` reformats and stacks on the host
//! and uploads each stacked tensor once; the raw GPTQ `qweight` is never put on
//! the GPU (no Marlin double copy).
//!
//! AWQ experts are accepted only by `Grouped` (per-expert `AwqLinear`);
//! `try_build` rejects them explicitly. The loader converts AutoAWQ's
//! column-packed layout to the GPTQ layout (see
//! `quantization::awq_to_gptq_layout`), which `awq_grouped_parity` checks.

use std::sync::Arc;

use candle_core::{Device, Result, Tensor};

use super::moe::{ExpertExecutor, ExpertLoadSpec, ExpertWeights, RouterConfig};
use super::SwiGluMlp;
use crate::serving::quantization::{GptqLinear, MaybeQuantizedLinear};
use crate::serving::safetensors_loader::load_proj_auto;

/// Shape of one projection, identical across experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProjShape {
    /// in_features.
    pub k: usize,
    /// out_features.
    pub n: usize,
    pub group_size: usize,
}

const PROJ_NAMES: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

fn proj_of(m: &SwiGluMlp, p: usize) -> &MaybeQuantizedLinear {
    match p {
        0 => &m.gate,
        1 => &m.up,
        _ => &m.down,
    }
}

fn kind_name(l: &MaybeQuantizedLinear) -> &'static str {
    match l {
        MaybeQuantizedLinear::QMatMul(_) => "dense/GGUF",
        MaybeQuantizedLinear::Gptq(_) => "GPTQ",
        MaybeQuantizedLinear::Awq(_) => "AWQ",
        MaybeQuantizedLinear::Int8(_) => "INT8",
        MaybeQuantizedLinear::Fp8(_) => "FP8",
    }
}

/// Device-independent eligibility check: GPTQ experts with Marlin-aligned,
/// uniform shapes. Returns `[gate, up, down]` shapes or the rejection reason.
pub(crate) fn check_experts(experts: &ExpertWeights, cfg: &RouterConfig) -> std::result::Result<[ProjShape; 3], String> {
    let mlps = match experts {
        ExpertWeights::Quantized(m) => m,
        ExpertWeights::Dense { .. } => return Err("dense experts (w4a16 needs GPTQ experts)".to_string()),
        ExpertWeights::GgufStacked { .. } => {
            return Err("GGUF stacked experts (w4a16 needs GPTQ experts)".to_string())
        }
    };
    let e = mlps.len();
    if e == 0 {
        return Err("no experts".to_string());
    }
    if e != cfg.num_experts {
        return Err(format!("{e} experts loaded, router expects {}", cfg.num_experts));
    }
    let mut shapes = [ProjShape { k: 0, n: 0, group_size: 0 }; 3];
    for (x, m) in mlps.iter().enumerate() {
        for (p, name) in PROJ_NAMES.iter().enumerate() {
            let g = match proj_of(m, p) {
                MaybeQuantizedLinear::Gptq(g) => g,
                MaybeQuantizedLinear::Awq(_) => {
                    return Err(format!(
                        "AWQ experts (expert {x} {name}): AWQ packing unverified for the indexed kernel; AWQ experts run through grouped"
                    ))
                }
                other => return Err(format!("expert {x} {name} is {} (w4a16 needs GPTQ)", kind_name(other))),
            };
            if g.bias.is_some() {
                return Err(format!("expert {x} {name} has a bias (unsupported by w4a16)"));
            }
            let s = ProjShape { k: g.in_features(), n: g.out_features(), group_size: g.group_size() };
            if x == 0 {
                shapes[p] = s;
            } else if s != shapes[p] {
                return Err(format!("expert {x} {name} shape {s:?} differs from expert 0 {:?}", shapes[p]));
            }
        }
    }
    let [gate, up, down] = shapes;
    if gate != up || down.k != gate.n || down.n != gate.k {
        return Err(format!("inconsistent gate {gate:?} / up {up:?} / down {down:?}"));
    }
    for (p, s) in shapes.iter().enumerate() {
        let name = PROJ_NAMES[p];
        if s.n % 64 != 0 || s.k % 16 != 0 {
            return Err(format!("{name} N={} K={}: Marlin alignment needs N % 64 == 0 and K % 16 == 0", s.n, s.k));
        }
        if s.group_size == 0 || s.group_size % 16 != 0 || s.k % s.group_size != 0 {
            return Err(format!(
                "{name} group_size {} must be a multiple of 16 dividing K={}",
                s.group_size, s.k
            ));
        }
    }
    Ok(shapes)
}

/// Build the IndexedW4A16 executor, or explain why it is unavailable.
pub(crate) fn try_build(
    experts: &ExpertWeights,
    cfg: &RouterConfig,
    device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    let shapes = check_experts(experts, cfg)?;
    if !device.is_cuda() {
        return Err("device is not CUDA".to_string());
    }
    build_cuda(experts, shapes, device)
}

#[cfg(feature = "cuda")]
fn build_cuda(
    experts: &ExpertWeights,
    shapes: [ProjShape; 3],
    device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    cuda_impl::IndexedW4A16Executor::build(experts, shapes, device).map(|e| Arc::new(e) as Arc<dyn ExpertExecutor>)
}

#[cfg(not(feature = "cuda"))]
fn build_cuda(
    _experts: &ExpertWeights,
    _shapes: [ProjShape; 3],
    _device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    Err("cuda feature disabled".to_string())
}

#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(crate) use cuda_impl::IndexedW4A16Executor;

/// `{prefix}.g_idx` must be the sequential `i / group_size` map (desc_act =
/// false). The GPTQ dequant paths (CPU, naive CUDA, Marlin, indexed) ignore
/// g_idx, so an act-order checkpoint would silently produce wrong outputs.
fn check_sequential_g_idx(spec: &ExpertLoadSpec, prefix: &str, linear: &MaybeQuantizedLinear) -> Result<()> {
    let Some(g_idx) = spec.weights.get(&format!("{prefix}.g_idx")) else { return Ok(()) };
    let group = match linear {
        MaybeQuantizedLinear::Gptq(g) => g.group_size(),
        MaybeQuantizedLinear::Awq(a) => a.group_size(),
        _ => return Ok(()),
    };
    let v: Vec<i64> = g_idx.to_device(&Device::Cpu)?.to_dtype(candle_core::DType::I64)?.flatten_all()?.to_vec1()?;
    if let Some(i) = v.iter().enumerate().position(|(i, &g)| g != (i / group) as i64) {
        return Err(candle_core::Error::Msg(format!(
            "{prefix}.g_idx is not sequential at {i} (desc_act / act-order GPTQ experts are not supported)"
        )));
    }
    Ok(())
}

/// Per expert `load_proj_auto` for gate/up/down -> `ExpertWeights::Quantized`.
///
/// `{prefix}.{e}.{proj}.qweight` present -> GPTQ/AWQ (per `spec.quantization`);
/// otherwise the dense `.weight` is loaded with `spec.quantization` applied at
/// load time (runtime INT8/GPTQ re-quantization, as before Phase 12). Packed
/// tensors stay where the weights map holds them (CPU for MoE on CUDA); the
/// executor uploads them. GPTQ v1 zeros are already normalized by the loader.
pub(crate) fn load_quantized_experts(spec: &ExpertLoadSpec) -> Result<ExpertWeights> {
    let mut out = Vec::with_capacity(spec.num_experts);
    for e in 0..spec.num_experts {
        let p = format!("{}.{e}", spec.prefix);
        let load = |proj: &str| -> Result<MaybeQuantizedLinear> {
            let prefix = format!("{p}.{proj}");
            let l = load_proj_auto(spec.weights, &prefix, &spec.device, spec.quantization, spec.dtype)?;
            check_sequential_g_idx(spec, &prefix, &l)?;
            Ok(l)
        };
        out.push(SwiGluMlp::new(load("gate_proj")?, load("down_proj")?, load("up_proj")?));
    }
    Ok(ExpertWeights::Quantized(out))
}

/// Host-side stacking of one projection for all experts:
/// (`qweight_marlin [E, K/16, N/64, 128]`, `scales [E, K/g, N]` f16,
/// `qzeros [E, K/g, N/8]`), all on the CPU.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn stack_projection(gptqs: &[&GptqLinear], s: ProjShape) -> Result<(Tensor, Tensor, Tensor)> {
    use candle_core::DType;
    use rayon::prelude::*;
    let e = gptqs.len();
    let cpu = Device::Cpu;
    let raw: Vec<Vec<u32>> = gptqs
        .iter()
        .map(|g| g.qweight.to_device(&cpu)?.flatten_all()?.to_vec1::<u32>())
        .collect::<Result<_>>()?;
    let per = (s.k / 16) * (s.n / 64) * 128;
    let mut marlin = vec![0u32; e * per];
    marlin.par_chunks_mut(per).zip(raw.par_iter()).for_each(|(dst, src)| {
        dst.copy_from_slice(&crate::serving::quantization::reformat_gptq_to_marlin(src, s.k, s.n));
    });
    drop(raw);
    let qw = Tensor::from_vec(marlin, (e, s.k / 16, s.n / 64, 128), &cpu)?;
    let scales = gptqs
        .iter()
        .map(|g| g.scales.to_device(&cpu)?.to_dtype(DType::F16))
        .collect::<Result<Vec<_>>>()?;
    let scales = Tensor::stack(&scales, 0)?;
    let zeros = gptqs.iter().map(|g| g.qzeros.to_device(&cpu)).collect::<Result<Vec<_>>>()?;
    let zeros = Tensor::stack(&zeros, 0)?;
    let groups = s.k / s.group_size;
    if scales.dims() != [e, groups, s.n] || zeros.dims() != [e, groups, s.n / 8] || zeros.dtype() != DType::U32 {
        return Err(candle_core::Error::Msg(format!(
            "stacked scales {:?} / qzeros {:?} {:?} do not match {s:?}",
            scales.dims(),
            zeros.dims(),
            zeros.dtype()
        )));
    }
    Ok((qw, scales, zeros))
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{stack_projection, ProjShape};
    use crate::serving::models::moe::{fresh, ExecutorKind, ExpertExecutor, ExpertWeights, RoutePlan};
    use crate::serving::models::ForwardContext;
    use crate::serving::quantization::{GptqLinear, MaybeQuantizedLinear};

    /// One projection's stacked Marlin weights on the device.
    pub(crate) struct StackedProj {
        pub(crate) qweight: Tensor,
        pub(crate) scales: Tensor,
        pub(crate) qzeros: Tensor,
        pub(crate) shape: ProjShape,
    }

    impl StackedProj {
        fn bytes(&self) -> usize {
            [&self.qweight, &self.scales, &self.qzeros]
                .iter()
                .map(|t| t.elem_count() * t.dtype().size_in_bytes())
                .sum()
        }
    }

    pub(crate) struct IndexedW4A16Executor {
        gate: StackedProj,
        up: StackedProj,
        down: StackedProj,
        num_experts: usize,
    }

    impl IndexedW4A16Executor {
        pub(crate) fn build(
            experts: &ExpertWeights,
            shapes: [ProjShape; 3],
            device: &Device,
        ) -> std::result::Result<Self, String> {
            let ExpertWeights::Quantized(mlps) = experts else {
                return Err("dense experts (w4a16 needs GPTQ experts)".to_string());
            };
            let pick = |p: usize| -> Vec<&GptqLinear> {
                mlps.iter()
                    .map(|m| match super::proj_of(m, p) {
                        MaybeQuantizedLinear::Gptq(g) => g,
                        _ => unreachable!("check_experts admits GPTQ only"),
                    })
                    .collect()
            };
            let mut stacked = Vec::with_capacity(3);
            for (p, shape) in shapes.iter().enumerate() {
                let name = super::PROJ_NAMES[p];
                let (qw, sc, qz) = stack_projection(&pick(p), *shape).map_err(|e| format!("stacking {name}: {e}"))?;
                let upload = |t: Tensor| t.to_device(device).map_err(|e| format!("upload {name}: {e}"));
                stacked.push(StackedProj { qweight: upload(qw)?, scales: upload(sc)?, qzeros: upload(qz)?, shape: *shape });
            }
            let down = stacked.pop().unwrap();
            let up = stacked.pop().unwrap();
            let gate = stacked.pop().unwrap();
            Ok(Self { gate, up, down, num_experts: mlps.len() })
        }

        #[cfg(test)]
        pub(crate) fn stacked(&self) -> [&StackedProj; 3] {
            [&self.gate, &self.up, &self.down]
        }
    }

    fn bail<T>(msg: String) -> Result<T> {
        Err(candle_core::Error::Msg(msg))
    }

    impl ExpertExecutor for IndexedW4A16Executor {
        fn kind(&self) -> ExecutorKind {
            ExecutorKind::IndexedW4A16
        }

        fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext) -> Result<Tensor> {
            let (t, h) = x.dims2()?;
            if h != self.gate.shape.k {
                return bail(format!("IndexedW4A16Executor: x hidden {h}, experts {}", self.gate.shape.k));
            }
            if plan.num_tokens != t || plan.num_experts != self.num_experts {
                return bail(format!(
                    "IndexedW4A16Executor: plan {} tokens / {} experts, x {t} tokens, executor {} experts",
                    plan.num_tokens, plan.num_experts, self.num_experts
                ));
            }
            if !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                return bail(format!("IndexedW4A16Executor: activation dtype {:?}", x.dtype()));
            }
            let k = plan.top_k;
            let be = ctx.backend;
            let xin = fresh(x)?;
            let ids = fresh(&plan.topk_ids.flatten_all()?)?; // [T*k] u32, slot order
            let (g, u, d) = (&self.gate, &self.up, &self.down);
            let gate = be.moe_w4a16_indexed(&xin, &g.qweight, &g.scales, &g.qzeros, &ids, None, k, g.shape.group_size)?;
            let up = be.moe_w4a16_indexed(&xin, &u.qweight, &u.scales, &u.qzeros, &ids, None, k, u.shape.group_size)?;
            let act = fresh(&be.fused_silu_mul(&fresh(&gate)?, &fresh(&up)?)?)?; // [T*k, I]
            let w = fresh(&plan.topk_w.flatten_all()?.to_dtype(DType::F32)?)?; // [T*k]
            let y = be.moe_w4a16_indexed(&act, &d.qweight, &d.scales, &d.qzeros, &ids, Some(&w), 1, d.shape.group_size)?;
            y.to_dtype(DType::F32)?.reshape((t, k, h))?.sum(1)?.to_dtype(x.dtype())
        }

        fn device_bytes(&self) -> usize {
            self.gate.bytes() + self.up.bytes() + self.down.bytes()
        }
    }
}

#[cfg(test)]
#[path = "moe_w4a16_tests.rs"]
mod tests;
