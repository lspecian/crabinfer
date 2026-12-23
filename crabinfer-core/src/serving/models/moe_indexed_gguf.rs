//! `IndexedGguf` expert executor (21-01): candle's `QTensor::indexed_moe_forward`
//! over the stacked GGUF expert tensors (`ffn_{gate,up,down}_exps`), on Metal.
//!
//! Zero host syncs: `run` reads only the device tensors `plan.topk_ids` /
//! `plan.topk_w`; candle reads the expert ids from a device buffer (decode
//! `mul_mv_id`, prefill GPU route-count/compact + `mul_mm_routed`). The
//! composition follows candle `fused_moe.rs:249-257` (21-RESEARCH Pattern 2).
//!
//! Metal only: `indexed_moe_forward` panics on CPU tensors, and CUDA keeps its
//! own Auto order (FusedHalf, then IndexedW4A16). `try_build` returns `Err` on
//! every other device, never panics.
//!
//! Public test surface (later plans must not change it): [`try_build`] plus
//! `ExpertExecutor::run` / `kind`.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Result, Tensor, D};

use super::moe::{fresh, ExecutorKind, ExpertExecutor, ExpertWeights, RoutePlan, RouterConfig};
use super::ForwardContext;

/// Stacked GGUF experts driven by `indexed_moe_forward`.
pub(crate) struct IndexedGgufExecutor {
    /// `[E, I, H]`.
    gate: Arc<QTensor>,
    /// `[E, I, H]`.
    up: Arc<QTensor>,
    /// `[E, H, I]`.
    down: Arc<QTensor>,
    num_experts: usize,
    hidden: usize,
    inter: usize,
}

/// GGML weight types the Metal indexed MoE kernels accept at the pin.
fn supported(dtype: GgmlDType) -> bool {
    !matches!(dtype, GgmlDType::Q8_1 | GgmlDType::Q8K | GgmlDType::BF16)
}

/// Build the executor, or the reason it is unavailable.
pub(crate) fn try_build(
    experts: &ExpertWeights,
    cfg: &RouterConfig,
    device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    if !device.is_metal() {
        return Err(format!(
            "device {:?} is not Metal (indexed_moe_forward panics on CPU; CUDA keeps its own Auto order)",
            device.location()
        ));
    }
    let ExpertWeights::GgufStacked { gate, up, down } = experts else {
        return Err("experts are not GGUF stacked (indexed_gguf needs ffn_*_exps QTensors)".to_string());
    };
    for (name, q) in [("gate", gate), ("up", up), ("down", down)] {
        if !supported(q.dtype()) {
            return Err(format!("{name} experts are {:?} (Metal indexed MoE does not support it)", q.dtype()));
        }
        if !q.device().same_device(device) {
            return Err(format!("{name} experts are on {:?}, not the target device", q.device().location()));
        }
    }
    let (e, i, h) = gate.shape().dims3().map_err(|e| format!("gate shape: {e}"))?;
    if up.shape().dims() != [e, i, h] || down.shape().dims() != [e, h, i] {
        return Err(format!(
            "shapes gate {:?} up {:?} down {:?} (need [E, I, H] / [E, H, I])",
            gate.shape().dims(),
            up.shape().dims(),
            down.shape().dims()
        ));
    }
    if h % 32 != 0 || i % 32 != 0 {
        return Err(format!("hidden {h} / expert width {i} not divisible by 32"));
    }
    if e != cfg.num_experts {
        return Err(format!("{e} experts loaded, router expects {}", cfg.num_experts));
    }
    Ok(Arc::new(IndexedGgufExecutor {
        gate: Arc::clone(gate),
        up: Arc::clone(up),
        down: Arc::clone(down),
        num_experts: e,
        hidden: h,
        inter: i,
    }))
}

impl ExpertExecutor for IndexedGgufExecutor {
    fn kind(&self) -> ExecutorKind {
        ExecutorKind::IndexedGguf
    }

    fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext) -> Result<Tensor> {
        let (t, h) = x.dims2()?;
        if plan.num_tokens != t {
            candle_core::bail!("IndexedGgufExecutor: plan has {} tokens, x has {t}", plan.num_tokens);
        }
        if plan.num_experts != self.num_experts {
            candle_core::bail!(
                "IndexedGgufExecutor: plan has {} experts, executor holds {}",
                plan.num_experts,
                self.num_experts
            );
        }
        if h != self.hidden {
            candle_core::bail!("IndexedGgufExecutor: hidden {h}, experts expect {}", self.hidden);
        }
        let k = plan.top_k;
        // indexed MoE needs contiguous F32 input and U32 ids (Pitfall 6).
        let xf = fresh(&x.to_dtype(DType::F32)?)?.reshape((t, 1, h))?;
        let ids = fresh(&plan.topk_ids)?;
        let g = self.gate.indexed_moe_forward(&xf, &ids)?; // [T, k, I]
        let u = self.up.indexed_moe_forward(&xf, &ids)?; // [T, k, I]
        let a = ctx
            .backend
            .fused_silu_mul(&g.reshape((t * k, self.inter))?, &u.reshape((t * k, self.inter))?)?
            .reshape((t, k, self.inter))?;
        let a = fresh(&a)?;
        let d = self.down.indexed_moe_forward(&a, &ids)?; // [T, k, H]
        let w = plan.topk_w.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?; // [T, k, 1]
        let y = d.broadcast_mul(&w)?.sum(1)?; // [T, H]
        y.to_dtype(x.dtype())
    }

    fn device_bytes(&self) -> usize {
        self.gate.storage_size_in_bytes() + self.up.storage_size_in_bytes() + self.down.storage_size_in_bytes()
    }
}

#[cfg(test)]
#[path = "moe_indexed_gguf_tests.rs"]
mod tests;
