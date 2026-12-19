//! Next-layer expert prefetch (plan 14-08, OFFL-07; default off).
//!
//! At offloaded MoE layer `l` the [`NextLayerPredictor`] applies layer `l + 1`'s
//! router to layer `l`'s MoE input (`logits_next = x_l @ W_router(l+1)^T`, a
//! tiny `[T, E]` f32 tensor). On CUDA it is computed on S0 before the layer's
//! single pinned D2H and copied in the same transfer, so the layer still waits
//! on the host exactly once. The host ranks experts with [`predict_topk`] and
//! stages up to P non-resident pinned experts into a ring prefetch partition on
//! the copy stream S1, after layer `l`'s hit GEMMs are enqueued and before its
//! CPU misses run, so the copies overlap the CPU phase. At layer `l + 1` the
//! assignments that miss the decode cache but hit the prefetch partition run on
//! the GPU (a second slot launch over the ring tensors) and count as hits; the
//! partition's last-use event is recorded after that launch.
//!
//! Approximation (documented, deliberate): layer `l + 1`'s router really sees
//! `post_attention_layernorm(l + 1)` of the residual stream after layer `l + 1`'s
//! attention. We use layer `l`'s MoE input instead (no extra norm or attention):
//! consecutive layers' residual streams are highly correlated, and a wrong guess
//! only costs PCIe bandwidth (the expert computes on the CPU as before).
//!
//! Prefetch runs on all-decode forwards only. In prefill the CUDA ring already
//! streams every non-resident pinned expert with at least tau tokens, so a
//! prediction would only duplicate those copies.
//!
//! Layers whose router is quantized (e.g. a GPTQ router) share no router
//! weight with the store; prefetch INTO such a layer is disabled (one INFO line
//! at load), the other layers keep it.

use candle_core::{DType, Result, Tensor};

use super::adapt::SlotBackendKind;
use super::cache::VramExpertCache;
use super::{ExpertStore, LayerPlacement};

/// Cap on experts prefetched per layer on CUDA (and the partition size there).
pub const MAX_PREFETCH_CUDA: usize = 4;
/// `OffloadConfig::prefetch_per_layer` default (the host-backend budget).
pub const DEFAULT_PREFETCH_PER_LAYER: usize = 2;

/// Rank experts for the next layer from its router logits (`[T, E]` row-major):
/// per token the softmax probabilities of its top-`k` experts are summed per
/// expert; the result keeps experts that are not resident, not already in the
/// ring, pinned, and have a positive score, ranked by score (ties: lower id),
/// at most `budget`.
pub fn predict_topk(
    logits: &[f32],
    num_experts: usize,
    k: usize,
    resident: &[bool],
    ring_has: &[bool],
    pinned: &[bool],
    budget: usize,
) -> Vec<u32> {
    if budget == 0 || num_experts == 0 || k == 0 {
        return Vec::new();
    }
    let mut score = vec![0f64; num_experts];
    let mut idx: Vec<usize> = Vec::with_capacity(num_experts);
    for row in logits.chunks_exact(num_experts) {
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        if !m.is_finite() {
            continue;
        }
        let z: f64 = row.iter().map(|&v| ((v - m) as f64).exp()).sum();
        idx.clear();
        idx.extend(0..num_experts);
        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        for &e in idx.iter().take(k) {
            score[e] += ((row[e] - m) as f64).exp() / z;
        }
    }
    let flag = |v: &[bool], e: usize| v.get(e).copied().unwrap_or(false);
    let mut cand: Vec<(f64, u32)> = (0..num_experts)
        .filter(|&e| score[e] > 0.0 && !flag(resident, e) && !flag(ring_has, e) && pinned.get(e).copied().unwrap_or(true))
        .map(|e| (score[e], e as u32))
        .collect();
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cand.into_iter().take(budget).map(|(_, e)| e).collect()
}

/// Experts to prefetch per layer (P).
/// - CUDA: `clamp(floor(h2d_gbps * cpu_phase_ms / expert_bytes), 1, 4)`: what
///   the link moves while the CPU phase runs (at least one).
/// - Host backend: `max(1, per_layer)` (memcpy; `OffloadConfig::prefetch_per_layer`).
/// - 0 when the target layer is CPU-only (`n_cpu_moe`).
pub fn prefetch_budget(
    backend: SlotBackendKind,
    h2d_gbps: f64,
    cpu_phase_ms: f64,
    expert_bytes: f64,
    per_layer: usize,
    target: LayerPlacement,
) -> usize {
    if target == LayerPlacement::CpuOnly {
        return 0;
    }
    match backend {
        SlotBackendKind::Host => per_layer.max(1),
        SlotBackendKind::Cuda => {
            let n = if expert_bytes > 0.0 { (h2d_gbps.max(0.0) * 1e6 * cpu_phase_ms.max(0.0) / expert_bytes).floor() } else { 0.0 };
            (n as usize).clamp(1, MAX_PREFETCH_CUDA)
        }
    }
}

/// Predicts layer `l + 1`'s experts at layer `l` (one per layer call).
pub struct NextLayerPredictor {
    /// MoE index of the layer being predicted (`l + 1`).
    pub target: usize,
    router: Tensor,
    /// Experts to prefetch (P).
    pub budget: usize,
}

impl NextLayerPredictor {
    /// A predictor for MoE layer `l`'s call, or `None` when prefetch is off,
    /// the forward is not all-decode, `l + 1` does not exist, is CPU-only, is
    /// fully resident, or has no dense router. `cache` is the slot cache the
    /// caller already holds (a read or write guard; this takes no lock).
    pub fn for_layer(
        store: &ExpertStore,
        cache: &VramExpertCache,
        l: usize,
        all_decode: bool,
        backend: SlotBackendKind,
    ) -> Option<Self> {
        if !store.prefetch_on() || !all_decode {
            return None;
        }
        let target = l + 1;
        if target >= store.spec.moe_layers.len() {
            return None;
        }
        let router = store.router(target)?;
        if cache.capacity(target) >= store.spec.num_experts {
            return None;
        }
        let budget = match backend {
            SlotBackendKind::Host => prefetch_budget(backend, 0.0, 0.0, 0.0, store.prefetch_per_layer(), store.placement(target)),
            SlotBackendKind::Cuda => prefetch_budget(
                backend,
                store.probe().h2d_gbps,
                store.cpu_phase_ms_est(),
                store.spec.shape.expert_bytes() as f64,
                store.prefetch_per_layer(),
                store.placement(target),
            ),
        };
        (budget > 0).then_some(Self { target, router, budget })
    }

    /// `[T, E]` f32 router logits of the target layer on `x`'s device
    /// (contiguous, offset 0).
    pub fn logits(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_dtype(DType::F32)?;
        let w = self.router.to_dtype(DType::F32)?;
        x.matmul(&w.t()?)?.contiguous()
    }

    /// Rank and cap: [`predict_topk`] with this predictor's budget.
    pub fn predict(&self, logits: &[f32], num_experts: usize, k: usize, resident: &[bool], pinned: &[bool]) -> Vec<u32> {
        predict_topk(logits, num_experts, k, resident, &[], pinned, self.budget)
    }
}

/// The dense router weight (`[E, H]`) of a router linear, if it has one.
/// Quantized routers (GPTQ, AWQ, int8, fp8, GGUF blocks) give `None`.
pub fn dense_router_weight(l: &crate::serving::quantization::MaybeQuantizedLinear) -> Option<Tensor> {
    use crate::serving::quantization::MaybeQuantizedLinear as M;
    use candle_core::quantized::QMatMul;
    match l {
        M::QMatMul(QMatMul::Tensor(w)) | M::QMatMul(QMatMul::TensorF16(w)) => Some(w.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictor_pure() {
        // 2 tokens over 6 experts, k = 2.
        // tok0 top-2: 5, 4; tok1 top-2: 5, 3.
        let logits = [0.0, 0.0, 0.0, 1.0, 3.0, 4.0, 0.0, 0.0, 0.0, 3.5, 1.0, 4.0f32];
        let none = [false; 6];
        let all = [true; 6];
        let p = predict_topk(&logits, 6, 2, &none, &none, &all, 8);
        assert_eq!(p, vec![5, 3, 4], "summed top-k probability ranks 5 (both tokens) first");
        assert_eq!(predict_topk(&logits, 6, 2, &none, &none, &all, 2), vec![5, 3], "at most P");
        let mut res = none;
        res[5] = true;
        assert_eq!(predict_topk(&logits, 6, 2, &res, &none, &all, 8), vec![3, 4], "resident skipped");
        let mut ring = none;
        ring[3] = true;
        assert_eq!(predict_topk(&logits, 6, 2, &res, &ring, &all, 8), vec![4], "already in the ring");
        let mut pinned = all;
        pinned[4] = false;
        assert_eq!(predict_topk(&logits, 6, 2, &res, &ring, &pinned, 8), Vec::<u32>::new(), "pageable skipped");
        assert!(predict_topk(&logits, 6, 2, &none, &none, &all, 0).is_empty());
        // Experts outside every token's top-k are never prefetched.
        assert!(!p.contains(&0));
    }

    #[test]
    fn prefetch_budget_rules() {
        let eb = 2_654_208.0;
        // 6.7 GB/s for 0.35 ms moves ~0.88 experts -> clamp to 1.
        assert_eq!(prefetch_budget(SlotBackendKind::Cuda, 6.7, 0.35, eb, 2, LayerPlacement::Cached), 1);
        // 6.7 GB/s for 1.2 ms: floor(3.03) = 3.
        assert_eq!(prefetch_budget(SlotBackendKind::Cuda, 6.7, 1.2, eb, 2, LayerPlacement::Cached), 3);
        assert_eq!(prefetch_budget(SlotBackendKind::Cuda, 6.7, 10.0, eb, 2, LayerPlacement::Cached), 4, "capped at 4");
        assert_eq!(prefetch_budget(SlotBackendKind::Cuda, 0.0, 0.0, eb, 2, LayerPlacement::Cached), 1);
        assert_eq!(prefetch_budget(SlotBackendKind::Host, 0.0, 0.0, eb, 2, LayerPlacement::Cached), 2);
        assert_eq!(prefetch_budget(SlotBackendKind::Host, 0.0, 0.0, eb, 0, LayerPlacement::Cached), 1);
        assert_eq!(prefetch_budget(SlotBackendKind::Host, 0.0, 0.0, eb, 2, LayerPlacement::CpuOnly), 0);
        assert_eq!(prefetch_budget(SlotBackendKind::Cuda, 6.7, 10.0, eb, 2, LayerPlacement::CpuOnly), 0);
    }

    #[test]
    fn router_not_dense() {
        use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};
        use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
        use candle_core::Device;
        let w = Tensor::zeros((8, 64), DType::F32, &Device::Cpu).unwrap();
        let dense = MaybeQuantizedLinear::from_qmatmul(QMatMul::Tensor(w.clone()), QuantizationMethod::None, &Device::Cpu).unwrap();
        assert_eq!(dense_router_weight(&dense).unwrap().dims(), &[8, 64]);
        let q = QTensor::quantize(&w, GgmlDType::Q8_0).unwrap();
        let quant = MaybeQuantizedLinear::QMatMul(QMatMul::QTensor(std::sync::Arc::new(q)));
        assert!(dense_router_weight(&quant).is_none(), "quantized router shares nothing");
    }
}
