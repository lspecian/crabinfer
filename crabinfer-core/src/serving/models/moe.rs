//! Shared Mixture-of-Experts layer used by every MoE architecture.
//!
//! Flow per layer (see 12-RESEARCH Pattern 1):
//! 1. [`MoeBlock::route`] computes router logits in F32 and selects the top-k
//!    experts per token on the device ([`route_logits`]), driven by a
//!    data-driven [`RouterConfig`] (softmax/sigmoid scoring, greedy /
//!    group-limited / noaux_tc selection, optional renormalization, scaling).
//! 2. An [`ExpertExecutor`] receives the full [`RoutePlan`] and returns the
//!    combined routed output `[T, H]` (weights applied, deterministic order).
//! 3. The optional shared expert is added.
//!
//! Executors are pluggable: `Grouped` (generic, one host sync per routing
//! chunk), `PerToken` (the old loop, kept as an explicit A/B arm and test
//! oracle), `FusedHalf` (12-03), `IndexedW4A16` (12-07), Phase 14's
//! `Offloaded` and `IndexedGguf` (21-01, Metal). Executors never hold a stats sink; all counting goes through
//! [`RoutePlan::host`] and the owning [`MoeBlock`], so one executor `Arc` can be
//! shared between `clone_model()` clones that each own their own [`MoeStats`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Module;

use super::{ForwardContext, SwiGluMlp};
use crate::serving::kernels::KernelBackend;
use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};

/// Maximum routed slots (`T_chunk * k`) handled by one routing chunk.
///
/// candle's CUDA argsort uses one block per row with `ncols_pad * 4` bytes of
/// shared memory; a single row longer than 8192 fails to launch (Pitfall 3).
pub(crate) const MAX_SLOTS_PER_CHUNK: usize = 8192;

/// Maximum routed slots per routing chunk on Metal.
///
/// candle's Metal `arg_sort` (behind `sort_last_dim` on the flattened `[T*k]`
/// ids in [`route_logits`]) runs one bitonic threadgroup per row, at most 1024
/// threads, and silently returned a wrong order above 1024 elements, with no
/// error (21-RESEARCH Pitfall 1). 21-02 fixes the sort in the fork; this
/// guard stays regardless.
pub(crate) const METAL_MAX_SLOTS_PER_CHUNK: usize = 1024;

/// Routed-slot limit per chunk for a Metal (`true`) or other device.
pub(crate) fn max_slots_for(is_metal: bool) -> usize {
    if is_metal {
        METAL_MAX_SLOTS_PER_CHUNK
    } else {
        MAX_SLOTS_PER_CHUNK
    }
}

/// Routed-slot limit per chunk on `device` (CPU and CUDA keep 8192).
pub(crate) fn max_slots_per_chunk(device: &Device) -> usize {
    max_slots_for(device.is_metal())
}

/// Environment variable selecting the expert executor at load time.
pub const MOE_EXECUTOR_ENV: &str = "CRABINFER_MOE_EXECUTOR";

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(candle_core::Error::Msg(msg.into()))
}

/// Copy `t` unless it is a contiguous tensor starting at storage offset 0.
///
/// `Tensor::contiguous()` returns the same view when strides are contiguous even
/// if `start_offset != 0`; raw-pointer kernels ignore the offset (Pitfall 1).
pub(crate) fn fresh(t: &Tensor) -> Result<Tensor> {
    if !t.is_contiguous() || t.layout().start_offset() != 0 {
        // `copy()` keeps the source layout; force a dense offset-0 buffer.
        t.force_contiguous()
    } else {
        Ok(t.clone())
    }
}

// ─── Router configuration ────────────────────────────────────────────────

/// How router logits become per-expert scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scoring {
    Softmax,
    Sigmoid,
}

/// How the top-k experts are chosen from the scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopkMethod {
    /// Plain top-k over all experts.
    Greedy,
    /// DeepSeek V2: keep the `topk_group` groups with the highest per-group MAX.
    GroupLimitedGreedy,
    /// DeepSeek V3: keep the `topk_group` groups with the highest top-2 SUM of
    /// the bias-corrected scores; choose experts on the biased scores, weight
    /// them with the unbiased ones.
    NoauxTc,
}

/// Data-driven router semantics. Per-architecture differences live only in how
/// each model builds this struct.
///
/// THE weight rule (used by every architecture):
/// `if norm_topk_prob && top_k > 1 { w /= sum(w) + 1e-20 }; w *= routed_scaling_factor`.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub scoring: Scoring,
    pub topk_method: TopkMethod,
    /// Number of expert groups (group methods only; 1 = no grouping).
    pub n_group: usize,
    /// Number of groups kept per token (group methods only).
    pub topk_group: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
}

impl RouterConfig {
    /// Softmax + greedy top-k (Qwen2-MoE / Qwen3-MoE / OLMoE style).
    pub fn softmax_greedy(num_experts: usize, top_k: usize, norm_topk_prob: bool) -> Self {
        Self {
            num_experts,
            top_k,
            scoring: Scoring::Softmax,
            topk_method: TopkMethod::Greedy,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob,
            routed_scaling_factor: 1.0,
        }
    }

    fn uses_groups(&self) -> bool {
        !matches!(self.topk_method, TopkMethod::Greedy) && self.topk_group < self.n_group
    }

    /// Reject configurations the router cannot execute.
    pub fn validate(&self) -> Result<()> {
        if self.num_experts == 0 {
            return err("RouterConfig: num_experts must be > 0");
        }
        if self.top_k == 0 || self.top_k > self.num_experts {
            return err(format!(
                "RouterConfig: top_k {} must be in 1..={}",
                self.top_k, self.num_experts
            ));
        }
        if !matches!(self.topk_method, TopkMethod::Greedy) {
            if self.n_group == 0 || self.num_experts % self.n_group != 0 {
                return err(format!(
                    "RouterConfig: n_group {} must divide num_experts {}",
                    self.n_group, self.num_experts
                ));
            }
            if self.topk_group == 0 || self.topk_group > self.n_group {
                return err(format!(
                    "RouterConfig: topk_group {} must be in 1..={}",
                    self.topk_group, self.n_group
                ));
            }
            let per_group = self.num_experts / self.n_group;
            if self.topk_group * per_group < self.top_k {
                return err(format!(
                    "RouterConfig: topk_group {} x {} experts/group < top_k {}",
                    self.topk_group, per_group, self.top_k
                ));
            }
        }
        Ok(())
    }
}

// ─── Route plan ──────────────────────────────────────────────────────────

/// Host copy of a route: `[T*k]` row-major ids and weights plus `[E]` counts.
#[derive(Debug, Clone)]
pub struct HostRoute {
    pub topk_ids: Vec<u32>,
    pub topk_w: Vec<f32>,
    pub counts: Vec<u32>,
}

/// Device-side routing result for one chunk of tokens.
pub struct RoutePlan {
    pub num_tokens: usize,
    pub top_k: usize,
    pub num_experts: usize,
    /// `[T, k]` u32, device.
    pub topk_ids: Tensor,
    /// `[T, k]` f32, device (already normalized/scaled).
    pub topk_w: Tensor,
    /// `[T*k]` u32 ascending.
    pub sorted_expert_ids: Tensor,
    /// `[T*k]` u32: slot index (`t*k + j`) for each sorted entry.
    pub sorted_slots: Tensor,
    host: OnceLock<HostRoute>,
    stats: Arc<MoeStats>,
}

impl RoutePlan {
    /// Host copy of ids and weights (one counted D2H; cached afterwards).
    ///
    /// The two back-to-back transfers form a single stream sync point, counted
    /// once in the owning block's `MoeStats::host_syncs`.
    pub fn host(&self) -> Result<&HostRoute> {
        if let Some(h) = self.host.get() {
            return Ok(h);
        }
        let topk_ids: Vec<u32> = self.topk_ids.flatten_all()?.to_vec1()?;
        let topk_w: Vec<f32> = self.topk_w.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
        let mut counts = vec![0u32; self.num_experts];
        for &e in &topk_ids {
            match counts.get_mut(e as usize) {
                Some(c) => *c += 1,
                None => {
                    return err(format!(
                        "RoutePlan: expert id {e} out of range (num_experts {})",
                        self.num_experts
                    ))
                }
            }
        }
        if self.host.set(HostRoute { topk_ids, topk_w, counts }).is_ok() {
            self.stats.host_syncs.fetch_add(1, Ordering::Relaxed);
        }
        Ok(self.host.get().expect("host route just set"))
    }

    /// Test-only plan from given `[T, k]` ids and weights (21-03 feeds the
    /// same routes to every executor arm). Sorted ids/slots are computed with
    /// the same `sort_last_dim(true)` as [`route_logits`]; no host copy yet.
    #[cfg(test)]
    pub(crate) fn from_parts(
        topk_ids: Tensor,
        topk_w: Tensor,
        num_experts: usize,
        stats: Arc<MoeStats>,
    ) -> Result<RoutePlan> {
        let (t, k) = topk_ids.dims2()?;
        if topk_w.dims() != [t, k] {
            return err(format!("RoutePlan::from_parts: ids [{t}, {k}] vs weights {:?}", topk_w.dims()));
        }
        let topk_ids = fresh(&topk_ids.to_dtype(DType::U32)?)?;
        let topk_w = fresh(&topk_w.to_dtype(DType::F32)?)?;
        let (sorted_ids, sorted_slots) = topk_ids.flatten_all()?.sort_last_dim(true)?;
        Ok(RoutePlan {
            num_tokens: t,
            top_k: k,
            num_experts,
            topk_ids,
            topk_w,
            sorted_expert_ids: fresh(&sorted_ids)?,
            sorted_slots: fresh(&sorted_slots)?,
            host: OnceLock::new(),
            stats,
        })
    }
}

/// Mask experts outside the kept groups to -inf (no scatter needed).
///
/// Exact ties in group scores can admit an extra group (`ge` against the
/// `topk_group`-th largest score). -inf is used rather than 0.0 because zero is
/// not neutral for (biased) sigmoid scores.
fn group_mask(choice: &Tensor, cfg: &RouterConfig) -> Result<Tensor> {
    if !cfg.uses_groups() {
        return Ok(choice.clone());
    }
    let (t, e) = choice.dims2()?;
    let g = cfg.n_group;
    let per = e / g;
    let grouped = choice.reshape((t, g, per))?;
    let group_scores = match cfg.topk_method {
        TopkMethod::GroupLimitedGreedy => grouped.max(D::Minus1)?,
        TopkMethod::NoauxTc => {
            let (sorted, _) = grouped.sort_last_dim(false)?;
            sorted.narrow(D::Minus1, 0, per.min(2))?.sum(D::Minus1)?
        }
        TopkMethod::Greedy => unreachable!(),
    }
    .contiguous()?; // [t, g]
    let (sorted_groups, _) = group_scores.sort_last_dim(false)?;
    let threshold = sorted_groups.narrow(D::Minus1, cfg.topk_group - 1, 1)?; // [t, 1]
    let keep = group_scores.broadcast_ge(&threshold)?; // [t, g] u8
    let keep = keep
        .unsqueeze(2)?
        .broadcast_as((t, g, per))?
        .contiguous()?
        .reshape((t, e))?;
    let neg = Tensor::full(f32::NEG_INFINITY, (t, e), choice.device())?;
    keep.where_cond(choice, &neg)
}

/// Route F32 (or castable) logits `[T, E]` on the device.
pub fn route_logits(
    logits: &Tensor,
    bias: Option<&Tensor>,
    cfg: &RouterConfig,
    stats: Arc<MoeStats>,
) -> Result<RoutePlan> {
    let logits = logits.to_dtype(DType::F32)?;
    let (t, e) = logits.dims2()?;
    if e != cfg.num_experts {
        return err(format!(
            "route_logits: logits have {e} experts, config says {}",
            cfg.num_experts
        ));
    }
    let k = cfg.top_k;
    let scores = match cfg.scoring {
        Scoring::Softmax => candle_nn::ops::softmax_last_dim(&logits)?,
        Scoring::Sigmoid => candle_nn::ops::sigmoid(&logits)?,
    };
    let choice = match bias {
        Some(b) => scores.broadcast_add(&b.to_dtype(DType::F32)?.reshape((1, e))?)?,
        None => scores.clone(),
    };
    let choice = group_mask(&choice, cfg)?;
    let topk_ids = fresh(&choice.arg_sort_last_dim(false)?.narrow(D::Minus1, 0, k)?)?;
    // Weights come from the UNbiased scores.
    let mut w = scores.gather(&topk_ids, D::Minus1)?;
    if cfg.norm_topk_prob && k > 1 {
        let s = (w.sum_keepdim(D::Minus1)? + 1e-20)?;
        w = w.broadcast_div(&s)?;
    }
    if cfg.routed_scaling_factor != 1.0 {
        w = (w * cfg.routed_scaling_factor)?;
    }
    let topk_w = fresh(&w)?;
    let (sorted_ids, sorted_slots) = topk_ids.flatten_all()?.sort_last_dim(true)?;
    Ok(RoutePlan {
        num_tokens: t,
        top_k: k,
        num_experts: e,
        topk_ids,
        topk_w,
        sorted_expert_ids: fresh(&sorted_ids)?,
        sorted_slots: fresh(&sorted_slots)?,
        host: OnceLock::new(),
        stats,
    })
}

// ─── Executors ───────────────────────────────────────────────────────────

/// Which executor ran a MoE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutorKind {
    PerToken,
    Grouped,
    FusedHalf,
    IndexedW4A16,
    Offloaded,
    /// Metal: candle `QTensor::indexed_moe_forward` over stacked GGUF experts.
    /// Appended last so existing metric indices do not move.
    IndexedGguf,
}

impl ExecutorKind {
    pub const ALL: [ExecutorKind; 6] = [
        ExecutorKind::PerToken,
        ExecutorKind::Grouped,
        ExecutorKind::FusedHalf,
        ExecutorKind::IndexedW4A16,
        ExecutorKind::Offloaded,
        ExecutorKind::IndexedGguf,
    ];

    fn index(self) -> usize {
        match self {
            ExecutorKind::PerToken => 0,
            ExecutorKind::Grouped => 1,
            ExecutorKind::FusedHalf => 2,
            ExecutorKind::IndexedW4A16 => 3,
            ExecutorKind::Offloaded => 4,
            ExecutorKind::IndexedGguf => 5,
        }
    }
}

/// Load-time executor choice (`CRABINFER_MOE_EXECUTOR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorChoice {
    Auto,
    Force(ExecutorKind),
}

impl ExecutorChoice {
    const VALID: &'static str = "auto, per_token, grouped, fused_half, w4a16, indexed_gguf";

    /// Parse one of `auto|per_token|grouped|fused_half|w4a16|indexed_gguf`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "per_token" => Ok(Self::Force(ExecutorKind::PerToken)),
            "grouped" => Ok(Self::Force(ExecutorKind::Grouped)),
            "fused_half" => Ok(Self::Force(ExecutorKind::FusedHalf)),
            "w4a16" => Ok(Self::Force(ExecutorKind::IndexedW4A16)),
            "indexed_gguf" => Ok(Self::Force(ExecutorKind::IndexedGguf)),
            other => err(format!(
                "{MOE_EXECUTOR_ENV}={other:?} is not valid; expected one of: {}",
                Self::VALID
            )),
        }
    }

    /// `None` (unset) means Auto.
    pub fn from_env_value(v: Option<&str>) -> Result<Self> {
        match v {
            None => Ok(Self::Auto),
            Some(s) => Self::parse(s),
        }
    }

    /// Read `CRABINFER_MOE_EXECUTOR` (unset = Auto).
    pub fn from_env() -> Result<Self> {
        Self::from_env_value(std::env::var(MOE_EXECUTOR_ENV).ok().as_deref())
    }
}

/// Executes the routed experts of one MoE layer.
///
/// Executors are stateless with respect to stats: they MUST NOT capture an
/// `Arc<MoeStats>`; all counting goes through `plan.host()` / the `MoeBlock`.
/// That keeps one executor `Arc` shareable across `clone_model()` clones (and
/// lets Phase 14 swap in `OffloadedExperts`).
pub trait ExpertExecutor: Send + Sync {
    fn kind(&self) -> ExecutorKind;
    /// x: `[T, H]` activations; returns the COMBINED routed output `[T, H]`
    /// (weights applied, deterministic order), in `x.dtype()`.
    fn run(&self, layer_idx: usize, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext) -> Result<Tensor>;
    /// Host-side access for Phase 14.
    fn weights(&self) -> Option<&ExpertWeights> {
        None
    }
    fn device_bytes(&self) -> usize;
    /// Mutable per-expert MLPs (for `activate_marlin` before the model is
    /// cloned). `None` for executors with stacked/packed layouts.
    fn experts_mut(&mut self) -> Option<&mut [SwiGluMlp]> {
        None
    }
}

/// Routed expert weights as loaded.
#[derive(Clone)]
pub enum ExpertWeights {
    /// Per expert: gate `[I, H]`, up `[I, H]`, down `[H, I]`.
    Dense { gate: Vec<Tensor>, up: Vec<Tensor>, down: Vec<Tensor> },
    /// Per expert quantized (GPTQ/AWQ/INT8/...) MLPs.
    Quantized(Vec<SwiGluMlp>),
    /// GGUF stacked experts exactly as stored (`ffn_{gate,up,down}_exps`):
    /// gate/up `[E, I, H]`, down `[E, H, I]`, already on the target device.
    /// Built with [`ExpertWeights::gguf_stacked`].
    GgufStacked {
        gate: Arc<candle_core::quantized::QTensor>,
        up: Arc<candle_core::quantized::QTensor>,
        down: Arc<candle_core::quantized::QTensor>,
    },
}

/// Bytes of one `[rows, cols]` matrix of `dtype` (whole GGML blocks).
fn ggml_matrix_bytes(dtype: candle_core::quantized::GgmlDType, rows: usize, cols: usize) -> Result<usize> {
    let bs = dtype.block_size();
    if cols % bs != 0 {
        return err(format!("GGUF expert row length {cols} is not a multiple of the {dtype:?} block size {bs}"));
    }
    Ok(rows * (cols / bs) * dtype.type_size())
}

/// Per-expert `[rows, cols]` QTensors sliced out of a stacked `[E, rows, cols]`
/// QTensor (byte copy of each expert; quantized blocks never span experts).
fn split_stacked(q: &candle_core::quantized::QTensor, device: &Device) -> Result<Vec<MaybeQuantizedLinear>> {
    use candle_core::quantized::{ggml_file::qtensor_from_ggml, QMatMul};
    let (e, rows, cols) = q.shape().dims3()?;
    let eb = ggml_matrix_bytes(q.dtype(), rows, cols)?;
    let bytes = q.data()?;
    // Device buffers may be padded/rounded past the logical payload; only the
    // first `E * eb` bytes are expert data.
    if bytes.len() < e * eb {
        return err(format!(
            "GGUF stacked experts: {} bytes for {e} x [{rows}, {cols}] {:?} (need {})",
            bytes.len(),
            q.dtype(),
            e * eb
        ));
    }
    (0..e)
        .map(|x| {
            let t = qtensor_from_ggml(q.dtype(), &bytes[x * eb..(x + 1) * eb], vec![rows, cols], device)?;
            Ok(MaybeQuantizedLinear::QMatMul(QMatMul::from_qtensor(t)?))
        })
        .collect()
}

impl ExpertWeights {
    /// Stacked GGUF experts: gate/up `[E, I, H]`, down `[E, H, I]`.
    pub fn gguf_stacked(
        gate: Arc<candle_core::quantized::QTensor>,
        up: Arc<candle_core::quantized::QTensor>,
        down: Arc<candle_core::quantized::QTensor>,
    ) -> Result<Self> {
        let (g, u, d) = (gate.shape().dims().to_vec(), up.shape().dims().to_vec(), down.shape().dims().to_vec());
        let ok = g.len() == 3
            && u == g
            && d.len() == 3
            && d[0] == g[0]
            && d[1] == g[2]
            && d[2] == g[1]
            && g[0] > 0;
        if !ok {
            return err(format!(
                "ExpertWeights::gguf_stacked: expected gate/up [E, I, H] and down [E, H, I], got gate {g:?} up {u:?} down {d:?}"
            ));
        }
        Ok(Self::GgufStacked { gate, up, down })
    }

    pub fn num_experts(&self) -> usize {
        match self {
            Self::Dense { gate, .. } => gate.len(),
            Self::Quantized(v) => v.len(),
            Self::GgufStacked { gate, .. } => gate.shape().dims()[0],
        }
    }

    /// Per-expert MLPs with every tensor on `device` (one upload per tensor).
    pub(crate) fn into_device_mlps(self, device: &Device) -> Result<Vec<SwiGluMlp>> {
        let dense = |t: Tensor| -> Result<MaybeQuantizedLinear> {
            Ok(MaybeQuantizedLinear::QMatMul(candle_core::quantized::QMatMul::Tensor(
                t.to_device(device)?,
            )))
        };
        match self {
            Self::Dense { gate, up, down } => {
                if gate.len() != up.len() || gate.len() != down.len() {
                    return err("ExpertWeights::Dense: gate/up/down expert counts differ");
                }
                gate.into_iter()
                    .zip(up)
                    .zip(down)
                    .map(|((g, u), d)| Ok(SwiGluMlp::new(dense(g)?, dense(d)?, dense(u)?)))
                    .collect()
            }
            Self::Quantized(mlps) => mlps
                .into_iter()
                .map(|m| {
                    Ok(SwiGluMlp::new(
                        upload_linear(&m.gate, device)?,
                        upload_linear(&m.down, device)?,
                        upload_linear(&m.up, device)?,
                    ))
                })
                .collect(),
            Self::GgufStacked { gate, up, down } => {
                // Reference/CPU arm: per-expert QMatMuls over byte slices. The
                // stacked Arcs drop at the end of this arm, so a forced Grouped
                // run does not keep both layouts alive.
                let (g, u, d) = (split_stacked(&gate, device)?, split_stacked(&up, device)?, split_stacked(&down, device)?);
                drop((gate, up, down));
                Ok(g.into_iter()
                    .zip(u)
                    .zip(d)
                    .map(|((g, u), d)| SwiGluMlp::new(g, d, u))
                    .collect())
            }
        }
    }
}

/// Move a linear's tensors to `device` (no-op when already there).
///
/// Dense and GPTQ/AWQ layers are moved (qweight/scales/qzeros/bias and any
/// Marlin tile copy; no reformat). GGUF QTensor, INT8 and FP8 layers must
/// already live on `device`.
pub(crate) fn upload_linear(l: &MaybeQuantizedLinear, device: &Device) -> Result<MaybeQuantizedLinear> {
    use candle_core::quantized::QMatMul;
    fn move_gptq(g: &mut crate::serving::quantization::GptqLinear, device: &Device) -> Result<()> {
        g.qweight = g.qweight.to_device(device)?;
        g.scales = g.scales.to_device(device)?;
        g.qzeros = g.qzeros.to_device(device)?;
        if let Some(b) = g.bias.take() {
            g.bias = Some(b.to_device(device)?);
        }
        if let Some(m) = g.qweight_marlin.take() {
            g.qweight_marlin = Some(m.to_device(device)?);
        }
        Ok(())
    }
    Ok(match l {
        MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(t)) => {
            MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(t.to_device(device)?))
        }
        MaybeQuantizedLinear::QMatMul(QMatMul::TensorF16(t)) => {
            MaybeQuantizedLinear::QMatMul(QMatMul::TensorF16(t.to_device(device)?))
        }
        MaybeQuantizedLinear::QMatMul(QMatMul::QTensor(q)) => {
            if !q.device().same_device(device) {
                return err("upload_linear: GGUF QTensor experts must be loaded on the target device");
            }
            l.clone()
        }
        MaybeQuantizedLinear::Gptq(g) => {
            let mut g = g.clone();
            move_gptq(&mut g, device)?;
            MaybeQuantizedLinear::Gptq(g)
        }
        MaybeQuantizedLinear::Awq(a) => {
            let mut a = a.clone();
            move_gptq(a.inner_mut(), device)?;
            MaybeQuantizedLinear::Awq(a)
        }
        MaybeQuantizedLinear::Int8(_) | MaybeQuantizedLinear::Fp8(_) => l.clone(),
    })
}

fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count() * t.dtype().size_in_bytes()
}

pub(crate) fn linear_bytes(l: &MaybeQuantizedLinear) -> usize {
    use candle_core::quantized::QMatMul;
    match l {
        MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(t)) | MaybeQuantizedLinear::QMatMul(QMatMul::TensorF16(t)) => {
            tensor_bytes(t)
        }
        MaybeQuantizedLinear::QMatMul(QMatMul::QTensor(q)) => q.storage_size_in_bytes(),
        MaybeQuantizedLinear::Gptq(g) => {
            g.memory_bytes() + g.qweight_marlin.as_ref().map(tensor_bytes).unwrap_or(0)
        }
        MaybeQuantizedLinear::Awq(a) => a.memory_bytes(),
        MaybeQuantizedLinear::Int8(q) => q.memory_bytes(),
        MaybeQuantizedLinear::Fp8(f) => f.memory_bytes(),
    }
}

fn mlp_bytes(m: &SwiGluMlp) -> usize {
    linear_bytes(&m.gate) + linear_bytes(&m.up) + linear_bytes(&m.down)
}

/// Generic executor: CPU, Metal, F32, unaligned shapes and quantized experts
/// without an indexed kernel.
///
/// Host syncs: exactly ONE per routing chunk (`plan.host()`, the `[T,k]`
/// ids/weights D2H). `MoeBlock::forward` chunks tokens so `T_chunk*k <=
/// MAX_SLOTS_PER_CHUNK`, so every decode step and any prefill up to
/// `MAX_SLOTS_PER_CHUNK / k` tokens syncs once per layer.
///
/// Combine is deterministic: per-expert outputs are concatenated in expert
/// order, permuted back to slot order with one `index_select`, then summed
/// over k. No atomics.
pub struct GroupedExecutor {
    experts: Vec<SwiGluMlp>,
}

impl GroupedExecutor {
    /// Upload `experts` to `device` once.
    pub fn new(experts: ExpertWeights, device: &Device) -> Result<Self> {
        Ok(Self { experts: experts.into_device_mlps(device)? })
    }
}

impl ExpertExecutor for GroupedExecutor {
    fn kind(&self) -> ExecutorKind {
        ExecutorKind::Grouped
    }

    fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext) -> Result<Tensor> {
        let (t, h) = x.dims2()?;
        let k = plan.top_k;
        let n_slots = t * k;
        if plan.num_tokens != t {
            return err(format!("GroupedExecutor: plan has {} tokens, x has {t}", plan.num_tokens));
        }
        if plan.num_experts != self.experts.len() {
            return err(format!(
                "GroupedExecutor: plan has {} experts, executor holds {}",
                plan.num_experts,
                self.experts.len()
            ));
        }
        let route = plan.host()?; // the one host sync

        // Slots per expert in ascending slot order (stable, deterministic).
        let mut by_expert: Vec<Vec<u32>> = vec![Vec::new(); self.experts.len()];
        for (slot, &e) in route.topk_ids.iter().enumerate() {
            by_expert[e as usize].push(slot as u32);
        }
        let mut tokens = Vec::with_capacity(n_slots);
        let mut weights = Vec::with_capacity(n_slots);
        let mut inv = vec![0u32; n_slots];
        let mut pos = 0usize;
        for slots in &by_expert {
            for &s in slots {
                tokens.push(s / k as u32);
                weights.push(route.topk_w[s as usize]);
                inv[s as usize] = pos as u32;
                pos += 1;
            }
        }

        let dev = x.device();
        let tok_t = Tensor::from_vec(tokens, n_slots, dev)?;
        let w_t = Tensor::from_vec(weights, (n_slots, 1), dev)?.to_dtype(x.dtype())?;
        let mut outs = Vec::new();
        let mut off = 0usize;
        for (e, slots) in by_expert.iter().enumerate() {
            let n = slots.len();
            if n == 0 {
                continue;
            }
            let rows = x.index_select(&tok_t.narrow(0, off, n)?, 0)?;
            let mut y = self.experts[e].forward_fused(&rows, ctx.backend)?;
            if y.dtype() != x.dtype() {
                y = y.to_dtype(x.dtype())?;
            }
            outs.push(y.broadcast_mul(&w_t.narrow(0, off, n)?)?);
            off += n;
        }
        let sorted_out = Tensor::cat(&outs, 0)?; // [T*k, H] expert order
        let inv_t = Tensor::from_vec(inv, n_slots, dev)?;
        let slot_out = sorted_out.index_select(&inv_t, 0)?; // [T*k, H] slot order
        slot_out.reshape((t, k, h))?.sum(1)
    }

    fn device_bytes(&self) -> usize {
        self.experts.iter().map(mlp_bytes).sum()
    }

    fn experts_mut(&mut self) -> Option<&mut [SwiGluMlp]> {
        Some(&mut self.experts)
    }
}

/// The original per-token loop, driven by the shared device routing.
///
/// Explicit A/B arm (`CRABINFER_MOE_EXECUTOR=per_token`) and test oracle for
/// execution; one host sync per chunk plus T*k tiny expert calls.
pub struct PerTokenExecutor {
    experts: Vec<SwiGluMlp>,
}

impl PerTokenExecutor {
    pub fn new(experts: ExpertWeights, device: &Device) -> Result<Self> {
        Ok(Self { experts: experts.into_device_mlps(device)? })
    }
}

impl ExpertExecutor for PerTokenExecutor {
    fn kind(&self) -> ExecutorKind {
        ExecutorKind::PerToken
    }

    fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, _ctx: &ForwardContext) -> Result<Tensor> {
        let (t, h) = x.dims2()?;
        let k = plan.top_k;
        let route = plan.host()?;
        let mut output = Tensor::zeros((t, h), x.dtype(), x.device())?;
        for token_idx in 0..t {
            let token_input = x.narrow(0, token_idx, 1)?;
            let mut token_output = Tensor::zeros((1, h), x.dtype(), x.device())?;
            for j in 0..k {
                let slot = token_idx * k + j;
                let e = route.topk_ids[slot] as usize;
                let w = route.topk_w[slot] as f64;
                let expert = self.experts.get(e).ok_or_else(|| {
                    candle_core::Error::Msg(format!("PerTokenExecutor: expert {e} out of range"))
                })?;
                let mut y = expert.forward(&token_input)?;
                if y.dtype() != x.dtype() {
                    y = y.to_dtype(x.dtype())?;
                }
                token_output = (token_output + (y * w)?)?;
            }
            output = output.slice_assign(&[token_idx..token_idx + 1, 0..h], &token_output)?;
        }
        Ok(output)
    }

    fn device_bytes(&self) -> usize {
        self.experts.iter().map(mlp_bytes).sum()
    }

    fn experts_mut(&mut self) -> Option<&mut [SwiGluMlp]> {
        Some(&mut self.experts)
    }
}

/// Build the executor for `choice`. `Force(k)` builds k or fails (NO
/// fallback). `Auto` tries FusedHalf then IndexedW4A16 on CUDA, IndexedGguf
/// on Metal, else Grouped.
/// `experts` may arrive CPU-resident; every executor uploads its weights to
/// `device` exactly once. Returns the executor and the selection reason.
pub fn select_executor(
    choice: ExecutorChoice,
    experts: ExpertWeights,
    cfg: &RouterConfig,
    device: &Device,
) -> Result<(Arc<dyn ExpertExecutor>, String)> {
    if experts.num_experts() != cfg.num_experts {
        return err(format!(
            "select_executor: {} experts loaded, router expects {}",
            experts.num_experts(),
            cfg.num_experts
        ));
    }
    match choice {
        ExecutorChoice::Force(ExecutorKind::PerToken) => Ok((
            Arc::new(PerTokenExecutor::new(experts, device)?),
            format!("forced by {MOE_EXECUTOR_ENV}"),
        )),
        ExecutorChoice::Force(ExecutorKind::Grouped) => Ok((
            Arc::new(GroupedExecutor::new(experts, device)?),
            format!("forced by {MOE_EXECUTOR_ENV}"),
        )),
        ExecutorChoice::Force(ExecutorKind::FusedHalf) => super::moe_fused::try_build(&experts, cfg, device)
            .map(|e| (e, format!("forced by {MOE_EXECUTOR_ENV}")))
            .map_err(|r| candle_core::Error::Msg(format!("{MOE_EXECUTOR_ENV}=fused_half unavailable: {r}"))),
        ExecutorChoice::Force(ExecutorKind::IndexedW4A16) => super::moe_w4a16::try_build(&experts, cfg, device)
            .map(|e| (e, format!("forced by {MOE_EXECUTOR_ENV}")))
            .map_err(|r| candle_core::Error::Msg(format!("{MOE_EXECUTOR_ENV}=w4a16 unavailable: {r}"))),
        ExecutorChoice::Force(ExecutorKind::Offloaded) => {
            err("the Offloaded executor is installed by expert offload (replace_executor), not selectable at load")
        }
        ExecutorChoice::Force(ExecutorKind::IndexedGguf) => super::moe_indexed_gguf::try_build(&experts, cfg, device)
            .map(|e| (e, format!("forced by {MOE_EXECUTOR_ENV}")))
            .map_err(|r| candle_core::Error::Msg(format!("{MOE_EXECUTOR_ENV}=indexed_gguf unavailable: {r}"))),
        ExecutorChoice::Auto => {
            let mut reasons = Vec::new();
            if device.is_cuda() {
                match super::moe_fused::try_build(&experts, cfg, device) {
                    Ok(e) => return Ok((e, "auto: fused_half available".to_string())),
                    Err(r) => reasons.push(format!("fused_half: {r}")),
                }
                match super::moe_w4a16::try_build(&experts, cfg, device) {
                    Ok(e) => return Ok((e, "auto: w4a16 available".to_string())),
                    Err(r) => reasons.push(format!("w4a16: {r}")),
                }
            } else if device.is_metal() {
                match super::moe_indexed_gguf::try_build(&experts, cfg, device) {
                    Ok(e) => return Ok((e, "auto: indexed_gguf available".to_string())),
                    Err(r) => reasons.push(format!("indexed_gguf: {r}")),
                }
            } else {
                reasons.push("non-CUDA device".to_string());
            }
            Ok((
                Arc::new(GroupedExecutor::new(experts, device)?),
                format!("auto: {}", reasons.join("; ")),
            ))
        }
    }
}

// ─── Loading ─────────────────────────────────────────────────────────────

/// Where and how to load one layer's routed experts.
pub struct ExpertLoadSpec<'a> {
    pub weights: &'a HashMap<String, Tensor>,
    /// e.g. `"model.layers.3.mlp.experts"`.
    pub prefix: String,
    pub num_experts: usize,
    pub device: Device,
    pub dtype: DType,
    pub quantization: QuantizationMethod,
}

/// Per-expert dense gate/up/down `"{prefix}.{e}.{gate,up,down}_proj.weight"`.
pub fn load_dense_experts(spec: &ExpertLoadSpec) -> Result<ExpertWeights> {
    use crate::serving::safetensors_loader::load_tensor;
    let mut gate = Vec::with_capacity(spec.num_experts);
    let mut up = Vec::with_capacity(spec.num_experts);
    let mut down = Vec::with_capacity(spec.num_experts);
    for e in 0..spec.num_experts {
        let p = format!("{}.{e}", spec.prefix);
        gate.push(load_tensor(spec.weights, &format!("{p}.gate_proj.weight"), &spec.device, spec.dtype)?);
        up.push(load_tensor(spec.weights, &format!("{p}.up_proj.weight"), &spec.device, spec.dtype)?);
        down.push(load_tensor(spec.weights, &format!("{p}.down_proj.weight"), &spec.device, spec.dtype)?);
    }
    Ok(ExpertWeights::Dense { gate, up, down })
}

/// `.qweight` present (or a runtime quantization requested) -> per-expert
/// quantized MLPs via `moe_w4a16::load_quantized_experts`; else dense.
pub fn load_experts(spec: &ExpertLoadSpec) -> Result<ExpertWeights> {
    let packed = spec
        .weights
        .contains_key(&format!("{}.0.gate_proj.qweight", spec.prefix));
    if packed || spec.quantization != QuantizationMethod::None {
        super::moe_w4a16::load_quantized_experts(spec)
    } else {
        load_dense_experts(spec)
    }
}

// ─── Stats ───────────────────────────────────────────────────────────────

#[derive(Default)]
struct StepAccum {
    moe_layers: u32,
    /// One `[1]` u32 device tensor per layer.
    distinct: Vec<Tensor>,
    /// `[T]` u8 OR of per-token non-finite flags across layers.
    nonfinite: Option<Tensor>,
    /// Flags whose length did not match `nonfinite` (OR'd on the host).
    nonfinite_extra: Vec<Tensor>,
    syncs_at_last_take: u64,
    calls_at_last_take: [u64; ExecutorKind::ALL.len()],
}

/// Per-model-instance MoE counters and step accumulator.
#[derive(Default)]
pub struct MoeStats {
    host_syncs: AtomicU64,
    calls: [AtomicU64; ExecutorKind::ALL.len()],
    step: Mutex<StepAccum>,
}

/// One engine step's MoE statistics (read once per step).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MoeStepStats {
    pub moe_layers: u32,
    pub distinct_experts_sum: u64,
    pub distinct_experts_max: u32,
    /// Token indices in the step's flattened batch, deduped, ascending.
    pub nonfinite_tokens: Vec<u32>,
    /// Layer calls per kind since the last take (kinds with zero calls omitted).
    pub executor_calls: Vec<(ExecutorKind, u64)>,
    /// `RoutePlan::host()` calls since the last take.
    pub host_syncs: u64,
}

impl MoeStats {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn host_syncs(&self) -> u64 {
        self.host_syncs.load(Ordering::Relaxed)
    }

    pub fn calls(&self, k: ExecutorKind) -> u64 {
        self.calls[k.index()].load(Ordering::Relaxed)
    }

    fn record_call(&self, k: ExecutorKind) {
        self.calls[k.index()].fetch_add(1, Ordering::Relaxed);
    }

    fn record_layer(&self, distinct: Tensor, nonfinite: Tensor) -> Result<()> {
        let mut acc = self.step.lock().map_err(|_| candle_core::Error::Msg("MoeStats poisoned".into()))?;
        acc.moe_layers += 1;
        acc.distinct.push(distinct);
        match acc.nonfinite.take() {
            None => acc.nonfinite = Some(nonfinite),
            Some(prev) if prev.dims() == nonfinite.dims() => acc.nonfinite = Some(prev.maximum(&nonfinite)?),
            Some(prev) => {
                acc.nonfinite = Some(prev);
                acc.nonfinite_extra.push(nonfinite);
            }
        }
        Ok(())
    }

    /// Drain the step accumulator with one D2H. `None` if no MoE layer ran
    /// since the last take.
    pub fn take_step(&self) -> Result<Option<MoeStepStats>> {
        let mut acc = self.step.lock().map_err(|_| candle_core::Error::Msg("MoeStats poisoned".into()))?;
        if acc.moe_layers == 0 {
            return Ok(None);
        }
        let n_layers = acc.distinct.len();
        let mut parts: Vec<Tensor> = Vec::with_capacity(n_layers + 1 + acc.nonfinite_extra.len());
        for d in acc.distinct.drain(..) {
            parts.push(d.to_dtype(DType::U32)?.flatten_all()?);
        }
        let mut flag_lens = Vec::new();
        for f in acc.nonfinite.take().into_iter().chain(acc.nonfinite_extra.drain(..)) {
            flag_lens.push(f.elem_count());
            parts.push(f.to_dtype(DType::U32)?.flatten_all()?);
        }
        let all: Vec<u32> = Tensor::cat(&parts, 0)?.to_device(&Device::Cpu)?.to_vec1()?;
        let (distinct, flags) = all.split_at(n_layers);
        let mut tokens = std::collections::BTreeSet::new();
        let mut off = 0usize;
        for len in flag_lens {
            for (i, &f) in flags[off..off + len].iter().enumerate() {
                if f != 0 {
                    tokens.insert(i as u32);
                }
            }
            off += len;
        }
        let syncs = self.host_syncs();
        let mut executor_calls = Vec::new();
        for kind in ExecutorKind::ALL {
            let now = self.calls(kind);
            let delta = now - acc.calls_at_last_take[kind.index()];
            acc.calls_at_last_take[kind.index()] = now;
            if delta > 0 {
                executor_calls.push((kind, delta));
            }
        }
        let out = MoeStepStats {
            moe_layers: acc.moe_layers,
            distinct_experts_sum: distinct.iter().map(|&d| d as u64).sum(),
            distinct_experts_max: distinct.iter().copied().max().unwrap_or(0),
            nonfinite_tokens: tokens.into_iter().collect(),
            executor_calls,
            host_syncs: syncs - acc.syncs_at_last_take,
        };
        acc.syncs_at_last_take = syncs;
        acc.moe_layers = 0;
        Ok(Some(out))
    }
}

/// Per-token non-finite flag `[T]` u8 (no sync, no sanitizing).
///
/// `y - y` is 0 for finite values and NaN for NaN/inf; the row sum propagates
/// NaN and `ne(0)` flags it.
fn nonfinite_flags(y: &Tensor) -> Result<Tensor> {
    (y - y)?.to_dtype(DType::F32)?.sum(D::Minus1)?.ne(0f64)
}

/// `[1]` u32: number of distinct experts in an ascending id vector.
fn distinct_sorted(sorted_ids: &Tensor) -> Result<Tensor> {
    let n = sorted_ids.elem_count();
    if n <= 1 {
        return Tensor::new(&[n as u32], sorted_ids.device());
    }
    let a = sorted_ids.narrow(0, 1, n - 1)?;
    let b = sorted_ids.narrow(0, 0, n - 1)?;
    let changes = a.ne(&b)?.to_dtype(DType::U32)?.sum_all()?.reshape(1)?;
    changes.add(&Tensor::new(&[1u32], sorted_ids.device())?)
}

/// `[E]` u8 presence of each expert in `ids`.
fn presence(ids: &Tensor, num_experts: usize) -> Result<Tensor> {
    let ids = ids.flatten_all()?.unsqueeze(1)?; // [S, 1]
    let range = Tensor::arange(0u32, num_experts as u32, ids.device())?.unsqueeze(0)?; // [1, E]
    ids.broadcast_eq(&range)?.max(0)
}

// ─── MoeBlock ────────────────────────────────────────────────────────────

/// Always-active shared expert.
/// Qwen2-MoE: `sigmoid(gate(x)) * mlp(x)`; DeepSeek: `gate = None`.
#[derive(Clone)]
pub struct SharedExpert {
    pub mlp: SwiGluMlp,
    pub gate: Option<MaybeQuantizedLinear>,
}

impl SharedExpert {
    fn forward(&self, x: &Tensor, backend: &dyn KernelBackend) -> Result<Tensor> {
        let mut y = self.mlp.forward_fused(x, backend)?;
        if y.dtype() != x.dtype() {
            y = y.to_dtype(x.dtype())?;
        }
        match &self.gate {
            None => Ok(y),
            Some(g) => {
                let s = candle_nn::ops::sigmoid(&g.forward(x)?.to_dtype(y.dtype())?)?;
                y.broadcast_mul(&s)
            }
        }
    }
}

/// One MoE layer: device router + pluggable executor + optional shared expert.
#[derive(Clone)]
pub struct MoeBlock {
    layer_idx: usize,
    router: MaybeQuantizedLinear,
    /// F32 `[E]` (DeepSeek V3 `e_score_correction_bias`).
    e_score_bias: Option<Tensor>,
    cfg: RouterConfig,
    executor: Arc<dyn ExpertExecutor>,
    shared: Option<SharedExpert>,
    stats: Arc<MoeStats>,
}

impl MoeBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_idx: usize,
        router: MaybeQuantizedLinear,
        e_score_bias: Option<Tensor>,
        cfg: RouterConfig,
        experts: ExpertWeights,
        shared: Option<SharedExpert>,
        stats: Arc<MoeStats>,
        choice: ExecutorChoice,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let e_score_bias = match e_score_bias {
            Some(b) => {
                if b.elem_count() != cfg.num_experts {
                    return err(format!(
                        "MoE layer {layer_idx}: e_score_correction_bias has {} entries, expected {}",
                        b.elem_count(),
                        cfg.num_experts
                    ));
                }
                Some(b.to_dtype(DType::F32)?.to_device(device)?.flatten_all()?)
            }
            None => None,
        };
        let (executor, reason) = select_executor(choice, experts, &cfg, device)?;
        tracing::info!("MoE layer {layer_idx}: executor={:?} ({reason})", executor.kind());
        Ok(Self { layer_idx, router, e_score_bias, cfg, executor, shared, stats })
    }

    /// A block around an already-built executor (Phase 14 expert offload: no
    /// `ExpertWeights` are loaded, the executor owns where experts live).
    #[allow(clippy::too_many_arguments)]
    pub fn with_executor(
        layer_idx: usize,
        router: MaybeQuantizedLinear,
        e_score_bias: Option<Tensor>,
        cfg: RouterConfig,
        executor: Arc<dyn ExpertExecutor>,
        shared: Option<SharedExpert>,
        stats: Arc<MoeStats>,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        let e_score_bias = match e_score_bias {
            Some(b) if b.elem_count() != cfg.num_experts => {
                return err(format!(
                    "MoE layer {layer_idx}: e_score_correction_bias has {} entries, expected {}",
                    b.elem_count(),
                    cfg.num_experts
                ))
            }
            Some(b) => Some(b.to_dtype(DType::F32)?.to_device(device)?.flatten_all()?),
            None => None,
        };
        tracing::info!("MoE layer {layer_idx}: executor={:?} (installed by the loader)", executor.kind());
        Ok(Self { layer_idx, router, e_score_bias, cfg, executor, shared, stats })
    }

    pub fn router_config(&self) -> &RouterConfig {
        &self.cfg
    }

    pub fn route(&self, x: &Tensor) -> Result<RoutePlan> {
        let logits = self.router.forward(x)?;
        route_logits(&logits, self.e_score_bias.as_ref(), &self.cfg, Arc::clone(&self.stats))
    }

    /// Routed + shared output `[T, H]`. Tokens are chunked so `T_chunk*k <=
    /// max_slots_per_chunk(device)` (8192; 1024 on Metal); each chunk is
    /// routed and executed independently.
    pub fn forward(&self, x: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let (t, h) = x.dims2()?;
        if t == 0 {
            return Tensor::zeros((0, h), x.dtype(), x.device());
        }
        let k = self.cfg.top_k;
        let chunk = (max_slots_per_chunk(x.device()) / k).max(1);
        self.stats.record_call(self.executor.kind());

        let n_chunks = t.div_ceil(chunk);
        let mut outs = Vec::with_capacity(n_chunks);
        let mut flags = Vec::with_capacity(n_chunks);
        let mut distinct: Option<Tensor> = None;
        let mut present: Option<Tensor> = None;
        for c in 0..n_chunks {
            let start = c * chunk;
            let n = chunk.min(t - start);
            let xc = if n == t { x.clone() } else { fresh(&x.narrow(0, start, n)?)? };
            let plan = self.route(&xc)?;
            let routed = self.executor.run(self.layer_idx, &xc, &plan, ctx)?;
            flags.push(nonfinite_flags(&routed)?);
            if n_chunks == 1 {
                distinct = Some(distinct_sorted(&plan.sorted_expert_ids)?);
            } else {
                let p = presence(&plan.topk_ids, self.cfg.num_experts)?;
                present = Some(match present {
                    None => p,
                    Some(prev) => prev.maximum(&p)?,
                });
            }
            let y = match &self.shared {
                Some(s) => (routed + s.forward(&xc, ctx.backend)?)?,
                None => routed,
            };
            outs.push(y);
        }
        let distinct = match (distinct, present) {
            (Some(d), _) => d,
            (None, Some(p)) => p.to_dtype(DType::U32)?.sum_all()?.reshape(1)?,
            (None, None) => Tensor::new(&[0u32], x.device())?,
        };
        let flags = if flags.len() == 1 { flags.pop().unwrap() } else { Tensor::cat(&flags, 0)? };
        self.stats.record_layer(distinct, flags)?;
        if outs.len() == 1 {
            Ok(outs.pop().unwrap())
        } else {
            Tensor::cat(&outs, 0)
        }
    }

    pub fn executor_kind(&self) -> ExecutorKind {
        self.executor.kind()
    }

    /// Phase 14 hook: swap the executor (e.g. for `OffloadedExperts`).
    pub fn replace_executor(&mut self, exec: Arc<dyn ExpertExecutor>) {
        self.executor = exec;
    }

    /// Clone sharing router/executor/shared tensors, with a new stats sink.
    pub fn with_stats(&self, stats: Arc<MoeStats>) -> MoeBlock {
        MoeBlock { stats, ..self.clone() }
    }

    pub fn stats(&self) -> &Arc<MoeStats> {
        &self.stats
    }

    pub fn executor(&self) -> &Arc<dyn ExpertExecutor> {
        &self.executor
    }

    pub(crate) fn router_mut(&mut self) -> &mut MaybeQuantizedLinear {
        &mut self.router
    }

    pub(crate) fn shared_mut(&mut self) -> Option<&mut SharedExpert> {
        self.shared.as_mut()
    }

    /// Router and shared expert, borrowed together (disjoint fields).
    pub(crate) fn router_and_shared_mut(&mut self) -> (&mut MaybeQuantizedLinear, Option<&mut SharedExpert>) {
        (&mut self.router, self.shared.as_mut())
    }

    /// Mutable per-expert MLPs if this block is the executor's only owner.
    pub(crate) fn experts_mut(&mut self) -> Option<&mut [SwiGluMlp]> {
        Arc::get_mut(&mut self.executor).and_then(|e| e.experts_mut())
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────

/// Host-side routing oracle (independent of `route_logits`).
#[cfg(test)]
pub(crate) fn host_route(
    logits: &[f32],
    t: usize,
    bias: Option<&[f32]>,
    cfg: &RouterConfig,
) -> (Vec<u32>, Vec<f32>) {
    let e = cfg.num_experts;
    let k = cfg.top_k;
    let mut ids = Vec::with_capacity(t * k);
    let mut ws = Vec::with_capacity(t * k);
    for row in logits.chunks(e).take(t) {
        let scores: Vec<f32> = match cfg.scoring {
            Scoring::Softmax => {
                let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
                let s: f32 = ex.iter().sum();
                ex.iter().map(|v| v / s).collect()
            }
            Scoring::Sigmoid => row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(),
        };
        let mut choice: Vec<f32> = match bias {
            Some(b) => scores.iter().zip(b).map(|(s, b)| s + b).collect(),
            None => scores.clone(),
        };
        if cfg.uses_groups() {
            let per = e / cfg.n_group;
            let mut gs: Vec<(usize, f32)> = (0..cfg.n_group)
                .map(|g| {
                    let mut v: Vec<f32> = choice[g * per..(g + 1) * per].to_vec();
                    v.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    let s = match cfg.topk_method {
                        TopkMethod::GroupLimitedGreedy => v[0],
                        _ => v.iter().take(2).sum(),
                    };
                    (g, s)
                })
                .collect();
            gs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let kept: Vec<usize> = gs.iter().take(cfg.topk_group).map(|(g, _)| *g).collect();
            for (i, c) in choice.iter_mut().enumerate() {
                if !kept.contains(&(i / per)) {
                    *c = f32::NEG_INFINITY;
                }
            }
        }
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| choice[b].partial_cmp(&choice[a]).unwrap());
        let top: Vec<usize> = idx.into_iter().take(k).collect();
        let mut w: Vec<f32> = top.iter().map(|&i| scores[i]).collect();
        if cfg.norm_topk_prob && k > 1 {
            let s: f32 = w.iter().sum::<f32>() + 1e-20;
            w.iter_mut().for_each(|v| *v /= s);
        }
        w.iter_mut().for_each(|v| *v *= cfg.routed_scaling_factor as f32);
        ids.extend(top.iter().map(|&i| i as u32));
        ws.extend(w);
    }
    (ids, ws)
}

/// Independent oracle: routes on the HOST and runs each token's experts one by
/// one (does not call `route()`).
#[cfg(test)]
pub(crate) fn reference_moe(
    x: &Tensor,
    router: &MaybeQuantizedLinear,
    bias: Option<&Tensor>,
    cfg: &RouterConfig,
    experts: &[SwiGluMlp],
    shared: Option<&SharedExpert>,
) -> Result<Tensor> {
    let (t, h) = x.dims2()?;
    let logits: Vec<f32> = router.forward(x)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let bias_v: Option<Vec<f32>> = match bias {
        Some(b) => Some(b.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?),
        None => None,
    };
    let (ids, ws) = host_route(&logits, t, bias_v.as_deref(), cfg);
    let k = cfg.top_k;
    let mut rows = Vec::with_capacity(t);
    for ti in 0..t {
        let xi = x.narrow(0, ti, 1)?;
        let mut acc = Tensor::zeros((1, h), x.dtype(), x.device())?;
        for j in 0..k {
            let e = ids[ti * k + j] as usize;
            acc = (acc + (experts[e].forward(&xi)? * ws[ti * k + j] as f64)?)?;
        }
        rows.push(acc);
    }
    let mut out = Tensor::cat(&rows, 0)?;
    if let Some(s) = shared {
        let mut y = s.mlp.forward(x)?;
        if let Some(g) = &s.gate {
            y = y.broadcast_mul(&candle_nn::ops::sigmoid(&g.forward(x)?)?)?;
        }
        out = (out + y)?;
    }
    Ok(out)
}

/// Run `f` with a CPU ForwardContext (MoE code only uses `backend`). Single
/// construction site for tests in moe.rs and deepseek.rs.
#[cfg(test)]
pub(crate) fn with_cpu_ctx<R>(f: impl FnOnce(&ForwardContext) -> R) -> R {
    let dev = Device::Cpu;
    let z = Tensor::zeros(1, DType::U32, &dev).unwrap();
    let backend = crate::serving::kernels::cpu_backend::CpuBackend::new();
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

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QMatMul;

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

    use super::with_cpu_ctx as with_ctx;

    fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap()
    }

    fn logits_fixture() -> Tensor {
        // [3, 8], no ties.
        Tensor::new(
            &[
                [0.3f32, -1.2, 2.1, 0.7, -0.4, 1.5, 0.05, -2.0],
                [1.1, 0.2, -0.3, 2.4, -1.7, 0.9, 1.8, -0.6],
                [-0.8, 1.9, 0.4, -0.2, 2.6, -1.1, 0.6, 1.3],
            ],
            &Device::Cpu,
        )
        .unwrap()
    }

    fn check_route(logits: &Tensor, bias: Option<&[f32]>, cfg: &RouterConfig) -> RoutePlan {
        let bias_t = bias.map(|b| Tensor::new(b, &Device::Cpu).unwrap());
        let plan = route_logits(logits, bias_t.as_ref(), cfg, MoeStats::new()).unwrap();
        let lv: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        let (ids, ws) = host_route(&lv, logits.dims()[0], bias, cfg);
        let h = plan.host().unwrap();
        assert_eq!(h.topk_ids, ids, "ids");
        for (a, b) in h.topk_w.iter().zip(&ws) {
            assert!((a - b).abs() < 1e-6, "weights {:?} vs {:?}", h.topk_w, ws);
        }
        plan
    }

    #[test]
    fn router_softmax_greedy() {
        let cfg = RouterConfig::softmax_greedy(8, 2, false);
        let plan = check_route(&logits_fixture(), None, &cfg);
        let h = plan.host().unwrap();
        // Hand check token 0: largest logits 2.1 (e2) and 1.5 (e5).
        assert_eq!(&h.topk_ids[0..2], &[2, 5]);
        let row = [0.3f32, -1.2, 2.1, 0.7, -0.4, 1.5, 0.05, -2.0];
        let z: f32 = row.iter().map(|v| v.exp()).sum();
        assert!((h.topk_w[0] - 2.1f32.exp() / z).abs() < 1e-6);
        assert_eq!(plan.topk_ids.dims(), &[3, 2]);
        assert_eq!(plan.topk_ids.dtype(), DType::U32);
    }

    #[test]
    fn router_norm_topk_prob() {
        let cfg = RouterConfig::softmax_greedy(8, 3, true);
        let plan = check_route(&logits_fixture(), None, &cfg);
        for row in plan.host().unwrap().topk_w.chunks(3) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn router_scaling() {
        let mut cfg = RouterConfig::softmax_greedy(8, 2, true);
        cfg.routed_scaling_factor = 2.5;
        let plan = check_route(&logits_fixture(), None, &cfg);
        for row in plan.host().unwrap().topk_w.chunks(2) {
            assert!((row.iter().sum::<f32>() - 2.5).abs() < 1e-5);
        }
        // Without renorm the scale multiplies raw softmax probs.
        cfg.norm_topk_prob = false;
        let unscaled = route_logits(
            &logits_fixture(),
            None,
            &RouterConfig::softmax_greedy(8, 2, false),
            MoeStats::new(),
        )
        .unwrap();
        let scaled = check_route(&logits_fixture(), None, &cfg);
        for (a, b) in unscaled.host().unwrap().topk_w.iter().zip(&scaled.host().unwrap().topk_w) {
            assert!((a * 2.5 - b).abs() < 1e-6);
        }
    }

    #[test]
    fn router_group_limited_greedy() {
        let cfg = RouterConfig {
            num_experts: 8,
            top_k: 3,
            scoring: Scoring::Softmax,
            topk_method: TopkMethod::GroupLimitedGreedy,
            n_group: 4,
            topk_group: 2,
            norm_topk_prob: false,
            routed_scaling_factor: 1.0,
        };
        let logits = logits_fixture();
        let plan = check_route(&logits, None, &cfg);
        let lv: Vec<Vec<f32>> = logits.to_vec2().unwrap();
        for (t, row) in lv.iter().enumerate() {
            let mut gmax: Vec<(usize, f32)> =
                (0..4).map(|g| (g, row[2 * g].max(row[2 * g + 1]))).collect();
            gmax.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let kept = [gmax[0].0, gmax[1].0];
            for &e in &plan.host().unwrap().topk_ids[t * 3..t * 3 + 3] {
                assert!(kept.contains(&(e as usize / 2)), "token {t}: expert {e} outside kept groups {kept:?}");
            }
        }
        // Token 0 greedy (ungrouped) would pick e2, e5, e3 (groups 1, 2, 1); the
        // groups with highest max are 1 (2.1) and 2 (1.5) -> same here, so
        // check token 1 where greedy picks e3(2.4), e6(1.8), e0(1.1): groups 1,3,0.
        // Group max: g0 1.1, g1 2.4, g2 0.9, g3 1.8 -> keep g1, g3: e0 excluded.
        assert!(!plan.host().unwrap().topk_ids[3..6].contains(&0));
    }

    #[test]
    fn router_noaux_tc() {
        let cfg = RouterConfig {
            num_experts: 8,
            top_k: 2,
            scoring: Scoring::Sigmoid,
            topk_method: TopkMethod::NoauxTc,
            n_group: 4,
            topk_group: 2,
            norm_topk_prob: true,
            routed_scaling_factor: 2.5,
        };
        let bias = [0.0f32, 0.9, 0.0, 0.0, 0.0, 0.0, -0.9, 0.0];
        let logits = logits_fixture();
        let plan = check_route(&logits, Some(&bias), &cfg);
        let h = plan.host().unwrap();
        // Hand math, token 0: sigmoid scores s; choice = s + bias.
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let row = [0.3f32, -1.2, 2.1, 0.7, -0.4, 1.5, 0.05, -2.0];
        let choice: Vec<f32> = row.iter().zip(&bias).map(|(v, b)| sig(*v) + b).collect();
        let gsum: Vec<f32> = (0..4).map(|g| choice[2 * g] + choice[2 * g + 1]).collect();
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&a, &b| gsum[b].partial_cmp(&gsum[a]).unwrap());
        let kept = [order[0], order[1]];
        let mut cand: Vec<usize> = (0..8).filter(|e| kept.contains(&(e / 2))).collect();
        cand.sort_by(|&a, &b| choice[b].partial_cmp(&choice[a]).unwrap());
        assert_eq!(&h.topk_ids[0..2], &[cand[0] as u32, cand[1] as u32]);
        // Expert 1 has a low raw logit but the bias pulls it in.
        assert!(h.topk_ids[0..2].contains(&1));
        let (s0, s1) = (sig(row[cand[0]]), sig(row[cand[1]]));
        let denom = s0 + s1 + 1e-20;
        assert!((h.topk_w[0] - s0 / denom * 2.5).abs() < 1e-6);
        assert!((h.topk_w[1] - s1 / denom * 2.5).abs() < 1e-6);
    }

    #[test]
    fn route_plan_sorted() {
        let cfg = RouterConfig::softmax_greedy(8, 3, false);
        let plan = route_logits(&logits_fixture(), None, &cfg, MoeStats::new()).unwrap();
        let ids: Vec<u32> = plan.topk_ids.flatten_all().unwrap().to_vec1().unwrap();
        let sorted: Vec<u32> = plan.sorted_expert_ids.to_vec1().unwrap();
        let slots: Vec<u32> = plan.sorted_slots.to_vec1().unwrap();
        assert!(sorted.windows(2).all(|w| w[0] <= w[1]));
        let mut perm = slots.clone();
        perm.sort();
        assert_eq!(perm, (0..9).collect::<Vec<u32>>());
        for (i, &s) in slots.iter().enumerate() {
            assert_eq!(ids[s as usize], sorted[i]);
        }
    }

    #[test]
    fn route_plan_host_counts_one_sync() {
        let stats = MoeStats::new();
        let cfg = RouterConfig::softmax_greedy(8, 2, false);
        let plan = route_logits(&logits_fixture(), None, &cfg, Arc::clone(&stats)).unwrap();
        let a = plan.host().unwrap().counts.clone();
        let b = plan.host().unwrap().counts.clone();
        assert_eq!(a, b);
        assert_eq!(stats.host_syncs(), 1);
        assert_eq!(a.iter().sum::<u32>(), 6);
        assert_eq!(a.len(), 8);
    }

    #[test]
    fn executor_choice_from_env() {
        use ExecutorKind::*;
        assert_eq!(ExecutorChoice::parse("per_token").unwrap(), ExecutorChoice::Force(PerToken));
        assert_eq!(ExecutorChoice::parse("grouped").unwrap(), ExecutorChoice::Force(Grouped));
        assert_eq!(ExecutorChoice::parse("fused_half").unwrap(), ExecutorChoice::Force(FusedHalf));
        assert_eq!(ExecutorChoice::parse("w4a16").unwrap(), ExecutorChoice::Force(IndexedW4A16));
        assert_eq!(ExecutorChoice::parse("auto").unwrap(), ExecutorChoice::Auto);
        assert_eq!(ExecutorChoice::from_env_value(None).unwrap(), ExecutorChoice::Auto);
        assert_eq!(ExecutorChoice::from_env_value(Some("GROUPED")).unwrap(), ExecutorChoice::Force(Grouped));
        let e = ExecutorChoice::parse("turbo").unwrap_err().to_string();
        for v in ["auto", "per_token", "grouped", "fused_half", "w4a16"] {
            assert!(e.contains(v), "{e}");
        }
    }

    #[test]
    fn executor_kind_index_matches_all() {
        for (i, k) in ExecutorKind::ALL.iter().enumerate() {
            assert_eq!(k.index(), i, "{k:?}");
        }
        assert_eq!(ExecutorKind::IndexedGguf.index(), 5, "IndexedGguf is appended last");
        let st = MoeStats::default();
        assert_eq!(st.calls.len(), ExecutorKind::ALL.len());
        for k in ExecutorKind::ALL {
            st.record_call(k);
            assert_eq!(st.calls(k), 1);
        }
    }

    #[test]
    fn forced_unavailable_executor_fails() {
        let mut rng = Rng(7);
        let cfg = RouterConfig::softmax_greedy(4, 2, false);
        let experts = dense_experts(&mut rng, 4, 16, 16);
        for kind in [ExecutorKind::FusedHalf, ExecutorKind::IndexedW4A16, ExecutorKind::Offloaded, ExecutorKind::IndexedGguf] {
            let r = select_executor(ExecutorChoice::Force(kind), experts.clone(), &cfg, &Device::Cpu);
            assert!(r.is_err(), "{kind:?} must not fall back");
        }
        let (e, reason) = select_executor(ExecutorChoice::Auto, experts, &cfg, &Device::Cpu).unwrap();
        assert_eq!(e.kind(), ExecutorKind::Grouped);
        assert!(reason.contains("auto"), "{reason}");
    }

    // ── Task 2: executors, parity, stats ────────────────────────────────

    const E: usize = 16;
    const K: usize = 4;
    const H: usize = 128;
    const I: usize = 128;

    fn dense_experts(rng: &mut Rng, e: usize, h: usize, i: usize) -> ExpertWeights {
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for _ in 0..e {
            gate.push(rng.tensor((i, h), 0.1));
            up.push(rng.tensor((i, h), 0.1));
            down.push(rng.tensor((h, i), 0.1));
        }
        ExpertWeights::Dense { gate, up, down }
    }

    fn mlps(w: &ExpertWeights) -> Vec<SwiGluMlp> {
        w.clone().into_device_mlps(&Device::Cpu).unwrap()
    }

    struct Fixture {
        router: MaybeQuantizedLinear,
        router_w: Tensor,
        experts: ExpertWeights,
        cfg: RouterConfig,
    }

    fn fixture(seed: u64, k: usize) -> Fixture {
        let mut rng = Rng(seed);
        let router_w = rng.tensor((E, H), 0.2);
        Fixture {
            router: dense(router_w.clone()),
            router_w,
            experts: dense_experts(&mut rng, E, H, I),
            cfg: RouterConfig::softmax_greedy(E, k, true),
        }
    }

    fn block(f: &Fixture, shared: Option<SharedExpert>, choice: ExecutorChoice) -> MoeBlock {
        MoeBlock::new(
            0,
            f.router.clone(),
            None,
            f.cfg.clone(),
            f.experts.clone(),
            shared,
            MoeStats::new(),
            choice,
            &Device::Cpu,
        )
        .unwrap()
    }

    fn inputs(seed: u64, t: usize) -> Tensor {
        Rng(seed ^ 0xABCDEF).tensor((t, H), 1.0)
    }

    fn assert_parity(f: &Fixture, x: &Tensor, shared: Option<SharedExpert>) {
        let b = block(f, shared.clone(), ExecutorChoice::Force(ExecutorKind::Grouped));
        let got = with_ctx(|ctx| b.forward(x, ctx).unwrap());
        let want = reference_moe(x, &f.router, None, &f.cfg, &mlps(&f.experts), shared.as_ref()).unwrap();
        let d = max_abs(&got, &want);
        assert!(d <= 1e-4, "T={} max_abs={d}", x.dims()[0]);
    }

    #[test]
    fn parity_t1() {
        assert_parity(&fixture(1, K), &inputs(1, 1), None);
    }
    #[test]
    fn parity_t2() {
        assert_parity(&fixture(2, K), &inputs(2, 2), None);
    }
    #[test]
    fn parity_t7() {
        assert_parity(&fixture(3, K), &inputs(3, 7), None);
    }
    #[test]
    fn parity_t64() {
        assert_parity(&fixture(4, K), &inputs(4, 64), None);
    }
    #[test]
    fn parity_t2048() {
        assert_parity(&fixture(5, K), &inputs(5, 2048), None);
    }

    /// Router whose column 0 dominates: x[:,0] = 10 forces fixed experts.
    fn skewed_fixture(col0: &[(usize, f32)]) -> (Fixture, Tensor) {
        let mut f = fixture(11, K);
        let mut w: Vec<f32> = Rng(99).vec(E * H, 0.01);
        for &(e, v) in col0 {
            w[e * H] = v;
        }
        f.router_w = Tensor::from_vec(w, (E, H), &Device::Cpu).unwrap();
        f.router = dense(f.router_w.clone());
        let mut xv: Vec<f32> = Rng(5).vec(33 * H, 1.0);
        for t in 0..33 {
            xv[t * H] = 10.0;
        }
        (f, Tensor::from_vec(xv, (33, H), &Device::Cpu).unwrap())
    }

    #[test]
    fn parity_all_to_one() {
        let (f, x) = skewed_fixture(&[(5, 3.0), (1, 2.0), (2, 1.5), (3, 1.0)]);
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        let plan = b.route(&x).unwrap();
        let h = plan.host().unwrap();
        assert_eq!(h.counts[5], 33, "every token must route to expert 5");
        assert_parity(&f, &x, None);
    }

    #[test]
    fn parity_empty_expert() {
        let (f, x) = skewed_fixture(&[(0, -5.0)]);
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        let plan = b.route(&x).unwrap();
        assert_eq!(plan.host().unwrap().counts[0], 0);
        assert_parity(&f, &x, None);
    }

    fn shared_expert(seed: u64, gated: bool) -> SharedExpert {
        let mut rng = Rng(seed);
        SharedExpert {
            mlp: SwiGluMlp::new(
                dense(rng.tensor((I, H), 0.1)),
                dense(rng.tensor((H, I), 0.1)),
                dense(rng.tensor((I, H), 0.1)),
            ),
            gate: gated.then(|| dense(rng.tensor((1, H), 0.2))),
        }
    }

    #[test]
    fn parity_shared_gated() {
        let f = fixture(21, K);
        let x = inputs(21, 9);
        assert_parity(&f, &x, Some(shared_expert(3, true)));
        assert_parity(&f, &x, Some(shared_expert(4, false)));
    }

    #[test]
    fn parity_chunking() {
        let f = fixture(31, 8);
        let x = inputs(31, 2048);
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        let got = with_ctx(|ctx| b.forward(&x, ctx).unwrap());
        // 2048 * 8 = 16384 slots -> 2 chunks -> 2 host syncs.
        assert_eq!(b.stats().host_syncs(), 2);
        let want = reference_moe(&x, &f.router, None, &f.cfg, &mlps(&f.experts), None).unwrap();
        assert!(max_abs(&got, &want) <= 1e-4);
        let s = b.stats().take_step().unwrap().unwrap();
        assert_eq!(s.moe_layers, 1);
        assert!(s.distinct_experts_max as usize <= E && s.distinct_experts_max >= 8);
    }

    #[test]
    fn grouped_one_sync_per_layer() {
        let f = fixture(41, K);
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        let x = inputs(41, 5);
        with_ctx(|ctx| {
            for _ in 0..3 {
                b.forward(&x, ctx).unwrap();
            }
        });
        assert_eq!(b.stats().host_syncs(), 3);
        assert_eq!(b.stats().calls(ExecutorKind::Grouped), 3);
        assert_eq!(b.stats().calls(ExecutorKind::PerToken), 0);
    }

    #[test]
    fn per_token_kind_counted() {
        let f = fixture(51, K);
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::PerToken));
        let x = inputs(51, 6);
        let got = with_ctx(|ctx| b.forward(&x, ctx).unwrap());
        assert_eq!(b.stats().calls(ExecutorKind::PerToken), 1);
        assert_eq!(b.stats().calls(ExecutorKind::Grouped), 0);
        assert_eq!(b.executor_kind(), ExecutorKind::PerToken);
        let want = reference_moe(&x, &f.router, None, &f.cfg, &mlps(&f.experts), None).unwrap();
        assert!(max_abs(&got, &want) <= 1e-4);
    }

    #[test]
    fn stats_distinct_and_nonfinite() {
        let mut f = fixture(61, K);
        let x = inputs(61, 12);
        // Clean run: distinct in [1, min(E, T*k)], no non-finite tokens.
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        with_ctx(|ctx| b.forward(&x, ctx).unwrap());
        let s = b.stats().take_step().unwrap().unwrap();
        assert_eq!(s.moe_layers, 1);
        assert!(s.distinct_experts_max >= 1 && s.distinct_experts_max as usize <= E.min(12 * K));
        assert_eq!(s.distinct_experts_sum, s.distinct_experts_max as u64);
        assert!(s.nonfinite_tokens.is_empty());
        assert_eq!(s.executor_calls, vec![(ExecutorKind::Grouped, 1)]);
        assert_eq!(s.host_syncs, 1);
        assert!(b.stats().take_step().unwrap().is_none());

        // Poison expert 7 with an INF weight.
        const POISON: usize = 7;
        if let ExpertWeights::Dense { down, .. } = &mut f.experts {
            let mut v: Vec<f32> = down[POISON].flatten_all().unwrap().to_vec1().unwrap();
            v[0] = f32::INFINITY;
            down[POISON] = Tensor::from_vec(v, (H, I), &Device::Cpu).unwrap();
        }
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        with_ctx(|ctx| b.forward(&x, ctx).unwrap());
        let lv: Vec<f32> = f.router.forward(&x).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let (ids, _) = host_route(&lv, 12, None, &f.cfg);
        let want: Vec<u32> = (0..12u32)
            .filter(|t| ids[*t as usize * K..(*t as usize + 1) * K].contains(&(POISON as u32)))
            .collect();
        assert!(!want.is_empty(), "fixture must route someone to the poisoned expert");
        let s = b.stats().take_step().unwrap().unwrap();
        assert_eq!(s.nonfinite_tokens, want);
        assert!(b.stats().take_step().unwrap().is_none());
    }

    #[test]
    fn stats_or_across_layers() {
        let f = fixture(71, K);
        let b = block(&f, None, ExecutorChoice::Force(ExecutorKind::Grouped));
        let b2 = b.with_stats(Arc::clone(b.stats()));
        let x = inputs(71, 4);
        with_ctx(|ctx| {
            b.forward(&x, ctx).unwrap();
            b2.forward(&x, ctx).unwrap();
        });
        let s = b.stats().take_step().unwrap().unwrap();
        assert_eq!(s.moe_layers, 2);
        assert_eq!(s.host_syncs, 2);
        assert_eq!(s.executor_calls, vec![(ExecutorKind::Grouped, 2)]);
    }

    #[test]
    fn with_stats_shares_executor() {
        let f = fixture(81, K);
        let b = block(&f, None, ExecutorChoice::Auto);
        let c = b.with_stats(MoeStats::new());
        assert!(std::ptr::eq(
            Arc::as_ptr(b.executor()) as *const (),
            Arc::as_ptr(c.executor()) as *const ()
        ));
        let x = inputs(81, 3);
        with_ctx(|ctx| b.forward(&x, ctx).unwrap());
        assert!(c.stats().take_step().unwrap().is_none());
        assert!(b.stats().take_step().unwrap().is_some());
    }

    fn gptq_experts(rng: &mut Rng) -> Vec<SwiGluMlp> {
        use crate::serving::quantization::GptqLinear;
        let q = |t: Tensor| MaybeQuantizedLinear::Gptq(GptqLinear::from_float(&t, None, 128).unwrap());
        (0..E)
            .map(|_| {
                SwiGluMlp::new(
                    q(rng.tensor((I, H), 0.1)),
                    q(rng.tensor((H, I), 0.1)),
                    q(rng.tensor((I, H), 0.1)),
                )
            })
            .collect()
    }

    #[test]
    fn grouped_uploads_cpu_resident_gptq() {
        let mut rng = Rng(91);
        let router = dense(rng.tensor((E, H), 0.2));
        let experts = gptq_experts(&mut rng);
        let cfg = RouterConfig::softmax_greedy(E, K, true);
        let b = MoeBlock::new(
            0,
            router.clone(),
            None,
            cfg.clone(),
            ExpertWeights::Quantized(experts.clone()),
            None,
            MoeStats::new(),
            ExecutorChoice::Force(ExecutorKind::Grouped),
            &Device::Cpu,
        )
        .unwrap();
        assert!(b.executor().device_bytes() > 0);
        let x = inputs(91, 10);
        let got = with_ctx(|ctx| b.forward(&x, ctx).unwrap());
        let want = reference_moe(&x, &router, None, &cfg, &experts, None).unwrap();
        assert!(max_abs(&got, &want) <= 1e-4);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn grouped_uploads_cpu_resident_gptq_cuda() {
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("no CUDA device; skipping");
            return;
        };
        let mut rng = Rng(92);
        let router_w = rng.tensor((E, H), 0.2);
        let experts = gptq_experts(&mut rng);
        let cfg = RouterConfig::softmax_greedy(E, K, true);
        let mut b = MoeBlock::new(
            0,
            dense(router_w.to_device(&cuda).unwrap()),
            None,
            cfg.clone(),
            ExpertWeights::Quantized(experts.clone()),
            None,
            MoeStats::new(),
            ExecutorChoice::Force(ExecutorKind::Grouped),
            &cuda,
        )
        .unwrap();
        for m in b.experts_mut().expect("sole owner") {
            for l in [&m.gate, &m.up, &m.down] {
                match l {
                    MaybeQuantizedLinear::Gptq(g) => {
                        assert!(g.qweight.device().is_cuda());
                        assert!(g.scales.device().is_cuda());
                        assert!(g.qzeros.device().is_cuda());
                    }
                    _ => panic!("expected GPTQ"),
                }
            }
        }
        let x = inputs(92, 10);
        let backend = crate::serving::kernels::cuda_backend::CudaBackend::new_with_device(Some(&cuda), 0).unwrap();
        let xc = x.to_device(&cuda).unwrap();
        let z = Tensor::zeros(1, DType::U32, &cuda).unwrap();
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
        let got = b.forward(&xc, &ctx).unwrap().to_device(&Device::Cpu).unwrap();
        let want = reference_moe(&x, &dense(router_w), None, &cfg, &experts, None).unwrap();
        let d = max_abs(&got, &want);
        let scale: f32 = want.abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(d <= 1e-2 * scale.max(1e-3), "max_abs={d} scale={scale}");
    }
}
