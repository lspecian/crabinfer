//! DeepSeek V2/V3 architecture model with paged attention.
//!
//! Supports models with `"architectures": ["DeepseekV2ForCausalLM"]` or
//! `"DeepseekV3ForCausalLM"` in their HuggingFace `config.json`.
//!
//! Key architectural differences from Llama:
//! - **MLA (Multi-Latent Attention)**: Compresses KV into low-rank latent vectors
//!   via down-projections, then up-projects for attention computation. This reduces
//!   KV cache size by ~10x compared to standard MHA.
//! - **MoE (Mixture of Experts)**: Uses shared experts + routed experts with top-k
//!   gating. Most layers are MoE; a few early layers use dense FFN.
//! - **RoPE on partial dimensions**: Only applied to a portion of Q and K (the
//!   "rope" portion), while the rest uses the compressed latent.
//!
//! Compatible with:
//! - DeepSeek-V2-Lite, DeepSeek-V2
//! - DeepSeek-V3, DeepSeek-R1

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{Device, Result, Tensor};
use candle_nn::Module;
use crate::serving::kernels::backend::PagedAttentionConfig;
use crate::serving::kernels::{KernelBackend, RopeStyle};

use super::attention::{causal_mask_with_offset, gather_cached_kv, precompute_rope};
use super::moe::{
    self, ExecutorChoice, ExecutorKind, ExpertLoadSpec, MoeBlock, MoeStats, MoeStepStats,
    RouterConfig, Scoring, SharedExpert, TopkMethod,
};
use super::{ForwardContext, ModelConfig, ModelRunner, RmsNorm, SwiGluMlp};
use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};
use crate::serving::safetensors_loader::{load_linear, load_proj_auto, load_tensor_fp32};

// ─── DeepSeek config ─────────────────────────────────────────────────────

/// DeepSeek V2/V3 specific configuration parsed from `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct DeepSeekConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    // ── MLA (Multi-Latent Attention) ──

    /// Latent dimension for compressed KV (q_lora_rank).
    /// If 0 or absent, standard MHA is used for that layer.
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    /// Latent dimension for compressed KV (kv_lora_rank).
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    /// Non-RoPE head dimension (qk_nope_head_dim).
    #[serde(default)]
    pub qk_nope_head_dim: Option<usize>,
    /// RoPE head dimension (qk_rope_head_dim).
    #[serde(default)]
    pub qk_rope_head_dim: Option<usize>,
    /// Value head dimension (v_head_dim).
    #[serde(default)]
    pub v_head_dim: Option<usize>,

    // ── MoE (Mixture of Experts) ──

    /// Number of routed experts.
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    /// Number of shared experts (always active).
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    /// Number of experts activated per token (top-k).
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    /// First layer index that uses MoE (layers before this use dense FFN).
    #[serde(default)]
    pub first_k_dense_replace: Option<usize>,
    /// Router scoring (`softmax` V2, `sigmoid` V3). Informational: the scoring
    /// follows `model_type` (HF native), a mismatch is logged.
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    /// `greedy` | `group_limited_greedy` | `noaux_tc`.
    #[serde(default = "default_topk_method")]
    pub topk_method: String,
    #[serde(default)]
    pub n_group: Option<usize>,
    #[serde(default)]
    pub topk_group: Option<usize>,
    /// Renormalize the top-k weights (V3 only; HF native V2 never renormalizes).
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    /// Inner size of each routed expert (shared experts use
    /// `moe_intermediate_size * n_shared_experts`; shapes come from the tensors).
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    /// Every `moe_layer_freq`-th layer (after `first_k_dense_replace`) is MoE.
    #[serde(default = "default_moe_layer_freq")]
    pub moe_layer_freq: usize,
    /// HF `rope_scaling` (`type`/`rope_type` "yarn" supported, see [`YarnParams`]).
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,

    #[serde(default)]
    pub model_type: Option<String>,
}

fn default_scoring_func() -> String {
    "softmax".to_string()
}

fn default_topk_method() -> String {
    "greedy".to_string()
}

fn default_routed_scaling_factor() -> f64 {
    1.0
}

fn default_moe_layer_freq() -> usize {
    1
}

fn default_rms_norm_eps() -> f64 {
    1e-5
}

fn default_rope_theta() -> f64 {
    10000.0
}

impl DeepSeekConfig {
    pub fn head_size(&self) -> usize {
        // For MLA models, head_size is qk_nope_head_dim + qk_rope_head_dim
        if let (Some(nope), Some(rope)) = (self.qk_nope_head_dim, self.qk_rope_head_dim) {
            nope + rope
        } else {
            self.hidden_size / self.num_attention_heads
        }
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads
            .unwrap_or(self.num_attention_heads)
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_position_embeddings.unwrap_or(4096)
    }

    pub fn rope_dim(&self) -> usize {
        // For MLA, only qk_rope_head_dim dimensions get RoPE
        self.qk_rope_head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Whether this model uses MLA attention.
    pub fn is_mla(&self) -> bool {
        self.kv_lora_rank.is_some() && self.kv_lora_rank.unwrap_or(0) > 0
    }

    /// Whether a given layer uses MoE.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        let first_dense = self.first_k_dense_replace.unwrap_or(0);
        let has_moe = self.n_routed_experts.unwrap_or(0) > 0;
        has_moe && layer_idx >= first_dense && layer_idx % self.moe_layer_freq.max(1) == 0
    }

    /// True for `model_type == "deepseek_v3"`.
    pub fn is_v3(&self) -> bool {
        self.model_type.as_deref() == Some("deepseek_v3")
    }

    /// Router semantics following HF native transformers (the goldens come
    /// from it):
    /// - `deepseek_v2`: softmax; `topk_method` greedy | group_limited_greedy;
    ///   NEVER renormalizes (a `norm_topk_prob: true` in config.json is
    ///   ignored with a warning); weights *= `routed_scaling_factor`.
    /// - `deepseek_v3`: sigmoid + `e_score_correction_bias`, noaux_tc group
    ///   selection; renormalizes iff `norm_topk_prob`; then scales.
    pub fn router_config(&self) -> Result<RouterConfig> {
        let num_experts = self.n_routed_experts.unwrap_or(0);
        let top_k = self.num_experts_per_tok.unwrap_or(2);
        let n_group = self.n_group.unwrap_or(1).max(1);
        let topk_group = self.topk_group.unwrap_or(n_group).max(1);
        let method = match self.topk_method.as_str() {
            "greedy" => TopkMethod::Greedy,
            "group_limited_greedy" => TopkMethod::GroupLimitedGreedy,
            "noaux_tc" => TopkMethod::NoauxTc,
            other => {
                return Err(candle_core::Error::Msg(format!(
                    "DeepSeek: unsupported topk_method {other:?} (expected greedy, group_limited_greedy or noaux_tc)"
                )))
            }
        };
        let cfg = if self.is_v3() {
            if self.scoring_func != "sigmoid" {
                tracing::warn!(
                    "DeepSeek V3 config has scoring_func={:?}; HF V3 always uses sigmoid",
                    self.scoring_func
                );
            }
            RouterConfig {
                num_experts,
                top_k,
                scoring: Scoring::Sigmoid,
                topk_method: TopkMethod::NoauxTc,
                n_group,
                topk_group,
                norm_topk_prob: self.norm_topk_prob,
                routed_scaling_factor: self.routed_scaling_factor,
            }
        } else {
            if self.norm_topk_prob {
                tracing::warn!(
                    "DeepSeek V2 config sets norm_topk_prob=true; HF native V2 never renormalizes, ignoring it"
                );
            }
            if self.scoring_func != "softmax" {
                tracing::warn!(
                    "DeepSeek V2 config has scoring_func={:?}; HF V2 always uses softmax",
                    self.scoring_func
                );
            }
            if method == TopkMethod::NoauxTc {
                return Err(candle_core::Error::Msg(
                    "DeepSeek V2: topk_method noaux_tc is a V3 method".to_string(),
                ));
            }
            RouterConfig {
                num_experts,
                top_k,
                scoring: Scoring::Softmax,
                topk_method: method,
                n_group,
                topk_group,
                norm_topk_prob: false,
                routed_scaling_factor: self.routed_scaling_factor,
            }
        };
        Ok(cfg)
    }

    /// Value head dimension for MLA (for the KV cache).
    pub fn value_head_dim(&self) -> usize {
        self.v_head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Parsed YaRN parameters (`None` without rope scaling). Unknown scaling
    /// types are a load error rather than being silently ignored.
    pub(crate) fn yarn(&self) -> Result<Option<YarnParams>> {
        match &self.rope_scaling {
            None => Ok(None),
            Some(v) => YarnParams::from_rope_scaling(v, self.max_seq_len()),
        }
    }
}

// ─── YaRN rope scaling ───────────────────────────────────────────────────

/// HF `yarn_get_mscale`: `0.1 * mscale * ln(scale) + 1` for `scale > 1`, else 1.
pub(crate) fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// YaRN parameters as HF transformers (5.27.1) reads them from
/// `rope_scaling` (`_compute_yarn_parameters` + `yarn_apply_mscale`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct YarnParams {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// `None` when absent or 0 (HF tests truthiness).
    pub mscale: Option<f64>,
    /// `None` when absent or 0 (HF tests truthiness).
    pub mscale_all_dim: Option<f64>,
    /// Explicit cos/sin scale; inferred from the mscales when absent.
    pub attention_factor: Option<f64>,
    pub truncate: bool,
}

impl YarnParams {
    /// Parse a `rope_scaling` object. `null` and `type`/`rope_type` "default"
    /// mean no scaling; "yarn" is supported; anything else is an error.
    pub(crate) fn from_rope_scaling(
        v: &serde_json::Value,
        max_position_embeddings: usize,
    ) -> Result<Option<Self>> {
        if v.is_null() {
            return Ok(None);
        }
        let err = |m: String| candle_core::Error::Msg(format!("DeepSeek rope_scaling: {m}"));
        let obj = v
            .as_object()
            .ok_or_else(|| err(format!("expected an object, got {v}")))?;
        let ty = obj
            .get("rope_type")
            .or_else(|| obj.get("type"))
            .and_then(|t| t.as_str());
        match ty {
            Some("yarn") => {}
            Some("default") => return Ok(None),
            other => {
                return Err(err(format!(
                    "unsupported rope scaling type {other:?} (only \"yarn\" is implemented)"
                )))
            }
        }
        let num = |k: &str| obj.get(k).and_then(|x| x.as_f64());
        // HF: `x or default` / `if mscale and mscale_all_dim` (0 counts as unset).
        let truthy = |k: &str| num(k).filter(|x| *x != 0.0);
        let original = num("original_max_position_embeddings")
            .map(|x| x as usize)
            .unwrap_or(max_position_embeddings)
            .max(1);
        let factor = num("factor")
            .unwrap_or(max_position_embeddings as f64 / original as f64);
        Ok(Some(Self {
            factor,
            original_max_position_embeddings: original,
            beta_fast: truthy("beta_fast").unwrap_or(32.0),
            beta_slow: truthy("beta_slow").unwrap_or(1.0),
            mscale: truthy("mscale"),
            mscale_all_dim: truthy("mscale_all_dim"),
            attention_factor: num("attention_factor"),
            truncate: obj.get("truncate").and_then(|t| t.as_bool()).unwrap_or(true),
        }))
    }

    /// Scale applied to cos/sin (HF `attention_factor`).
    pub(crate) fn attention_factor(&self) -> f64 {
        if let Some(a) = self.attention_factor {
            return a;
        }
        match (self.mscale, self.mscale_all_dim) {
            (Some(m), Some(a)) => {
                yarn_get_mscale(self.factor, m) / yarn_get_mscale(self.factor, a)
            }
            _ => yarn_get_mscale(self.factor, 1.0),
        }
    }

    /// Multiplier on the MLA softmax scale (HF `yarn_apply_mscale`):
    /// `yarn_get_mscale(factor, mscale_all_dim)^2`, or 1 without `mscale_all_dim`.
    pub(crate) fn softmax_scale_factor(&self) -> f64 {
        match self.mscale_all_dim {
            Some(a) => {
                let m = yarn_get_mscale(self.factor, a);
                m * m
            }
            None => 1.0,
        }
    }

    /// YaRN inverse frequencies for a `dim`-wide rotary head: interpolation
    /// (divided by `factor`) blended with extrapolation (unchanged) by a
    /// linear ramp between the beta_fast / beta_slow correction dims.
    pub(crate) fn inv_freq(&self, dim: usize, base: f64) -> Vec<f32> {
        let correction_dim = |rot: f64| {
            (dim as f64 * (self.original_max_position_embeddings as f64 / (rot * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * base.ln())
        };
        let (mut low, mut high) = (correction_dim(self.beta_fast), correction_dim(self.beta_slow));
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        let low = low.max(0.0);
        let mut high = high.min(dim as f64 - 1.0);
        if low == high {
            high += 0.001;
        }
        (0..dim / 2)
            .map(|i| {
                let pos_freq = base.powf((2 * i) as f64 / dim as f64);
                let extrapolation = 1.0 / pos_freq;
                let interpolation = 1.0 / (self.factor * pos_freq);
                let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                let extra_w = 1.0 - ramp;
                (interpolation * (1.0 - extra_w) + extrapolation * extra_w) as f32
            })
            .collect()
    }
}

/// RoPE tables for YaRN: `(cos, sin)` `[max_seq_len, rope_dim/2]`, both
/// multiplied by the yarn attention factor.
pub(crate) fn precompute_rope_yarn(
    rope_dim: usize,
    theta: f64,
    max_seq_len: usize,
    yarn: &YarnParams,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = rope_dim / 2;
    let inv_freq = yarn.inv_freq(rope_dim, theta);
    let inv_freq = Tensor::new(inv_freq.as_slice(), device)?.reshape((1, half))?;
    let positions: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
    let positions = Tensor::new(positions.as_slice(), device)?.reshape((max_seq_len, 1))?;
    let freqs = positions.matmul(&inv_freq)?;
    let af = yarn.attention_factor();
    Ok(((freqs.cos()? * af)?, (freqs.sin()? * af)?))
}

/// MLA's own RoPE tables, rotary style and softmax scale. MLA bypasses
/// `PagedAttentionLayer` (it writes and reads the paged cache itself), so the
/// YaRN-adjusted scale lives here, not in attention.rs.
#[derive(Clone)]
struct MlaRope {
    /// `[max_seq_len, rope_dim/2]` (YaRN-scaled when configured).
    cos: Tensor,
    sin: Tensor,
    /// DeepSeek V2 (complex pairs) and V3 (`rope_interleave`) rotate
    /// adjacent pairs.
    style: RopeStyle,
    /// `(nope + rope)^-0.5`, times `mscale(factor, mscale_all_dim)^2` with YaRN.
    softmax_scale: f32,
}

impl MlaRope {
    fn from_config(cfg: &DeepSeekConfig, device: &Device) -> Result<Self> {
        let rope_dim = cfg.rope_dim();
        let max_seq_len = cfg.max_seq_len();
        let base_scale = (cfg.head_size() as f64).powf(-0.5);
        let (cos, sin, softmax_scale) = match cfg.yarn()? {
            None => {
                let (c, s) = precompute_rope(rope_dim, cfg.rope_theta as f32, max_seq_len, device)?;
                (c, s, base_scale)
            }
            Some(y) => {
                let (c, s) = precompute_rope_yarn(rope_dim, cfg.rope_theta, max_seq_len, &y, device)?;
                tracing::info!(
                    "DeepSeek YaRN: factor={} original_max={} attention_factor={:.6} softmax_scale={:.6}",
                    y.factor,
                    y.original_max_position_embeddings,
                    y.attention_factor(),
                    base_scale * y.softmax_scale_factor()
                );
                (c, s, base_scale * y.softmax_scale_factor())
            }
        };
        Ok(Self { cos, sin, style: RopeStyle::Interleaved, softmax_scale: softmax_scale as f32 })
    }
}

// ─── MLA Attention ───────────────────────────────────────────────────────

/// Multi-Latent Attention layer for DeepSeek V2/V3.
///
/// Instead of separate Q, K, V projections, MLA uses:
/// 1. Down-project input to a low-rank latent space (kv_lora_rank)
/// 2. Up-project from latent to K and V
/// 3. Q gets its own down+up projection (q_lora_rank)
/// 4. RoPE is applied only to a subset of Q/K dimensions
///
/// This reduces KV cache from `2 * num_heads * head_size` to `kv_lora_rank + qk_rope_head_dim`,
/// a dramatic memory savings for large models.
#[derive(Clone)]
struct MlaLayer {
    /// Pre-attention RMS normalization.
    attn_norm: RmsNorm,

    // ── Q path ──
    /// Q down-projection: [hidden_size] -> [q_lora_rank] (optional, for compressed Q).
    q_a_proj: Option<MaybeQuantizedLinear>,
    /// Q normalization after down-projection.
    q_a_norm: Option<RmsNorm>,
    /// Q up-projection: [q_lora_rank] -> [num_heads * (qk_nope_head_dim + qk_rope_head_dim)].
    /// Or direct Q projection if no q_lora_rank.
    q_b_proj: MaybeQuantizedLinear,

    // ── KV path ──
    /// KV down-projection: [hidden_size] -> [kv_lora_rank + qk_rope_head_dim].
    kv_a_proj: MaybeQuantizedLinear,
    /// KV normalization after down-projection.
    kv_a_norm: RmsNorm,
    /// KV up-projection: [kv_lora_rank] -> [num_heads * (qk_nope_head_dim + v_head_dim)].
    kv_b_proj: MaybeQuantizedLinear,

    /// Output projection.
    attn_output: MaybeQuantizedLinear,

    /// Pre-MLP RMS normalization.
    ffn_norm: RmsNorm,
    /// Feed-forward network (dense or MoE).
    mlp: DeepSeekMlp,

    /// RoPE tables, rotary style and softmax scale (YaRN-aware).
    rope: MlaRope,

    /// Model dimensions for splitting.
    num_heads: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    kv_lora_rank: usize,
    v_head_dim: usize,
}

impl MlaLayer {
    fn forward(&self, x: &Tensor, ctx: &ForwardContext, layer_idx: usize) -> Result<Tensor> {
        let residual = x;
        let x = self.attn_norm.forward_fused(x, ctx.backend)?;
        let total_tokens = x.dims()[0];

        // ── Q path ──
        let q = if let (Some(ref q_a), Some(ref q_a_norm)) = (&self.q_a_proj, &self.q_a_norm) {
            // Compressed Q: down-project -> norm -> up-project
            let q_latent = q_a.forward(&x)?;
            let q_latent = q_a_norm.forward(&q_latent)?;
            self.q_b_proj.forward(&q_latent)?
        } else {
            // Direct Q projection
            self.q_b_proj.forward(&x)?
        };

        // Q shape: [total_tokens, num_heads * (qk_nope_head_dim + qk_rope_head_dim)]
        // Split into nope and rope portions per head
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let q = q.reshape((total_tokens, self.num_heads, q_head_dim))?;
        let q_nope = q.narrow(2, 0, self.qk_nope_head_dim)?;
        let q_rope = q.narrow(2, self.qk_nope_head_dim, self.qk_rope_head_dim)?;

        // ── KV path ──
        // Down-project: [hidden_size] -> [kv_lora_rank + qk_rope_head_dim]
        let kv_a = self.kv_a_proj.forward(&x)?;
        let kv_latent = kv_a.narrow(1, 0, self.kv_lora_rank)?.contiguous()?;
        let k_rope_raw = kv_a.narrow(1, self.kv_lora_rank, self.qk_rope_head_dim)?;

        // Normalize the latent
        let kv_latent = self.kv_a_norm.forward(&kv_latent)?;

        // Up-project: [kv_lora_rank] -> [num_heads * (qk_nope_head_dim + v_head_dim)]
        let kv_b = self.kv_b_proj.forward(&kv_latent)?;
        let kv_b = kv_b.reshape((
            total_tokens,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        ))?;

        let k_nope = kv_b.narrow(2, 0, self.qk_nope_head_dim)?;
        let v = kv_b.narrow(2, self.qk_nope_head_dim, self.v_head_dim)?;

        // Expand k_rope to all heads: [total_tokens, qk_rope_head_dim] -> [total_tokens, num_heads, qk_rope_head_dim]
        let k_rope = k_rope_raw
            .unsqueeze(1)?
            .expand((total_tokens, self.num_heads, self.qk_rope_head_dim))?
            .contiguous()?;

        // Apply RoPE to the rope portions of Q and K
        let q_rope = ctx.backend.fused_rope(
            &q_rope.contiguous()?,
            ctx.positions,
            &self.rope.cos,
            &self.rope.sin,
            self.num_heads,
            self.qk_rope_head_dim,
            self.qk_rope_head_dim,
            self.rope.style,
        )?;
        let k_rope = ctx.backend.fused_rope(
            &k_rope,
            ctx.positions,
            &self.rope.cos,
            &self.rope.sin,
            self.num_heads,
            self.qk_rope_head_dim,
            self.qk_rope_head_dim,
            self.rope.style,
        )?;

        // Concatenate nope and rope portions for full Q and K
        // Q: [total_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]
        let q_full = Tensor::cat(&[&q_nope.contiguous()?, &q_rope], 2)?;
        // K: [total_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]
        let k_full = Tensor::cat(&[&k_nope.contiguous()?, &k_rope], 2)?;

        // K/V go to the paged cache with the full qk head size (the engine
        // allocates both caches with `head_size() = nope + rope`); V is
        // zero-padded to that width and narrowed back after attention.
        let (key_cache, value_cache) = &ctx.kv_caches[layer_idx];
        self.write_kv(&k_full, &v, key_cache, value_cache, ctx)?;

        // Decode reads the whole context from the paged cache; prefill (incl.
        // prefix-hit suffixes, later chunks and mixed batches) uses SDPA with
        // the cached context gathered back (same split as PagedAttentionLayer).
        let attn_out = if ctx.is_all_decode {
            self.decode_attention(&q_full, key_cache, value_cache, ctx)?
        } else {
            self.sdpa_attention(&q_full, &k_full, &v, key_cache, value_cache, ctx)?
        };

        // Output projection
        let attn_proj = self.attn_output.forward(&attn_out)?;

        // Fused residual add + RMSNorm for MLP
        let (x, residual) = self
            .ffn_norm
            .forward_add_fused(&attn_proj, residual, ctx.backend)?;

        // MLP + residual
        let mlp_out = self.mlp.forward(&x, ctx)?;
        mlp_out + &residual
    }

    /// qk head size (`nope + rope`): the paged cache width for both K and V.
    fn qk_head_size(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Write K `[T, H, nope+rope]` and V `[T, H, v_head]` to the paged cache.
    ///
    /// The backends derive the head size and the value stride from K, so V is
    /// zero-padded to the K head size first (writing an unpadded narrower V
    /// read past the end of each V row). K/V are cast to the cache dtype
    /// like `PagedAttentionLayer` does.
    fn write_kv(
        &self,
        k_full: &Tensor,
        v: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        ctx: &ForwardContext,
    ) -> Result<()> {
        let v_pad = pad_head_dim(v, self.qk_head_size())?;
        let cache_dtype = key_cache.dtype();
        if cache_dtype != k_full.dtype() && cache_dtype.is_float() {
            let k_c = k_full.to_dtype(cache_dtype)?;
            let v_c = v_pad.to_dtype(cache_dtype)?;
            ctx.backend.reshape_and_cache(&k_c, &v_c, key_cache, value_cache, ctx.slot_mapping)
        } else {
            ctx.backend.reshape_and_cache(k_full, &v_pad, key_cache, value_cache, ctx.slot_mapping)
        }
    }

    /// Decode (every sequence has exactly one new token): the backend's paged
    /// attention kernel over the whole cached context, with head size
    /// `nope + rope` and the MLA (YaRN-aware) softmax scale. The padded V
    /// columns are zeros, so the output is narrowed back to `v_head_dim`.
    ///
    /// Returns `[num_seqs, num_heads * v_head_dim]` in the query dtype.
    fn decode_attention(
        &self,
        query: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        ctx: &ForwardContext,
    ) -> Result<Tensor> {
        let head_size = self.qk_head_size();
        let num_seqs = query.dims()[0];
        let act_dtype = query.dtype();
        let cache_dtype = key_cache.dtype();
        let q = if cache_dtype != act_dtype && cache_dtype.is_float() {
            query.to_dtype(cache_dtype)?
        } else {
            query.contiguous()?
        };
        let output = Tensor::zeros((num_seqs, self.num_heads, head_size), q.dtype(), q.device())?;
        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads: self.num_heads,
            scale: self.rope.softmax_scale,
            max_context_len: ctx.max_context_len,
        };
        ctx.backend.paged_attention(
            &output,
            &q,
            key_cache,
            value_cache,
            ctx.block_table,
            ctx.context_lens,
            &config,
        )?;
        output
            .narrow(2, 0, self.v_head_dim)?
            .contiguous()?
            .reshape((num_seqs, self.num_heads * self.v_head_dim))?
            .to_dtype(act_dtype)
    }

    /// Per-sequence SDPA for MLA prefill (handles v_head_dim != qk head dim).
    ///
    /// Tokens already in the paged cache (context longer than this step's new
    /// tokens: prefix-cache hit, later prefill chunk, decode rows of a mixed
    /// batch) are gathered back from the cache so the new queries attend to
    /// the whole context. The cached V is padded to the qk head size and is
    /// narrowed back to `v_head_dim` here.
    fn sdpa_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        ctx: &ForwardContext,
    ) -> Result<Tensor> {
        let scale = self.rope.softmax_scale as f64;
        let num_seqs = ctx.query_start_loc.len() - 1;
        let mut outputs = Vec::with_capacity(num_seqs);

        for seq_idx in 0..num_seqs {
            let start = ctx.query_start_loc[seq_idx];
            let end = ctx.query_start_loc[seq_idx + 1];
            let seq_len = end - start;
            if seq_len == 0 {
                continue;
            }

            // [seq_len, num_heads, head_size] -> [1, num_heads, seq_len, head_size]
            let mut k_new = key.narrow(0, start, seq_len)?;
            let mut v_new = value.narrow(0, start, seq_len)?;

            let ctx_len = ctx.seq_lens.get(seq_idx).copied().unwrap_or(seq_len);
            let num_cached = ctx_len.saturating_sub(seq_len);
            if num_cached > 0 {
                let (k_cached, v_cached) = gather_cached_kv(
                    key_cache, value_cache, ctx.block_table, seq_idx, num_cached,
                )?;
                let v_cached = v_cached.narrow(2, 0, self.v_head_dim)?;
                k_new = Tensor::cat(&[&k_cached.to_dtype(k_new.dtype())?, &k_new], 0)?;
                v_new = Tensor::cat(&[&v_cached.to_dtype(v_new.dtype())?, &v_new], 0)?;
            }

            let q_seq = query.narrow(0, start, seq_len)?.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
            let k_seq = k_new.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
            let v_seq = v_new.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;

            // Attention: [1, num_heads, seq_len, num_cached + seq_len]
            let attn_weights = (q_seq.matmul(&k_seq.t()?)? * scale)?;

            // Causal mask (offset by the cached context)
            let mask = causal_mask_with_offset(seq_len, num_cached, query.device())?;
            let neg_inf = Tensor::new(f32::NEG_INFINITY, query.device())?
                .to_dtype(attn_weights.dtype())?
                .broadcast_as(attn_weights.shape())?;
            let mask_broad = mask.broadcast_as(attn_weights.shape())?;
            let attn_weights = mask_broad.where_cond(&neg_inf, &attn_weights)?;

            // Softmax in F32 then back to the activation dtype, as HF eager
            // attention does (bf16 softmax over yarn-scaled scores was the
            // dominant bf16 error vs HF: up to 0.13 rel on the fixtures).
            let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights.to_dtype(candle_core::DType::F32)?)?
                .to_dtype(v_seq.dtype())?;
            let attn_output = attn_weights.matmul(&v_seq)?;

            // [1, num_heads, seq_len, v_head_dim] -> [seq_len, num_heads * v_head_dim]
            let attn_output = attn_output
                .squeeze(0)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((seq_len, self.num_heads * self.v_head_dim))?;

            outputs.push(attn_output);
        }

        if outputs.len() == 1 {
            Ok(outputs.into_iter().next().unwrap())
        } else {
            Tensor::cat(&outputs, 0)
        }
    }
}

/// Zero-pad the last dim of `[T, H, d]` to `width` (no copy when equal).
fn pad_head_dim(x: &Tensor, width: usize) -> Result<Tensor> {
    let (t, h, d) = x.dims3()?;
    if d == width {
        return x.contiguous();
    }
    if d > width {
        candle_core::bail!("MLA: v_head_dim {d} exceeds the qk head size {width} (cache width)");
    }
    let zeros = Tensor::zeros((t, h, width - d), x.dtype(), x.device())?;
    Tensor::cat(&[&x.contiguous()?, &zeros], 2)
}

// ─── MoE / Dense MLP ────────────────────────────────────────────────────

/// Feed-forward network that can be either dense (SwiGLU) or MoE.
#[derive(Clone)]
enum DeepSeekMlp {
    /// Standard dense SwiGLU MLP.
    Dense(SwiGluMlp),
    /// Mixture of Experts with shared + routed experts (shared MoE layer).
    Moe(MoeBlock),
}

impl DeepSeekMlp {
    fn forward(&self, x: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward_fused(x, ctx.backend),
            Self::Moe(moe) => moe.forward(x, ctx),
        }
    }
}

// ─── DeepSeek model ──────────────────────────────────────────────────────

/// DeepSeek V2/V3 model with MLA attention and MoE.
pub struct SafetensorsDeepSeekModel {
    embed_table: Tensor,
    layers: Vec<MlaLayer>,
    norm: RmsNorm,
    lm_head: MaybeQuantizedLinear,
    config: ModelConfig,
    /// MoE stats sink for THIS instance (fresh per `clone_model()`).
    moe_stats: Arc<MoeStats>,
}

impl SafetensorsDeepSeekModel {
    /// Load a DeepSeek V2/V3 model from safetensors weights.
    pub fn from_safetensors(
        ds_config: &DeepSeekConfig,
        weights: &HashMap<String, Tensor>,
        device: &Device,
        quantization: QuantizationMethod,
        serving_dtype: candle_core::DType,
    ) -> Result<Self> {
        let num_heads = ds_config.num_attention_heads;
        let num_kv_heads = ds_config.num_kv_heads();
        let head_size = ds_config.head_size();
        let hidden_size = ds_config.hidden_size;
        let rope_dim = ds_config.rope_dim();
        let max_seq_len = ds_config.max_seq_len();
        let rms_norm_eps = ds_config.rms_norm_eps;
        let rope_theta = ds_config.rope_theta as f32;
        let qk_nope_head_dim = ds_config.qk_nope_head_dim.unwrap_or(0);
        let qk_rope_head_dim = ds_config.qk_rope_head_dim.unwrap_or(head_size);
        let kv_lora_rank = ds_config.kv_lora_rank.unwrap_or(0);
        let v_head_dim = ds_config.value_head_dim();

        // MLA pads V into the qk-wide cache, so V may not be wider than it.
        if v_head_dim > head_size {
            return Err(candle_core::Error::Msg(format!(
                "DeepSeek: v_head_dim {v_head_dim} > qk head size {head_size} is not supported (paged cache width)"
            )));
        }

        let model_config = ModelConfig {
            hidden_size,
            intermediate_size: ds_config.intermediate_size,
            num_heads,
            num_kv_heads,
            num_layers: ds_config.num_hidden_layers,
            head_size,
            vocab_size: ds_config.vocab_size,
            rms_norm_eps,
            rope_theta,
            rope_dim,
            max_seq_len,
        };

        // Load embeddings (always FP32 — norm/embed preservation per DTYPE-04)
        let embed_table = load_tensor_fp32(weights, "model.embed_tokens.weight", device)?;

        // Load output projection (lm_head stays FP32)
        let lm_head = if weights.contains_key("lm_head.weight") {
            load_linear(weights, "lm_head.weight", device, QuantizationMethod::None, candle_core::DType::F32)?
        } else {
            let qmm = candle_core::quantized::QMatMul::Tensor(embed_table.clone());
            MaybeQuantizedLinear::from_qmatmul(qmm, QuantizationMethod::None, device)?
        };

        // Final norm (always FP32)
        let norm_weight = load_tensor_fp32(weights, "model.norm.weight", device)?;
        let norm = RmsNorm {
            weight: norm_weight,
            eps: rms_norm_eps as f32,
        };

        // RoPE tables (rope portion only), rotary style and softmax scale,
        // YaRN-aware; shared by all layers (Tensor clones are O(1)).
        let mla_rope = MlaRope::from_config(ds_config, device)?;

        // MoE: one stats sink per model instance; routing + executor choice
        // resolved once at load (explicit unavailable choices fail here).
        let moe_stats = MoeStats::new();
        let has_moe = (0..ds_config.num_hidden_layers).any(|i| ds_config.is_moe_layer(i));
        let router_cfg = if has_moe { Some(ds_config.router_config()?) } else { None };
        let executor_choice = if has_moe { ExecutorChoice::from_env()? } else { ExecutorChoice::Auto };

        // Load transformer layers
        let mut layers = Vec::with_capacity(ds_config.num_hidden_layers);
        for i in 0..ds_config.num_hidden_layers {
            let prefix = format!("model.layers.{i}");

            // Norm weights always FP32 (DTYPE-04)
            let attn_norm_weight = load_tensor_fp32(
                weights,
                &format!("{prefix}.input_layernorm.weight"),
                device,
            )?;
            let attn_norm = RmsNorm {
                weight: attn_norm_weight,
                eps: rms_norm_eps as f32,
            };

            // ── Q path ──
            let (q_a_proj, q_a_norm, q_b_proj) = if ds_config.q_lora_rank.is_some()
                && ds_config.q_lora_rank.unwrap_or(0) > 0
                && weights.contains_key(&format!("{prefix}.self_attn.q_a_proj.weight"))
            {
                let q_a = load_linear(
                    weights,
                    &format!("{prefix}.self_attn.q_a_proj.weight"),
                    device,
                    quantization,
                    serving_dtype,
                )?;
                // q_a_layernorm is a norm weight — always FP32
                let q_a_norm_w = load_tensor_fp32(
                    weights,
                    &format!("{prefix}.self_attn.q_a_layernorm.weight"),
                    device,
                )?;
                let q_a_norm = RmsNorm {
                    weight: q_a_norm_w,
                    eps: rms_norm_eps as f32,
                };
                let q_b = load_linear(
                    weights,
                    &format!("{prefix}.self_attn.q_b_proj.weight"),
                    device,
                    quantization,
                    serving_dtype,
                )?;
                (Some(q_a), Some(q_a_norm), q_b)
            } else {
                // Direct Q projection (no compression)
                let q_proj = load_linear(
                    weights,
                    &format!("{prefix}.self_attn.q_proj.weight"),
                    device,
                    quantization,
                    serving_dtype,
                )?;
                (None, None, q_proj)
            };

            // ── KV path ──
            let kv_a_proj_name = if weights
                .contains_key(&format!("{prefix}.self_attn.kv_a_proj_with_mqa.weight"))
            {
                format!("{prefix}.self_attn.kv_a_proj_with_mqa.weight")
            } else {
                format!("{prefix}.self_attn.kv_a_proj.weight")
            };
            let kv_a_proj = load_linear(weights, &kv_a_proj_name, device, quantization, serving_dtype)?;

            // kv_a_layernorm is a norm weight — always FP32
            let kv_a_norm_w = load_tensor_fp32(
                weights,
                &format!("{prefix}.self_attn.kv_a_layernorm.weight"),
                device,
            )?;
            let kv_a_norm = RmsNorm {
                weight: kv_a_norm_w,
                eps: rms_norm_eps as f32,
            };

            let kv_b_proj = load_linear(
                weights,
                &format!("{prefix}.self_attn.kv_b_proj.weight"),
                device,
                quantization,
                serving_dtype,
            )?;

            let attn_output = load_linear(
                weights,
                &format!("{prefix}.self_attn.o_proj.weight"),
                device,
                quantization,
                serving_dtype,
            )?;

            // FFN norm — always FP32
            let ffn_norm_weight = load_tensor_fp32(
                weights,
                &format!("{prefix}.post_attention_layernorm.weight"),
                device,
            )?;
            let ffn_norm = RmsNorm {
                weight: ffn_norm_weight,
                eps: rms_norm_eps as f32,
            };

            // ── MLP: Dense or MoE ──
            let mlp = if ds_config.is_moe_layer(i) {
                let router_cfg = router_cfg.as_ref().ok_or_else(|| {
                    candle_core::Error::Msg("DeepSeek: MoE layer without router config".to_string())
                })?;
                // Router in F32 (HF computes it in f32); quantized routers allowed.
                let router = load_proj_auto(
                    weights,
                    &format!("{prefix}.mlp.gate"),
                    device,
                    QuantizationMethod::None,
                    candle_core::DType::F32,
                )?;
                let bias_name = format!("{prefix}.mlp.gate.e_score_correction_bias");
                let e_score_bias = if weights.contains_key(&bias_name) {
                    Some(load_tensor_fp32(weights, &bias_name, device)?)
                } else {
                    None
                };
                let experts = moe::load_experts(&ExpertLoadSpec {
                    weights,
                    prefix: format!("{prefix}.mlp.experts"),
                    num_experts: router_cfg.num_experts,
                    device: device.clone(),
                    dtype: serving_dtype,
                    quantization,
                })?;
                // Ungated shared experts; inner size comes from the tensor shapes.
                let shared = if ds_config.n_shared_experts.unwrap_or(0) > 0 {
                    let sp = format!("{prefix}.mlp.shared_experts");
                    let load = |proj: &str| {
                        load_proj_auto(weights, &format!("{sp}.{proj}"), device, quantization, serving_dtype)
                    };
                    Some(SharedExpert {
                        mlp: SwiGluMlp::new(load("gate_proj")?, load("down_proj")?, load("up_proj")?),
                        gate: None,
                    })
                } else {
                    None
                };
                DeepSeekMlp::Moe(MoeBlock::new(
                    i,
                    router,
                    e_score_bias,
                    router_cfg.clone(),
                    experts,
                    shared,
                    Arc::clone(&moe_stats),
                    executor_choice,
                    device,
                )?)
            } else {
                // Dense FFN
                let gate = load_linear(
                    weights,
                    &format!("{prefix}.mlp.gate_proj.weight"),
                    device,
                    quantization,
                    serving_dtype,
                )?;
                let down = load_linear(
                    weights,
                    &format!("{prefix}.mlp.down_proj.weight"),
                    device,
                    quantization,
                    serving_dtype,
                )?;
                let up = load_linear(
                    weights,
                    &format!("{prefix}.mlp.up_proj.weight"),
                    device,
                    quantization,
                    serving_dtype,
                )?;
                DeepSeekMlp::Dense(SwiGluMlp::new(gate, down, up))
            };

            layers.push(MlaLayer {
                attn_norm,
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                kv_b_proj,
                attn_output,
                ffn_norm,
                mlp,
                rope: mla_rope.clone(),
                num_heads,
                qk_nope_head_dim,
                qk_rope_head_dim,
                kv_lora_rank,
                v_head_dim,
            });
        }

        tracing::info!(
            "DeepSeek model loaded: hidden={} heads={} kv_heads={} head_size={} layers={} vocab={} mla={} kv_lora_rank={} qk_nope={} qk_rope={} v_head={} n_routed={:?} n_shared={:?} router={:?}",
            model_config.hidden_size, model_config.num_heads, model_config.num_kv_heads,
            model_config.head_size, model_config.num_layers, model_config.vocab_size,
            ds_config.is_mla(), kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim,
            ds_config.n_routed_experts, ds_config.n_shared_experts,
            ds_config.router_config().ok(),
        );

        Ok(Self {
            embed_table,
            layers,
            norm,
            lm_head,
            config: model_config,
            moe_stats,
        })
    }

    /// MLA softmax scale (YaRN-adjusted) used by both attention paths.
    #[cfg(test)]
    pub(crate) fn mla_softmax_scale(&self) -> f32 {
        self.layers.first().map(|l| l.rope.softmax_scale).unwrap_or(0.0)
    }

    /// Clone sharing all weights and executor Arcs, with a fresh `MoeStats`
    /// (the server builds extra workers with `clone_model`; shared stats would
    /// let one worker consume another's non-finite token indices).
    fn clone_with_fresh_stats(&self) -> SafetensorsDeepSeekModel {
        let moe_stats = MoeStats::new();
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let mut l = l.clone();
                if let DeepSeekMlp::Moe(b) = &l.mlp {
                    l.mlp = DeepSeekMlp::Moe(b.with_stats(Arc::clone(&moe_stats)));
                }
                l
            })
            .collect();
        SafetensorsDeepSeekModel {
            embed_table: self.embed_table.clone(),
            layers,
            norm: self.norm.clone(),
            lm_head: self.lm_head.clone(),
            config: self.config.clone(),
            moe_stats,
        }
    }
}

impl ModelRunner for SafetensorsDeepSeekModel {
    fn supports_quantized_kv(&self) -> bool {
        false
    }

    fn graph_capture(&self) -> super::GraphCapture {
        super::GraphCapture::Unsupported(
            "MoE routing (one host sync per layer in the Grouped executor) and MLA SDPA (host-built mask) require host sync",
        )
    }

    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let all: Vec<usize> = (0..input_ids.dim(0)?).collect();
        self.forward_rows(input_ids, ctx, &all)
    }

    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: &[usize]) -> Result<Tensor> {
        // Residual stream runs in the projections' dtype (FP32 embeddings, DTYPE-04).
        let act_dtype = self.layers.first().and_then(|l| l.kv_a_proj.compute_dtype());
        let mut hidden_states = super::embed_tokens(&self.embed_table, input_ids, act_dtype, ctx.backend)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden_states = layer.forward(&hidden_states, ctx, layer_idx)?;
        }

        // Final norm + output projection: fused on CUDA, sequential on CPU/Metal.
        // Final norm + lm_head only for the rows that are sampled (per-row ops).
        let hidden_states = super::select_rows(&hidden_states, logits_rows)?;
        self.norm.forward_linear_fused(&hidden_states, &self.lm_head, ctx.backend)
    }

    fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let embeddings = self.embed_table.index_select(input_ids, 0)?;
        embeddings.mean(0)
    }

    fn embedding_table(&self) -> Option<&Tensor> {
        Some(&self.embed_table)
    }

    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(self.clone_with_fresh_stats())
    }

    fn take_moe_step_stats(&self) -> Option<MoeStepStats> {
        match self.moe_stats.take_step() {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("DeepSeek: reading MoE step stats failed: {e}");
                None
            }
        }
    }

    fn moe_executor_kinds(&self) -> Vec<ExecutorKind> {
        self.layers
            .iter()
            .filter_map(|l| match &l.mlp {
                DeepSeekMlp::Moe(b) => Some(b.executor_kind()),
                DeepSeekMlp::Dense(_) => None,
            })
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.config.num_layers
    }
    fn num_kv_heads(&self) -> usize {
        self.config.num_kv_heads
    }
    fn head_size(&self) -> usize {
        self.config.head_size
    }
    fn num_heads(&self) -> usize {
        self.config.num_heads
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

// ─── activate_marlin ─────────────────────────────────────────────────────

impl SafetensorsDeepSeekModel {
    /// Activate Marlin fused kernel for all GPTQ/AWQ layers.
    /// DeepSeek has MLA attention (optional q_a_proj, q_b_proj, kv_a_proj, kv_b_proj)
    /// and either Dense or MoE MLP. MoE has a router gate + Vec<SwiGluMlp> experts
    /// + optional shared_expert.
    /// Returns the number of layers whose qweight_marlin was populated.
    pub(crate) fn activate_marlin(&mut self, backend: &Arc<dyn KernelBackend>) -> Result<usize> {
        let mut marlin_count = 0;

        let mut process_linear = |linear: &mut MaybeQuantizedLinear| -> Result<()> {
            match linear {
                MaybeQuantizedLinear::Gptq(ref mut gptq) => {
                    gptq.backend = Some(Arc::clone(backend));
                    if gptq.reformat_for_marlin(backend.as_ref())? {
                        marlin_count += 1;
                    }
                }
                MaybeQuantizedLinear::Awq(ref mut awq) => {
                    awq.inner_mut().backend = Some(Arc::clone(backend));
                    if awq.inner_mut().reformat_for_marlin(backend.as_ref())? {
                        marlin_count += 1;
                    }
                }
                _ => {}
            }
            Ok(())
        };

        for layer in &mut self.layers {
            // MLA Q path — q_a_proj is Option<MaybeQuantizedLinear>
            if let Some(ref mut q_a) = layer.q_a_proj {
                process_linear(q_a)?;
            }
            process_linear(&mut layer.q_b_proj)?;
            // MLA KV path
            process_linear(&mut layer.kv_a_proj)?;
            process_linear(&mut layer.kv_b_proj)?;
            // Output projection
            process_linear(&mut layer.attn_output)?;
            // MLP: Dense or MoE
            match &mut layer.mlp {
                DeepSeekMlp::Dense(mlp) => {
                    process_linear(&mut mlp.gate)?;
                    process_linear(&mut mlp.down)?;
                    process_linear(&mut mlp.up)?;
                }
                DeepSeekMlp::Moe(moe) => {
                    process_linear(moe.router_mut())?;
                    // Per-expert MLPs (Grouped/PerToken executors). Runs at load,
                    // before any clone, so the block is the executor's sole owner.
                    // Stacked executors (12-03/12-07) return None and manage
                    // their own layout.
                    let kind = moe.executor_kind();
                    if let Some(experts) = moe.experts_mut() {
                        for expert in experts {
                            process_linear(&mut expert.gate)?;
                            process_linear(&mut expert.down)?;
                            process_linear(&mut expert.up)?;
                        }
                    } else if matches!(kind, ExecutorKind::Grouped | ExecutorKind::PerToken) {
                        tracing::warn!(
                            "activate_marlin: MoE executor is shared (model already cloned?); routed experts keep the naive GPTQ path"
                        );
                    }
                    if let Some(shared) = moe.shared_mut() {
                        process_linear(&mut shared.mlp.gate)?;
                        process_linear(&mut shared.mlp.down)?;
                        process_linear(&mut shared.mlp.up)?;
                        if let Some(g) = shared.gate.as_mut() {
                            process_linear(g)?;
                        }
                    }
                }
            }
        }

        // lm_head (same pattern as Llama)
        let lm = &mut self.lm_head;
        match lm {
            MaybeQuantizedLinear::Gptq(ref mut gptq) => {
                gptq.backend = Some(Arc::clone(backend));
                if gptq.reformat_for_marlin(backend.as_ref())? {
                    marlin_count += 1;
                }
            }
            MaybeQuantizedLinear::Awq(ref mut awq) => {
                awq.inner_mut().backend = Some(Arc::clone(backend));
                if awq.inner_mut().reformat_for_marlin(backend.as_ref())? {
                    marlin_count += 1;
                }
            }
            _ => {}
        }

        Ok(marlin_count)
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deepseek_v2_config_parse() {
        let json = r#"{
            "architectures": ["DeepseekV2ForCausalLM"],
            "hidden_size": 5120,
            "intermediate_size": 12288,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "num_hidden_layers": 60,
            "vocab_size": 102400,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 4096,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 160,
            "n_shared_experts": 2,
            "num_experts_per_tok": 6,
            "first_k_dense_replace": 1,
            "model_type": "deepseek_v2"
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.hidden_size, 5120);
        assert_eq!(config.num_attention_heads, 128);
        assert_eq!(config.num_kv_heads(), 128);
        // head_size = qk_nope_head_dim + qk_rope_head_dim
        assert_eq!(config.head_size(), 192);
        assert_eq!(config.rope_dim(), 64);
        assert_eq!(config.max_seq_len(), 4096);
        assert!(config.is_mla());
        assert_eq!(config.kv_lora_rank, Some(512));
        assert_eq!(config.q_lora_rank, Some(1536));
        assert_eq!(config.value_head_dim(), 128);
        // Layer 0 is dense (first_k_dense_replace = 1)
        assert!(!config.is_moe_layer(0));
        assert!(config.is_moe_layer(1));
        assert!(config.is_moe_layer(59));
    }

    #[test]
    fn test_deepseek_v3_config_parse() {
        let json = r#"{
            "architectures": ["DeepseekV3ForCausalLM"],
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "num_attention_heads": 128,
            "num_hidden_layers": 61,
            "vocab_size": 129280,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 4096,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 3,
            "model_type": "deepseek_v3"
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.hidden_size, 7168);
        assert_eq!(config.num_hidden_layers, 61);
        assert_eq!(config.head_size(), 192);
        assert!(config.is_mla());
        assert_eq!(config.n_routed_experts, Some(256));
        assert_eq!(config.num_experts_per_tok, Some(8));
        // Layers 0-2 are dense
        assert!(!config.is_moe_layer(0));
        assert!(!config.is_moe_layer(2));
        assert!(config.is_moe_layer(3));
    }

    #[test]
    fn test_deepseek_v2_lite_config() {
        // DeepSeek-V2-Lite uses smaller dimensions
        let json = r#"{
            "architectures": ["DeepseekV2ForCausalLM"],
            "hidden_size": 2048,
            "intermediate_size": 10944,
            "num_attention_heads": 16,
            "num_hidden_layers": 27,
            "vocab_size": 102400,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 4096,
            "q_lora_rank": 0,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 64,
            "n_shared_experts": 2,
            "num_experts_per_tok": 6,
            "first_k_dense_replace": 1,
            "model_type": "deepseek_v2"
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.hidden_size, 2048);
        // q_lora_rank=0 means MLA is still used (kv_lora_rank > 0) but Q is direct
        assert!(config.is_mla());
        assert_eq!(config.q_lora_rank, Some(0));
        assert_eq!(config.kv_lora_rank, Some(512));
    }

    #[test]
    fn test_deepseek_config_defaults() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        // Without MLA config, falls back to standard MHA behavior
        assert!(!config.is_mla());
        assert_eq!(config.head_size(), 128); // 4096 / 32
        assert_eq!(config.rope_dim(), 128);
        assert_eq!(config.num_kv_heads(), 32);
        assert!(!config.is_moe_layer(0));
    }

    #[test]
    fn test_deepseek_config_moe_layer_boundary() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "n_routed_experts": 64,
            "first_k_dense_replace": 5
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        // Layers 0-4 are dense, 5+ are MoE
        assert!(!config.is_moe_layer(0));
        assert!(!config.is_moe_layer(4));
        assert!(config.is_moe_layer(5));
        assert!(config.is_moe_layer(31));
    }

    #[test]
    fn test_deepseek_config_no_moe() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "first_k_dense_replace": 0
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        // No routed experts means no MoE layers
        assert!(!config.is_moe_layer(0));
        assert!(!config.is_moe_layer(31));
    }

    #[test]
    fn test_deepseek_head_size_standard() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.head_size(), 128); // 4096/32, no MLA
    }

    #[test]
    fn test_deepseek_head_size_mla() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "qk_nope_head_dim": 96,
            "qk_rope_head_dim": 32
        }"#;
        let config: DeepSeekConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.head_size(), 128); // 96 + 32
        assert_eq!(config.rope_dim(), 32);
    }

    #[test]
    fn test_deepseek_fused_linear_matches_unfused() {
        // Verify that forward_linear_fused produces the same output as
        // separate rmsnorm + linear.forward within tolerance.
        let dev = &candle_core::Device::Cpu;
        let hidden_size = 64;
        let out_features = 32;

        let weight = candle_core::Tensor::randn(0f32, 1.0, hidden_size, dev).unwrap();
        let norm = RmsNorm {
            weight,
            eps: 1e-5,
        };

        let x = candle_core::Tensor::randn(0f32, 1.0, (4, hidden_size), dev).unwrap();

        // Create a dense MaybeQuantizedLinear
        let linear_weight =
            candle_core::Tensor::randn(0f32, 1.0, (out_features, hidden_size), dev).unwrap();
        let qmm = candle_core::quantized::QMatMul::Tensor(linear_weight);
        let linear = MaybeQuantizedLinear::QMatMul(qmm);

        let backend = crate::serving::kernels::cpu_backend::CpuBackend::new();

        // Fused path
        let fused = norm.forward_linear_fused(&x, &linear, &backend).unwrap();

        // Unfused reference
        let normed = norm.forward(&x).unwrap();
        let unfused = linear.forward(&normed).unwrap();

        let diff = (&fused - &unfused).unwrap().abs().unwrap();
        let max_diff: f32 = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(
            max_diff < 1e-3,
            "fused vs unfused max_diff={max_diff}"
        );
        assert_eq!(fused.dims(), &[4, out_features]);
    }

    // ─── activate_marlin tests ────────────────────────────────────────────

    /// Minimal mock backend that reports name() == "cuda" so reformat_for_marlin
    /// gets past its name check.
    struct MockCudaBackend;

    impl crate::serving::kernels::backend::KernelBackend for MockCudaBackend {
        fn name(&self) -> &'static str {
            "cuda"
        }

        fn paged_attention(
            &self, _: &candle_core::Tensor, _: &candle_core::Tensor, _: &candle_core::Tensor,
            _: &candle_core::Tensor, _: &candle_core::Tensor, _: &candle_core::Tensor,
            _: &crate::serving::kernels::backend::PagedAttentionConfig,
        ) -> candle_core::Result<()> {
            Ok(())
        }

        fn reshape_and_cache(
            &self, _: &candle_core::Tensor, _: &candle_core::Tensor,
            _: &candle_core::Tensor, _: &candle_core::Tensor, _: &candle_core::Tensor,
        ) -> candle_core::Result<()> {
            Ok(())
        }

        fn copy_blocks(
            &self, _: &candle_core::Tensor, _: &candle_core::Tensor,
            _: &candle_core::Tensor, _: usize,
        ) -> candle_core::Result<()> {
            Ok(())
        }

        fn allocate_kv_caches(
            &self, _: usize, _: usize, _: usize, _: usize,
            _: candle_core::DType, _: &candle_core::Device,
        ) -> candle_core::Result<(Vec<candle_core::Tensor>, Vec<candle_core::Tensor>)> {
            Ok((vec![], vec![]))
        }
    }

    /// Build an aligned GPTQ MaybeQuantizedLinear (N=128 multiple of 64, K=256 multiple of 128).
    fn make_gptq(out: usize, in_: usize) -> MaybeQuantizedLinear {
        let w = candle_core::Tensor::randn(0f32, 0.1, (out, in_), &candle_core::Device::Cpu).unwrap();
        MaybeQuantizedLinear::Gptq(
            crate::serving::quantization::GptqLinear::from_float(&w, None, 128).unwrap()
        )
    }

    /// Build a dense (non-quantized) MaybeQuantizedLinear.
    fn make_dense(out: usize, in_: usize) -> MaybeQuantizedLinear {
        let w = candle_core::Tensor::randn(0f32, 0.1, (out, in_), &candle_core::Device::Cpu).unwrap();
        MaybeQuantizedLinear::QMatMul(candle_core::quantized::QMatMul::Tensor(w))
    }

    fn make_rms_norm(size: usize) -> RmsNorm {
        let dev = &candle_core::Device::Cpu;
        let w = candle_core::Tensor::ones(size, candle_core::DType::F32, dev).unwrap();
        RmsNorm { weight: w, eps: 1e-5 }
    }

    fn make_rope() -> MlaRope {
        let dev = &candle_core::Device::Cpu;
        let cos = candle_core::Tensor::zeros((64, 16), candle_core::DType::F32, dev).unwrap();
        let sin = candle_core::Tensor::zeros((64, 16), candle_core::DType::F32, dev).unwrap();
        MlaRope { cos, sin, style: RopeStyle::Interleaved, softmax_scale: 0.125 }
    }

    /// Build a minimal SafetensorsDeepSeekModel with Dense MLP and no q_a_proj.
    fn make_test_deepseek_model_dense_gptq() -> SafetensorsDeepSeekModel {
        let dev = &candle_core::Device::Cpu;

        let layer = MlaLayer {
            attn_norm: make_rms_norm(256),
            q_a_proj: None,
            q_a_norm: None,
            q_b_proj: make_gptq(128, 256),
            kv_a_proj: make_gptq(128, 256),
            kv_a_norm: make_rms_norm(128),
            kv_b_proj: make_gptq(128, 256),
            attn_output: make_gptq(128, 256),
            ffn_norm: make_rms_norm(256),
            mlp: DeepSeekMlp::Dense(SwiGluMlp::new(
                make_gptq(128, 256),
                make_gptq(256, 128),
                make_gptq(128, 256),
            )),
            rope: make_rope(),
            num_heads: 4,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            kv_lora_rank: 64,
            v_head_dim: 64,
        };

        let embed_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head = MaybeQuantizedLinear::QMatMul(candle_core::quantized::QMatMul::Tensor(lm_head_w));

        SafetensorsDeepSeekModel {
            embed_table: embed_w,
            layers: vec![layer],
            norm: make_rms_norm(256),
            lm_head,
            config: ModelConfig {
                hidden_size: 256,
                intermediate_size: 128,
                num_heads: 4,
                num_kv_heads: 4,
                num_layers: 1,
                head_size: 64,
                vocab_size: 100,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                rope_dim: 32,
                max_seq_len: 64,
            },
            moe_stats: MoeStats::new(),
        }
    }

    /// Build a model with q_a_proj present.
    fn make_test_deepseek_model_with_q_a() -> SafetensorsDeepSeekModel {
        let dev = &candle_core::Device::Cpu;

        let layer = MlaLayer {
            attn_norm: make_rms_norm(256),
            q_a_proj: Some(make_gptq(128, 256)),
            q_a_norm: Some(make_rms_norm(128)),
            q_b_proj: make_gptq(128, 256),
            kv_a_proj: make_gptq(128, 256),
            kv_a_norm: make_rms_norm(128),
            kv_b_proj: make_gptq(128, 256),
            attn_output: make_gptq(128, 256),
            ffn_norm: make_rms_norm(256),
            mlp: DeepSeekMlp::Dense(SwiGluMlp::new(
                make_gptq(128, 256),
                make_gptq(256, 128),
                make_gptq(128, 256),
            )),
            rope: make_rope(),
            num_heads: 4,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            kv_lora_rank: 64,
            v_head_dim: 64,
        };

        let embed_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head = MaybeQuantizedLinear::QMatMul(candle_core::quantized::QMatMul::Tensor(lm_head_w));

        SafetensorsDeepSeekModel {
            embed_table: embed_w,
            layers: vec![layer],
            norm: make_rms_norm(256),
            lm_head,
            config: ModelConfig {
                hidden_size: 256,
                intermediate_size: 128,
                num_heads: 4,
                num_kv_heads: 4,
                num_layers: 1,
                head_size: 64,
                vocab_size: 100,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                rope_dim: 32,
                max_seq_len: 64,
            },
            moe_stats: MoeStats::new(),
        }
    }

    const MOE_TEST_EXPERTS: usize = 64;

    /// Router (GPTQ, Marlin-aligned 64x256), 64 GPTQ experts and a shared expert.
    fn make_moe_parts() -> (MaybeQuantizedLinear, Vec<SwiGluMlp>, SharedExpert) {
        let experts = (0..MOE_TEST_EXPERTS)
            .map(|_| SwiGluMlp::new(make_gptq(128, 256), make_gptq(256, 128), make_gptq(128, 256)))
            .collect();
        let shared = SharedExpert {
            mlp: SwiGluMlp::new(make_gptq(128, 256), make_gptq(256, 128), make_gptq(128, 256)),
            gate: None,
        };
        (make_gptq(MOE_TEST_EXPERTS, 256), experts, shared)
    }

    fn make_moe_block(
        parts: &(MaybeQuantizedLinear, Vec<SwiGluMlp>, SharedExpert),
        choice: ExecutorChoice,
    ) -> MoeBlock {
        let (router, experts, shared) = parts;
        MoeBlock::new(
            1,
            router.clone(),
            None,
            RouterConfig::softmax_greedy(MOE_TEST_EXPERTS, 2, false),
            moe::ExpertWeights::Quantized(experts.clone()),
            Some(shared.clone()),
            MoeStats::new(),
            choice,
            &candle_core::Device::Cpu,
        )
        .unwrap()
    }

    /// Build a model with MoE MLP (64 routed GPTQ experts + 1 shared).
    fn make_test_deepseek_model_moe() -> SafetensorsDeepSeekModel {
        make_test_deepseek_model_moe_from(&make_moe_parts())
    }

    fn make_test_deepseek_model_moe_from(
        parts: &(MaybeQuantizedLinear, Vec<SwiGluMlp>, SharedExpert),
    ) -> SafetensorsDeepSeekModel {
        let dev = &candle_core::Device::Cpu;
        let moe = make_moe_block(parts, ExecutorChoice::Auto);

        let layer = MlaLayer {
            attn_norm: make_rms_norm(256),
            q_a_proj: None,
            q_a_norm: None,
            q_b_proj: make_gptq(128, 256),
            kv_a_proj: make_gptq(128, 256),
            kv_a_norm: make_rms_norm(128),
            kv_b_proj: make_gptq(128, 256),
            attn_output: make_gptq(128, 256),
            ffn_norm: make_rms_norm(256),
            mlp: DeepSeekMlp::Moe(moe),
            rope: make_rope(),
            num_heads: 4,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            kv_lora_rank: 64,
            v_head_dim: 64,
        };

        let embed_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head = MaybeQuantizedLinear::QMatMul(candle_core::quantized::QMatMul::Tensor(lm_head_w));

        SafetensorsDeepSeekModel {
            embed_table: embed_w,
            layers: vec![layer],
            norm: make_rms_norm(256),
            lm_head,
            config: ModelConfig {
                hidden_size: 256,
                intermediate_size: 128,
                num_heads: 4,
                num_kv_heads: 4,
                num_layers: 1,
                head_size: 64,
                vocab_size: 100,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                rope_dim: 32,
                max_seq_len: 64,
            },
            moe_stats: MoeStats::new(),
        }
    }

    /// Build a model with all-Dense (non-quantized) layers.
    fn make_test_deepseek_model_all_dense() -> SafetensorsDeepSeekModel {
        let dev = &candle_core::Device::Cpu;

        let layer = MlaLayer {
            attn_norm: make_rms_norm(256),
            q_a_proj: None,
            q_a_norm: None,
            q_b_proj: make_dense(128, 256),
            kv_a_proj: make_dense(128, 256),
            kv_a_norm: make_rms_norm(128),
            kv_b_proj: make_dense(128, 256),
            attn_output: make_dense(128, 256),
            ffn_norm: make_rms_norm(256),
            mlp: DeepSeekMlp::Dense(SwiGluMlp::new(
                make_dense(128, 256),
                make_dense(256, 128),
                make_dense(128, 256),
            )),
            rope: make_rope(),
            num_heads: 4,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            kv_lora_rank: 64,
            v_head_dim: 64,
        };

        let embed_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head_w = candle_core::Tensor::zeros((100, 256), candle_core::DType::F32, dev).unwrap();
        let lm_head = MaybeQuantizedLinear::QMatMul(candle_core::quantized::QMatMul::Tensor(lm_head_w));

        SafetensorsDeepSeekModel {
            embed_table: embed_w,
            layers: vec![layer],
            norm: make_rms_norm(256),
            lm_head,
            config: ModelConfig {
                hidden_size: 256,
                intermediate_size: 128,
                num_heads: 4,
                num_kv_heads: 4,
                num_layers: 1,
                head_size: 64,
                vocab_size: 100,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                rope_dim: 32,
                max_seq_len: 64,
            },
            moe_stats: MoeStats::new(),
        }
    }

    #[test]
    fn test_deepseek_activate_marlin_cuda_dense_mlp() {
        // q_a_proj=None, Dense MLP, 4 MLA + 3 mlp = 7 GPTQ linears
        let mut model = make_test_deepseek_model_dense_gptq();
        let backend: std::sync::Arc<dyn crate::serving::kernels::backend::KernelBackend> =
            std::sync::Arc::new(MockCudaBackend);
        let count = model.activate_marlin(&backend).unwrap();
        // q_b_proj + kv_a_proj + kv_b_proj + attn_output + gate + down + up = 7
        assert_eq!(count, 7, "expected 7 GPTQ layers reformatted (dense MLP, no q_a_proj), got {count}");
        // Verify q_b_proj is reformatted
        if let MaybeQuantizedLinear::Gptq(ref gptq) = model.layers[0].q_b_proj {
            assert!(gptq.qweight_marlin.is_some(), "q_b_proj should be reformatted");
        }
    }

    #[test]
    fn test_deepseek_activate_marlin_cuda_dense_with_q_a() {
        // q_a_proj=Some, Dense MLP, 5 MLA + 3 mlp = 8 GPTQ linears
        let mut model = make_test_deepseek_model_with_q_a();
        let backend: std::sync::Arc<dyn crate::serving::kernels::backend::KernelBackend> =
            std::sync::Arc::new(MockCudaBackend);
        let count = model.activate_marlin(&backend).unwrap();
        // q_a_proj + q_b_proj + kv_a_proj + kv_b_proj + attn_output + gate + down + up = 8
        assert_eq!(count, 8, "expected 8 GPTQ layers reformatted (dense MLP + q_a_proj), got {count}");
        if let Some(MaybeQuantizedLinear::Gptq(ref gptq)) = model.layers[0].q_a_proj {
            assert!(gptq.qweight_marlin.is_some(), "q_a_proj should be reformatted");
        } else {
            panic!("q_a_proj should be Some(Gptq)");
        }
    }

    #[test]
    fn test_deepseek_activate_marlin_cuda_moe() {
        // No q_a_proj, MoE MLP: 4 attn + 1 router + 64*3 experts + 3 shared = 200 GPTQ linears
        let mut model = make_test_deepseek_model_moe();
        let backend: std::sync::Arc<dyn crate::serving::kernels::backend::KernelBackend> =
            std::sync::Arc::new(MockCudaBackend);
        let count = model.activate_marlin(&backend).unwrap();
        // q_b_proj + kv_a_proj + kv_b_proj + attn_output = 4 attn
        // router(1) + 64 experts * 3 = 192 + shared 3 = 196 mlp
        // Note: router has out=64, K=256 (Marlin-aligned), so it reformats.
        let expected = 4 + 1 + MOE_TEST_EXPERTS * 3 + 3;
        assert_eq!(count, expected, "expected {expected} GPTQ layers reformatted, got {count}");
    }

    /// Routed experts owned by a stacked executor (IndexedW4A16 on a real CUDA
    /// device) are skipped: only attention, router and shared expert count.
    #[cfg(feature = "cuda")]
    #[test]
    fn deepseek_activate_marlin_skips_executor_experts() {
        let Ok(dev) = candle_core::Device::new_cuda_with_stream(0) else {
            eprintln!("no CUDA device; skipping");
            return;
        };
        let parts = make_moe_parts();
        let mut model = make_test_deepseek_model_moe_from(&parts);
        let exec = super::super::moe_w4a16::try_build(
            &moe::ExpertWeights::Quantized(parts.1.clone()),
            &RouterConfig::softmax_greedy(MOE_TEST_EXPERTS, 2, false),
            &dev,
        )
        .expect("GPTQ experts are w4a16-eligible");
        let DeepSeekMlp::Moe(moe) = &mut model.layers[0].mlp else { panic!("MoE layer expected") };
        moe.replace_executor(exec);
        assert_eq!(moe.executor_kind(), ExecutorKind::IndexedW4A16);
        let backend: std::sync::Arc<dyn crate::serving::kernels::backend::KernelBackend> =
            std::sync::Arc::new(MockCudaBackend);
        let count = model.activate_marlin(&backend).unwrap();
        assert_eq!(count, 4 + 1 + 3, "4 attention + router + 3 shared; routed experts excluded");
    }

    #[test]
    fn test_deepseek_activate_marlin_cpu_skips() {
        let mut model = make_test_deepseek_model_dense_gptq();
        let backend: std::sync::Arc<dyn crate::serving::kernels::backend::KernelBackend> =
            std::sync::Arc::new(crate::serving::kernels::cpu_backend::CpuBackend::new());
        let count = model.activate_marlin(&backend).unwrap();
        assert_eq!(count, 0, "CPU backend should skip Marlin reformatting");
        // Backend field IS set on GPTQ layers even when reformat skips
        if let MaybeQuantizedLinear::Gptq(ref gptq) = model.layers[0].q_b_proj {
            assert!(gptq.backend.is_some(), "backend should be set even when reformat skips");
            assert!(gptq.qweight_marlin.is_none(), "qweight_marlin should remain None on CPU");
        }
    }

    #[test]
    fn test_deepseek_activate_marlin_dense_noop() {
        let mut model = make_test_deepseek_model_all_dense();
        let backend: std::sync::Arc<dyn crate::serving::kernels::backend::KernelBackend> =
            std::sync::Arc::new(MockCudaBackend);
        let count = model.activate_marlin(&backend).unwrap();
        assert_eq!(count, 0, "Dense (non-GPTQ) layers should not be counted");
    }

    // ─── Routing config (MOE-02) ──────────────────────────────────────────

    fn routing_json(extra: &str) -> DeepSeekConfig {
        let json = format!(
            r#"{{
            "hidden_size": 2048, "intermediate_size": 10944, "num_attention_heads": 16,
            "num_hidden_layers": 27, "vocab_size": 102400,
            "n_routed_experts": 64, "n_shared_experts": 2, "num_experts_per_tok": 6,
            "first_k_dense_replace": 1, "moe_intermediate_size": 1408{extra}
        }}"#
        );
        serde_json::from_str(&json).unwrap()
    }

    #[test]
    fn test_deepseek_v2_lite_routing_cfg() {
        let c = routing_json(
            r#", "model_type": "deepseek_v2", "norm_topk_prob": false,
               "routed_scaling_factor": 1.0, "topk_method": "greedy""#,
        );
        let r = c.router_config().unwrap();
        assert_eq!(r.scoring, Scoring::Softmax);
        assert_eq!(r.topk_method, TopkMethod::Greedy);
        assert!(!r.norm_topk_prob);
        assert_eq!(r.routed_scaling_factor, 1.0);
        assert_eq!((r.num_experts, r.top_k), (64, 6));
        assert_eq!(c.moe_intermediate_size, Some(1408));
        assert_eq!(c.moe_layer_freq, 1);
    }

    #[test]
    fn test_deepseek_v2_ignores_norm_topk_prob() {
        let c = routing_json(
            r#", "model_type": "deepseek_v2", "norm_topk_prob": true,
               "routed_scaling_factor": 16.0, "topk_method": "group_limited_greedy",
               "n_group": 8, "topk_group": 3"#,
        );
        let r = c.router_config().unwrap();
        assert!(!r.norm_topk_prob, "HF native V2 never renormalizes");
        assert_eq!(r.routed_scaling_factor, 16.0);
        assert_eq!(r.topk_method, TopkMethod::GroupLimitedGreedy);
        assert_eq!((r.n_group, r.topk_group), (8, 3));
    }

    #[test]
    fn test_deepseek_v3_routing_cfg() {
        let c = routing_json(
            r#", "model_type": "deepseek_v3", "scoring_func": "sigmoid",
               "topk_method": "noaux_tc", "n_group": 8, "topk_group": 4,
               "norm_topk_prob": true, "routed_scaling_factor": 2.5"#,
        );
        let r = c.router_config().unwrap();
        assert_eq!(
            r,
            RouterConfig {
                num_experts: 64,
                top_k: 6,
                scoring: Scoring::Sigmoid,
                topk_method: TopkMethod::NoauxTc,
                n_group: 8,
                topk_group: 4,
                norm_topk_prob: true,
                routed_scaling_factor: 2.5,
            }
        );
    }

    #[test]
    fn test_deepseek_unknown_topk_method_errors() {
        let c = routing_json(r#", "model_type": "deepseek_v2", "topk_method": "magic""#);
        assert!(c.router_config().is_err());
    }

    #[test]
    fn test_deepseek_moe_layer_freq() {
        let c = routing_json(r#", "moe_layer_freq": 2"#);
        assert!(!c.is_moe_layer(0));
        assert!(!c.is_moe_layer(1));
        assert!(c.is_moe_layer(2));
        assert!(!c.is_moe_layer(3));
    }

    #[test]
    fn test_deepseek_moe_matches_reference() {
        let parts = make_moe_parts();
        let model = make_test_deepseek_model_moe_from(&parts);
        let DeepSeekMlp::Moe(grouped) = &model.layers[0].mlp else { panic!("expected MoE") };
        assert_eq!(grouped.executor_kind(), ExecutorKind::Grouped);
        let per_token = make_moe_block(&parts, ExecutorChoice::Force(ExecutorKind::PerToken));
        let x = candle_core::Tensor::randn(0f32, 1.0, (5, 256), &candle_core::Device::Cpu).unwrap();
        let (a, b) = moe::with_cpu_ctx(|ctx| {
            (grouped.forward(&x, ctx).unwrap(), per_token.forward(&x, ctx).unwrap())
        });
        let d: f32 = (&a - &b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(d <= 1e-4, "Grouped vs PerToken max_abs={d}");
        assert_eq!(per_token.stats().calls(ExecutorKind::PerToken), 1);
    }

    fn load_tiny_moe_concrete() -> (tempfile::TempDir, SafetensorsDeepSeekModel) {
        let d = tempfile::tempdir().unwrap();
        crate::serving::testing::tiny_moe::write_tiny_moe(d.path()).unwrap();
        let cfg: DeepSeekConfig =
            serde_json::from_str(&std::fs::read_to_string(d.path().join("config.json")).unwrap()).unwrap();
        let weights: HashMap<String, Tensor> =
            candle_core::safetensors::load(d.path().join("model.safetensors"), &Device::Cpu).unwrap();
        let m = SafetensorsDeepSeekModel::from_safetensors(
            &cfg,
            &weights,
            &Device::Cpu,
            QuantizationMethod::None,
            candle_core::DType::F32,
        )
        .unwrap();
        (d, m)
    }

    #[test]
    fn test_tiny_moe_executor_kinds_cpu() {
        let (_d, m) = load_tiny_moe_concrete();
        let n_moe = (0..crate::serving::testing::tiny_moe::NUM_LAYERS)
            .filter(|&i| i >= 1)
            .count();
        assert_eq!(m.moe_executor_kinds(), vec![ExecutorKind::Grouped; n_moe]);
    }

    #[test]
    fn clone_model_has_independent_stats() {
        let (_d, m) = load_tiny_moe_concrete();
        let clone = m.clone_with_fresh_stats();
        let (DeepSeekMlp::Moe(a), DeepSeekMlp::Moe(b)) = (&m.layers[1].mlp, &clone.layers[1].mlp) else {
            panic!("layer 1 must be MoE");
        };
        assert!(std::ptr::eq(
            Arc::as_ptr(a.executor()) as *const (),
            Arc::as_ptr(b.executor()) as *const ()
        ));
        assert!(!Arc::ptr_eq(a.stats(), b.stats()));
        let x = Tensor::randn(0f32, 1.0, (3, crate::serving::testing::tiny_moe::HIDDEN), &Device::Cpu).unwrap();
        moe::with_cpu_ctx(|ctx| a.forward(&x, ctx).unwrap());
        assert!(clone.take_moe_step_stats().is_none());
        let boxed = m.clone_model();
        assert!(boxed.take_moe_step_stats().is_none());
        let s = m.take_moe_step_stats().expect("original saw a MoE layer");
        assert_eq!(s.moe_layers, 1);
        assert_eq!(s.executor_calls, vec![(ExecutorKind::Grouped, 1)]);
    }

    // ─── 12-05: YaRN, MLA softmax scale, paged MLA vs HF goldens ─────────

    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
    use crate::serving::testing::golden::{
        assert_logits_close, check_fixture_hash, golden_fixtures, load_golden, Golden,
    };

    /// Straight transcription of HF `_compute_yarn_parameters` (5.27.1),
    /// kept independent from `YarnParams::inv_freq`.
    #[allow(clippy::too_many_arguments)]
    fn hf_yarn_inv_freq_ref(
        dim: usize,
        base: f64,
        factor: f64,
        original_max: f64,
        beta_fast: f64,
        beta_slow: f64,
    ) -> Vec<f64> {
        fn find_correction_dim(num_rotations: f64, dim: f64, base: f64, max_pos: f64) -> f64 {
            (dim * (max_pos / (num_rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
        }
        let d = dim as f64;
        let low = find_correction_dim(beta_fast, d, base, original_max).floor().max(0.0);
        let high = find_correction_dim(beta_slow, d, base, original_max).ceil().min(d - 1.0);
        let high = if low == high { high + 0.001 } else { high };
        let mut out = Vec::new();
        for (j, i) in (0..dim).step_by(2).enumerate() {
            let pos_freqs = base.powf(i as f64 / d);
            let inv_freq_extrapolation = 1.0 / pos_freqs;
            let inv_freq_interpolation = 1.0 / (factor * pos_freqs);
            let ramp = ((j as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let inv_freq_extrapolation_factor = 1.0 - ramp;
            out.push(
                inv_freq_interpolation * (1.0 - inv_freq_extrapolation_factor)
                    + inv_freq_extrapolation * inv_freq_extrapolation_factor,
            );
        }
        out
    }

    fn yarn_json(extra: &str) -> serde_json::Value {
        serde_json::from_str(&format!(
            r#"{{"type": "yarn", "factor": 40, "original_max_position_embeddings": 4096,
                "beta_fast": 32, "beta_slow": 1{extra}}}"#
        ))
        .unwrap()
    }

    #[test]
    fn yarn_mscale_values() {
        let m = yarn_get_mscale(40.0, 0.707);
        assert!((m - 1.2608).abs() < 1e-3, "mscale(40, 0.707) = {m}");
        assert!((m * m - 1.5896).abs() < 2e-3, "mscale^2 = {}", m * m);
        assert_eq!(yarn_get_mscale(1.0, 0.707), 1.0);
        assert_eq!(yarn_get_mscale(0.5, 1.0), 1.0);

        // V2-Lite style: mscale == mscale_all_dim -> rope factor 1, softmax *= m^2.
        let y = YarnParams::from_rope_scaling(
            &yarn_json(r#", "mscale": 0.707, "mscale_all_dim": 0.707"#),
            163840,
        )
        .unwrap()
        .unwrap();
        assert!((y.attention_factor() - 1.0).abs() < 1e-12);
        assert!((y.softmax_scale_factor() - m * m).abs() < 1e-12);

        // No mscale_all_dim: softmax untouched, cos/sin *= mscale(factor, 1).
        let y = YarnParams::from_rope_scaling(&yarn_json(""), 163840).unwrap().unwrap();
        assert_eq!(y.softmax_scale_factor(), 1.0);
        assert!((y.attention_factor() - yarn_get_mscale(40.0, 1.0)).abs() < 1e-12);

        // Explicit attention_factor wins.
        let y = YarnParams::from_rope_scaling(&yarn_json(r#", "attention_factor": 0.5"#), 163840)
            .unwrap()
            .unwrap();
        assert_eq!(y.attention_factor(), 0.5);
    }

    #[test]
    fn yarn_inv_freq_matches_reference() {
        let y = YarnParams::from_rope_scaling(&yarn_json(""), 163840).unwrap().unwrap();
        let got = y.inv_freq(64, 10000.0);
        let want = hf_yarn_inv_freq_ref(64, 10000.0, 40.0, 4096.0, 32.0, 1.0);
        assert_eq!(got.len(), 32);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(((*g as f64) - w).abs() <= 1e-6 * w.abs().max(1e-9), "inv_freq[{i}] {g} vs {w}");
        }
        let plain: Vec<f64> = (0..32).map(|i| 1.0 / 10000f64.powf(2.0 * i as f64 / 64.0)).collect();
        // High-frequency dims (below the beta_fast correction dim, 10 here) are unchanged.
        for i in 0..10 {
            assert!(((got[i] as f64) - plain[i]).abs() <= 1e-6 * plain[i], "dim {i} not extrapolated");
        }
        // Low-frequency dims (from the beta_slow correction dim, 23) are divided by factor.
        for i in 23..32 {
            assert!(((got[i] as f64) - plain[i] / 40.0).abs() <= 1e-6 * plain[i], "dim {i} not interpolated");
        }
        // The ramp in between is strictly between the two.
        for i in 11..23 {
            let g = got[i] as f64;
            assert!(g < plain[i] && g > plain[i] / 40.0, "dim {i} not blended");
        }
    }

    #[test]
    fn yarn_rope_scaling_parse() {
        // rope_type spelling is accepted as well as type.
        let v: serde_json::Value = serde_json::from_str(
            r#"{"rope_type": "yarn", "factor": 8, "original_max_position_embeddings": 128}"#,
        )
        .unwrap();
        let y = YarnParams::from_rope_scaling(&v, 1024).unwrap().unwrap();
        assert_eq!((y.factor, y.original_max_position_embeddings), (8.0, 128));
        assert_eq!((y.beta_fast, y.beta_slow, y.truncate), (32.0, 1.0, true));
        // factor absent: max_pos / original (HF fallback).
        let v: serde_json::Value =
            serde_json::from_str(r#"{"type": "yarn", "original_max_position_embeddings": 128}"#).unwrap();
        assert_eq!(YarnParams::from_rope_scaling(&v, 1024).unwrap().unwrap().factor, 8.0);
        // Null and "default" are no scaling.
        assert!(YarnParams::from_rope_scaling(&serde_json::Value::Null, 1024).unwrap().is_none());
        let v: serde_json::Value = serde_json::from_str(r#"{"rope_type": "default"}"#).unwrap();
        assert!(YarnParams::from_rope_scaling(&v, 1024).unwrap().is_none());
        // Any other type is a load error, not ignored.
        for bad in [r#"{"type": "linear", "factor": 2}"#, r#"{"factor": 2}"#, r#""yarn""#] {
            let v: serde_json::Value = serde_json::from_str(bad).unwrap();
            assert!(YarnParams::from_rope_scaling(&v, 1024).is_err(), "{bad} must be rejected");
        }
        // And it propagates through the config at load.
        let mut cfg = routing_json("");
        cfg.rope_scaling = Some(serde_json::json!({"type": "dynamic", "factor": 2.0}));
        let err = MlaRope::from_config(&cfg, &Device::Cpu).err().expect("dynamic must fail");
        assert!(err.to_string().contains("unsupported rope scaling type"), "{err}");
    }

    #[test]
    fn yarn_no_rope_scaling_is_identity() {
        let cfg = routing_json("");
        assert!(cfg.rope_scaling.is_none());
        let r = MlaRope::from_config(&cfg, &Device::Cpu).unwrap();
        let (c, s) = precompute_rope(cfg.rope_dim(), cfg.rope_theta as f32, cfg.max_seq_len(), &Device::Cpu).unwrap();
        let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
            (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap()
        };
        assert_eq!(max_diff(&r.cos, &c), 0.0);
        assert_eq!(max_diff(&r.sin, &s), 0.0);
        assert_eq!(r.softmax_scale, (1.0 / (cfg.head_size() as f64).sqrt()) as f32);
        assert_eq!(r.style, RopeStyle::Interleaved);
    }

    // ── fixture loading + golden protocol ──

    const DS_NUM_BLOCKS: usize = 8;

    fn write_ds_fixture(name: &str) -> (tempfile::TempDir, Golden) {
        let g = load_golden(name);
        let (_, f) = golden_fixtures().into_iter().find(|(n, _)| *n == name).unwrap();
        let d = tempfile::tempdir().unwrap();
        f.write(d.path()).unwrap();
        check_fixture_hash(d.path(), &g);
        (d, g)
    }

    fn load_ds_concrete(dir: &std::path::Path, dev: &Device, dtype: candle_core::DType) -> SafetensorsDeepSeekModel {
        let cfg: DeepSeekConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let weights: HashMap<String, Tensor> =
            candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap();
        SafetensorsDeepSeekModel::from_safetensors(&cfg, &weights, dev, QuantizationMethod::None, dtype).unwrap()
    }

    /// Blocks reserved per sequence in the multi-sequence helper.
    const DS_BLOCKS_PER_SEQ: usize = 4;

    /// The one `ForwardContext` literal of the 12-05 tests (Phase 13 may add
    /// fields). `seqs[i] = (start, n)`: sequence `i` owns blocks
    /// `i*DS_BLOCKS_PER_SEQ..` and feeds `n` new tokens at positions `start..`.
    fn ds_with_ctx_multi<R>(
        dev: &Device,
        backend: &dyn KernelBackend,
        kv: &[(Tensor, Tensor)],
        seqs: &[(usize, usize)],
        f: impl FnOnce(&ForwardContext) -> R,
    ) -> R {
        assert!(seqs.len() * DS_BLOCKS_PER_SEQ <= DS_NUM_BLOCKS);
        let mut blocks = Vec::new();
        let (mut pos, mut slots, mut qsl, mut seq_lens) = (Vec::new(), Vec::new(), vec![0usize], Vec::new());
        for (i, &(start, n)) in seqs.iter().enumerate() {
            let first = i * DS_BLOCKS_PER_SEQ;
            blocks.extend((first..first + DS_BLOCKS_PER_SEQ).map(|b| b as i32));
            pos.extend((start..start + n).map(|p| p as i64));
            slots.extend((start..start + n).map(|p| (first * BLOCK_SIZE + p) as i32));
            qsl.push(qsl.last().unwrap() + n);
            seq_lens.push(start + n);
        }
        let block_table = Tensor::new(blocks.as_slice(), dev)
            .unwrap()
            .reshape((seqs.len(), DS_BLOCKS_PER_SEQ))
            .unwrap();
        let positions = Tensor::new(pos.as_slice(), dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
        let lens: Vec<i32> = seq_lens.iter().map(|&l| l as i32).collect();
        let context_lens = Tensor::new(lens.as_slice(), dev).unwrap();
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: kv,
            max_context_len: seq_lens.iter().copied().max().unwrap_or(0),
            is_all_decode: seqs.iter().all(|&(start, n)| n == 1 && start > 0),
            backend,
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        f(&ctx)
    }

    fn ds_with_ctx<R>(
        dev: &Device,
        backend: &dyn KernelBackend,
        kv: &[(Tensor, Tensor)],
        start: usize,
        n: usize,
        f: impl FnOnce(&ForwardContext) -> R,
    ) -> R {
        ds_with_ctx_multi(dev, backend, kv, &[(start, n)], f)
    }

    /// Golden protocol through the paged cache: prefill `ids[..sum(chunks)]`
    /// in `chunks` (each later chunk attends to the earlier ones through the
    /// cache), then feed the remaining ids one at a time (paged decode).
    /// Returns one F32 row per id and the KV caches.
    fn ds_paged_rows(
        model: &dyn ModelRunner,
        dev: &Device,
        kv_dtype: candle_core::DType,
        ids: &[u32],
        chunks: &[usize],
    ) -> (Vec<Vec<f32>>, Vec<(Tensor, Tensor)>) {
        let backend = detect_backend(Some(dev));
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(cfg.num_layers, DS_NUM_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, kv_dtype, dev)
            .unwrap();
        let run = |start: usize, chunk: &[u32]| -> Vec<Vec<f32>> {
            let ids_t = Tensor::new(chunk, dev).unwrap();
            let logits = ds_with_ctx(dev, backend.as_ref(), &kv, start, chunk.len(), |ctx| model.forward(&ids_t, ctx))
                .unwrap();
            logits.to_dtype(candle_core::DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec2().unwrap()
        };
        let mut rows = Vec::new();
        let mut pos = 0;
        for &c in chunks {
            rows.extend(run(pos, &ids[pos..pos + c]));
            pos += c;
        }
        for (j, &id) in ids.iter().enumerate().skip(pos) {
            rows.extend(run(j, &[id]));
        }
        (rows, kv)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn yarn_fixture_softmax_scale_matches_hf() {
        let (d, _g) = write_ds_fixture("ds_v2_yarn");
        let m = load_ds_concrete(d.path(), &Device::Cpu, candle_core::DType::F32);
        // HF 5.27.1 DeepseekV2Attention.scaling for this fixture (12-02).
        for l in &m.layers {
            assert!((l.rope.softmax_scale - 0.268555).abs() < 2e-6, "scale {}", l.rope.softmax_scale);
            assert_eq!(l.rope.style, RopeStyle::Interleaved);
        }
        assert_eq!(m.mla_softmax_scale(), m.layers[0].rope.softmax_scale);
    }

    /// The MLA scale reaches both attention paths: overriding it changes the
    /// prefill (SDPA) rows and the decode (paged kernel) rows.
    #[test]
    fn mla_softmax_scale_used() {
        let (d, g) = write_ds_fixture("ds_v2_yarn");
        let m = load_ds_concrete(d.path(), &Device::Cpu, candle_core::DType::F32);
        let mut plain = m.clone_with_fresh_stats();
        for l in &mut plain.layers {
            l.rope.softmax_scale = (1.0 / 24f64.sqrt()) as f32;
        }
        let dev = Device::Cpu;
        let (a, _) = ds_paged_rows(&m, &dev, candle_core::DType::F32, &g.input_ids, &[g.num_prompt]);
        let (b, _) = ds_paged_rows(&plain, &dev, candle_core::DType::F32, &g.input_ids, &[g.num_prompt]);
        let last_prefill = g.num_prompt - 1;
        assert!(max_abs_diff(&a[last_prefill], &b[last_prefill]) > 1e-3, "prefill ignores the scale");
        for i in g.num_prompt..a.len() {
            assert!(max_abs_diff(&a[i], &b[i]) > 1e-3, "decode row {i} ignores the scale");
        }
    }

    fn load_ds(dir: &std::path::Path, dev: &Device, dtype: candle_core::DType) -> Box<dyn ModelRunner> {
        crate::serving::safetensors_loader::load_model_from_safetensors_with_moe_choice(
            dir,
            dev,
            QuantizationMethod::None,
            None,
            dtype,
            Some(ExecutorChoice::Force(ExecutorKind::Grouped)),
        )
        .unwrap()
    }

    /// Prefill rows (all of them) and each of the 4 decode rows vs HF, F32 CPU.
    fn golden_ds_cpu(name: &str, chunks: &[usize]) {
        let (d, g) = write_ds_fixture(name);
        let model = load_ds(d.path(), &Device::Cpu, candle_core::DType::F32);
        assert!(model.moe_executor_kinds().iter().all(|k| *k == ExecutorKind::Grouped));
        assert_eq!(chunks.iter().sum::<usize>(), g.num_prompt);
        let (rows, _) = ds_paged_rows(model.as_ref(), &Device::Cpu, candle_core::DType::F32, &g.input_ids, chunks);
        assert_eq!(rows.len(), g.logits.len());
        let mut worst = 0f32;
        for (i, (got, want)) in rows.iter().zip(&g.logits).enumerate() {
            worst = worst.max(max_abs_diff(got, want));
            assert_logits_close(got, want, 1e-3, &format!("{name} chunks {chunks:?} row {i}"));
        }
        eprintln!("{name} cpu f32 chunks {chunks:?}: worst max_abs {worst:.2e}");
    }

    #[test]
    fn golden_ds_v2_yarn_cpu() {
        golden_ds_cpu("ds_v2_yarn", &[15]);
    }

    #[test]
    fn golden_ds_v2_group_cpu() {
        golden_ds_cpu("ds_v2_group", &[15]);
    }

    #[test]
    fn golden_ds_v3_cpu() {
        golden_ds_cpu("ds_v3", &[15]);
    }

    /// The second chunk attends to the first through gather_cached_kv (with
    /// the padded V narrowed back): same rows as the single-chunk golden.
    #[test]
    fn golden_ds_v2_yarn_two_chunk_prefill() {
        golden_ds_cpu("ds_v2_yarn", &[8, 7]);
    }

    #[test]
    fn golden_ds_v3_two_chunk_prefill() {
        golden_ds_cpu("ds_v3", &[8, 7]);
    }

    /// Decode reads the paged cache: changing prompt token 1 changes every
    /// decode row (before 12-05, MLA decode attended only to itself).
    #[test]
    fn ds_decode_reads_cache() {
        let (d, g) = write_ds_fixture("ds_v2_yarn");
        let model = load_ds(d.path(), &Device::Cpu, candle_core::DType::F32);
        let mut ids = g.input_ids.clone();
        let (a, _) = ds_paged_rows(model.as_ref(), &Device::Cpu, candle_core::DType::F32, &ids, &[g.num_prompt]);
        ids[1] = if ids[1] == 40 { 41 } else { 40 };
        let (b, _) = ds_paged_rows(model.as_ref(), &Device::Cpu, candle_core::DType::F32, &ids, &[g.num_prompt]);
        // Row 0 precedes the change (batched matmuls are not bit-stable across batch contents).
        assert!(max_abs_diff(&a[0], &b[0]) < 1e-5, "row 0 precedes the change");
        for i in g.num_prompt..a.len() {
            let diff = max_abs_diff(&a[i], &b[i]);
            assert!(diff > 1e-4, "decode row {i} unchanged ({diff}) - decode does not see the prompt");
        }
    }

    /// v_head 16 < qk head 24: the cache write succeeds, the V columns
    /// [16..24) of every slot are zero and the written [0..16) are not.
    #[test]
    fn ds_v_padding_no_oob() {
        let (d, g) = write_ds_fixture("ds_v2_yarn");
        let model = load_ds(d.path(), &Device::Cpu, candle_core::DType::F32);
        assert_eq!(model.head_size(), 24);
        let (_, kv) = ds_paged_rows(model.as_ref(), &Device::Cpu, candle_core::DType::F32, &g.input_ids, &[g.num_prompt]);
        let n = g.input_ids.len();
        for (layer, (_, v_cache)) in kv.iter().enumerate() {
            let (_, heads, width, bs) = v_cache.dims4().unwrap();
            assert_eq!((heads, width, bs), (4, 24, BLOCK_SIZE));
            let tail: f32 = v_cache.narrow(2, 16, 8).unwrap().abs().unwrap().sum_all().unwrap().to_scalar().unwrap();
            assert_eq!(tail, 0.0, "layer {layer}: padded V columns must stay zero");
            // [nb, H, D, BS] -> per written slot
            let vals: Vec<f32> = v_cache.narrow(2, 0, 16).unwrap().permute((0, 3, 1, 2)).unwrap()
                .contiguous().unwrap().flatten_all().unwrap().to_vec1().unwrap();
            for slot in 0..n {
                let row = &vals[slot * heads * 16..(slot + 1) * heads * 16];
                assert!(row.iter().any(|x| *x != 0.0), "layer {layer} slot {slot}: V not written");
            }
            let unused = &vals[n * heads * 16..BLOCK_SIZE * 2 * heads * 16];
            assert!(unused.iter().all(|x| *x == 0.0), "layer {layer}: write past the last slot");
        }
    }

    /// Mixed batch (one decode row + one fresh prefill) takes the SDPA path;
    /// the decode row still attends to its cached context.
    #[test]
    fn ds_mixed_batch_matches_golden() {
        let (d, g) = write_ds_fixture("ds_v2_yarn");
        let model = load_ds(d.path(), &Device::Cpu, candle_core::DType::F32);
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(cfg.num_layers, DS_NUM_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, candle_core::DType::F32, &dev)
            .unwrap();
        let np = g.num_prompt;
        // Seq 0 prefills alone first.
        let ids0 = Tensor::new(&g.input_ids[..np], &dev).unwrap();
        ds_with_ctx_multi(&dev, backend.as_ref(), &kv, &[(0, np)], |ctx| model.forward(&ids0, ctx)).unwrap();
        // Then seq 0 decodes token np while seq 1 prefills the whole prompt.
        let mut batch: Vec<u32> = vec![g.input_ids[np]];
        batch.extend_from_slice(&g.input_ids[..np]);
        let ids = Tensor::new(batch.as_slice(), &dev).unwrap();
        let out: Vec<Vec<f32>> = ds_with_ctx_multi(&dev, backend.as_ref(), &kv, &[(np, 1), (0, np)], |ctx| {
            assert!(!ctx.is_all_decode);
            model.forward(&ids, ctx)
        })
        .unwrap()
        .to_vec2()
        .unwrap();
        assert_logits_close(&out[0], &g.logits[np], 1e-3, "mixed: seq 0 decode row");
        for i in 0..np {
            assert_logits_close(&out[1 + i], &g.logits[i], 1e-3, &format!("mixed: seq 1 prefill row {i}"));
        }
    }

    #[test]
    fn ds_rejects_v_head_wider_than_qk_head() {
        let mut cfg = routing_json("");
        cfg.qk_nope_head_dim = Some(8);
        cfg.qk_rope_head_dim = Some(8);
        cfg.v_head_dim = Some(32);
        let err = SafetensorsDeepSeekModel::from_safetensors(
            &cfg,
            &HashMap::new(),
            &Device::Cpu,
            QuantizationMethod::None,
            candle_core::DType::F32,
        )
        .err()
        .expect("v_head > qk head must fail");
        assert!(err.to_string().contains("v_head_dim 32"), "{err}");
    }

    #[cfg(feature = "cuda")]
    fn ds_cuda_dev() -> Option<Device> {
        crate::serving::cuda_graphs::new_capturable_cuda_device(0).ok()
    }

    /// CUDA F32 through the real kernels (reshape_and_cache with padded V,
    /// paged_attention at head 24/16): exact vs HF like the CPU path.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_ds_f32() {
        let Some(dev) = ds_cuda_dev() else { return };
        for name in ["ds_v2_yarn", "ds_v2_group", "ds_v3"] {
            for chunks in [&[15usize][..], &[8, 7][..]] {
                let (d, g) = write_ds_fixture(name);
                let model = load_ds(d.path(), &dev, candle_core::DType::F32);
                let (rows, _) = ds_paged_rows(model.as_ref(), &dev, candle_core::DType::F32, &g.input_ids, chunks);
                for (i, (got, want)) in rows.iter().zip(&g.logits).enumerate() {
                    assert_logits_close(got, want, 1e-3, &format!("{name} cuda f32 chunks {chunks:?} row {i}"));
                }
            }
        }
    }

    /// bf16 relative max_abs bound (plan: 0.05). Measured on the 3060
    /// (Grouped, F32 softmax in the MLA SDPA): every row <= 0.011 except
    /// ds_v2_group row 2 at 0.037.
    #[cfg(feature = "cuda")]
    const DS_BF16_REL_MAX_ABS: f32 = 0.05;

    #[cfg(feature = "cuda")]
    fn cuda_golden_ds_bf16(name: &str) {
        let Some(dev) = ds_cuda_dev() else { return };
        let (d, g) = write_ds_fixture(name);
        let model = load_ds(d.path(), &dev, candle_core::DType::BF16);
        eprintln!("{name} cuda bf16: moe_executor_kinds = {:?}", model.moe_executor_kinds());
        let (rows, _) = ds_paged_rows(model.as_ref(), &dev, candle_core::DType::BF16, &g.input_ids, &[g.num_prompt]);
        crate::serving::testing::golden::assert_bf16_agreement(
            &rows,
            &g,
            DS_BF16_REL_MAX_ABS,
            &format!("{name} cuda bf16 grouped"),
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_ds_v2_yarn_bf16() {
        cuda_golden_ds_bf16("ds_v2_yarn");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_ds_v2_group_bf16() {
        cuda_golden_ds_bf16("ds_v2_group");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_ds_v3_bf16() {
        cuda_golden_ds_bf16("ds_v3");
    }
}
