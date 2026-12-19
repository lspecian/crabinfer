//! Multi-token-prediction (MTP / "nextn") layer, MiMo / DeepSeek style.
//!
//! For target position t the layer consumes the target's hidden state `h_t`
//! (the residual stream BEFORE the final `model.norm`) and the embedding of the
//! token that follows, `x_{t+1}`, and predicts `x_{t+2}`:
//!
//! ```text
//! e   = token_layernorm(emb(x_{t+1}))        // zeroed where position == 0 (vLLM)
//! hp  = hidden_layernorm(h_t)
//! z   = input_proj(cat([hp, e], -1))         // [2H -> H], no bias; hidden FIRST
//! z   = z + o_proj(attn(input_layernorm(z))) // Qwen2 attention with q/k/v bias, RoPE at t,
//!                                            // KV in cache layer num_layers + mtp_idx
//! z   = z + mlp(post_attention_layernorm(z))
//! out = final_layernorm(z)                   // then the target's shared lm_head
//! ```
//!
//! Tensor names (prefix `model.mtp_layers.{i}`): `token_layernorm`,
//! `hidden_layernorm`, `input_proj`, `input_layernorm`, `self_attn.{q,k,v,o}_proj`
//! (+ q/k/v bias), `post_attention_layernorm`, `mlp.{gate,up,down}_proj`,
//! `final_layernorm`.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;

use super::attention::PagedAttentionLayer;
use super::{ForwardContext, ModelConfig, RmsNorm, SwiGluMlp};
use crate::serving::kernels::backend::RopeStyle;
use crate::serving::quantization::MaybeQuantizedLinear;

/// One MTP layer's weights.
#[derive(Clone)]
pub struct MtpLayer {
    pub(crate) token_layernorm: RmsNorm,
    pub(crate) hidden_layernorm: RmsNorm,
    /// `[H, 2H]`, no bias.
    pub(crate) input_proj: MaybeQuantizedLinear,
    pub(crate) input_layernorm: RmsNorm,
    pub(crate) q_proj: MaybeQuantizedLinear,
    pub(crate) k_proj: MaybeQuantizedLinear,
    pub(crate) v_proj: MaybeQuantizedLinear,
    pub(crate) q_bias: Option<Tensor>,
    pub(crate) k_bias: Option<Tensor>,
    pub(crate) v_bias: Option<Tensor>,
    pub(crate) o_proj: MaybeQuantizedLinear,
    pub(crate) post_attention_layernorm: RmsNorm,
    pub(crate) mlp: SwiGluMlp,
    pub(crate) final_layernorm: RmsNorm,
    pub(crate) attention: PagedAttentionLayer,
}

impl MtpLayer {
    /// True when `weights` carries an MTP layer under `prefix`.
    pub fn present(weights: &HashMap<String, Tensor>, prefix: &str) -> bool {
        weights.contains_key(&format!("{prefix}.input_proj.weight"))
    }

    /// Load the layer under `prefix` (e.g. `model.mtp_layers.0`).
    ///
    /// Norms are FP32 (DTYPE-04). Projections come from `load_proj(prefix_of_linear)`
    /// so the caller decides dtype/quantization exactly as for the target layers.
    /// q/k/v biases are cast to the projection compute dtype (unless the linear
    /// already owns its bias). `rope` is the target's shared `(cos, sin)` table.
    pub fn load(
        weights: &HashMap<String, Tensor>,
        prefix: &str,
        cfg: &ModelConfig,
        rope: (&Tensor, &Tensor),
        device: &Device,
        load_proj: &dyn Fn(&str) -> Result<MaybeQuantizedLinear>,
    ) -> Result<Self> {
        let eps = cfg.rms_norm_eps as f32;
        let norm = |name: &str| -> Result<RmsNorm> {
            let w = weights
                .get(&format!("{prefix}.{name}.weight"))
                .ok_or_else(|| candle_core::Error::Msg(format!("missing weight: {prefix}.{name}.weight")))?
                .to_device(device)?
                .to_dtype(DType::F32)?;
            Ok(RmsNorm { weight: w, eps })
        };
        let token_layernorm = norm("token_layernorm")?;
        let hidden_layernorm = norm("hidden_layernorm")?;
        let input_layernorm = norm("input_layernorm")?;
        let post_attention_layernorm = norm("post_attention_layernorm")?;
        let final_layernorm = norm("final_layernorm")?;

        let input_proj = load_proj(&format!("{prefix}.input_proj"))?;
        let q_proj = load_proj(&format!("{prefix}.self_attn.q_proj"))?;
        let k_proj = load_proj(&format!("{prefix}.self_attn.k_proj"))?;
        let v_proj = load_proj(&format!("{prefix}.self_attn.v_proj"))?;
        let o_proj = load_proj(&format!("{prefix}.self_attn.o_proj"))?;

        let bias = |proj: &MaybeQuantizedLinear, name: &str| -> Result<Option<Tensor>> {
            if proj.owns_bias() {
                return Ok(None);
            }
            let dt = proj.compute_dtype().unwrap_or(DType::F32);
            weights
                .get(&format!("{prefix}.self_attn.{name}.bias"))
                .map(|t| t.to_device(device).and_then(|t| t.to_dtype(dt)))
                .transpose()
        };
        let q_bias = bias(&q_proj, "q_proj")?;
        let k_bias = bias(&k_proj, "k_proj")?;
        let v_bias = bias(&v_proj, "v_proj")?;

        let gate = load_proj(&format!("{prefix}.mlp.gate_proj"))?;
        let down = load_proj(&format!("{prefix}.mlp.down_proj"))?;
        let up = load_proj(&format!("{prefix}.mlp.up_proj"))?;
        let mlp = SwiGluMlp::new(gate, down, up);

        let attention = PagedAttentionLayer::with_rope(
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_size,
            rope.0.clone(),
            rope.1.clone(),
            RopeStyle::Neox,
        );

        Ok(Self {
            token_layernorm,
            hidden_layernorm,
            input_proj,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            q_bias,
            k_bias,
            v_bias,
            o_proj,
            post_attention_layernorm,
            mlp,
            final_layernorm,
            attention,
        })
    }

    /// Compute dtype of the layer's projections (the residual stream dtype).
    pub fn compute_dtype(&self) -> Option<DType> {
        self.input_proj.compute_dtype()
    }

    /// MTP layer forward. `hidden` and `emb_next` are `[R, H]` in the act dtype;
    /// `zero_mask` is `[R, 1]` (0 for rows at position 0, else 1). Returns the
    /// `final_layernorm` output `[R, H]` (feed to the shared lm_head).
    pub fn forward(
        &self,
        hidden: &Tensor,
        emb_next: &Tensor,
        zero_mask: &Tensor,
        ctx: &ForwardContext,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let backend = ctx.backend;
        let e = self.token_layernorm.forward_fused(emb_next, backend)?;
        let e = e.broadcast_mul(&zero_mask.to_dtype(e.dtype())?)?;
        let hp = self.hidden_layernorm.forward_fused(hidden, backend)?;
        let hp = if hp.dtype() != e.dtype() { hp.to_dtype(e.dtype())? } else { hp };
        // ORDER: hidden first, then embedding (RESEARCH Pitfall 5).
        let z = self.input_proj.forward(&Tensor::cat(&[&hp, &e], 1)?)?;

        // Qwen2 decoder block.
        let x = self.input_layernorm.forward_fused(&z, backend)?;
        let mut q = self.q_proj.forward(&x)?;
        let mut k = self.k_proj.forward(&x)?;
        let mut v = self.v_proj.forward(&x)?;
        if let Some(ref b) = self.q_bias {
            q = backend.bias_add(&q, b)?;
        }
        if let Some(ref b) = self.k_bias {
            k = backend.bias_add(&k, b)?;
        }
        if let Some(ref b) = self.v_bias {
            v = backend.bias_add(&v, b)?;
        }
        let attn = self.attention.forward(&q, &k, &v, ctx, layer_idx)?;
        let attn = self.o_proj.forward(&attn)?;
        let (x, residual) = self.post_attention_layernorm.forward_add_fused(&attn, &z, backend)?;
        let x = self.mlp.forward_fused(&x, backend)?;
        let z = (x + &residual)?;
        self.final_layernorm.forward_fused(&z, backend)
    }
}
