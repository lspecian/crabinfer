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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::Path;

    use candle_core::{DType, Device, IndexOp, Tensor};

    use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
    use crate::serving::models::ModelRunner;
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::testing::tiny_mimo::{self, kv_caches, rows_ctx, write_tiny_mimo, TinyMimoVariant};
    use crate::serving::testing::tiny_moe::Xorshift;

    const P: &str = "model.mtp_layers.0";
    const R: usize = 5;

    fn rms(x: &Tensor, w: &Tensor) -> Tensor {
        let ms = x.sqr().unwrap().mean_keepdim(1).unwrap();
        let inv = (ms + tiny_mimo::RMS_EPS).unwrap().sqrt().unwrap().recip().unwrap();
        x.broadcast_mul(&inv).unwrap().broadcast_mul(w).unwrap()
    }

    fn lin(x: &Tensor, w: &Tensor) -> Tensor {
        x.matmul(&w.t().unwrap()).unwrap()
    }

    /// Hand reference for an MTP layer whose o_proj is zero (attention
    /// contributes nothing). `mask[r]` = 0 zeroes row r's token embedding.
    fn reference(
        w: &HashMap<String, Tensor>,
        hidden: &Tensor,
        next: &[u32],
        mask: &[f32],
        hidden_first: bool,
    ) -> Tensor {
        let dev = hidden.device();
        let ids = Tensor::new(next, dev).unwrap();
        let emb = w["model.embed_tokens.weight"].index_select(&ids, 0).unwrap();
        let m = Tensor::new(mask, dev).unwrap().unsqueeze(1).unwrap();
        let e = rms(&emb, &w[&format!("{P}.token_layernorm.weight")]).broadcast_mul(&m).unwrap();
        let hp = rms(hidden, &w[&format!("{P}.hidden_layernorm.weight")]);
        let cat = if hidden_first { Tensor::cat(&[&hp, &e], 1) } else { Tensor::cat(&[&e, &hp], 1) }.unwrap();
        let z = lin(&cat, &w[&format!("{P}.input_proj.weight")]);
        let x = rms(&z, &w[&format!("{P}.post_attention_layernorm.weight")]);
        let g = lin(&x, &w[&format!("{P}.mlp.gate_proj.weight")]).silu().unwrap();
        let u = lin(&x, &w[&format!("{P}.mlp.up_proj.weight")]);
        let mlp = lin(&(g * u).unwrap(), &w[&format!("{P}.mlp.down_proj.weight")]);
        let z = (z + mlp).unwrap();
        let out = rms(&z, &w[&format!("{P}.final_layernorm.weight")]);
        lin(&out, &w["lm_head.weight"])
    }

    /// AttnNoisy fixture with the MTP o_proj zeroed. Returns (dir, weights).
    fn noisy_no_attn() -> (tempfile::TempDir, HashMap<String, Tensor>) {
        let src = tempfile::tempdir().unwrap();
        write_tiny_mimo(src.path(), TinyMimoVariant::AttnNoisy).unwrap();
        let mut w = candle_core::safetensors::load(src.path().join("model.safetensors"), &Device::Cpu).unwrap();
        let o = format!("{P}.self_attn.o_proj.weight");
        let z = w[&o].zeros_like().unwrap();
        w.insert(o, z);
        let d = tempfile::tempdir().unwrap();
        candle_core::safetensors::save(&w, d.path().join("model.safetensors")).unwrap();
        for f in ["config.json", "tokenizer.json"] {
            std::fs::copy(src.path().join(f), d.path().join(f)).unwrap();
        }
        (d, w)
    }

    fn load(dir: &Path) -> Box<dyn ModelRunner> {
        load_model_from_safetensors(dir, &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap()
    }

    fn inputs() -> (Tensor, Vec<u32>) {
        let mut rng = Xorshift(0xD1B54A32D192ED03);
        let h = Tensor::from_vec(rng.vec(R * tiny_mimo::HIDDEN, 2.0), (R, tiny_mimo::HIDDEN), &Device::Cpu).unwrap();
        let next: Vec<u32> = (0..R).map(|i| 20 + 7 * i as u32).collect();
        (h, next)
    }

    /// Runs mtp_forward over rows at positions 0..R (row 0 is masked).
    fn run(model: &dyn ModelRunner, h: &Tensor, next: &[u32], layers: usize) -> candle_core::Result<(Tensor, Tensor)> {
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let kv = kv_caches(layers, DType::F32, &dev)?;
        let b = rows_ctx(next, 0, &dev)?;
        let all: Vec<usize> = (0..next.len()).collect();
        model.mtp_forward(h, &b.input_ids, &b.forward_context(&kv, backend.as_ref()), 0, &all)
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap()
    }

    #[test]
    fn mtp_reference_no_attention() {
        let (d, w) = noisy_no_attn();
        let model = load(d.path());
        let (h, next) = inputs();
        let (logits, out) = run(model.as_ref(), &h, &next, tiny_mimo::NUM_LAYERS + 1).unwrap();
        assert_eq!(logits.dims(), &[R, tiny_mimo::VOCAB]);
        assert_eq!(out.dims(), &[R, tiny_mimo::HIDDEN]);
        let mut mask = vec![1f32; R];
        mask[0] = 0.0;
        let re = reference(&w, &h, &next, &mask, true);
        let diff = max_diff(&logits, &re);
        assert!(diff < 1e-4, "mtp_forward vs hand reference: {diff}");

        // logits_rows selects rows.
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let kv = kv_caches(tiny_mimo::NUM_LAYERS + 1, DType::F32, &dev).unwrap();
        let b = rows_ctx(&next, 0, &dev).unwrap();
        let (sel, _) = model
            .mtp_forward(&h, &b.input_ids, &b.forward_context(&kv, backend.as_ref()), 0, &[R - 1])
            .unwrap();
        assert_eq!(sel.dims(), &[1, tiny_mimo::VOCAB]);
        assert!(max_diff(&sel, &re.i(R - 1..R).unwrap()) < 1e-4);
    }

    #[test]
    fn mtp_concat_order_matters() {
        let (d, w) = noisy_no_attn();
        let model = load(d.path());
        let (h, next) = inputs();
        let (logits, _) = run(model.as_ref(), &h, &next, tiny_mimo::NUM_LAYERS + 1).unwrap();
        let mut mask = vec![1f32; R];
        mask[0] = 0.0;
        let swapped = reference(&w, &h, &next, &mask, false);
        let diff = max_diff(&logits, &swapped);
        assert!(diff > 1e-2, "swapped cat order should change logits (diff {diff})");
    }

    #[test]
    fn mtp_position_zero_masks_embedding() {
        let (d, w) = noisy_no_attn();
        let model = load(d.path());
        let (h, next) = inputs();
        let (logits, _) = run(model.as_ref(), &h, &next, tiny_mimo::NUM_LAYERS + 1).unwrap();
        let row0 = logits.i(0..1).unwrap();
        let masked = reference(&w, &h.i(0..1).unwrap(), &next[..1], &[0.0], true);
        let unmasked = reference(&w, &h.i(0..1).unwrap(), &next[..1], &[1.0], true);
        assert!(max_diff(&row0, &masked) < 1e-4, "row at position 0 must use e = 0");
        assert!(max_diff(&row0, &unmasked) > 1e-2, "masking must matter for this fixture");
    }

    #[test]
    fn mtp_writes_extra_kv_layer() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_mimo(d.path(), TinyMimoVariant::AttnNoisy).unwrap();
        let model = load(d.path());
        let (h, next) = inputs();
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let l = tiny_mimo::NUM_LAYERS;
        let kv = kv_caches(l + 1, DType::F32, &dev).unwrap();
        let b = rows_ctx(&next, 0, &dev).unwrap();
        model.mtp_forward(&h, &b.input_ids, &b.forward_context(&kv, backend.as_ref()), 0, &[]).unwrap();
        // V cache [blocks, kv_heads, head, block_size]; slot = position.
        for slot in 0..R {
            let v = kv[l].1.i((slot / BLOCK_SIZE, .., .., slot % BLOCK_SIZE)).unwrap();
            let s = v.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(s > 0.0, "MTP KV not written at slot {slot}");
        }
        // Target layers untouched by the MTP forward.
        for t in 0..l {
            let s = kv[t].1.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
            assert_eq!(s, 0.0, "MTP forward wrote target layer {t}");
        }

        let err = run(model.as_ref(), &h, &next, l).err().expect("missing MTP cache layer").to_string();
        assert!(err.contains("MTP"), "{err}");
    }
}
