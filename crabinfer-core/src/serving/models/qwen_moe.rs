//! Qwen2-MoE, Qwen3-MoE and OLMoE on the shared [`MoeBlock`].
//!
//! All three are Llama-shaped decoders (pre-norm RMSNorm, NeoX RoPE, GQA, SwiGLU
//! experts, softmax top-k router) that differ only in attention details and the
//! shared expert:
//!
//! | arch      | qkv bias | q/k norm                                   | shared expert                          |
//! |-----------|----------|--------------------------------------------|----------------------------------------|
//! | Qwen2-MoE | yes      | none                                       | `sigmoid(shared_expert_gate(x)) * mlp` |
//! | Qwen3-MoE | no       | per head (`[head_dim]`), after reshape      | none                                   |
//! | OLMoE     | no       | full width (`[heads*head_dim]`), before reshape | none                               |
//!
//! Layer `i` is MoE iff `i ∉ mlp_only_layers && num_experts > 0 &&
//! (i + 1) % decoder_sparse_step == 0`; otherwise it is a dense SwiGLU MLP.
//! Attention reads/writes K/V only through [`PagedAttentionLayer`], so the
//! model keeps every `ModelRunner` default related to KV-cache formats.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;

use super::attention::{precompute_rope, PagedAttentionLayer};
use super::moe::{
    self, ExecutorChoice, ExecutorKind, ExpertLoadSpec, MoeBlock, MoeStats, MoeStepStats, RouterConfig,
    SharedExpert,
};
use super::{ForwardContext, GraphCapture, ModelConfig, ModelRunner, RmsNorm, SwiGluMlp};
use crate::serving::kernels::{KernelBackend, RopeStyle};
use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};
use crate::serving::safetensors_loader::{load_linear, load_proj_auto, load_tensor_fp32, ModelArchitecture};

// ─── Config ──────────────────────────────────────────────────────────────

/// Which of the three architectures (drives bias / q-k norm / shared expert).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenMoeVariant {
    Qwen2Moe,
    Qwen3Moe,
    Olmoe,
}

impl QwenMoeVariant {
    pub fn from_architecture(a: ModelArchitecture) -> Result<Self> {
        match a {
            ModelArchitecture::Qwen2Moe => Ok(Self::Qwen2Moe),
            ModelArchitecture::Qwen3Moe => Ok(Self::Qwen3Moe),
            ModelArchitecture::Olmoe => Ok(Self::Olmoe),
            other => Err(candle_core::Error::Msg(format!("qwen_moe: not a Qwen-MoE/OLMoE architecture: {other:?}"))),
        }
    }
}

/// Fields of HF `config.json` used by the three architectures.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct QwenMoeConfig {
    pub hidden_size: usize,
    /// Dense MLP width (Qwen2/3-MoE `mlp_only_layers`); OLMoE uses it as the expert width.
    #[serde(default)]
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
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default = "default_top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "default_sparse_step")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default)]
    pub attention_bias: Option<bool>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// OLMoE: clamp q/k/v to `[-c, c]` after projection.
    #[serde(default)]
    pub clip_qkv: Option<f64>,
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    10000.0
}
fn default_top_k() -> usize {
    1
}
fn default_sparse_step() -> usize {
    1
}

impl QwenMoeConfig {
    pub fn head_size(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
    pub fn max_seq_len(&self) -> usize {
        self.max_position_embeddings.unwrap_or(4096)
    }
    /// HF `Qwen2Moe/Qwen3MoeDecoderLayer` rule (OLMoE: every layer, the defaults).
    pub fn is_moe_layer(&self, i: usize) -> bool {
        !self.mlp_only_layers.contains(&i)
            && self.num_experts > 0
            && self.decoder_sparse_step > 0
            && (i + 1) % self.decoder_sparse_step == 0
    }
    pub fn router_config(&self) -> RouterConfig {
        RouterConfig::softmax_greedy(self.num_experts, self.num_experts_per_tok, self.norm_topk_prob)
    }
}

// ─── Layers ──────────────────────────────────────────────────────────────

/// Q/K normalization flavour.
#[derive(Clone)]
enum QkNorm {
    None,
    /// Qwen3-MoE: RMSNorm over each head (`[head_dim]` weights) after the reshape.
    PerHead(RmsNorm, RmsNorm),
    /// OLMoE: RMSNorm over the whole projection (`[heads*head_dim]`) before the reshape.
    Full(RmsNorm, RmsNorm),
}

#[derive(Clone)]
enum QwenMlp {
    Dense(SwiGluMlp),
    Moe(MoeBlock),
}

impl QwenMlp {
    fn forward(&self, x: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        match self {
            Self::Dense(m) => m.forward_fused(x, ctx.backend),
            Self::Moe(b) => b.forward(x, ctx),
        }
    }
}

#[derive(Clone)]
struct QwenMoeLayer {
    attn_norm: RmsNorm,
    q: MaybeQuantizedLinear,
    k: MaybeQuantizedLinear,
    v: MaybeQuantizedLinear,
    o: MaybeQuantizedLinear,
    q_bias: Option<Tensor>,
    k_bias: Option<Tensor>,
    v_bias: Option<Tensor>,
    qk_norm: QkNorm,
    clip_qkv: Option<f64>,
    ffn_norm: RmsNorm,
    mlp: QwenMlp,
    attention: PagedAttentionLayer,
}

impl QwenMoeLayer {
    fn forward(&self, x: &Tensor, ctx: &ForwardContext, layer_idx: usize) -> Result<Tensor> {
        let residual = x;
        let h = self.attn_norm.forward_fused(x, ctx.backend)?;
        let mut q = self.q.forward(&h)?;
        let mut k = self.k.forward(&h)?;
        let mut v = self.v.forward(&h)?;
        if let Some(b) = &self.q_bias {
            q = ctx.backend.bias_add(&q, b)?;
        }
        if let Some(b) = &self.k_bias {
            k = ctx.backend.bias_add(&k, b)?;
        }
        if let Some(b) = &self.v_bias {
            v = ctx.backend.bias_add(&v, b)?;
        }
        if let Some(c) = self.clip_qkv {
            q = q.clamp(-c, c)?;
            k = k.clamp(-c, c)?;
            v = v.clamp(-c, c)?;
        }
        match &self.qk_norm {
            QkNorm::None => {}
            QkNorm::Full(qn, kn) => {
                q = qn.forward(&q)?;
                k = kn.forward(&k)?;
            }
            QkNorm::PerHead(qn, kn) => {
                let t = q.dims()[0];
                let (nh, nkv, hd) = (self.attention.num_heads, self.attention.num_kv_heads, self.attention.head_size);
                q = qn.forward(&q.reshape((t * nh, hd))?)?.reshape((t, nh * hd))?;
                k = kn.forward(&k.reshape((t * nkv, hd))?)?.reshape((t, nkv * hd))?;
            }
        }
        let attn = self.attention.forward(&q, &k, &v, ctx, layer_idx)?;
        let attn = self.o.forward(&attn)?;
        let (h, residual) = self.ffn_norm.forward_add_fused(&attn, residual, ctx.backend)?;
        let y = self.mlp.forward(&h, ctx)?;
        let y = if y.dtype() != residual.dtype() { y.to_dtype(residual.dtype())? } else { y };
        y + &residual
    }
}

// ─── Model ───────────────────────────────────────────────────────────────

/// Qwen2-MoE / Qwen3-MoE / OLMoE with paged attention and shared MoE layers.
pub struct SafetensorsQwenMoeModel {
    variant: QwenMoeVariant,
    embed_table: Tensor,
    layers: Vec<QwenMoeLayer>,
    norm: RmsNorm,
    lm_head: MaybeQuantizedLinear,
    config: ModelConfig,
    /// MoE stats sink for THIS instance (fresh per `clone_model()`).
    moe_stats: Arc<MoeStats>,
}

fn rms(weights: &HashMap<String, Tensor>, name: &str, device: &Device, eps: f64) -> Result<RmsNorm> {
    Ok(RmsNorm { weight: load_tensor_fp32(weights, name, device)?, eps: eps as f32 })
}

/// Load a q/k norm weight and check it has `want` elements.
fn qk_norm_weight(
    weights: &HashMap<String, Tensor>,
    name: &str,
    want: usize,
    what: &str,
    device: &Device,
    eps: f64,
) -> Result<RmsNorm> {
    let n = rms(weights, name, device, eps)?;
    let got = n.weight.dims();
    if got != [want] {
        return Err(candle_core::Error::Msg(format!(
            "{name}: expected {what} q/k norm of shape [{want}], got {got:?}"
        )));
    }
    Ok(n)
}

impl SafetensorsQwenMoeModel {
    /// Load with the executor choice from `CRABINFER_MOE_EXECUTOR` (unset = Auto).
    pub fn from_safetensors(
        variant: QwenMoeVariant,
        cfg: &QwenMoeConfig,
        weights: &HashMap<String, Tensor>,
        device: &Device,
        quantization: QuantizationMethod,
        dtype: DType,
    ) -> Result<Self> {
        let choice = if cfg.num_experts > 0 { ExecutorChoice::from_env()? } else { ExecutorChoice::Auto };
        Self::from_safetensors_with_choice(variant, cfg, weights, device, quantization, dtype, choice)
    }

    /// Load with an explicit executor choice (tests force `Grouped`).
    pub fn from_safetensors_with_choice(
        variant: QwenMoeVariant,
        cfg: &QwenMoeConfig,
        weights: &HashMap<String, Tensor>,
        device: &Device,
        quantization: QuantizationMethod,
        dtype: DType,
        choice: ExecutorChoice,
    ) -> Result<Self> {
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_kv_heads(), cfg.head_size());
        let eps = cfg.rms_norm_eps;
        let rope_theta = cfg.rope_theta as f32;
        let max_seq_len = cfg.max_seq_len();
        let config = ModelConfig {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_heads: nh,
            num_kv_heads: nkv,
            num_layers: cfg.num_hidden_layers,
            head_size: hd,
            vocab_size: cfg.vocab_size,
            rms_norm_eps: eps,
            rope_theta,
            rope_dim: hd,
            max_seq_len,
        };

        // Embeddings, final norm and lm_head stay FP32 (DTYPE-04).
        let embed_table = load_tensor_fp32(weights, "model.embed_tokens.weight", device)?;
        let lm_head = if weights.contains_key("lm_head.weight") && !cfg.tie_word_embeddings {
            load_linear(weights, "lm_head.weight", device, QuantizationMethod::None, DType::F32)?
        } else {
            let qmm = candle_core::quantized::QMatMul::Tensor(embed_table.clone());
            MaybeQuantizedLinear::from_qmatmul(qmm, QuantizationMethod::None, device)?
        };
        let norm = rms(weights, "model.norm.weight", device, eps)?;
        let (cos, sin) = precompute_rope(hd, rope_theta, max_seq_len, device)?;

        let moe_stats = MoeStats::new();
        let router_cfg = cfg.router_config();
        // Routed experts are read from wherever the loader put them (CPU on
        // CUDA for MoE archs) and uploaded once by the executor. Runtime
        // INT8/FP8 experts must already sit on the target device (12-01).
        let expert_device = match quantization {
            QuantizationMethod::None | QuantizationMethod::Gptq | QuantizationMethod::Awq => Device::Cpu,
            _ => device.clone(),
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let proj = |name: &str| load_proj_auto(weights, &format!("{a}.{name}"), device, quantization, dtype);
            let (q, k, v, o) = (proj("q_proj")?, proj("k_proj")?, proj("v_proj")?, proj("o_proj")?);

            // Separate biases in the projections' compute dtype; GPTQ/AWQ
            // layers already own `{prefix}.bias`.
            let bias_dtype = q.compute_dtype().unwrap_or(DType::F32);
            let bias = |l: &MaybeQuantizedLinear, name: &str| -> Result<Option<Tensor>> {
                if l.owns_bias() {
                    return Ok(None);
                }
                weights
                    .get(&format!("{a}.{name}.bias"))
                    .map(|t| t.to_device(device).and_then(|t| t.to_dtype(bias_dtype)))
                    .transpose()
            };
            let (q_bias, k_bias, v_bias) = (bias(&q, "q_proj")?, bias(&k, "k_proj")?, bias(&v, "v_proj")?);
            if variant == QwenMoeVariant::Qwen2Moe && q_bias.is_none() && !q.owns_bias() {
                return Err(candle_core::Error::Msg(format!("{a}: Qwen2-MoE requires q/k/v biases")));
            }

            let qn = format!("{a}.q_norm.weight");
            let kn = format!("{a}.k_norm.weight");
            let qk_norm = match variant {
                QwenMoeVariant::Qwen2Moe => QkNorm::None,
                QwenMoeVariant::Qwen3Moe => QkNorm::PerHead(
                    qk_norm_weight(weights, &qn, hd, "per-head", device, eps)?,
                    qk_norm_weight(weights, &kn, hd, "per-head", device, eps)?,
                ),
                QwenMoeVariant::Olmoe => QkNorm::Full(
                    qk_norm_weight(weights, &qn, nh * hd, "full-width (OLMoE)", device, eps)?,
                    qk_norm_weight(weights, &kn, nkv * hd, "full-width (OLMoE)", device, eps)?,
                ),
            };

            let m = format!("{p}.mlp");
            let mlp_proj = |prefix: &str| load_proj_auto(weights, prefix, device, quantization, dtype);
            let mlp = if cfg.is_moe_layer(i) {
                // Router in F32 (HF softmaxes in f32); quantized routers allowed.
                let router = load_proj_auto(weights, &format!("{m}.gate"), device, QuantizationMethod::None, DType::F32)?;
                let experts = moe::load_experts(&ExpertLoadSpec {
                    weights,
                    prefix: format!("{m}.experts"),
                    num_experts: cfg.num_experts,
                    device: expert_device.clone(),
                    dtype,
                    quantization,
                })?;
                let shared = if weights.contains_key(&format!("{m}.shared_expert.gate_proj.weight"))
                    || weights.contains_key(&format!("{m}.shared_expert.gate_proj.qweight"))
                {
                    let sp = format!("{m}.shared_expert");
                    let gate_name = format!("{m}.shared_expert_gate");
                    let gate = if weights.contains_key(&format!("{gate_name}.weight"))
                        || weights.contains_key(&format!("{gate_name}.qweight"))
                    {
                        // [1, H]: too narrow to quantize at load.
                        Some(load_proj_auto(weights, &gate_name, device, QuantizationMethod::None, dtype)?)
                    } else {
                        None
                    };
                    Some(SharedExpert {
                        mlp: SwiGluMlp::new(
                            mlp_proj(&format!("{sp}.gate_proj"))?,
                            mlp_proj(&format!("{sp}.down_proj"))?,
                            mlp_proj(&format!("{sp}.up_proj"))?,
                        ),
                        gate,
                    })
                } else {
                    None
                };
                QwenMlp::Moe(MoeBlock::new(
                    i,
                    router,
                    None,
                    router_cfg.clone(),
                    experts,
                    shared,
                    Arc::clone(&moe_stats),
                    choice,
                    device,
                )?)
            } else {
                QwenMlp::Dense(SwiGluMlp::new(
                    mlp_proj(&format!("{m}.gate_proj"))?,
                    mlp_proj(&format!("{m}.down_proj"))?,
                    mlp_proj(&format!("{m}.up_proj"))?,
                ))
            };

            layers.push(QwenMoeLayer {
                attn_norm: rms(weights, &format!("{p}.input_layernorm.weight"), device, eps)?,
                q,
                k,
                v,
                o,
                q_bias,
                k_bias,
                v_bias,
                qk_norm,
                clip_qkv: cfg.clip_qkv,
                ffn_norm: rms(weights, &format!("{p}.post_attention_layernorm.weight"), device, eps)?,
                mlp,
                // HF Qwen/OLMoE rotate_half = NeoX (not interleaved pairs).
                attention: PagedAttentionLayer::with_rope(nh, nkv, hd, cos.clone(), sin.clone(), RopeStyle::Neox),
            });
        }

        let n_moe = layers.iter().filter(|l| matches!(l.mlp, QwenMlp::Moe(_))).count();
        tracing::info!(
            "{variant:?} model loaded: hidden={} heads={nh} kv_heads={nkv} head_size={hd} layers={} ({n_moe} MoE) experts={} top_k={} norm_topk_prob={} quantization={quantization}",
            cfg.hidden_size, cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok, cfg.norm_topk_prob,
        );
        Ok(Self { variant, embed_table, layers, norm, lm_head, config, moe_stats })
    }

    pub fn variant(&self) -> QwenMoeVariant {
        self.variant
    }

    fn clone_with_fresh_stats(&self) -> Self {
        let moe_stats = MoeStats::new();
        let layers = self
            .layers
            .iter()
            .map(|l| {
                let mut l = l.clone();
                if let QwenMlp::Moe(b) = &l.mlp {
                    l.mlp = QwenMlp::Moe(b.with_stats(Arc::clone(&moe_stats)));
                }
                l
            })
            .collect();
        Self {
            variant: self.variant,
            embed_table: self.embed_table.clone(),
            layers,
            norm: self.norm.clone(),
            lm_head: self.lm_head.clone(),
            config: self.config.clone(),
            moe_stats,
        }
    }

    /// Marlin for attention, dense-MLP, shared-expert and router GPTQ/AWQ
    /// layers. Routed experts are left to the MoE executors (12-07 adds the
    /// quantized stacked executor), so they keep the naive GPTQ path here.
    pub(crate) fn activate_marlin(&mut self, backend: &Arc<dyn KernelBackend>) -> Result<usize> {
        let mut count = 0usize;
        let mut process = |l: &mut MaybeQuantizedLinear| -> Result<()> {
            match l {
                MaybeQuantizedLinear::Gptq(g) => {
                    g.backend = Some(Arc::clone(backend));
                    if g.reformat_for_marlin(backend.as_ref())? {
                        count += 1;
                    }
                }
                MaybeQuantizedLinear::Awq(a) => {
                    a.inner_mut().backend = Some(Arc::clone(backend));
                    if a.inner_mut().reformat_for_marlin(backend.as_ref())? {
                        count += 1;
                    }
                }
                _ => {}
            }
            Ok(())
        };
        for layer in &mut self.layers {
            process(&mut layer.q)?;
            process(&mut layer.k)?;
            process(&mut layer.v)?;
            process(&mut layer.o)?;
            match &mut layer.mlp {
                QwenMlp::Dense(m) => {
                    process(&mut m.gate)?;
                    process(&mut m.down)?;
                    process(&mut m.up)?;
                }
                QwenMlp::Moe(b) => {
                    process(b.router_mut())?;
                    if let Some(s) = b.shared_mut() {
                        process(&mut s.mlp.gate)?;
                        process(&mut s.mlp.down)?;
                        process(&mut s.mlp.up)?;
                    }
                }
            }
        }
        process(&mut self.lm_head)?;
        Ok(count)
    }
}

impl ModelRunner for SafetensorsQwenMoeModel {
    fn graph_capture(&self) -> GraphCapture {
        GraphCapture::Unsupported("MoE runs eager in v1.1 (router needs one host sync per layer)")
    }

    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let all: Vec<usize> = (0..input_ids.dim(0)?).collect();
        self.forward_rows(input_ids, ctx, &all)
    }

    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: &[usize]) -> Result<Tensor> {
        // Residual stream runs in the projections' dtype (FP32 embeddings, DTYPE-04).
        let act_dtype = self.layers.first().and_then(|l| l.q.compute_dtype());
        let mut h = super::embed_tokens(&self.embed_table, input_ids, act_dtype, ctx.backend)?;
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, ctx, i)?;
        }
        // Final norm + lm_head only for the rows that are sampled (per-row ops).
        let h = super::select_rows(&h, logits_rows)?;
        let h = self.norm.forward_fused(&h, ctx.backend)?;
        self.lm_head.forward(&h)
    }

    fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_table.index_select(input_ids, 0)?.mean(0)
    }

    fn embedding_table(&self) -> Option<&Tensor> {
        Some(&self.embed_table)
    }

    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(self.clone_with_fresh_stats())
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

    fn take_moe_step_stats(&self) -> Option<MoeStepStats> {
        match self.moe_stats.take_step() {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("{:?}: reading MoE step stats failed: {e}", self.variant);
                None
            }
        }
    }

    fn moe_executor_kinds(&self) -> Vec<ExecutorKind> {
        self.layers
            .iter()
            .filter_map(|l| match &l.mlp {
                QwenMlp::Moe(b) => Some(b.executor_kind()),
                QwenMlp::Dense(_) => None,
            })
            .collect()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
    use crate::serving::safetensors_loader::load_model_from_safetensors_with_moe_choice;
    use crate::serving::testing::golden::{
        assert_logits_close, check_fixture_hash, golden_fixtures, load_golden, top1, Golden,
    };
    #[cfg(feature = "cuda")]
    use crate::serving::testing::golden::assert_bf16_agreement;

    const NUM_BLOCKS: usize = 8;

    /// The one `ForwardContext` literal in this module (Phase 13 may add fields).
    #[allow(clippy::too_many_arguments)]
    fn with_ctx<R>(
        dev: &Device,
        backend: &dyn KernelBackend,
        kv: &[(Tensor, Tensor)],
        start: usize,
        n: usize,
        f: impl FnOnce(&ForwardContext) -> R,
    ) -> R {
        let blocks: Vec<i32> = (0..NUM_BLOCKS as i32).collect();
        let block_table = Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap();
        let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
        let positions = Tensor::new(pos.as_slice(), dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
        let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
        let qsl = [0, n];
        let seq_lens = [start + n];
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: kv,
            max_context_len: start + n,
            is_all_decode: n == 1 && start > 0,
            backend,
        };
        f(&ctx)
    }

    /// Golden protocol: prefill `ids[..num_prompt]` (all rows), then feed the
    /// remaining ids one at a time through the paged cache. One F32 row per id.
    pub(crate) fn paged_rows(model: &dyn ModelRunner, dev: &Device, kv_dtype: DType, ids: &[u32], num_prompt: usize) -> Vec<Vec<f32>> {
        let backend = detect_backend(Some(dev));
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(cfg.num_layers, NUM_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, kv_dtype, dev)
            .unwrap();
        let run = |start: usize, chunk: &[u32]| -> Vec<Vec<f32>> {
            let t: Vec<u32> = chunk.to_vec();
            let ids_t = Tensor::new(t.as_slice(), dev).unwrap();
            let logits = with_ctx(dev, backend.as_ref(), &kv, start, chunk.len(), |ctx| model.forward(&ids_t, ctx)).unwrap();
            logits.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec2().unwrap()
        };
        let mut rows = run(0, &ids[..num_prompt]);
        for (j, &id) in ids.iter().enumerate().skip(num_prompt) {
            rows.extend(run(j, &[id]));
        }
        rows
    }

    fn write_fixture(name: &str) -> (tempfile::TempDir, Golden) {
        let g = load_golden(name);
        let (_, f) = golden_fixtures().into_iter().find(|(n, _)| *n == name).unwrap();
        let d = tempfile::tempdir().unwrap();
        f.write(d.path()).unwrap();
        check_fixture_hash(d.path(), &g);
        (d, g)
    }

    fn load(dir: &std::path::Path, dev: &Device, dtype: DType, choice: Option<ExecutorChoice>) -> Box<dyn ModelRunner> {
        load_model_from_safetensors_with_moe_choice(dir, dev, QuantizationMethod::None, None, dtype, choice).unwrap()
    }

    fn golden_cpu(name: &str) {
        let (d, g) = write_fixture(name);
        let model = load(d.path(), &Device::Cpu, DType::F32, Some(ExecutorChoice::Force(ExecutorKind::Grouped)));
        let rows = paged_rows(model.as_ref(), &Device::Cpu, DType::F32, &g.input_ids, g.num_prompt);
        assert_eq!(rows.len(), g.logits.len());
        // Last prompt row (prefill) and every decode row.
        for i in g.num_prompt - 1..g.logits.len() {
            assert_logits_close(&rows[i], &g.logits[i], 1e-3, &format!("{name} row {i}"));
        }
        // Earlier prefill rows too (same tolerance; cheap).
        for i in 0..g.num_prompt - 1 {
            assert_logits_close(&rows[i], &g.logits[i], 1e-3, &format!("{name} prefill row {i}"));
        }
        assert!(model.moe_executor_kinds().iter().all(|k| *k == ExecutorKind::Grouped));
    }

    #[test]
    fn golden_qwen2_moe_cpu() {
        golden_cpu("qwen2_moe");
    }

    #[test]
    fn golden_qwen3_moe_cpu() {
        golden_cpu("qwen3_moe");
    }

    #[test]
    fn golden_olmoe_cpu() {
        golden_cpu("olmoe");
    }

    /// GPTQ Qwen3-MoE (GPTQ attention + experts, dense F16 router) through the
    /// real loader on CPU vs its dense twin's golden. Exact dequant up to F16
    /// rounding of the twin, so the tolerance is loose-ish.
    #[test]
    fn gptq_qwen3_moe_cpu_matches_dense_twin_golden() {
        let g = load_golden("qwen3_moe_gptq_dense_twin");
        let d = tempfile::tempdir().unwrap();
        crate::serving::testing::tiny_qwen_moe::write_tiny_qwen_moe(
            d.path(),
            &crate::serving::testing::tiny_qwen_moe::qwen3_moe_gptq_params(),
        )
        .unwrap();
        let model = load(d.path(), &Device::Cpu, DType::F32, Some(ExecutorChoice::Force(ExecutorKind::Grouped)));
        let rows = paged_rows(model.as_ref(), &Device::Cpu, DType::F32, &g.input_ids, g.num_prompt);
        for i in 0..rows.len() {
            assert_logits_close(&rows[i], &g.logits[i], 2e-2, &format!("gptq row {i}"));
            if g.margins[i] >= 0.1 {
                assert_eq!(top1(&rows[i]), top1(&g.logits[i]), "gptq row {i}");
            }
        }
    }

    #[test]
    fn decode_reads_cache() {
        let (d, g) = write_fixture("qwen3_moe");
        let model = load(d.path(), &Device::Cpu, DType::F32, None);
        let base = paged_rows(model.as_ref(), &Device::Cpu, DType::F32, &g.input_ids, g.num_prompt);
        let mut ids = g.input_ids.clone();
        ids[1] = if ids[1] == 5 { 6 } else { 5 };
        let changed = paged_rows(model.as_ref(), &Device::Cpu, DType::F32, &ids, g.num_prompt);
        let last = g.input_ids.len() - 1;
        let diff = base[last].iter().zip(&changed[last]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff > 1e-3, "decode step ignored an earlier prompt token (diff {diff})");
    }

    fn read_weights(dir: &std::path::Path) -> HashMap<String, Tensor> {
        candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap()
    }

    fn read_cfg(dir: &std::path::Path) -> QwenMoeConfig {
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
    }

    fn construct(variant: QwenMoeVariant, w: &HashMap<String, Tensor>, dir: &std::path::Path) -> Result<SafetensorsQwenMoeModel> {
        SafetensorsQwenMoeModel::from_safetensors_with_choice(
            variant,
            &read_cfg(dir),
            w,
            &Device::Cpu,
            QuantizationMethod::None,
            DType::F32,
            ExecutorChoice::Force(ExecutorKind::Grouped),
        )
    }

    #[test]
    fn qwen2_moe_layer_kinds() {
        let (d, _) = write_fixture("qwen2_moe");
        let w = read_weights(d.path());
        let m = construct(QwenMoeVariant::Qwen2Moe, &w, d.path()).unwrap();
        let cfg = read_cfg(d.path());
        assert_eq!(cfg.mlp_only_layers, vec![2]);
        for (i, l) in m.layers.iter().enumerate() {
            match (&l.mlp, i) {
                (QwenMlp::Moe(b), 0 | 1) => {
                    assert!(b.clone().shared_mut().is_some_and(|s| s.gate.is_some()), "layer {i}: gated shared expert");
                }
                (QwenMlp::Dense(_), 2) => {}
                (_, i) => panic!("layer {i}: wrong MLP kind"),
            }
            assert!(l.q_bias.is_some() && l.k_bias.is_some() && l.v_bias.is_some());
            assert!(matches!(l.qk_norm, QkNorm::None));
        }
        assert_eq!(m.moe_executor_kinds(), vec![ExecutorKind::Grouped; 2]);
    }

    #[test]
    fn decoder_sparse_step_rule() {
        let (d, _) = write_fixture("qwen3_moe");
        let mut cfg = read_cfg(d.path());
        cfg.decoder_sparse_step = 2;
        cfg.mlp_only_layers = vec![];
        assert_eq!((0..4).map(|i| cfg.is_moe_layer(i)).collect::<Vec<_>>(), vec![false, true, false, true]);
        cfg.num_experts = 0;
        assert!(!cfg.is_moe_layer(1));
    }

    #[test]
    fn olmoe_full_width_qk_norm() {
        let (d, _) = write_fixture("olmoe");
        let mut w = read_weights(d.path());
        let m = construct(QwenMoeVariant::Olmoe, &w, d.path()).unwrap();
        assert!(m.layers.iter().all(|l| matches!(l.qk_norm, QkNorm::Full(..))));
        // Per-head shape is rejected with a clear error.
        w.insert("model.layers.0.self_attn.q_norm.weight".into(), Tensor::ones(32, DType::F32, &Device::Cpu).unwrap());
        let e = construct(QwenMoeVariant::Olmoe, &w, d.path()).err().expect("per-head q_norm must fail").to_string();
        assert!(e.contains("full-width") && e.contains("[128]"), "{e}");
    }

    #[test]
    fn qwen3_moe_per_head_qk_norm() {
        let (d, _) = write_fixture("qwen3_moe");
        let mut w = read_weights(d.path());
        let m = construct(QwenMoeVariant::Qwen3Moe, &w, d.path()).unwrap();
        assert!(m.layers.iter().all(|l| matches!(l.qk_norm, QkNorm::PerHead(..)) && l.q_bias.is_none()));
        w.insert("model.layers.0.self_attn.k_norm.weight".into(), Tensor::ones(64, DType::F32, &Device::Cpu).unwrap());
        let e = construct(QwenMoeVariant::Qwen3Moe, &w, d.path()).err().expect("full-width k_norm must fail").to_string();
        assert!(e.contains("per-head"), "{e}");
    }

    #[test]
    fn graph_capture_unsupported_qwen_moe() {
        for name in ["qwen2_moe", "qwen3_moe", "olmoe"] {
            let (d, _) = write_fixture(name);
            let m = load(d.path(), &Device::Cpu, DType::F32, None);
            assert!(matches!(m.graph_capture(), GraphCapture::Unsupported(_)), "{name}");
        }
    }

    #[test]
    fn qwen_moe_clone_independent_stats() {
        let (d, g) = write_fixture("qwen3_moe");
        let w = read_weights(d.path());
        let m = construct(QwenMoeVariant::Qwen3Moe, &w, d.path()).unwrap();
        let c = m.clone_with_fresh_stats();
        assert!(!Arc::ptr_eq(&m.moe_stats, &c.moe_stats));
        for (a, b) in m.layers.iter().zip(&c.layers) {
            if let (QwenMlp::Moe(a), QwenMlp::Moe(b)) = (&a.mlp, &b.mlp) {
                assert!(Arc::ptr_eq(a.executor(), b.executor()), "executor Arc must be shared");
                assert!(Arc::ptr_eq(a.stats(), &m.moe_stats) && Arc::ptr_eq(b.stats(), &c.moe_stats));
            }
        }
        let _ = paged_rows(&m, &Device::Cpu, DType::F32, &g.input_ids[..g.num_prompt], g.num_prompt);
        let s = m.take_moe_step_stats().expect("original recorded a step");
        assert_eq!(s.moe_layers, 3);
        assert!(c.take_moe_step_stats().is_none(), "clone must not see the original's stats");
        // Boxed clone too.
        let boxed = m.clone_model();
        assert!(boxed.take_moe_step_stats().is_none());
    }

    // ─── CUDA ────────────────────────────────────────────────────────────

    #[cfg(feature = "cuda")]
    fn cuda_dev() -> Option<Device> {
        crate::serving::cuda_graphs::new_capturable_cuda_device(0).ok()
    }

    /// bf16 relative max_abs bound. Measured on the 3060 (Grouped): every row
    /// <= 0.017 except qwen3_moe row 2 at 0.059. CUDA F32 is exact on the same
    /// row, so that is bf16 hidden-state noise flipping a near-tied expert
    /// choice, not a kernel bug. 0.05 (the plan's value) flakes on it.
    #[cfg(feature = "cuda")]
    const BF16_REL_MAX_ABS: f32 = 0.08;

    #[cfg(feature = "cuda")]
    fn cuda_golden_bf16(name: &str) {
        let Some(dev) = cuda_dev() else { return };
        let (d, g) = write_fixture(name);
        let model = load(d.path(), &dev, DType::BF16, Some(ExecutorChoice::Force(ExecutorKind::Grouped)));
        assert!(model.moe_executor_kinds().iter().all(|k| *k == ExecutorKind::Grouped));
        let rows = paged_rows(model.as_ref(), &dev, DType::BF16, &g.input_ids, g.num_prompt);
        assert_bf16_agreement(&rows, &g, BF16_REL_MAX_ABS, &format!("{name} cuda bf16 grouped"));
    }

    /// CUDA F32 is exact against HF (max rel ~1e-6), so any bf16 excess is
    /// precision, not a kernel bug.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_qwen_moe_f32() {
        let Some(dev) = cuda_dev() else { return };
        for name in ["qwen2_moe", "qwen3_moe", "olmoe"] {
            let (d, g) = write_fixture(name);
            let model = load(d.path(), &dev, DType::F32, Some(ExecutorChoice::Force(ExecutorKind::Grouped)));
            let rows = paged_rows(model.as_ref(), &dev, DType::F32, &g.input_ids, g.num_prompt);
            for (i, (got, want)) in rows.iter().zip(&g.logits).enumerate() {
                assert_logits_close(got, want, 1e-3, &format!("{name} cuda f32 row {i}"));
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_qwen2_moe_bf16() {
        cuda_golden_bf16("qwen2_moe");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_qwen3_moe_bf16() {
        cuda_golden_bf16("qwen3_moe");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_golden_olmoe_bf16() {
        cuda_golden_bf16("olmoe");
    }

    #[cfg(feature = "cuda")]
    fn assert_experts_cpu_resident(dir: &std::path::Path, dev: &Device, dtype: DType) {
        let _m = load(dir, dev, dtype, Some(ExecutorChoice::Force(ExecutorKind::Grouped)));
        let loaded = crate::serving::safetensors_loader::last_loaded_weight_devices();
        assert!(!loaded.is_empty());
        let mut n_experts = 0;
        for (name, d) in &loaded {
            if name.contains(".mlp.experts.") {
                n_experts += 1;
                assert!(d.is_cpu(), "{name} must stay CPU-resident, got {d:?}");
            } else {
                assert!(d.is_cuda(), "{name} should load on CUDA, got {d:?}");
            }
        }
        assert!(n_experts > 0);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn moe_experts_cpu_resident_on_cuda() {
        let Some(dev) = cuda_dev() else { return };
        let (d, _) = write_fixture("qwen3_moe");
        assert_experts_cpu_resident(d.path(), &dev, DType::BF16);
        // GPTQ: packed qweight/qzeros/scales/g_idx experts stay on the CPU too.
        let gd = tempfile::tempdir().unwrap();
        crate::serving::testing::tiny_qwen_moe::write_tiny_qwen_moe(
            gd.path(),
            &crate::serving::testing::tiny_qwen_moe::qwen3_moe_gptq_params(),
        )
        .unwrap();
        assert_experts_cpu_resident(gd.path(), &dev, DType::F16);
    }
}
