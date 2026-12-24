//! HuggingFace safetensors model loader.
//!
//! Loads model weights from HuggingFace safetensors format (`.safetensors` files)
//! instead of GGUF. This enables loading the thousands of models on HuggingFace Hub
//! that are published in safetensors format (the HF default since 2023).
//!
//! Usage:
//! ```ignore
//! // Point to a directory containing safetensors files + config.json
//! let model = load_model_from_safetensors("/path/to/model/", &device, quantization)?;
//! ```
//!
//! Supports Llama-family architectures (Llama, Mistral, Yi, Gemma) and explicit
//! Qwen2/2.5 and Qwen3/3.5 support with QKV biases and QK normalization.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;

use super::models::{ModelConfig, ModelRunner, RmsNorm, SwiGluMlp};
use super::models::attention::{precompute_rope, PagedAttentionLayer};
use super::models::ForwardContext;
use super::kernels::backend::{KernelBackend, RopeStyle};
use super::quantization::{MaybeQuantizedLinear, QuantizationMethod};

// ─── HuggingFace config.json ─────────────────────────────────────────────

/// GPTQ quantization configuration from `quantize_config.json`.
#[derive(Debug, serde::Deserialize)]
pub(crate) struct GptqConfig {
    pub(crate) bits: usize,
    pub(crate) group_size: usize,
    #[serde(default)]
    pub(crate) desc_act: bool,
    #[serde(default = "default_quant_method_gptq")]
    pub(crate) quant_method: String,
}

fn default_quant_method_gptq() -> String {
    "gptq".to_string()
}

/// AWQ quantization configuration from `quantize_config.json` or embedded in `config.json`.
#[derive(Debug, serde::Deserialize)]
pub(crate) struct AwqConfig {
    #[serde(alias = "w_bit")]
    pub(crate) bits: usize,
    #[serde(alias = "q_group_size")]
    pub(crate) group_size: usize,
    #[serde(default)]
    pub(crate) version: Option<String>,
}

/// Wrapper to parse the `quantization_config` field from HuggingFace `config.json`.
#[derive(Debug, serde::Deserialize)]
struct HfConfigWithQuantization {
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
}

/// Detect quantization method from a model directory.
///
/// Returns `Some((method, group_size, bits))` if a quantization config is found,
/// or `None` for non-quantized models.
///
/// Detection order:
/// 1. `quantize_config.json` in the model directory
/// 2. `quantization_config` embedded in `config.json`
///
/// # Errors
/// Returns an error if `desc_act=true` is detected (not supported).
pub(crate) fn detect_quant_config(
    model_dir: &Path,
) -> candle_core::Result<Option<(super::quantization::QuantizationMethod, usize, usize)>> {
    use super::quantization::QuantizationMethod;

    // 1. Try quantize_config.json first
    let qcfg_path = model_dir.join("quantize_config.json");
    if qcfg_path.exists() {
        let text = std::fs::read_to_string(&qcfg_path).map_err(|e| {
            candle_core::Error::Msg(format!(
                "Failed to read quantize_config.json: {e}"
            ))
        })?;
        let raw: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
            candle_core::Error::Msg(format!("Failed to parse quantize_config.json: {e}"))
        })?;

        let quant_method = raw
            .get("quant_method")
            .and_then(|v| v.as_str())
            .unwrap_or("gptq")
            .to_lowercase();

        match quant_method.as_str() {
            "gptq" => {
                let cfg: GptqConfig = serde_json::from_value(raw).map_err(|e| {
                    candle_core::Error::Msg(format!(
                        "Failed to parse GPTQ config in quantize_config.json: {e}"
                    ))
                })?;
                if cfg.desc_act {
                    return Err(candle_core::Error::Msg(
                        "GPTQ models with desc_act=true are not yet supported. \
                         Use a model quantized with desc_act=false."
                            .to_string(),
                    ));
                }
                return Ok(Some((QuantizationMethod::Gptq, cfg.group_size, cfg.bits)));
            }
            "awq" => {
                let cfg: AwqConfig = serde_json::from_value(raw).map_err(|e| {
                    candle_core::Error::Msg(format!(
                        "Failed to parse AWQ config in quantize_config.json: {e}"
                    ))
                })?;
                return Ok(Some((QuantizationMethod::Awq, cfg.group_size, cfg.bits)));
            }
            other => {
                tracing::warn!("Unknown quant_method in quantize_config.json: {other}, ignoring");
            }
        }
    }

    // 2. Fall back to config.json quantization_config
    let cfg_path = model_dir.join("config.json");
    if cfg_path.exists() {
        let text = std::fs::read_to_string(&cfg_path).map_err(|e| {
            candle_core::Error::Msg(format!("Failed to read config.json: {e}"))
        })?;
        let hf_cfg: HfConfigWithQuantization =
            serde_json::from_str(&text).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Failed to parse config.json for quantization_config: {e}"
                ))
            })?;

        if let Some(qcfg_val) = hf_cfg.quantization_config {
            let quant_method = qcfg_val
                .get("quant_method")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase();

            match quant_method.as_str() {
                "gptq" => {
                    let cfg: GptqConfig = serde_json::from_value(qcfg_val).map_err(|e| {
                        candle_core::Error::Msg(format!(
                            "Failed to parse embedded GPTQ config: {e}"
                        ))
                    })?;
                    if cfg.desc_act {
                        return Err(candle_core::Error::Msg(
                            "GPTQ models with desc_act=true are not yet supported. \
                             Use a model quantized with desc_act=false."
                                .to_string(),
                        ));
                    }
                    return Ok(Some((
                        QuantizationMethod::Gptq,
                        cfg.group_size,
                        cfg.bits,
                    )));
                }
                "awq" => {
                    let cfg: AwqConfig = serde_json::from_value(qcfg_val).map_err(|e| {
                        candle_core::Error::Msg(format!(
                            "Failed to parse embedded AWQ config: {e}"
                        ))
                    })?;
                    return Ok(Some((
                        QuantizationMethod::Awq,
                        cfg.group_size,
                        cfg.bits,
                    )));
                }
                _ => {
                    // Not a recognized quantization method — treat as non-quantized
                }
            }
        }
    }

    Ok(None)
}

/// Architecture detection from config.json.
///
/// Reads the `architectures` and `model_type` fields to determine which model
/// implementation to use.
///
/// This type is exposed publicly so the server crate can perform architecture
/// detection without re-reading config.json.
#[derive(Debug, Default, serde::Deserialize)]
pub struct HfArchitectureProbe {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: Option<String>,
}

/// Detected model architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    Llama,
    Phi3,
    Mistral,
    DeepSeekV2,
    /// Qwen2 and Qwen2.5 — Llama-compatible with QKV biases and optional sliding window.
    Qwen2,
    /// Qwen3 and Qwen3.5 — Llama-compatible with QKV biases, QK normalization, and optional sliding window.
    Qwen3,
    /// Qwen1.5-MoE / Qwen2-MoE: qkv bias, gated shared expert, softmax top-k router.
    Qwen2Moe,
    /// Qwen3-MoE (e.g. Qwen3-30B-A3B): per-head QK norm, no bias, no shared expert.
    Qwen3Moe,
    /// OLMoE: full-width QK norm, no bias, no shared expert.
    Olmoe,
    /// Standard BERT encoder (BertModel, RoBERTa, gte-small, etc.)
    Bert,
    /// NomicBert encoder (nomic-embed-text-v1.5) — custom RoPE+SwiGLU architecture.
    NomicBert,
}

/// What one [`ArchRule`] looks at. Arch patterns are matched against the
/// lowercased `architectures` entries, model-type patterns against the
/// lowercased `model_type`.
#[derive(Debug, Clone, Copy)]
enum ArchMatch {
    ArchContains(&'static str),
    ArchEquals(&'static str),
    ModelTypeEquals(&'static str),
    ModelTypeContains(&'static str),
}

/// Outcome of a matching rule.
#[derive(Debug, Clone, Copy)]
enum Detected {
    Arch(ModelArchitecture),
    /// Recognized but unsupported: fail the load with this reason.
    Reject(&'static str),
}

#[derive(Debug, Clone, Copy)]
struct ArchRule {
    on: ArchMatch,
    then: Detected,
}

const fn rule(on: ArchMatch, then: Detected) -> ArchRule {
    ArchRule { on, then }
}

const DELTANET: &str = "unsupported architecture (DeltaNet hybrid: linear-attention layers are not implemented)";

/// Ordered architecture rules; the first match wins. The table runs over every
/// `architectures` entry first (most reliable), then over `model_type`.
/// Specific rules (rejections, MoE variants) must come before the broad
/// `qwen2` / `qwen3` substring rules.
const ARCH_RULES: &[ArchRule] = {
    use ArchMatch::*;
    use Detected::{Arch, Reject};
    use ModelArchitecture as M;
    &[
        // ── Rejections (DeltaNet hybrids would otherwise load as dense Qwen3) ──
        // `Qwen3_5MoeForCausalLM`.to_lowercase() == "qwen3_5moeforcausallm".
        rule(ArchContains("qwen3_5moe"), Reject(DELTANET)),
        rule(ArchContains("qwen3next"), Reject(DELTANET)),
        rule(ModelTypeContains("qwen3_5_moe"), Reject(DELTANET)), // + qwen3_5_moe_text
        rule(ModelTypeEquals("qwen3_next"), Reject(DELTANET)),
        // ── MoE variants (before the dense qwen2/qwen3 substring rules) ──
        rule(ArchContains("qwen3moe"), Arch(M::Qwen3Moe)),
        rule(ArchContains("qwen2moe"), Arch(M::Qwen2Moe)),
        rule(ArchContains("olmoe"), Arch(M::Olmoe)),
        rule(ModelTypeEquals("qwen3_moe"), Arch(M::Qwen3Moe)),
        rule(ModelTypeEquals("qwen2_moe"), Arch(M::Qwen2Moe)),
        rule(ModelTypeEquals("olmoe"), Arch(M::Olmoe)),
        // MiMo (MiMoForCausalLM / "mimo") is Qwen2 + MTP layers (Phase 15-02);
        // the Qwen2 loader builds the MTP layers.
        rule(ArchContains("mimo"), Arch(M::Qwen2)),
        rule(ModelTypeEquals("mimo"), Arch(M::Qwen2)),
        // ── Existing rules, original order ──
        // NomicBert before Bert (more specific).
        rule(ArchContains("nomicbert"), Arch(M::NomicBert)),
        rule(ArchEquals("bertmodel"), Arch(M::Bert)),
        rule(ArchEquals("robertamodel"), Arch(M::Bert)),
        // Qwen3/3.5 before Qwen2 ("qwen3" doesn't contain "qwen2", kept for clarity).
        rule(ArchContains("qwen3"), Arch(M::Qwen3)),
        rule(ArchContains("qwen2"), Arch(M::Qwen2)),
        rule(ArchContains("phi3"), Arch(M::Phi3)),
        rule(ArchContains("phifor"), Arch(M::Phi3)),
        rule(ArchContains("deepseekv2"), Arch(M::DeepSeekV2)),
        rule(ArchContains("deepseekv3"), Arch(M::DeepSeekV2)),
        rule(ArchContains("mistral"), Arch(M::Mistral)),
        rule(ModelTypeEquals("nomic_bert"), Arch(M::NomicBert)),
        rule(ModelTypeEquals("nomicbert"), Arch(M::NomicBert)),
        rule(ModelTypeEquals("bert"), Arch(M::Bert)),
        rule(ModelTypeEquals("roberta"), Arch(M::Bert)),
        rule(ModelTypeEquals("qwen3"), Arch(M::Qwen3)),
        rule(ModelTypeEquals("qwen3_5"), Arch(M::Qwen3)),
        rule(ModelTypeEquals("qwen3.5"), Arch(M::Qwen3)),
        rule(ModelTypeEquals("qwen2"), Arch(M::Qwen2)),
        rule(ModelTypeEquals("qwen2_5"), Arch(M::Qwen2)),
        rule(ModelTypeEquals("qwen2.5"), Arch(M::Qwen2)),
        rule(ModelTypeContains("phi3"), Arch(M::Phi3)),
        rule(ModelTypeEquals("phi"), Arch(M::Phi3)),
        rule(ModelTypeContains("deepseek"), Arch(M::DeepSeekV2)),
        rule(ModelTypeContains("mistral"), Arch(M::Mistral)),
    ]
};

impl ModelArchitecture {
    /// Detect architecture from config.json fields; unsupported (rejected)
    /// architectures fall back to Llama. Loaders must use [`Self::detect_checked`].
    pub fn detect(architectures: &[String], model_type: Option<&str>) -> Self {
        Self::detect_checked(architectures, model_type).unwrap_or(Self::Llama)
    }

    /// Detect architecture via [`ARCH_RULES`]. Recognized-but-unsupported
    /// architectures are an error; anything unmatched defaults to Llama
    /// (Llama, Yi, Gemma, CodeLlama, ...).
    pub fn detect_checked(architectures: &[String], model_type: Option<&str>) -> Result<Self> {
        let decide = |name: &str, then: Detected| match then {
            Detected::Arch(a) => Ok(a),
            Detected::Reject(reason) => Err(candle_core::Error::Msg(format!(
                "unsupported architecture {name}: {reason}"
            ))),
        };
        for arch in architectures {
            let lower = arch.to_lowercase();
            for r in ARCH_RULES {
                let hit = match r.on {
                    ArchMatch::ArchContains(p) => lower.contains(p),
                    ArchMatch::ArchEquals(p) => lower == p,
                    _ => false,
                };
                if hit {
                    return decide(arch, r.then);
                }
            }
        }
        if let Some(mt) = model_type {
            let lower = mt.to_lowercase();
            for r in ARCH_RULES {
                let hit = match r.on {
                    ArchMatch::ModelTypeEquals(p) => lower == p,
                    ArchMatch::ModelTypeContains(p) => lower.contains(p),
                    _ => false,
                };
                if hit {
                    return decide(mt, r.then);
                }
            }
        }
        Ok(Self::Llama)
    }

    /// Returns true for encoder-only embedding models that don't use paged KV cache.
    pub fn is_embedding_only(&self) -> bool {
        matches!(self, Self::Bert | Self::NomicBert)
    }

    /// Mixture-of-experts architectures (experts stay CPU-resident at load on CUDA).
    pub fn is_moe(&self) -> bool {
        matches!(self, Self::DeepSeekV2 | Self::Qwen2Moe | Self::Qwen3Moe | Self::Olmoe)
    }
}

/// Minimal HuggingFace `config.json` for Llama-family models.
///
/// Also supports Qwen2/3-specific fields: `sliding_window`, `use_sliding_window`,
/// and `qk_norm` for QK normalization (Qwen3).
#[derive(Debug, serde::Deserialize)]
struct HfConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    num_hidden_layers: usize,
    vocab_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    /// Explicit head dimension (Qwen3 uses this when head_dim != hidden_size / num_heads).
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    model_type: Option<String>,
    /// Sliding window size (used by some Qwen2/3 and Mistral configs).
    #[serde(default)]
    sliding_window: Option<usize>,
    /// Whether sliding window attention is enabled (Qwen2.5, Qwen3).
    #[serde(default)]
    use_sliding_window: Option<bool>,
    /// Whether QK normalization is used (Qwen3 = true, applies per-head RMSNorm to Q and K).
    #[serde(default)]
    qk_norm: Option<bool>,
    /// Number of MTP ("nextn") layers (MiMo, DeepSeek-V3). 0 when absent.
    #[serde(default)]
    num_nextn_predict_layers: usize,
    /// Per-layer attention kind (Qwen3.5/3.6 hybrids list "linear_attention").
    #[serde(default)]
    layer_types: Option<Vec<String>>,
}

fn default_rms_norm_eps() -> f64 {
    1e-5
}

fn default_rope_theta() -> f64 {
    10000.0
}

impl HfConfig {
    fn head_size(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    fn max_seq_len(&self) -> usize {
        self.max_position_embeddings.unwrap_or(4096)
    }

    fn rope_dim(&self) -> usize {
        // Most Llama-family models use head_size as rope_dim
        self.head_size()
    }
}

// ─── Weight name mapping ─────────────────────────────────────────────────

/// Map HuggingFace weight names to our internal names.
///
/// HuggingFace Llama naming:
///   model.embed_tokens.weight
///   model.layers.{i}.self_attn.q_proj.weight
///   model.layers.{i}.self_attn.k_proj.weight
///   model.layers.{i}.self_attn.v_proj.weight
///   model.layers.{i}.self_attn.o_proj.weight
///   model.layers.{i}.mlp.gate_proj.weight
///   model.layers.{i}.mlp.down_proj.weight
///   model.layers.{i}.mlp.up_proj.weight
///   model.layers.{i}.input_layernorm.weight
///   model.layers.{i}.post_attention_layernorm.weight
///   model.norm.weight
///   lm_head.weight

// ─── Safetensors Llama model ──────────────────────────────────────────────

#[derive(Clone)]
struct SafetensorsLlamaLayer {
    attn_norm: RmsNorm,
    attn_q: MaybeQuantizedLinear,
    attn_k: MaybeQuantizedLinear,
    attn_v: MaybeQuantizedLinear,
    attn_output: MaybeQuantizedLinear,
    ffn_norm: RmsNorm,
    mlp: SwiGluMlp,
    attention: PagedAttentionLayer,
}

impl SafetensorsLlamaLayer {
    fn forward(&self, x: &Tensor, ctx: &ForwardContext, layer_idx: usize) -> Result<Tensor> {
        // Pre-norm attention (fused RMSNorm on CUDA)
        let residual = x;
        let x = self.attn_norm.forward_fused(x, ctx.backend)?;

        // QKV projections
        let q = self.attn_q.forward(&x)?;
        let k = self.attn_k.forward(&x)?;
        let v = self.attn_v.forward(&x)?;

        // Paged attention (includes RoPE + cache write + attention dispatch)
        let attn_out = self.attention.forward(&q, &k, &v, ctx, layer_idx)?;

        // Output projection
        let attn_proj = self.attn_output.forward(&attn_out)?;

        // Fused residual add + RMSNorm for MLP (eliminates intermediate tensor on CUDA)
        let (x, residual) = self.ffn_norm.forward_add_fused(&attn_proj, residual, ctx.backend)?;

        // MLP (fused SiLU+mul on CUDA) + residual
        let x = self.mlp.forward_fused(&x, ctx.backend)?;
        x + &residual
    }
}

pub struct SafetensorsLlamaModel {
    embed_table: Tensor,
    layers: Vec<SafetensorsLlamaLayer>,
    norm: RmsNorm,
    lm_head: MaybeQuantizedLinear,
    config: ModelConfig,
    /// `embed_table` is kept on the host (`LoadOptions::embeddings_on_host`).
    embeddings_on_host: bool,
}

impl ModelRunner for SafetensorsLlamaModel {
    fn graph_capture(&self) -> super::models::GraphCapture {
        if self.embeddings_on_host {
            return super::models::GraphCapture::Unsupported("embeddings on host");
        }
        super::models::graph_capture_for_linear(self.layers.first().map(|l| &l.attn_q))
    }

    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let all: Vec<usize> = (0..input_ids.dim(0)?).collect();
        self.forward_rows(input_ids, ctx, &all)
    }

    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: &[usize]) -> Result<Tensor> {
        // Residual stream runs in the projections' dtype (FP32 embeddings, DTYPE-04).
        let act_dtype = self.layers.first().and_then(|l| l.attn_q.compute_dtype());
        let mut hidden_states = crate::serving::models::embed_tokens(&self.embed_table, input_ids, act_dtype, ctx.backend)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden_states = layer.forward(&hidden_states, ctx, layer_idx)?;
        }

        // Final norm + lm_head only for the rows that are sampled (per-row ops).
        let hidden_states = crate::serving::models::select_rows(&hidden_states, logits_rows)?;
        let hidden_states = self.norm.forward_fused(&hidden_states, ctx.backend)?;
        self.lm_head.forward(&hidden_states)
    }

    fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let ids = input_ids.to_device(self.embed_table.device())?;
        let embeddings = self.embed_table.index_select(&ids, 0)?;
        embeddings.mean(0)
    }

    fn embedding_table(&self) -> Option<&Tensor> {
        Some(&self.embed_table)
    }

    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(SafetensorsLlamaModel {
            embed_table: self.embed_table.clone(),
            layers: self.layers.clone(),
            norm: self.norm.clone(),
            lm_head: self.lm_head.clone(),
            config: self.config.clone(),
            embeddings_on_host: self.embeddings_on_host,
        })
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

impl SafetensorsLlamaModel {
    /// Activate Marlin fused kernel for all GPTQ/AWQ layers.
    ///
    /// Iterates all quantized linear layers, sets their backend reference,
    /// and calls `reformat_for_marlin()` to convert weights to Marlin tile layout.
    ///
    /// Returns the number of layers successfully reformatted.
    /// `park_qweight` (`--weights-via-host`): see [`reformat_marlin`].
    fn activate_marlin(&mut self, backend: &Arc<dyn KernelBackend>, park_qweight: bool) -> Result<usize> {
        let mut marlin_count = 0;

        // Helper closure to process a single MaybeQuantizedLinear
        let mut process_linear = |linear: &mut MaybeQuantizedLinear| -> Result<()> {
            match linear {
                MaybeQuantizedLinear::Gptq(ref mut gptq) => {
                    gptq.backend = Some(Arc::clone(backend));
                    if reformat_marlin(gptq, backend, park_qweight)? {
                        marlin_count += 1;
                    }
                }
                MaybeQuantizedLinear::Awq(ref mut awq) => {
                    awq.inner_mut().backend = Some(Arc::clone(backend));
                    if reformat_marlin(awq.inner_mut(), backend, park_qweight)? {
                        marlin_count += 1;
                    }
                }
                _ => {}
            }
            Ok(())
        };

        for layer in &mut self.layers {
            process_linear(&mut layer.attn_q)?;
            process_linear(&mut layer.attn_k)?;
            process_linear(&mut layer.attn_v)?;
            process_linear(&mut layer.attn_output)?;
            // MLP projections are inside SwiGluMlp — access via the MaybeQuantizedLinear fields
            process_linear(&mut layer.mlp.gate)?;
            process_linear(&mut layer.mlp.down)?;
            process_linear(&mut layer.mlp.up)?;
        }

        // Also check lm_head (typically not quantized, but be thorough)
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

// ─── Safetensors Qwen model (Qwen2/2.5/3/3.5) ──────────────────────────

/// Single transformer layer for Qwen2/3 architectures.
///
/// Extends the Llama layer with:
/// - QKV biases (required by Qwen2 and Qwen3)
/// - Optional QK normalization (Qwen3 applies per-head RMSNorm to Q and K)
#[derive(Clone)]
struct SafetensorsQwenLayer {
    attn_norm: RmsNorm,
    attn_q: MaybeQuantizedLinear,
    attn_k: MaybeQuantizedLinear,
    attn_v: MaybeQuantizedLinear,
    attn_output: MaybeQuantizedLinear,
    /// QKV biases (Qwen2 and Qwen3 use biases on Q, K, V projections).
    attn_q_bias: Option<Tensor>,
    attn_k_bias: Option<Tensor>,
    attn_v_bias: Option<Tensor>,
    /// QK normalization (Qwen3: per-head RMSNorm on Q and K).
    attn_q_norm: Option<RmsNorm>,
    attn_k_norm: Option<RmsNorm>,
    ffn_norm: RmsNorm,
    mlp: SwiGluMlp,
    attention: PagedAttentionLayer,
}

impl SafetensorsQwenLayer {
    fn forward(&self, x: &Tensor, ctx: &ForwardContext, layer_idx: usize) -> Result<Tensor> {
        // Pre-norm attention (fused RMSNorm on CUDA)
        let residual = x;
        let x = self.attn_norm.forward_fused(x, ctx.backend)?;

        // QKV projections + biases
        let mut q = self.attn_q.forward(&x)?;
        let mut k = self.attn_k.forward(&x)?;
        let mut v = self.attn_v.forward(&x)?;
        // Backend bias add: candle's broadcast_add is not graph-capturable on CUDA.
        if let Some(ref bias) = self.attn_q_bias {
            q = ctx.backend.bias_add(&q, bias)?;
        }
        if let Some(ref bias) = self.attn_k_bias {
            k = ctx.backend.bias_add(&k, bias)?;
        }
        if let Some(ref bias) = self.attn_v_bias {
            v = ctx.backend.bias_add(&v, bias)?;
        }

        // Optional QK normalization (Qwen3): apply RMSNorm per-head to Q and K
        if let (Some(ref q_norm), Some(ref k_norm)) = (&self.attn_q_norm, &self.attn_k_norm) {
            let total_tokens = q.dims()[0];
            let num_q_heads = self.attention.num_heads;
            let num_kv_heads = self.attention.num_kv_heads;
            let head_size = self.attention.head_size;
            // Reshape to [total_tokens * num_heads, head_size], apply norm, reshape back
            q = q.reshape((total_tokens * num_q_heads, head_size))?;
            q = q_norm.forward(&q)?;
            q = q.reshape((total_tokens, num_q_heads * head_size))?;
            k = k.reshape((total_tokens * num_kv_heads, head_size))?;
            k = k_norm.forward(&k)?;
            k = k.reshape((total_tokens, num_kv_heads * head_size))?;
        }

        // Paged attention (includes RoPE + cache write + attention dispatch)
        let attn_out = self.attention.forward(&q, &k, &v, ctx, layer_idx)?;

        // Output projection
        let attn_proj = self.attn_output.forward(&attn_out)?;

        // Fused residual add + RMSNorm for MLP (eliminates intermediate tensor on CUDA)
        let (x, residual) = self.ffn_norm.forward_add_fused(&attn_proj, residual, ctx.backend)?;

        // MLP (fused SiLU+mul on CUDA) + residual
        let x = self.mlp.forward_fused(&x, ctx.backend)?;
        x + &residual
    }
}

/// Qwen2/3 model with paged attention support.
///
/// Reuses the Llama transformer architecture with additional support for:
/// - QKV biases (Qwen2 and Qwen3)
/// - QK normalization / per-head RMSNorm (Qwen3)
/// - Sliding window attention (some Qwen2.5/3 configs)
/// - Explicit `head_dim` (Qwen3 may differ from `hidden_size / num_heads`)
pub struct SafetensorsQwenModel {
    embed_table: Tensor,
    layers: Vec<SafetensorsQwenLayer>,
    norm: RmsNorm,
    lm_head: MaybeQuantizedLinear,
    config: ModelConfig,
    /// MTP layers (MiMo); KV at cache layer `num_layers + i`.
    mtp_layers: Vec<super::models::mtp::MtpLayer>,
    /// `embed_table` is kept on the host (`LoadOptions::embeddings_on_host`).
    embeddings_on_host: bool,
}

impl ModelRunner for SafetensorsQwenModel {
    fn graph_capture(&self) -> super::models::GraphCapture {
        if self.embeddings_on_host {
            return super::models::GraphCapture::Unsupported("embeddings on host");
        }
        super::models::graph_capture_for_linear(self.layers.first().map(|l| &l.attn_q))
    }

    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        Ok(self.forward_body(input_ids, ctx, None)?.0)
    }

    fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        ctx: &ForwardContext,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (logits, hidden) = self.forward_body(input_ids, ctx, None)?;
        Ok((logits, Some(hidden)))
    }

    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: &[usize]) -> Result<Tensor> {
        Ok(self.forward_body(input_ids, ctx, Some(logits_rows))?.0)
    }

    fn forward_with_hidden_rows(
        &self,
        input_ids: &Tensor,
        ctx: &ForwardContext,
        logits_rows: &[usize],
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (logits, hidden) = self.forward_body(input_ids, ctx, Some(logits_rows))?;
        Ok((logits, Some(hidden)))
    }

    fn num_mtp_layers(&self) -> usize {
        self.mtp_layers.len()
    }

    fn num_kv_layers(&self) -> usize {
        self.num_layers() + self.mtp_layers.len()
    }

    fn mtp_forward(
        &self,
        hidden: &Tensor,
        next_ids: &Tensor,
        ctx: &ForwardContext,
        mtp_idx: usize,
        logits_rows: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let layer = self.mtp_layers.get(mtp_idx).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "MTP layer {mtp_idx} requested but the model has {} MTP layers",
                self.mtp_layers.len()
            ))
        })?;
        let layer_idx = self.config.num_layers + mtp_idx;
        if ctx.kv_caches.len() <= layer_idx {
            candle_core::bail!(
                "MTP layer {mtp_idx} writes KV cache layer {layer_idx}, but only {} cache layers \
                 were allocated (allocate num_kv_layers() = {})",
                ctx.kv_caches.len(),
                self.num_kv_layers()
            );
        }
        let act_dtype = layer.compute_dtype();
        let emb = crate::serving::models::embed_tokens(&self.embed_table, next_ids, act_dtype, ctx.backend)?;
        let hidden = if hidden.dtype() != emb.dtype() { hidden.to_dtype(emb.dtype())? } else { hidden.clone() };
        // vLLM zeroes the token embedding for rows at position 0.
        let zero_mask = ctx
            .positions
            .ne(&ctx.positions.zeros_like()?)?
            .to_dtype(emb.dtype())?
            .unsqueeze(1)?;
        let out = layer.forward(&hidden, &emb, &zero_mask, ctx, layer_idx)?;
        let logits = if logits_rows.is_empty() {
            Tensor::zeros((0, self.config.vocab_size), DType::F32, out.device())?
        } else {
            let idx: Vec<u32> = logits_rows.iter().map(|&r| r as u32).collect();
            let idx = Tensor::new(idx.as_slice(), out.device())?;
            // MTP's own final_layernorm already ran; shared lm_head, NOT model.norm.
            self.lm_head.forward(&out.index_select(&idx, 0)?)?
        };
        Ok((logits, out))
    }

    fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let ids = input_ids.to_device(self.embed_table.device())?;
        let embeddings = self.embed_table.index_select(&ids, 0)?;
        embeddings.mean(0)
    }

    fn embedding_table(&self) -> Option<&Tensor> {
        Some(&self.embed_table)
    }

    fn k_proj_bias(&self, kv_layer: usize) -> Option<Tensor> {
        // Main layers, then MTP layers (KV at `num_layers + i`).
        if let Some(l) = self.layers.get(kv_layer) {
            // A K norm (Qwen3) rescales channels after the bias.
            if l.attn_k_norm.is_some() {
                return None;
            }
            // GPTQ/AWQ projections apply their own bias.
            return l.attn_k_bias.clone().or_else(|| l.attn_k.owned_bias().cloned());
        }
        self.mtp_layers.get(kv_layer.checked_sub(self.layers.len())?)?.k_bias.clone()
    }

    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(SafetensorsQwenModel {
            embed_table: self.embed_table.clone(),
            layers: self.layers.clone(),
            norm: self.norm.clone(),
            lm_head: self.lm_head.clone(),
            config: self.config.clone(),
            mtp_layers: self.mtp_layers.clone(),
            embeddings_on_host: self.embeddings_on_host,
        })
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

impl SafetensorsQwenModel {
    /// Shared forward body: `(logits, pre-final-norm hidden)`. With
    /// `logits_rows`, the final norm + lm_head run only on those rows; the
    /// hidden state is always every row (MTP consumes all of them).
    fn forward_body(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: Option<&[usize]>) -> Result<(Tensor, Tensor)> {
        // Residual stream runs in the projections' dtype (FP32 embeddings, DTYPE-04).
        let act_dtype = self.layers.first().and_then(|l| l.attn_q.compute_dtype());
        let mut hidden_states = crate::serving::models::embed_tokens(&self.embed_table, input_ids, act_dtype, ctx.backend)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden_states = layer.forward(&hidden_states, ctx, layer_idx)?;
        }

        let rows = crate::serving::models::maybe_select_rows(hidden_states.clone(), logits_rows)?;
        let normed = self.norm.forward_fused(&rows, ctx.backend)?;
        let logits = self.lm_head.forward(&normed)?;
        Ok((logits, hidden_states))
    }

    /// Activate Marlin fused kernel for all GPTQ/AWQ layers.
    /// `park_qweight` (`--weights-via-host`): see [`reformat_marlin`].
    fn activate_marlin(&mut self, backend: &Arc<dyn KernelBackend>, park_qweight: bool) -> Result<usize> {
        let mut marlin_count = 0;

        let mut process_linear = |linear: &mut MaybeQuantizedLinear| -> Result<()> {
            match linear {
                MaybeQuantizedLinear::Gptq(ref mut gptq) => {
                    gptq.backend = Some(Arc::clone(backend));
                    if reformat_marlin(gptq, backend, park_qweight)? {
                        marlin_count += 1;
                    }
                }
                MaybeQuantizedLinear::Awq(ref mut awq) => {
                    awq.inner_mut().backend = Some(Arc::clone(backend));
                    if reformat_marlin(awq.inner_mut(), backend, park_qweight)? {
                        marlin_count += 1;
                    }
                }
                _ => {}
            }
            Ok(())
        };

        for layer in &mut self.layers {
            process_linear(&mut layer.attn_q)?;
            process_linear(&mut layer.attn_k)?;
            process_linear(&mut layer.attn_v)?;
            process_linear(&mut layer.attn_output)?;
            process_linear(&mut layer.mlp.gate)?;
            process_linear(&mut layer.mlp.down)?;
            process_linear(&mut layer.mlp.up)?;
        }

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

// ─── Loading ─────────────────────────────────────────────────────────────

/// Load a tensor from the weight map, converting to the target dtype.
///
/// Casting rules:
/// - If the on-disk dtype already matches `dtype`, the tensor is returned as-is.
/// - If the tensor is stored as a different half-precision format (BF16 vs F16),
///   the cross-cast is skipped with an INFO log and the original dtype is kept,
///   except BF16 -> F16 on Metal (below).
/// - On Metal, a BF16 tensor requested as F16 is cast to F16. Metal serves F16
///   and refuses BF16 (MTL-03), so keeping BF16 weights made BF16 checkpoints
///   compute in BF16 while the engine reported "Serving dtype: F16" (22-04).
///   A weight that does not fit F16 (|x| > 65504) is an error naming `--dtype f32`.
/// - For all other cases (e.g. F32 → BF16), the cast is applied.
pub fn load_tensor(
    weights: &HashMap<String, Tensor>,
    name: &str,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let src = weights
        .get(name)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing weight: {name}")))?;
    if device.is_metal() && src.dtype() == DType::BF16 && dtype == DType::F16 {
        return metal_bf16_weight_to_f16(src, name, device);
    }
    let t = src.to_device(device)?;

    let current = t.dtype();
    if current == dtype {
        return Ok(t);
    }

    // Detect cross-cast between half-precision formats (BF16 ↔ F16).
    let is_half_precision = |d: DType| matches!(d, DType::F16 | DType::BF16);
    if is_half_precision(current) && is_half_precision(dtype) {
        tracing::info!(
            "Weight '{}' is already {:?} on disk; skipping cross-cast to {:?}",
            name, current, dtype,
        );
        return Ok(t);
    }

    t.to_dtype(dtype)
}

/// BF16 checkpoint weight -> F16 on a Metal device (see [`load_tensor`]).
/// The cast runs on the host copy (exact for every BF16 value inside the F16
/// range); the overflow check runs on the device.
fn metal_bf16_weight_to_f16(src: &Tensor, name: &str, device: &Device) -> Result<Tensor> {
    let host = if src.device().is_cpu() { src.clone() } else { src.to_device(&Device::Cpu)? };
    let t = host.to_dtype(DType::F16)?.to_device(device)?;
    let max = t.abs()?.max_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()?;
    if !max.is_finite() && host.to_dtype(DType::F32)?.abs()?.max_all()?.to_scalar::<f32>()?.is_finite() {
        candle_core::bail!(
            "weight '{name}' (BF16 on disk) overflows F16 (|x| > 65504); Metal serves F16 activations, use --dtype f32"
        );
    }
    Ok(t)
}

/// Load a tensor from the weight map, always returning it as FP32.
///
/// Use this for norm weights, embedding tables, and other parameters that
/// must remain in full precision regardless of the serving dtype.
pub fn load_tensor_fp32(
    weights: &HashMap<String, Tensor>,
    name: &str,
    device: &Device,
) -> Result<Tensor> {
    load_tensor(weights, name, device, DType::F32)
}

/// Load a weight as a MaybeQuantizedLinear.
pub fn load_linear(
    weights: &HashMap<String, Tensor>,
    name: &str,
    device: &Device,
    quantization: QuantizationMethod,
    dtype: DType,
) -> Result<MaybeQuantizedLinear> {
    let w = load_tensor(weights, name, device, dtype)?;
    let qmm = candle_core::quantized::QMatMul::Tensor(w);
    MaybeQuantizedLinear::from_qmatmul(qmm, quantization, device)
}

/// Load a raw tensor without dtype conversion (for packed int4 tensors).
fn load_raw_tensor(
    weights: &HashMap<String, Tensor>,
    name: &str,
    device: &Device,
) -> Result<Tensor> {
    weights
        .get(name)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing weight: {name}")))?
        .to_device(device)
}

/// True when the checkpoint stores GPTQ zero points in the v1 "zero - 1" convention.
///
/// Reads `checkpoint_format` from `quantize_config.json` (or the embedded
/// `quantization_config` in `config.json`); `gptq_v2` stores true zeros, everything
/// else (including absent) is v1.
pub(crate) fn gptq_zeros_are_offset(model_dir: &Path) -> bool {
    let read = |p: std::path::PathBuf| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
    };
    let fmt = read(model_dir.join("quantize_config.json"))
        .and_then(|v| v.get("checkpoint_format").and_then(|f| f.as_str().map(String::from)))
        .or_else(|| {
            read(model_dir.join("config.json")).and_then(|v| {
                v.get("quantization_config")?
                    .get("checkpoint_format")?
                    .as_str()
                    .map(String::from)
            })
        });
    !matches!(fmt.as_deref(), Some("gptq_v2"))
}

/// Add 1 to every packed 4-bit zero point (eight nibbles per 32-bit word).
///
/// v1 stored zeros are in 0..=14 so no nibble can carry into its neighbour.
pub(crate) fn gptq_zeros_add_one(qzeros: &Tensor) -> Result<Tensor> {
    let dev = qzeros.device().clone();
    let shape = qzeros.dims().to_vec();
    let flat = qzeros.to_device(&Device::Cpu)?.flatten_all()?;
    let (vals, was_i32): (Vec<u32>, bool) = match flat.dtype() {
        DType::U32 => (flat.to_vec1::<u32>()?, false),
        DType::I32 => (flat.to_vec1::<i32>()?.into_iter().map(|v| v as u32).collect(), true),
        other => {
            return Err(candle_core::Error::Msg(format!(
                "qzeros: expected U32 or I32, got {other:?}"
            )))
        }
    };
    let vals: Vec<u32> = vals.into_iter().map(|v| v.wrapping_add(0x1111_1111)).collect();
    let out = if was_i32 {
        let v: Vec<i32> = vals.into_iter().map(|v| v as i32).collect();
        Tensor::from_vec(v, shape, &Device::Cpu)?
    } else {
        Tensor::from_vec(vals, shape, &Device::Cpu)?
    };
    out.to_device(&dev)
}

/// Reinterpret an I32 packed-INT4 tensor as U32 (same bit pattern).
///
/// HF GPTQ/AWQ checkpoints store qweight/qzeros as torch int32; the reformat and
/// CUDA kernels require U32. U32 input is returned unchanged.
pub(crate) fn packed_to_u32(t: Tensor) -> Result<Tensor> {
    match t.dtype() {
        DType::I32 => {
            let dev = t.device().clone();
            let shape = t.dims().to_vec();
            let v: Vec<u32> = t
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<i32>()?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(&dev)
        }
        _ => Ok(t),
    }
}

/// Load a GPTQ quantized linear layer from HuggingFace safetensors format.
///
/// Maps the HF tensor naming convention:
/// - `{prefix}.qweight` → packed INT4 weights `[in_features/8, out_features]` as U32
/// - `{prefix}.qzeros`  → packed INT4 zero points
/// - `{prefix}.scales`  → per-group scale factors
/// - `{prefix}.bias`    → optional bias
///
fn load_gptq_linear(
    weights: &HashMap<String, Tensor>,
    prefix: &str,
    group_size: usize,
    device: &Device,
) -> Result<MaybeQuantizedLinear> {
    use super::quantization::GptqLinear;

    let qweight = packed_to_u32(load_raw_tensor(weights, &format!("{prefix}.qweight"), device)?)?;
    let qzeros = packed_to_u32(load_raw_tensor(weights, &format!("{prefix}.qzeros"), device)?)?;
    let scales = load_raw_tensor(weights, &format!("{prefix}.scales"), device)?;
    let bias = if weights.contains_key(&format!("{prefix}.bias")) {
        Some(load_raw_tensor(weights, &format!("{prefix}.bias"), device)?)
    } else {
        None
    };

    let layer = GptqLinear::from_parts(qweight, scales, qzeros, bias, group_size)?;
    Ok(MaybeQuantizedLinear::Gptq(layer))
}

/// AutoAWQ GEMM checkpoints pack `qweight` along the output dim (`[K, N/8]`),
/// GPTQ along the input dim (`[K/8, N]`); `scales` is `[G, N]` in both.
fn is_awq_gemm_layout(qweight: &Tensor, scales: &Tensor) -> bool {
    matches!((qweight.dims(), scales.dims()), ([_, qn], [_, n]) if qn * 8 == *n)
}

/// Load an AWQ quantized linear layer from HuggingFace safetensors format.
///
/// AutoAWQ (GEMM) checkpoints are converted to the GPTQ packing at load
/// (`awq_to_gptq_layout`: transposed packing axis and AWQ nibble order); the
/// dequant formula is then the same `(w - zero) * scale` with true zeros.
/// Tensors already in the GPTQ layout (`AwqLinear::from_float` round trips)
/// are taken as is.
fn load_awq_linear(
    weights: &HashMap<String, Tensor>,
    prefix: &str,
    group_size: usize,
    device: &Device,
) -> Result<MaybeQuantizedLinear> {
    use super::quantization::AwqLinear;

    let qweight = packed_to_u32(load_raw_tensor(weights, &format!("{prefix}.qweight"), device)?)?;
    let qzeros = packed_to_u32(load_raw_tensor(weights, &format!("{prefix}.qzeros"), device)?)?;
    let scales = load_raw_tensor(weights, &format!("{prefix}.scales"), device)?;
    let (qweight, qzeros) = if is_awq_gemm_layout(&qweight, &scales) {
        super::quantization::awq_to_gptq_layout(&qweight, &qzeros)?
    } else if qweight.dims().get(1) == scales.dims().get(1) {
        (qweight, qzeros)
    } else {
        return Err(candle_core::Error::Msg(format!(
            "{prefix}: AWQ qweight {:?} / scales {:?} match neither the AutoAWQ GEMM nor the GPTQ layout",
            qweight.dims(),
            scales.dims()
        )));
    };
    let bias = if weights.contains_key(&format!("{prefix}.bias")) {
        Some(load_raw_tensor(weights, &format!("{prefix}.bias"), device)?)
    } else {
        None
    };

    let layer = AwqLinear::from_parts(qweight, scales, qzeros, bias, group_size)?;
    Ok(MaybeQuantizedLinear::Awq(layer))
}

/// Load `{prefix}` as packed GPTQ/AWQ when `{prefix}.qweight` exists, else as
/// the dense `{prefix}.weight` (with `quantization` applied at load, as
/// `load_linear` does).
///
/// Handles per-module quantization in MoE checkpoints (quantized routers in some
/// GPTQ exports, dense routers in others). The group size is inferred from the
/// tensor shapes (`in_features / num_groups`), so callers need no config.
/// `quantization == Awq` selects AWQ for packed tensors; anything else GPTQ.
pub(crate) fn load_proj_auto(
    weights: &HashMap<String, Tensor>,
    prefix: &str,
    device: &Device,
    quantization: QuantizationMethod,
    dtype: DType,
) -> Result<MaybeQuantizedLinear> {
    let qweight_name = format!("{prefix}.qweight");
    if let Some(qweight) = weights.get(&qweight_name) {
        let scales = weights.get(&format!("{prefix}.scales")).ok_or_else(|| {
            candle_core::Error::Msg(format!("missing weight: {prefix}.scales"))
        })?;
        let rows = qweight.dims().first().copied().unwrap_or(0);
        let in_features = if quantization == QuantizationMethod::Awq && is_awq_gemm_layout(qweight, scales) {
            rows // AutoAWQ GEMM: [K, N/8]
        } else {
            rows * 8
        };
        let num_groups = scales.dims().first().copied().unwrap_or(0);
        if num_groups == 0 || in_features % num_groups != 0 {
            return Err(candle_core::Error::Msg(format!(
                "{prefix}: cannot infer group size (in_features {in_features}, {num_groups} groups)"
            )));
        }
        let group_size = in_features / num_groups;
        return match quantization {
            QuantizationMethod::Awq => load_awq_linear(weights, prefix, group_size, device),
            _ => load_gptq_linear(weights, prefix, group_size, device),
        };
    }
    load_linear(weights, &format!("{prefix}.weight"), device, quantization, dtype)
}

/// Marlin repack of one GPTQ/AWQ layer. With `park` (`--weights-via-host`,
/// 15-07) the original packed `qweight` moves to the host before the tile is
/// uploaded (see `GptqLinear::reformat_for_marlin_parked`): the device copy is
/// dead weight once Marlin is active (half the INT4 VRAM on a 7B). Default
/// loads keep both copies, as before.
fn reformat_marlin(
    g: &mut super::quantization::GptqLinear,
    backend: &Arc<dyn KernelBackend>,
    park: bool,
) -> Result<bool> {
    if park {
        g.reformat_for_marlin_parked(backend.as_ref())
    } else {
        g.reformat_for_marlin(backend.as_ref())
    }
}

/// Per-prefix GPTQ/FP detection inside one checkpoint (15-07): `{prefix}.qweight`
/// present -> packed GPTQ/AWQ (group size inferred, as [`load_proj_auto`]);
/// absent -> the dense `{prefix}.weight` in `fp_dtype`, unquantized. MiMo GPTQ
/// exports keep the MTP block (and lm_head) FP16 next to INT4 decoder layers.
pub(crate) fn load_linear_auto(
    weights: &HashMap<String, Tensor>,
    prefix: &str,
    device: &Device,
    quantization: QuantizationMethod,
    fp_dtype: DType,
) -> Result<MaybeQuantizedLinear> {
    if weights.contains_key(&format!("{prefix}.qweight")) {
        load_proj_auto(weights, prefix, device, quantization, fp_dtype)
    } else {
        load_linear(weights, &format!("{prefix}.weight"), device, QuantizationMethod::None, fp_dtype)
    }
}

/// Load the embedding table (FP32, DTYPE-04) on the device, or on the host
/// under [`LoadOptions::embeddings_on_host`].
fn load_embed_table(
    weights: &HashMap<String, Tensor>,
    device: &Device,
    options: &LoadOptions,
) -> Result<Tensor> {
    let dev = if options.embeddings_on_host { &Device::Cpu } else { device };
    if options.embeddings_on_host {
        tracing::info!("--embeddings-on-host: embed_tokens stays on the CPU (FP32); CUDA graphs disabled");
    }
    load_tensor_fp32(weights, "model.embed_tokens.weight", dev)
}

/// Output projection.
///
/// - `lm_head.qweight` present: packed GPTQ/AWQ (Marlin-activated with the layers).
/// - Untied `lm_head.weight` stored F16/BF16 with a half serving dtype and
///   `half` (`--half-lm-head`, 15-07): kept in half precision. This narrows
///   DTYPE-04 for untied heads only, opt-in: an FP32 copy of a 150k-vocab head
///   costs 2.5 GB at hidden 4096, which keeps 7B GPTQ models off 6 GB cards.
///   Embeddings and norms stay FP32. The logits come out in the head's dtype
///   (the engine converts rows to F32); BF16 logits tie exactly more often.
/// - Anything else (default, F32 on disk or F32 serving): FP32 as before.
/// - Tied: shares the FP32 embedding table (a device copy when the table is on
///   the host).
fn load_lm_head(
    weights: &HashMap<String, Tensor>,
    embed_table: &Tensor,
    device: &Device,
    quantization: QuantizationMethod,
    serving_dtype: DType,
    half: bool,
) -> Result<MaybeQuantizedLinear> {
    let is_half = |d: DType| matches!(d, DType::F16 | DType::BF16);
    if weights.contains_key("lm_head.qweight") {
        return load_linear_auto(weights, "lm_head", device, quantization, serving_dtype);
    }
    if let Some(w) = weights.get("lm_head.weight") {
        let dtype = if half && is_half(w.dtype()) && is_half(serving_dtype) { serving_dtype } else { DType::F32 };
        return load_linear(weights, "lm_head.weight", device, QuantizationMethod::None, dtype);
    }
    let table = if embed_table.device().same_device(device) {
        embed_table.clone()
    } else {
        embed_table.to_device(device)?
    };
    let qmm = candle_core::quantized::QMatMul::Tensor(table);
    MaybeQuantizedLinear::from_qmatmul(qmm, QuantizationMethod::None, device)
}

/// Routed-expert weight of a MoE checkpoint (`model.layers.{i}.mlp.experts.{e}.*`).
/// Shared experts (`mlp.shared_expert(s).*`) and routers (`mlp.gate.*`) do not match.
pub(crate) fn is_routed_expert_tensor(name: &str) -> bool {
    name.contains(".mlp.experts.")
}

#[cfg(test)]
thread_local! {
    static LOADED_DEVICES: std::cell::RefCell<Vec<(String, Device)>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn record_loaded_devices(weights: &HashMap<String, Tensor>) {
    let v = weights.iter().map(|(n, t)| (n.clone(), t.device().clone())).collect();
    LOADED_DEVICES.with(|d| *d.borrow_mut() = v);
}

/// Test hook: `(name, device)` of every weights-map entry of the most recent
/// load on this thread, as loaded (before any model constructor ran).
#[cfg(test)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn last_loaded_weight_devices() -> Vec<(String, Device)> {
    LOADED_DEVICES.with(|d| d.borrow().clone())
}

/// Load a model from a directory containing safetensors files and config.json.
///
/// The directory should contain:
/// - `config.json` — HuggingFace model config
/// - `*.safetensors` — model weight files (one or more shards)
///
/// If a kernel backend is provided and the device is CUDA, Marlin fused kernels
/// will be activated for all GPTQ/AWQ layers (reformatting weights to tile layout).
///
/// Returns a boxed `ModelRunner` for use with the serving engine.
pub fn load_model_from_safetensors(
    model_dir: &Path,
    device: &Device,
    quantization: QuantizationMethod,
    serving_dtype: DType,
) -> Result<Box<dyn ModelRunner>> {
    load_model_from_safetensors_with_backend(model_dir, device, quantization, None, serving_dtype)
}

/// Load a model from safetensors with an optional kernel backend for Marlin activation.
pub fn load_model_from_safetensors_with_backend(
    model_dir: &Path,
    device: &Device,
    quantization: QuantizationMethod,
    kernel_backend: Option<Arc<dyn KernelBackend>>,
    serving_dtype: DType,
) -> Result<Box<dyn ModelRunner>> {
    load_model_from_safetensors_with_moe_choice(model_dir, device, quantization, kernel_backend, serving_dtype, None)
}

/// [`load_model_from_safetensors_with_backend`] with an explicit MoE executor
/// choice for Qwen-MoE/OLMoE (`None` = `CRABINFER_MOE_EXECUTOR`, unset = Auto).
/// Tests use it to force an executor without touching the process env.
pub fn load_model_from_safetensors_with_moe_choice(
    model_dir: &Path,
    device: &Device,
    quantization: QuantizationMethod,
    kernel_backend: Option<Arc<dyn KernelBackend>>,
    serving_dtype: DType,
    moe_choice: Option<super::models::moe::ExecutorChoice>,
) -> Result<Box<dyn ModelRunner>> {
    load_model_inner(model_dir, device, quantization, kernel_backend, serving_dtype, moe_choice, &LoadOptions::default())
}

/// Load options beyond the classic arguments.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Expert offload (Phase 14): routed experts of a sym-GPTQ MoE checkpoint go
    /// to the host arena instead of the device. `None` = the normal load.
    pub offload: Option<super::expert_offload::OffloadConfig>,
    /// `--weights-via-host` (15-07): stage every safetensors tensor on the host
    /// and upload it as each layer is built, so peak VRAM during load is about
    /// the final weight VRAM (no all-tensors-on-device map next to the cast /
    /// repacked copies). Host RAM peaks at about the checkpoint size.
    pub weights_via_host: bool,
    /// `--embeddings-on-host` (15-07): keep `embed_tokens` on the CPU
    /// (index_select on the host, upload `[n_tokens, H]`). The model then
    /// reports `GraphCapture::Unsupported` (the lookup syncs with the host).
    /// A tied lm_head still gets its own device copy.
    pub embeddings_on_host: bool,
    /// `--half-lm-head` (15-07): keep an untied F16/BF16 `lm_head` in half
    /// precision under a half serving dtype instead of the FP32 copy (DTYPE-04).
    /// Saves vocab*hidden*2 bytes (1.24 GB at 151680 x 4096); logits come out
    /// half, so exact top-2 ties appear (~2% of greedy positions on MiMo-7B BF16).
    pub half_lm_head: bool,
}

/// [`load_model_from_safetensors_with_backend`] with [`LoadOptions`].
pub fn load_model_from_safetensors_with_options(
    model_dir: &Path,
    device: &Device,
    quantization: QuantizationMethod,
    kernel_backend: Option<Arc<dyn KernelBackend>>,
    serving_dtype: DType,
    options: &LoadOptions,
) -> Result<Box<dyn ModelRunner>> {
    load_model_inner(model_dir, device, quantization, kernel_backend, serving_dtype, None, options)
}

fn load_model_inner(
    model_dir: &Path,
    device: &Device,
    quantization: QuantizationMethod,
    kernel_backend: Option<Arc<dyn KernelBackend>>,
    serving_dtype: DType,
    moe_choice: Option<super::models::moe::ExecutorChoice>,
    options: &LoadOptions,
) -> Result<Box<dyn ModelRunner>> {
    // ── Read config.json ──
    let config_path = model_dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path).map_err(|e| {
        candle_core::Error::Msg(format!(
            "Failed to read {}: {e}",
            config_path.display()
        ))
    })?;
    // ── Detect model architecture (before any tensor is loaded: rejections fail
    // fast, and MoE expert residency below depends on it) ──
    let arch_probe: HfArchitectureProbe = serde_json::from_str(&config_text).map_err(|e| {
        candle_core::Error::Msg(format!("Failed to parse config.json architectures: {e}"))
    })?;
    let architecture = ModelArchitecture::detect_checked(
        &arch_probe.architectures,
        arch_probe.model_type.as_deref(),
    )?;
    tracing::info!("Detected model architecture: {:?}", architecture);

    let hf_config: HfConfig = serde_json::from_str(&config_text).map_err(|e| {
        candle_core::Error::Msg(format!("Failed to parse config.json: {e}"))
    })?;

    tracing::info!(
        "HF config: hidden={} heads={} kv_heads={} layers={} vocab={} model_type={:?}",
        hf_config.hidden_size,
        hf_config.num_attention_heads,
        hf_config.num_kv_heads(),
        hf_config.num_hidden_layers,
        hf_config.vocab_size,
        hf_config.model_type,
    );

    // ── Auto-detect quantization from model directory ──
    // If caller passes None/auto, detect from quantize_config.json or config.json.
    // If caller passes an explicit method, use it (but still read group_size from config).
    let (effective_quantization, quant_group_size) = match detect_quant_config(model_dir)? {
        Some((detected_method, group_size, bits)) => {
            // Use caller's override if explicitly set; else use auto-detected method
            let method = if quantization != QuantizationMethod::None {
                quantization
            } else {
                detected_method
            };
            tracing::info!(
                "Detected {} quantization: bits={bits}, group_size={group_size}",
                method,
            );
            (method, group_size)
        }
        None => {
            // No quantization config found — use what the caller passed
            (quantization, 128)
        }
    };

    // ── Determine weight dtype ──
    // Quantized models (GPTQ/AWQ) have their own packed format — dtype casting
    // would corrupt the packed INT4/INT8 data. Always use F32 for those.
    let weight_dtype = match effective_quantization {
        QuantizationMethod::None | QuantizationMethod::Int8WeightOnly | QuantizationMethod::Fp8 => {
            serving_dtype
        }
        QuantizationMethod::Gptq | QuantizationMethod::Awq => DType::F32,
    };

    tracing::info!(
        "Loading model weights in {:?} (quantization: {})",
        weight_dtype, effective_quantization,
    );

    // ── Find and load safetensors files ──
    let mut st_files: Vec<std::path::PathBuf> = std::fs::read_dir(model_dir)
        .map_err(|e| candle_core::Error::Msg(format!("Failed to read dir: {e}")))?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    st_files.sort();

    if st_files.is_empty() {
        return Err(candle_core::Error::Msg(format!(
            "No .safetensors files found in {}",
            model_dir.display()
        )));
    }

    tracing::info!("Loading {} safetensors file(s)...", st_files.len());

    // ── Expert offload branch (Phase 14): chosen from config.json alone, before any
    // tensor is read; the all-tensors loop below never runs for it. ──
    if let Some(off) = options.offload.as_ref() {
        return load_offloaded_moe(OffloadLoad {
            model_dir,
            device,
            config_text: &config_text,
            architecture,
            quantization: effective_quantization,
            group_size: quant_group_size,
            weight_dtype,
            kernel_backend,
            st_files: &st_files,
            cfg: off,
        });
    }

    // Use candle's MmapedSafetensors for efficient memory-mapped loading
    // SAFETY: memory-mapped files remain valid for the duration of model use
    let tensors = if st_files.len() == 1 {
        unsafe { candle_core::safetensors::MmapedSafetensors::new(&st_files[0])? }
    } else {
        unsafe { candle_core::safetensors::MmapedSafetensors::multi(&st_files)? }
    };

    // Load tensors into a HashMap. When the target device is CUDA, load I32/I16
    // tensors directly to GPU (candle fork now has const_set_i32/i16 kernels from
    // Plan 01). Non-CUDA builds or other dtypes load to CPU first.
    //
    // MoE on CUDA: routed expert tensors (`*.mlp.experts.*`) stay on the CPU,
    // whatever the quantization. The executor uploads them exactly once (stacked
    // or per expert) and this map is dropped after construction, so per-expert
    // GPU copies here would coexist with the executor's copy (~2x expert VRAM).
    let experts_on_cpu = device.is_cuda() && architecture.is_moe();
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    if options.weights_via_host {
        tracing::info!("--weights-via-host: staging safetensors on the host, uploading per tensor at layer construction");
    }
    for (name, _view) in tensors.tensors() {
        let tensor = if options.weights_via_host || (experts_on_cpu && is_routed_expert_tensor(&name)) {
            tensors.load(&name, &Device::Cpu)?
        } else if device.is_cuda() {
            // Direct GPU loading — no CPU roundtrip (requires I32/I16 CUDA kernels from Plan 01)
            match tensors.load(&name, device) {
                Ok(t) => t,
                Err(e) => {
                    // Fallback to CPU load + transfer if direct GPU loading fails for any tensor
                    tracing::debug!(
                        "Direct GPU load failed for tensor '{}', falling back to CPU: {e}",
                        name
                    );
                    tensors.load(&name, &Device::Cpu)?
                }
            }
        } else {
            tensors.load(&name, &Device::Cpu)?
        };
        weights.insert(name, tensor);
    }

    tracing::info!("Loaded {} tensors from safetensors", weights.len());
    #[cfg(test)]
    record_loaded_devices(&weights);

    // ── GPTQ v1 zero-point convention ──
    // AutoGPTQ / GPTQModel "gptq" (v1) checkpoints store `zero - 1` in qzeros; the
    // dequant kernels here (CPU, CUDA, Marlin repack) use `(w - zero) * scale` with
    // the true zero. Normalize once at load so every backend sees true zeros.
    if effective_quantization == QuantizationMethod::Gptq && gptq_zeros_are_offset(model_dir) {
        let mut fixed = 0usize;
        for (name, t) in weights.iter_mut() {
            if name.ends_with(".qzeros") {
                *t = gptq_zeros_add_one(t)?;
                fixed += 1;
            }
        }
        tracing::info!("GPTQ v1 checkpoint: normalized zero points (+1) for {fixed} layers");
    }

    // ── Host-staged packed INT4 (15-07): reinterpret torch-int32 qweight/qzeros
    // as U32 on the host, so `load_gptq_linear` uploads each once instead of
    // I32 upload + device->host->device round trip per tensor. ──
    if options.weights_via_host {
        for (name, t) in weights.iter_mut() {
            if t.dtype() == DType::I32 && (name.ends_with(".qweight") || name.ends_with(".qzeros")) {
                *t = packed_to_u32(t.clone())?;
            }
        }
    }

    // ── Dispatch to architecture-specific loader ──
    match architecture {
        ModelArchitecture::Bert => {
            let model = super::models::bert::BertEmbeddingRunner::from_safetensors(
                model_dir, device, weight_dtype,
            )?;
            return Ok(Box::new(model));
        }
        ModelArchitecture::NomicBert => {
            let model = super::models::bert::NomicBertRunner::from_safetensors(
                model_dir, device, weight_dtype,
            )?;
            return Ok(Box::new(model));
        }
        ModelArchitecture::Phi3 => {
            let phi3_config: super::models::phi3::Phi3Config =
                serde_json::from_str(&config_text).map_err(|e| {
                    candle_core::Error::Msg(format!("Failed to parse Phi-3 config: {e}"))
                })?;
            let mut model = super::models::phi3::SafetensorsPhi3Model::from_safetensors(
                &phi3_config,
                &weights,
                device,
                effective_quantization,
                weight_dtype,
            )?;

            // Activate Marlin fused kernels for GPTQ/AWQ layers on CUDA
            if device.is_cuda() {
                if let Some(ref backend) = kernel_backend {
                    let marlin_count = model.activate_marlin(backend)?;
                    if marlin_count > 0 {
                        tracing::info!(
                            "Activated Marlin fused kernel for {marlin_count} quantized layers"
                        );
                    }
                }
            }

            return Ok(Box::new(model));
        }
        ModelArchitecture::Mistral => {
            let mistral_config: super::models::mistral::MistralConfig =
                serde_json::from_str(&config_text).map_err(|e| {
                    candle_core::Error::Msg(format!("Failed to parse Mistral config: {e}"))
                })?;
            let mut model = super::models::mistral::SafetensorsMistralModel::from_safetensors(
                &mistral_config,
                &weights,
                device,
                effective_quantization,
                weight_dtype,
            )?;

            // Activate Marlin fused kernels for GPTQ/AWQ layers on CUDA
            if device.is_cuda() {
                if let Some(ref backend) = kernel_backend {
                    let marlin_count = model.activate_marlin(backend)?;
                    if marlin_count > 0 {
                        tracing::info!(
                            "Activated Marlin fused kernel for {marlin_count} quantized layers"
                        );
                    }
                }
            }

            return Ok(Box::new(model));
        }
        ModelArchitecture::DeepSeekV2 => {
            let ds_config: super::models::deepseek::DeepSeekConfig =
                serde_json::from_str(&config_text).map_err(|e| {
                    candle_core::Error::Msg(format!("Failed to parse DeepSeek config: {e}"))
                })?;
            let mut model = super::models::deepseek::SafetensorsDeepSeekModel::from_safetensors(
                &ds_config,
                &weights,
                device,
                effective_quantization,
                weight_dtype,
            )?;

            // Activate Marlin fused kernels for GPTQ/AWQ layers on CUDA
            if device.is_cuda() {
                if let Some(ref backend) = kernel_backend {
                    let marlin_count = model.activate_marlin(backend)?;
                    if marlin_count > 0 {
                        tracing::info!(
                            "Activated Marlin fused kernel for {marlin_count} quantized layers"
                        );
                    }
                }
            }

            return Ok(Box::new(model));
        }
        ModelArchitecture::Qwen2Moe | ModelArchitecture::Qwen3Moe | ModelArchitecture::Olmoe => {
            use super::models::qwen_moe::{QwenMoeConfig, QwenMoeVariant, SafetensorsQwenMoeModel};
            let cfg: QwenMoeConfig = serde_json::from_str(&config_text).map_err(|e| {
                candle_core::Error::Msg(format!("Failed to parse {architecture:?} config: {e}"))
            })?;
            let variant = QwenMoeVariant::from_architecture(architecture)?;
            let mut model = match moe_choice {
                Some(choice) => SafetensorsQwenMoeModel::from_safetensors_with_choice(
                    variant, &cfg, &weights, device, effective_quantization, weight_dtype, choice,
                )?,
                None => SafetensorsQwenMoeModel::from_safetensors(
                    variant, &cfg, &weights, device, effective_quantization, weight_dtype,
                )?,
            };
            if device.is_cuda() {
                if let Some(ref backend) = kernel_backend {
                    let marlin_count = model.activate_marlin(backend)?;
                    if marlin_count > 0 {
                        tracing::info!("Activated Marlin fused kernel for {marlin_count} quantized layers");
                    }
                }
            }
            return Ok(Box::new(model));
        }
        ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3 => {
            if hf_config
                .layer_types
                .as_ref()
                .map_or(false, |t| t.iter().any(|l| l == "linear_attention"))
            {
                candle_core::bail!(
                    "unsupported architecture: hybrid linear_attention (Qwen3.5/3.6 Gated DeltaNet) \
                     is not supported"
                );
            }
            let is_qwen3 = architecture == ModelArchitecture::Qwen3;
            let variant_name = if is_qwen3 { "Qwen3" } else { "Qwen2" };
            let has_qk_norm = is_qwen3 || hf_config.qk_norm.unwrap_or(false);

            tracing::info!(
                "Loading {} model (biases=true, qk_norm={}, sliding_window={:?})",
                variant_name,
                has_qk_norm,
                hf_config.sliding_window,
            );

            let num_heads = hf_config.num_attention_heads;
            let num_kv_heads = hf_config.num_kv_heads();
            let head_size = hf_config.head_size();
            let hidden_size = hf_config.hidden_size;
            let rope_dim = hf_config.rope_dim();
            let max_seq_len = hf_config.max_seq_len();
            let rms_norm_eps = hf_config.rms_norm_eps;
            let rope_theta = hf_config.rope_theta as f32;

            let model_config = ModelConfig {
                hidden_size,
                intermediate_size: hf_config.intermediate_size,
                num_heads,
                num_kv_heads,
                num_layers: hf_config.num_hidden_layers,
                head_size,
                vocab_size: hf_config.vocab_size,
                rms_norm_eps,
                rope_theta,
                rope_dim,
                max_seq_len,
            };

            // Load embeddings (always FP32 — norm/embed preservation per DTYPE-04)
            let embed_table = load_embed_table(&weights, device, options)?;

            // Output projection (see load_lm_head: untied half heads stay half under --half-lm-head)
            let lm_head = load_lm_head(&weights, &embed_table, device, effective_quantization, serving_dtype, options.half_lm_head)?;

            // Final norm (always FP32)
            let norm_weight = load_tensor_fp32(&weights, "model.norm.weight", device)?;
            let norm = RmsNorm { weight: norm_weight, eps: rms_norm_eps as f32 };

            // Precompute shared RoPE tables
            let (rope_cos, rope_sin) = precompute_rope(rope_dim, rope_theta, max_seq_len, device)?;

            // Build linear layer loader — projection weights cast to weight_dtype
            let load_proj = |weights: &HashMap<String, Tensor>, prefix: &str| -> Result<MaybeQuantizedLinear> {
                match effective_quantization {
                    QuantizationMethod::Gptq => load_gptq_linear(weights, prefix, quant_group_size, device),
                    QuantizationMethod::Awq => load_awq_linear(weights, prefix, quant_group_size, device),
                    other => load_linear(weights, &format!("{prefix}.weight"), device, other, weight_dtype),
                }
            };

            // Load transformer layers
            let mut layers = Vec::with_capacity(hf_config.num_hidden_layers);
            for i in 0..hf_config.num_hidden_layers {
                let prefix = format!("model.layers.{i}");

                // Norm weights are always FP32 (DTYPE-04)
                let attn_norm_weight = load_tensor_fp32(
                    &weights,
                    &format!("{prefix}.input_layernorm.weight"),
                    device,
                )?;
                let attn_norm = RmsNorm {
                    weight: attn_norm_weight,
                    eps: rms_norm_eps as f32,
                };

                let attn_q = load_proj(&weights, &format!("{prefix}.self_attn.q_proj"))?;
                let attn_k = load_proj(&weights, &format!("{prefix}.self_attn.k_proj"))?;
                let attn_v = load_proj(&weights, &format!("{prefix}.self_attn.v_proj"))?;
                let attn_output = load_proj(&weights, &format!("{prefix}.self_attn.o_proj"))?;

                // QKV biases (Qwen2 and Qwen3 both use them) — stored in the
                // projections' compute dtype so the bias add matches q/k/v.
                // GPTQ/AWQ linears already load and apply `{prefix}.bias`; adding it
                // here as well would apply the bias twice.
                let bias_dtype = attn_q.compute_dtype().unwrap_or(DType::F32);
                let load_bias = |proj: &MaybeQuantizedLinear, name: &str| -> Result<Option<Tensor>> {
                    if proj.owns_bias() {
                        return Ok(None);
                    }
                    weights
                        .get(&format!("{prefix}.self_attn.{name}.bias"))
                        .map(|t| t.to_device(device).and_then(|t| t.to_dtype(bias_dtype)))
                        .transpose()
                };
                let attn_q_bias = load_bias(&attn_q, "q_proj")?;
                let attn_k_bias = load_bias(&attn_k, "k_proj")?;
                let attn_v_bias = load_bias(&attn_v, "v_proj")?;

                // QK normalization (Qwen3 only) — always FP32
                let (attn_q_norm, attn_k_norm) = if has_qk_norm {
                    let q_norm_w = weights
                        .get(&format!("{prefix}.self_attn.q_norm.weight"))
                        .map(|t| t.to_device(device).and_then(|t| t.to_dtype(DType::F32)))
                        .transpose()?;
                    let k_norm_w = weights
                        .get(&format!("{prefix}.self_attn.k_norm.weight"))
                        .map(|t| t.to_device(device).and_then(|t| t.to_dtype(DType::F32)))
                        .transpose()?;
                    (
                        q_norm_w.map(|w| RmsNorm { weight: w, eps: rms_norm_eps as f32 }),
                        k_norm_w.map(|w| RmsNorm { weight: w, eps: rms_norm_eps as f32 }),
                    )
                } else {
                    (None, None)
                };

                // FFN norm — always FP32
                let ffn_norm_weight = load_tensor_fp32(
                    &weights,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    device,
                )?;
                let ffn_norm = RmsNorm {
                    weight: ffn_norm_weight,
                    eps: rms_norm_eps as f32,
                };

                let gate = load_proj(&weights, &format!("{prefix}.mlp.gate_proj"))?;
                let down = load_proj(&weights, &format!("{prefix}.mlp.down_proj"))?;
                let up = load_proj(&weights, &format!("{prefix}.mlp.up_proj"))?;
                let mlp = SwiGluMlp::new(gate, down, up);

                let attention = PagedAttentionLayer::with_rope(
                    num_heads,
                    num_kv_heads,
                    head_size,
                    rope_cos.clone(),
                    rope_sin.clone(),
                    RopeStyle::Neox,
                );

                layers.push(SafetensorsQwenLayer {
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_bias,
                    attn_k_bias,
                    attn_v_bias,
                    attn_q_norm,
                    attn_k_norm,
                    ffn_norm,
                    mlp,
                    attention,
                });
            }

            let has_biases = layers
                .first()
                .map_or(false, |l| l.attn_q_bias.is_some() || l.attn_q.owns_bias());
            let has_norms = layers.first().map_or(false, |l| l.attn_q_norm.is_some());
            tracing::info!(
                "{} model loaded: hidden={} heads={} kv_heads={} head_size={} layers={} vocab={} qkv_bias={} qk_norm={} quantization={}",
                variant_name,
                model_config.hidden_size, model_config.num_heads, model_config.num_kv_heads,
                model_config.head_size, model_config.num_layers, model_config.vocab_size,
                has_biases, has_norms, effective_quantization,
            );

            // MTP layers (MiMo). Missing tensors with num_nextn_predict_layers > 0
            // only warn: base checkpoints without MTP stay loadable.
            let mut mtp_layers = Vec::new();
            for i in 0..hf_config.num_nextn_predict_layers {
                let prefix = format!("model.mtp_layers.{i}");
                if !super::models::mtp::MtpLayer::present(&weights, &prefix) {
                    tracing::warn!(
                        "config declares num_nextn_predict_layers={} but {prefix}.input_proj.weight \
                         is missing; loading without MTP",
                        hf_config.num_nextn_predict_layers
                    );
                    mtp_layers.clear();
                    break;
                }
                // Per-prefix GPTQ detection: MTP linears are FP in GPTQ MiMo checkpoints.
                let mtp_proj = |p: &str| -> Result<MaybeQuantizedLinear> {
                    load_linear_auto(&weights, p, device, effective_quantization, serving_dtype)
                };
                mtp_layers.push(super::models::mtp::MtpLayer::load(
                    &weights,
                    &prefix,
                    &model_config,
                    (&rope_cos, &rope_sin),
                    device,
                    &mtp_proj,
                )?);
            }
            if !mtp_layers.is_empty() {
                tracing::info!("Loaded {} MTP layer(s)", mtp_layers.len());
            }

            let mut model = SafetensorsQwenModel {
                embed_table,
                layers,
                norm,
                lm_head,
                config: model_config,
                mtp_layers,
                embeddings_on_host: options.embeddings_on_host,
            };

            // Activate Marlin fused kernels for GPTQ/AWQ layers on CUDA
            if device.is_cuda() {
                if let Some(ref backend) = kernel_backend {
                    let marlin_count = model.activate_marlin(backend, options.weights_via_host)?;
                    if marlin_count > 0 {
                        tracing::info!(
                            "Activated Marlin fused kernel for {marlin_count} quantized layers"
                        );
                    }
                }
            }

            return Ok(Box::new(model));
        }
        ModelArchitecture::Llama => {
            // Fall through to existing Llama loader below
        }
    }

    // ── Llama architecture (default path) ──

    // ── Build model config ──
    let num_heads = hf_config.num_attention_heads;
    let num_kv_heads = hf_config.num_kv_heads();
    let head_size = hf_config.head_size();
    let hidden_size = hf_config.hidden_size;
    let rope_dim = hf_config.rope_dim();
    let max_seq_len = hf_config.max_seq_len();
    let rms_norm_eps = hf_config.rms_norm_eps;
    let rope_theta = hf_config.rope_theta as f32;

    let model_config = ModelConfig {
        hidden_size,
        intermediate_size: hf_config.intermediate_size,
        num_heads,
        num_kv_heads,
        num_layers: hf_config.num_hidden_layers,
        head_size,
        vocab_size: hf_config.vocab_size,
        rms_norm_eps,
        rope_theta,
        rope_dim,
        max_seq_len,
    };

    // ── Load embeddings (always FP32 — norm/embed preservation per DTYPE-04) ──
    let embed_table = load_embed_table(&weights, device, options)?;

    // ── Load output projection ──
    // Tied heads share the FP32 embed_table; untied half heads stay half under --half-lm-head.
    let lm_head = load_lm_head(&weights, &embed_table, device, effective_quantization, serving_dtype, options.half_lm_head)?;

    // ── Load final norm (always FP32) ──
    let norm_weight = load_tensor_fp32(&weights, "model.norm.weight", device)?;
    let norm = RmsNorm { weight: norm_weight, eps: rms_norm_eps as f32 };

    // ── Precompute shared RoPE tables ──
    let (rope_cos, rope_sin) = precompute_rope(rope_dim, rope_theta, max_seq_len, device)?;

    // ── Build linear layer loader ──
    // Projection weights (q/k/v/o/gate/down/up) cast to weight_dtype.
    // Norm weights and embeddings are always loaded as FP32 (DTYPE-04).
    let load_proj = |weights: &HashMap<String, Tensor>, prefix: &str| -> Result<MaybeQuantizedLinear> {
        match effective_quantization {
            QuantizationMethod::Gptq => load_gptq_linear(weights, prefix, quant_group_size, device),
            QuantizationMethod::Awq => load_awq_linear(weights, prefix, quant_group_size, device),
            other => load_linear(weights, &format!("{prefix}.weight"), device, other, weight_dtype),
        }
    };

    // ── Load transformer layers ──
    let mut layers = Vec::with_capacity(hf_config.num_hidden_layers);
    for i in 0..hf_config.num_hidden_layers {
        let prefix = format!("model.layers.{i}");

        // Norm weights are always FP32 (DTYPE-04)
        let attn_norm_weight = load_tensor_fp32(
            &weights,
            &format!("{prefix}.input_layernorm.weight"),
            device,
        )?;
        let attn_norm = RmsNorm {
            weight: attn_norm_weight,
            eps: rms_norm_eps as f32,
        };

        let attn_q = load_proj(&weights, &format!("{prefix}.self_attn.q_proj"))?;
        let attn_k = load_proj(&weights, &format!("{prefix}.self_attn.k_proj"))?;
        let attn_v = load_proj(&weights, &format!("{prefix}.self_attn.v_proj"))?;
        let attn_output = load_proj(&weights, &format!("{prefix}.self_attn.o_proj"))?;

        // FFN norm — always FP32
        let ffn_norm_weight = load_tensor_fp32(
            &weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
            device,
        )?;
        let ffn_norm = RmsNorm {
            weight: ffn_norm_weight,
            eps: rms_norm_eps as f32,
        };

        let gate = load_proj(&weights, &format!("{prefix}.mlp.gate_proj"))?;
        let down = load_proj(&weights, &format!("{prefix}.mlp.down_proj"))?;
        let up = load_proj(&weights, &format!("{prefix}.mlp.up_proj"))?;
        let mlp = SwiGluMlp::new(gate, down, up);

        let attention = PagedAttentionLayer::with_rope(
            num_heads,
            num_kv_heads,
            head_size,
            rope_cos.clone(),
            rope_sin.clone(),
            RopeStyle::Neox,
        );

        layers.push(SafetensorsLlamaLayer {
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            ffn_norm,
            mlp,
            attention,
        });
    }

    tracing::info!(
        "Safetensors model loaded: hidden={} heads={} kv_heads={} head_size={} layers={} vocab={} quantization={}",
        model_config.hidden_size, model_config.num_heads, model_config.num_kv_heads,
        model_config.head_size, model_config.num_layers, model_config.vocab_size,
        effective_quantization,
    );

    let mut model = SafetensorsLlamaModel {
        embed_table,
        layers,
        norm,
        lm_head,
        config: model_config,
        embeddings_on_host: options.embeddings_on_host,
    };

    // Activate Marlin fused kernels for GPTQ/AWQ layers on CUDA
    if device.is_cuda() {
        if let Some(ref backend) = kernel_backend {
            let marlin_count = model.activate_marlin(backend, options.weights_via_host)?;
            if marlin_count > 0 {
                tracing::info!(
                    "Activated Marlin fused kernel for {marlin_count} quantized layers"
                );
            }
        }
    }

    Ok(Box::new(model))
}

// ─── Expert offload load branch (Phase 14, plan 14-04) ─────────────────────

/// Inputs of [`load_offloaded_moe`], resolved by the common loader prelude.
struct OffloadLoad<'a> {
    model_dir: &'a Path,
    device: &'a Device,
    config_text: &'a str,
    architecture: ModelArchitecture,
    quantization: QuantizationMethod,
    group_size: usize,
    weight_dtype: DType,
    kernel_backend: Option<Arc<dyn KernelBackend>>,
    st_files: &'a [std::path::PathBuf],
    cfg: &'a super::expert_offload::OffloadConfig,
}

/// `sym` from `quantize_config.json`, else `config.json`'s `quantization_config`.
fn gptq_sym_flag(model_dir: &Path) -> Option<bool> {
    let read = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(model_dir.join(name)).ok()?).ok()
    };
    if let Some(v) = read("quantize_config.json").and_then(|q| q.get("sym").and_then(|s| s.as_bool())) {
        return Some(v);
    }
    read("config.json")?.get("quantization_config")?.get("sym")?.as_bool()
}

/// The offload load: non-expert tensors to the device (as the normal path loads
/// them), routed experts streamed straight into the host arena (never a Tensor,
/// never the weights map), then the Qwen-MoE builder with an `ExpertStore`.
fn load_offloaded_moe(a: OffloadLoad) -> Result<Box<dyn ModelRunner>> {
    use super::expert_offload::arena::{HostExpertArena, PinOptions, PinReport};
    use super::expert_offload::repack::ZeroConvention;
    use super::expert_offload::{ascending_fill_order, budget, loader, slots_plan, ExpertStore};
    use super::models::qwen_moe::{QwenMoeConfig, QwenMoeVariant, SafetensorsQwenMoeModel};
    use crate::serving::host_ram::{HostRamAccountant, HostRamConsumer};

    let fail = |m: String| -> Result<Box<dyn ModelRunner>> { Err(candle_core::Error::Msg(format!("expert offload: {m}"))) };
    // 20-03: unified memory; the experts are already in memory the GPU reads.
    if a.device.is_metal() {
        return fail("not supported on Metal (unified memory: the experts are already resident in memory the GPU reads directly)".to_string());
    }
    match a.architecture {
        ModelArchitecture::Qwen2Moe | ModelArchitecture::Qwen3Moe | ModelArchitecture::Olmoe => {}
        other if other.is_moe() => {
            return fail(format!("{other:?} is not supported yet (v1.1 offloads Qwen2-MoE, Qwen3-MoE and OLMoE)"))
        }
        other => return fail(format!("{other:?} is not a MoE architecture; there are no routed experts to offload")),
    }
    if a.quantization != QuantizationMethod::Gptq {
        return fail(format!(
            "needs a symmetric 4-bit GPTQ checkpoint, got quantization {}",
            a.quantization
        ));
    }
    if gptq_sym_flag(a.model_dir) == Some(false) {
        return fail("asymmetric GPTQ (sym: false) is not supported; v1.1 repacks symmetric GPTQ experts to Q4_0".into());
    }
    let t0 = std::time::Instant::now();
    let cfg_json: serde_json::Value = serde_json::from_str(a.config_text)
        .map_err(|e| candle_core::Error::Msg(format!("expert offload: config.json: {e}")))?;
    let spec = loader::OffloadExpertSpec::from_config(&cfg_json, a.group_size, ZeroConvention::from_model_dir(a.model_dir))?;
    let (n_moe, n_exp) = (spec.moe_layers.len(), spec.num_experts);

    // SAFETY: memory-mapped files remain valid while `st` lives (through streaming).
    let st = if a.st_files.len() == 1 {
        unsafe { candle_core::safetensors::MmapedSafetensors::new(&a.st_files[0])? }
    } else {
        unsafe { candle_core::safetensors::MmapedSafetensors::multi(a.st_files)? }
    };
    tracing::info!(
        "expert offload: {} routed-expert bytes on disk stay off the device",
        loader::routed_expert_bytes_on_disk(&st)
    );
    // 14-07 VRAM diet: the embedding table never touches the device.
    let host_names: &[&str] = if a.cfg.host_embed { &["model.embed_tokens.weight"] } else { &[] };
    let mut weights = loader::load_non_expert_tensors_with(&st, a.device, host_names)?;
    #[cfg(test)]
    record_loaded_devices(&weights);
    // GPTQ v1 zeros: normalize the non-expert map only (the repack handles experts).
    if gptq_zeros_are_offset(a.model_dir) {
        let mut fixed = 0usize;
        for (name, t) in weights.iter_mut() {
            if name.ends_with(".qzeros") {
                *t = gptq_zeros_add_one(t)?;
                fixed += 1;
            }
        }
        tracing::info!("GPTQ v1 checkpoint: normalized zero points (+1) for {fixed} non-expert layers");
    }

    // Arena: budget -> reserve -> allocate -> stream -> commit -> pin.
    let layout = spec.arena_layout(a.cfg.max_chunk_bytes);
    let (info, floor) = match &a.cfg.host_ram {
        Some(acct) => (acct.info(), acct.free_floor()),
        None => (budget::read_host_ram_info(), HostRamAccountant::global().free_floor()),
    };
    // Pinned staging (14-06) grows lazily up to this bound; it comes out of the
    // same pin cap and host-RAM budget as the arena (CUDA only).
    let staging = if a.device.is_cuda() {
        budget::staging_max_bytes(a.cfg.staging_tokens, spec.top_k, spec.shape.hidden, n_exp, a.cfg.ring_slots)
    } else {
        0
    };
    let pin_cap = a.cfg.pin_cap_bytes().map(|c| c.saturating_sub(staging));
    // 16-10: an injected accountant plans with its own floor (one floor with the host KV tier).
    let mut b = match &a.cfg.host_ram {
        Some(acct) => budget::plan_arena_shared(layout.total_bytes() as u64, acct, pin_cap),
        None => budget::plan_arena(layout.total_bytes() as u64, &info, pin_cap, floor),
    }
    .map_err(|e| candle_core::Error::Msg(format!("expert offload: {e}")))?;
    b.pin_bytes = b.pin_bytes.min(b.ram_budget.saturating_sub(staging));
    budget::log_budget(&b, &info);
    let reservation = match &a.cfg.host_ram {
        Some(acct) => acct
            .try_reserve_with(HostRamConsumer::ExpertArena, b.arena_bytes, &info)
            .map_err(|e| candle_core::Error::Msg(format!("expert offload: expert arena refused by host RAM accountant: {e}")))?,
        None => HostRamAccountant::global()
            .try_reserve("expert-arena", b.arena_bytes, &info)
            .map_err(|e| candle_core::Error::Msg(format!("expert offload: {e}")))?,
    };
    let mut arena = HostExpertArena::allocate(layout)?;
    arena.attach_reservation(reservation);
    // Pin-as-you-go (14-09): when every chunk fits the pin budget, each chunk is
    // registered as soon as its experts are written. Pinning all 15 GiB after the
    // full repack left the early chunks exposed to reclaim for ~12 s; on the
    // 30 GiB RTX 3060 host THP direct reclaim swapped some of them out, and
    // cuMemHostRegister then faulted them back in at a few pages per second
    // (one chunk took 488 s, one never finished). Pinned pages cannot be swapped.
    let eager_pin = a.device.is_cuda() && b.pin_bytes >= arena.expert_payload_bytes();
    let mut eager = PinReport::default();
    let mut next_chunk = 0usize;
    let streamed = {
        let device = a.device;
        let pin_budget = b.pin_bytes;
        let mut on_layer = |ar: &mut HostExpertArena, slots: usize| {
            if !eager_pin {
                return;
            }
            let done = ar.layout().chunks_complete(slots);
            if done > next_chunk {
                let order: Vec<usize> = (next_chunk..done).collect();
                let r = ar.pin(device, pin_budget, Some(&order), &PinOptions::default());
                eager.pinned_chunks.extend(r.pinned_chunks);
                eager.failed_chunks.extend(r.failed_chunks);
                eager.elapsed_ms += r.elapsed_ms;
                next_chunk = done;
            }
        };
        loader::stream_experts_into_arena_with(&st, a.st_files, &spec, &mut arena, &mut on_layer)?
    };
    drop(st);
    if let Some(r) = arena.reservation_mut() {
        r.commit();
    }
    // Pin order: explicit, else the expert profile's hottest chunks first (OFFL-05).
    let pin_order: Option<Vec<usize>> = a.cfg.pin_chunk_order.clone().or_else(|| {
        a.cfg
            .profile_seed
            .as_ref()
            .filter(|p| p.matches_shape(n_moe, n_exp))
            .map(|p| p.chunk_order(arena.layout()))
    });
    let mut pin = arena.pin(a.device, b.pin_bytes, pin_order.as_deref(), &PinOptions::default());
    if eager_pin {
        let mut chunks = eager.pinned_chunks;
        chunks.extend(pin.pinned_chunks);
        pin.pinned_chunks = chunks;
        // A chunk that failed eagerly and pinned on the final pass is not a failure.
        let mut failed: Vec<usize> = eager.failed_chunks.into_iter().chain(pin.failed_chunks.iter().copied()).collect();
        failed.sort_unstable();
        failed.dedup();
        failed.retain(|&c| !arena.chunk_pinned(c));
        pin.failed_chunks = failed;
        pin.elapsed_ms += eager.elapsed_ms;
        tracing::info!(
            "expert arena: pinned as written: {:.2} GiB in {} chunks, {} failed, {} ms",
            pin.pinned_bytes as f64 / (1u64 << 30) as f64,
            pin.pinned_chunks.len(),
            pin.failed_chunks.len(),
            pin.elapsed_ms
        );
    }
    tracing::info!(
        "expert offload: {} experts ({:.2} GiB Q4_0) streamed in {} ms; pinned {:.2} GiB",
        streamed.experts,
        streamed.bytes_written as f64 / (1u64 << 30) as f64,
        streamed.elapsed_ms,
        pin.pinned_bytes as f64 / (1u64 << 30) as f64,
    );
    let store = Arc::new(ExpertStore::new(spec, arena, pin, a.device, a.cfg)?);
    if staging > 0 {
        let r = match &a.cfg.host_ram {
            Some(acct) => acct
                .try_reserve_shared(HostRamConsumer::Other, staging)
                .map_err(|e| format!("{e:?}")),
            None => HostRamAccountant::global().try_reserve("expert-staging", staging, &budget::read_host_ram_info()),
        };
        match r {
            Ok(r) => store.hold_host_reservation(r),
            Err(e) => tracing::warn!("expert offload: pinned staging reservation of {staging} bytes refused: {e}"),
        }
    }
    // 14-08 CPU host prefetch ring (2 x P x expert bytes): charged like staging (16-10);
    // refused -> drop the ring (prefetch off) rather than overcommit host RAM.
    let ring = store.host_ring_bytes();
    if ring > 0 {
        let r = match &a.cfg.host_ram {
            Some(acct) => acct.try_reserve_shared(HostRamConsumer::Other, ring).map_err(|e| e.to_string()),
            None => HostRamAccountant::global().try_reserve("expert-prefetch-ring", ring, &budget::read_host_ram_info()),
        };
        match r {
            Ok(r) => store.hold_host_reservation(r),
            Err(e) => {
                tracing::warn!("expert offload: host prefetch ring of {ring} bytes refused ({e}); prefetch disabled");
                store.drop_host_ring();
            }
        }
    }
    let placement: Vec<_> = (0..n_moe).map(|l| store.placement(l)).collect();
    // Static per-layer plan (--expert-cache-slots), filled hottest first when a
    // profile is loaded; the server re-sizes it last otherwise (OFFL-03).
    let slots = slots_plan(a.cfg, &placement, n_exp);
    if store.profile_seeded() {
        let prof = store.profile_snapshot();
        store.configure_cache(&slots, &|l| prof.layer_order(l))?;
    } else {
        store.configure_cache(&slots, &ascending_fill_order(n_exp))?;
    }

    let qcfg: QwenMoeConfig = serde_json::from_str(a.config_text)
        .map_err(|e| candle_core::Error::Msg(format!("Failed to parse {:?} config: {e}", a.architecture)))?;
    let variant = QwenMoeVariant::from_architecture(a.architecture)?;
    let mut model = SafetensorsQwenMoeModel::from_safetensors_offloaded(
        variant,
        &qcfg,
        &weights,
        a.device,
        a.quantization,
        a.weight_dtype,
        Arc::clone(&store),
    )?;
    drop(weights);
    let mut released = 0usize;
    let mut marlin_vram_delta = None;
    if a.device.is_cuda() {
        if let Some(ref backend) = a.kernel_backend {
            let before = super::gpu_memory::device_free_bytes(a.device);
            let marlin_count = model.activate_marlin(backend)?;
            if marlin_count > 0 {
                tracing::info!("Activated Marlin fused kernel for {marlin_count} quantized layers");
            }
            // VRAM diet: the forward only uses the Marlin copy from here on.
            released = model.release_raw_gptq()?;
            if let (Some(b0), Some(b1)) = (before, super::gpu_memory::device_free_bytes(a.device)) {
                marlin_vram_delta = Some(b1 as i64 - b0 as i64);
            }
        }
    }
    let embed_bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
    let (lm_dtype, lm_bytes) = model.lm_head_info().map_or((String::from("quantized"), 0), |(d, b)| (format!("{d:?}"), b as u64));
    let diet = super::expert_offload::VramDiet {
        embed_host_bytes: if model.host_embed() { embed_bytes(model.embed_table()) } else { 0 },
        lm_head_f32_bytes: (qcfg.vocab_size * qcfg.hidden_size * 4) as u64,
        lm_head_bytes: lm_bytes,
        lm_head_dtype: lm_dtype,
        attention_bytes: model.attention_device_bytes() as u64,
        raw_qweight_released: released as u64,
        marlin_vram_delta,
        staging_reserved: staging,
    };
    tracing::info!(
        "expert offload: model ready in {:.1} s (embed_tokens {:?} on {}, lm_head {} {:.1} MiB; attention {:.1} MiB, raw GPTQ qweight released {:.1} MiB, Marlin VRAM delta {:?}; {} MoE layers, placement {:?})",
        t0.elapsed().as_secs_f64(),
        model.embedding_table().map(|t| t.dtype()),
        if model.host_embed() { "host" } else { "device" },
        diet.lm_head_dtype,
        diet.lm_head_bytes as f64 / (1u64 << 20) as f64,
        diet.attention_bytes as f64 / (1u64 << 20) as f64,
        released as f64 / (1u64 << 20) as f64,
        marlin_vram_delta,
        n_moe,
        placement,
    );
    store.set_diet(diet);
    Ok(Box::new(model))
}

/// Check if a path is a directory containing safetensors files.
pub fn is_safetensors_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    path.join("config.json").exists()
        && std::fs::read_dir(path)
            .ok()
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok())
                    .any(|e| {
                        e.path()
                            .extension()
                            .and_then(|ext| ext.to_str())
                            == Some("safetensors")
                    })
            })
            .unwrap_or(false)
}

// ─── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gptq_zeros_add_one_packed() {
        let t = Tensor::from_vec(vec![0x7777_7777u32 as i32, 0x0123_4567u32 as i32], (1, 2), &Device::Cpu).unwrap();
        let o = gptq_zeros_add_one(&t).unwrap();
        let v: Vec<i32> = o.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(v[0] as u32, 0x8888_8888);
        assert_eq!(v[1] as u32, 0x1234_5678);
    }

    #[test]
    fn test_gptq_zeros_offset_detection() {
        let dir = std::env::temp_dir().join(format!("crabinfer_gptq_fmt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(gptq_zeros_are_offset(&dir)); // default: v1
        std::fs::write(dir.join("quantize_config.json"), r#"{"bits":4,"group_size":128,"checkpoint_format":"gptq_v2"}"#).unwrap();
        assert!(!gptq_zeros_are_offset(&dir));
        std::fs::write(dir.join("quantize_config.json"), r#"{"bits":4,"group_size":128,"checkpoint_format":"gptq"}"#).unwrap();
        assert!(gptq_zeros_are_offset(&dir));
        std::fs::remove_dir_all(&dir).ok();
    }


    // ── GPTQ/AWQ config parsing tests ────────────────────────────────────

    #[test]
    fn test_gptq_config_parse() {
        let json = r#"{"bits": 4, "group_size": 128, "desc_act": false, "sym": true, "quant_method": "gptq"}"#;
        let cfg: GptqConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.bits, 4);
        assert_eq!(cfg.group_size, 128);
        assert!(!cfg.desc_act);
        assert_eq!(cfg.quant_method, "gptq");
    }

    #[test]
    fn test_gptq_config_defaults_desc_act() {
        // desc_act defaults to false when missing
        let json = r#"{"bits": 4, "group_size": 128}"#;
        let cfg: GptqConfig = serde_json::from_str(json).unwrap();
        assert!(!cfg.desc_act);
    }

    #[test]
    fn test_awq_config_parse_standalone() {
        // AWQ quantize_config.json format
        let json = r#"{"quant_method": "awq", "q_group_size": 128, "w_bit": 4, "version": "GEMM"}"#;
        let cfg: AwqConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.bits, 4);
        assert_eq!(cfg.group_size, 128);
        assert_eq!(cfg.version.as_deref(), Some("GEMM"));
    }

    #[test]
    fn test_awq_config_parse_alt_fields() {
        // AWQ using bits/group_size directly instead of aliases
        let json = r#"{"bits": 4, "group_size": 64}"#;
        let cfg: AwqConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.bits, 4);
        assert_eq!(cfg.group_size, 64);
    }

    #[test]
    fn test_gptq_config_desc_act_error() {
        let json = r#"{"bits": 4, "group_size": 128, "desc_act": true, "quant_method": "gptq"}"#;
        let cfg: GptqConfig = serde_json::from_str(json).unwrap();
        // detect_quant_config should error on desc_act=true — we test the config value here
        assert!(cfg.desc_act);
    }

    #[test]
    fn test_detect_quant_method_gptq_from_quantize_config() {
        let tmp = std::env::temp_dir().join("crabinfer_test_gptq_detect");
        std::fs::create_dir_all(&tmp).unwrap();

        // Write quantize_config.json
        let qcfg = r#"{"bits": 4, "group_size": 128, "desc_act": false, "quant_method": "gptq"}"#;
        std::fs::write(tmp.join("quantize_config.json"), qcfg).unwrap();

        // Also need a config.json so detect_quant_config can fall back
        let cfg = r#"{"hidden_size": 4096, "intermediate_size": 11008, "num_attention_heads": 32, "num_hidden_layers": 32, "vocab_size": 32000}"#;
        std::fs::write(tmp.join("config.json"), cfg).unwrap();

        let result = detect_quant_config(&tmp).unwrap();
        assert!(result.is_some());
        let (method, group_size, bits) = result.unwrap();
        assert_eq!(method, QuantizationMethod::Gptq);
        assert_eq!(group_size, 128);
        assert_eq!(bits, 4);

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn test_detect_quant_method_awq_from_quantize_config() {
        let tmp = std::env::temp_dir().join("crabinfer_test_awq_detect");
        std::fs::create_dir_all(&tmp).unwrap();

        let qcfg = r#"{"quant_method": "awq", "q_group_size": 128, "w_bit": 4, "version": "GEMM"}"#;
        std::fs::write(tmp.join("quantize_config.json"), qcfg).unwrap();

        let cfg = r#"{"hidden_size": 4096, "intermediate_size": 11008, "num_attention_heads": 32, "num_hidden_layers": 32, "vocab_size": 32000}"#;
        std::fs::write(tmp.join("config.json"), cfg).unwrap();

        let result = detect_quant_config(&tmp).unwrap();
        assert!(result.is_some());
        let (method, group_size, bits) = result.unwrap();
        assert_eq!(method, QuantizationMethod::Awq);
        assert_eq!(group_size, 128);
        assert_eq!(bits, 4);

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn test_detect_quant_method_embedded_in_config_json() {
        let tmp = std::env::temp_dir().join("crabinfer_test_awq_embedded_detect");
        std::fs::create_dir_all(&tmp).unwrap();

        // AWQ config embedded in config.json
        let cfg = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "quantization_config": {
                "quant_method": "awq",
                "q_group_size": 64,
                "w_bit": 4,
                "version": "GEMM"
            }
        }"#;
        std::fs::write(tmp.join("config.json"), cfg).unwrap();

        let result = detect_quant_config(&tmp).unwrap();
        assert!(result.is_some());
        let (method, group_size, bits) = result.unwrap();
        assert_eq!(method, QuantizationMethod::Awq);
        assert_eq!(group_size, 64);
        assert_eq!(bits, 4);

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn test_detect_quant_method_none_for_plain_model() {
        let tmp = std::env::temp_dir().join("crabinfer_test_no_quant_detect");
        std::fs::create_dir_all(&tmp).unwrap();

        let cfg = r#"{"hidden_size": 4096, "intermediate_size": 11008, "num_attention_heads": 32, "num_hidden_layers": 32, "vocab_size": 32000}"#;
        std::fs::write(tmp.join("config.json"), cfg).unwrap();

        let result = detect_quant_config(&tmp).unwrap();
        assert!(result.is_none());

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn test_detect_quant_method_desc_act_error() {
        let tmp = std::env::temp_dir().join("crabinfer_test_desc_act_error");
        std::fs::create_dir_all(&tmp).unwrap();

        let qcfg = r#"{"bits": 4, "group_size": 128, "desc_act": true, "quant_method": "gptq"}"#;
        std::fs::write(tmp.join("quantize_config.json"), qcfg).unwrap();
        std::fs::write(tmp.join("config.json"), r#"{"hidden_size": 4096, "intermediate_size": 11008, "num_attention_heads": 32, "num_hidden_layers": 32, "vocab_size": 32000}"#).unwrap();

        let result = detect_quant_config(&tmp);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("desc_act"), "error should mention desc_act, got: {err_msg}");
    }

    #[test]
    fn test_hf_config_defaults() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 32000
        }"#;
        let config: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_kv_heads(), 32); // defaults to num_attention_heads
        assert_eq!(config.head_size(), 128); // 4096 / 32
        assert_eq!(config.max_seq_len(), 4096); // default
        assert!((config.rms_norm_eps - 1e-5).abs() < 1e-10);
        assert!((config.rope_theta - 10000.0).abs() < 1.0);
    }

    #[test]
    fn test_hf_config_gqa() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 32,
            "vocab_size": 128256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "max_position_embeddings": 131072
        }"#;
        let config: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.num_kv_heads(), 8);
        assert_eq!(config.head_size(), 128);
        assert_eq!(config.max_seq_len(), 131072);
        assert!((config.rope_theta - 500000.0).abs() < 1.0);
    }

    #[test]
    fn test_hf_config_custom_head_dim() {
        let json = r#"{
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "head_dim": 128
        }"#;
        let config: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.head_size(), 128); // explicit head_dim overrides
        assert_eq!(config.num_kv_heads(), 4);
    }

    #[test]
    fn test_is_safetensors_dir_nonexistent() {
        assert!(!is_safetensors_dir(Path::new("/nonexistent/path")));
    }

    #[test]
    fn test_is_safetensors_dir_not_dir() {
        // A file that exists but isn't a directory
        assert!(!is_safetensors_dir(Path::new("/etc/hostname")));
    }

    #[test]
    fn test_load_missing_config() {
        let tmp = std::env::temp_dir().join("crabinfer_test_no_config");
        let _ = std::fs::create_dir_all(&tmp);
        let result = load_model_from_safetensors(&tmp, &Device::Cpu, QuantizationMethod::None, DType::F32);
        assert!(result.is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // ── Architecture detection tests ──────────────────────────────────────

    #[test]
    fn test_detect_architecture_llama() {
        let arch = ModelArchitecture::detect(
            &["LlamaForCausalLM".to_string()],
            Some("llama"),
        );
        assert_eq!(arch, ModelArchitecture::Llama);
    }

    #[test]
    fn test_detect_architecture_phi3() {
        let arch = ModelArchitecture::detect(
            &["Phi3ForCausalLM".to_string()],
            Some("phi3"),
        );
        assert_eq!(arch, ModelArchitecture::Phi3);
    }

    #[test]
    fn test_detect_architecture_phi_legacy() {
        let arch = ModelArchitecture::detect(
            &["PhiForCausalLM".to_string()],
            Some("phi"),
        );
        assert_eq!(arch, ModelArchitecture::Phi3);
    }

    #[test]
    fn test_detect_architecture_mistral() {
        let arch = ModelArchitecture::detect(
            &["MistralForCausalLM".to_string()],
            Some("mistral"),
        );
        assert_eq!(arch, ModelArchitecture::Mistral);
    }

    #[test]
    fn test_detect_architecture_deepseek_v2() {
        let arch = ModelArchitecture::detect(
            &["DeepseekV2ForCausalLM".to_string()],
            Some("deepseek_v2"),
        );
        assert_eq!(arch, ModelArchitecture::DeepSeekV2);
    }

    #[test]
    fn test_detect_architecture_deepseek_v3() {
        let arch = ModelArchitecture::detect(
            &["DeepseekV3ForCausalLM".to_string()],
            Some("deepseek_v3"),
        );
        assert_eq!(arch, ModelArchitecture::DeepSeekV2);
    }

    #[test]
    fn test_detect_architecture_default_to_llama() {
        // Unknown architectures default to Llama (handles Yi, Gemma, etc.)
        let arch = ModelArchitecture::detect(
            &["YiForCausalLM".to_string()],
            Some("yi"),
        );
        assert_eq!(arch, ModelArchitecture::Llama);
    }

    #[test]
    fn test_detect_architecture_empty() {
        let arch = ModelArchitecture::detect(&[], None);
        assert_eq!(arch, ModelArchitecture::Llama);
    }

    #[test]
    fn test_detect_architecture_model_type_fallback() {
        // When architectures list is empty, use model_type
        let arch = ModelArchitecture::detect(&[], Some("mistral"));
        assert_eq!(arch, ModelArchitecture::Mistral);
    }

    #[test]
    fn test_detect_architecture_model_type_deepseek() {
        let arch = ModelArchitecture::detect(&[], Some("deepseek_v2"));
        assert_eq!(arch, ModelArchitecture::DeepSeekV2);
    }

    // ── Qwen architecture detection tests ────────────────────────────────

    #[test]
    fn test_detect_architecture_qwen2() {
        let arch = ModelArchitecture::detect(
            &["Qwen2ForCausalLM".to_string()],
            Some("qwen2"),
        );
        assert_eq!(arch, ModelArchitecture::Qwen2);
    }

    #[test]
    fn test_detect_architecture_qwen2_5() {
        let arch = ModelArchitecture::detect(
            &["Qwen2_5ForCausalLM".to_string()],
            Some("qwen2_5"),
        );
        assert_eq!(arch, ModelArchitecture::Qwen2);
    }

    #[test]
    fn test_detect_architecture_qwen3() {
        let arch = ModelArchitecture::detect(
            &["Qwen3ForCausalLM".to_string()],
            Some("qwen3"),
        );
        assert_eq!(arch, ModelArchitecture::Qwen3);
    }

    #[test]
    fn test_detect_architecture_qwen3_5() {
        let arch = ModelArchitecture::detect(
            &["Qwen3_5ForCausalLM".to_string()],
            Some("qwen3_5"),
        );
        assert_eq!(arch, ModelArchitecture::Qwen3);
    }

    #[test]
    fn test_detect_architecture_qwen3_model_type() {
        // Detect Qwen3 from model_type alone (no architectures array)
        let arch = ModelArchitecture::detect(&[], Some("qwen3"));
        assert_eq!(arch, ModelArchitecture::Qwen3);
    }

    #[test]
    fn test_detect_architecture_qwen2_model_type() {
        // Detect Qwen2 from model_type alone
        let arch = ModelArchitecture::detect(&[], Some("qwen2"));
        assert_eq!(arch, ModelArchitecture::Qwen2);
    }

    #[test]
    fn test_detect_architecture_qwen2_5_model_type() {
        // Detect Qwen2.5 from model_type alone
        let arch = ModelArchitecture::detect(&[], Some("qwen2_5"));
        assert_eq!(arch, ModelArchitecture::Qwen2);
    }

    #[test]
    fn test_detect_architecture_qwen3_5_model_type() {
        // Detect Qwen3.5 from model_type alone
        let arch = ModelArchitecture::detect(&[], Some("qwen3_5"));
        assert_eq!(arch, ModelArchitecture::Qwen3);
    }

    // ── Qwen HfConfig parsing tests ─────────────────────────────────────

    fn archs(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn detect_qwen2_moe() {
        let a = ModelArchitecture::detect_checked(&archs(&["Qwen2MoeForCausalLM"]), Some("qwen2_moe")).unwrap();
        assert_eq!(a, ModelArchitecture::Qwen2Moe);
        assert_eq!(ModelArchitecture::detect(&[], Some("qwen2_moe")), ModelArchitecture::Qwen2Moe);
        assert!(a.is_moe() && !a.is_embedding_only());
    }

    #[test]
    fn detect_qwen3_moe() {
        let a = ModelArchitecture::detect_checked(&archs(&["Qwen3MoeForCausalLM"]), Some("qwen3_moe")).unwrap();
        assert_eq!(a, ModelArchitecture::Qwen3Moe);
        assert_eq!(ModelArchitecture::detect(&[], Some("qwen3_moe")), ModelArchitecture::Qwen3Moe);
    }

    #[test]
    fn detect_olmoe() {
        let a = ModelArchitecture::detect_checked(&archs(&["OlmoeForCausalLM"]), Some("olmoe")).unwrap();
        assert_eq!(a, ModelArchitecture::Olmoe);
        assert_eq!(ModelArchitecture::detect(&[], Some("olmoe")), ModelArchitecture::Olmoe);
        // Dense OLMo is not OLMoE.
        assert_eq!(ModelArchitecture::detect(&archs(&["OlmoForCausalLM"]), Some("olmo")), ModelArchitecture::Llama);
    }

    #[test]
    fn reject_qwen3_5_moe() {
        for (a, mt) in [
            (archs(&["Qwen3_5MoeForCausalLM"]), Some("qwen3_5_moe")),
            (archs(&["Qwen3_5MoeForConditionalGeneration"]), Some("qwen3_5_moe")),
            (Vec::new(), Some("qwen3_5_moe")),
            (Vec::new(), Some("qwen3_5_moe_text")),
        ] {
            let e = ModelArchitecture::detect_checked(&a, mt).unwrap_err().to_string();
            assert!(e.contains("unsupported") && e.contains("DeltaNet"), "{a:?} {mt:?}: {e}");
        }
    }

    #[test]
    fn reject_qwen3_next() {
        for (a, mt) in [(archs(&["Qwen3NextForCausalLM"]), Some("qwen3_next")), (Vec::new(), Some("qwen3_next"))] {
            let e = ModelArchitecture::detect_checked(&a, mt).unwrap_err().to_string();
            assert!(e.contains("unsupported"), "{a:?} {mt:?}: {e}");
        }
    }

    #[test]
    fn arch_entry_wins_over_model_type() {
        // Precedence: architectures array first, model_type second.
        let a = ModelArchitecture::detect_checked(&archs(&["Qwen2ForCausalLM"]), Some("qwen3_moe")).unwrap();
        assert_eq!(a, ModelArchitecture::Qwen2);
    }

    #[test]
    fn routed_expert_tensor_names() {
        assert!(is_routed_expert_tensor("model.layers.0.mlp.experts.3.gate_proj.weight"));
        assert!(is_routed_expert_tensor("model.layers.0.mlp.experts.3.down_proj.qweight"));
        assert!(!is_routed_expert_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight"));
        assert!(!is_routed_expert_tensor("model.layers.0.mlp.shared_experts.up_proj.weight"));
        assert!(!is_routed_expert_tensor("model.layers.0.mlp.gate.weight"));
    }

    #[test]
    fn test_hf_config_qwen2_fields() {
        let json = r#"{
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "head_dim": 128,
            "sliding_window": 32768,
            "use_sliding_window": true,
            "model_type": "qwen2"
        }"#;
        let config: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.head_size(), 128);
        assert_eq!(config.sliding_window, Some(32768));
        assert_eq!(config.use_sliding_window, Some(true));
        assert_eq!(config.qk_norm, None);
    }

    #[test]
    fn test_hf_config_qwen3_fields() {
        let json = r#"{
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 36,
            "vocab_size": 151936,
            "head_dim": 128,
            "qk_norm": true,
            "sliding_window": 32768,
            "use_sliding_window": false,
            "model_type": "qwen3"
        }"#;
        let config: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.head_size(), 128);
        assert_eq!(config.qk_norm, Some(true));
        assert_eq!(config.sliding_window, Some(32768));
        assert_eq!(config.use_sliding_window, Some(false));
    }

    // ── Bert/NomicBert architecture detection tests ──────────────────────

    #[test]
    fn test_detect_architecture_bert() {
        let arch = ModelArchitecture::detect(
            &["BertModel".to_string()],
            Some("bert"),
        );
        assert_eq!(arch, ModelArchitecture::Bert);
    }

    #[test]
    fn test_detect_architecture_nomic_bert() {
        let arch = ModelArchitecture::detect(
            &["NomicBertModel".to_string()],
            Some("nomic_bert"),
        );
        assert_eq!(arch, ModelArchitecture::NomicBert);
    }

    #[test]
    fn test_detect_architecture_bert_model_type_only() {
        let arch = ModelArchitecture::detect(&[], Some("bert"));
        assert_eq!(arch, ModelArchitecture::Bert);
    }

    #[test]
    fn test_detect_architecture_roberta() {
        let arch = ModelArchitecture::detect(
            &["RobertaModel".to_string()],
            Some("roberta"),
        );
        assert_eq!(arch, ModelArchitecture::Bert);
    }

    // ─── Wave 0: BF16/FP16 dtype stubs (DTYPE-03) ────────────────────────

    #[test]
    fn test_load_tensor_dtype_bf16_cpu() {
        // DTYPE-03: load_tensor(weights, name, &Device::Cpu, DType::BF16)
        //           should return a BF16 tensor on success (F32 on-disk → BF16)
        let t = Tensor::zeros((4, 4), DType::F32, &Device::Cpu).unwrap();
        let mut weights = HashMap::new();
        weights.insert("proj.weight".to_string(), t);
        let result = load_tensor(&weights, "proj.weight", &Device::Cpu, DType::BF16).unwrap();
        assert_eq!(result.dtype(), DType::BF16);
    }

    #[test]
    fn test_load_tensor_fp32_preserves_dtype() {
        // DTYPE-03: load_tensor_fp32(weights, name, &Device::Cpu)
        //           should always return DType::F32 regardless of on-disk dtype
        let t = Tensor::zeros((4, 4), DType::BF16, &Device::Cpu).unwrap();
        let mut weights = HashMap::new();
        weights.insert("norm.weight".to_string(), t);
        let result = load_tensor_fp32(&weights, "norm.weight", &Device::Cpu).unwrap();
        assert_eq!(result.dtype(), DType::F32);
    }

    #[test]
    fn test_load_tensor_cross_cast_skip() {
        // DTYPE-03: if tensor on disk is already BF16 and target dtype is F16,
        //           the loader should NOT cross-cast (log info, keep original BF16)
        let t = Tensor::zeros((4, 4), DType::BF16, &Device::Cpu).unwrap();
        let mut weights = HashMap::new();
        weights.insert("proj.weight".to_string(), t);
        // Request F16, but tensor is BF16 → cross-cast skipped, stays BF16
        let result = load_tensor(&weights, "proj.weight", &Device::Cpu, DType::F16).unwrap();
        assert_eq!(result.dtype(), DType::BF16);
    }

    /// Metal: BF16 -> F16 is applied (MTL-03, 22-04); an F16 overflow is refused.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_load_tensor_casts_bf16_to_f16() {
        let Some(metal) = crate::serving::testing::metal_test_device() else { return };
        let t = Tensor::new(&[1.5f32, -2.25, 1000.0, 0.0], &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
        let mut weights = HashMap::new();
        weights.insert("proj.weight".to_string(), t);
        let r = load_tensor(&weights, "proj.weight", &metal, DType::F16).unwrap();
        assert_eq!(r.dtype(), DType::F16);
        assert!(r.device().is_metal());
        let v: Vec<f32> = r.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec1().unwrap();
        assert_eq!(v, vec![1.5, -2.25, 1000.0, 0.0]);
        // F16 -> BF16 is still not cross-cast (only BF16 checkpoints on Metal change).
        let h = Tensor::zeros(4, DType::F16, &Device::Cpu).unwrap();
        weights.insert("h.weight".to_string(), h);
        assert_eq!(load_tensor(&weights, "h.weight", &metal, DType::BF16).unwrap().dtype(), DType::F16);
        // A BF16 value beyond the F16 range is an error naming --dtype f32.
        let big = Tensor::new(&[1.0e5f32, 1.0], &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
        weights.insert("big.weight".to_string(), big);
        let e = load_tensor(&weights, "big.weight", &metal, DType::F16).unwrap_err().to_string();
        assert!(e.contains("overflows F16") && e.contains("--dtype f32"), "{e}");
    }

    // ── MiMo / MTP (Phase 15-02) ─────────────────────────────────────────    // ── MiMo / MTP (Phase 15-02) ─────────────────────────────────────────

    #[test]
    fn test_detect_architecture_mimo() {
        assert_eq!(
            ModelArchitecture::detect(&["MiMoForCausalLM".to_string()], Some("mimo")),
            ModelArchitecture::Qwen2
        );
        assert_eq!(ModelArchitecture::detect(&[], Some("mimo")), ModelArchitecture::Qwen2);
    }

    #[test]
    fn test_hf_config_mtp_fields_default() {
        let json = r#"{"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
                       "num_hidden_layers": 2, "vocab_size": 128}"#;
        let config: HfConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.num_nextn_predict_layers, 0);
        assert!(config.layer_types.is_none());
    }

    mod mtp_loading {
        use super::super::*;
        use crate::serving::testing::tiny_mimo::{self, rows_ctx, write_tiny_mimo, write_tiny_mimo_custom, TinyMimoVariant};
        use crate::serving::kernels::detect_backend;

        fn load(dir: &Path) -> Result<Box<dyn ModelRunner>> {
            load_model_from_safetensors(dir, &Device::Cpu, QuantizationMethod::None, DType::F32)
        }

        #[test]
        fn mtp_layer_loads_with_l_plus_1_kv_layers() {
            let d = tempfile::tempdir().unwrap();
            write_tiny_mimo(d.path(), TinyMimoVariant::AttnNoisy).unwrap();
            let m = load(d.path()).unwrap();
            assert_eq!(m.num_layers(), tiny_mimo::NUM_LAYERS);
            assert_eq!(m.num_mtp_layers(), 1);
            assert_eq!(m.num_kv_layers(), tiny_mimo::NUM_LAYERS + 1);
            // Survives clone_model.
            assert_eq!(m.clone_model().num_mtp_layers(), 1);
        }

        #[test]
        fn mtp_absent_qwen2_unchanged() {
            let d = tempfile::tempdir().unwrap();
            write_tiny_mimo_custom(
                d.path(),
                TinyMimoVariant::AttnNoisy,
                false,
                serde_json::json!({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
                                   "num_nextn_predict_layers": null}),
            )
            .unwrap();
            let m = load(d.path()).unwrap();
            assert_eq!(m.num_mtp_layers(), 0);
            assert_eq!(m.num_kv_layers(), m.num_layers());

            let dev = Device::Cpu;
            let backend = detect_backend(Some(&dev));
            let prompt: Vec<u32> = (10..18).collect();
            let kv = tiny_mimo::kv_caches(tiny_mimo::NUM_LAYERS, DType::F32, &dev).unwrap();
            let b = rows_ctx(&prompt, 0, &dev).unwrap();
            let logits = m.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            let kv2 = tiny_mimo::kv_caches(tiny_mimo::NUM_LAYERS, DType::F32, &dev).unwrap();
            let (l2, hidden) = m.forward_with_hidden(&b.input_ids, &b.forward_context(&kv2, backend.as_ref())).unwrap();
            let hidden = hidden.expect("Qwen model returns hidden");
            assert_eq!(hidden.dims(), &[prompt.len(), tiny_mimo::HIDDEN]);
            let a: Vec<Vec<f32>> = logits.to_vec2().unwrap();
            let c: Vec<Vec<f32>> = l2.to_vec2().unwrap();
            assert_eq!(a, c, "forward_with_hidden logits must equal forward exactly");

            // hidden is PRE-final-norm: norm(hidden) @ lm_head^T reproduces the logits.
            let w = candle_core::safetensors::load(d.path().join("model.safetensors"), &dev).unwrap();
            let normed = candle_nn::ops::rms_norm(&hidden, &w["model.norm.weight"], tiny_mimo::RMS_EPS as f32).unwrap();
            let re = normed.matmul(&w["lm_head.weight"].t().unwrap()).unwrap();
            let diff = (re - &logits).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(diff < 1e-4, "norm(hidden) through lm_head differs by {diff}");
        }

        #[test]
        fn mtp_declared_but_missing_tensors_warns() {
            let d = tempfile::tempdir().unwrap();
            write_tiny_mimo_custom(d.path(), TinyMimoVariant::AttnNoisy, false, serde_json::json!({})).unwrap();
            let m = load(d.path()).unwrap();
            assert_eq!(m.num_mtp_layers(), 0);
            assert_eq!(m.num_kv_layers(), m.num_layers());
        }

        #[test]
        fn mtp_qwen3_5_hybrid_refused() {
            let d = tempfile::tempdir().unwrap();
            write_tiny_mimo_custom(
                d.path(),
                TinyMimoVariant::AttnNoisy,
                false,
                serde_json::json!({"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5",
                                   "layer_types": ["linear_attention", "full_attention"]}),
            )
            .unwrap();
            let err = load(d.path()).err().expect("hybrid must be refused").to_string();
            assert!(err.contains("unsupported") && err.contains("linear_attention"), "{err}");

            // qwen3_5 without layer_types still loads (as Qwen3).
            let d2 = tempfile::tempdir().unwrap();
            write_tiny_mimo_custom(
                d2.path(),
                TinyMimoVariant::AttnNoisy,
                false,
                serde_json::json!({"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5"}),
            )
            .unwrap();
            assert!(load(d2.path()).is_ok());
        }
    }

    // ── Loader memory options (15-07) ───────────────────────────────────

    mod load_options {
        use super::super::*;
        use crate::serving::kernels::detect_backend;
        use crate::serving::testing::tiny_mimo::{self, rows_ctx, write_tiny_mimo, TinyMimoVariant};
        use crate::serving::testing::{suite_device, tiny_llama};

        const PROMPT: [u32; 8] = [5, 17, 3, 40, 9, 22, 11, 30];

        fn load_opts(dir: &Path, dev: &Device, dtype: DType, opts: &LoadOptions) -> Box<dyn ModelRunner> {
            load_model_from_safetensors_with_options(dir, dev, QuantizationMethod::None, None, dtype, opts).unwrap()
        }

        /// Prefill logits plus (for MTP models) the MTP logits of every row.
        fn run(m: &dyn ModelRunner, dev: &Device, dtype: DType) -> (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>) {
            let backend = detect_backend(Some(dev));
            let kv = tiny_mimo::kv_caches(m.num_kv_layers(), dtype, dev).unwrap();
            let b = rows_ctx(&PROMPT, 0, dev).unwrap();
            let ctx = b.forward_context(&kv, backend.as_ref());
            let (logits, hidden) = m.forward_with_hidden(&b.input_ids, &ctx).unwrap();
            let host = |t: &Tensor| -> Vec<Vec<f32>> { t.to_dtype(DType::F32).unwrap().to_vec2().unwrap() };
            let mtp = (m.num_mtp_layers() > 0).then(|| {
                let next: Vec<u32> = PROMPT[1..].iter().copied().chain([7]).collect();
                let next = Tensor::new(next.as_slice(), dev).unwrap();
                let rows: Vec<usize> = (0..PROMPT.len()).collect();
                let (l, _) = m.mtp_forward(hidden.as_ref().unwrap(), &next, &ctx, 0, &rows).unwrap();
                host(&l)
            });
            (host(&logits), mtp)
        }

        fn fixtures() -> Vec<(&'static str, tempfile::TempDir)> {
            let a = tempfile::tempdir().unwrap();
            tiny_llama::write_tiny_llama(a.path()).unwrap();
            let b = tempfile::tempdir().unwrap();
            write_tiny_mimo(b.path(), TinyMimoVariant::AttnNoisy).unwrap();
            vec![("tiny_llama", a), ("tiny_mimo", b)]
        }

        #[test]
        fn weights_via_host_same_output() {
            let _g = crate::serving::testing::gpu_test_lock();
            let (dev, dtype, _) = suite_device();
            for (name, d) in fixtures() {
                let base = run(load_opts(d.path(), &dev, dtype, &LoadOptions::default()).as_ref(), &dev, dtype);
                let opts = LoadOptions { weights_via_host: true, ..Default::default() };
                let m = load_opts(d.path(), &dev, dtype, &opts);
                assert!(
                    last_loaded_weight_devices().iter().all(|(_, d)| d.is_cpu()),
                    "{name}: --weights-via-host must stage every tensor on the host"
                );
                assert!(m.embedding_table().unwrap().device().same_device(&dev), "{name}: weights end on the target device");
                assert_eq!(run(m.as_ref(), &dev, dtype), base, "{name}: logits must be identical");
            }
        }

        #[test]
        fn embeddings_on_host_same_output() {
            let _g = crate::serving::testing::gpu_test_lock();
            let (dev, dtype, _) = suite_device();
            for (name, d) in fixtures() {
                let base_m = load_opts(d.path(), &dev, dtype, &LoadOptions::default());
                let base = run(base_m.as_ref(), &dev, dtype);
                let opts = LoadOptions { embeddings_on_host: true, ..Default::default() };
                let m = load_opts(d.path(), &dev, dtype, &opts);
                assert!(m.embedding_table().unwrap().device().is_cpu(), "{name}");
                assert_eq!(m.graph_capture(), crate::serving::models::GraphCapture::Unsupported("embeddings on host"));
                assert_ne!(base_m.graph_capture(), m.graph_capture(), "{name}: default load is unchanged");
                assert_eq!(run(m.as_ref(), &dev, dtype), base, "{name}: logits must be identical");
                // embed() works with ids on the target device.
                let ids = Tensor::new(&PROMPT[..3], &dev).unwrap();
                let e0: Vec<f32> = base_m.embed(&ids).unwrap().to_vec1().unwrap();
                assert_eq!(m.embed(&ids).unwrap().to_vec1::<f32>().unwrap(), e0);
            }
        }

        /// The host-gather path itself (table on the CPU, ids on the GPU), tied
        /// and untied heads. Runs whenever a CUDA device exists.
        #[cfg(feature = "cuda")]
        #[test]
        fn embeddings_on_host_cuda_tied_and_untied() {
            let Some(dev) = crate::serving::testing::cuda_test_device() else { return };
            let _g = crate::serving::testing::gpu_test_lock();
            let tied = tempfile::tempdir().unwrap();
            tiny_llama::write_tiny_llama(tied.path()).unwrap();
            let f = tied.path().join("model.safetensors");
            let mut w = candle_core::safetensors::load(&f, &Device::Cpu).unwrap();
            w.remove("lm_head.weight");
            candle_core::safetensors::save(&w, &f).unwrap();
            let mut dirs = fixtures();
            dirs.push(("tiny_llama_tied", tied));
            for dtype in [DType::F32, DType::BF16] {
                for (name, d) in &dirs {
                    let base = run(load_opts(d.path(), &dev, dtype, &LoadOptions::default()).as_ref(), &dev, dtype);
                    let opts = LoadOptions { embeddings_on_host: true, weights_via_host: true, ..Default::default() };
                    let m = load_opts(d.path(), &dev, dtype, &opts);
                    assert!(m.embedding_table().unwrap().device().is_cpu());
                    assert_eq!(run(m.as_ref(), &dev, dtype), base, "{name} {dtype:?}");
                }
            }
        }

        #[test]
        fn lm_head_fp16_kept() {
            let dev = Device::Cpu;
            let v = 16usize;
            let h = 8usize;
            let embed = Tensor::ones((v, h), DType::F32, &dev).unwrap();
            let head = |dt: DType| -> HashMap<String, Tensor> {
                let mut w = HashMap::new();
                w.insert("lm_head.weight".to_string(), Tensor::ones((v, h), dt, &dev).unwrap());
                w
            };
            let cd = |w: &HashMap<String, Tensor>, serving: DType, half: bool| {
                load_lm_head(w, &embed, &dev, QuantizationMethod::None, serving, half).unwrap().compute_dtype()
            };
            // default (DTYPE-04): FP32 whatever the stored / serving dtype
            assert_eq!(cd(&head(DType::F16), DType::F16, false), Some(DType::F32));
            assert_eq!(cd(&head(DType::BF16), DType::BF16, false), Some(DType::F32));
            // --half-lm-head: untied half on disk + half serving dtype stays half
            assert_eq!(cd(&head(DType::F16), DType::F16, true), Some(DType::F16));
            assert_eq!(cd(&head(DType::BF16), DType::BF16, true), Some(DType::BF16));
            // F16 on disk, BF16 serving: no cross-cast, stays F16 (load_tensor rule)
            assert_eq!(cd(&head(DType::F16), DType::BF16, true), Some(DType::F16));
            // F32 serving or F32 on disk: FP32 even with --half-lm-head
            assert_eq!(cd(&head(DType::F16), DType::F32, true), Some(DType::F32));
            assert_eq!(cd(&head(DType::F32), DType::F16, true), Some(DType::F32));
            // tied: shares the FP32 embedding table
            assert_eq!(cd(&HashMap::new(), DType::F16, true), Some(DType::F32));

            // Whole model: the default F32 load of an F16-head tiny MiMo is unchanged.
            let d = tempfile::tempdir().unwrap();
            write_tiny_mimo(d.path(), TinyMimoVariant::AttnNoisy).unwrap();
            let f = d.path().join("model.safetensors");
            let mut w = candle_core::safetensors::load(&f, &Device::Cpu).unwrap();
            let lm = w["lm_head.weight"].to_dtype(DType::F16).unwrap();
            w.insert("lm_head.weight".to_string(), lm);
            candle_core::safetensors::save(&w, &f).unwrap();
            let m32 = load_opts(d.path(), &dev, DType::F32, &LoadOptions::default());
            let kv = tiny_mimo::kv_caches(m32.num_kv_layers(), DType::F32, &dev).unwrap();
            let b = rows_ctx(&PROMPT, 0, &dev).unwrap();
            let backend = detect_backend(Some(&dev));
            let l = m32.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            assert_eq!(l.dtype(), DType::F32, "F32 serving keeps the FP32 head");
        }

        #[test]
        fn per_prefix_quant() {
            // One hand-written safetensors file: `a` packed GPTQ (in 64, out 32,
            // group 32), `b` dense F16 — as in MiMo GPTQ (INT4 decoder, FP16 MTP).
            let (k, n, g) = (64usize, 32usize, 32usize);
            let dev = Device::Cpu;
            let mut w: HashMap<String, Tensor> = HashMap::new();
            let qw: Vec<u32> = (0..(k / 8) * n).map(|i| (i as u32).wrapping_mul(0x9E37_79B9)).collect();
            w.insert("a.qweight".into(), Tensor::from_vec(qw, (k / 8, n), &dev).unwrap());
            w.insert("a.qzeros".into(), Tensor::from_vec(vec![0x7777_7777u32; (k / g) * (n / 8)], (k / g, n / 8), &dev).unwrap());
            w.insert("a.scales".into(), Tensor::full(0.01f32, (k / g, n), &dev).unwrap().to_dtype(DType::F16).unwrap());
            w.insert("b.weight".into(), Tensor::ones((n, k), DType::F16, &dev).unwrap());
            let d = tempfile::tempdir().unwrap();
            let f = d.path().join("model.safetensors");
            candle_core::safetensors::save(&w, &f).unwrap();
            let w = candle_core::safetensors::load(&f, &dev).unwrap();

            let a = load_linear_auto(&w, "a", &dev, QuantizationMethod::Gptq, DType::F16).unwrap();
            assert!(a.is_packed_int4(), "prefix with .qweight loads as GPTQ");
            let b = load_linear_auto(&w, "b", &dev, QuantizationMethod::Gptq, DType::F16).unwrap();
            assert!(!b.is_packed_int4(), "prefix without .qweight loads as FP");
            assert_eq!(b.compute_dtype(), Some(DType::F16));
            let x = Tensor::ones((2, k), DType::F32, &dev).unwrap();
            assert_eq!(a.forward(&x).unwrap().dims(), &[2, n]);
            assert_eq!(b.forward(&x.to_dtype(DType::F16).unwrap()).unwrap().dims(), &[2, n]);
            // a missing prefix is an error, not a silent FP fallback
            assert!(load_linear_auto(&w, "c", &dev, QuantizationMethod::Gptq, DType::F16).is_err());
        }
    }
}
