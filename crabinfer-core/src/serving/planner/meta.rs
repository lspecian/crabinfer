//! Metadata-only model description for the planner (17-02, OPS-05).
//!
//! [`ModelMeta::read`] reads `config.json` plus the safetensors headers (8-byte
//! length + JSON) of every `*.safetensors` shard in a directory, or the GGUF
//! header and tensor directory of a `.gguf` file. Tensor data is never read.
//!
//! The per-architecture `ModelConfig` mapping lives here, mirroring the
//! runner constructors in `safetensors_loader.rs` / `models/*` (extracting it
//! there would touch Phase 12 files). `meta_kv_consistency` pins it to the
//! loaded models for every fixture arch so drift is caught.

use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;

use candle_core::quantized::GgmlDType;
use candle_core::DType;
use serde::Deserialize;

use crate::serving::models::ModelConfig;
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::{
    detect_quant_config, is_routed_expert_tensor, is_safetensors_dir, HfArchitectureProbe, ModelArchitecture,
};

/// On-disk weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    F16,
    BF16,
    Gptq,
    Awq,
    /// GGUF, with the dominant (by bytes) tensor type.
    Gguf(GgmlDType),
}

impl WeightFormat {
    /// Float checkpoints (runtime int8 applies to these only).
    pub fn is_float(&self) -> bool {
        matches!(self, WeightFormat::F32 | WeightFormat::F16 | WeightFormat::BF16)
    }

    pub fn label(&self) -> String {
        match self {
            WeightFormat::F32 => "f32".into(),
            WeightFormat::F16 => "f16".into(),
            WeightFormat::BF16 => "bf16".into(),
            WeightFormat::Gptq => "gptq".into(),
            WeightFormat::Awq => "awq".into(),
            WeightFormat::Gguf(t) => format!("gguf:{t:?}").to_lowercase(),
        }
    }
}

/// Mixture-of-experts shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeMeta {
    /// Layers with routed experts (distinct layer indices of expert tensors).
    pub layers: usize,
    /// Routed experts per MoE layer.
    pub experts: usize,
    pub top_k: usize,
    /// Bytes of one routed expert in one layer (`expert_bytes_total / (layers * experts)`).
    pub expert_bytes: u64,
    /// `(hidden, moe_intermediate_size)` of one routed expert when config.json
    /// names it (17-07: Phase 14's `ExpertShape::expert_bytes` sizes the Q4_0 arena from it).
    pub expert_shape: Option<(usize, usize)>,
}

/// Everything the planner needs about a model, from metadata only.
#[derive(Debug, Clone)]
pub struct ModelMeta {
    pub id: String,
    pub arch: ModelArchitecture,
    /// `ModelConfig` as the runner reports it, with `num_layers = num_kv_layers`
    /// (exactly the server's `kv_layer_config(model)`).
    pub kv_cfg: ModelConfig,
    /// `ModelRunner::num_kv_layers()` (target layers + MTP layers).
    pub num_kv_layers: usize,
    /// Context limit of the checkpoint (`max_position_embeddings`, GGUF `context_length`).
    pub max_position: usize,
    /// Sum of all tensor bytes as stored.
    pub weight_bytes_total: u64,
    /// Routed-expert tensor bytes (`is_routed_expert_tensor`).
    pub expert_bytes_total: u64,
    /// `weight_bytes_total - expert_bytes_total`.
    pub non_expert_bytes: u64,
    /// Bytes of the input embedding table as stored (`model.embed_tokens.weight`,
    /// GGUF `token_embd.weight`; 0 when absent). The expert-offload loader keeps
    /// it on the host (14-07 VRAM diet), so offload rows do not charge it to VRAM.
    pub embed_bytes: u64,
    /// The lm_head is the embedding table (`tie_word_embeddings`, or no
    /// `lm_head.weight` / `output.weight` tensor): under offload the loader then
    /// needs a device copy for the lm_head, so the host table saves no VRAM.
    pub tied_embeddings: bool,
    /// Non-expert GPTQ `*.qweight` bytes. Under offload on CUDA the loader
    /// repacks them for Marlin and releases the raw copy, whose bytes stay in
    /// the CUDA memory pool (`budget::offload_resident_non_expert`).
    pub gptq_qweight_bytes: u64,
    pub moe: Option<MoeMeta>,
    pub weight_format: WeightFormat,
    /// Float dtype the server serves in with `--dtype auto` on CUDA sm_80+ (BF16).
    /// Planner callers on other hardware override it.
    pub serving_dtype: DType,
    /// `ModelRunner::supports_quantized_kv()` (MLA: false).
    pub supports_quantized_kv: bool,
}

/// Lenient view of the config.json keys every arch mapping reads.
#[derive(Debug, Default, Deserialize)]
struct RawCfg {
    #[serde(default)]
    hidden_size: usize,
    #[serde(default)]
    intermediate_size: usize,
    #[serde(default)]
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    num_hidden_layers: usize,
    #[serde(default)]
    vocab_size: usize,
    #[serde(default)]
    rms_norm_eps: Option<f64>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    num_nextn_predict_layers: Option<usize>,
    // MoE
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
}

/// One safetensors header entry.
#[derive(Debug, Deserialize)]
struct StEntry {
    #[serde(default)]
    dtype: String,
    #[serde(default)]
    data_offsets: [u64; 2],
}

/// Maximum safetensors header size we accept (the format caps it at 100 MB).
const MAX_ST_HEADER: u64 = 100 << 20;

/// Read one safetensors header: `(name, dtype, bytes)` per tensor. Reads only
/// the 8-byte length and the JSON header (tensor data is never touched).
pub(crate) fn read_safetensors_header(path: &Path) -> Result<Vec<(String, String, u64)>, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| format!("{}: header length: {e}", path.display()))?;
    let n = u64::from_le_bytes(len);
    if n > MAX_ST_HEADER {
        return Err(format!("{}: safetensors header too large ({n} bytes)", path.display()));
    }
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf).map_err(|e| format!("{}: header: {e}", path.display()))?;
    let map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&buf).map_err(|e| format!("{}: header JSON: {e}", path.display()))?;
    let mut out = Vec::with_capacity(map.len());
    for (name, v) in map {
        if name == "__metadata__" {
            continue;
        }
        let e: StEntry = serde_json::from_value(v).map_err(|e| format!("{}: tensor {name}: {e}", path.display()))?;
        let [a, b] = e.data_offsets;
        out.push((name, e.dtype, b.saturating_sub(a)));
    }
    Ok(out)
}

fn layer_index(name: &str) -> Option<usize> {
    let rest = name.split(".layers.").nth(1)?;
    rest.split('.').next()?.parse().ok()
}

/// The runner's `ModelConfig` for `arch` from config.json (mirrors the
/// constructors in safetensors_loader.rs and models/{deepseek,qwen_moe,phi3,mistral}.rs).
fn model_config_from_hf(c: &RawCfg, arch: ModelArchitecture) -> Result<ModelConfig, String> {
    if c.num_attention_heads == 0 || c.hidden_size == 0 || c.num_hidden_layers == 0 {
        return Err("config.json lacks hidden_size / num_attention_heads / num_hidden_layers".into());
    }
    let default_head = c.hidden_size / c.num_attention_heads;
    let (head_size, rope_dim) = match arch {
        ModelArchitecture::DeepSeekV2 => {
            let head = match (c.qk_nope_head_dim, c.qk_rope_head_dim) {
                (Some(n), Some(r)) => n + r,
                _ => default_head,
            };
            (head, c.qk_rope_head_dim.unwrap_or(default_head))
        }
        ModelArchitecture::Phi3 => {
            let head = c.head_dim.unwrap_or(default_head);
            (head, (head as f64 * c.partial_rotary_factor.unwrap_or(1.0)) as usize)
        }
        _ => {
            let head = c.head_dim.unwrap_or(default_head);
            (head, head)
        }
    };
    Ok(ModelConfig {
        hidden_size: c.hidden_size,
        intermediate_size: c.intermediate_size,
        num_heads: c.num_attention_heads,
        num_kv_heads: c.num_key_value_heads.unwrap_or(c.num_attention_heads),
        num_layers: c.num_hidden_layers,
        head_size,
        vocab_size: c.vocab_size,
        rms_norm_eps: c.rms_norm_eps.unwrap_or(1e-5),
        rope_theta: c.rope_theta.unwrap_or(10000.0) as f32,
        rope_dim,
        max_seq_len: c.max_position_embeddings.unwrap_or(4096),
    })
}

fn float_format(dtype: &str) -> Option<WeightFormat> {
    match dtype {
        "F32" => Some(WeightFormat::F32),
        "F16" => Some(WeightFormat::F16),
        "BF16" => Some(WeightFormat::BF16),
        _ => None,
    }
}

/// Split totals and MoE layer count from `(name, bytes)` pairs.
fn split_experts<'a>(tensors: impl Iterator<Item = (&'a str, u64)>, is_expert: impl Fn(&str) -> bool) -> (u64, u64, usize) {
    let (mut total, mut experts) = (0u64, 0u64);
    let mut layers = BTreeSet::new();
    for (name, b) in tensors {
        total += b;
        if is_expert(name) {
            experts += b;
            if let Some(i) = layer_index(name) {
                layers.insert(i);
            }
        }
    }
    (total, experts, layers.len())
}

fn moe_meta(experts_total: u64, layers: usize, experts: Option<usize>, top_k: Option<usize>, default_top_k: usize) -> Option<MoeMeta> {
    let experts = experts.unwrap_or(0);
    if experts_total == 0 || experts == 0 || layers == 0 {
        return None;
    }
    Some(MoeMeta {
        layers,
        experts,
        top_k: top_k.unwrap_or(default_top_k),
        expert_bytes: experts_total / (layers * experts) as u64,
        expert_shape: None,
    })
}

fn path_id(path: &Path) -> String {
    let name = if path.is_dir() { path.file_name() } else { path.file_stem() };
    name.map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string())
}

impl ModelMeta {
    /// Read model metadata from a safetensors directory or a GGUF file. Never
    /// reads tensor data.
    pub fn read(path: &Path) -> Result<ModelMeta, String> {
        if path.is_dir() {
            if !is_safetensors_dir(path) {
                return Err(format!("{}: no config.json + *.safetensors", path.display()));
            }
            Self::read_safetensors_dir(path)
        } else if path.is_file() {
            Self::read_gguf(path)
        } else {
            Err(format!("{}: no such model file or directory", path.display()))
        }
    }

    fn read_safetensors_dir(dir: &Path) -> Result<ModelMeta, String> {
        let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let probe: HfArchitectureProbe = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        let arch = ModelArchitecture::detect_checked(&probe.architectures, probe.model_type.as_deref())
            .map_err(|e| e.to_string())?;
        if arch.is_embedding_only() {
            return Err(format!("{arch:?} is an embedding-only model (no KV cache to plan)"));
        }
        let raw: RawCfg = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        let mut cfg = model_config_from_hf(&raw, arch)?;

        // Same shard set the loader opens: every *.safetensors in the dir.
        let mut shards: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        let mut tensors = Vec::new();
        for s in &shards {
            tensors.extend(read_safetensors_header(s)?);
        }

        let (total, experts_total, moe_layers) =
            split_experts(tensors.iter().map(|(n, _, b)| (n.as_str(), *b)), is_routed_expert_tensor);

        // MTP layers: only the Qwen2/Qwen3 runner builds them, and only when every
        // declared layer is present (else it loads without MTP).
        let mtp = match arch {
            ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3 => {
                let n = raw.num_nextn_predict_layers.unwrap_or(0);
                let present = (0..n).all(|i| {
                    let key = format!("model.mtp_layers.{i}.input_proj.weight");
                    tensors.iter().any(|(name, _, _)| *name == key)
                });
                if present { n } else { 0 }
            }
            _ => 0,
        };
        let num_kv_layers = cfg.num_layers + mtp;
        let max_position = cfg.max_seq_len;
        cfg.num_layers = num_kv_layers;

        let quant = detect_quant_config(dir).map_err(|e| e.to_string())?;
        let weight_format = match quant.map(|q| q.0) {
            Some(QuantizationMethod::Gptq) => WeightFormat::Gptq,
            Some(QuantizationMethod::Awq) => WeightFormat::Awq,
            _ => {
                // Dominant float dtype by bytes.
                let mut by: Vec<(WeightFormat, u64)> = Vec::new();
                for (_, dt, b) in &tensors {
                    if let Some(f) = float_format(dt) {
                        match by.iter_mut().find(|(g, _)| *g == f) {
                            Some(e) => e.1 += b,
                            None => by.push((f, *b)),
                        }
                    }
                }
                by.into_iter().max_by_key(|e| e.1).map(|e| e.0).unwrap_or(WeightFormat::BF16)
            }
        };

        let moe = match arch {
            ModelArchitecture::DeepSeekV2 => moe_meta(experts_total, moe_layers, raw.n_routed_experts, raw.num_experts_per_tok, 2),
            ModelArchitecture::Qwen2Moe | ModelArchitecture::Qwen3Moe | ModelArchitecture::Olmoe => {
                moe_meta(experts_total, moe_layers, raw.num_experts, raw.num_experts_per_tok, 1)
            }
            _ => None,
        };
        let moe = moe.map(|mut x| {
            x.expert_shape = raw.moe_intermediate_size.map(|i| (raw.hidden_size, i));
            x
        });
        let tensor_bytes = |name: &str| tensors.iter().filter(|(n, _, _)| n == name).map(|(_, _, b)| *b).sum::<u64>();
        let embed_bytes = tensor_bytes("model.embed_tokens.weight");
        let tied_embeddings = raw.tie_word_embeddings.unwrap_or(false) || !tensors.iter().any(|(n, _, _)| n == "lm_head.weight");
        let gptq_qweight_bytes = tensors
            .iter()
            .filter(|(n, _, _)| n.ends_with(".qweight") && !is_routed_expert_tensor(n))
            .map(|(_, _, b)| *b)
            .sum();

        Ok(ModelMeta {
            id: path_id(dir),
            arch,
            kv_cfg: cfg,
            num_kv_layers,
            max_position,
            weight_bytes_total: total,
            expert_bytes_total: experts_total,
            non_expert_bytes: total - experts_total,
            embed_bytes,
            tied_embeddings,
            gptq_qweight_bytes,
            moe,
            weight_format,
            serving_dtype: DType::BF16,
            supports_quantized_kv: arch != ModelArchitecture::DeepSeekV2,
        })
    }

    /// GGUF: header + tensor infos only (`gguf_file::Content::read`), with the
    /// metadata keys `LlamaModel::from_gguf` reads.
    fn read_gguf(path: &Path) -> Result<ModelMeta, String> {
        use candle_core::quantized::gguf_file::Content;
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let ct = Content::read(&mut f).map_err(|e| format!("{}: GGUF header: {e}", path.display()))?;
        let md = &ct.metadata;
        let arch_s = md
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "llama".to_string());
        let u = |k: &str| md.get(&format!("{arch_s}.{k}")).and_then(|v| v.to_u32().ok()).map(|v| v as usize);
        let fl = |k: &str| md.get(&format!("{arch_s}.{k}")).and_then(|v| v.to_f32().ok());
        let need = |k: &str| u(k).ok_or_else(|| format!("missing GGUF key: {arch_s}.{k}"));
        let num_heads = need("attention.head_count")?;
        let num_kv_heads = need("attention.head_count_kv")?;
        let num_layers = need("block_count")?;
        let hidden_size = need("embedding_length")?;
        let intermediate_size = need("feed_forward_length")?;
        let head_size = u("attention.key_length").unwrap_or(hidden_size / num_heads.max(1));
        let rope_dim = u("rope.dimension_count").unwrap_or(head_size);
        let max_seq_len = u("context_length").unwrap_or(4096);
        let vocab_size = ct
            .tensor_infos
            .get("token_embd.weight")
            .map(|t| t.shape.dims()[0])
            .ok_or("GGUF: missing token_embd.weight")?;
        let cfg = ModelConfig {
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            num_layers,
            head_size,
            vocab_size,
            rms_norm_eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f64,
            rope_theta: fl("rope.freq_base").unwrap_or(10000.0),
            rope_dim,
            max_seq_len,
        };
        let bytes = |t: &candle_core::quantized::gguf_file::TensorInfo| -> u64 {
            let n = t.shape.elem_count();
            (n / t.ggml_dtype.block_size() * t.ggml_dtype.type_size()) as u64
        };
        let (total, experts_total, moe_layers) = split_experts(
            ct.tensor_infos.iter().map(|(n, t)| (n.as_str(), bytes(t))),
            |n| n.contains("_exps."),
        );
        let mut by: Vec<(GgmlDType, u64)> = Vec::new();
        for t in ct.tensor_infos.values() {
            match by.iter_mut().find(|(g, _)| *g == t.ggml_dtype) {
                Some(e) => e.1 += bytes(t),
                None => by.push((t.ggml_dtype, bytes(t))),
            }
        }
        let dominant = by.into_iter().max_by_key(|e| e.1).map(|e| e.0).unwrap_or(GgmlDType::F32);
        let arch = match arch_s.as_str() {
            "qwen2" => ModelArchitecture::Qwen2,
            "qwen3" => ModelArchitecture::Qwen3,
            "phi3" => ModelArchitecture::Phi3,
            "mistral" => ModelArchitecture::Mistral,
            _ => ModelArchitecture::Llama,
        };
        let experts = md.get(&format!("{arch_s}.expert_count")).and_then(|v| v.to_u32().ok()).map(|v| v as usize);
        let top_k = md.get(&format!("{arch_s}.expert_used_count")).and_then(|v| v.to_u32().ok()).map(|v| v as usize);
        Ok(ModelMeta {
            id: md
                .get("general.name")
                .and_then(|v| v.to_string().ok())
                .cloned()
                .unwrap_or_else(|| path_id(path)),
            arch,
            kv_cfg: cfg,
            num_kv_layers: num_layers,
            max_position: max_seq_len,
            weight_bytes_total: total,
            expert_bytes_total: experts_total,
            non_expert_bytes: total - experts_total,
            embed_bytes: ct.tensor_infos.get("token_embd.weight").map_or(0, bytes),
            tied_embeddings: !ct.tensor_infos.contains_key("output.weight"),
            gptq_qweight_bytes: 0,
            moe: moe_meta(experts_total, moe_layers, experts, top_k, 1),
            weight_format: WeightFormat::Gguf(dominant),
            serving_dtype: DType::BF16,
            supports_quantized_kv: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::gpu_memory::activation_reserve;
    use crate::serving::models::ModelRunner;
    use crate::serving::quantization::{KVCacheDType, KvCacheSpec};
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::testing::{tiny_llama, tiny_mimo, tiny_moe, tiny_qwen_moe};
    use candle_core::Device;

    fn shard(dir: &Path) -> std::path::PathBuf {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .unwrap()
    }

    #[test]
    fn meta_reads_headers_only() {
        let d = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(d.path()).unwrap();
        let full = ModelMeta::read(d.path()).unwrap();
        // Truncate the shard right after its header: tensor data is gone.
        let p = shard(d.path());
        let bytes = std::fs::read(&p).unwrap();
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        assert_eq!(full.weight_bytes_total as usize, bytes.len() - 8 - n, "offsets cover all tensor data");
        std::fs::write(&p, &bytes[..8 + n]).unwrap();
        let trunc = ModelMeta::read(d.path()).unwrap();
        assert_eq!(trunc.weight_bytes_total, full.weight_bytes_total);
        assert_eq!(trunc.num_kv_layers, full.num_kv_layers);
        assert_eq!(trunc.kv_cfg.head_size, full.kv_cfg.head_size);
    }

    #[test]
    fn meta_dense() {
        let d = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(d.path()).unwrap();
        let m = ModelMeta::read(d.path()).unwrap();
        assert_eq!(m.arch, ModelArchitecture::Llama);
        assert!(m.moe.is_none());
        assert_eq!(m.expert_bytes_total, 0);
        assert_eq!(m.non_expert_bytes, m.weight_bytes_total);
        assert_eq!(m.max_position, tiny_llama::MAX_POS);
        assert_eq!(m.num_kv_layers, tiny_llama::NUM_LAYERS);
        assert_eq!(m.kv_cfg.num_kv_heads, tiny_llama::NUM_KV_HEADS);
        assert_eq!(m.weight_format, WeightFormat::F32);
        assert!(m.supports_quantized_kv);
        assert!(ModelMeta::read(&d.path().join("missing")).is_err());
    }

    #[test]
    fn meta_expert_split() {
        let d = tempfile::tempdir().unwrap();
        let p = tiny_qwen_moe::qwen3_moe_params();
        tiny_qwen_moe::write_tiny_qwen_moe(d.path(), &p).unwrap();
        let m = ModelMeta::read(d.path()).unwrap();
        assert_eq!(m.arch, ModelArchitecture::Qwen3Moe);
        assert!(m.expert_bytes_total > 0);
        assert_eq!(m.expert_bytes_total + m.non_expert_bytes, m.weight_bytes_total);
        let moe = m.moe.clone().expect("moe meta");
        assert_eq!(moe.experts, p.num_experts);
        assert_eq!(moe.top_k, p.top_k);
        assert_eq!(moe.layers, p.num_layers - p.mlp_only_layers.len());
        assert_eq!(moe.expert_bytes * (moe.layers * moe.experts) as u64, m.expert_bytes_total);
        // Recount expert bytes from the header with the loader's predicate.
        let hdr = read_safetensors_header(&shard(d.path())).unwrap();
        let experts: u64 = hdr.iter().filter(|(n, _, _)| is_routed_expert_tensor(n)).map(|t| t.2).sum();
        assert_eq!(experts, m.expert_bytes_total);
        // 17-07 re-fit: embed_tokens bytes, tie flag and non-expert qweight bytes from the header.
        let embed: u64 = hdr.iter().filter(|(n, _, _)| n == "model.embed_tokens.weight").map(|t| t.2).sum();
        assert!(embed > 0);
        assert_eq!(m.embed_bytes, embed);
        assert_eq!(m.tied_embeddings, !hdr.iter().any(|(n, _, _)| n == "lm_head.weight"));
        let qw: u64 = hdr.iter().filter(|(n, _, _)| n.ends_with(".qweight") && !is_routed_expert_tensor(n)).map(|t| t.2).sum();
        assert_eq!(m.gptq_qweight_bytes, qw);
    }

    #[test]
    fn meta_gguf() {
        use candle_core::quantized::{gguf_file, QTensor};
        use candle_core::Tensor;
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("tiny.gguf");
        let (vocab, hidden, heads, kv, layers) = (32usize, 64usize, 4u32, 2u32, 2u32);
        let embd = QTensor::quantize(&Tensor::zeros((vocab, hidden), DType::F32, &Device::Cpu).unwrap(), GgmlDType::F32).unwrap();
        let q = QTensor::quantize(&Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu).unwrap(), GgmlDType::Q8_0).unwrap();
        let md = [
            ("general.architecture", gguf_file::Value::String("llama".into())),
            ("general.name", gguf_file::Value::String("tiny-gguf".into())),
            ("llama.attention.head_count", gguf_file::Value::U32(heads)),
            ("llama.attention.head_count_kv", gguf_file::Value::U32(kv)),
            ("llama.block_count", gguf_file::Value::U32(layers)),
            ("llama.embedding_length", gguf_file::Value::U32(hidden as u32)),
            ("llama.feed_forward_length", gguf_file::Value::U32(128)),
            ("llama.context_length", gguf_file::Value::U32(2048)),
        ];
        let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            gguf_file::write(&mut f, &md_refs, &[("token_embd.weight", &embd), ("blk.0.attn_q.weight", &q)]).unwrap();
        }
        let m = ModelMeta::read(&path).unwrap();
        assert_eq!(m.id, "tiny-gguf");
        assert_eq!(m.arch, ModelArchitecture::Llama);
        assert_eq!(m.kv_cfg.vocab_size, vocab);
        assert_eq!(m.kv_cfg.head_size, hidden / heads as usize);
        assert_eq!(m.kv_cfg.num_kv_heads, kv as usize);
        assert_eq!(m.num_kv_layers, layers as usize);
        assert_eq!(m.max_position, 2048);
        let q8 = (hidden * hidden / GgmlDType::Q8_0.block_size() * GgmlDType::Q8_0.type_size()) as u64;
        assert_eq!(m.weight_bytes_total, (vocab * hidden * 4) as u64 + q8);
        assert_eq!(m.weight_format, WeightFormat::Gguf(GgmlDType::F32));
        assert!(m.moe.is_none());
    }

    /// The server's `kv_layer_config(model)`.
    fn loaded_kv_cfg(model: &dyn ModelRunner) -> ModelConfig {
        ModelConfig { num_layers: model.num_kv_layers(), ..model.config().clone() }
    }

    fn assert_consistent(dir: &Path, what: &str) {
        let m = ModelMeta::read(dir).unwrap();
        let model = load_model_from_safetensors(dir, &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
        let cfg = loaded_kv_cfg(model.as_ref());
        assert_eq!(m.num_kv_layers, model.num_kv_layers(), "{what}: num_kv_layers");
        assert_eq!(m.supports_quantized_kv, model.supports_quantized_kv(), "{what}: supports_quantized_kv");
        for dt in [DType::F32, DType::BF16] {
            let a = KvCacheSpec::new(KVCacheDType::Auto, dt, &m.kv_cfg, m.num_kv_layers, 16).unwrap();
            let b = KvCacheSpec::new(KVCacheDType::Auto, dt, &cfg, model.num_kv_layers(), 16).unwrap();
            assert_eq!(a.bytes_per_block(), b.bytes_per_block(), "{what}: bytes_per_block {dt:?}");
        }
        for kv in [KVCacheDType::Int8, KVCacheDType::K8V4] {
            let a = KvCacheSpec::new(kv, DType::BF16, &m.kv_cfg, m.num_kv_layers, 16).map(|s| s.bytes_per_block());
            let b = KvCacheSpec::new(kv, DType::BF16, &cfg, model.num_kv_layers(), 16).map(|s| s.bytes_per_block());
            assert_eq!(a, b, "{what}: {kv:?}");
        }
        assert_eq!(activation_reserve(&m.kv_cfg, 2048, 64, 1), activation_reserve(&cfg, 2048, 64, 1), "{what}: activation reserve");
        assert_eq!(m.max_position, model.config().max_seq_len, "{what}: max_position");
    }

    #[test]
    fn meta_kv_consistency() {
        let d = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(d.path()).unwrap();
        assert_consistent(d.path(), "tiny_llama");

        let d = tempfile::tempdir().unwrap();
        tiny_moe::write_tiny_moe(d.path()).unwrap();
        assert_consistent(d.path(), "tiny_moe (DeepSeek MLA)");
        assert!(!ModelMeta::read(d.path()).unwrap().supports_quantized_kv);

        let d = tempfile::tempdir().unwrap();
        tiny_qwen_moe::write_tiny_qwen_moe(d.path(), &tiny_qwen_moe::qwen3_moe_params()).unwrap();
        assert_consistent(d.path(), "tiny_qwen_moe (Qwen3-MoE)");

        let d = tempfile::tempdir().unwrap();
        tiny_mimo::write_tiny_mimo(d.path(), tiny_mimo::TinyMimoVariant::AttnNoisy).unwrap();
        assert_consistent(d.path(), "tiny_mimo (MTP)");
        let m = ModelMeta::read(d.path()).unwrap();
        assert_eq!(m.num_kv_layers, tiny_mimo::NUM_LAYERS + 1, "MTP layer counted");
    }
}
