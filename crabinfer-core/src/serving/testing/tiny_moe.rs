//! Synthetic tiny DeepSeek-format MoE models, written to disk at test time.
//!
//! The default fixture (`write_tiny_moe`, `TinyMoeParams::default()`) is the
//! Phase 11 one: 3 layers (layer 0 dense, layers 1-2 MoE with 8 routed
//! experts, top-2, plus 1 shared expert), MLA attention without q_lora. It is
//! byte-identical to the pre-Phase-12 writer (see `tiny_moe_default_unchanged`).
//!
//! Phase 12 variants (`ds_v2_yarn_params`, `ds_v2_group_params`,
//! `ds_v3_params`, `ds_poisoned_params`) write HF-parsable configs so
//! `scripts/moe_golden.py` can run them through transformers for golden
//! logits. Weights come from a seeded xorshift so two writes are
//! byte-identical. The tokenizer is character-level so distinct ASCII
//! characters get distinct ids.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};

pub const HIDDEN: usize = 64;
pub const NUM_LAYERS: usize = 3;
pub const NUM_HEADS: usize = 4;
pub const QK_NOPE: usize = 8;
pub const QK_ROPE: usize = 8;
pub const V_HEAD: usize = 16;
pub const KV_LORA: usize = 16;
pub const N_ROUTED: usize = 8;
pub const TOP_K: usize = 2;
pub const DENSE_INTER: usize = 128;
pub const EXPERT_INTER: usize = 32;
pub const VOCAB: usize = 128;
pub const MAX_POS: usize = 1024;

/// Scale of every random weight (uniform in `[-WEIGHT_SCALE, WEIGHT_SCALE]`).
pub(crate) const WEIGHT_SCALE: f32 = 0.05;
/// lm_head multiplier for the golden variants: peaks the logits so most
/// golden rows have a top1-top2 margin well above bf16 noise.
pub(crate) const PEAKED_LM_HEAD: f32 = 4.0;

/// Dimensions of the written fixture.
#[derive(Debug, Clone)]
pub struct TinyMoeSpec {
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
}

pub(crate) struct Xorshift(pub(crate) u64);

impl Xorshift {
    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [-scale, scale].
    pub(crate) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32; // [0,1)
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

/// Special tokens (ids 0..): `<|endoftext|>` first so EOS detection finds id 0.
const SPECIALS: &[&str] = &[
    "<|endoftext|>",
    "[UNK]",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|im_start|>",
    "<|im_end|>",
];

const CHARS: &str = "abcdefghijklmnopqrstuvwxyz0123456789 \n=;:-_.,/<>|[]{}()'\"!?#*+@";

/// Token id of a single character in the fixture tokenizer (lowercased).
pub fn char_token_id(c: char) -> Option<u32> {
    let c = c.to_ascii_lowercase();
    CHARS.chars().position(|x| x == c).map(|i| (SPECIALS.len() + i) as u32)
}

pub(crate) fn tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let mut id = 0u64;
    for s in SPECIALS {
        vocab.insert((*s).to_string(), id.into());
        id += 1;
    }
    for c in CHARS.chars() {
        vocab.insert(c.to_string(), id.into());
        id += 1;
    }
    let mut pad = 0;
    while (id as usize) < VOCAB {
        vocab.insert(format!("[PAD{pad}]"), id.into());
        id += 1;
        pad += 1;
    }
    let added: Vec<serde_json::Value> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({
                "id": i, "content": s, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": { "type": "Lowercase" },
        // `[\s\S]` (any char incl. newline) rather than `(?s).`: Python
        // tokenizers uses Oniguruma, which rejects the `(?s)` flag.
        "pre_tokenizer": {
            "type": "Split",
            "pattern": { "Regex": "[\\s\\S]" },
            "behavior": "Isolated",
            "invert": false
        },
        "post_processor": null,
        "decoder": { "type": "Fuse" },
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]" }
    })
    .to_string()
}

/// YaRN rope scaling, written as DeepSeek checkpoints do (`rope_scaling.type = "yarn"`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnSpec {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub mscale: f64,
    pub mscale_all_dim: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

/// Router semantics of the written config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsRouting {
    /// DeepSeek-V2 softmax + greedy top-k (V2-Lite).
    V2Greedy,
    /// DeepSeek-V2 softmax + group_limited_greedy.
    V2Group { n_group: usize, topk_group: usize },
    /// DeepSeek-V3 sigmoid + noaux_tc with `e_score_correction_bias` (BF16 on disk).
    V3 { n_group: usize, topk_group: usize },
}

/// Parameters of a tiny DeepSeek fixture. `Default` is exactly the Phase 11 fixture.
#[derive(Debug, Clone, PartialEq)]
pub struct TinyMoeParams {
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub n_routed: usize,
    pub n_shared: usize,
    pub top_k: usize,
    pub dense_inter: usize,
    pub expert_inter: usize,
    pub first_k_dense: usize,
    pub yarn: Option<YarnSpec>,
    pub routing: DsRouting,
    pub routed_scaling_factor: f64,
    pub norm_topk_prob: bool,
    /// Tokens equal to this char route to the poisoned expert (`n_routed - 1`)
    /// whose down_proj is all `+inf`. Put it at the START of the prompt.
    pub poisoned_trigger: Option<char>,
    /// Multiplier on lm_head (1.0 = plain random; golden variants use 4.0).
    pub lm_head_scale: f32,
    /// RMSNorm weights are `1 + U(-j, j)` (0 = all ones).
    pub norm_jitter: f32,
    pub seed: u64,
}

impl Default for TinyMoeParams {
    fn default() -> Self {
        Self {
            hidden: HIDDEN,
            num_layers: NUM_LAYERS,
            num_heads: NUM_HEADS,
            kv_lora: KV_LORA,
            qk_nope: QK_NOPE,
            qk_rope: QK_ROPE,
            v_head: V_HEAD,
            n_routed: N_ROUTED,
            n_shared: 1,
            top_k: TOP_K,
            dense_inter: DENSE_INTER,
            expert_inter: EXPERT_INTER,
            first_k_dense: 1,
            yarn: None,
            routing: DsRouting::V2Greedy,
            routed_scaling_factor: 1.0,
            norm_topk_prob: false,
            poisoned_trigger: None,
            lm_head_scale: 1.0,
            norm_jitter: 0.0,
            seed: 0x9E3779B97F4A7C15,
        }
    }
}

impl TinyMoeParams {
    /// Index of the poisoned expert, if this is the poisoned variant.
    pub fn poisoned_expert(&self) -> Option<usize> {
        self.poisoned_trigger.map(|_| self.n_routed - 1)
    }
}

/// DeepSeek-V2 with v_head != qk head and YaRN (V2-Lite style mscale).
pub fn ds_v2_yarn_params() -> TinyMoeParams {
    TinyMoeParams {
        hidden: 128,
        kv_lora: 32,
        qk_nope: 16,
        qk_rope: 8,
        v_head: 16,
        n_routed: 16,
        top_k: 4,
        dense_inter: 256,
        expert_inter: 128,
        yarn: Some(YarnSpec {
            factor: 8.0,
            original_max_position_embeddings: 128,
            mscale: 0.707,
            mscale_all_dim: 0.707,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }),
        lm_head_scale: PEAKED_LM_HEAD,
        norm_jitter: 0.2,
        seed: 0xD5_0002_0001,
        ..TinyMoeParams::default()
    }
}

/// DeepSeek-V2 softmax + group_limited_greedy (n_group 4, topk_group 2), scaling 2.0.
pub fn ds_v2_group_params() -> TinyMoeParams {
    TinyMoeParams {
        n_routed: 16,
        top_k: 4,
        routing: DsRouting::V2Group { n_group: 4, topk_group: 2 },
        routed_scaling_factor: 2.0,
        lm_head_scale: PEAKED_LM_HEAD,
        norm_jitter: 0.2,
        seed: 0xD5_0002_0002,
        ..TinyMoeParams::default()
    }
}

/// DeepSeek-V3: sigmoid + noaux_tc + e_score_correction_bias, renorm, scale 2.5.
pub fn ds_v3_params() -> TinyMoeParams {
    TinyMoeParams {
        n_routed: 16,
        top_k: 4,
        routing: DsRouting::V3 { n_group: 4, topk_group: 2 },
        routed_scaling_factor: 2.5,
        norm_topk_prob: true,
        lm_head_scale: PEAKED_LM_HEAD,
        norm_jitter: 0.2,
        seed: 0xD5_0003_0001,
        ..TinyMoeParams::default()
    }
}

/// Default dims + a `#`-triggered poisoned expert (MOE-06 guard tests).
pub fn ds_poisoned_params() -> TinyMoeParams {
    TinyMoeParams {
        poisoned_trigger: Some('#'),
        seed: 0xD5_0BAD_0001,
        ..TinyMoeParams::default()
    }
}

/// Pre-Phase-12 config, kept verbatim so the default fixture is unchanged.
fn legacy_config_json() -> String {
    serde_json::json!({
        "architectures": ["DeepseekV2ForCausalLM"],
        "model_type": "deepseek_v2",
        "hidden_size": HIDDEN,
        "intermediate_size": DENSE_INTER,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_HEADS,
        "num_hidden_layers": NUM_LAYERS,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": MAX_POS,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "n_routed_experts": N_ROUTED,
        "n_shared_experts": 1,
        "num_experts_per_tok": TOP_K,
        "first_k_dense_replace": 1,
        "tie_word_embeddings": false,
        "bos_token_id": 2,
        "eos_token_id": 0
    })
    .to_string()
}

/// Full HF-parsable DeepseekV2Config / DeepseekV3Config.
fn hf_config_json(p: &TinyMoeParams) -> String {
    let v3 = matches!(p.routing, DsRouting::V3 { .. });
    let (topk_method, n_group, topk_group, scoring) = match p.routing {
        DsRouting::V2Greedy => ("greedy", 1, 1, "softmax"),
        DsRouting::V2Group { n_group, topk_group } => {
            ("group_limited_greedy", n_group, topk_group, "softmax")
        }
        DsRouting::V3 { n_group, topk_group } => ("noaux_tc", n_group, topk_group, "sigmoid"),
    };
    let rope_scaling = match p.yarn {
        None => serde_json::Value::Null,
        Some(y) => serde_json::json!({
            "type": "yarn",
            "factor": y.factor,
            "original_max_position_embeddings": y.original_max_position_embeddings,
            "mscale": y.mscale,
            "mscale_all_dim": y.mscale_all_dim,
            "beta_fast": y.beta_fast,
            "beta_slow": y.beta_slow
        }),
    };
    serde_json::json!({
        "architectures": [if v3 { "DeepseekV3ForCausalLM" } else { "DeepseekV2ForCausalLM" }],
        "model_type": if v3 { "deepseek_v3" } else { "deepseek_v2" },
        "hidden_size": p.hidden,
        "intermediate_size": p.dense_inter,
        "moe_intermediate_size": p.expert_inter,
        "num_attention_heads": p.num_heads,
        "num_key_value_heads": p.num_heads,
        "num_hidden_layers": p.num_layers,
        "vocab_size": VOCAB,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": rope_scaling,
        "max_position_embeddings": MAX_POS,
        "q_lora_rank": null,
        "kv_lora_rank": p.kv_lora,
        "qk_nope_head_dim": p.qk_nope,
        "qk_rope_head_dim": p.qk_rope,
        "v_head_dim": p.v_head,
        "n_routed_experts": p.n_routed,
        "n_shared_experts": p.n_shared,
        "num_experts_per_tok": p.top_k,
        "first_k_dense_replace": p.first_k_dense,
        "moe_layer_freq": 1,
        "topk_method": topk_method,
        "n_group": n_group,
        "topk_group": topk_group,
        "norm_topk_prob": p.norm_topk_prob,
        "routed_scaling_factor": p.routed_scaling_factor,
        "scoring_func": scoring,
        "attention_bias": false,
        "tie_word_embeddings": false,
        "torch_dtype": "float32",
        "bos_token_id": 2,
        "eos_token_id": 0
    })
    .to_string()
}

/// Ordered tensor builder: every tensor is drawn from one xorshift stream in
/// call order (the order is part of the fixture format).
pub(crate) struct WeightBuilder {
    pub(crate) rng: Xorshift,
    pub(crate) tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)>,
    pub(crate) dtypes: HashMap<String, DType>,
}

impl WeightBuilder {
    pub(crate) fn new(seed: u64) -> Self {
        Self { rng: Xorshift(seed), tensors: BTreeMap::new(), dtypes: HashMap::new() }
    }
    pub(crate) fn rand(&mut self, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        let v = self.rng.vec(n, scale);
        self.tensors.insert(name.to_string(), (v, shape.to_vec()));
    }
    /// RMSNorm weight: all ones when `jitter == 0` (no rng draw), else `1 + U(-j, j)`.
    pub(crate) fn norm(&mut self, name: &str, n: usize, jitter: f32) {
        let v = if jitter == 0.0 {
            vec![1.0f32; n]
        } else {
            self.rng.vec(n, jitter).into_iter().map(|x| 1.0 + x).collect()
        };
        self.tensors.insert(name.to_string(), (v, vec![n]));
    }
    pub(crate) fn data_mut(&mut self, name: &str) -> &mut Vec<f32> {
        &mut self.tensors.get_mut(name).unwrap_or_else(|| panic!("no tensor {name}")).0
    }
    pub(crate) fn scale(&mut self, name: &str, s: f32) {
        if s != 1.0 {
            self.data_mut(name).iter_mut().for_each(|x| *x *= s);
        }
    }
    /// Zero row `r` of a 2D `[rows, cols]` tensor.
    pub(crate) fn zero_row(&mut self, name: &str, r: usize) {
        let cols = self.tensors[name].1[1];
        self.data_mut(name)[r * cols..(r + 1) * cols].iter_mut().for_each(|x| *x = 0.0);
    }
    pub(crate) fn into_tensors(self) -> Result<HashMap<String, Tensor>> {
        let mut out = HashMap::new();
        for (name, (v, shape)) in self.tensors {
            let t = Tensor::from_vec(v, shape, &Device::Cpu)?;
            let t = match self.dtypes.get(&name) {
                Some(&dt) if dt != DType::F32 => t.to_dtype(dt)?,
                _ => t,
            };
            out.insert(name, t);
        }
        Ok(out)
    }
}

/// Write `config.json`, `model.safetensors` and `tokenizer.json` into `dir`.
pub fn write_tiny_moe(dir: &Path) -> Result<TinyMoeSpec> {
    write_tiny_moe_with(dir, &TinyMoeParams::default())
}

/// Write a DeepSeek fixture with the given parameters.
pub fn write_tiny_moe_with(dir: &Path, p: &TinyMoeParams) -> Result<TinyMoeSpec> {
    std::fs::create_dir_all(dir)?;
    let w = build_deepseek(p)?;
    candle_core::safetensors::save(&w.into_tensors()?, dir.join("model.safetensors"))?;
    let cfg = if *p == TinyMoeParams::default() { legacy_config_json() } else { hf_config_json(p) };
    std::fs::write(dir.join("config.json"), cfg)?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;

    Ok(TinyMoeSpec {
        hidden: p.hidden,
        num_layers: p.num_layers,
        num_heads: p.num_heads,
        n_routed_experts: p.n_routed,
        num_experts_per_tok: p.top_k,
        vocab_size: VOCAB,
        max_position_embeddings: MAX_POS,
        eos_token_id: 0,
    })
}

fn build_deepseek(p: &TinyMoeParams) -> Result<WeightBuilder> {
    if p.hidden % p.num_heads != 0 || p.n_routed < p.top_k {
        return Err(candle_core::Error::Msg(format!("bad TinyMoeParams: {p:?}")));
    }
    if let DsRouting::V2Group { n_group, .. } | DsRouting::V3 { n_group, .. } = p.routing {
        if p.n_routed % n_group != 0 {
            return Err(candle_core::Error::Msg("n_routed must divide into n_group".into()));
        }
    }
    let (h, s, j) = (p.hidden, WEIGHT_SCALE, p.norm_jitter);
    let mut w = WeightBuilder::new(p.seed);
    let head_qk = p.qk_nope + p.qk_rope;
    // Generation order must be fixed for determinism (default = Phase 11 order).
    w.rand("model.embed_tokens.weight", &[VOCAB, h], s);
    w.norm("model.norm.weight", h, j);
    w.rand("lm_head.weight", &[VOCAB, h], s);
    w.scale("lm_head.weight", p.lm_head_scale);

    let is_moe = |i: usize| i >= p.first_k_dense;
    for i in 0..p.num_layers {
        let l = format!("model.layers.{i}");
        w.norm(&format!("{l}.input_layernorm.weight"), h, j);
        w.norm(&format!("{l}.post_attention_layernorm.weight"), h, j);
        w.rand(&format!("{l}.self_attn.q_proj.weight"), &[p.num_heads * head_qk, h], s);
        w.rand(&format!("{l}.self_attn.kv_a_proj_with_mqa.weight"), &[p.kv_lora + p.qk_rope, h], s);
        w.norm(&format!("{l}.self_attn.kv_a_layernorm.weight"), p.kv_lora, j);
        w.rand(
            &format!("{l}.self_attn.kv_b_proj.weight"),
            &[p.num_heads * (p.qk_nope + p.v_head), p.kv_lora],
            s,
        );
        w.rand(&format!("{l}.self_attn.o_proj.weight"), &[h, p.num_heads * p.v_head], s);

        if !is_moe(i) {
            w.rand(&format!("{l}.mlp.gate_proj.weight"), &[p.dense_inter, h], s);
            w.rand(&format!("{l}.mlp.up_proj.weight"), &[p.dense_inter, h], s);
            w.rand(&format!("{l}.mlp.down_proj.weight"), &[h, p.dense_inter], s);
        } else {
            w.rand(&format!("{l}.mlp.gate.weight"), &[p.n_routed, h], s);
            if matches!(p.routing, DsRouting::V3 { .. }) {
                // Bias large enough to change selections vs the raw sigmoid scores.
                let name = format!("{l}.mlp.gate.e_score_correction_bias");
                w.rand(&name, &[p.n_routed], 0.3);
                w.dtypes.insert(name, DType::BF16);
            }
            for e in 0..p.n_routed {
                let ep = format!("{l}.mlp.experts.{e}");
                w.rand(&format!("{ep}.gate_proj.weight"), &[p.expert_inter, h], s);
                w.rand(&format!("{ep}.up_proj.weight"), &[p.expert_inter, h], s);
                w.rand(&format!("{ep}.down_proj.weight"), &[h, p.expert_inter], s);
            }
            if p.n_shared > 0 {
                let si = p.expert_inter * p.n_shared;
                let sp = format!("{l}.mlp.shared_experts");
                w.rand(&format!("{sp}.gate_proj.weight"), &[si, h], s);
                w.rand(&format!("{sp}.up_proj.weight"), &[si, h], s);
                w.rand(&format!("{sp}.down_proj.weight"), &[h, si], s);
            }
        }
    }

    if let Some(trigger) = p.poisoned_trigger {
        poison(&mut w, p, trigger)?;
    }
    Ok(w)
}

/// Make expert `n_routed - 1` poisoned and reachable only from the trigger token.
///
/// Hidden dim 0 carries the trigger flag through the residual stream: the
/// trigger's embedding has +8 there, every other token -0.1, and row 0 of
/// every output projection is zeroed so nothing else writes dim 0. Router row
/// P reads dim 0 with weight +3 (all other rows 0), so P wins by a wide margin
/// on trigger positions and loses by a wide margin everywhere else.
fn poison(w: &mut WeightBuilder, p: &TinyMoeParams, trigger: char) -> Result<()> {
    let tid = char_token_id(trigger)
        .ok_or_else(|| candle_core::Error::Msg(format!("trigger {trigger:?} not in vocab")))? as usize;
    let h = p.hidden;
    let pe = p.n_routed - 1;
    {
        let emb = w.data_mut("model.embed_tokens.weight");
        for r in 0..VOCAB {
            emb[r * h] = if r == tid { 8.0 } else { -0.1 };
        }
    }
    for i in 0..p.num_layers {
        let l = format!("model.layers.{i}");
        w.zero_row(&format!("{l}.self_attn.o_proj.weight"), 0);
        if i < p.first_k_dense {
            w.zero_row(&format!("{l}.mlp.down_proj.weight"), 0);
            continue;
        }
        {
            let router = w.data_mut(&format!("{l}.mlp.gate.weight"));
            for e in 0..p.n_routed {
                router[e * h] = if e == pe { 3.0 } else { 0.0 };
            }
        }
        for e in 0..p.n_routed {
            w.zero_row(&format!("{l}.mlp.experts.{e}.down_proj.weight"), 0);
        }
        if p.n_shared > 0 {
            w.zero_row(&format!("{l}.mlp.shared_experts.down_proj.weight"), 0);
        }
        w.data_mut(&format!("{l}.mlp.experts.{pe}.down_proj.weight"))
            .iter_mut()
            .for_each(|x| *x = f32::INFINITY);
    }
    Ok(())
}

/// sha256 hex of a file (fixture drift checks).
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::Digest;
    let bytes = std::fs::read(path)?;
    Ok(sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::{is_safetensors_dir, load_model_from_safetensors};
    use candle_core::DType;
    use tokenizers::Tokenizer;

    #[test]
    fn tiny_moe_writes_valid_dir() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_moe(d.path()).unwrap();
        assert!(is_safetensors_dir(d.path()));
        assert!(d.path().join("tokenizer.json").exists());
    }

    #[test]
    fn tiny_moe_deterministic() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        write_tiny_moe(a.path()).unwrap();
        write_tiny_moe(b.path()).unwrap();
        let fa = std::fs::read(a.path().join("model.safetensors")).unwrap();
        let fb = std::fs::read(b.path().join("model.safetensors")).unwrap();
        assert_eq!(fa, fb);
    }

    #[test]
    fn tiny_moe_loads_on_cpu() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_moe(d.path()).unwrap();
        let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32)
            .unwrap();
        assert_eq!(m.config().num_layers, 3);
    }

    #[test]
    fn graph_capture_unsupported_for_moe() {
        use crate::serving::models::GraphCapture;
        let d = tempfile::tempdir().unwrap();
        write_tiny_moe(d.path()).unwrap();
        let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32)
            .unwrap();
        match m.graph_capture() {
            GraphCapture::Unsupported(r) => assert!(r.contains("MoE") && r.contains("MLA"), "{r}"),
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn tiny_moe_tokenizer_distinct_chars() {
        let d = tempfile::tempdir().unwrap();
        let spec = write_tiny_moe(d.path()).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let e1 = tok.encode("cch=1", false).unwrap();
        let e2 = tok.encode("cch=2", false).unwrap();
        assert_eq!(e1.get_ids().len(), 5);
        assert_ne!(e1.get_ids(), e2.get_ids());
        let ids: Vec<u32> = CHARS
            .chars()
            .map(|c| tok.token_to_id(&c.to_string()).unwrap())
            .collect();
        let uniq: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(uniq.len(), ids.len());
        assert_eq!(tok.get_vocab_size(true), spec.vocab_size);
        assert_eq!(tok.token_to_id("<|endoftext|>"), Some(0));
        // Chat-template specials encode as a single id.
        assert_eq!(tok.encode("<|eot_id|>", false).unwrap().get_ids().len(), 1);
        // Newline is a distinct token, not UNK.
        let nl = tok.encode("\n", false).unwrap();
        assert_eq!(nl.get_ids().len(), 1);
        assert_ne!(nl.get_ids()[0], tok.token_to_id("[UNK]").unwrap());
    }

    #[test]
    fn tiny_moe_generates_tokens_on_cpu() {
        let _ = tracing_subscriber::fmt().with_test_writer().try_init();
        let d = tempfile::tempdir().unwrap();
        let spec = write_tiny_moe(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32)
            .unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let prompt = tok.encode("hello world", false).unwrap().get_ids().to_vec();

        let handle = EngineHandle::start(
            model,
            tok,
            spec.eos_token_id,
            Device::Cpu,
            ServingEngineConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 256,
                block_size: 16,
                num_kv_cache_blocks: Some(64),
                enable_prefix_cache: false,
                enforce_eager: true,
                ..ServingEngineConfig::default()
            },
        )
        .unwrap();
        let mut rx = handle
            .submit(
                prompt,
                crate::serving::sequence::SamplingParams {
                    temperature: 0.0,
                    max_tokens: 4,
                    ..Default::default()
                },
            )
            .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let toks = rt.block_on(async {
            let mut v = Vec::new();
            while let Some(t) = rx.recv().await {
                let done = t.finish_reason.is_some();
                v.push(t);
                if done {
                    break;
                }
            }
            v
        });
        assert!(!toks.is_empty());
        let last = toks.last().unwrap().finish_reason.clone();
        assert!(
            matches!(
                last,
                Some(crate::serving::sequence::FinishReason::MaxTokens)
                    | Some(crate::serving::sequence::FinishReason::EndOfSequence)
            ),
            "unexpected finish reason: {last:?}"
        );
        for t in &toks {
            assert!((t.token_id as usize) < spec.vocab_size);
        }
        handle.shutdown();
    }

    /// sha256 of the Phase 11 writer's model.safetensors, captured before the
    /// TinyMoeParams refactor. Phase 11 tests depend on these exact bytes.
    const DEFAULT_SAFETENSORS_SHA256: &str =
        "56c32875c7d5762567f187da2a915e48ff2f4622ed658df695a4f6f05f879d29";
    const DEFAULT_CONFIG_JSON: &str = r#"{"architectures":["DeepseekV2ForCausalLM"],"model_type":"deepseek_v2","hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"num_hidden_layers":3,"vocab_size":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"max_position_embeddings":1024,"kv_lora_rank":16,"qk_nope_head_dim":8,"qk_rope_head_dim":8,"v_head_dim":16,"n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":2,"first_k_dense_replace":1,"tie_word_embeddings":false,"bos_token_id":2,"eos_token_id":0}"#;

    #[test]
    fn tiny_moe_default_unchanged() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_moe(d.path()).unwrap();
        assert_eq!(sha256_file(&d.path().join("model.safetensors")).unwrap(), DEFAULT_SAFETENSORS_SHA256);
        assert_eq!(std::fs::read_to_string(d.path().join("config.json")).unwrap(), DEFAULT_CONFIG_JSON);
        let e = tempfile::tempdir().unwrap();
        write_tiny_moe_with(e.path(), &TinyMoeParams::default()).unwrap();
        assert_eq!(sha256_file(&e.path().join("model.safetensors")).unwrap(), DEFAULT_SAFETENSORS_SHA256);
    }

    fn read_st(dir: &Path) -> HashMap<String, Tensor> {
        candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap()
    }

    fn variants() -> Vec<(&'static str, TinyMoeParams)> {
        vec![
            ("ds_v2_yarn", ds_v2_yarn_params()),
            ("ds_v2_group", ds_v2_group_params()),
            ("ds_v3", ds_v3_params()),
            ("ds_poisoned", ds_poisoned_params()),
        ]
    }

    #[test]
    fn ds_variants_write_deterministic_with_expected_keys() {
        for (name, p) in variants() {
            let a = tempfile::tempdir().unwrap();
            let b = tempfile::tempdir().unwrap();
            write_tiny_moe_with(a.path(), &p).unwrap();
            write_tiny_moe_with(b.path(), &p).unwrap();
            let ha = sha256_file(&a.path().join("model.safetensors")).unwrap();
            assert_eq!(ha, sha256_file(&b.path().join("model.safetensors")).unwrap(), "{name}");
            assert_ne!(ha, DEFAULT_SAFETENSORS_SHA256, "{name}");

            let st = read_st(a.path());
            let head_qk = p.qk_nope + p.qk_rope;
            assert_eq!(st["model.layers.0.self_attn.q_proj.weight"].dims(), &[p.num_heads * head_qk, p.hidden]);
            assert_eq!(
                st["model.layers.1.self_attn.kv_b_proj.weight"].dims(),
                &[p.num_heads * (p.qk_nope + p.v_head), p.kv_lora],
                "{name}"
            );
            assert_eq!(st["model.layers.1.self_attn.o_proj.weight"].dims(), &[p.hidden, p.num_heads * p.v_head]);
            assert_eq!(st["model.layers.1.mlp.gate.weight"].dims(), &[p.n_routed, p.hidden]);
            let last = p.n_routed - 1;
            assert_eq!(
                st[&format!("model.layers.2.mlp.experts.{last}.down_proj.weight")].dims(),
                &[p.hidden, p.expert_inter]
            );
            assert!(st.contains_key("model.layers.0.mlp.gate_proj.weight"));
            assert!(!st.contains_key("model.layers.0.mlp.gate.weight"));
            let bias = st.get("model.layers.1.mlp.gate.e_score_correction_bias");
            if matches!(p.routing, DsRouting::V3 { .. }) {
                assert_eq!(bias.unwrap().dtype(), DType::BF16);
                assert_eq!(bias.unwrap().dims(), &[p.n_routed]);
            } else {
                assert!(bias.is_none(), "{name}");
            }
            // Expected key count: 3 globals + per layer (2 norms + 5 attn) + mlp.
            let mut n = 3 + p.num_layers * 7;
            for i in 0..p.num_layers {
                n += if i < p.first_k_dense {
                    3
                } else {
                    1 + 3 * p.n_routed
                        + 3 * (p.n_shared > 0) as usize
                        + matches!(p.routing, DsRouting::V3 { .. }) as usize
                };
            }
            assert_eq!(st.len(), n, "{name}");

            let cfg: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(a.path().join("config.json")).unwrap()).unwrap();
            assert_eq!(cfg["moe_intermediate_size"], p.expert_inter);
            assert_eq!(cfg["v_head_dim"], p.v_head);
            assert!(cfg["q_lora_rank"].is_null());
            // The Rust loader accepts every variant.
            let m = load_model_from_safetensors(a.path(), &Device::Cpu, QuantizationMethod::None, DType::F32);
            assert!(m.is_ok(), "{name}: {:?}", m.err());
        }
    }

    #[test]
    fn ds_v2_yarn_config_has_rope_scaling() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_moe_with(d.path(), &ds_v2_yarn_params()).unwrap();
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.path().join("config.json")).unwrap()).unwrap();
        assert_eq!(cfg["rope_scaling"]["type"], "yarn");
        assert_eq!(cfg["rope_scaling"]["factor"], 8.0);
        assert_eq!(cfg["rope_scaling"]["original_max_position_embeddings"], 128);
        assert_ne!(cfg["v_head_dim"], serde_json::json!(16 + 8));
        let v3 = tempfile::tempdir().unwrap();
        write_tiny_moe_with(v3.path(), &ds_v3_params()).unwrap();
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(v3.path().join("config.json")).unwrap()).unwrap();
        assert_eq!(cfg["model_type"], "deepseek_v3");
        assert_eq!(cfg["topk_method"], "noaux_tc");
        assert_eq!(cfg["scoring_func"], "sigmoid");
        assert_eq!(cfg["routed_scaling_factor"], 2.5);
    }

    /// Host-side routing of a normalized hidden row through one router.
    fn router_logits(router: &[f32], h: usize, x: &[f32]) -> Vec<f32> {
        router.chunks(h).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }

    fn rms_normed(x: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let r = 1.0 / (ms + 1e-6).sqrt();
        x.iter().map(|v| v * r).collect()
    }

    #[test]
    fn poisoned_expert_only_reachable_from_trigger() {
        let p = ds_poisoned_params();
        let d = tempfile::tempdir().unwrap();
        write_tiny_moe_with(d.path(), &p).unwrap();
        let st = read_st(d.path());
        let h = p.hidden;
        let pe = p.poisoned_expert().unwrap();
        let emb: Vec<f32> = st["model.embed_tokens.weight"].flatten_all().unwrap().to_vec1().unwrap();
        let trig = char_token_id('#').unwrap() as usize;
        for layer in 1..p.num_layers {
            let down: Vec<f32> = st[&format!("model.layers.{layer}.mlp.experts.{pe}.down_proj.weight")]
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            assert!(down.iter().all(|v| v.is_infinite()));
            let router: Vec<f32> =
                st[&format!("model.layers.{layer}.mlp.gate.weight")].flatten_all().unwrap().to_vec1().unwrap();
            for tok in 0..VOCAB {
                let x = rms_normed(&emb[tok * h..(tok + 1) * h]);
                let lg = router_logits(&router, h, &x);
                let mut order: Vec<usize> = (0..p.n_routed).collect();
                order.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
                let chosen = &order[..p.top_k];
                assert_eq!(chosen.contains(&pe), tok == trig, "layer {layer} token {tok}: {lg:?}");
                if tok != trig {
                    // Clean tokens: P loses by a wide margin.
                    assert!(lg[pe] < lg[order[p.top_k - 1]] - 5.0);
                }
            }
            for name in ["self_attn.o_proj", "mlp.shared_experts.down_proj"] {
                let t: Vec<f32> =
                    st[&format!("model.layers.{layer}.{name}.weight")].get(0).unwrap().to_vec1().unwrap();
                assert!(t.iter().all(|&v| v == 0.0), "{name} row 0 must be zero");
            }
        }
        // Every other non-finite value is confined to the poisoned expert.
        for (k, t) in &st {
            if k.contains(&format!("experts.{pe}.down_proj")) {
                continue;
            }
            let v: Vec<f32> = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            assert!(v.iter().all(|x| x.is_finite()), "{k}");
        }
    }
}
