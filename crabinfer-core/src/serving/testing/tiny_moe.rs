//! Synthetic tiny DeepSeekV2-format MoE model, written to disk at test time.
//!
//! Layout: 3 layers (layer 0 dense, layers 1-2 MoE with 8 routed experts,
//! top-2, plus 1 shared expert), MLA attention without q_lora. Weights come
//! from a seeded xorshift so two writes are byte-identical. The tokenizer is
//! character-level so distinct ASCII characters get distinct ids.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{Device, Result, Tensor};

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

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [-scale, scale].
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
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
        "pre_tokenizer": {
            "type": "Split",
            "pattern": { "Regex": "(?s)." },
            "behavior": "Isolated",
            "invert": false
        },
        "post_processor": null,
        "decoder": { "type": "Fuse" },
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]" }
    })
    .to_string()
}

fn config_json() -> String {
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

/// Write `config.json`, `model.safetensors` and `tokenizer.json` into `dir`.
pub fn write_tiny_moe(dir: &Path) -> Result<TinyMoeSpec> {
    std::fs::create_dir_all(dir)?;
    let dev = Device::Cpu;
    let mut rng = Xorshift(0x9E3779B97F4A7C15);
    let mut w: HashMap<String, Tensor> = HashMap::new();

    // Generation order must be fixed for determinism.
    let mut rand = |name: &str, shape: &[usize], w: &mut HashMap<String, Tensor>| -> Result<()> {
        let n: usize = shape.iter().product();
        let t = Tensor::from_vec(rng.vec(n, 0.05), shape.to_vec(), &dev)?;
        w.insert(name.to_string(), t);
        Ok(())
    };
    let ones = |name: &str, n: usize, w: &mut HashMap<String, Tensor>| -> Result<()> {
        w.insert(name.to_string(), Tensor::ones(n, candle_core::DType::F32, &dev)?);
        Ok(())
    };

    let head_qk = QK_NOPE + QK_ROPE;
    rand("model.embed_tokens.weight", &[VOCAB, HIDDEN], &mut w)?;
    ones("model.norm.weight", HIDDEN, &mut w)?;
    rand("lm_head.weight", &[VOCAB, HIDDEN], &mut w)?;

    for i in 0..NUM_LAYERS {
        let p = format!("model.layers.{i}");
        ones(&format!("{p}.input_layernorm.weight"), HIDDEN, &mut w)?;
        ones(&format!("{p}.post_attention_layernorm.weight"), HIDDEN, &mut w)?;
        rand(&format!("{p}.self_attn.q_proj.weight"), &[NUM_HEADS * head_qk, HIDDEN], &mut w)?;
        rand(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            &[KV_LORA + QK_ROPE, HIDDEN],
            &mut w,
        )?;
        ones(&format!("{p}.self_attn.kv_a_layernorm.weight"), KV_LORA, &mut w)?;
        rand(
            &format!("{p}.self_attn.kv_b_proj.weight"),
            &[NUM_HEADS * (QK_NOPE + V_HEAD), KV_LORA],
            &mut w,
        )?;
        rand(&format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, NUM_HEADS * V_HEAD], &mut w)?;

        if i == 0 {
            rand(&format!("{p}.mlp.gate_proj.weight"), &[DENSE_INTER, HIDDEN], &mut w)?;
            rand(&format!("{p}.mlp.up_proj.weight"), &[DENSE_INTER, HIDDEN], &mut w)?;
            rand(&format!("{p}.mlp.down_proj.weight"), &[HIDDEN, DENSE_INTER], &mut w)?;
        } else {
            rand(&format!("{p}.mlp.gate.weight"), &[N_ROUTED, HIDDEN], &mut w)?;
            for e in 0..N_ROUTED {
                let ep = format!("{p}.mlp.experts.{e}");
                rand(&format!("{ep}.gate_proj.weight"), &[EXPERT_INTER, HIDDEN], &mut w)?;
                rand(&format!("{ep}.up_proj.weight"), &[EXPERT_INTER, HIDDEN], &mut w)?;
                rand(&format!("{ep}.down_proj.weight"), &[HIDDEN, EXPERT_INTER], &mut w)?;
            }
            let sp = format!("{p}.mlp.shared_experts");
            rand(&format!("{sp}.gate_proj.weight"), &[EXPERT_INTER, HIDDEN], &mut w)?;
            rand(&format!("{sp}.up_proj.weight"), &[EXPERT_INTER, HIDDEN], &mut w)?;
            rand(&format!("{sp}.down_proj.weight"), &[HIDDEN, EXPERT_INTER], &mut w)?;
        }
    }

    candle_core::safetensors::save(&w, dir.join("model.safetensors"))?;
    std::fs::write(dir.join("config.json"), config_json())?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;

    Ok(TinyMoeSpec {
        hidden: HIDDEN,
        num_layers: NUM_LAYERS,
        num_heads: NUM_HEADS,
        n_routed_experts: N_ROUTED,
        num_experts_per_tok: TOP_K,
        vocab_size: VOCAB,
        max_position_embeddings: MAX_POS,
        eos_token_id: 0,
    })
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
}
