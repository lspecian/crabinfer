//! Synthetic tiny MiMo (`MiMoForCausalLM` = Qwen2 + one MTP layer), written
//! to disk at test time.
//!
//! 2 layers, GQA (4 query heads / 2 KV heads, head size 16), q/k/v biases,
//! untied lm_head, one `model.mtp_layers.0` layer. Weights come from a seeded
//! xorshift so writes are byte-identical. Reuses the character-level tokenizer
//! of [`super::tiny_moe`].
//!
//! Variants:
//! - [`TinyMimoVariant::BigramIdentity`]: every target layer's `o_proj` and
//!   `down_proj` is zero, so hidden = emb(x) and the target is a bigram model
//!   `next = f(x)`. The MTP layer is an identity on the token half
//!   (`input_proj = [0 | I]`, zero `o_proj`/`down_proj`, unit norms), so
//!   `MTP(h_t, x_{t+1})` predicts `f(x_{t+1})`, exactly the target's prediction
//!   for position t+1: 100% MTP acceptance (except at position 0, where the
//!   token embedding is masked).
//! - [`TinyMimoVariant::AttnNoisy`]: random weights everywhere (attention and
//!   MTP KV matter), for rollback / mixed-acceptance tests.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{Device, Result, Tensor};

use super::tiny_moe::Xorshift;
use crate::serving::draft::RowsMeta;
use crate::serving::engine_loop::BatchInput;

pub const HIDDEN: usize = 64;
pub const NUM_LAYERS: usize = 2;
pub const NUM_HEADS: usize = 4;
pub const NUM_KV_HEADS: usize = 2;
pub const HEAD_SIZE: usize = HIDDEN / NUM_HEADS;
pub const INTER: usize = 128;
pub const VOCAB: usize = super::tiny_moe::VOCAB;
pub const MAX_POS: usize = 1024;
pub const EOS_TOKEN_ID: u32 = 0;
pub const RMS_EPS: f64 = 1e-6;
/// Blocks used by [`rows_ctx`]'s identity block table.
pub const NUM_BLOCKS: usize = 8;

/// Which weights to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TinyMimoVariant {
    /// Bigram target + identity MTP (100% MTP acceptance).
    BigramIdentity,
    /// Random target and MTP weights (attention matters).
    AttnNoisy,
}

fn config_json(num_nextn: usize) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["MiMoForCausalLM"],
        "model_type": "mimo",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "num_hidden_layers": NUM_LAYERS,
        "vocab_size": VOCAB,
        "rms_norm_eps": RMS_EPS,
        "rope_theta": 10000.0,
        "max_position_embeddings": MAX_POS,
        "attention_bias": true,
        "tie_word_embeddings": false,
        "num_nextn_predict_layers": num_nextn,
        "bos_token_id": 2,
        "eos_token_id": EOS_TOKEN_ID
    })
}

/// Write `config.json`, `model.safetensors` and `tokenizer.json` into `dir`.
pub fn write_tiny_mimo(dir: &Path, variant: TinyMimoVariant) -> Result<()> {
    write_tiny_mimo_custom(dir, variant, true, serde_json::json!({}))
}

/// Like [`write_tiny_mimo`], with control over whether the MTP tensors are
/// written and with `config_patch` keys merged over (or, when `null`, removed
/// from) the default config.
pub fn write_tiny_mimo_custom(
    dir: &Path,
    variant: TinyMimoVariant,
    mtp_tensors: bool,
    config_patch: serde_json::Value,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let w = weights(variant, mtp_tensors)?;
    candle_core::safetensors::save(&w, dir.join("model.safetensors"))?;
    let mut cfg = config_json(1);
    if let (Some(base), Some(patch)) = (cfg.as_object_mut(), config_patch.as_object()) {
        for (k, v) in patch {
            if v.is_null() {
                base.remove(k);
            } else {
                base.insert(k.clone(), v.clone());
            }
        }
    }
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    std::fs::write(dir.join("tokenizer.json"), super::tiny_moe::tokenizer_json())?;
    Ok(())
}

fn weights(variant: TinyMimoVariant, mtp_tensors: bool) -> Result<HashMap<String, Tensor>> {
    let dev = Device::Cpu;
    let mut rng = Xorshift(0x9E3779B97F4A7C15);
    let mut w: HashMap<String, Tensor> = HashMap::new();
    let bigram = variant == TinyMimoVariant::BigramIdentity;

    let mut rand = |name: &str, shape: &[usize], scale: f32, w: &mut HashMap<String, Tensor>| -> Result<()> {
        let n: usize = shape.iter().product();
        w.insert(name.to_string(), Tensor::from_vec(rng.vec(n, scale), shape.to_vec(), &dev)?);
        Ok(())
    };
    let ones = |name: &str, n: usize, w: &mut HashMap<String, Tensor>| -> Result<()> {
        w.insert(name.to_string(), Tensor::ones(n, candle_core::DType::F32, &dev)?);
        Ok(())
    };
    let zeros = |name: &str, shape: &[usize], w: &mut HashMap<String, Tensor>| -> Result<()> {
        w.insert(name.to_string(), Tensor::zeros(shape.to_vec(), candle_core::DType::F32, &dev)?);
        Ok(())
    };

    let kv = NUM_KV_HEADS * HEAD_SIZE;
    rand("model.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0, &mut w)?;
    ones("model.norm.weight", HIDDEN, &mut w)?;
    // Peaked lm_head: well-separated logits so argmax is not decided by noise.
    rand("lm_head.weight", &[VOCAB, HIDDEN], 1.0, &mut w)?;

    // Attention + MLP block shared by target layers and the MTP layer.
    let mut block = |p: &str, quiet: bool, w: &mut HashMap<String, Tensor>| -> Result<()> {
        ones(&format!("{p}.input_layernorm.weight"), HIDDEN, w)?;
        ones(&format!("{p}.post_attention_layernorm.weight"), HIDDEN, w)?;
        rand(&format!("{p}.self_attn.q_proj.weight"), &[HIDDEN, HIDDEN], 0.3, w)?;
        rand(&format!("{p}.self_attn.k_proj.weight"), &[kv, HIDDEN], 0.3, w)?;
        rand(&format!("{p}.self_attn.v_proj.weight"), &[kv, HIDDEN], 0.3, w)?;
        rand(&format!("{p}.self_attn.q_proj.bias"), &[HIDDEN], 0.1, w)?;
        rand(&format!("{p}.self_attn.k_proj.bias"), &[kv], 0.1, w)?;
        rand(&format!("{p}.self_attn.v_proj.bias"), &[kv], 0.1, w)?;
        rand(&format!("{p}.mlp.gate_proj.weight"), &[INTER, HIDDEN], 0.2, w)?;
        rand(&format!("{p}.mlp.up_proj.weight"), &[INTER, HIDDEN], 0.2, w)?;
        if quiet {
            zeros(&format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, HIDDEN], w)?;
            zeros(&format!("{p}.mlp.down_proj.weight"), &[HIDDEN, INTER], w)?;
        } else {
            rand(&format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, HIDDEN], 0.2, w)?;
            rand(&format!("{p}.mlp.down_proj.weight"), &[HIDDEN, INTER], 0.2, w)?;
        }
        Ok(())
    };
    for i in 0..NUM_LAYERS {
        block(&format!("model.layers.{i}"), bigram, &mut w)?;
    }

    if mtp_tensors {
        let p = "model.mtp_layers.0";
        block(p, bigram, &mut w)?;
        for n in ["token_layernorm", "hidden_layernorm", "final_layernorm"] {
            ones(&format!("{p}.{n}.weight"), HIDDEN, &mut w)?;
        }
        if bigram {
            // [0 | I]: identity on the embedding half (cat order: hidden, emb).
            let mut m = vec![0f32; HIDDEN * 2 * HIDDEN];
            for i in 0..HIDDEN {
                m[i * 2 * HIDDEN + HIDDEN + i] = 1.0;
            }
            w.insert(format!("{p}.input_proj.weight"), Tensor::from_vec(m, (HIDDEN, 2 * HIDDEN), &dev)?);
        } else {
            rand(&format!("{p}.input_proj.weight"), &[HIDDEN, 2 * HIDDEN], 0.2, &mut w)?;
        }
    }
    Ok(w)
}

/// Upload one sequence chunk (`tokens` at positions `start_pos..`) with an
/// identity layout: slot = position, block table `0..NUM_BLOCKS`. Build the
/// context with `.forward_context(kv, backend)` (no `ForwardContext` literal).
pub(crate) fn rows_ctx(tokens: &[u32], start_pos: usize, device: &Device) -> Result<BatchInput> {
    let slots: Vec<u32> = (start_pos..start_pos + tokens.len()).map(|p| p as u32).collect();
    let mut m = RowsMeta::default();
    m.push_chunk(tokens, start_pos, &slots, (0..NUM_BLOCKS as u32).collect());
    m.is_all_decode = start_pos > 0 && tokens.len() == 1;
    m.upload(device)
}

/// KV caches for `layers` layers in the fixture's head layout.
pub(crate) fn kv_caches(layers: usize, dtype: candle_core::DType, device: &Device) -> Result<Vec<(Tensor, Tensor)>> {
    crate::serving::engine_loop::allocate_kv_caches(
        layers,
        NUM_BLOCKS,
        NUM_KV_HEADS,
        HEAD_SIZE,
        crate::serving::kernels::BLOCK_SIZE,
        dtype,
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::kernels::detect_backend;
    use crate::serving::models::ModelRunner;
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::{load_model_from_safetensors, HfArchitectureProbe, ModelArchitecture};
    use candle_core::{DType, IndexOp};

    fn load(dir: &Path) -> Box<dyn ModelRunner> {
        load_model_from_safetensors(dir, &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap()
    }

    fn argmax(row: &Tensor) -> u32 {
        row.argmax(0).unwrap().to_scalar::<u32>().unwrap()
    }

    /// Greedy generation of `n` tokens with a fresh cache.
    fn greedy(model: &dyn ModelRunner, prompt: &[u32], n: usize) -> Vec<u32> {
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let kv = kv_caches(model.num_kv_layers(), DType::F32, &dev).unwrap();
        let b = rows_ctx(prompt, 0, &dev).unwrap();
        let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
        let mut tok = argmax(&l.get(prompt.len() - 1).unwrap());
        let mut out = vec![tok];
        for i in 1..n {
            let pos = prompt.len() + i - 1;
            let b = rows_ctx(&[tok], pos, &dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            let v: Vec<f32> = l.get(0).unwrap().to_vec1().unwrap();
            assert!(v.iter().all(|x| x.is_finite()), "non-finite logits at step {i}");
            tok = argmax(&l.get(0).unwrap());
            out.push(tok);
        }
        out
    }

    #[test]
    fn tiny_mimo_loads() {
        for variant in [TinyMimoVariant::BigramIdentity, TinyMimoVariant::AttnNoisy] {
            let d = tempfile::tempdir().unwrap();
            write_tiny_mimo(d.path(), variant).unwrap();
            let probe: HfArchitectureProbe =
                serde_json::from_str(&std::fs::read_to_string(d.path().join("config.json")).unwrap()).unwrap();
            assert_eq!(
                ModelArchitecture::detect(&probe.architectures, probe.model_type.as_deref()),
                ModelArchitecture::Qwen2
            );
            let a = load(d.path());
            assert_eq!(a.num_mtp_layers(), 1);
            let prompt: Vec<u32> = (10..18).collect();
            let g1 = greedy(a.as_ref(), &prompt, 32);
            let b = load(d.path());
            let g2 = greedy(b.as_ref(), &prompt, 32);
            assert_eq!(g1, g2, "{variant:?}: greedy not deterministic across loads");
        }
    }

    #[test]
    fn tiny_mimo_num_kv_layers_is_l_plus_1() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_mimo(d.path(), TinyMimoVariant::BigramIdentity).unwrap();
        let m = load(d.path());
        assert_eq!(m.num_layers(), NUM_LAYERS);
        assert_eq!(m.num_kv_layers(), NUM_LAYERS + 1);
    }

    #[test]
    fn bigram_identity_mtp_predicts_target() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_mimo(d.path(), TinyMimoVariant::BigramIdentity).unwrap();
        let m = load(d.path());
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let kv = kv_caches(m.num_kv_layers(), DType::F32, &dev).unwrap();
        let prompt: Vec<u32> = vec![10, 41, 7, 99, 23, 64, 5, 88];
        let n = prompt.len();

        // Target prefill (pre-norm hidden for every position).
        let b = rows_ctx(&prompt, 0, &dev).unwrap();
        let (logits, hidden) = m.forward_with_hidden(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
        let hidden = hidden.unwrap();

        // MTP catch-up: row t consumes (h_t, x_{t+1}) at position t, same slots.
        let next = &prompt[1..];
        let mb = rows_ctx(next, 0, &dev).unwrap();
        let rows: Vec<usize> = (0..n - 1).collect();
        let (mtp_logits, _) = m
            .mtp_forward(&hidden.i(0..n - 1).unwrap(), &mb.input_ids, &mb.forward_context(&kv, backend.as_ref()), 0, &rows)
            .unwrap();
        // Position 0's token embedding is masked (vLLM), so start at t = 1.
        for t in 1..n - 1 {
            assert_eq!(
                argmax(&mtp_logits.get(t).unwrap()),
                argmax(&logits.get(t + 1).unwrap()),
                "MTP at position {t} disagrees with the target's prediction for {}",
                t + 1
            );
        }

        // The bigram greedy sequence enters a cycle within 64 tokens.
        let g = greedy(m.as_ref(), &prompt, 64);
        let mut seen = std::collections::HashSet::new();
        assert!(g.iter().any(|t| !seen.insert(*t)), "no repeated token in 64 greedy steps: {g:?}");
    }
}
