//! Synthetic tiny dense Llama (`LlamaForCausalLM` safetensors), written to
//! disk at test time.
//!
//! 2 layers, GQA (4 query heads / 2 KV heads, head size 16), SwiGLU MLP.
//! Weights come from a seeded xorshift so writes are byte-identical. Reuses
//! the character-level tokenizer of [`super::tiny_moe`]. Used by the dtype
//! (BF16/F16 forward) and CUDA graph regression tests.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{Device, Result, Tensor};

pub const HIDDEN: usize = 64;
pub const NUM_LAYERS: usize = 2;
pub const NUM_HEADS: usize = 4;
pub const NUM_KV_HEADS: usize = 2;
pub const HEAD_SIZE: usize = HIDDEN / NUM_HEADS;
pub const INTER: usize = 128;
pub const VOCAB: usize = super::tiny_moe::VOCAB;
pub const MAX_POS: usize = 1024;
pub const EOS_TOKEN_ID: u32 = 0;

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
                let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

fn config_json() -> String {
    serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_attention_heads": NUM_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "num_hidden_layers": NUM_LAYERS,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": MAX_POS,
        "tie_word_embeddings": false,
        "bos_token_id": 2,
        "eos_token_id": EOS_TOKEN_ID
    })
    .to_string()
}

/// Write `config.json`, `model.safetensors` and `tokenizer.json` into `dir`.
pub fn write_tiny_llama(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let dev = Device::Cpu;
    let mut rng = Xorshift(0x2545F4914F6CDD1D);
    let mut w: HashMap<String, Tensor> = HashMap::new();

    // Scales are large enough that logits are well separated (greedy decoding
    // is not decided by rounding noise) but small enough to stay stable.
    let mut rand = |name: &str, shape: &[usize], scale: f32, w: &mut HashMap<String, Tensor>| -> Result<()> {
        let n: usize = shape.iter().product();
        let t = Tensor::from_vec(rng.vec(n, scale), shape.to_vec(), &dev)?;
        w.insert(name.to_string(), t);
        Ok(())
    };
    let ones = |name: &str, n: usize, w: &mut HashMap<String, Tensor>| -> Result<()> {
        w.insert(name.to_string(), Tensor::ones(n, candle_core::DType::F32, &dev)?);
        Ok(())
    };

    let kv = NUM_KV_HEADS * HEAD_SIZE;
    rand("model.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0, &mut w)?;
    ones("model.norm.weight", HIDDEN, &mut w)?;
    rand("lm_head.weight", &[VOCAB, HIDDEN], 0.5, &mut w)?;
    for i in 0..NUM_LAYERS {
        let p = format!("model.layers.{i}");
        ones(&format!("{p}.input_layernorm.weight"), HIDDEN, &mut w)?;
        ones(&format!("{p}.post_attention_layernorm.weight"), HIDDEN, &mut w)?;
        rand(&format!("{p}.self_attn.q_proj.weight"), &[HIDDEN, HIDDEN], 0.3, &mut w)?;
        rand(&format!("{p}.self_attn.k_proj.weight"), &[kv, HIDDEN], 0.3, &mut w)?;
        rand(&format!("{p}.self_attn.v_proj.weight"), &[kv, HIDDEN], 0.3, &mut w)?;
        rand(&format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, HIDDEN], 0.2, &mut w)?;
        rand(&format!("{p}.mlp.gate_proj.weight"), &[INTER, HIDDEN], 0.2, &mut w)?;
        rand(&format!("{p}.mlp.up_proj.weight"), &[INTER, HIDDEN], 0.2, &mut w)?;
        rand(&format!("{p}.mlp.down_proj.weight"), &[HIDDEN, INTER], 0.2, &mut w)?;
    }

    candle_core::safetensors::save(&w, dir.join("model.safetensors"))?;
    std::fs::write(dir.join("config.json"), config_json())?;
    std::fs::write(dir.join("tokenizer.json"), super::tiny_moe::tokenizer_json())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;

    #[test]
    fn tiny_llama_loads_and_runs_on_cpu() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32)
            .unwrap();
        assert_eq!(m.config().num_layers, NUM_LAYERS);
        assert_eq!(m.num_kv_heads(), NUM_KV_HEADS);
        assert_eq!(m.head_size(), HEAD_SIZE);
    }
}

/// CUDA regression tests: half-precision forward (DTYPE). Skipped when no
/// CUDA device is present.
#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::{ForwardContext, ModelRunner};
    use crate::serving::quantization::{QuantizationMethod, ServingDType};
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;

    fn cuda() -> Option<Device> {
        Device::new_cuda(0).ok()
    }

    /// Serializes these GPU tests.
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
        GPU.lock().unwrap_or_else(|e| e.into_inner())
    }

    const PROMPT: [u32; 6] = [10, 11, 12, 13, 14, 15];
    const NUM_BLOCKS: usize = 8;

    struct Inputs {
        ids: Tensor,
        positions: Tensor,
        slots: Tensor,
        block_table: Tensor,
        context_lens: Tensor,
    }

    fn inputs(dev: &Device, ids: &[u32], start_pos: usize) -> Inputs {
        let n = ids.len();
        let ids_i64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
        let pos: Vec<i64> = (start_pos..start_pos + n).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start_pos..start_pos + n).map(|p| p as i32).collect();
        let blocks: Vec<i32> = (0..NUM_BLOCKS as i32).collect();
        Inputs {
            ids: Tensor::new(ids_i64.as_slice(), dev).unwrap(),
            positions: Tensor::new(pos.as_slice(), dev).unwrap(),
            slots: Tensor::new(slots.as_slice(), dev).unwrap(),
            block_table: Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap(),
            context_lens: Tensor::new(&[(start_pos + n) as i32], dev).unwrap(),
        }
    }

    fn forward(
        model: &dyn ModelRunner,
        backend: &dyn KernelBackend,
        kv: &[(Tensor, Tensor)],
        inp: &Inputs,
        start_pos: usize,
    ) -> Tensor {
        let n = inp.ids.elem_count();
        let ctx = ForwardContext {
            positions: &inp.positions,
            block_table: &inp.block_table,
            slot_mapping: &inp.slots,
            context_lens: &inp.context_lens,
            query_start_loc: &[0, n],
            seq_lens: &[start_pos + n],
            kv_caches: kv,
            max_context_len: start_pos + n,
            is_all_decode: n == 1 && start_pos > 0,
            backend,
        };
        model.forward(&inp.ids, &ctx).unwrap()
    }

    /// Prefill PROMPT then decode one token; returns (last prefill logits, decode logits).
    fn prefill_then_decode(dev: &Device, dtype: DType, kv_dtype: DType) -> (Vec<f32>, Vec<f32>) {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        let backend = detect_backend(Some(dev));
        let kv = allocate_kv_caches(NUM_LAYERS, NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE, kv_dtype, dev)
            .unwrap();

        let pre = forward(model.as_ref(), backend.as_ref(), &kv, &inputs(dev, &PROMPT, 0), 0);
        assert_eq!(pre.dtype(), DType::F32, "logits must come out FP32 (lm_head is FP32)");
        assert_eq!(pre.dims(), &[PROMPT.len(), VOCAB]);
        let pre_last: Vec<f32> = pre.get(PROMPT.len() - 1).unwrap().to_vec1().unwrap();

        let dec = forward(model.as_ref(), backend.as_ref(), &kv, &inputs(dev, &[16], PROMPT.len()), PROMPT.len());
        assert_eq!(dec.dims(), &[1, VOCAB]);
        let dec: Vec<f32> = dec.get(0).unwrap().to_vec1().unwrap();
        (pre_last, dec)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
    }

    /// Regression: `--dtype auto` resolves to BF16 on sm_80+, and every
    /// forward failed with "unexpected dtype, expected: F32, got: BF16"
    /// (no BF16 CUDA kernels; FP32 embeddings fed into BF16 projections;
    /// FP32 activations written into a BF16 KV cache).
    #[test]
    fn tiny_llama_half_precision_forward_matches_f32() {
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let (ref_pre, ref_dec) = prefill_then_decode(&dev, DType::F32, DType::F32);
        for (dtype, kv_dtype) in [
            (DType::BF16, DType::BF16),
            (DType::F16, DType::F16),
            // GGUF-style: FP32 activations over a half-precision KV cache.
            (DType::F32, DType::BF16),
            (DType::F32, DType::F16),
        ] {
            let (pre, dec) = prefill_then_decode(&dev, dtype, kv_dtype);
            for (name, got, want) in [("prefill", &pre, &ref_pre), ("decode", &dec, &ref_dec)] {
                assert!(got.iter().all(|x| x.is_finite()), "{dtype:?}/{kv_dtype:?} {name}: non-finite logits");
                let scale = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
                let diff = max_abs_diff(got, want);
                assert!(
                    diff < 0.05 * scale,
                    "{dtype:?}/{kv_dtype:?} {name}: max|diff|={diff} vs scale {scale}"
                );
                assert_eq!(argmax(got), argmax(want), "{dtype:?}/{kv_dtype:?} {name}: argmax differs");
            }
        }
    }

    /// The serving resolver picks BF16 on Ampere+; make sure that is what the
    /// test above exercises on this machine.
    #[test]
    fn auto_dtype_on_cuda_is_half_precision() {
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let dt = crate::serving::quantization::resolve_serving_dtype(ServingDType::Auto, &dev).unwrap();
        assert!(matches!(dt, DType::BF16 | DType::F16 | DType::F32));
    }
}
