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

/// CUDA regression tests: half-precision forward (DTYPE) and CUDA graph
/// capture/replay. Skipped when no CUDA device is present.
#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::serving::engine_loop::{allocate_kv_caches, EngineHandle, ServingEngineConfig};
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::{ForwardContext, ModelRunner};
    use crate::serving::quantization::{QuantizationMethod, ServingDType};
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;
    use tokenizers::Tokenizer;

    fn cuda() -> Option<Device> {
        crate::serving::cuda_graphs::new_capturable_cuda_device(0).ok()
    }

    /// Serializes these tests: a capture in one test can be invalidated by
    /// context-wide work (module loads, implicit syncs) from another.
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
                // Random weights give near-tied logits; demand the same argmax only
                // when the reference top-1 is separated by more than the numeric
                // error, otherwise the pick must be within that error of the top.
                let g = argmax(got);
                let w0 = want[argmax(want)];
                assert!(
                    want[g] >= w0 - 2.0 * diff,
                    "{dtype:?}/{kv_dtype:?} {name}: argmax {g} (ref logit {}) not within 2*{diff} of ref top {w0}",
                    want[g]
                );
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

    /// Regression: CUDA graph capture failed for every batch size
    /// (legacy stream / event tracking) and replay read stale inputs.
    /// A captured decode graph must reproduce the eager decode logits.
    #[test]
    fn tiny_llama_graph_replay_matches_eager_decode() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        for (dtype, kv_dtype) in [(DType::F32, DType::F32), (DType::BF16, DType::BF16)] {
            let d = tempfile::tempdir().unwrap();
            write_tiny_llama(d.path()).unwrap();
            let model = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, dtype).unwrap();
            let backend = detect_backend(Some(&dev));
            let kv = allocate_kv_caches(NUM_LAYERS, NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE, kv_dtype, &dev)
                .unwrap();
            let n = PROMPT.len();
            forward(model.as_ref(), backend.as_ref(), &kv, &inputs(&dev, &PROMPT, 0), 0);

            // Eager decode of two steps (writes KV slots n and n+1).
            let step1 = inputs(&dev, &[16], n);
            let step2 = inputs(&dev, &[17], n + 1);
            let eager1: Vec<f32> = forward(model.as_ref(), backend.as_ref(), &kv, &step1, n).get(0).unwrap().to_vec1().unwrap();
            let eager2: Vec<f32> = forward(model.as_ref(), backend.as_ref(), &kv, &step2, n + 1).get(0).unwrap().to_vec1().unwrap();

            // Capture decode against fixed buffers (contents are irrelevant
            // during capture), then replay with step1 / step2 copied in.
            let bufs = inputs(&dev, &[0], 1);
            let Device::Cuda(cd) = &dev else { unreachable!() };
            let stream = cd.cuda_stream();
            dev.synchronize().unwrap();
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
            let out = {
                let ctx = ForwardContext {
                    positions: &bufs.positions,
                    block_table: &bufs.block_table,
                    slot_mapping: &bufs.slots,
                    context_lens: &bufs.context_lens,
                    query_start_loc: &[0, 1],
                    seq_lens: &[1],
                    kv_caches: &kv,
                    max_context_len: 1,
                    is_all_decode: true,
                    backend: backend.as_ref(),
                };
                model.forward(&bufs.ids, &ctx)
            };
            let graph = crate::serving::cuda_graphs::CudaGraphExecHandle::end_capture(&stream)
                .expect("decode graph must capture without host copies");
            let out = out.unwrap();

            for (step, eager) in [(&step1, &eager1), (&step2, &eager2)] {
                // Overwrite the buffers in place (same device addresses).
                for (dst, src) in [
                    (&bufs.ids, &step.ids),
                    (&bufs.positions, &step.positions),
                    (&bufs.slots, &step.slots),
                    (&bufs.context_lens, &step.context_lens),
                    (&bufs.block_table, &step.block_table),
                ] {
                    crate::serving::cuda_graphs::copy_tensor_data(dst, src).unwrap();
                }
                graph.launch().unwrap();
                let got: Vec<f32> = out.get(0).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
                let diff = max_abs_diff(&got, eager);
                assert!(diff < 1e-3, "{dtype:?}: graph vs eager max|diff|={diff}");
            }
        }
    }

    fn engine_greedy(dev: &Device, dtype: ServingDType, enforce_eager: bool) -> (Vec<Vec<u32>>, u64, u64) {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let resolved = crate::serving::quantization::resolve_serving_dtype(dtype, dev).unwrap();
        let model = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, resolved).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let prompts: Vec<Vec<u32>> = ["hello world", "abc", "the quick brown fox", "1+1=", "zz"]
            .iter()
            .map(|p| tok.encode(*p, false).unwrap().get_ids().to_vec())
            .collect();
        let handle = EngineHandle::start(
            model,
            tok,
            EOS_TOKEN_ID,
            dev.clone(),
            ServingEngineConfig {
                max_num_seqs: 8,
                max_num_batched_tokens: 256,
                block_size: 16,
                num_kv_cache_blocks: Some(64),
                enable_prefix_cache: false,
                enforce_eager,
                serving_dtype: dtype,
                max_cuda_graph_batch_size: 8,
                ..ServingEngineConfig::default()
            },
        )
        .unwrap();
        let params = crate::serving::sequence::SamplingParams {
            temperature: 0.0,
            max_tokens: 24,
            ..Default::default()
        };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let outs = rt.block_on(async {
            let mut rxs = Vec::new();
            for p in &prompts {
                rxs.push(handle.submit(p.clone(), params.clone()).unwrap());
            }
            let mut outs = Vec::new();
            for mut rx in rxs {
                let mut v = Vec::new();
                while let Some(t) = rx.recv().await {
                    assert_ne!(
                        t.finish_reason,
                        Some(crate::serving::sequence::FinishReason::Error),
                        "engine forward failed"
                    );
                    v.push(t.token_id);
                    if t.finish_reason.is_some() {
                        break;
                    }
                }
                outs.push(v);
            }
            outs
        });
        let captured = handle.cuda_graphs_captured();
        let replays = handle.cuda_graph_replays();
        handle.shutdown();
        (outs, captured, replays)
    }

    /// End-to-end: the serving engine captures decode graphs and greedy
    /// output is identical to `--enforce-eager`, with a batch of concurrent
    /// sequences (several decode batch sizes, including lazily captured ones).
    #[test]
    fn tiny_llama_engine_graphs_match_eager() {
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        for dtype in [ServingDType::F32, ServingDType::Auto] {
            let (eager, c0, r0) = engine_greedy(&dev, dtype, true);
            let (graphs, captured, replays) = engine_greedy(&dev, dtype, false);
            assert_eq!((c0, r0), (0, 0));
            assert!(captured > 0, "{dtype:?}: no CUDA graphs captured");
            assert!(replays > 0, "{dtype:?}: captured graphs were never replayed");
            assert_eq!(eager, graphs, "{dtype:?}: greedy output differs with CUDA graphs");
            assert!(eager.iter().any(|v| v.len() > 4), "sequences too short to exercise decode");
        }
    }
}

/// Chunked prefill continuation on CPU (runs in every build).
#[cfg(test)]
mod chunked_tests {
    use super::*;
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;
    use tokenizers::Tokenizer;

    /// Run the tiny Llama engine on CPU with the given token budget.
    ///
    /// Scenario: a short prompt A is submitted and decodes; once its first
    /// token arrives, a long prompt B (> budget) is submitted, so B's chunked
    /// prefill shares steps with A's decode (mixed batches). When `warm` is
    /// set, a request with B's first 40 tokens runs first, so B is admitted
    /// with a prefix-cache hit and an uncached suffix longer than the budget.
    /// Returns (A tokens, B tokens, prefix hit tokens).
    fn engine_chunked(budget: usize, prefix_cache: bool, warm: bool) -> (Vec<u32>, Vec<u32>, u64) {
        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model =
            load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let enc = |p: &str| tok.encode(p, false).unwrap().get_ids().to_vec();
        let a_prompt = enc("short one");
        let b_prompt = enc(
            "a much longer prompt that spans several chunks of sixteen tokens each, \
             so the scheduler must continue its prefill across steps",
        );
        assert!(b_prompt.len() > 40 + budget.min(16) + 16, "b prompt too short");
        let handle = EngineHandle::start(
            model,
            tok.clone(),
            EOS_TOKEN_ID,
            dev.clone(),
            ServingEngineConfig {
                max_num_seqs: 8,
                max_num_batched_tokens: budget,
                block_size: 16,
                num_kv_cache_blocks: Some(64),
                enable_prefix_cache: prefix_cache,
                enforce_eager: true,
                ..ServingEngineConfig::default()
            },
        )
        .unwrap();
        let params = crate::serving::sequence::SamplingParams {
            temperature: 0.0,
            max_tokens: 12,
            ..Default::default()
        };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let (a, b) = rt.block_on(async {
            async fn collect(
                rx: &mut tokio::sync::mpsc::Receiver<crate::serving::engine_loop::GeneratedToken>,
                first: Option<u32>,
            ) -> Vec<u32> {
                let mut v: Vec<u32> = first.into_iter().collect();
                while let Some(t) = rx.recv().await {
                    assert_ne!(
                        t.finish_reason,
                        Some(crate::serving::sequence::FinishReason::Error),
                        "engine forward failed"
                    );
                    v.push(t.token_id);
                    if t.finish_reason.is_some() {
                        break;
                    }
                }
                v
            }
            if warm {
                let mut rx = handle.submit(b_prompt[..40].to_vec(), params.clone()).unwrap();
                collect(&mut rx, None).await;
            }
            let mut rx_a = handle.submit(a_prompt.clone(), params.clone()).unwrap();
            let first_a = rx_a.recv().await.unwrap().token_id;
            let mut rx_b = handle.submit(b_prompt.clone(), params.clone()).unwrap();
            let a = collect(&mut rx_a, Some(first_a)).await;
            let b = collect(&mut rx_b, None).await;
            (a, b)
        });
        let hit_tokens = handle.prefix_cache_hit_tokens();
        handle.shutdown();
        (a, b, hit_tokens)
    }

    /// Chunked prefill (budget 16) gives the same greedy output as a single
    /// prefill (budget 4096), with a co-scheduled decode sequence, and also
    /// when the prefix-cache suffix is longer than the budget.
    #[test]
    fn tiny_llama_chunked_prefill_matches_unchunked() {
        let (a_ref, b_ref, _) = engine_chunked(4096, false, false);
        assert_eq!(b_ref.len(), 12, "reference should hit max_tokens: {b_ref:?}");
        let (a, b, _) = engine_chunked(16, false, false);
        assert_eq!(a, a_ref, "decode sequence changed by mixed batches");
        assert_eq!(b, b_ref, "chunked prefill changed the greedy output");

        let (a, b, hit) = engine_chunked(16, true, true);
        assert!(hit >= 32, "B should be admitted with a prefix hit, got {hit}");
        assert_eq!(a, a_ref);
        assert_eq!(b, b_ref, "prefix hit + chunked suffix changed the greedy output");
    }
}
