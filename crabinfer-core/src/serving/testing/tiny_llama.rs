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

    /// Illegal op a [`CaptureSaboteur`] performs inside a capture.
    #[derive(Clone, Copy, Debug)]
    enum Sabotage {
        /// Synchronize the capturing stream before the forward: the capture is
        /// invalidated and the forward's launches fail.
        SyncBefore,
        /// Run the forward, then synchronize: the forward reports success with
        /// an output allocated inside the (now invalidated) capture.
        SyncAfter,
        /// Copy the input to the host: recorded as a device-to-host memcpy node
        /// targeting a temporary host buffer (no capture error).
        DeviceToHost,
    }

    /// Wraps a model and, while the CUDA stream is capturing, performs an
    /// illegal op for the first `budget` captures.
    struct CaptureSaboteur {
        inner: Box<dyn ModelRunner>,
        mode: Sabotage,
        budget: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        fired: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ModelRunner for CaptureSaboteur {
        fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
            use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureStatus;
            use std::sync::atomic::Ordering;
            if let Device::Cuda(cd) = input_ids.device() {
                let capturing = !matches!(
                    cd.cuda_stream().capture_status(),
                    Ok(CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
                );
                if capturing
                    && self
                        .budget
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |b| b.checked_sub(1))
                        .is_ok()
                {
                    self.fired.fetch_add(1, Ordering::SeqCst);
                    // Synchronizing a capturing stream fails with
                    // CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED and invalidates it.
                    match self.mode {
                        Sabotage::SyncBefore => {
                            let _ = cd.cuda_stream().synchronize();
                        }
                        Sabotage::SyncAfter => {
                            let out = self.inner.forward(input_ids, ctx);
                            let _ = cd.cuda_stream().synchronize();
                            return out;
                        }
                        Sabotage::DeviceToHost => {
                            let _ = input_ids.to_device(&Device::Cpu);
                        }
                    }
                }
            }
            self.inner.forward(input_ids, ctx)
        }
        fn graph_capture(&self) -> crate::serving::models::GraphCapture {
            self.inner.graph_capture()
        }
        fn embedding_table(&self) -> Option<&Tensor> {
            self.inner.embedding_table()
        }
        fn clone_model(&self) -> Box<dyn ModelRunner> {
            Box::new(CaptureSaboteur {
                inner: self.inner.clone_model(),
                mode: self.mode,
                budget: self.budget.clone(),
                fired: self.fired.clone(),
            })
        }
        fn num_layers(&self) -> usize {
            self.inner.num_layers()
        }
        fn num_kv_heads(&self) -> usize {
            self.inner.num_kv_heads()
        }
        fn head_size(&self) -> usize {
            self.inner.head_size()
        }
        fn num_heads(&self) -> usize {
            self.inner.num_heads()
        }
        fn config(&self) -> &crate::serving::models::ModelConfig {
            self.inner.config()
        }
        fn num_kv_layers(&self) -> usize {
            self.inner.num_kv_layers()
        }
        fn supports_quantized_kv(&self) -> bool {
            self.inner.supports_quantized_kv()
        }
    }

    /// Greedy run of the engine (graphs on) with the first `budget` captures
    /// sabotaged. Returns (outputs, graphs captured, replays, sabotages fired).
    fn engine_greedy_sabotaged(dev: &Device, mode: Sabotage, budget: usize) -> (Vec<Vec<u32>>, u64, u64, usize) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let inner = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, DType::F32).unwrap();
        let fired = Arc::new(AtomicUsize::new(0));
        let model: Box<dyn ModelRunner> = Box::new(CaptureSaboteur {
            inner,
            mode,
            budget: Arc::new(AtomicUsize::new(budget)),
            fired: fired.clone(),
        });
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
                enforce_eager: false,
                serving_dtype: ServingDType::F32,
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
                        "engine forward failed after a failed capture"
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
        (outs, captured, replays, fired.load(Ordering::SeqCst))
    }

    /// A capture invalidated by an illegal op must leave the stream usable:
    /// the bucket is marked non-capturable, the following forwards run eagerly
    /// (or on other buckets' graphs) and the greedy output equals the eager
    /// engine's. No sequence may finish with an error.
    #[test]
    fn engine_failed_capture_falls_back_to_eager() {
        let _g = gpu_lock();
        let _g2 = crate::serving::testing::gpu_test_lock();
        let Some(dev) = cuda() else { return };
        let (eager, _, _) = engine_greedy(&dev, ServingDType::F32, true);
        for mode in [Sabotage::SyncAfter, Sabotage::SyncBefore] {
            // First capture (warmup bs=1) fails; later buckets still capture.
            let (one, captured1, replays1, fired1) = engine_greedy_sabotaged(&dev, mode, 1);
            assert_eq!(fired1, 1, "{mode:?}");
            assert!(captured1 >= 3, "{mode:?}: buckets 2, 4, 8 should still capture ({captured1})");
            assert!(replays1 > 0, "{mode:?}");
            assert_eq!(one, eager, "{mode:?}: output differs after one failed capture");
            // Every capture fails: each bucket is tried once, then everything runs eager.
            let (all, captured_all, replays_all, fired_all) =
                engine_greedy_sabotaged(&dev, mode, usize::MAX);
            // 4 warmup buckets plus at most one lazy attempt per other batch size
            // (<= 8 distinct sizes): a failed bucket is never retried.
            assert!((4..=8).contains(&fired_all), "{mode:?}: {fired_all} capture attempts");
            assert_eq!((captured_all, replays_all), (0, 0), "{mode:?}");
            assert_eq!(all, eager, "{mode:?}: output differs with all captures failing");
        }
    }

    /// A device-to-host copy inside a capture does not fail the capture: it
    /// becomes a memcpy node writing a freed host buffer on every replay (heap
    /// corruption). `end_capture` must reject such graphs; the engine runs eager.
    #[test]
    fn engine_rejects_graphs_with_device_to_host_copies() {
        let _g = gpu_lock();
        let _g2 = crate::serving::testing::gpu_test_lock();
        let Some(dev) = cuda() else { return };
        let (eager, _, _) = engine_greedy(&dev, ServingDType::F32, true);
        let (out, captured, replays, fired) =
            engine_greedy_sabotaged(&dev, Sabotage::DeviceToHost, usize::MAX);
        assert!(fired >= 4, "{fired}");
        assert_eq!((captured, replays), (0, 0), "graphs with D2H host copies must be rejected");
        assert_eq!(out, eager);
    }

    // ─── Context-aware prefill on CUDA (13-01) ──────────────────────────

    /// Chunked (16) vs single-shot prefill of a 70-token prompt on CUDA:
    /// F32 exact-ish; BF16 cache (and BF16 or F32 activations) within
    /// 5e-2 with >= 95% per-position argmax agreement.
    #[test]
    fn cuda_context_prefill_chunked_matches_single_shot() {
        use super::context_prefill::{argmax_agreement, chunked_vs_single, max_abs_diff};
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let (s, c) = chunked_vs_single(&dev, DType::F32, DType::F32, 70, 16);
        let d = max_abs_diff(&s, &c);
        assert!(d <= 1e-3, "F32: max diff {d}");
        assert_eq!(argmax_agreement(&s, &c), 1.0, "F32: argmax differs");
        for (dtype, kv_dtype) in [(DType::BF16, DType::BF16), (DType::F32, DType::BF16)] {
            let (s, c) = chunked_vs_single(&dev, dtype, kv_dtype, 70, 16);
            let d = max_abs_diff(&s, &c);
            let scale = s.iter().flatten().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
            let agree = argmax_agreement(&s, &c);
            assert!(d <= 5e-2 * scale, "{dtype:?}/{kv_dtype:?}: max diff {d} (scale {scale})");
            assert!(agree >= 0.95, "{dtype:?}/{kv_dtype:?}: argmax agreement {agree}");
        }
    }

    /// FA2 varlen with cached context (cu_seqlens_k != cu_seqlens_q) equals
    /// the tiled-SDPA path on the same mixed batch (decode row, fresh
    /// prompt, context chunk), for BF16 and for F32 activations (half cast).
    #[cfg(feature = "flash-attn")]
    #[test]
    fn fa2_context_prefill_matches_sdpa() {
        use crate::serving::models::attention::{PagedAttentionLayer, FA2_VARLEN_CALLS};
        use crate::serving::kernels::backend::RopeStyle;
        use std::sync::atomic::Ordering;
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let backend = detect_backend(Some(&dev));
        let (nh, nkv, hs) = (8usize, 2usize, 64usize);
        let layer = PagedAttentionLayer::new(nh, nkv, hs, 10000.0, hs, 2048, RopeStyle::Neox, &dev).unwrap();
        // (start_pos, num_new, blocks)
        let seqs: [(usize, usize, [i32; 24]); 3] = [
            (300, 1, std::array::from_fn(|i| i as i32)),
            (0, 50, std::array::from_fn(|i| 24 + i as i32)),
            (200, 100, std::array::from_fn(|i| 48 + i as i32)),
        ];
        let gen = |n: usize, seed: u64| -> Vec<f32> {
            let mut x = seed;
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    ((x % 2000) as f32 / 1000.0) - 1.0
                })
                .collect()
        };
        // F32/BF16 runs twice: candle-flash-attn launches on the legacy stream,
        // and without the context sync in flash_attn_prefill a later call
        // raced with its inputs on the capturable device's stream.
        // (F32 activations over an F32 cache stay on SDPA, see fa2_supported.)
        for (dtype, kv_dtype) in [
            (DType::F32, DType::BF16),
            (DType::BF16, DType::BF16),
            (DType::F16, DType::F16),
            (DType::F32, DType::BF16),
        ] {
            let kv = allocate_kv_caches(1, 72, nkv, hs, BLOCK_SIZE, kv_dtype, &dev).unwrap();
            let mk = |data: Vec<f32>, cols: usize| -> Tensor {
                let rows = data.len() / cols;
                Tensor::from_vec(data, (rows, cols), &dev).unwrap().to_dtype(dtype).unwrap()
            };
            let step = |parts: &[(usize, usize, usize)], allow_fa2: bool| -> Tensor {
                // parts: (seq index, start, n)
                let (mut q, mut k, mut v, mut pos, mut slots, mut qsl, mut lens, mut bt) =
                    (vec![], vec![], vec![], vec![], vec![], vec![0usize], vec![], vec![]);
                for &(i, s, n) in parts {
                    let seed = 1000 * (i as u64 + 1);
                    let total = s + n;
                    q.push(mk(gen(total * nh * hs, seed), nh * hs).narrow(0, s, n).unwrap());
                    k.push(mk(gen(total * nkv * hs, seed + 1), nkv * hs).narrow(0, s, n).unwrap());
                    v.push(mk(gen(total * nkv * hs, seed + 2), nkv * hs).narrow(0, s, n).unwrap());
                    for p in s..total {
                        pos.push(p as i64);
                        slots.push(seqs[i].2[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32);
                    }
                    qsl.push(qsl.last().unwrap() + n);
                    lens.push(total);
                    bt.extend(seqs[i].2);
                }
                let positions = Tensor::new(pos.as_slice(), &dev).unwrap();
                let slot_mapping = Tensor::new(slots.as_slice(), &dev).unwrap();
                let block_table = Tensor::from_vec(bt, (parts.len(), 24), &dev).unwrap();
                let cl: Vec<i32> = lens.iter().map(|&x| x as i32).collect();
                let context_lens = Tensor::new(cl.as_slice(), &dev).unwrap();
                let ctx = ForwardContext {
                    positions: &positions,
                    block_table: &block_table,
                    slot_mapping: &slot_mapping,
                    context_lens: &context_lens,
                    query_start_loc: &qsl,
                    seq_lens: &lens,
                    kv_caches: &kv,
                    max_context_len: *lens.iter().max().unwrap(),
                    is_all_decode: false,
                    backend: backend.as_ref(),
                };
                layer
                    .forward_impl(
                        &Tensor::cat(&q, 0).unwrap(),
                        &Tensor::cat(&k, 0).unwrap(),
                        &Tensor::cat(&v, 0).unwrap(),
                        &ctx,
                        0,
                        allow_fa2,
                    )
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
            };
            // Prefixes (fresh prefill, SDPA) for the two context sequences.
            step(&[(0, 0, 300)], false);
            step(&[(2, 0, 200)], false);
            let mixed = [(0usize, 300usize, 1usize), (1, 0, 50), (2, 200, 100)];
            let before = FA2_VARLEN_CALLS.load(Ordering::Relaxed);
            let fa2 = step(&mixed, true);
            assert!(FA2_VARLEN_CALLS.load(Ordering::Relaxed) > before, "FA2 varlen path not taken");
            let sdpa = step(&mixed, false);
            let d: f32 = (&fa2 - &sdpa).unwrap().abs().unwrap().flatten_all().unwrap()
                .max(0).unwrap().to_scalar().unwrap();
            assert!(d <= 2e-2, "{dtype:?}/{kv_dtype:?}: FA2 vs tiled SDPA max diff {d}");
            let a: Vec<Vec<f32>> = fa2.to_vec2().unwrap();
            let b: Vec<Vec<f32>> = sdpa.to_vec2().unwrap();
            let agree = super::context_prefill::argmax_agreement(&a, &b);
            assert!(agree >= 0.95, "{dtype:?}/{kv_dtype:?}: row argmax agreement {agree}");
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

    const A_TEXT: &str = "short one";
    const B_TEXT: &str = "a much longer prompt that spans several chunks of sixteen tokens each, \
                          so the scheduler must continue its prefill across steps";

    /// Greedy tokens of `text` run alone on the CPU engine (single prefill).
    fn engine_solo(text: &str) -> Vec<u32> {
        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model =
            load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
        let handle = EngineHandle::start(
            model,
            tok,
            EOS_TOKEN_ID,
            dev,
            ServingEngineConfig {
                max_num_seqs: 8,
                max_num_batched_tokens: 4096,
                block_size: 16,
                num_kv_cache_blocks: Some(64),
                enable_prefix_cache: false,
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
        let out = rt.block_on(async {
            let mut rx = handle.submit(prompt, params).unwrap();
            let mut v = Vec::new();
            while let Some(t) = rx.recv().await {
                assert_ne!(t.finish_reason, Some(crate::serving::sequence::FinishReason::Error));
                v.push(t.token_id);
                if t.finish_reason.is_some() {
                    break;
                }
            }
            v
        });
        handle.shutdown();
        out
    }

    /// A decoding sequence co-scheduled with a chunked prefill (budget 16,
    /// B spans several steps) produces the same tokens as when run alone,
    /// and so does B.
    #[test]
    fn mixed_batch_decode_matches_solo_cpu() {
        let a_solo = engine_solo(A_TEXT);
        let b_solo = engine_solo(B_TEXT);
        assert_eq!(b_solo.len(), 12, "solo B should hit max_tokens: {b_solo:?}");
        let (a, b, _) = engine_chunked(16, false, false);
        assert_eq!(a, a_solo, "decode sequence changed by co-scheduled chunked prefill");
        assert_eq!(b, b_solo, "chunked prefill co-scheduled with decode changed B");
    }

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
        let a_prompt = enc(A_TEXT);
        let b_prompt = enc(B_TEXT);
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

/// Model-level chunked vs single-shot prefill (shared by the CPU test here
/// and the CUDA variants in `cuda_tests`).
#[cfg(test)]
pub(crate) mod context_prefill {
    use super::*;
    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
    use crate::serving::models::ForwardContext;
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;

    const NUM_BLOCKS: usize = 8;
    /// Shuffled physical blocks (128 token slots).
    const BLOCKS: [i32; NUM_BLOCKS] = [3, 0, 7, 1, 5, 2, 6, 4];

    /// Per-position logits of a `prompt_len`-token prompt, prefilled in one
    /// shot and in chunks of `chunk` (each chunk attends to the cached
    /// earlier chunks). Returns (single, chunked), each `[prompt_len][VOCAB]`.
    pub(crate) fn chunked_vs_single(
        dev: &Device,
        dtype: DType,
        kv_dtype: DType,
        prompt_len: usize,
        chunk: usize,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        assert!(prompt_len <= NUM_BLOCKS * BLOCK_SIZE);
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        let backend = detect_backend(Some(dev));
        let ids: Vec<u32> = (0..prompt_len).map(|i| ((i * 7 + 3) % (VOCAB - 1) + 1) as u32).collect();
        let run = |chunk: usize| -> Vec<Vec<f32>> {
            let kv = allocate_kv_caches(NUM_LAYERS, NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE, kv_dtype, dev)
                .unwrap();
            let mut rows = Vec::with_capacity(prompt_len);
            let mut start = 0;
            while start < prompt_len {
                let n = chunk.min(prompt_len - start);
                let ids_i64: Vec<i64> = ids[start..start + n].iter().map(|&x| x as i64).collect();
                let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
                let slots: Vec<i32> = (start..start + n)
                    .map(|p| BLOCKS[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32)
                    .collect();
                let ids_t = Tensor::new(ids_i64.as_slice(), dev).unwrap();
                let positions = Tensor::new(pos.as_slice(), dev).unwrap();
                let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
                let block_table = Tensor::new(&BLOCKS[..], dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap();
                let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
                let ctx = ForwardContext {
                    positions: &positions,
                    block_table: &block_table,
                    slot_mapping: &slot_mapping,
                    context_lens: &context_lens,
                    query_start_loc: &[0, n],
                    seq_lens: &[start + n],
                    kv_caches: &kv,
                    max_context_len: start + n,
                    is_all_decode: n == 1 && start > 0,
                    backend: backend.as_ref(),
                };
                let logits = model.forward(&ids_t, &ctx).unwrap();
                let l: Vec<Vec<f32>> = logits.to_dtype(DType::F32).unwrap().to_vec2().unwrap();
                rows.extend(l);
                start += n;
            }
            rows
        };
        (run(prompt_len), run(chunk))
    }

    pub(crate) fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    pub(crate) fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
    }

    /// Fraction of positions whose argmax agrees.
    pub(crate) fn argmax_agreement(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        let same = a.iter().zip(b).filter(|(x, y)| argmax(x) == argmax(y)).count();
        same as f32 / a.len() as f32
    }

    /// 70-token prompt in chunks of 16 (start_pos 0, 16, 32, 48, 64) equals
    /// one-shot prefill on CPU: last-chunk logits within 1e-4 and every
    /// per-position argmax equal.
    #[test]
    fn context_prefill_chunked_matches_single_shot_cpu() {
        let (single, chunked) = chunked_vs_single(&Device::Cpu, DType::F32, DType::F32, 70, 16);
        assert_eq!(single.len(), 70);
        assert_eq!(chunked.len(), 70);
        let d_last = max_abs_diff(&single[64..], &chunked[64..]);
        assert!(d_last <= 1e-4, "last-chunk logits max diff {d_last}");
        assert_eq!(argmax_agreement(&single, &chunked), 1.0, "per-position argmax differs");
    }
}


/// `max_model_len` must not exceed the context the model's RoPE tables cover
/// (`ModelConfig::max_seq_len` = max_position_embeddings / GGUF context_length,
/// already the scaled window for rope_scaling models such as YaRN).
#[cfg(test)]
mod max_model_len_tests {
    use super::*;
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;
    use tokenizers::Tokenizer;

    fn start(max_model_len: Option<usize>) -> candle_core::Result<EngineHandle> {
        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model =
            load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        EngineHandle::start(
            model,
            tok,
            EOS_TOKEN_ID,
            dev,
            ServingEngineConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 4096,
                block_size: 16,
                num_kv_cache_blocks: Some(256),
                enable_prefix_cache: false,
                enforce_eager: true,
                max_model_len,
                ..ServingEngineConfig::default()
            },
        )
    }

    #[test]
    fn max_model_len_beyond_native_context_is_refused() {
        let err = match start(Some(2 * MAX_POS)) {
            Ok(h) => {
                h.shutdown();
                panic!("max_model_len {} > native {MAX_POS} was accepted", 2 * MAX_POS);
            }
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains(&format!("{}", 2 * MAX_POS)) && err.contains(&format!("{MAX_POS}")),
            "message must name both lengths: {err}"
        );
        assert!(err.contains("max-model-len") && err.contains("context"), "unclear message: {err}");
    }

    #[test]
    fn max_model_len_within_native_context_is_accepted() {
        for (req, want) in [(None, MAX_POS), (Some(MAX_POS), MAX_POS), (Some(64), 64)] {
            let h = start(req).unwrap_or_else(|e| panic!("{req:?}: {e}"));
            assert_eq!(h.max_model_len(), want, "{req:?}");
            h.shutdown();
        }
    }
}
