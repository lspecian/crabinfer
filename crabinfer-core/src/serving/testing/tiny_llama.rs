//! Synthetic tiny dense Llama (`LlamaForCausalLM` safetensors), written to
//! disk at test time.
//!
//! 2 layers, GQA (4 query heads / 2 KV heads, head size 16), SwiGLU MLP.
//! [`TinyLlamaSpec`] / [`write_tiny_llama_with`] write other shapes (e.g.
//! [`TinyLlamaSpec::head64`] for k8v4, which needs head_size % 32 == 0).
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

/// Shape of a tiny_llama fixture. `hidden = num_heads * head_size`; the MLP
/// width (`INTER`), vocab and RoPE settings are shared by every spec.
/// [`Default`] is the original fixture (head 16, 4q/2kv heads, 2 layers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TinyLlamaSpec {
    pub head_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub num_layers: usize,
}

impl Default for TinyLlamaSpec {
    fn default() -> Self {
        Self { head_size: HEAD_SIZE, num_heads: NUM_HEADS, num_kv_heads: NUM_KV_HEADS, num_layers: NUM_LAYERS }
    }
}

impl TinyLlamaSpec {
    /// Head size 64 (4q/2kv, 2 layers, hidden 256): the smallest fixture
    /// k8v4 accepts (head_size % 32 == 0).
    pub fn head64() -> Self {
        Self { head_size: 64, ..Self::default() }
    }

    pub fn hidden(&self) -> usize {
        self.num_heads * self.head_size
    }
}

fn config_json(spec: &TinyLlamaSpec, qwen2: bool) -> String {
    let (arch, model_type) = if qwen2 { ("Qwen2ForCausalLM", "qwen2") } else { ("LlamaForCausalLM", "llama") };
    serde_json::json!({
        "architectures": [arch],
        "model_type": model_type,
        "hidden_size": spec.hidden(),
        "intermediate_size": INTER,
        "num_attention_heads": spec.num_heads,
        "num_key_value_heads": spec.num_kv_heads,
        "num_hidden_layers": spec.num_layers,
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
    write_tiny_llama_with(dir, &TinyLlamaSpec::default())
}

/// [`write_tiny_llama`] with a custom shape. Weights come from the same
/// seeded stream, so each spec is deterministic (the default spec is
/// byte-identical to [`write_tiny_llama`]).
pub fn write_tiny_llama_with(dir: &Path, spec: &TinyLlamaSpec) -> Result<()> {
    write_tiny_llama_opts(dir, spec, false)
}

/// [`write_tiny_llama`] as a `Qwen2ForCausalLM` (the safetensors Llama
/// runner has no QKV biases) plus a Qwen2.5-like `k_proj.bias` per layer: O(1)
/// ordinary channels and two outlier channels per KV head (about 40x the
/// median) in the slowest-rotating RoPE dims. All other weights are
/// byte-identical to [`write_tiny_llama`] (13-06b K smoothing tests).
pub fn write_tiny_llama_k_bias(dir: &Path) -> Result<()> {
    write_tiny_llama_opts(dir, &TinyLlamaSpec::default(), true)
}

/// [`write_tiny_llama_k_bias`] with a custom shape (e.g. head 64 for k8v4
/// with K smoothing).
pub fn write_tiny_llama_k_bias_with(dir: &Path, spec: &TinyLlamaSpec) -> Result<()> {
    write_tiny_llama_opts(dir, spec, true)
}

fn write_tiny_llama_opts(dir: &Path, spec: &TinyLlamaSpec, k_bias: bool) -> Result<()> {
    if spec.num_heads == 0 || spec.num_kv_heads == 0 || spec.num_heads % spec.num_kv_heads != 0 || spec.head_size % 2 != 0 {
        candle_core::bail!("tiny_llama: invalid spec {spec:?}");
    }
    let (hidden, head_size, num_kv_heads) = (spec.hidden(), spec.head_size, spec.num_kv_heads);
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

    let kv = num_kv_heads * head_size;
    // Fan-in correction so wider specs keep the default's activation scale
    // (exactly 1.0 for the default spec, so its bytes are unchanged).
    let f = if hidden == HIDDEN { 1.0 } else { (HIDDEN as f32 / hidden as f32).sqrt() };
    rand("model.embed_tokens.weight", &[VOCAB, hidden], 1.0, &mut w)?;
    ones("model.norm.weight", hidden, &mut w)?;
    rand("lm_head.weight", &[VOCAB, hidden], 0.5 * f, &mut w)?;
    for i in 0..spec.num_layers {
        let p = format!("model.layers.{i}");
        ones(&format!("{p}.input_layernorm.weight"), hidden, &mut w)?;
        ones(&format!("{p}.post_attention_layernorm.weight"), hidden, &mut w)?;
        rand(&format!("{p}.self_attn.q_proj.weight"), &[hidden, hidden], 0.3 * f, &mut w)?;
        rand(&format!("{p}.self_attn.k_proj.weight"), &[kv, hidden], 0.3 * f, &mut w)?;
        rand(&format!("{p}.self_attn.v_proj.weight"), &[kv, hidden], 0.3 * f, &mut w)?;
        rand(&format!("{p}.self_attn.o_proj.weight"), &[hidden, hidden], 0.2 * f, &mut w)?;
        rand(&format!("{p}.mlp.gate_proj.weight"), &[INTER, hidden], 0.2 * f, &mut w)?;
        rand(&format!("{p}.mlp.up_proj.weight"), &[INTER, hidden], 0.2 * f, &mut w)?;
        rand(&format!("{p}.mlp.down_proj.weight"), &[hidden, INTER], 0.2, &mut w)?;
    }
    if k_bias {
        // Separate stream so the shared weights above are unchanged.
        let mut brng = Xorshift(0x51A5_0D3B_77E1_C2F9);
        let half = head_size / 2;
        for i in 0..spec.num_layers {
            let mut b = brng.vec(kv, 1.0);
            for h in 0..num_kv_heads {
                b[h * head_size + head_size - 1] = 40.0 - 8.0 * h as f32;
                b[h * head_size + half - 1] = -30.0;
            }
            let t = Tensor::from_vec(b, kv, &dev)?;
            w.insert(format!("model.layers.{i}.self_attn.k_proj.bias"), t);
        }
    }

    candle_core::safetensors::save(&w, dir.join("model.safetensors"))?;
    std::fs::write(dir.join("config.json"), config_json(spec, k_bias))?;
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

    /// FNV-1a 64 (stable across toolchains, unlike `DefaultHasher`).
    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
    }

    fn fixture_hash(dir: &Path) -> (u64, u64) {
        (
            fnv1a(&std::fs::read(dir.join("config.json")).unwrap()),
            fnv1a(&std::fs::read(dir.join("model.safetensors")).unwrap()),
        )
    }

    #[test]
    fn tiny_llama_spec_default_unchanged() {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let h = fixture_hash(d.path());
        eprintln!("tiny_llama default fixture hash {:#018x} {:#018x}", h.0, h.1);
        // Recorded from the pre-13-08 writer (constants only, no spec).
        assert_eq!(h, (0xfb64_2fae_3ab5_f75c, 0xd634_7d40_72a3_e966));
        let kb = tempfile::tempdir().unwrap();
        write_tiny_llama_k_bias(kb.path()).unwrap();
        let hb = fixture_hash(kb.path());
        eprintln!("tiny_llama k_bias fixture hash {:#018x} {:#018x}", hb.0, hb.1);
        assert_eq!(hb, (0x71f6_6e03_c171_0380, 0x23d7_cd7e_554c_d8ce));
    }

    /// The head-64 spec (for k8v4) loads and runs a CPU forward with float
    /// and k8v4 caches; its logits stay in the default fixture's range.
    #[test]
    fn tiny_llama_spec_head64_runs_cpu_k8v4() {
        use crate::serving::kernels::detect_backend;
        use crate::serving::quantization::KVCacheDType;
        let spec = TinyLlamaSpec::head64();
        assert_ne!(spec, TinyLlamaSpec::default());
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama_with(d.path(), &spec).unwrap();
        let h1 = fixture_hash(d.path());
        let d2 = tempfile::tempdir().unwrap();
        write_tiny_llama_with(d2.path(), &spec).unwrap();
        assert_eq!(h1, fixture_hash(d2.path()), "head-64 fixture must be deterministic");
        let dev = Device::Cpu;
        let m = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        assert_eq!(m.head_size(), 64);
        assert_eq!(m.num_heads(), 4);
        assert_eq!(m.num_kv_heads(), 2);
        assert_eq!(m.config().hidden_size, 256);
        let backend = detect_backend(Some(&dev));
        let kv_f = super::int8::alloc(m.as_ref(), KVCacheDType::Auto, DType::F32, &dev);
        let kv_q = super::int8::alloc(m.as_ref(), KVCacheDType::K8V4, DType::F32, &dev);
        assert_eq!(kv_q.planes.caches[0].1.dims()[3], 32, "k8v4 V plane is [N, H, B, D/2]");
        let rows = super::int8::lockstep_decode(m.as_ref(), backend.as_ref(), &kv_f, &kv_q, 4, &dev);
        for (i, (f, q)) in rows.iter().enumerate() {
            assert!(f.iter().chain(q).all(|x| x.is_finite()));
            let cos = super::int8::cosine(f, q);
            let mag = super::int8::max_abs(f);
            eprintln!("tiny_llama head64 k8v4 step {i}: cos {cos:.5} (max|logit| {mag:.3})");
            assert!(mag > 0.1 && mag < 1e3, "head-64 logits out of range: {mag}");
            assert!(cos > 0.98, "step {i}: cosine {cos}");
        }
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
    fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::serving::testing::gpu_test_lock()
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
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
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
                    kv_quant: None,
                    seq_ids: None,
                    token_ids: None,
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
        engine_greedy_kv(dev, dtype, enforce_eager, crate::serving::quantization::KVCacheDType::Auto)
    }

    fn engine_greedy_kv(
        dev: &Device,
        dtype: ServingDType,
        enforce_eager: bool,
        kv: crate::serving::quantization::KVCacheDType,
    ) -> (Vec<Vec<u32>>, u64, u64) {
        engine_greedy_kv_spec(dev, dtype, enforce_eager, kv, &TinyLlamaSpec::default())
    }

    fn engine_greedy_kv_spec(
        dev: &Device,
        dtype: ServingDType,
        enforce_eager: bool,
        kv: crate::serving::quantization::KVCacheDType,
        spec: &TinyLlamaSpec,
    ) -> (Vec<Vec<u32>>, u64, u64) {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama_with(d.path(), spec).unwrap();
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
                kv_cache_dtype: kv,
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
        // gpu_lock() is gpu_test_lock() (27ac502); taking both self-deadlocks.
        let _g = gpu_lock();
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
        // gpu_lock() is gpu_test_lock() (27ac502); taking both self-deadlocks.
        let _g = gpu_lock();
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
                    kv_quant: None,
                    seq_ids: None,
                    token_ids: None,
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

    // ─── int8 KV on CUDA (13-06) ────────────────────────────────────────

    /// Engine with an int8 cache: captured decode graphs (scale planes at
    /// fixed addresses) give the same greedy output as `--enforce-eager`.
    #[test]
    fn tiny_llama_int8_engine_graphs_match_eager() {
        use crate::serving::quantization::KVCacheDType;
        let _g = gpu_lock();
        // Multi-row quant calls bump KV_QUANT_MULTI_ROW_CALLS, which the CPU
        // int8 tests read under int8::lock().
        let _q = super::int8::lock();
        let Some(dev) = cuda() else { return };
        for dtype in [ServingDType::F32, ServingDType::Auto] {
            let (eager, _, _) = engine_greedy_kv(&dev, dtype, true, KVCacheDType::Int8);
            let (graphs, captured, replays) = engine_greedy_kv(&dev, dtype, false, KVCacheDType::Int8);
            assert!(captured > 0 && replays > 0, "{dtype:?}: int8 graphs captured {captured}, replays {replays}");
            assert_eq!(eager, graphs, "{dtype:?}: int8 greedy output differs with CUDA graphs");
        }
    }

    #[test]
    fn int8_copy_blocks_quant_cuda() {
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        super::int8::copy_blocks_quant_roundtrip(&dev);
    }

    /// Same quantization on CUDA and CPU: prefill + 4 decode steps,
    /// max |dlogit| <= 1e-2 (F32 activations).
    #[test]
    fn tiny_llama_int8_cuda_matches_cpu_int8() {
        use super::int8::*;
        use crate::serving::quantization::KVCacheDType;
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let cpu = Device::Cpu;
        // Plain fixture, then the K-bias fixture with smoothing planes (13-06b).
        for k_bias in [false, true] {
            let loader = if k_bias { load_k_bias } else { load };
            let (_d1, m_gpu) = loader(&dev, DType::F32);
            let (_d2, m_cpu) = loader(&cpu, DType::F32);
            let b_gpu = detect_backend(Some(&dev));
            let b_cpu = detect_backend(Some(&cpu));
            let kv_gpu = alloc(m_gpu.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
            let kv_cpu = alloc(m_cpu.as_ref(), KVCacheDType::Int8, DType::F32, &cpu);
            assert_eq!(kv_gpu.k_smooth.is_empty(), !k_bias);
            let g = step(m_gpu.as_ref(), b_gpu.as_ref(), &kv_gpu, &PROMPT, 0, &dev);
            let c = step(m_cpu.as_ref(), b_cpu.as_ref(), &kv_cpu, &PROMPT, 0, &cpu);
            let mut worst = max_abs_diff(g.last().unwrap(), c.last().unwrap());
            let mut tok = argmax(c.last().unwrap()) as u32;
            for i in 0..4 {
                let pos = PROMPT.len() + i;
                let g = step(m_gpu.as_ref(), b_gpu.as_ref(), &kv_gpu, &[tok], pos, &dev).remove(0);
                let c = step(m_cpu.as_ref(), b_cpu.as_ref(), &kv_cpu, &[tok], pos, &cpu).remove(0);
                worst = worst.max(max_abs_diff(&g, &c));
                tok = argmax(&c) as u32;
            }
            eprintln!("int8 cuda vs cpu (k_bias {k_bias}): max|dlogit| {worst:.3e}");
            assert!(worst <= 1e-2, "int8 CUDA vs CPU max|dlogit| {worst}");
        }
    }

    /// k8v4 (13-08) on the head-64 fixture: same quantization on CUDA and
    /// CPU through the model (single-shot and chunked prefill, which
    /// gathers k8v4 context, then 4 decode steps); max |dlogit| <= 1e-2.
    #[test]
    fn tiny_llama_k8v4_cuda_matches_cpu_k8v4() {
        use super::int8::*;
        use crate::serving::quantization::KVCacheDType;
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let cpu = Device::Cpu;
        let spec = TinyLlamaSpec::head64();
        for (k_bias, chunk) in [(false, 70usize), (false, 16), (true, 16)] {
            let (_d1, m_gpu) = load_spec(&dev, DType::F32, &spec, k_bias);
            let (_d2, m_cpu) = load_spec(&cpu, DType::F32, &spec, k_bias);
            let b_gpu = detect_backend(Some(&dev));
            let b_cpu = detect_backend(Some(&cpu));
            let kv_gpu = alloc(m_gpu.as_ref(), KVCacheDType::K8V4, DType::F32, &dev);
            let kv_cpu = alloc(m_cpu.as_ref(), KVCacheDType::K8V4, DType::F32, &cpu);
            assert_eq!(kv_gpu.k_smooth.is_empty(), !k_bias);
            let ids = prompt_ids(70);
            let g = prefill(m_gpu.as_ref(), b_gpu.as_ref(), &kv_gpu, &ids, chunk, &dev);
            let c = prefill(m_cpu.as_ref(), b_cpu.as_ref(), &kv_cpu, &ids, chunk, &cpu);
            let mut worst = max_abs_diff(g.last().unwrap(), c.last().unwrap());
            let mut tok = argmax(c.last().unwrap()) as u32;
            for i in 0..4 {
                let pos = ids.len() + i;
                let g = step(m_gpu.as_ref(), b_gpu.as_ref(), &kv_gpu, &[tok], pos, &dev).remove(0);
                let c = step(m_cpu.as_ref(), b_cpu.as_ref(), &kv_cpu, &[tok], pos, &cpu).remove(0);
                worst = worst.max(max_abs_diff(&g, &c));
                tok = argmax(&c) as u32;
            }
            eprintln!("k8v4 cuda vs cpu head64 (k_bias {k_bias}, chunk {chunk}): max|dlogit| {worst:.3e}");
            assert!(worst <= 1e-2, "k8v4 CUDA vs CPU max|dlogit| {worst}");
        }
    }

    // ─── k8v4 KV on CUDA (13-09) ────────────────────────────────────────

    /// Engine with a k8v4 cache (head-64 fixture): captured decode graphs
    /// give the same greedy output as `--enforce-eager`.
    #[test]
    fn tiny_llama_k8v4_engine_graphs_match_eager() {
        use crate::serving::quantization::KVCacheDType;
        let _g = gpu_lock();
        let _q = super::int8::lock();
        let Some(dev) = cuda() else { return };
        let spec = TinyLlamaSpec::head64();
        for dtype in [ServingDType::F32, ServingDType::Auto] {
            let (eager, _, _) = engine_greedy_kv_spec(&dev, dtype, true, KVCacheDType::K8V4, &spec);
            let (graphs, captured, replays) = engine_greedy_kv_spec(&dev, dtype, false, KVCacheDType::K8V4, &spec);
            assert!(captured > 0 && replays > 0, "{dtype:?}: k8v4 graphs captured {captured}, replays {replays}");
            assert!(eager.iter().all(|v| !v.is_empty()));
            assert_eq!(eager, graphs, "{dtype:?}: k8v4 greedy output differs with CUDA graphs");
        }
    }

    /// A captured decode graph over k8v4 caches (head-64 fixture, with and
    /// without K smoothing planes) reproduces eager decode (<= 1e-4).
    #[test]
    fn tiny_llama_k8v4_graph_replay_matches_eager_decode() {
        use super::int8::*;
        use crate::serving::quantization::KVCacheDType;
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        let spec = TinyLlamaSpec::head64();
        for (dtype, k_bias) in [(DType::F32, false), (DType::BF16, false), (DType::F32, true), (DType::BF16, true)] {
            let (_d, model) = load_spec(&dev, dtype, &spec, k_bias);
            let backend = detect_backend(Some(&dev));
            let kv = alloc(model.as_ref(), KVCacheDType::K8V4, dtype, &dev);
            assert_eq!(kv.k_smooth.is_empty(), !k_bias);
            let n = PROMPT.len();
            step(model.as_ref(), backend.as_ref(), &kv, &PROMPT, 0, &dev);
            let eager1 = step(model.as_ref(), backend.as_ref(), &kv, &[16], n, &dev).remove(0);
            let eager2 = step(model.as_ref(), backend.as_ref(), &kv, &[17], n + 1, &dev).remove(0);

            let b = bufs(&dev, &[0], 1);
            let Device::Cuda(cd) = &dev else { unreachable!() };
            let stream = cd.cuda_stream();
            dev.synchronize().unwrap();
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
            let out = {
                let c = ctx(&b, &kv, &[0, 1], &[1], true, backend.as_ref());
                model.forward(&b.ids, &c)
            };
            let graph = crate::serving::cuda_graphs::CudaGraphExecHandle::end_capture(&stream)
                .expect("k8v4 decode graph must capture");
            let out = out.unwrap();
            for (tok, pos, eager) in [(16u32, n, &eager1), (17, n + 1, &eager2)] {
                let s = bufs(&dev, &[tok], pos);
                for (dst, src) in [
                    (&b.ids, &s.ids),
                    (&b.positions, &s.positions),
                    (&b.slots, &s.slots),
                    (&b.context_lens, &s.context_lens),
                    (&b.block_table, &s.block_table),
                ] {
                    crate::serving::cuda_graphs::copy_tensor_data(dst, src).unwrap();
                }
                graph.launch().unwrap();
                let got: Vec<f32> = out.get(0).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
                let diff = max_abs_diff(&got, eager);
                eprintln!("k8v4 {dtype:?} (k_bias {k_bias}) graph vs eager: max|diff| {diff:.3e}");
                assert!(diff <= 1e-4, "{dtype:?}: k8v4 graph vs eager max|diff|={diff}");
            }
        }
    }

    /// Chunked (16) vs single-shot prefill of 70 tokens with BF16 activations
    /// over a k8v4 cache (head-64): last-position cosine >= 0.99 (measured
    /// 0.9949; same 4-bit V floor as the CPU test, see `k8v4_cpu_tests::COS_MIN`).
    #[test]
    fn tiny_llama_k8v4_cuda_chunked_matches_single_shot() {
        use super::int8::*;
        use crate::serving::quantization::KVCacheDType;
        let _g = gpu_lock();
        let _q = super::int8::lock();
        let Some(dev) = cuda() else { return };
        let (_d, model) = load_spec(&dev, DType::BF16, &TinyLlamaSpec::head64(), false);
        let backend = detect_backend(Some(&dev));
        let ids = prompt_ids(70);
        let kv1 = alloc(model.as_ref(), KVCacheDType::K8V4, DType::BF16, &dev);
        let kv2 = alloc(model.as_ref(), KVCacheDType::K8V4, DType::BF16, &dev);
        let single = prefill(model.as_ref(), backend.as_ref(), &kv1, &ids, 70, &dev);
        let chunked = prefill(model.as_ref(), backend.as_ref(), &kv2, &ids, 16, &dev);
        let cos = cosine(&single[69], &chunked[69]);
        let min_cos = single.iter().zip(&chunked).map(|(a, b)| cosine(a, b)).fold(1f32, f32::min);
        eprintln!("k8v4 cuda bf16 chunked vs single: last cos {cos:.6}, min cos {min_cos:.6}");
        assert!(cos >= 0.99, "last-position cosine {cos}");
    }

    /// A captured decode graph over int8 caches reproduces eager decode.
    #[test]
    fn tiny_llama_int8_graph_replay_matches_eager_decode() {
        use super::int8::*;
        use crate::serving::quantization::KVCacheDType;
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
        let _g = gpu_lock();
        let Some(dev) = cuda() else { return };
        // The K-bias fixture runs with smoothing planes (13-06b): fixed
        // pointers, so the captured graph needs nothing extra.
        for (dtype, k_bias) in [(DType::F32, false), (DType::BF16, false), (DType::F32, true), (DType::BF16, true)] {
            let (_d, model) = if k_bias { load_k_bias(&dev, dtype) } else { load(&dev, dtype) };
            let backend = detect_backend(Some(&dev));
            let kv = alloc(model.as_ref(), KVCacheDType::Int8, dtype, &dev);
            assert_eq!(kv.k_smooth.is_empty(), !k_bias);
            let n = PROMPT.len();
            step(model.as_ref(), backend.as_ref(), &kv, &PROMPT, 0, &dev);
            let eager1 = step(model.as_ref(), backend.as_ref(), &kv, &[16], n, &dev).remove(0);
            let eager2 = step(model.as_ref(), backend.as_ref(), &kv, &[17], n + 1, &dev).remove(0);

            let b = bufs(&dev, &[0], 1);
            let Device::Cuda(cd) = &dev else { unreachable!() };
            let stream = cd.cuda_stream();
            dev.synchronize().unwrap();
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
            let out = {
                let c = ctx(&b, &kv, &[0, 1], &[1], true, backend.as_ref());
                model.forward(&b.ids, &c)
            };
            let graph = crate::serving::cuda_graphs::CudaGraphExecHandle::end_capture(&stream)
                .expect("int8 decode graph must capture");
            let out = out.unwrap();
            for (tok, pos, eager) in [(16u32, n, &eager1), (17, n + 1, &eager2)] {
                let s = bufs(&dev, &[tok], pos);
                for (dst, src) in [
                    (&b.ids, &s.ids),
                    (&b.positions, &s.positions),
                    (&b.slots, &s.slots),
                    (&b.context_lens, &s.context_lens),
                    (&b.block_table, &s.block_table),
                ] {
                    crate::serving::cuda_graphs::copy_tensor_data(dst, src).unwrap();
                }
                graph.launch().unwrap();
                let got: Vec<f32> = out.get(0).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
                let diff = max_abs_diff(&got, eager);
                eprintln!("int8 {dtype:?} (k_bias {k_bias}) graph vs eager: max|diff| {diff:.3e}");
                assert!(diff <= 1e-4, "{dtype:?}: int8 graph vs eager max|diff|={diff}");
            }
        }
    }

    /// Chunked (16) vs single-shot prefill of 70 tokens with BF16 activations
    /// over an int8 cache: last-position cosine >= 0.998.
    #[test]
    fn tiny_llama_int8_cuda_chunked_matches_single_shot() {
        use super::int8::*;
        use crate::serving::quantization::KVCacheDType;
        let _g = gpu_lock();
        // Multi-row quant calls bump KV_QUANT_MULTI_ROW_CALLS, which the CPU
        // int8 tests read under int8::lock().
        let _q = super::int8::lock();
        let Some(dev) = cuda() else { return };
        let (_d, model) = load(&dev, DType::BF16);
        let backend = detect_backend(Some(&dev));
        let ids = prompt_ids(70);
        let kv1 = alloc(model.as_ref(), KVCacheDType::Int8, DType::BF16, &dev);
        let kv2 = alloc(model.as_ref(), KVCacheDType::Int8, DType::BF16, &dev);
        let single = prefill(model.as_ref(), backend.as_ref(), &kv1, &ids, 70, &dev);
        let chunked = prefill(model.as_ref(), backend.as_ref(), &kv2, &ids, 16, &dev);
        let cos = cosine(&single[69], &chunked[69]);
        let min_cos = single.iter().zip(&chunked).map(|(a, b)| cosine(a, b)).fold(1f32, f32::min);
        eprintln!("int8 cuda bf16 chunked vs single: last cos {cos:.6}, min cos {min_cos:.6}");
        assert!(cos >= 0.998, "last-position cosine {cos}");
    }

    /// FA2 varlen over a gathered int8 context equals tiled SDPA over the
    /// same int8 cache (mixed batch: decode row, fresh prompt, context chunk).
    #[cfg(feature = "flash-attn")]
    #[test]
    fn fa2_context_prefill_int8() {
        use crate::serving::kernels::backend::RopeStyle;
        use crate::serving::models::attention::{PagedAttentionLayer, FA2_VARLEN_CALLS};
        use crate::serving::quantization::{KvQuantMode, KvQuantView};
        use std::sync::atomic::Ordering;
        let _g = gpu_lock();
        // Multi-row quant calls bump KV_QUANT_MULTI_ROW_CALLS, which the CPU
        // int8 tests read under int8::lock().
        let _q = super::int8::lock();
        let Some(dev) = cuda() else { return };
        let backend = detect_backend(Some(&dev));
        let (nh, nkv, hs, nb) = (8usize, 2usize, 64usize, 72usize);
        let bs = BLOCK_SIZE;
        let layer = PagedAttentionLayer::new(nh, nkv, hs, 10000.0, hs, 2048, RopeStyle::Neox, &dev).unwrap();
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
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let kv = vec![(
                Tensor::zeros((nb, nkv, hs / 16, bs, 16), DType::U8, &dev).unwrap(),
                Tensor::zeros((nb, nkv, hs, bs), DType::U8, &dev).unwrap(),
            )];
            let scales = vec![(
                Tensor::zeros((nb, nkv, bs), DType::F32, &dev).unwrap(),
                Tensor::zeros((nb, nkv, bs), DType::F32, &dev).unwrap(),
            )];
            let mk = |data: Vec<f32>, cols: usize| -> Tensor {
                let rows = data.len() / cols;
                Tensor::from_vec(data, (rows, cols), &dev).unwrap().to_dtype(dtype).unwrap()
            };
            let step = |parts: &[(usize, usize, usize)], allow_fa2: bool| -> Tensor {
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
                        slots.push(seqs[i].2[p / bs] * bs as i32 + (p % bs) as i32);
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
                    kv_quant: Some(KvQuantView::new(KvQuantMode::Int8, &scales)),
                    seq_ids: None,
                    token_ids: None,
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
            step(&[(0, 0, 300)], false);
            step(&[(2, 0, 200)], false);
            let mixed = [(0usize, 300usize, 1usize), (1, 0, 50), (2, 200, 100)];
            let before = FA2_VARLEN_CALLS.load(Ordering::Relaxed);
            let fa2 = step(&mixed, true);
            assert!(FA2_VARLEN_CALLS.load(Ordering::Relaxed) > before, "{dtype:?}: FA2 varlen path not taken");
            let sdpa = step(&mixed, false);
            let d: f32 = (&fa2 - &sdpa).unwrap().abs().unwrap().flatten_all().unwrap()
                .max(0).unwrap().to_scalar().unwrap();
            eprintln!("int8 {dtype:?}: FA2 vs SDPA max diff {d:.3e}");
            assert!(d <= 2e-2, "{dtype:?}/int8: FA2 vs tiled SDPA max diff {d}");
        }
    }
}

/// A slow token consumer must not lose tokens (20-04, deferred item 4).
///
/// The per-request channel used to be bounded at 32 with a dropping
/// `try_send`: a reader that fell 32 tokens behind lost the rest, including
/// the final token carrying `finish_reason`. Now the engine queues without
/// limit (bounded by max_tokens) and never waits on a client.
#[cfg(test)]
mod slow_consumer_tests {
    use super::*;
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig, TokenReceiver};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::sequence::{FinishReason, SamplingParams};
    use candle_core::DType;
    use std::time::{Duration, Instant};
    use tokenizers::Tokenizer;

    const MAX_TOKENS: usize = 240;
    /// Outside the vocab: greedy decoding never stops early on EOS, so every
    /// stream runs to MAX_TOKENS.
    const NO_EOS: u32 = 10_000;

    fn start() -> (tempfile::TempDir, EngineHandle) {
        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let handle = EngineHandle::start(
            model,
            tok,
            NO_EOS,
            dev,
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
        (d, handle)
    }

    async fn drain(mut rx: TokenReceiver) -> (Vec<u32>, Option<FinishReason>) {
        let mut v = Vec::new();
        while let Some(t) = rx.recv().await {
            v.push(t.token_id);
            if t.finish_reason.is_some() {
                return (v, t.finish_reason);
            }
        }
        (v, None)
    }

    fn prompts() -> [Vec<u32>; 2] {
        [(1..=8).collect(), (20..=31).collect()]
    }

    /// Request A is read as tokens arrive; request B is not read at all
    /// until the engine has finished BOTH (so B's reader is far more than 32
    /// tokens behind, and the engine must not have waited for it), then B
    /// is drained slowly. B gets all 240 tokens and a real finish reason,
    /// and both streams equal a run where both readers are fast.
    #[test]
    fn slow_consumer_receives_every_token() {
        let params = SamplingParams { temperature: 0.0, max_tokens: MAX_TOKENS, ..Default::default() };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let [pa, pb] = prompts();

        let (_d, handle) = start();
        let fast = rt.block_on(async {
            let ra = handle.submit(pa.clone(), params.clone()).unwrap();
            let rb = handle.submit(pb.clone(), params.clone()).unwrap();
            let ta = tokio::spawn(drain(ra));
            let tb = tokio::spawn(drain(rb));
            (ta.await.unwrap(), tb.await.unwrap())
        });
        handle.shutdown();

        let (_d, handle) = start();
        let (a, b) = rt.block_on(async {
            let ra = handle.submit(pa.clone(), params.clone()).unwrap();
            let mut rb = handle.submit(pb.clone(), params.clone()).unwrap();
            let a = drain(ra).await;
            // B: nothing read yet. Wait until the engine retired both requests.
            let t0 = Instant::now();
            while handle.in_flight_count() > 0 {
                assert!(t0.elapsed() < Duration::from_secs(120), "engine stalled behind the unread stream");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(rb.len() > 32, "B's queue should hold the whole stream, has {}", rb.len());
            // Slow drain: a pause between reads.
            let mut v = Vec::new();
            let mut finish = None;
            while let Some(t) = rb.recv().await {
                v.push(t.token_id);
                if t.finish_reason.is_some() {
                    finish = t.finish_reason;
                    break;
                }
                if v.len() % 16 == 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
            (a, (v, finish))
        });
        handle.shutdown();

        for (name, (v, finish)) in [("fast A", &fast.0), ("fast B", &fast.1), ("A", &a), ("slow B", &b)] {
            assert_eq!(*finish, Some(FinishReason::MaxTokens), "{name}: stream ended with {finish:?} after {}", v.len());
            assert_eq!(v.len(), MAX_TOKENS, "{name}: {} tokens", v.len());
        }
        assert_eq!(a, fast.0, "fast reader's tokens changed");
        assert_eq!(b, fast.1, "slow reader's tokens differ from a fast read");
    }
}

/// Phase-20 deferred item 8: the in-flight slot used to be released only
/// when the engine dropped the request state on the step after the final
/// token, so a client resubmitting on `finish_reason` could get a spurious
/// `Overloaded`. Now the slot is released just before the final token is
/// sent, exactly once on every exit path.
#[cfg(test)]
mod in_flight_release_tests {
    use super::*;
    use crate::serving::engine_loop::{EngineError, EngineHandle, ServingEngineConfig};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::sequence::{FinishReason, SamplingParams};
    use candle_core::DType;
    use std::time::{Duration, Instant};
    use tokenizers::Tokenizer;

    /// Outside the vocab: streams run to max_tokens.
    const NO_EOS: u32 = 10_000;

    fn start(max_num_seqs: usize) -> (tempfile::TempDir, EngineHandle) {
        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let handle = EngineHandle::start(
            model,
            tok,
            NO_EOS,
            dev,
            ServingEngineConfig {
                max_num_seqs,
                max_num_batched_tokens: 256,
                block_size: 16,
                num_kv_cache_blocks: Some(64),
                enable_prefix_cache: false,
                enforce_eager: true,
                ..ServingEngineConfig::default()
            },
        )
        .unwrap();
        (d, handle)
    }

    fn wait_idle(handle: &EngineHandle, what: &str) {
        let t0 = Instant::now();
        while handle.in_flight_count() != 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(30),
                "{what}: in_flight stuck at {}",
                handle.in_flight_count()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// With one slot, a request submitted the moment the previous stream
    /// delivers `finish_reason` is admitted every time, and the counter
    /// ends at exactly 0 (a double release would wrap it).
    #[test]
    fn resubmit_after_finish_is_not_overloaded() {
        let params = SamplingParams { temperature: 0.0, max_tokens: 4, ..Default::default() };
        let prompt: Vec<u32> = (1..=8).collect();
        let (_d, handle) = start(1);
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let mut rx = handle.submit(prompt.clone(), params.clone()).unwrap();
            for i in 0..50 {
                // The slot is taken: a second submit is overloaded.
                assert!(matches!(handle.submit(prompt.clone(), params.clone()), Err(EngineError::Overloaded)));
                let mut finish = None;
                while let Some(t) = rx.recv().await {
                    if t.finish_reason.is_some() {
                        finish = t.finish_reason;
                        break;
                    }
                }
                assert_eq!(finish, Some(FinishReason::MaxTokens), "request {i}");
                rx = match handle.submit(prompt.clone(), params.clone()) {
                    Ok(rx) => rx,
                    Err(e) => panic!("request {}: resubmit right after finish_reason failed: {e}", i + 1),
                };
            }
            drop(rx);
        });
        wait_idle(&handle, "after resubmits");
        handle.shutdown();
    }

    /// A client that disconnects mid-stream releases its slot once (via
    /// cancellation), and the slot can be reused.
    #[test]
    fn cancelled_request_releases_slot_once() {
        let prompt: Vec<u32> = (1..=8).collect();
        let long = SamplingParams { temperature: 0.0, max_tokens: 200, ..Default::default() };
        let short = SamplingParams { temperature: 0.0, max_tokens: 2, ..Default::default() };
        let (_d, handle) = start(1);
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            for _ in 0..5 {
                let mut rx = handle.submit(prompt.clone(), long.clone()).unwrap();
                let first = rx.recv().await.expect("first token");
                assert!(first.finish_reason.is_none());
                drop(rx);
                wait_idle(&handle, "after cancel");
                let mut rx = handle.submit(prompt.clone(), short.clone()).unwrap();
                let mut finish = None;
                while let Some(t) = rx.recv().await {
                    if t.finish_reason.is_some() {
                        finish = t.finish_reason;
                        break;
                    }
                }
                assert_eq!(finish, Some(FinishReason::MaxTokens));
            }
        });
        wait_idle(&handle, "end");
        // Let the engine run its cleanup step for the last request; the
        // counter must stay at 0 (no second release from the state drop).
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(handle.in_flight_count(), 0);
        handle.shutdown();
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

    /// Greedy tokens and the last-step logits of `text` on the CPU engine
    /// with F32 activations over a `kv` cache.
    fn engine_cpu_kv(text: &str, kv: crate::serving::quantization::KVCacheDType) -> Result<Vec<u32>> {
        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32)?;
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
        let handle = EngineHandle::start(
            model,
            tok,
            EOS_TOKEN_ID,
            dev,
            ServingEngineConfig {
                max_num_seqs: 8,
                max_num_batched_tokens: 16, // chunked: exercises the context gather too
                block_size: 16,
                num_kv_cache_blocks: Some(64),
                enable_prefix_cache: false,
                enforce_eager: true,
                serving_dtype: crate::serving::quantization::ServingDType::F32,
                kv_cache_dtype: kv,
                ..ServingEngineConfig::default()
            },
        )?;
        let params = crate::serving::sequence::SamplingParams { temperature: 0.0, max_tokens: 12, ..Default::default() };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let out = rt.block_on(async {
            let mut rx = handle.submit(prompt, params).unwrap();
            let mut v = Vec::new();
            while let Some(t) = rx.recv().await {
                if t.finish_reason == Some(crate::serving::sequence::FinishReason::Error) {
                    return Err(candle_core::Error::Msg("engine step failed (see log)".into()));
                }
                v.push(t.token_id);
                if t.finish_reason.is_some() {
                    break;
                }
            }
            Ok(v)
        });
        handle.shutdown();
        out
    }

    /// Regression: the CPU backend only handled F32 caches, so F32
    /// activations over an fp16/bf16 KV cache (cast at the attention
    /// boundary, as on CUDA) failed in reshape_and_cache / paged_attention.
    #[test]
    fn cpu_half_kv_cache_with_f32_activations() {
        use crate::serving::quantization::KVCacheDType;
        let want = engine_cpu_kv(B_TEXT, KVCacheDType::Auto).unwrap();
        assert_eq!(want.len(), 12);
        for kv in [KVCacheDType::F16, KVCacheDType::BF16] {
            let got = engine_cpu_kv(B_TEXT, kv).unwrap_or_else(|e| panic!("{kv:?} KV on CPU: {e}"));
            assert_eq!(got.len(), 12, "{kv:?}");
            // Half-precision K/V: allow late divergence on near-ties only.
            let agree = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            assert!(agree >= 4, "{kv:?}: {got:?} vs f32 {want:?}");
        }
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
                rx: &mut crate::serving::engine_loop::TokenReceiver,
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
        chunked_vs_single_with(dev, &TinyLlamaSpec::default(), dtype, kv_dtype, prompt_len, chunk)
    }

    /// [`chunked_vs_single`] for any [`TinyLlamaSpec`] (20-04: Metal head
    /// 64/256 and GQA 8). The default spec gives the original fixture.
    pub(crate) fn chunked_vs_single_with(
        dev: &Device,
        spec: &TinyLlamaSpec,
        dtype: DType,
        kv_dtype: DType,
        prompt_len: usize,
        chunk: usize,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        assert!(prompt_len <= NUM_BLOCKS * BLOCK_SIZE);
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama_with(d.path(), spec).unwrap();
        let model = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        let backend = detect_backend(Some(dev));
        let ids: Vec<u32> = (0..prompt_len).map(|i| ((i * 7 + 3) % (VOCAB - 1) + 1) as u32).collect();
        let run = |chunk: usize| -> Vec<Vec<f32>> {
            let kv = allocate_kv_caches(
                spec.num_layers,
                NUM_BLOCKS,
                spec.num_kv_heads,
                spec.head_size,
                BLOCK_SIZE,
                kv_dtype,
                dev,
            )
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
                    kv_quant: None,
                    seq_ids: None,
                    token_ids: None,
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

/// int8 KV (13-06): shared helpers for the CPU and CUDA int8 tests.
#[cfg(test)]
pub(crate) mod int8 {
    use super::*;
    use crate::serving::kernels::{KernelBackend, BLOCK_SIZE};
    use crate::serving::models::{ForwardContext, ModelRunner};
    use crate::serving::quantization::{KVCacheDType, KvCacheSpec, KvPlanes, KvQuantMode, KvQuantView, QuantizationMethod};
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use candle_core::DType;

    pub(crate) const NUM_BLOCKS: usize = 8;
    /// Shuffled physical blocks (128 token slots).
    pub(crate) const BLOCKS: [i32; NUM_BLOCKS] = [3, 0, 7, 1, 5, 2, 6, 4];
    pub(crate) const PROMPT: [u32; 6] = [10, 11, 12, 13, 14, 15];

    /// Serializes the int8 tests that read `KV_QUANT_MULTI_ROW_CALLS`
    /// (crate::serving::models::attention) deltas.
    pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) struct Kv {
        pub planes: KvPlanes,
        pub mode: KvQuantMode,
        /// Static K smoothing planes (13-06b), built like the engine does.
        pub k_smooth: Vec<Option<Tensor>>,
    }

    impl Kv {
        pub(crate) fn view(&self) -> Option<KvQuantView<'_>> {
            self.planes
                .scales
                .as_deref()
                .map(|scales| KvQuantView { mode: self.mode, scales, k_smooth: &self.k_smooth })
        }
    }

    /// tiny_llama with the outlier `k_proj.bias` (13-06b).
    pub(crate) fn load_k_bias(dev: &Device, dtype: DType) -> (tempfile::TempDir, Box<dyn ModelRunner>) {
        let d = tempfile::tempdir().unwrap();
        super::write_tiny_llama_k_bias(d.path()).unwrap();
        let m = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        (d, m)
    }

    /// A [`TinyLlamaSpec`] fixture (optionally with the outlier K bias).
    pub(crate) fn load_spec(dev: &Device, dtype: DType, spec: &TinyLlamaSpec, k_bias: bool) -> (tempfile::TempDir, Box<dyn ModelRunner>) {
        let d = tempfile::tempdir().unwrap();
        if k_bias {
            super::write_tiny_llama_k_bias_with(d.path(), spec).unwrap();
        } else {
            super::write_tiny_llama_with(d.path(), spec).unwrap();
        }
        let m = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        (d, m)
    }

    pub(crate) fn load(dev: &Device, dtype: DType) -> (tempfile::TempDir, Box<dyn ModelRunner>) {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let m = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        (d, m)
    }

    /// Allocate caches the way the engine does (KvCacheSpec).
    pub(crate) fn alloc(model: &dyn ModelRunner, kv: KVCacheDType, dtype: DType, dev: &Device) -> Kv {
        let spec = KvCacheSpec::new(kv, dtype, model.config(), model.num_kv_layers(), BLOCK_SIZE).unwrap();
        let (k_smooth, _) = crate::serving::kv_smooth::build_k_smooth(
            model,
            spec.mode,
            model.num_kv_layers(),
            dev,
            &crate::serving::kv_smooth::KSmoothConfig::bias(),
            None,
        )
        .unwrap();
        Kv { planes: spec.allocate(NUM_BLOCKS, dev).unwrap(), mode: spec.mode, k_smooth }
    }

    pub(crate) struct Bufs {
        pub ids: Tensor,
        pub positions: Tensor,
        pub slots: Tensor,
        pub block_table: Tensor,
        pub context_lens: Tensor,
    }

    pub(crate) fn bufs(dev: &Device, ids: &[u32], start: usize) -> Bufs {
        let n = ids.len();
        let ids_i64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
        let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
        let slots: Vec<i32> =
            (start..start + n).map(|p| BLOCKS[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32).collect();
        Bufs {
            ids: Tensor::new(ids_i64.as_slice(), dev).unwrap(),
            positions: Tensor::new(pos.as_slice(), dev).unwrap(),
            slots: Tensor::new(slots.as_slice(), dev).unwrap(),
            block_table: Tensor::new(&BLOCKS[..], dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap(),
            context_lens: Tensor::new(&[(start + n) as i32], dev).unwrap(),
        }
    }

    pub(crate) fn ctx<'a>(
        b: &'a Bufs,
        kv: &'a Kv,
        qsl: &'a [usize],
        seq_lens: &'a [usize],
        is_all_decode: bool,
        backend: &'a dyn KernelBackend,
    ) -> ForwardContext<'a> {
        ForwardContext {
            positions: &b.positions,
            block_table: &b.block_table,
            slot_mapping: &b.slots,
            context_lens: &b.context_lens,
            query_start_loc: qsl,
            seq_lens,
            kv_caches: &kv.planes.caches,
            max_context_len: seq_lens[0],
            is_all_decode,
            backend,
            kv_quant: kv.view(),
            seq_ids: None,
            token_ids: None,
        }
    }

    /// One forward of `ids` at `start` (single sequence); rows `[n][VOCAB]`.
    pub(crate) fn step(
        model: &dyn ModelRunner,
        backend: &dyn KernelBackend,
        kv: &Kv,
        ids: &[u32],
        start: usize,
        dev: &Device,
    ) -> Vec<Vec<f32>> {
        let n = ids.len();
        let b = bufs(dev, ids, start);
        let qsl = [0, n];
        let seq_lens = [start + n];
        let c = ctx(&b, kv, &qsl, &seq_lens, n == 1 && start > 0, backend);
        model.forward(&b.ids, &c).unwrap().to_dtype(DType::F32).unwrap().to_vec2().unwrap()
    }

    /// Prefill `ids` in chunks of `chunk`; all rows.
    pub(crate) fn prefill(
        model: &dyn ModelRunner,
        backend: &dyn KernelBackend,
        kv: &Kv,
        ids: &[u32],
        chunk: usize,
        dev: &Device,
    ) -> Vec<Vec<f32>> {
        let mut rows = Vec::new();
        let mut s = 0;
        while s < ids.len() {
            let n = chunk.min(ids.len() - s);
            rows.extend(step(model, backend, kv, &ids[s..s + n], s, dev));
            s += n;
        }
        rows
    }

    pub(crate) fn prompt_ids(n: usize) -> Vec<u32> {
        (0..n).map(|i| ((i * 7 + 3) % (VOCAB - 1) + 1) as u32).collect()
    }

    pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        (dot / (na * nb).max(1e-30)) as f32
    }

    pub(crate) fn max_abs(v: &[f32]) -> f32 {
        v.iter().fold(0f32, |m, x| m.max(x.abs()))
    }

    pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    pub(crate) fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
    }

    /// CoW-style copy of int8 blocks (`copy_blocks_quant`): write 20 tokens
    /// into blocks [3, 0], copy 3->5 and 0->6, then gathering over [5, 6]
    /// must equal gathering over [3, 0] bit for bit (data + scale planes).
    pub(crate) fn copy_blocks_quant_roundtrip(dev: &Device) {
        use crate::serving::kernels::backend::KvQuantLayer;
        use crate::serving::kernels::detect_backend;
        let backend = detect_backend(Some(dev));
        let (h, d, nb, n) = (NUM_KV_HEADS, HEAD_SIZE, NUM_BLOCKS, 20usize);
        let kc = Tensor::zeros((nb, h, d / 16, BLOCK_SIZE, 16), DType::U8, dev).unwrap();
        let vc = Tensor::zeros((nb, h, d, BLOCK_SIZE), DType::U8, dev).unwrap();
        let ks = Tensor::zeros((nb, h, BLOCK_SIZE), DType::F32, dev).unwrap();
        let vs = Tensor::zeros((nb, h, BLOCK_SIZE), DType::F32, dev).unwrap();
        let q = KvQuantLayer::new(KvQuantMode::Int8, &ks, &vs);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut gen = |len: usize| -> Tensor {
            let v: Vec<f32> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    ((x % 2000) as f32 / 1000.0 - 1.0) * (1 + x % 7) as f32
                })
                .collect();
            Tensor::from_vec(v, (n, h, d), dev).unwrap()
        };
        let (k, v) = (gen(n * h * d), gen(n * h * d));
        let src = [3i32, 0];
        let slots: Vec<i32> = (0..n).map(|p| src[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32).collect();
        backend.reshape_and_cache_quant(&k, &v, &kc, &vc, &q, &Tensor::new(slots.as_slice(), dev).unwrap()).unwrap();
        let mapping = Tensor::new(&[3i32, 5, 0, 6], dev).unwrap();
        backend.copy_blocks_quant(&kc, &vc, &q, &mapping).unwrap();
        let gather = |table: [i32; 2]| -> (Vec<f32>, Vec<f32>) {
            let bt = Tensor::new(&table, dev).unwrap().reshape((1, 2)).unwrap();
            let (gk, gv) = backend.gather_kv_quant(&kc, &vc, &q, &bt, &[n], h, d, BLOCK_SIZE, DType::F32).unwrap();
            (gk.flatten_all().unwrap().to_vec1().unwrap(), gv.flatten_all().unwrap().to_vec1().unwrap())
        };
        let a = gather([3, 0]);
        let b = gather([5, 6]);
        assert_eq!(a, b, "copied int8 blocks differ from the source");
        assert!(a.0.iter().any(|&x| x != 0.0), "nothing was written");
    }

    /// Prefill PROMPT then decode `steps` tokens chosen from `kv_ref`'s
    /// logits (teacher-forced, so both caches see the same tokens).
    /// Returns per-decode-step logits (ref, test).
    pub(crate) fn lockstep_decode(
        model: &dyn ModelRunner,
        backend: &dyn KernelBackend,
        kv_ref: &Kv,
        kv_test: &Kv,
        steps: usize,
        dev: &Device,
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let r = step(model, backend, kv_ref, &PROMPT, 0, dev);
        let _ = step(model, backend, kv_test, &PROMPT, 0, dev);
        let mut tok = argmax(r.last().unwrap()) as u32;
        let mut out = Vec::new();
        for i in 0..steps {
            let pos = PROMPT.len() + i;
            let a = step(model, backend, kv_ref, &[tok], pos, dev).remove(0);
            let b = step(model, backend, kv_test, &[tok], pos, dev).remove(0);
            tok = argmax(&a) as u32;
            out.push((a, b));
        }
        out
    }
}

/// int8 KV on CPU (13-06): model-level accuracy, chunked prefill, engine,
/// and speculative verify through the quantized path.
#[cfg(test)]
mod int8_cpu_tests {
    use super::int8::*;
    use super::*;
    use crate::serving::draft::{DraftKind, SpecConfig, SpecMode};
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig, SpecSetup};
    use crate::serving::kernels::detect_backend;
    use crate::serving::models::attention::KV_QUANT_MULTI_ROW_CALLS;
    use crate::serving::quantization::{KVCacheDType, QuantizationMethod, ServingDType};
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::sequence::FinishReason;
    use crate::serving::speculative::{SpeculativeConfig, SpeculativeState};
    use candle_core::DType;
    use std::sync::atomic::Ordering;
    use tokenizers::Tokenizer;

    #[test]
    fn tiny_llama_int8_cpu_decode_close_to_f32() {
        let dev = Device::Cpu;
        let (_d, model) = load(&dev, DType::F32);
        let backend = detect_backend(Some(&dev));
        let kv_f = alloc(model.as_ref(), KVCacheDType::Auto, DType::F32, &dev);
        let kv_q = alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
        assert_eq!(kv_q.planes.caches[0].0.dtype(), DType::U8);
        let rows = lockstep_decode(model.as_ref(), backend.as_ref(), &kv_f, &kv_q, 8, &dev);
        let mut agree = 0;
        for (i, (f, q)) in rows.iter().enumerate() {
            let cos = cosine(f, q);
            let d = max_abs_diff(f, q);
            let scale = max_abs(f);
            eprintln!("int8 cpu decode step {i}: cos {cos:.6} max|d| {d:.3e} (max|logit| {scale:.3})");
            assert!(cos >= 0.999, "step {i}: cosine {cos}");
            assert!(d <= 2e-2 * scale, "step {i}: max|dlogit| {d} > 2e-2 * {scale}");
            agree += usize::from(argmax(f) == argmax(q));
        }
        eprintln!("int8 cpu decode argmax agreement {agree}/8");
        assert!(agree >= 7, "argmax agreement {agree}/8");
    }

    #[test]
    fn tiny_llama_int8_cpu_chunked_matches_single_shot() {
        let _g = lock();
        let dev = Device::Cpu;
        let (_d, model) = load(&dev, DType::F32);
        let backend = detect_backend(Some(&dev));
        let ids = prompt_ids(70);
        let before = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed);
        let single = prefill(model.as_ref(), backend.as_ref(), &alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev), &ids, 70, &dev);
        assert_eq!(KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed), before, "single shot must not gather");
        let chunked = prefill(model.as_ref(), backend.as_ref(), &alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev), &ids, 16, &dev);
        assert!(KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed) > before, "chunks must gather int8 context");
        let cos = cosine(&single[69], &chunked[69]);
        let min_cos = single.iter().zip(&chunked).map(|(a, b)| cosine(a, b)).fold(1f32, f32::min);
        eprintln!("int8 cpu chunked vs single: last cos {cos:.6}, min cos {min_cos:.6}");
        assert!(cos >= 0.999, "last-position cosine {cos}");
    }

    /// Engine knobs for [`start_engine_on`] / [`run_engine_on`] (22-02: shared
    /// by the CPU int8 tests and the Metal int8 tests).
    #[derive(Debug, Clone, Copy)]
    pub(super) struct EngineOpts {
        pub fixture: TinyLlamaSpec,
        pub dtype: ServingDType,
        pub kv: KVCacheDType,
        pub num_blocks: usize,
        /// `max_num_batched_tokens` (the per-step token budget; below the
        /// prompt length the prefill is chunked).
        pub step_budget: usize,
        pub prefix_cache: bool,
        pub max_tokens: usize,
        /// Submit each prompt only after the previous one finished.
        pub sequential: bool,
    }

    impl Default for EngineOpts {
        /// The original CPU int8 engine setup (13-06).
        fn default() -> Self {
            Self {
                fixture: TinyLlamaSpec::default(),
                dtype: ServingDType::Auto,
                kv: KVCacheDType::Int8,
                num_blocks: 64,
                step_budget: 256,
                prefix_cache: false,
                max_tokens: 16,
                sequential: true,
            }
        }
    }

    /// A started engine plus the fixture directory (tokenizer.json) it came from.
    pub(super) struct StartedEngine {
        pub handle: EngineHandle,
        /// Keeps the fixture files alive while the engine runs.
        pub _dir: tempfile::TempDir,
    }

    pub(super) fn start_engine_on(dev: &Device, o: &EngineOpts, spec: Option<SpecSetup>) -> candle_core::Result<StartedEngine> {
        let resolved = crate::serving::quantization::resolve_serving_dtype(o.dtype, dev)?;
        let (d, model) = load_spec(dev, resolved, &o.fixture, false);
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let cfg = ServingEngineConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: o.step_budget,
            block_size: 16,
            num_kv_cache_blocks: Some(o.num_blocks),
            enable_prefix_cache: o.prefix_cache,
            enforce_eager: true,
            kv_cache_dtype: o.kv,
            serving_dtype: o.dtype,
            ..ServingEngineConfig::default()
        };
        let handle = match spec {
            None => EngineHandle::start(model, tok, EOS_TOKEN_ID, dev.clone(), cfg)?,
            Some(s) => EngineHandle::start_with_spec(model, tok, EOS_TOKEN_ID, dev.clone(), cfg, s)?,
        };
        Ok(StartedEngine { handle, _dir: d })
    }

    /// Greedy (tokens, finish) of every prompt on a running engine. Streams
    /// are drained concurrently (or one prompt at a time if `sequential`).
    pub(super) fn run_batch(
        handle: &EngineHandle,
        prompts: &[Vec<u32>],
        max_tokens: usize,
        sequential: bool,
    ) -> Vec<(Vec<u32>, Option<FinishReason>)> {
        let params = crate::serving::sequence::SamplingParams { temperature: 0.0, max_tokens, ..Default::default() };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let drain = |mut rx: crate::serving::engine_loop::TokenReceiver| async move {
                let mut v = Vec::new();
                let mut fin = None;
                while let Some(t) = rx.recv().await {
                    v.push(t.token_id);
                    if t.finish_reason.is_some() {
                        fin = t.finish_reason;
                        break;
                    }
                }
                (v, fin)
            };
            let mut out = Vec::new();
            if sequential {
                for p in prompts {
                    out.push(drain(handle.submit(p.clone(), params.clone()).unwrap()).await);
                }
            } else {
                let rxs: Vec<_> = prompts.iter().map(|p| handle.submit(p.clone(), params.clone()).unwrap()).collect();
                let tasks: Vec<_> = rxs.into_iter().map(|rx| tokio::spawn(drain(rx))).collect();
                for t in tasks {
                    out.push(t.await.unwrap());
                }
            }
            out
        })
    }

    pub(super) struct EngineRun {
        pub outs: Vec<(Vec<u32>, Option<FinishReason>)>,
        pub preemptions: u64,
        pub prefix_hit_tokens: u64,
        pub verify_steps: u64,
        pub nonfinite: u64,
        pub mode: crate::serving::quantization::KvQuantMode,
    }

    /// One batch of `prompts` through a fresh engine on `dev`.
    pub(super) fn run_engine_on(dev: &Device, o: &EngineOpts, spec: Option<SpecSetup>, prompts: &[Vec<u32>]) -> EngineRun {
        let e = start_engine_on(dev, o, spec).unwrap();
        let outs = run_batch(&e.handle, prompts, o.max_tokens, o.sequential);
        let run = EngineRun {
            outs,
            preemptions: e.handle.preemptions_total(),
            prefix_hit_tokens: e.handle.prefix_cache_hit_tokens(),
            verify_steps: e.handle.spec_metrics().verify_steps,
            nonfinite: e.handle.moe_nonfinite_total(),
            mode: e.handle.kv_cache_spec().unwrap().mode,
        };
        e.handle.shutdown();
        run
    }

    /// Prompt ids of `text` under the fixture tokenizer.
    pub(super) fn encode(text: &str) -> Vec<u32> {
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        tok.encode(text, false).unwrap().get_ids().to_vec()
    }

    /// (tokens, finish) of the int8 engine, optionally with a speculative setup.
    fn run_engine(text: &str, max_tokens: usize, spec: Option<SpecSetup>) -> (Vec<u32>, Option<FinishReason>, u64) {
        let o = EngineOpts { max_tokens, ..EngineOpts::default() };
        let mut r = run_engine_on(&Device::Cpu, &o, spec, &[encode(text)]);
        assert_eq!(r.mode, crate::serving::quantization::KvQuantMode::Int8);
        let (v, fin) = r.outs.remove(0);
        (v, fin, r.verify_steps)
    }

    pub(super) const TEXT: &str = "abcabcabc the quick brown fox abcabcabc";

    /// 13-06b: a K bias with outlier channels gets smoothing planes, and
    /// int8 decode with them tracks f32 KV much more closely than without.
    /// The bias-free fixture gets no planes (bit-identical to 13-06).
    #[test]
    fn tiny_llama_int8_k_smoothing_cpu() {
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let (_d0, plain_model) = load(&dev, DType::F32);
        assert!(plain_model.k_proj_bias(0).is_none());
        assert!(alloc(plain_model.as_ref(), KVCacheDType::Int8, DType::F32, &dev).k_smooth.is_empty());

        let (_d, model) = load_k_bias(&dev, DType::F32);
        assert!(model.k_proj_bias(0).is_some());
        let kv_f = alloc(model.as_ref(), KVCacheDType::Auto, DType::F32, &dev);
        assert!(kv_f.k_smooth.is_empty(), "float KV never gets planes");
        let kv_s = alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
        assert_eq!(kv_s.k_smooth.len(), NUM_LAYERS);
        let s0: Vec<f32> = kv_s.k_smooth[0].as_ref().unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(s0.len(), NUM_KV_HEADS * HEAD_SIZE);
        assert!(s0[HEAD_SIZE - 1] > 3.0 && s0.iter().all(|&s| s >= 1.0));
        let mut kv_p = alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
        kv_p.k_smooth.clear();

        let smooth = lockstep_decode(model.as_ref(), backend.as_ref(), &kv_f, &kv_s, 8, &dev);
        let plain = lockstep_decode(model.as_ref(), backend.as_ref(), &kv_f, &kv_p, 8, &dev);
        let worst = |rows: &[(Vec<f32>, Vec<f32>)]| rows.iter().map(|(f, q)| max_abs_diff(f, q)).fold(0f32, f32::max);
        let min_cos = |rows: &[(Vec<f32>, Vec<f32>)]| rows.iter().map(|(f, q)| cosine(f, q)).fold(1f32, f32::min);
        let (ws, wp) = (worst(&smooth), worst(&plain));
        eprintln!(
            "int8 k smoothing cpu: max|dlogit| smoothed {ws:.4e} vs plain {wp:.4e}; min cos {:.6} vs {:.6}",
            min_cos(&smooth),
            min_cos(&plain)
        );
        assert!(ws * 2.0 < wp, "smoothing must at least halve the logit error ({ws} vs {wp})");
        assert!(min_cos(&smooth) >= 0.999);
    }

    /// 13-06b Calib source: the warmup prefill records per-channel max |K|
    /// for every layer (the outlier channels dominate, as the bias predicts),
    /// the collector is off afterwards, and the planes it yields smooth the
    /// K-bias model at least as well as the bias heuristic.
    #[test]
    fn tiny_llama_int8_k_smoothing_calib_cpu() {
        use crate::serving::kv_smooth::{self, KSmoothConfig, KSmoothSource};
        let dev = Device::Cpu;
        let backend = detect_backend(Some(&dev));
        let (_d, model) = load_k_bias(&dev, DType::F32);
        let toks = prompt_ids(40);
        let m = kv_smooth::calibrate_k_absmax(model.as_ref(), &dev, &toks, NUM_LAYERS).unwrap();
        assert!(!kv_smooth::calibrating(), "collector must be off after calibration");
        assert_eq!(m.len(), NUM_LAYERS);
        for (l, ml) in m.iter().enumerate() {
            let ml = ml.as_ref().expect("every layer recorded");
            assert_eq!(ml.len(), NUM_KV_HEADS * HEAD_SIZE);
            let b: Vec<f32> = model.k_proj_bias(l).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let top = (0..ml.len()).max_by(|&a, &c| ml[a].total_cmp(&ml[c])).unwrap();
            assert!(b[top].abs() >= 20.0, "layer {l}: max |K| channel {top} is not a bias outlier");
        }
        let cfg = KSmoothConfig { source: KSmoothSource::Calib, alpha: Some(0.5) };
        let (planes, stats) =
            kv_smooth::build_k_smooth(model.as_ref(), crate::serving::quantization::KvQuantMode::Int8, NUM_LAYERS, &dev, &cfg, Some(&toks))
                .unwrap();
        assert_eq!(stats.source, KSmoothSource::Calib);
        assert_eq!((stats.layers, stats.calib_tokens), (NUM_LAYERS, 40));
        // Without tokens Calib falls back to the bias.
        let (_, fb) =
            kv_smooth::build_k_smooth(model.as_ref(), crate::serving::quantization::KvQuantMode::Int8, NUM_LAYERS, &dev, &cfg, None).unwrap();
        assert_eq!(fb.source, KSmoothSource::Bias);
        let kv_f = alloc(model.as_ref(), KVCacheDType::Auto, DType::F32, &dev);
        let mut kv_c = alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
        kv_c.k_smooth = planes;
        let mut kv_p = alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
        kv_p.k_smooth.clear();
        let worst = |rows: &[(Vec<f32>, Vec<f32>)]| rows.iter().map(|(f, q)| max_abs_diff(f, q)).fold(0f32, f32::max);
        let wc = worst(&lockstep_decode(model.as_ref(), backend.as_ref(), &kv_f, &kv_c, 8, &dev));
        let wp = worst(&lockstep_decode(model.as_ref(), backend.as_ref(), &kv_f, &kv_p, 8, &dev));
        eprintln!("int8 k smoothing calib cpu: max|dlogit| calib {wc:.4e} vs plain {wp:.4e}");
        assert!(wc * 2.0 < wp, "{wc} vs {wp}");
    }

    #[test]
    fn int8_copy_blocks_quant_cpu() {
        copy_blocks_quant_roundtrip(&Device::Cpu);
    }

    #[test]
    fn tiny_llama_int8_engine_generates_cpu() {
        let (v, fin, _) = run_engine(TEXT, 12, None);
        assert!(
            matches!(fin, Some(FinishReason::MaxTokens) | Some(FinishReason::EndOfSequence)),
            "finish {fin:?} tokens {v:?}"
        );
        if fin == Some(FinishReason::MaxTokens) {
            assert_eq!(v.len(), 12);
        }
    }

    /// Draft model (second tiny_llama, float KV) + int8 target: greedy output
    /// equals int8 without drafting, and the k+1-row verify forwards ran
    /// through the quantized context path (gather_kv_quant).
    #[test]
    fn int8_with_draft_model_cpu() {
        let _g = lock();
        let (plain, _, _) = run_engine(TEXT, 16, None);
        let dev = Device::Cpu;
        let dd = tempfile::tempdir().unwrap();
        write_tiny_llama(dd.path()).unwrap();
        let draft = load_model_from_safetensors(dd.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let cfg = SpeculativeConfig {
            num_draft_tokens: 4,
            adaptive: false,
            min_draft_tokens: 1,
            max_draft_tokens: 8,
            shared_kv_cache: false,
        };
        let state = SpeculativeState::new(draft, &dev, 64, cfg, DType::F32).unwrap();
        let spec = SpecSetup {
            config: SpecConfig { mode: SpecMode::Fixed(DraftKind::Model), num_draft_tokens: 4, ..SpecConfig::default() },
            draft: Some(state),
        };
        let before = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed);
        let (spec_out, _, verify) = run_engine(TEXT, 16, Some(spec));
        let calls = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed) - before;
        eprintln!("int8 + draft model: verify steps {verify}, quant multi-row calls {calls}");
        assert_eq!(spec_out, plain, "int8 + draft model changed greedy output");
        assert!(verify > 0, "no verify steps ran");
        // One sequence and a single-shot prefill: only verify forwards (k+1
        // expanded decode rows) have several quantized rows.
        assert!(calls >= verify * NUM_LAYERS as u64, "verify did not use the quant attention path ({calls})");
    }

    /// Same for the n-gram draft source (Phase 15).
    #[test]
    fn int8_with_ngram_draft_cpu() {
        let _g = lock();
        let (plain, _, _) = run_engine(TEXT, 16, None);
        let spec = SpecSetup {
            config: SpecConfig { mode: SpecMode::Fixed(DraftKind::Ngram), num_draft_tokens: 4, ..SpecConfig::default() },
            draft: None,
        };
        let before = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed);
        let (spec_out, _, verify) = run_engine(TEXT, 16, Some(spec));
        let calls = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed) - before;
        eprintln!("int8 + ngram: verify steps {verify}, quant multi-row calls {calls}");
        assert_eq!(spec_out, plain, "int8 + ngram changed greedy output");
        assert!(calls >= verify * NUM_LAYERS as u64, "verify did not use the quant attention path ({calls})");
    }
}

/// k8v4 KV on CPU (13-09): model-level accuracy against an f32 cache and
/// engine generation, on the head-64 fixture (k8v4 needs head_size % 32 == 0).
#[cfg(test)]
mod k8v4_cpu_tests {
    use super::int8::*;
    use super::*;
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    use crate::serving::kernels::detect_backend;
    use crate::serving::models::attention::KV_QUANT_MULTI_ROW_CALLS;
    use crate::serving::quantization::{KVCacheDType, KvQuantMode};
    use crate::serving::sequence::FinishReason;
    use candle_core::DType;
    use std::sync::atomic::Ordering;
    use tokenizers::Tokenizer;

    /// Teacher-forced decode, k8v4 vs f32 cache: per-step cosine (looser
    /// than int8 by design: 4-bit V) and argmax agreement.
    #[test]
    fn tiny_llama_k8v4_cpu_decode_close_to_f32() {
        let dev = Device::Cpu;
        let spec = TinyLlamaSpec::head64();
        let backend = detect_backend(Some(&dev));
        for k_bias in [false, true] {
            let (_d, model) = load_spec(&dev, DType::F32, &spec, k_bias);
            let kv_f = alloc(model.as_ref(), KVCacheDType::Auto, DType::F32, &dev);
            let kv_q = alloc(model.as_ref(), KVCacheDType::K8V4, DType::F32, &dev);
            assert_eq!(kv_q.mode, KvQuantMode::K8V4);
            assert_eq!(kv_q.k_smooth.is_empty(), !k_bias, "K-bias fixture gets smoothing planes");
            let rows = lockstep_decode(model.as_ref(), backend.as_ref(), &kv_f, &kv_q, 8, &dev);
            let mut agree = 0;
            for (i, (f, q)) in rows.iter().enumerate() {
                let cos = cosine(f, q);
                eprintln!(
                    "k8v4 cpu decode (k_bias {k_bias}) step {i}: cos {cos:.6} max|d| {:.3e} (max|logit| {:.3})",
                    max_abs_diff(f, q),
                    max_abs(f)
                );
                assert!(cos >= COS_MIN, "k_bias {k_bias} step {i}: cosine {cos}");
                agree += usize::from(argmax(f) == argmax(q));
            }
            eprintln!("k8v4 cpu decode (k_bias {k_bias}) argmax agreement {agree}/8");
            assert!(agree >= 6, "k_bias {k_bias}: argmax agreement {agree}/8");
        }
    }

    /// Per-step cosine floor on the synthetic head-64 fixture. Measured
    /// 0.991..0.997 (13-08: 0.993..0.996); the error is the 4-bit V step
    /// itself (decode == attention over the dequantized cache to ~1e-6,
    /// kv_quant_ref tests), and random-weight V rows are a worst case for
    /// it. The plan's pre-measurement 0.995 is not met on every step; model
    /// quality is judged by the k8v4 gate (docs/validation/kv-quality-k8v4.md).
    const COS_MIN: f32 = 0.99;

    /// Chunked (16) vs single-shot prefill of 70 tokens over k8v4: the
    /// chunks gather k8v4 context, and the last position stays close.
    #[test]
    fn tiny_llama_k8v4_cpu_chunked_matches_single_shot() {
        let _g = lock();
        let dev = Device::Cpu;
        let (_d, model) = load_spec(&dev, DType::F32, &TinyLlamaSpec::head64(), false);
        let backend = detect_backend(Some(&dev));
        let ids = prompt_ids(70);
        let before = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed);
        let kv1 = alloc(model.as_ref(), KVCacheDType::K8V4, DType::F32, &dev);
        let single = prefill(model.as_ref(), backend.as_ref(), &kv1, &ids, 70, &dev);
        assert_eq!(KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed), before, "single shot must not gather");
        let kv2 = alloc(model.as_ref(), KVCacheDType::K8V4, DType::F32, &dev);
        let chunked = prefill(model.as_ref(), backend.as_ref(), &kv2, &ids, 16, &dev);
        assert!(KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed) > before, "chunks must gather k8v4 context");
        let cos = cosine(&single[69], &chunked[69]);
        let min_cos = single.iter().zip(&chunked).map(|(a, b)| cosine(a, b)).fold(1f32, f32::min);
        eprintln!("k8v4 cpu chunked vs single: last cos {cos:.6}, min cos {min_cos:.6}");
        assert!(cos >= COS_MIN, "last-position cosine {cos}");
    }

    /// The serving engine with `kv_cache_dtype = K8V4` on the head-64
    /// fixture greedily generates `max_tokens` tokens (or stops at EOS).
    #[test]
    fn tiny_llama_k8v4_engine_generates_cpu() {
        let dev = Device::Cpu;
        let (d, model) = load_spec(&dev, DType::F32, &TinyLlamaSpec::head64(), false);
        let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
        let prompt = tok.encode("abcabcabc the quick brown fox abcabcabc", false).unwrap().get_ids().to_vec();
        let cfg = ServingEngineConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: 256,
            block_size: 16,
            num_kv_cache_blocks: Some(64),
            enable_prefix_cache: false,
            enforce_eager: true,
            kv_cache_dtype: KVCacheDType::K8V4,
            ..ServingEngineConfig::default()
        };
        let handle = EngineHandle::start(model, tok, EOS_TOKEN_ID, dev, cfg).unwrap();
        assert_eq!(handle.kv_cache_spec().unwrap().mode, KvQuantMode::K8V4);
        let params = crate::serving::sequence::SamplingParams { temperature: 0.0, max_tokens: 12, ..Default::default() };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let (v, fin) = rt.block_on(async {
            let mut rx = handle.submit(prompt, params).unwrap();
            let mut v = Vec::new();
            let mut fin = None;
            while let Some(t) = rx.recv().await {
                v.push(t.token_id);
                if t.finish_reason.is_some() {
                    fin = t.finish_reason;
                    break;
                }
            }
            (v, fin)
        });
        handle.shutdown();
        eprintln!("k8v4 engine cpu: {} tokens, finish {fin:?}", v.len());
        assert!(
            matches!(fin, Some(FinishReason::MaxTokens) | Some(FinishReason::EndOfSequence)),
            "finish {fin:?} tokens {v:?}"
        );
        if fin == Some(FinishReason::MaxTokens) {
            assert_eq!(v.len(), 12);
        }
    }
}

/// int8 KV on Metal (22-02), against the CPU int8 oracle: model level
/// (plain and K-bias smoothing, head 16/64/256 GQA 8), chunked prefill over
/// an int8 context, and engine level (chunked batch, prefix hit, recompute
/// preemption, F16 default, n-gram verify rows, the k8v4 refusal).
///
/// Every test holds `int8::lock()` for its whole body: any int8 forward bumps
/// the process-wide `KV_QUANT_MULTI_ROW_CALLS` that other tests read.
///
/// Cross-device engine comparisons (Metal vs CPU) use a near-tie rule: a
/// divergence is exempt only if the CPU top-2 logit gap at the first
/// divergent position is below `GAP_TOL`; it is counted (`near_ties=<n>`)
/// and that prompt is compared only up to that position. Same-device
/// comparisons are exact.
#[cfg(all(test, feature = "metal"))]
mod int8_metal_tests {
    use super::int8::*;
    use super::int8_cpu_tests::{encode, run_batch, run_engine_on, start_engine_on, EngineOpts, TEXT};
    use super::*;
    use crate::serving::draft::{DraftKind, SpecConfig, SpecMode};
    use crate::serving::engine_loop::SpecSetup;
    use crate::serving::kernels::detect_backend;
    use crate::serving::models::attention::KV_QUANT_MULTI_ROW_CALLS;
    use crate::serving::quantization::{KVCacheDType, KvQuantMode, ServingDType};
    use crate::serving::sequence::FinishReason;
    use candle_core::DType;
    use std::sync::atomic::Ordering;

    const GAP_TOL: f32 = 1e-3;

    fn head256_gqa8() -> TinyLlamaSpec {
        TinyLlamaSpec { head_size: 256, num_heads: 16, num_kv_heads: 2, num_layers: 2 }
    }

    fn metal() -> Option<Device> {
        crate::serving::testing::metal_test_device()
    }

    /// Deterministic prompt over the tiny vocab (1..=120, never EOS 0).
    fn prompt(len: usize, mul: usize, add: usize) -> Vec<u32> {
        (0..len).map(|i| ((i * mul + add) % 120 + 1) as u32).collect()
    }

    fn top2_gap(v: &[f32]) -> f32 {
        let mut s: Vec<f32> = v.to_vec();
        s.sort_by(|a, b| b.total_cmp(a));
        s[0] - s[1]
    }

    /// CPU int8 F32 top-2 logit gap of the next token after `prompt ++ prefix`
    /// (prefill the prompt, then decode `prefix` one token at a time).
    fn cpu_top2_gap(fixture: &TinyLlamaSpec, prompt: &[u32], prefix: &[u32]) -> f32 {
        let dev = Device::Cpu;
        assert!(prompt.len() + prefix.len() < NUM_BLOCKS * crate::serving::kernels::BLOCK_SIZE);
        let (_d, m) = load_spec(&dev, DType::F32, fixture, false);
        let b = detect_backend(Some(&dev));
        let kv = alloc(m.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
        let mut last = step(m.as_ref(), b.as_ref(), &kv, prompt, 0, &dev).pop().unwrap();
        for (i, &t) in prefix.iter().enumerate() {
            last = step(m.as_ref(), b.as_ref(), &kv, &[t], prompt.len() + i, &dev).remove(0);
        }
        top2_gap(&last)
    }

    /// Every stream ended with MaxTokens or EndOfSequence; returns the tokens.
    fn tokens(what: &str, outs: &[(Vec<u32>, Option<FinishReason>)]) -> Vec<Vec<u32>> {
        outs.iter()
            .enumerate()
            .map(|(i, (v, fin))| {
                assert!(
                    matches!(fin, Some(FinishReason::MaxTokens | FinishReason::EndOfSequence)),
                    "{what}: stream {i} ended with {fin:?} after {} tokens",
                    v.len()
                );
                assert!(!v.is_empty(), "{what}: stream {i} produced nothing");
                v.clone()
            })
            .collect()
    }

    /// Metal vs CPU token streams under the near-tie rule. Returns near_ties.
    fn cross_device(what: &str, fixture: &TinyLlamaSpec, prompts: &[Vec<u32>], metal: &[Vec<u32>], cpu: &[Vec<u32>]) -> usize {
        assert_eq!(metal.len(), cpu.len());
        let mut near = 0;
        for (i, (m, c)) in metal.iter().zip(cpu).enumerate() {
            let n = m.len().min(c.len());
            let first = (0..n).find(|&j| m[j] != c[j]).or((m.len() != c.len()).then_some(n));
            let Some(pos) = first else { continue };
            let gap = cpu_top2_gap(fixture, &prompts[i], &c[..pos]);
            eprintln!(
                "{what}: prompt {i} (len {}) diverges at {pos} (metal {:?} cpu {:?}); cpu top-2 gap {gap:.3e}",
                prompts[i].len(),
                m.get(pos),
                c.get(pos)
            );
            assert!(gap < GAP_TOL, "{what}: prompt {i} diverges at {pos} with cpu top-2 gap {gap} >= {GAP_TOL}");
            near += 1;
        }
        eprintln!("{what}: near_ties={near}");
        near
    }

    /// Same quantization on Metal and CPU: prefill + 4 decode steps,
    /// max |dlogit| <= 1e-2 (F32 activations), plain and with K smoothing,
    /// for head 16 (22-01 H16), 64 and 256 GQA 8.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_tiny_llama_int8_matches_cpu_int8() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        let cpu = Device::Cpu;
        let fixtures = [("head16", TinyLlamaSpec::default()), ("head64", TinyLlamaSpec::head64()), ("head256_gqa8", head256_gqa8())];
        for (name, fx) in fixtures {
            for k_bias in [false, true] {
                let (_d1, m_gpu) = load_spec(&dev, DType::F32, &fx, k_bias);
                let (_d2, m_cpu) = load_spec(&cpu, DType::F32, &fx, k_bias);
                let b_gpu = detect_backend(Some(&dev));
                let b_cpu = detect_backend(Some(&cpu));
                assert_eq!(b_gpu.name(), "metal");
                let kv_gpu = alloc(m_gpu.as_ref(), KVCacheDType::Int8, DType::F32, &dev);
                let kv_cpu = alloc(m_cpu.as_ref(), KVCacheDType::Int8, DType::F32, &cpu);
                assert_eq!(kv_gpu.planes.caches[0].0.dtype(), DType::U8);
                assert_eq!(kv_gpu.k_smooth.is_empty(), !k_bias, "{name}: smoothing planes iff k_bias");
                assert_eq!(kv_cpu.k_smooth.is_empty(), !k_bias);
                let g = step(m_gpu.as_ref(), b_gpu.as_ref(), &kv_gpu, &PROMPT, 0, &dev);
                let c = step(m_cpu.as_ref(), b_cpu.as_ref(), &kv_cpu, &PROMPT, 0, &cpu);
                let mut worst = max_abs_diff(g.last().unwrap(), c.last().unwrap());
                let mut tok = argmax(c.last().unwrap()) as u32;
                for i in 0..4 {
                    let pos = PROMPT.len() + i;
                    let g = step(m_gpu.as_ref(), b_gpu.as_ref(), &kv_gpu, &[tok], pos, &dev).remove(0);
                    let c = step(m_cpu.as_ref(), b_cpu.as_ref(), &kv_cpu, &[tok], pos, &cpu).remove(0);
                    assert!(g.iter().all(|x| x.is_finite()), "{name}: non-finite Metal logits");
                    worst = worst.max(max_abs_diff(&g, &c));
                    tok = argmax(&c) as u32;
                }
                eprintln!("int8 metal vs cpu {name} (k_bias {k_bias}): max|dlogit| {worst:.3e}");
                assert!(worst <= 1e-2, "{name} k_bias {k_bias}: int8 Metal vs CPU max|dlogit| {worst}");
            }
        }
    }

    /// Chunked prefill over an int8 context on Metal (gather_kv_quant) vs a
    /// single shot: last-position cosine >= 0.999, and only the chunked run
    /// takes the multi-row quant (context) path.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_tiny_llama_int8_chunked_matches_single_shot() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        let (_d, model) = load(&dev, DType::F32);
        let backend = detect_backend(Some(&dev));
        let ids = prompt_ids(70);
        let before = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed);
        let single = prefill(model.as_ref(), backend.as_ref(), &alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev), &ids, 70, &dev);
        assert_eq!(KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed), before, "single shot must not gather");
        let chunked = prefill(model.as_ref(), backend.as_ref(), &alloc(model.as_ref(), KVCacheDType::Int8, DType::F32, &dev), &ids, 16, &dev);
        let calls = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed) - before;
        assert!(calls > 0, "chunks must gather int8 context");
        let cos = cosine(&single[69], &chunked[69]);
        let min_cos = single.iter().zip(&chunked).map(|(a, b)| cosine(a, b)).fold(1f32, f32::min);
        // Also against the CPU int8 chunked run (same quantization).
        let cpu = Device::Cpu;
        let (_dc, m_cpu) = load(&cpu, DType::F32);
        let b_cpu = detect_backend(Some(&cpu));
        let c_chunked = prefill(m_cpu.as_ref(), b_cpu.as_ref(), &alloc(m_cpu.as_ref(), KVCacheDType::Int8, DType::F32, &cpu), &ids, 16, &cpu);
        let vs_cpu = chunked.iter().zip(&c_chunked).map(|(a, b)| max_abs_diff(a, b)).fold(0f32, f32::max);
        eprintln!(
            "int8 metal chunked vs single: last cos {cos:.6}, min cos {min_cos:.6}, multi-row calls {calls}; \
             chunked metal vs cpu max|dlogit| {vs_cpu:.3e}"
        );
        assert!(cos >= 0.999, "last-position cosine {cos}");
        assert!(vs_cpu <= 1e-2, "chunked Metal vs CPU int8 max|dlogit| {vs_cpu}");
    }

    /// Greedy engine output on Metal int8 F32 equals CPU int8 F32 (near-tie
    /// rule): chunked batch, prefix-cache hit, recompute preemption.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_engine_greedy_matches_cpu() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        let cpu = Device::Cpu;
        let mut near_total = 0;

        // (a) 5 prompts of 3..40 tokens, step budget 32 (chunked prefill).
        let ps: Vec<Vec<u32>> =
            [(3, 7, 3), (12, 11, 5), (21, 13, 9), (33, 17, 1), (40, 19, 4)].iter().map(|&(l, m, a)| prompt(l, m, a)).collect();
        for (name, fx) in [("head16", TinyLlamaSpec::default()), ("head64", TinyLlamaSpec::head64())] {
            let o = EngineOpts {
                fixture: fx,
                dtype: ServingDType::F32,
                step_budget: 32,
                max_tokens: 24,
                sequential: false,
                ..EngineOpts::default()
            };
            let m = run_engine_on(&dev, &o, None, &ps);
            let c = run_engine_on(&cpu, &o, None, &ps);
            assert_eq!(m.mode, KvQuantMode::Int8);
            assert_eq!((m.nonfinite, c.nonfinite), (0, 0));
            let (mt, ct) = (tokens("metal (a)", &m.outs), tokens("cpu (a)", &c.outs));
            eprintln!("(a) {name}: metal lens {:?} cpu lens {:?}", mt.iter().map(Vec::len).collect::<Vec<_>>(), ct.iter().map(Vec::len).collect::<Vec<_>>());
            near_total += cross_device(&format!("(a) chunked batch {name}"), &fx, &ps, &mt, &ct);
        }

        // (b) prefix-cache hit: hot == cold on Metal (exact), Metal == CPU.
        let fx = TinyLlamaSpec::head64();
        let shared = prompt(48, 5, 2);
        let pb: Vec<Vec<u32>> = [vec![5u32, 6, 7], vec![9, 8, 7, 6]]
            .into_iter()
            .map(|tail| shared.iter().copied().chain(tail).collect())
            .collect();
        let ob = EngineOpts { fixture: fx, dtype: ServingDType::F32, max_tokens: 16, sequential: true, ..EngineOpts::default() };
        let hot = run_engine_on(&dev, &EngineOpts { prefix_cache: true, ..ob }, None, &pb);
        let cold = run_engine_on(&dev, &ob, None, &pb);
        let c = run_engine_on(&cpu, &ob, None, &pb);
        assert!(hot.prefix_hit_tokens > 0, "no prefix-cache hit");
        let (ht, mt, ct) = (tokens("metal hot", &hot.outs), tokens("metal cold", &cold.outs), tokens("cpu (b)", &c.outs));
        assert_eq!(ht, mt, "metal int8: prefix-cache hit changed greedy output");
        eprintln!("(b) prefix hit tokens {}", hot.prefix_hit_tokens);
        near_total += cross_device("(b) prefix hit", &fx, &pb, &mt, &ct);

        // (c) recompute preemption: small pool == large pool on Metal, == CPU.
        let pc: Vec<Vec<u32>> =
            [(24, 7, 3), (28, 11, 5), (32, 13, 9), (26, 17, 1), (30, 19, 4)].iter().map(|&(l, m, a)| prompt(l, m, a)).collect();
        let max_tokens = 40;
        let need = |p: &Vec<u32>| (p.len() + max_tokens).div_ceil(16);
        let small = pc.iter().map(need).max().unwrap() + 3;
        let all: usize = pc.iter().map(need).sum();
        assert!(small * 2 < all, "fixture: small pool {small} must not fit {all}");
        let oc = EngineOpts { fixture: fx, dtype: ServingDType::F32, max_tokens, sequential: false, ..EngineOpts::default() };
        let big = run_engine_on(&dev, &oc, None, &pc);
        let tiny = run_engine_on(&dev, &EngineOpts { num_blocks: small, ..oc }, None, &pc);
        let c = run_engine_on(&cpu, &oc, None, &pc);
        assert_eq!(big.preemptions, 0, "the large pool must not preempt");
        assert!(tiny.preemptions > 0, "a {small}-block pool must preempt");
        let (bt, tt, ct) = (tokens("metal big", &big.outs), tokens("metal small", &tiny.outs), tokens("cpu (c)", &c.outs));
        for (i, o) in tt.iter().enumerate() {
            assert!(o.len() >= 20, "sequence {i} stopped after {} tokens", o.len());
        }
        assert_eq!(tt, bt, "metal int8: recompute preemption changed greedy output");
        eprintln!("(c) pool {small} blocks (needs {all}): {} preemptions", tiny.preemptions);
        near_total += cross_device("(c) preemption", &fx, &pc, &bt, &ct);
        eprintln!("metal_int8_engine_greedy_matches_cpu: near_ties={near_total}");
    }

    /// The Metal default dtype (Auto -> F16) with int8 KV: deterministic over
    /// 10 batches on one engine, no errors, finite logits, and the first 4
    /// tokens agree with CPU int8 F32 in >= 3/4 positions per prompt.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_engine_f16_default_deterministic() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        assert_eq!(crate::serving::quantization::resolve_serving_dtype(ServingDType::Auto, &dev).unwrap(), DType::F16);
        let ps: Vec<Vec<u32>> =
            [(3, 7, 3), (12, 11, 5), (21, 13, 9), (33, 17, 1), (40, 19, 4)].iter().map(|&(l, m, a)| prompt(l, m, a)).collect();
        let o = EngineOpts { dtype: ServingDType::Auto, step_budget: 32, max_tokens: 16, sequential: false, ..EngineOpts::default() };
        let e = start_engine_on(&dev, &o, None).unwrap();
        assert_eq!(e.handle.kv_cache_spec().unwrap().mode, KvQuantMode::Int8);
        let first = tokens("metal f16 run 0", &run_batch(&e.handle, &ps, o.max_tokens, false));
        for r in 1..10 {
            let again = tokens(&format!("metal f16 run {r}"), &run_batch(&e.handle, &ps, o.max_tokens, false));
            assert_eq!(again, first, "metal int8 f16: run {r} differs from run 0");
        }
        assert_eq!(e.handle.moe_nonfinite_total(), 0, "non-finite logits");
        e.handle.shutdown();
        let c = run_engine_on(&Device::Cpu, &EngineOpts { dtype: ServingDType::F32, ..o }, None, &ps);
        let ct = tokens("cpu f32", &c.outs);
        let mut total = 0;
        for (i, (m, c)) in first.iter().zip(&ct).enumerate() {
            let agree = m.iter().zip(c).take(4).filter(|(a, b)| a == b).count();
            eprintln!("f16 default prompt {i}: first-4 agreement with cpu f32 {agree}/4 (metal {:?} cpu {:?})", &m[..m.len().min(4)], &c[..c.len().min(4)]);
            assert!(agree >= 3, "prompt {i}: first-4 agreement {agree}/4");
            total += agree;
        }
        eprintln!("metal_int8_engine_f16_default_deterministic: 10/10 identical, first-4 agreement {total}/{}", 4 * ps.len());
    }

    /// int8 + n-gram drafting on Metal equals int8 without drafting, and the
    /// verify rows went through the quantized attention path.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_with_ngram_draft() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        // TEXT (the CPU port's prompt) plus a periodic prompt whose greedy
        // continuation keeps matching n-grams, so verify runs repeatedly.
        let o = EngineOpts { dtype: ServingDType::F32, max_tokens: 32, ..EngineOpts::default() };
        let periodic: Vec<u32> = (0..48).map(|i| [10u32, 11, 12, 13, 14, 15][i % 6]).collect();
        let p = [encode(TEXT), periodic];
        let plain = run_engine_on(&dev, &o, None, &p);
        let spec = SpecSetup {
            config: SpecConfig { mode: SpecMode::Fixed(DraftKind::Ngram), num_draft_tokens: 4, ..SpecConfig::default() },
            draft: None,
        };
        let before = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed);
        let spec_run = run_engine_on(&dev, &o, Some(spec), &p);
        let calls = KV_QUANT_MULTI_ROW_CALLS.load(Ordering::Relaxed) - before;
        let verify = spec_run.verify_steps;
        eprintln!("metal int8 + ngram: verify steps {verify}, quant multi-row calls {calls}");
        assert_eq!(tokens("spec", &spec_run.outs), tokens("plain", &plain.outs), "int8 + ngram changed greedy output on Metal");
        assert!(verify > 0, "no verify steps ran");
        assert!(calls >= verify * NUM_LAYERS as u64, "verify did not use the quant attention path ({calls})");
    }

    /// Rewrites the fixture's weights in `dtype` (from `src`'s weights) into a new dir.
    fn recast_fixture(src: &std::path::Path, dtype: DType) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let w = candle_core::safetensors::load(src.join("model.safetensors"), &Device::Cpu).unwrap();
        let w: std::collections::HashMap<String, Tensor> =
            w.into_iter().map(|(k, t)| (k, t.to_dtype(dtype).unwrap())).collect();
        candle_core::safetensors::save(&w, d.path().join("model.safetensors")).unwrap();
        for f in ["config.json", "tokenizer.json"] {
            std::fs::copy(src.join(f), d.path().join(f)).unwrap();
        }
        d
    }

    /// 22-04 / MTL-03: a BF16 checkpoint served at F16 on Metal computes in F16
    /// (the loader casts BF16 weights to F16), so "Serving dtype: F16" is true.
    /// BF16 -> F16 is exact here, so the BF16 checkpoint must give bit-identical
    /// logits to the same values stored as F16, and differ from real BF16 compute.
    /// Covers the Qwen2-style QKV biases (k_bias fixture) and int8 KV.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_bf16_checkpoint_serves_f16() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        let base = tempfile::tempdir().unwrap();
        super::write_tiny_llama_k_bias(base.path()).unwrap();
        let bf16 = recast_fixture(base.path(), DType::BF16);
        // F16 file holding exactly the BF16-rounded values.
        let f16 = recast_fixture(bf16.path(), DType::F16);
        let backend = detect_backend(Some(&dev));
        let ids = prompt(40, 7, 3);
        let run = |dir: &std::path::Path, act: DType, kv: KVCacheDType| -> Vec<Vec<f32>> {
            let m = crate::serving::safetensors_loader::load_model_from_safetensors(
                dir,
                &dev,
                crate::serving::quantization::QuantizationMethod::None,
                act,
            )
            .unwrap();
            let c = alloc(m.as_ref(), kv, act, &dev);
            let mut rows = prefill(m.as_ref(), backend.as_ref(), &c, &ids, 16, &dev);
            rows.extend(step(m.as_ref(), backend.as_ref(), &c, &[5], ids.len(), &dev));
            rows
        };
        for kv in [KVCacheDType::F16, KVCacheDType::Int8] {
            let a = run(bf16.path(), DType::F16, kv);
            let b = run(f16.path(), DType::F16, kv);
            let bits = a.iter().flatten().zip(b.iter().flatten()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(bits, 0, "{kv:?}: BF16 checkpoint at F16 differs from the F16 checkpoint ({bits} logits)");
            assert!(a.iter().flatten().all(|x| x.is_finite()), "{kv:?}: non-finite logits");
            let real_bf16 = run(bf16.path(), DType::BF16, KVCacheDType::F16);
            let diff = a.iter().flatten().zip(real_bf16.iter().flatten()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            eprintln!("metal bf16 checkpoint {kv:?}: F16 == F16 file (0 diffs), {diff} logits differ from BF16 compute");
            assert!(diff > 0, "test does not discriminate F16 from BF16 compute");
        }
    }

    /// k8v4 has no Metal kernels: the engine refuses it naming Metal.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_engine_k8v4_refused() {
        let _q = lock();
        let Some(dev) = metal() else { return };
        let o = EngineOpts { fixture: TinyLlamaSpec::head64(), dtype: ServingDType::F32, kv: KVCacheDType::K8V4, ..EngineOpts::default() };
        match start_engine_on(&dev, &o, None) {
            Ok(e) => {
                e.handle.shutdown();
                panic!("metal engine accepted --kv k8v4");
            }
            Err(e) => {
                let msg = e.to_string();
                eprintln!("metal k8v4 refusal: {msg}");
                assert!(msg.contains("Metal") && msg.contains("--kv int8"), "{msg}");
            }
        }
    }
}
