//! lm_head only for sampled rows (`forward_rows`) vs the matching rows of
//! the full forward, on every tiny fixture, and the engine's output.
//!
//! Exactness: everything up to the final norm is bit-identical (same ops on
//! the same rows), and so is a step where the selected rows are all rows
//! (pure decode: no copy, same GEMM). The lm_head GEMM itself is NOT
//! bit-stable across row counts on candle's CPU gemm (an `[M, H] x [H, V]`
//! row depends on M's micro-tile layout: rows {4, 11} of an M=12 product
//! differ by a few ULP from the same rows computed with M=2, while rows 0..8
//! match an M=8 product), so prefill rows are compared within GEMM rounding
//! (1e-5 relative) with identical argmax, and engine greedy tokens must be
//! identical.

use candle_core::{DType, Device, Tensor};

use super::{last_token_rows, select_rows, ForwardContext, ModelConfig, ModelRunner};
use crate::serving::engine_loop::allocate_kv_caches;
use crate::serving::kernels::{CpuBackend, KernelBackend, BLOCK_SIZE};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::testing::{tiny_llama, tiny_mimo, tiny_moe, tiny_qwen_moe};

/// Two fresh prefills (lengths 5 and 7) in one batch, plus a second step
/// that mixes a decode row (seq A) with a 3-token context continuation (seq B).
struct Batch {
    ids: Tensor,
    positions: Tensor,
    slots: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    qsl: Vec<usize>,
    seq_lens: Vec<usize>,
    all_decode: bool,
}

fn batch(seqs: &[(&[u32], usize)], vocab: usize, dev: &Device) -> Batch {
    // seq i owns blocks [2i, 2i+1].
    let (mut ids, mut pos, mut slots, mut qsl, mut lens) = (vec![], vec![], vec![], vec![0usize], vec![]);
    for (i, (toks, start)) in seqs.iter().enumerate() {
        for (j, &t) in toks.iter().enumerate() {
            ids.push((t as usize % vocab) as i64);
            let p = start + j;
            pos.push(p as i64);
            slots.push(((2 * i) * BLOCK_SIZE + p) as i32);
        }
        qsl.push(qsl.last().unwrap() + toks.len());
        lens.push(start + toks.len());
    }
    let dev = dev.clone();
    let bt: Vec<i32> = (0..seqs.len() as i32).flat_map(|i| [2 * i, 2 * i + 1]).collect();
    Batch {
        ids: Tensor::new(ids.as_slice(), &dev).unwrap(),
        positions: Tensor::new(pos.as_slice(), &dev).unwrap(),
        slots: Tensor::new(slots.as_slice(), &dev).unwrap(),
        block_table: Tensor::new(bt.as_slice(), &dev).unwrap().reshape((seqs.len(), 2)).unwrap(),
        context_lens: Tensor::new(lens.iter().map(|&l| l as i32).collect::<Vec<_>>().as_slice(), &dev).unwrap(),
        all_decode: seqs.iter().all(|(t, s)| t.len() == 1 && *s > 0),
        qsl,
        seq_lens: lens,
    }
}

fn ctx<'a>(b: &'a Batch, kv: &'a [(Tensor, Tensor)], backend: &'a dyn KernelBackend) -> ForwardContext<'a> {
    ForwardContext {
        positions: &b.positions,
        block_table: &b.block_table,
        slot_mapping: &b.slots,
        context_lens: &b.context_lens,
        query_start_loc: &b.qsl,
        seq_lens: &b.seq_lens,
        kv_caches: kv,
        max_context_len: *b.seq_lens.iter().max().unwrap(),
        is_all_decode: b.all_decode,
        backend,
        kv_quant: None,
        seq_ids: None,
        token_ids: None,
    }
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().map(|x| x.to_bits()).collect()
}

/// Same shape, max |diff| <= tol * max(1, max |want|), same argmax per row.
fn assert_close(what: &str, got: &Tensor, want: &Tensor) {
    assert_close_tol(what, got, want, 1e-5)
}

fn assert_close_tol(what: &str, got: &Tensor, want: &Tensor, tol: f32) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    let g: Vec<Vec<f32>> = got.to_dtype(DType::F32).unwrap().to_vec2().unwrap();
    let w: Vec<Vec<f32>> = want.to_dtype(DType::F32).unwrap().to_vec2().unwrap();
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for (r, (gr, wr)) in g.iter().zip(&w).enumerate() {
        let scale = wr.iter().fold(1f32, |m, x| m.max(x.abs()));
        let diff = gr.iter().zip(wr).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= tol * scale, "{what} row {r}: max|diff| {diff} (scale {scale})");
        assert_eq!(argmax(gr), argmax(wr), "{what} row {r}: argmax");
    }
}

fn kv_for(m: &dyn ModelRunner, dev: &Device) -> Vec<(Tensor, Tensor)> {
    let c: &ModelConfig = m.config();
    allocate_kv_caches(m.num_kv_layers(), 8, c.num_kv_heads, c.head_size, BLOCK_SIZE, DType::F32, dev).unwrap()
}

/// For a prefill step and a mixed decode + continuation step: `forward_rows`
/// equals the selected rows of `forward` bit for bit, and (when the model has
/// a hidden output) `forward_with_hidden_rows` keeps the full hidden.
fn check_model(name: &str, m: &dyn ModelRunner) {
    check_model_on(name, m, &Device::Cpu, &CpuBackend::new(), 1e-5)
}

fn check_model_on(name: &str, m: &dyn ModelRunner, dev: &Device, backend: &dyn KernelBackend, tol: f32) {
    let v = m.config().vocab_size;
    let a: Vec<u32> = (3..8).collect();
    let b: Vec<u32> = (9..16).collect();
    let steps = [
        batch(&[(&a, 0), (&b, 0)], v, dev),
        batch(&[(&[20], 5), (&[21, 22, 23], 7)], v, dev),
        // Pure decode: every row is sampled -> identical GEMM, bit-exact.
        batch(&[(&[24], 6), (&[25], 10)], v, dev),
    ];
    // Single-sequence prefill (the common server case): rows = [T-1], a
    // contiguous range -> the narrow (non-zero start offset) path.
    {
        let solo = batch(&[(&b, 0)], v, dev);
        let rows = last_token_rows(&solo.qsl);
        assert_eq!(rows, vec![b.len() - 1]);
        let (kf, kr) = (kv_for(m, dev), kv_for(m, dev));
        let full = m.forward(&solo.ids, &ctx(&solo, &kf, backend)).unwrap();
        let got = m.forward_rows(&solo.ids, &ctx(&solo, &kr, backend), &rows).unwrap();
        assert_close_tol(&format!("{name} single-sequence prefill"), &got, &select_rows(&full, &rows).unwrap(), tol);
    }
    // Full-logits reference and the row-restricted run each get their own
    // cache; both write the same K/V in the same order.
    let (kv_full, kv_rows) = (kv_for(m, dev), kv_for(m, dev));
    for (step, bt) in steps.iter().enumerate() {
        let rows = last_token_rows(&bt.qsl);
        let full = m.forward(&bt.ids, &ctx(bt, &kv_full, backend)).unwrap();
        assert_eq!(full.dims(), &[bt.qsl[bt.qsl.len() - 1], v], "{name}: full logits shape");
        let got = m.forward_rows(&bt.ids, &ctx(bt, &kv_rows, backend), &rows).unwrap();
        assert_eq!(got.dims(), &[rows.len(), v], "{name} step {step}: rows logits shape");
        assert_close_tol(&format!("{name} step {step}"), &got, &select_rows(&full, &rows).unwrap(), tol);
        if bt.all_decode {
            assert_eq!(bits(&got), bits(&full), "{name}: decode step must be bit-identical");
        }

        // Hidden variant (MTP): same logits rows, hidden over every row.
        let (kh_full, kh_rows) = (kv_for(m, dev), kv_for(m, dev));
        if step == 0 {
            let (lf, hf) = m.forward_with_hidden(&bt.ids, &ctx(bt, &kh_full, backend)).unwrap();
            let (lr, hr) = m.forward_with_hidden_rows(&bt.ids, &ctx(bt, &kh_rows, backend), &rows).unwrap();
            assert_close_tol(&format!("{name} hidden variant"), &lr, &select_rows(&lf, &rows).unwrap(), tol);
            match (hf, hr) {
                (Some(hf), Some(hr)) => {
                    assert_eq!(hr.dim(0).unwrap(), bt.qsl[bt.qsl.len() - 1], "{name}: hidden must keep every row");
                    assert_eq!(bits(&hf), bits(&hr), "{name}: hidden differs");
                }
                (None, None) => {}
                _ => panic!("{name}: hidden presence differs"),
            }
        }
    }
}

#[test]
fn select_rows_and_last_token_rows() {
    let x = Tensor::arange(0f32, 12.0, &Device::Cpu).unwrap().reshape((4, 3)).unwrap();
    assert_eq!(last_token_rows(&[0, 5, 12]), vec![4, 11]);
    assert_eq!(last_token_rows(&[0, 1, 2, 3]), vec![0, 1, 2]);
    assert_eq!(bits(&select_rows(&x, &[0, 1, 2, 3]).unwrap()), bits(&x));
    assert_eq!(select_rows(&x, &[1, 2]).unwrap().to_vec2::<f32>().unwrap(), vec![vec![3., 4., 5.], vec![6., 7., 8.]]);
    assert_eq!(select_rows(&x, &[0, 3]).unwrap().to_vec2::<f32>().unwrap(), vec![vec![0., 1., 2.], vec![9., 10., 11.]]);
    assert_eq!(select_rows(&x, &[3]).unwrap().dims(), &[1, 3]);
    // Non-identity selections are fresh tensors at offset 0 (CUDA fused
    // kernels ignore layout offsets), never narrow views.
    for rows in [vec![3usize], vec![1, 2], vec![0, 3]] {
        assert_eq!(select_rows(&x, &rows).unwrap().layout().start_offset(), 0, "{rows:?}");
    }
}

#[test]
fn forward_rows_bit_identical_tiny_llama() {
    let d = tempfile::tempdir().unwrap();
    tiny_llama::write_tiny_llama(d.path()).unwrap();
    let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    check_model("tiny_llama", m.as_ref());
}

/// Mistral and Phi-3 load the tiny Llama weights under their own architecture.
#[test]
fn forward_rows_bit_identical_mistral_phi3() {
    for (arch, mt) in [("MistralForCausalLM", "mistral"), ("Phi3ForCausalLM", "phi3")] {
        let d = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(d.path()).unwrap();
        let cfg = std::fs::read_to_string(d.path().join("config.json")).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(&cfg).unwrap();
        cfg["architectures"] = serde_json::json!([arch]);
        cfg["model_type"] = serde_json::json!(mt);
        std::fs::write(d.path().join("config.json"), cfg.to_string()).unwrap();
        let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32)
            .unwrap_or_else(|e| panic!("{arch}: {e}"));
        check_model(arch, m.as_ref());
    }
}

#[test]
fn forward_rows_bit_identical_qwen_mtp() {
    let d = tempfile::tempdir().unwrap();
    tiny_mimo::write_tiny_mimo(d.path(), tiny_mimo::TinyMimoVariant::AttnNoisy).unwrap();
    let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    assert!(m.num_mtp_layers() > 0);
    check_model("tiny_mimo", m.as_ref());
}

#[test]
fn forward_rows_bit_identical_deepseek_moe() {
    let d = tempfile::tempdir().unwrap();
    tiny_moe::write_tiny_moe(d.path()).unwrap();
    let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    check_model("tiny_moe", m.as_ref());
}

#[test]
fn forward_rows_bit_identical_qwen_moe() {
    for (name, p) in [("qwen2_moe", tiny_qwen_moe::qwen2_moe_params()), ("qwen3_moe", tiny_qwen_moe::qwen3_moe_params())] {
        let d = tempfile::tempdir().unwrap();
        tiny_qwen_moe::write_tiny_qwen_moe(d.path(), &p).unwrap();
        let m = load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
        check_model(name, m.as_ref());
    }
}

/// GGUF Llama path (QMatMul lm_head) on the on-disk SmolLM2 Q8_0 (skipped when absent).
#[test]
fn forward_rows_bit_identical_gguf_llama() {
    let Some(home) = std::env::var_os("HOME") else { return };
    let path = std::path::Path::new(&home).join(".crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf");
    let Ok(mut f) = std::fs::File::open(&path) else { return };
    let ct = candle_core::quantized::gguf_file::Content::read(&mut f).unwrap();
    let m = super::load_model_from_gguf(ct, &mut f, &Device::Cpu, QuantizationMethod::None).unwrap();
    check_model("gguf_smollm2", m.as_ref());
}

/// Regression (CUDA): the CUDA fused RMSNorm / norm+linear kernels read the
/// raw storage and ignore a tensor's layout start offset, so a `narrow`ed
/// last row (a contiguous view at offset (T-1)*H) normalized row 0 instead.
/// Covers the GGUF-free fixtures with every final-norm variant.
#[cfg(feature = "cuda")]
#[test]
fn forward_rows_matches_full_forward_cuda() {
    let _g = crate::serving::testing::gpu_test_lock();
    let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
    let backend = crate::serving::kernels::detect_backend(Some(&dev));
    let d = tempfile::tempdir().unwrap();
    tiny_llama::write_tiny_llama(&d.path().join("llama")).unwrap();
    tiny_mimo::write_tiny_mimo(&d.path().join("mimo"), tiny_mimo::TinyMimoVariant::AttnNoisy).unwrap();
    tiny_qwen_moe::write_tiny_qwen_moe(&d.path().join("qmoe"), &tiny_qwen_moe::qwen3_moe_params()).unwrap();
    for name in ["llama", "mimo", "qmoe"] {
        let m = load_model_from_safetensors(&d.path().join(name), &dev, QuantizationMethod::None, DType::F32).unwrap();
        // cuBLAS may pick a different GEMM for M=2 vs M=12.
        check_model_on(name, m.as_ref(), &dev, backend.as_ref(), 1e-4);
    }
}

// ─── Engine: before/after equivalence ──────────────────────────────────────

/// Only implements `forward`: the default `forward_rows` runs the full
/// forward and selects, i.e. the pre-fix full-logits behaviour.
struct FullLogits(Box<dyn ModelRunner>);

impl ModelRunner for FullLogits {
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> candle_core::Result<Tensor> {
        self.0.forward(input_ids, ctx)
    }
    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(FullLogits(self.0.clone_model()))
    }
    fn num_layers(&self) -> usize {
        self.0.num_layers()
    }
    fn num_kv_heads(&self) -> usize {
        self.0.num_kv_heads()
    }
    fn head_size(&self) -> usize {
        self.0.head_size()
    }
    fn num_heads(&self) -> usize {
        self.0.num_heads()
    }
    fn config(&self) -> &ModelConfig {
        self.0.config()
    }
}

/// (token, logprob bits, top-5 logprob bits) per generated token, per prompt.
type Trace = Vec<Vec<(u32, u32, Vec<(u32, u32)>)>>;

fn engine_trace(model: Box<dyn ModelRunner>, dir: &std::path::Path, budget: usize) -> Trace {
    use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let prompts: Vec<Vec<u32>> = ["short one", "a somewhat longer prompt for the prefill path", "third"]
        .iter()
        .map(|p| tok.encode(*p, false).unwrap().get_ids().to_vec())
        .collect();
    let handle = EngineHandle::start(
        model,
        tok,
        tiny_llama::EOS_TOKEN_ID,
        Device::Cpu,
        ServingEngineConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: budget,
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
        max_tokens: 10,
        logprobs: true,
        top_logprobs: 5,
        ..Default::default()
    };
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let out = rt.block_on(async {
        // Submit together so prefills share steps (multi-segment batches).
        let mut rxs: Vec<_> = prompts.iter().map(|p| handle.submit(p.clone(), params.clone()).unwrap()).collect();
        let mut all = Vec::new();
        for rx in rxs.iter_mut() {
            let mut v = Vec::new();
            while let Some(t) = rx.recv().await {
                assert_ne!(t.finish_reason, Some(crate::serving::sequence::FinishReason::Error));
                let top = t.top_logprobs.unwrap_or_default().iter().map(|l| (l.token_id, l.logprob.to_bits())).collect();
                v.push((t.token_id, t.logprob.unwrap_or(f32::NAN).to_bits(), top));
                if t.finish_reason.is_some() {
                    break;
                }
            }
            all.push(v);
        }
        all
    });
    handle.shutdown();
    out
}

#[test]
fn engine_output_unchanged_by_last_row_logits() {
    let d = tempfile::tempdir().unwrap();
    tiny_llama::write_tiny_llama(d.path()).unwrap();
    let load = || load_model_from_safetensors(d.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    // 4096: single-shot prefills; 8: chunked prefill + mixed decode batches.
    for budget in [4096, 8] {
        let before = engine_trace(Box::new(FullLogits(load())), d.path(), budget);
        let after = engine_trace(load(), d.path(), budget);
        assert!(before.iter().all(|v| !v.is_empty()));
        let toks = |t: &Trace| t.iter().map(|v| v.iter().map(|x| x.0).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(toks(&before), toks(&after), "budget {budget}: greedy tokens changed");
        for (b, a) in before.iter().flatten().zip(after.iter().flatten()) {
            let (lb, la) = (f32::from_bits(b.1), f32::from_bits(a.1));
            assert!((lb - la).abs() <= 1e-5, "budget {budget}: logprob {lb} vs {la}");
            let ids = |x: &[(u32, u32)]| x.iter().map(|y| y.0).collect::<Vec<_>>();
            assert_eq!(ids(&b.2), ids(&a.2), "budget {budget}: top-5 ids");
        }
    }
}

