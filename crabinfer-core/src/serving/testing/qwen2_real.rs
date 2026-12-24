//! Real-checkpoint regression tests for the Qwen2 safetensors path.
//!
//! These need `Qwen/Qwen2.5-0.5B-Instruct` on disk and are `#[ignore]`d.
//! Point `CRABINFER_QWEN2_DIR` at a snapshot directory, or let the helper find
//! it in the hf-hub cache (`~/.cache/crabinfer/models--Qwen--Qwen2.5-0.5B-Instruct`).
//!
//! Run: `cargo test -p crabinfer-core --lib qwen2_real -- --ignored --nocapture`

#![cfg(test)]

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

use crate::serving::engine_loop::allocate_kv_caches;
use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
use crate::serving::models::{ForwardContext, ModelRunner};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::load_model_from_safetensors;

pub(crate) fn find_snapshot(env: &str, repo_dir: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env) {
        return Some(PathBuf::from(p));
    }
    let root = PathBuf::from(std::env::var("HOME").ok()?).join(".cache").join("crabinfer").join(repo_dir).join("snapshots");
    std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.join("config.json").exists() && p.join("tokenizer.json").exists())
}

const PROMPT: &str = "The capital of France is";
const NUM_BLOCKS: usize = 16;

/// Greedy-decode `n_new` tokens with the paged serving model.
pub(crate) fn greedy_serving(
    model: &dyn ModelRunner,
    backend: &dyn KernelBackend,
    dev: &Device,
    kv_dtype: DType,
    prompt: &[u32],
    n_new: usize,
) -> (Vec<u32>, Vec<f32>) {
    let cfg = model.config().clone();
    let kv = allocate_kv_caches(
        cfg.num_layers, NUM_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, kv_dtype, dev,
    )
    .unwrap();
    let blocks: Vec<i32> = (0..NUM_BLOCKS as i32).collect();
    let block_table = Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap();

    let mut out = Vec::new();
    let mut first_logits = Vec::new();
    let mut ids: Vec<u32> = prompt.to_vec();
    let mut start = 0usize;
    for step in 0..n_new {
        let chunk = &ids[start..];
        let n = chunk.len();
        let ids_t: Vec<i64> = chunk.iter().map(|&x| x as i64).collect();
        let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
        let ids_t = Tensor::new(ids_t.as_slice(), dev).unwrap();
        let positions = Tensor::new(pos.as_slice(), dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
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
            backend,
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        let logits = model.forward(&ids_t, &ctx).unwrap();
        let last: Vec<f32> = logits.get(n - 1).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
        if step == 0 {
            first_logits = last.clone();
        }
        let next = argmax(&last) as u32;
        out.push(next);
        start += n;
        ids.push(next);
    }
    (out, first_logits)
}

pub(crate) fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

fn tokenizer(dir: &std::path::Path) -> Tokenizer {
    Tokenizer::from_file(dir.join("tokenizer.json")).unwrap()
}

fn encode(tok: &Tokenizer, s: &str) -> Vec<u32> {
    tok.encode(s, false).unwrap().get_ids().to_vec()
}

/// Reference first-token logits from candle-transformers' Qwen2 (CPU, F32).
fn reference_logits(dir: &std::path::Path, prompt: &[u32]) -> Vec<f32> {
    use candle_transformers::models::qwen2::{Config, ModelForCausalLM};
    let cfg: Config =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let files = vec![dir.join("model.safetensors")];
    let vb = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(&files, DType::F32, &Device::Cpu).unwrap()
    };
    let mut m = ModelForCausalLM::new(&cfg, vb).unwrap();
    let ids = Tensor::new(prompt, &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    m.forward(&ids, 0).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn run_case(dev: &Device, dtype: DType) {
    let Some(dir) = find_snapshot("CRABINFER_QWEN2_DIR", "models--Qwen--Qwen2.5-0.5B-Instruct") else {
        eprintln!("Qwen2.5-0.5B-Instruct not found; skipping");
        return;
    };
    let tok = tokenizer(&dir);
    let prompt = encode(&tok, PROMPT);
    let model = load_model_from_safetensors(&dir, dev, QuantizationMethod::None, dtype).unwrap();
    let backend = detect_backend(Some(dev));
    let (ids, first) = greedy_serving(model.as_ref(), backend.as_ref(), dev, dtype, &prompt, 8);
    let text = tok.decode(&ids, true).unwrap();
    eprintln!("[{dev:?} {dtype:?}] prompt={prompt:?} -> {ids:?} {text:?}");

    if dev.is_cpu() && dtype == DType::F32 {
        let reference = reference_logits(&dir, &prompt);
        let d = max_abs_diff(&first, &reference);
        eprintln!("first-token max |logit diff| vs candle-transformers = {d}");
        assert_eq!(argmax(&first), argmax(&reference), "argmax differs from reference");
        assert!(d < 1e-2, "logits diverge from candle-transformers reference: {d}");
    }
    assert!(text.contains("Paris"), "expected 'Paris' in continuation, got {text:?}");
}

#[test]
#[ignore = "needs Qwen/Qwen2.5-0.5B-Instruct on disk (CRABINFER_QWEN2_DIR)"]
fn qwen2_real_cpu_f32_says_paris() {
    run_case(&Device::Cpu, DType::F32);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs Qwen/Qwen2.5-0.5B-Instruct on disk (CRABINFER_QWEN2_DIR) and a CUDA GPU"]
fn qwen2_real_cuda_says_paris() {
    let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        run_case(&dev, dtype);
    }
}

// ─── GPTQ (Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4) ─────────────────────────

fn run_gptq_case(dev: &Device, marlin: bool) -> String {
    let Some(dir) = find_snapshot(
        "CRABINFER_QWEN2_GPTQ_DIR",
        "models--Qwen--Qwen2.5-0.5B-Instruct-GPTQ-Int4",
    ) else {
        eprintln!("Qwen2.5-0.5B-Instruct-GPTQ-Int4 not found; skipping");
        return "Paris".into();
    };
    let tok = tokenizer(&dir);
    let prompt = encode(&tok, PROMPT);
    let backend: std::sync::Arc<dyn KernelBackend> = std::sync::Arc::from(detect_backend(Some(dev)));
    let model = crate::serving::safetensors_loader::load_model_from_safetensors_with_backend(
        &dir,
        dev,
        QuantizationMethod::None, // auto-detected from config.json
        marlin.then(|| std::sync::Arc::clone(&backend)),
        DType::F32,
    )
    .unwrap();
    let (ids, _) = greedy_serving(model.as_ref(), backend.as_ref(), dev, DType::F32, &prompt, 8);
    let text = tok.decode(&ids, true).unwrap();
    eprintln!("[GPTQ {dev:?} marlin={marlin}] -> {ids:?} {text:?}");
    assert!(
        !matches!(model.graph_capture(), crate::serving::models::GraphCapture::Supported),
        "quantized safetensors models must not be graph-captured"
    );
    text
}

#[test]
#[ignore = "needs Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 on disk (CRABINFER_QWEN2_GPTQ_DIR)"]
fn qwen2_gptq_real_cpu_says_paris() {
    let text = run_gptq_case(&Device::Cpu, false);
    assert!(text.contains("Paris"), "got {text:?}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 on disk and a CUDA GPU"]
fn qwen2_gptq_real_cuda_says_paris() {
    let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
    for marlin in [false, true] {
        let text = run_gptq_case(&dev, marlin);
        assert!(text.contains("Paris"), "marlin={marlin}: got {text:?}");
    }
}

// ─── AWQ (Qwen/Qwen2.5-0.5B-Instruct-AWQ, AutoAWQ GEMM packing) ──────────

/// 12-07: AutoAWQ GEMM checkpoints are converted to the GPTQ packing at load.
/// Before that the loader read `[K, N/8]` qweights as GPTQ `[K/8, N]`.
fn run_awq_case(dev: &Device, marlin: bool) -> String {
    let Some(dir) = find_snapshot("CRABINFER_QWEN2_AWQ_DIR", "models--Qwen--Qwen2.5-0.5B-Instruct-AWQ") else {
        eprintln!("Qwen2.5-0.5B-Instruct-AWQ not found; skipping");
        return "Paris".into();
    };
    let tok = tokenizer(&dir);
    let prompt = encode(&tok, PROMPT);
    let backend: std::sync::Arc<dyn KernelBackend> = std::sync::Arc::from(detect_backend(Some(dev)));
    let model = crate::serving::safetensors_loader::load_model_from_safetensors_with_backend(
        &dir,
        dev,
        QuantizationMethod::None, // auto-detected (quant_method "awq")
        marlin.then(|| std::sync::Arc::clone(&backend)),
        DType::F32,
    )
    .unwrap();
    let (ids, _) = greedy_serving(model.as_ref(), backend.as_ref(), dev, DType::F32, &prompt, 8);
    let text = tok.decode(&ids, true).unwrap();
    eprintln!("[AWQ {dev:?} marlin={marlin}] -> {ids:?} {text:?}");
    text
}

#[test]
#[ignore = "needs Qwen/Qwen2.5-0.5B-Instruct-AWQ on disk (CRABINFER_QWEN2_AWQ_DIR)"]
fn qwen2_awq_real_cpu_says_paris() {
    let text = run_awq_case(&Device::Cpu, false);
    assert!(text.contains("Paris"), "got {text:?}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs Qwen/Qwen2.5-0.5B-Instruct-AWQ on disk and a CUDA GPU"]
fn qwen2_awq_real_cuda_says_paris() {
    let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
    for marlin in [false, true] {
        let text = run_awq_case(&dev, marlin);
        assert!(text.contains("Paris"), "marlin={marlin}: got {text:?}");
    }
}

/// Regression: Qwen's q/k/v bias used candle `broadcast_add`, which uploads the
/// broadcast layout from host memory for >1 rows; CUDA graph capture for
/// batch >= 2 then failed ("captured graph contains 72 host-to-device copies")
/// and poisoned the context (first request 500). The backend bias add must be
/// capturable.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA graph capture; run alone with --ignored (capture is context-wide)"]
fn cuda_bias_add_is_graph_capturable() {
    use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
    let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
    let backend = detect_backend(Some(&dev));
    let x = Tensor::randn(0f32, 1.0, (4, 128), &dev).unwrap();
    let b = Tensor::randn(0f32, 1.0, 128, &dev).unwrap();
    let want: Vec<f32> = x.broadcast_add(&b).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let _ = backend.bias_add(&x, &b).unwrap(); // load the module outside capture
    let Device::Cuda(cd) = &dev else { unreachable!() };
    let stream = cd.cuda_stream();
    dev.synchronize().unwrap();
    stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
    let out = backend.bias_add(&x, &b);
    let graph = crate::serving::cuda_graphs::CudaGraphExecHandle::end_capture(&stream)
        .expect("bias_add must capture without host copies");
    let out = out.unwrap();
    graph.launch().unwrap();
    let got: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(got, want);
}
