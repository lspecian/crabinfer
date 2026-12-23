//! Local-only staged memory breakdown of a GGUF load on Metal (19-02b).
//!
//! Replicates the engine's load sequence with candle directly and prints
//! Metal `current_allocated_size` plus `phys_footprint` (current and
//! lifetime max, the value jetsam enforces on iOS) after each stage:
//! Metal device, tokenizer, GGUF header, weights (the token embedding stays
//! quantized since candle 91dc2583, 19-02c), warmup forward, short prefill +
//! 64 decode tokens, and a
//! long prefill near the configured context (KV cache at ctx + attention
//! scratch).
//!
//! `#[ignore]`: needs a model on disk. Run ONE test per process, one model
//! per process, otherwise lifetime-max numbers include earlier work:
//!
//!   CRABINFER_TEST_MODEL=/path/model.gguf cargo test -p crabinfer-core --locked \
//!     --test memory_breakdown -- --ignored --nocapture --exact staged_load_breakdown
//!   CRABINFER_TEST_MODEL=/path/model.gguf cargo test -p crabinfer-core --locked \
//!     --test memory_breakdown -- --ignored --nocapture --exact embedding_dequantize_spike
//!
//! Other tests (same invocation, change the name): `retention_probe` (is
//! freed CPU/Metal memory reused?), `decode_to_ctx_peak` (KV filled to ctx,
//! asserts the structural estimate window), `load_and_decode64` (any
//! architecture, no tokenizer needed), `print_gguf_shape`.
//!
//! Lines start with `STAGE` / `EMBED` for grepping. Host numbers (macOS,
//! runtime shader compilation, no metallib), not device numbers.

#![cfg(feature = "metal")]

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_gemma3::ModelWeights as Gemma3;
use candle_transformers::models::quantized_llama::ModelWeights as Llama;
use candle_transformers::models::quantized_phi3::ModelWeights as Phi3;
use candle_transformers::models::quantized_qwen2::ModelWeights as Qwen2;
use candle_transformers::models::quantized_qwen3::ModelWeights as Qwen3;
use candle_transformers::models::quantized_qwen3_moe::GGUFQWenMoE as Qwen3Moe;
use std::path::PathBuf;

const MB: f64 = 1024.0 * 1024.0;
const CTX: usize = 2048;

fn model_path() -> Option<String> {
    if let Ok(p) = std::env::var("CRABINFER_TEST_MODEL") {
        return std::path::Path::new(&p).exists().then_some(p);
    }
    let p: PathBuf = [
        std::env::var("HOME").ok()?.as_str(),
        "Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km/Qwen3-0.6B-Q4_K_M.gguf",
    ]
    .iter()
    .collect();
    p.exists().then(|| p.to_string_lossy().into_owned())
}

fn phys_footprint() -> (u64, u64) {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(
            std::process::id() as libc::c_int,
            libc::RUSAGE_INFO_V4,
            &mut info as *mut _ as *mut libc::rusage_info_t,
        )
    };
    if rc != 0 {
        return (0, 0);
    }
    (info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint)
}

/// Return freed malloc pages to the OS (same call as the engine's
/// `force_memory_reclaim`) so the next stage shows retained vs live memory.
fn relief(name: &str, dev: Option<&Device>) {
    extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    }
    let freed = unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    println!("RELIEF after {name}: {:.0} MB returned", freed as f64 / MB);
    stage(&format!("{name}+relief"), dev);
}

fn metal_mb(dev: Option<&Device>) -> f64 {
    dev.and_then(|d| d.as_metal_device().ok())
        .map(|m| m.current_allocated_size() as f64 / MB)
        .unwrap_or(0.0)
}

fn stage(name: &str, dev: Option<&Device>) {
    if let Some(d) = dev {
        let _ = d.synchronize();
    }
    let (now, max) = phys_footprint();
    println!(
        "STAGE {:<22} metal_mb={:>7.0} footprint_mb={:>7.0} lifetime_max_mb={:>7.0}",
        name,
        metal_mb(dev),
        now as f64 / MB,
        max as f64 / MB
    );
}

enum M {
    Qwen3(Qwen3),
    Llama(Llama),
    Qwen2(Qwen2),
    Phi3(Phi3),
    Gemma3(Gemma3),
    Qwen3Moe(Qwen3Moe),
}
impl M {
    /// Same loader choice as the engine's `load_model_weights`.
    fn load(content: gguf_file::Content, file: &mut std::fs::File, dev: &Device) -> Self {
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_default();
        let qwen3_native = content.metadata.contains_key("qwen3.attention.head_count");
        match arch.as_str() {
            "qwen3" if qwen3_native => M::Qwen3(Qwen3::from_gguf(content, file, dev).unwrap()),
            "qwen3" | "qwen2" => M::Qwen2(Qwen2::from_gguf(content, file, dev).unwrap()),
            "phi3" => M::Phi3(Phi3::from_gguf(false, content, file, dev).unwrap()),
            "gemma3" | "gemma2" | "gemma" => M::Gemma3(Gemma3::from_gguf(content, file, dev).unwrap()),
            "qwen3moe" => M::Qwen3Moe(
                Qwen3Moe::from_gguf(content, file, dev, candle_core::DType::F32).unwrap(),
            ),
            _ => M::Llama(Llama::from_gguf(content, file, dev).unwrap()),
        }
    }
    fn forward(&mut self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        match self {
            M::Qwen3(m) => m.forward(x, pos),
            M::Llama(m) => m.forward(x, pos),
            M::Qwen2(m) => m.forward(x, pos),
            M::Phi3(m) => m.forward(x, pos),
            M::Gemma3(m) => m.forward(x, pos),
            M::Qwen3Moe(m) => m.forward(x, pos),
        }
    }
    fn clear(&mut self) {
        match self {
            M::Qwen3(m) => m.clear_kv_cache(),
            M::Llama(m) => m.clear_kv_cache(),
            // Reset at index_pos 0; Qwen3MoE has no clear (as in the engine).
            M::Qwen2(_) | M::Phi3(_) | M::Gemma3(_) | M::Qwen3Moe(_) => {}
        }
    }
}

fn print_metadata(content: &gguf_file::Content) {
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok().cloned())
        .unwrap_or_default();
    for k in [
        "block_count",
        "embedding_length",
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "context_length",
    ] {
        let key = format!("{arch}.{k}");
        println!("META {key} = {:?}", content.metadata.get(&key));
    }
    for name in ["token_embd.weight", "output.weight"] {
        if let Some(t) = content.tensor_infos.get(name) {
            println!("META {name} dtype={:?} shape={:?}", t.ggml_dtype, t.shape);
        } else {
            println!("META {name} absent (tied)");
        }
    }
}

#[test]
#[ignore = "local-only: needs a GGUF model and Metal"]
fn staged_load_breakdown() {
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    println!("MODEL {path}");
    stage("baseline", None);

    let dev = Device::new_metal(0).expect("metal");
    stage("metal_device", Some(&dev));

    let tok_path = std::path::Path::new(&path).parent().unwrap().join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).expect("tokenizer");
    stage("tokenizer", Some(&dev));

    let mut file = std::fs::File::open(&path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    print_metadata(&content);
    stage("gguf_header", Some(&dev));

    let mut model = M::load(content, &mut file, &dev);
    stage("weights_loaded", Some(&dev));
    relief("weights_loaded", Some(&dev));

    let dummy = Tensor::new(&[1u32], &dev).unwrap().unsqueeze(0).unwrap();
    model.forward(&dummy, 0).unwrap();
    model.clear();
    stage("warmup_forward", Some(&dev));

    // Short prompt + 64 decode tokens (the 19-02 PEAK scenario).
    let ids = tokenizer
        .encode("Write a long story about a crab.", true)
        .unwrap()
        .get_ids()
        .to_vec();
    let input = Tensor::new(ids.as_slice(), &dev).unwrap().unsqueeze(0).unwrap();
    let mut logits = model.forward(&input, 0).unwrap();
    let mut pos = ids.len();
    for _ in 0..64 {
        let next = logits.squeeze(0).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
        let x = Tensor::new(&[next], &dev).unwrap().unsqueeze(0).unwrap();
        logits = model.forward(&x, pos).unwrap();
        pos += 1;
    }
    stage("prefill_short+64", Some(&dev));

    // Long prefill near ctx: KV cache at ~ctx plus the attention scratch.
    model.clear();
    let long: Vec<u32> = (0..(CTX - 64) as u32).map(|i| 100 + (i % 5000)).collect();
    let input = Tensor::new(long.as_slice(), &dev).unwrap().unsqueeze(0).unwrap();
    let _ = model.forward(&input, 0).unwrap();
    stage("prefill_long_ctx", Some(&dev));
    relief("prefill_long_ctx", Some(&dev));
    // Decode to the full ctx so the KV holds CTX positions.
    let mut pos = long.len();
    while pos < CTX {
        let x = Tensor::new(&[7u32], &dev).unwrap().unsqueeze(0).unwrap();
        let _ = model.forward(&x, pos).unwrap();
        pos += 1;
    }
    stage("decode_to_ctx", Some(&dev));
    model.clear();
    stage("kv_cleared", Some(&dev));
    drop(model);
    stage("model_dropped", Some(&dev));
    relief("model_dropped", Some(&dev));
}

#[test]
#[ignore = "local-only: needs a GGUF model and Metal"]
fn embedding_dequantize_spike() {
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let dev = Device::new_metal(0).expect("metal");
    let mut file = std::fs::File::open(&path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    print_metadata(&content);
    stage("embed_base", Some(&dev));
    let q = content.tensor(&mut file, "token_embd.weight", &dev).unwrap();
    stage("embed_quantized_on_gpu", Some(&dev));
    let f = q.dequantize(&dev).unwrap();
    stage("embed_dequantized", Some(&dev));
    relief("embed_dequantized", Some(&dev));
    drop(q);
    stage("embed_quant_dropped", Some(&dev));
    println!("EMBED f32_mb={:.0}", f.elem_count() as f64 * 4.0 / MB);
    drop(f);
    stage("embed_all_dropped", Some(&dev));
}

/// Is freed memory reused? After the dequantize spike, allocate fresh CPU
/// and Metal memory of the F32 embedding size and see whether the
/// footprint grows (not reused) or stays flat (retained pages reused).
#[test]
#[ignore = "local-only: needs a GGUF model and Metal"]
fn retention_probe() {
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let dev = Device::new_metal(0).expect("metal");
    let mut file = std::fs::File::open(&path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let q = content.tensor(&mut file, "token_embd.weight", &dev).unwrap();
    let f = q.dequantize(&dev).unwrap();
    let n = f.elem_count();
    drop(q);
    drop(f);
    stage("probe_all_dropped", Some(&dev));
    let mut v: Vec<f32> = vec![0.0; n];
    for i in (0..n).step_by(1024) {
        v[i] = i as f32;
    }
    stage("probe_cpu_vec_touched", Some(&dev));
    drop(v);
    stage("probe_cpu_vec_dropped", Some(&dev));
    let t = Tensor::ones(n, candle_core::DType::F32, &dev).unwrap();
    stage("probe_metal_tensor", Some(&dev));
    drop(t);
    stage("probe_metal_dropped", Some(&dev));
}

/// Load, short prefill, then decode token by token up to CTX so the KV
/// cache holds CTX positions without a long-prompt prefill spike. Prints
/// the footprint every 256 positions.
#[test]
#[ignore = "local-only: needs a GGUF model and Metal"]
fn decode_to_ctx_peak() {
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let dev = Device::new_metal(0).expect("metal");
    let tok_path = std::path::Path::new(&path).parent().unwrap().join("tokenizer.json");
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).expect("tokenizer");
    let mut file = std::fs::File::open(&path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let mut model = M::load(content, &mut file, &dev);
    stage("ctx_loaded", Some(&dev));
    let ids = tokenizer
        .encode("Write a long story about a crab.", true)
        .unwrap()
        .get_ids()
        .to_vec();
    let input = Tensor::new(ids.as_slice(), &dev).unwrap().unsqueeze(0).unwrap();
    let mut logits = model.forward(&input, 0).unwrap();
    let mut pos = ids.len();
    while pos < CTX {
        let next = logits.squeeze(0).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
        let x = Tensor::new(&[next], &dev).unwrap().unsqueeze(0).unwrap();
        logits = model.forward(&x, pos).unwrap();
        pos += 1;
        if pos % 256 == 0 {
            stage(&format!("ctx_pos_{pos}"), Some(&dev));
        }
    }
    stage("ctx_full", Some(&dev));
    let (_, lifetime_max) = phys_footprint();
    let est = crabinfer_core::estimate_model_memory(path.clone(), CTX as u32).unwrap();
    let d = (est as f64 - lifetime_max as f64) / lifetime_max as f64 * 100.0;
    println!(
        "VALIDATE estimate_mb={:.0} lifetime_max_mb={:.0} delta={d:+.1}%",
        est as f64 / MB,
        lifetime_max as f64 / MB
    );
    assert!(
        (-10.0..=30.0).contains(&d),
        "structural estimate {d:+.1}% off the measured peak (window -10%..+30%)"
    );
}

/// Print the GGUF fields the estimator uses (no weights loaded).
#[test]
#[ignore = "local-only: needs a GGUF model"]
fn print_gguf_shape() {
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let mut file = std::fs::File::open(&path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    print_metadata(&content);
}

/// Engine-like run for any architecture, no tokenizer needed: load,
/// warmup forward + clear, 8-token prefill, 64 decode tokens. Prints the
/// same footprint numbers the 19-02 PEAK test reports (without the
/// tokenizer), plus the structural estimate for comparison.
#[test]
#[ignore = "local-only: needs a GGUF model and Metal"]
fn load_and_decode64() {
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let dev = Device::new_metal(0).expect("metal");
    let mut file = std::fs::File::open(&path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    print_metadata(&content);
    let mut model = M::load(content, &mut file, &dev);
    stage("d64_loaded", Some(&dev));
    let dummy = Tensor::new(&[1u32], &dev).unwrap().unsqueeze(0).unwrap();
    model.forward(&dummy, 0).unwrap();
    model.clear();
    stage("d64_warmup", Some(&dev));
    let ids: Vec<u32> = (0..8).map(|i| 100 + i).collect();
    let input = Tensor::new(ids.as_slice(), &dev).unwrap().unsqueeze(0).unwrap();
    let mut logits = model.forward(&input, 0).unwrap();
    for pos in ids.len()..ids.len() + 64 {
        let next = logits.squeeze(0).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
        let x = Tensor::new(&[next], &dev).unwrap().unsqueeze(0).unwrap();
        logits = model.forward(&x, pos).unwrap();
    }
    stage("d64_decoded", Some(&dev));
}
