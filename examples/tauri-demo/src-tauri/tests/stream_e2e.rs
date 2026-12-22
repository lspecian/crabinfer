//! End-to-end check of the backend path the `inference_*` commands use:
//! load a local GGUF → stream tokens with cancellation → read stats.
//!
//! Needs a real model, so it is `#[ignore]`d. Run with:
//!   cargo test --test stream_e2e -- --ignored --nocapture
//! Override the model with `CRABINFER_TEST_MODEL=/path/to/model.gguf`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crabinfer_tauri_demo_lib::backend::{Backend, ChatMessage};

fn model_path(default_id: &str, file: &str) -> Option<String> {
    if let Ok(p) = std::env::var("CRABINFER_TEST_MODEL") {
        return Some(p);
    }
    let p: PathBuf = [
        std::env::var("HOME").ok()?.as_str(),
        "Library/Application Support/CrabInfer/models",
        default_id,
        file,
    ]
    .iter()
    .collect();
    p.exists().then(|| p.to_string_lossy().into_owned())
}

fn msgs(q: &str) -> Vec<ChatMessage> {
    vec![
        ChatMessage { role: "system".into(), content: "You are a helpful assistant. Be concise.".into() },
        ChatMessage { role: "user".into(), content: q.into() },
    ]
}

fn run_stream(backend: &Backend, label: &str) {
    let mut text = String::new();
    let mut tokens = 0usize;
    let mut done_events = 0usize;
    let t0 = Instant::now();
    backend
        .stream(&msgs("Name three primary colors."), 64, |t, done| {
            if done {
                done_events += 1;
            } else {
                tokens += 1;
                text.push_str(t);
            }
        })
        .expect("stream failed");
    let wall = t0.elapsed().as_secs_f64();
    let stats = backend.last_stats().expect("no stats after stream");
    println!("[{label}] output: {text:?}");
    println!(
        "[{label}] {tokens} tokens, wall {wall:.2}s, engine: {:.1} tok/s, TTFT {:.0} ms, backend {}",
        stats.tokens_per_second, stats.time_to_first_token_ms, stats.backend
    );
    assert_eq!(done_events, 1, "exactly one done event");
    assert!(tokens > 0 && !text.trim().is_empty(), "no tokens streamed");
}

#[test]
#[ignore]
fn load_and_stream_qwen3_metal() {
    let Some(path) = model_path("qwen3-0.6b-q4km", "Qwen3-0.6B-Q4_K_M.gguf") else {
        eprintln!("model not found, skipping");
        return;
    };
    let backend = Arc::new(Backend::new());
    println!("device: {:?}", backend.device_info().chip_name);
    let t0 = Instant::now();
    backend.load_model(&path).expect("load failed");
    println!("loaded {path} in {:.2}s", t0.elapsed().as_secs_f64());
    assert!(backend.is_loaded());

    run_stream(&backend, "qwen3-0.6b");
    // Second turn must work too (KV cache reset between generations).
    run_stream(&backend, "qwen3-0.6b turn 2");

    // Cancellation: stop() from another thread ends the stream early with a
    // single done event, as the `inference_stop` command does.
    let b2 = backend.clone();
    let mut n = 0usize;
    let mut done = 0usize;
    backend
        .stream(&msgs("Write a long story about a crab."), 512, |_, d| {
            if d {
                done += 1;
            } else {
                n += 1;
                if n == 5 {
                    let b3 = b2.clone();
                    std::thread::spawn(move || b3.stop()).join().unwrap();
                }
            }
        })
        .expect("stream failed");
    println!("[stop] stopped after {n} tokens");
    assert_eq!(done, 1);
    assert!(n < 512 && n >= 5, "stop did not take effect: {n}");

    backend.unload();
    assert!(!backend.is_loaded());
}

#[test]
#[ignore]
fn load_and_stream_smollm2_cpu() {
    let Some(path) = model_path("smollm2-360m-q8", "SmolLM2-360M-Instruct-Q8_0.gguf") else {
        eprintln!("model not found, skipping");
        return;
    };
    let backend = Backend::new();
    backend.load_model(&path).expect("load failed");
    run_stream(&backend, "smollm2-360m");
}
