//! Local-only real-model tests for the iOS engine controls (19-02):
//! lock-free cancel, suspend/resume, and peak memory vs GGUF file size.
//!
//! All tests are `#[ignore]` because they need a GGUF on disk; CI skips them.
//! They do not start with `metal_`, so scripts/metal-local.sh does not pick
//! them up. Run on an Apple Silicon Mac with:
//!
//!   cargo test -p crabinfer-core --locked --test ios_engine_e2e -- --ignored --nocapture
//!
//! Model: `CRABINFER_TEST_MODEL=/path/to/model.gguf`, else
//! `~/Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km/Qwen3-0.6B-Q4_K_M.gguf`
//! (tokenizer.json beside it). Missing model -> "SKIP: no model".
//!
//! For clean footprint numbers run the peak test on its own, one model per
//! process (otherwise earlier tests' allocations are included):
//!
//!   cargo test -p crabinfer-core --locked --test ios_engine_e2e -- --ignored --nocapture peak_memory
//!   CRABINFER_TEST_MODEL=".../smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf" cargo test ... peak_memory
//!
//! Apple-only: the peak test reads `proc_pid_rusage` (Darwin libc), so the file
//! is compiled out elsewhere (Linux CI builds every test target).
#![cfg(any(target_os = "macos", target_os = "ios"))]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crabinfer_core::{CrabInferEngine, CrabInferError, EngineConfig};

const PROMPT: &str = "Write a long story about a crab.";

/// The tests each load a model and drive the GPU; run them one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn default_model(id: &str, file: &str) -> Option<String> {
    let p: PathBuf = [
        std::env::var("HOME").ok()?.as_str(),
        "Library/Application Support/CrabInfer/models",
        id,
        file,
    ]
    .iter()
    .collect();
    p.exists().then(|| p.to_string_lossy().into_owned())
}

fn model_path() -> Option<String> {
    if let Ok(p) = std::env::var("CRABINFER_TEST_MODEL") {
        return std::path::Path::new(&p).exists().then_some(p);
    }
    default_model("qwen3-0.6b-q4km", "Qwen3-0.6B-Q4_K_M.gguf")
}

fn engine_for(path: &str) -> CrabInferEngine {
    let cfg = EngineConfig {
        model_path: String::new(),
        max_tokens: 512,
        temperature: 0.0,
        top_p: 0.9,
        context_length: 2048,
        use_metal: true,
        memory_limit_bytes: 0,
        metallib_path: String::new(),
    };
    let engine = CrabInferEngine::new(cfg).expect("engine");
    engine.load_model(path.to_string()).expect("load_model");
    engine
}

#[derive(Debug)]
enum End {
    None,
    Eos,
    Suspended,
    Err(String),
    Max,
}

/// Stream up to 400 tokens, counting each produced token in `counter`.
fn stream_loop(engine: &CrabInferEngine, counter: &AtomicU32) -> End {
    for _ in 0..400 {
        match engine.next_token(PROMPT.to_string()) {
            Ok(Some(t)) if t.is_end_of_sequence => return End::Eos,
            Ok(Some(_)) => {
                counter.fetch_add(1, Ordering::SeqCst);
            }
            Ok(None) => return End::None,
            Err(CrabInferError::Suspended) => return End::Suspended,
            Err(e) => return End::Err(e.to_string()),
        }
    }
    End::Max
}

fn wait_for(counter: &AtomicU32, n: u32, timeout: Duration) -> u32 {
    let t = Instant::now();
    loop {
        let c = counter.load(Ordering::SeqCst);
        if c >= n || t.elapsed() > timeout {
            return c;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn stream_n(engine: &CrabInferEngine, n: usize) -> String {
    let mut text = String::new();
    for i in 0..n {
        match engine.next_token(PROMPT.to_string()) {
            Ok(Some(t)) => {
                if t.is_end_of_sequence {
                    break;
                }
                text.push_str(&t.text);
            }
            Ok(None) => break,
            Err(e) => panic!("token {i} after recovery failed: {e}"),
        }
    }
    text
}

#[test]
#[ignore = "local-only: needs a GGUF model"]
fn cancel_stops_streaming_within_two_tokens() {
    let _s = serial();
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let engine = Arc::new(engine_for(&path));
    let counter = Arc::new(AtomicU32::new(0));
    let (e2, c2) = (engine.clone(), counter.clone());
    let worker = std::thread::spawn(move || stream_loop(&e2, &c2));

    let recorded = wait_for(&counter, 5, Duration::from_secs(60));
    assert!(recorded >= 5, "stream did not reach 5 tokens (got {recorded})");
    let t = Instant::now();
    engine.cancel();
    let cancel_dt = t.elapsed();
    let end = worker.join().unwrap();
    let final_count = counter.load(Ordering::SeqCst);
    let after = final_count - recorded;
    println!(
        "CANCEL stream: recorded={recorded} final={final_count} tokens_after_cancel={after} cancel_call={:?} end={end:?}",
        cancel_dt
    );
    assert!(cancel_dt < Duration::from_millis(10), "cancel() took {cancel_dt:?}");
    assert!(after <= 2, "{after} tokens produced after cancel");
    assert!(matches!(end, End::None), "stream should end with Ok(None), got {end:?}");
    let stats = engine.last_stats().expect("last_stats after cancel");
    assert!(stats.tokens_generated >= 5, "stats {:?}", stats.tokens_generated);
    assert!(!engine.cancel_pending());

    engine.reset();
    let text = stream_n(&engine, 8);
    println!("after cancel+reset: {text:?}");
    assert!(!text.trim().is_empty(), "generation after cancel produced nothing");
}

#[test]
#[ignore = "local-only: needs a GGUF model"]
fn cancel_stops_complete() {
    let _s = serial();
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let engine = Arc::new(engine_for(&path));
    let e2 = engine.clone();
    let t0 = Instant::now();
    let worker = std::thread::spawn(move || e2.complete(PROMPT.to_string(), 400, 0.0));
    std::thread::sleep(Duration::from_millis(300));
    let t = Instant::now();
    engine.cancel();
    let cancel_dt = t.elapsed();
    let out = worker.join().unwrap().expect("complete after cancel returns Ok");
    let stats = engine.last_stats().expect("stats after cancelled complete");
    println!(
        "CANCEL complete: tokens_generated={} wall={:?} cancel_call={:?} text_len={}",
        stats.tokens_generated,
        t0.elapsed(),
        cancel_dt,
        out.len()
    );
    assert!(cancel_dt < Duration::from_millis(10), "cancel() took {cancel_dt:?}");
    assert!(stats.tokens_generated < 400, "complete was not cancelled");
    assert!(stats.tokens_generated >= 1);
    assert!(!engine.cancel_pending(), "cancel leaked past complete()");

    // Next generation is not poisoned by the cancel.
    let out2 = engine.complete("Say hello.".to_string(), 8, 0.0).expect("complete after cancel");
    let s2 = engine.last_stats().unwrap();
    println!("after cancel: {} tokens {out2:?}", s2.tokens_generated);
    assert!(s2.tokens_generated >= 1);
}

#[test]
#[ignore = "local-only: needs a GGUF model"]
fn suspend_resume_cycle() {
    let _s = serial();
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    let engine = Arc::new(engine_for(&path));
    let counter = Arc::new(AtomicU32::new(0));
    let (e2, c2) = (engine.clone(), counter.clone());
    let worker = std::thread::spawn(move || stream_loop(&e2, &c2));

    let recorded = wait_for(&counter, 5, Duration::from_secs(60));
    assert!(recorded >= 5, "stream did not reach 5 tokens (got {recorded})");
    let t = Instant::now();
    let idle = engine.suspend(2000);
    let suspend_dt = t.elapsed();
    let end = worker.join().unwrap();
    let c1 = counter.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(200));
    let c2 = counter.load(Ordering::SeqCst);
    println!(
        "SUSPEND: idle={idle} in {suspend_dt:?}, recorded={recorded} final={c2} tokens_after={} end={end:?}",
        c2 - recorded
    );
    assert!(idle, "suspend did not reach idle within 2 s");
    assert!(engine.is_suspended());
    assert!(
        matches!(end, End::None | End::Suspended),
        "worker should stop with Ok(None) or Suspended, got {end:?}"
    );
    assert_eq!(c1, c2, "tokens kept coming after suspend");
    assert!(matches!(
        engine.next_token(PROMPT.to_string()),
        Err(CrabInferError::Suspended)
    ));
    assert!(matches!(
        engine.complete(PROMPT.to_string(), 4, 0.0),
        Err(CrabInferError::Suspended)
    ));

    engine.resume();
    assert!(!engine.is_suspended());
    engine.reset();
    let text = stream_n(&engine, 8);
    println!("after resume: {text:?}");
    assert!(!text.trim().is_empty(), "generation after resume produced nothing");
}

/// Current and lifetime-max physical footprint of this process in bytes
/// (`proc_pid_rusage` RUSAGE_INFO_V4: the same `phys_footprint` that
/// TASK_VM_INFO reports and that jetsam enforces on iOS).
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

fn measure_peak(path: &str) {
    const MB: f64 = 1024.0 * 1024.0;
    let file_bytes = std::fs::metadata(path).unwrap().len();
    let (base, _) = phys_footprint();
    let engine = engine_for(path);
    let (after_load, _) = phys_footprint();
    let out = engine.complete(PROMPT.to_string(), 64, 0.0).expect("generate 64 tokens");
    let stats = engine.last_stats().unwrap();
    let (now, lifetime_max) = phys_footprint();
    let metal = engine.metal_allocated_bytes();
    let file_mb = file_bytes as f64 / MB;
    let estimate = crabinfer_core::estimate_model_memory(path.to_string(), 2048).unwrap_or(0);
    println!(
        "PEAK model={} file_mb={:.0} estimate_mb={:.0} metal_allocated_mb={:.0} phys_footprint_mb={:.0} \
         lifetime_max_phys_footprint_mb={:.0} baseline_mb={:.0} after_load_mb={:.0} \
         ratio={:.2} ratio_max={:.2} ratio_delta={:.2} tokens={} backend={} len={}",
        std::path::Path::new(path).file_name().unwrap().to_string_lossy(),
        file_mb,
        estimate as f64 / MB,
        metal as f64 / MB,
        now as f64 / MB,
        lifetime_max as f64 / MB,
        base as f64 / MB,
        after_load as f64 / MB,
        now as f64 / file_bytes as f64,
        lifetime_max as f64 / file_bytes as f64,
        now.saturating_sub(base) as f64 / file_bytes as f64,
        stats.tokens_generated,
        stats.compute_backend,
        out.len()
    );
    assert!(now > 0, "phys_footprint unavailable");
    // 19-02b: the structural estimate (at ctx 2048) must not undershoot the
    // measured peak by more than 10% (it also covers KV up to 2048).
    let under = (estimate as f64 - lifetime_max as f64) / lifetime_max as f64 * 100.0;
    println!("PEAK estimate_vs_lifetime_max={under:+.1}%");
    assert!(under >= -10.0, "estimate {under:+.1}% below the measured peak");
    engine.unload_model();
}

#[test]
#[ignore = "local-only: needs a GGUF model"]
fn peak_memory_vs_file_size() {
    let _s = serial();
    let Some(path) = model_path() else {
        println!("SKIP: no model");
        return;
    };
    measure_peak(&path);
    // Also the SmolLM2 Q8 model when present (and no explicit override).
    // The second number includes whatever the first model left behind; for
    // clean numbers run once per model via CRABINFER_TEST_MODEL.
    if std::env::var("CRABINFER_TEST_MODEL").is_err() {
        if let Some(p) = default_model("smollm2-360m-q8", "SmolLM2-360M-Instruct-Q8_0.gguf") {
            measure_peak(&p);
        }
    }
}
