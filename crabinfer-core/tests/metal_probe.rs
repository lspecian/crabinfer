//! Metal usability probe for CI runners plus the local-only Metal test example.
#![cfg(feature = "metal")]

mod common;

use candle_core::{DType, Device, Tensor};
use std::sync::mpsc;
use std::time::Duration;

/// Metal vs CPU: matmul + softmax. Returns max abs difference.
fn compare(metal: &Device, n: usize) -> candle_core::Result<f32> {
    let a: Vec<f32> = (0..n * n).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i % 13) as f32 - 6.0) / 12.0).collect();
    let run = |dev: &Device| -> candle_core::Result<Vec<f32>> {
        let ta = Tensor::from_vec(a.clone(), (n, n), dev)?.to_dtype(DType::F32)?;
        let tb = Tensor::from_vec(b.clone(), (n, n), dev)?;
        let y = candle_nn::ops::softmax_last_dim(&ta.matmul(&tb)?)?;
        y.flatten_all()?.to_vec1::<f32>()
    };
    let g = run(metal)?;
    let c = run(&Device::Cpu)?;
    Ok(g.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max))
}

fn probe() -> (bool, String, String, f32) {
    let dev = match Device::new_metal(0) {
        Ok(d) => d,
        Err(_) => return (false, String::new(), "false".into(), f32::NAN),
    };
    let name = dev
        .as_metal_device()
        .map(|m| format!("{:?}", m.device()))
        .unwrap_or_default();
    match compare(&dev, 64) {
        Ok(d) => (true, name, (d < 1e-3).to_string(), d),
        Err(_) => (true, name, "false".into(), f32::NAN),
    }
}

#[test]
fn metal_probe() {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let r = std::panic::catch_unwind(probe)
            .unwrap_or((false, String::new(), "false".into(), f32::NAN));
        let _ = tx.send(r);
    });
    let (usable, name, ok, diff) = rx
        .recv_timeout(Duration::from_secs(60))
        .unwrap_or((false, String::new(), "timeout".into(), f32::NAN));
    let name = name.lines().next().unwrap_or("").replace('"', "'");
    let line = format!("METAL_PROBE usable={usable} device=\"{name}\" compute_ok={ok} max_abs_diff={diff}");
    println!("{line}");
    if let Ok(path) = std::env::var("GITHUB_STEP_SUMMARY") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(path) {
            let _ = writeln!(f, "| Metal probe | usable={usable} | device={name} | compute_ok={ok} |");
        }
    }
}

#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_matmul_softmax_matches_cpu_512() {
    let Some(dev) = common::metal::require_metal() else { return };
    let d = compare(&dev, 512).expect("metal compute");
    assert!(d < 1e-3, "max abs diff {d}");
}
