//! Local-only Metal checks for the candle pin used by the Metal MoE path (Phase 21):
//! - candle's Metal argsort is right above 1024 elements (routing sorts over T*k slots, and
//!   descending f32 sorts over wide rows), not just under the bitonic kernel's 1024 limit;
//! - `MetalDevice::host_wait_count()` counts readbacks and nothing else, so 21-03 can use it to
//!   show waits per decode step do not scale with layer count.
#![cfg(feature = "metal")]

mod common;

use candle_core::{DType, Device, Result, Tensor, D};

fn lcg(n: usize, mut seed: u64) -> impl Iterator<Item = u64> {
    (0..n).map(move |_| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 33
    })
}

/// Every row of `idx` is a permutation of `0..n`.
fn assert_permutation(idx: &Tensor, ctx: &str) -> Result<()> {
    let n = idx.dim(D::Minus1)?;
    let rows: Vec<Vec<u32>> = idx
        .to_device(&Device::Cpu)?
        .flatten_to(0)?
        .reshape(((), n))?
        .to_vec2()?;
    for (r, row) in rows.iter().enumerate() {
        let mut seen = vec![false; n];
        for &i in row {
            assert!(
                (i as usize) < n && !seen[i as usize],
                "{ctx}: row {r} is not a permutation"
            );
            seen[i as usize] = true;
        }
    }
    Ok(())
}

fn check(dev: &Device, cpu: &Tensor, asc: bool, ctx: &str) -> Result<()> {
    let gpu = cpu.to_device(dev)?;
    let idx = gpu.arg_sort_last_dim(asc)?;
    assert_permutation(&idx, ctx)?;
    let got = gpu
        .gather(&idx, D::Minus1)?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?;
    let (want, _) = cpu.sort_last_dim(asc)?;
    let want = want.to_dtype(DType::F64)?;
    let got = got.flatten_all()?.to_vec1::<f64>()?;
    let want = want.flatten_all()?.to_vec1::<f64>()?;
    assert_eq!(got, want, "{ctx}: Metal sorted values differ from CPU");
    let (vals, _) = gpu.sort_last_dim(asc)?;
    let vals = vals
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    assert_eq!(vals, want, "{ctx}: sort_last_dim values differ from CPU");
    Ok(())
}

#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_sort_over_1024_matches_cpu() -> Result<()> {
    let Some(dev) = common::metal::require_metal() else {
        return Ok(());
    };
    // Routing-like expert ids: T tokens x k = 8 slots, E = 128 experts, sorted ascending.
    for t in [129usize, 300, 1024] {
        let n = t * 8;
        let ids: Vec<u32> = lcg(n, t as u64).map(|v| (v % 128) as u32).collect();
        let cpu = Tensor::from_vec(ids, n, &Device::Cpu)?;
        check(&dev, &cpu, true, &format!("u32 ids T={t} k=8 (n={n}) asc"))?;
    }
    // Wide f32 rows sorted descending (top-k style), 3 rows.
    for n in [1025usize, 4096] {
        let v: Vec<f32> = lcg(3 * n, n as u64)
            .map(|v| (v % 5000) as f32 / 7.0 - 300.0)
            .collect();
        let cpu = Tensor::from_vec(v, (3, n), &Device::Cpu)?;
        check(&dev, &cpu, false, &format!("f32 [3, {n}] desc"))?;
    }
    Ok(())
}

#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_wait_counter_counts_readbacks() -> Result<()> {
    let Some(dev) = common::metal::require_metal() else {
        return Ok(());
    };
    let Device::Metal(metal) = &dev else {
        unreachable!("require_metal returns a Metal device")
    };
    let x = Tensor::arange(0f32, 2048., &dev)?.reshape((32, 64))?;
    let w0 = metal.host_wait_count();
    // Enqueue-only work: matmul, elementwise, a top-k style sort, an upload.
    let w = (x.t()?.matmul(&x)? * 1e-7)?;
    let mut h = x.clone();
    for _ in 0..48 {
        h = (h.matmul(&w)? + &x)?.tanh()?;
    }
    let _order = h.arg_sort_last_dim(false)?;
    let _ids = Tensor::new(&[1u32, 2, 3], &dev)?;
    assert_eq!(
        metal.host_wait_count(),
        w0,
        "enqueue-only ops must not wait"
    );
    let _v = h.sum_all()?.to_vec0::<f32>()?;
    let w1 = metal.host_wait_count();
    assert!(w1 > w0, "a readback must count a host wait ({w0} -> {w1})");
    Ok(())
}
