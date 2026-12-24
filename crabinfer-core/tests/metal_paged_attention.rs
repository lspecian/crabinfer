//! Local-only Metal check for the custom paged-attention kernels in
//! `serving/kernels/metal_dispatch.rs` (reshape_and_cache, copy_blocks,
//! paged attention V1 and the two-pass V2): Metal output must match the CPU
//! backend. Guards the candle encoder-API port (CommandsGuard plus declared
//! input/output buffers for candle's hazard tracking), head sizes 16/64/128/256,
//! and V2 (context > 512) with several sequences, heads and GQA ratio 8.
#![cfg(feature = "metal")]

mod common;

use candle_core::{DType, Device, Result, Tensor};
use crabinfer_core::serving::kernels::{
    CpuBackend, KernelBackend, MetalBackend, PagedAttentionConfig, BLOCK_SIZE,
};

/// Head size of the original 18-04 regression case.
const HEAD_SIZE: usize = 64;

fn det(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((((i * 7919 + seed * 104729) % 1009) as f32) / 1009.0 - 0.5) * 2.0)
        .collect()
}

/// Runs reshape_and_cache -> copy_blocks -> paged_attention on one backend.
/// Returns (attention output, key cache, value cache) as flat f32.
fn run(
    backend: &dyn KernelBackend,
    dev: &Device,
    dtype: DType,
    head_size: usize,
    (num_heads, num_kv_heads): (usize, usize),
    context_lens: &[usize],
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let num_seqs = context_lens.len();
    let max_ctx = *context_lens.iter().max().unwrap();
    let blocks_per_seq = max_ctx.div_ceil(BLOCK_SIZE);
    // One spare block per sequence as a copy_blocks destination.
    let num_blocks = num_seqs * blocks_per_seq + 1;
    let (kcs, vcs) =
        backend.allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, dev)?;
    let (kc, vc) = (&kcs[0], &vcs[0]);

    // Sequence s owns blocks [s * blocks_per_seq, (s + 1) * blocks_per_seq).
    let mut slots = Vec::new();
    let mut block_table = Vec::new();
    for (s, &len) in context_lens.iter().enumerate() {
        for t in 0..len {
            slots.push((s * blocks_per_seq * BLOCK_SIZE + t) as i32);
        }
        for b in 0..blocks_per_seq {
            block_table.push((s * blocks_per_seq + b) as i32);
        }
    }
    let num_tokens = slots.len();
    let kv_shape = (num_tokens, num_kv_heads, head_size);
    let n = num_tokens * num_kv_heads * head_size;
    let key = Tensor::from_vec(det(n, 1), kv_shape, &Device::Cpu)?.to_dtype(dtype)?.to_device(dev)?;
    let value = Tensor::from_vec(det(n, 2), kv_shape, &Device::Cpu)?.to_dtype(dtype)?.to_device(dev)?;
    let slot_mapping = Tensor::new(slots.as_slice(), &Device::Cpu)?.to_device(dev)?;
    backend.reshape_and_cache(&key, &value, kc, vc, &slot_mapping)?;

    // Copy sequence 0's first block into the spare block, then point
    // sequence 0's first table entry at the copy (same contents).
    let spare = (num_blocks - 1) as i32;
    let mapping = Tensor::new(&[0i32, spare], &Device::Cpu)?.to_device(dev)?;
    let numel_per_block = num_kv_heads * head_size * BLOCK_SIZE;
    backend.copy_blocks(kc, vc, &mapping, numel_per_block)?;
    block_table[0] = spare;

    let q_shape = (num_seqs, num_heads, head_size);
    let query = Tensor::from_vec(det(num_seqs * num_heads * head_size, 3), q_shape, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(dev)?;
    let output = Tensor::zeros(q_shape, dtype, dev)?;
    let bt = Tensor::from_vec(block_table, (num_seqs, blocks_per_seq), &Device::Cpu)?.to_device(dev)?;
    let cl: Vec<i32> = context_lens.iter().map(|&l| l as i32).collect();
    let cl = Tensor::new(cl.as_slice(), &Device::Cpu)?.to_device(dev)?;
    let config = PagedAttentionConfig {
        head_size: head_size,
        num_kv_heads: num_kv_heads,
        scale: 1.0 / (head_size as f32).sqrt(),
        max_context_len: max_ctx,
    };
    backend.paged_attention(&output, &query, kc, vc, &bt, &cl, &config)?;

    let flat = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_dtype(DType::F32)?.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()
    };
    Ok((flat(&output)?, flat(kc)?, flat(vc)?))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_paged_attention_matches_cpu() -> Result<()> {
    let Some(metal) = common::metal::require_metal() else {
        return Ok(());
    };
    // (heads, kv_heads, context lens):
    // - 4/2 heads, [37, 21]: one partition -> V1 (GQA, two sequences).
    // - 1/1 head, [1300]: 3 partitions -> V2 pass 1 + reduce (two dispatches).
    // Multi-sequence / multi-head V2 is covered by
    // metal_paged_attention_matches_cpu_heads below (fixed in 20-01).
    let cases: [((usize, usize), &[usize]); 2] = [((4, 2), &[37, 21]), ((1, 1), &[1300])];
    for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::F16, 2e-2)] {
        for (heads, lens) in cases {
            let (o_cpu, k_cpu, v_cpu) =
                run(&CpuBackend::new(), &Device::Cpu, dtype, HEAD_SIZE, heads, lens)?;
            // Repeat on Metal: results must match CPU and be identical run to run.
            let mut first: Option<Vec<f32>> = None;
            for _ in 0..3 {
                let (o_gpu, k_gpu, v_gpu) =
                    run(&MetalBackend::new(), &metal, dtype, HEAD_SIZE, heads, lens)?;
                assert_eq!(max_diff(&k_cpu, &k_gpu), 0.0, "{dtype:?} {lens:?}: key cache differs");
                assert_eq!(max_diff(&v_cpu, &v_gpu), 0.0, "{dtype:?} {lens:?}: value cache differs");
                let d = max_diff(&o_cpu, &o_gpu);
                assert!(d < tol, "{dtype:?} {lens:?}: attention max |diff| {d} >= {tol}");
                match &first {
                    None => first = Some(o_gpu),
                    Some(f) => assert_eq!(f, &o_gpu, "{dtype:?} {lens:?}: Metal output not deterministic"),
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_paged_attention_matches_cpu_heads() -> Result<()> {
    let Some(metal) = common::metal::require_metal() else {
        return Ok(());
    };
    // ((q heads, kv heads), context lens, what it exercises)
    let cases: [((usize, usize), &[usize], &str); 4] = [
        ((4, 2), &[37, 200], "V1, 2 seqs"),
        ((4, 2), &[1100], "V2, 1 seq, multi-head"),
        ((4, 2), &[600, 1100, 513], "V2, 3 seqs, multi-head"),
        ((16, 2), &[700, 64], "V2, GQA 8"),
    ];
    // Head 16: the tiny_llama / tiny_mimo test fixtures (22-03 runs them on Metal).
    for head_size in [16usize, 64, 128, 256] {
        for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::F16, 2e-2)] {
            for (heads, lens, what) in cases {
                let tag = format!("hs{head_size} {dtype:?} {heads:?} {lens:?} ({what})");
                let (o_cpu, k_cpu, v_cpu) =
                    run(&CpuBackend::new(), &Device::Cpu, dtype, head_size, heads, lens)?;
                let mut first: Option<Vec<f32>> = None;
                for _ in 0..3 {
                    let (o_gpu, k_gpu, v_gpu) =
                        run(&MetalBackend::new(), &metal, dtype, head_size, heads, lens)?;
                    assert_eq!(max_diff(&k_cpu, &k_gpu), 0.0, "{tag}: key cache differs");
                    assert_eq!(max_diff(&v_cpu, &v_gpu), 0.0, "{tag}: value cache differs");
                    let d = max_diff(&o_cpu, &o_gpu);
                    if first.is_none() {
                        println!("{tag}: max |diff| vs CPU {d:e}");
                    }
                    assert!(d < tol, "{tag}: attention max |diff| {d} >= {tol}");
                    match &first {
                        None => first = Some(o_gpu),
                        Some(f) => assert_eq!(f, &o_gpu, "{tag}: Metal output not deterministic"),
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_paged_attention_v1_threadgroup_guard() -> Result<()> {
    let Some(metal) = common::metal::require_metal() else {
        return Ok(());
    };
    // num_seqs * num_heads > 512 prefers V1 even past one partition. At 3000
    // tokens V1's logits buffer (12 KB) fits; at 9000 (36 KB) it exceeds the
    // 32 KiB threadgroup limit, so the dispatch must pick V2 instead.
    for lens in [&[3000usize][..], &[9000]] {
        let heads = (520, 4);
        let tag = format!("{heads:?} {lens:?}");
        let (o_cpu, _, _) = run(&CpuBackend::new(), &Device::Cpu, DType::F32, HEAD_SIZE, heads, lens)?;
        let (o_gpu, _, _) = run(&MetalBackend::new(), &metal, DType::F32, HEAD_SIZE, heads, lens)?;
        let d = max_diff(&o_cpu, &o_gpu);
        println!("{tag}: max |diff| vs CPU {d:e}");
        assert!(d < 1e-4, "{tag}: attention max |diff| {d} >= 1e-4");
    }
    Ok(())
}

/// Stress for the V2 reduce (20-04 item A). The reduce kernel broadcast the
/// global max logit through `scratch[0]` and then let simdgroup 0 overwrite
/// `scratch[0]` with its partial exp-sum (inside `threadgroup_sum`) with no
/// barrier in between, so a lagging simdgroup could read the partial sum as
/// the max and scale its head dims by exp(max - sum). Seen as an intermittent
/// max |diff| ~0.5 at (520, 4) [9000] on a shared GPU. Every iteration must
/// match CPU and be bit-identical to the first Metal run.
/// `CRABINFER_METAL_STRESS_ITERS` sets the iteration count (default 20).
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_paged_attention_v2_reduce_stress() -> Result<()> {
    let Some(metal) = common::metal::require_metal() else {
        return Ok(());
    };
    let iters: usize = std::env::var("CRABINFER_METAL_STRESS_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    // (head size, (q heads, kv heads), context lens)
    let cases: [(usize, (usize, usize), &[usize]); 2] = [
        (64, (520, 4), &[9000]),     // the deferred-item-3 failure (V2, 18 partitions)
        (128, (4, 2), &[600, 700]),  // two-sequence V2 (metal_engine_long_context_v2 shape)
    ];
    for (head_size, heads, lens) in cases {
        let tag = format!("hs{head_size} {heads:?} {lens:?}");
        let (o_cpu, _, _) = run(&CpuBackend::new(), &Device::Cpu, DType::F32, head_size, heads, lens)?;
        let mut first: Option<Vec<f32>> = None;
        let mut failures = Vec::new();
        let mut worst = 0f32;
        for i in 0..iters {
            let (o_gpu, _, _) = run(&MetalBackend::new(), &metal, DType::F32, head_size, heads, lens)?;
            let d = max_diff(&o_cpu, &o_gpu);
            worst = worst.max(d);
            let same = first.as_ref().map_or(true, |f| f == &o_gpu);
            if d >= 1e-4 || !same {
                failures.push((i, d, same));
            }
            if first.is_none() {
                first = Some(o_gpu);
            }
        }
        println!("{tag}: {iters} iterations, {} failures, worst max |diff| {worst:e}", failures.len());
        assert!(failures.is_empty(), "{tag}: failures (iteration, max |diff|, identical to run 0): {failures:?}");
    }
    Ok(())
}
