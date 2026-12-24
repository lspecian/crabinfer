//! Local-only Metal check for the native `gather_kv` kernel
//! (`serving/kernels/gather_kv.metal`): Metal must return exactly the K/V the
//! CPU backend gathers from the same paged cache (gather is a copy).
#![cfg(feature = "metal")]

mod common;

use candle_core::{DType, Device, Result, Tensor};
use crabinfer_core::serving::kernels::{CpuBackend, KernelBackend, MetalBackend, BLOCK_SIZE};

const NUM_KV_HEADS: usize = 2;

fn det(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((((i * 7919 + seed * 104729) % 1009) as f32) / 1009.0 - 0.5) * 2.0)
        .collect()
}

/// Physical block for logical block `i` of the whole batch: a fixed
/// permutation of `0..num_blocks`, so the table is not the identity.
fn shuffled(num_blocks: usize) -> Vec<usize> {
    // 7 is coprime with every num_blocks used here (checked below).
    let p: Vec<usize> = (0..num_blocks).map(|i| (i * 7 + 3) % num_blocks).collect();
    let mut seen = p.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), num_blocks, "not a permutation");
    p
}

/// Fills a cache through `reshape_and_cache` on `backend`, then gathers.
/// Returns gathered (K, V) as host tensors.
fn run(
    backend: &dyn KernelBackend,
    dev: &Device,
    cache_dtype: DType,
    out_dtype: DType,
    head_size: usize,
    ctx_lens: &[usize],
) -> Result<(Tensor, Tensor)> {
    let num_seqs = ctx_lens.len();
    let blocks_per_seq = ctx_lens.iter().max().unwrap().div_ceil(BLOCK_SIZE).max(1);
    // A few unused blocks so the permutation also scatters into the tail.
    let mut num_blocks = num_seqs * blocks_per_seq + 3;
    if num_blocks % 7 == 0 {
        num_blocks += 1;
    }
    let perm = shuffled(num_blocks);
    let (kcs, vcs) =
        backend.allocate_kv_caches(1, num_blocks, NUM_KV_HEADS, head_size, cache_dtype, dev)?;
    let (kc, vc) = (&kcs[0], &vcs[0]);

    let mut slots = Vec::new();
    let mut block_table = Vec::new();
    for (s, &len) in ctx_lens.iter().enumerate() {
        for b in 0..blocks_per_seq {
            block_table.push(perm[s * blocks_per_seq + b] as i32);
        }
        for t in 0..len {
            let blk = perm[s * blocks_per_seq + t / BLOCK_SIZE];
            slots.push((blk * BLOCK_SIZE + t % BLOCK_SIZE) as i32);
        }
    }
    let num_tokens = slots.len();
    // Uploads are dropped while the queued reshape_and_cache still reads
    // them, then same-size uploads follow (the bt / token map below): the
    // candle fork must not refill those pooled buffers while work is pending
    // (fixed in lspecian/candle d6bfeb0b; 20-01 saw zeros here before).
    let mut _keep = Vec::new();
    if num_tokens > 0 {
        let shape = (num_tokens, NUM_KV_HEADS, head_size);
        let n = num_tokens * NUM_KV_HEADS * head_size;
        let key = Tensor::from_vec(det(n, 1), shape, &Device::Cpu)?
            .to_dtype(cache_dtype)?
            .to_device(dev)?;
        let value = Tensor::from_vec(det(n, 2), shape, &Device::Cpu)?
            .to_dtype(cache_dtype)?
            .to_device(dev)?;
        let slot_mapping = Tensor::new(slots.as_slice(), &Device::Cpu)?.to_device(dev)?;
        backend.reshape_and_cache(&key, &value, kc, vc, &slot_mapping)?;
        drop((key, value, slot_mapping));
    }

    let bt = Tensor::from_vec(block_table, (num_seqs, blocks_per_seq), &Device::Cpu)?.to_device(dev)?;
    let (k, v) =
        backend.gather_kv(kc, vc, &bt, ctx_lens, NUM_KV_HEADS, head_size, BLOCK_SIZE, out_dtype)?;
    // Same-size uploads before the readback (the gather has not run yet):
    // must not clobber gather_kv's own token map upload.
    let total: usize = ctx_lens.iter().sum();
    for len in [total, 2 * total] {
        if len > 0 {
            _keep.push(Tensor::from_vec(vec![-1i32; len], len, dev)?);
        }
    }
    Ok((k.to_device(&Device::Cpu)?, v.to_device(&Device::Cpu)?))
}

fn host_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_gather_kv_matches_cpu() -> Result<()> {
    let Some(metal) = common::metal::require_metal() else {
        return Ok(());
    };
    let cpu = CpuBackend::new();
    let gpu = MetalBackend::new();
    for head_size in [64usize, 128, 256] {
        for cache_dtype in [DType::F32, DType::F16] {
            for out_dtype in [cache_dtype, DType::F32] {
                for lens in [&[5usize, 40, 0][..], &[17, 300, 1]] {
                    let tag = format!("hs{head_size} cache {cache_dtype:?} -> {out_dtype:?} {lens:?}");
                    let (k_cpu, v_cpu) = run(&cpu, &Device::Cpu, cache_dtype, out_dtype, head_size, lens)?;
                    let (k_gpu, v_gpu) = run(&gpu, &metal, cache_dtype, out_dtype, head_size, lens)?;
                    let total: usize = lens.iter().sum();
                    assert_eq!(k_gpu.dims(), &[total, NUM_KV_HEADS, head_size], "{tag}: K shape");
                    assert_eq!(v_gpu.dims(), &[total, NUM_KV_HEADS, head_size], "{tag}: V shape");
                    assert_eq!(k_gpu.dtype(), out_dtype, "{tag}: K dtype");
                    assert_eq!(v_gpu.dtype(), out_dtype, "{tag}: V dtype");
                    // Bit-exact: a gather is a copy (and F16 -> F32 is exact).
                    assert_eq!(host_f32(&k_cpu)?, host_f32(&k_gpu)?, "{tag}: K differs");
                    assert_eq!(host_f32(&v_cpu)?, host_f32(&v_gpu)?, "{tag}: V differs");
                    // The gathered values are the written ones, not zeros.
                    if total > 0 {
                        assert!(host_f32(&k_gpu)?.iter().any(|&x| x != 0.0), "{tag}: K all zero");
                    }
                }
            }
        }
    }

    // total == 0: empty tensors, no dispatch.
    for cache_dtype in [DType::F32, DType::F16] {
        let (k, v) = run(&gpu, &metal, cache_dtype, cache_dtype, 64, &[0, 0])?;
        assert_eq!(k.dims(), &[0, NUM_KV_HEADS, 64]);
        assert_eq!(v.dims(), &[0, NUM_KV_HEADS, 64]);
    }
    Ok(())
}
