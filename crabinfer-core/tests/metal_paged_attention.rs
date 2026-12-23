//! Local-only Metal check for the custom paged-attention kernels in
//! `serving/kernels/metal_dispatch.rs` (reshape_and_cache, copy_blocks,
//! paged attention V1 and the two-pass V2): Metal output must match the CPU
//! backend. Guards the candle encoder-API port (CommandsGuard plus declared
//! input/output buffers for candle's hazard tracking).
#![cfg(feature = "metal")]

mod common;

use candle_core::{DType, Device, Result, Tensor};
use crabinfer_core::serving::kernels::{
    CpuBackend, KernelBackend, MetalBackend, PagedAttentionConfig, BLOCK_SIZE,
};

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
    (num_heads, num_kv_heads): (usize, usize),
    context_lens: &[usize],
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let num_seqs = context_lens.len();
    let max_ctx = *context_lens.iter().max().unwrap();
    let blocks_per_seq = max_ctx.div_ceil(BLOCK_SIZE);
    // One spare block per sequence as a copy_blocks destination.
    let num_blocks = num_seqs * blocks_per_seq + 1;
    let (kcs, vcs) =
        backend.allocate_kv_caches(1, num_blocks, num_kv_heads, HEAD_SIZE, dtype, dev)?;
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
    let kv_shape = (num_tokens, num_kv_heads, HEAD_SIZE);
    let n = num_tokens * num_kv_heads * HEAD_SIZE;
    let key = Tensor::from_vec(det(n, 1), kv_shape, &Device::Cpu)?.to_dtype(dtype)?.to_device(dev)?;
    let value = Tensor::from_vec(det(n, 2), kv_shape, &Device::Cpu)?.to_dtype(dtype)?.to_device(dev)?;
    let slot_mapping = Tensor::new(slots.as_slice(), &Device::Cpu)?.to_device(dev)?;
    backend.reshape_and_cache(&key, &value, kc, vc, &slot_mapping)?;

    // Copy sequence 0's first block into the spare block, then point
    // sequence 0's first table entry at the copy (same contents).
    let spare = (num_blocks - 1) as i32;
    let mapping = Tensor::new(&[0i32, spare], &Device::Cpu)?.to_device(dev)?;
    let numel_per_block = num_kv_heads * HEAD_SIZE * BLOCK_SIZE;
    backend.copy_blocks(kc, vc, &mapping, numel_per_block)?;
    block_table[0] = spare;

    let q_shape = (num_seqs, num_heads, HEAD_SIZE);
    let query = Tensor::from_vec(det(num_seqs * num_heads * HEAD_SIZE, 3), q_shape, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(dev)?;
    let output = Tensor::zeros(q_shape, dtype, dev)?;
    let bt = Tensor::from_vec(block_table, (num_seqs, blocks_per_seq), &Device::Cpu)?.to_device(dev)?;
    let cl: Vec<i32> = context_lens.iter().map(|&l| l as i32).collect();
    let cl = Tensor::new(cl.as_slice(), &Device::Cpu)?.to_device(dev)?;
    let config = PagedAttentionConfig {
        head_size: HEAD_SIZE,
        num_kv_heads: num_kv_heads,
        scale: 1.0 / (HEAD_SIZE as f32).sqrt(),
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
    // V2 with several sequences or heads is not covered: the reduce kernel's
    // indexing ignores num_heads (pre-existing bug, wrong on the old candle pin
    // too; see docs/validation/candle-rebase-v1.2.md).
    let cases: [((usize, usize), &[usize]); 2] = [((4, 2), &[37, 21]), ((1, 1), &[1300])];
    for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::F16, 2e-2)] {
        for (heads, lens) in cases {
            let (o_cpu, k_cpu, v_cpu) = run(&CpuBackend::new(), &Device::Cpu, dtype, heads, lens)?;
            // Repeat on Metal: results must match CPU and be identical run to run.
            let mut first: Option<Vec<f32>> = None;
            for _ in 0..3 {
                let (o_gpu, k_gpu, v_gpu) = run(&MetalBackend::new(), &metal, dtype, heads, lens)?;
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
