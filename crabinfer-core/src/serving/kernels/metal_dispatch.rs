//! Metal kernel dispatch implementation.
//!
//! Compiles the paged attention, reshape_and_cache, copy_blocks and gather_kv Metal
//! shaders at first use, caches pipelines, and provides Rust dispatch functions.

use candle_core::{DType, Device, Result, Tensor};
use candle_metal_kernels::metal::ComputeCommandEncoder;
use objc2_metal::{MTLDevice, MTLSize};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use super::{HeadSize, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE};

// ─── Metal source (embedded at compile time) ─────────────────────────────

const PAGED_ATTENTION_SOURCE: &str = include_str!("paged_attention.metal");
const RESHAPE_AND_CACHE_SOURCE: &str = include_str!("reshape_and_cache.metal");
const COPY_BLOCKS_SOURCE: &str = include_str!("copy_blocks.metal");
const GATHER_KV_SOURCE: &str = include_str!("gather_kv.metal");

// ─── Pipeline cache ──────────────────────────────────────────────────────

/// Thread-safe cache of compiled Metal compute pipelines.
pub struct PagedAttentionKernels {
    pipelines: RwLock<HashMap<String, candle_metal_kernels::metal::ComputePipeline>>,
}

impl PagedAttentionKernels {
    fn new() -> Self {
        Self {
            pipelines: RwLock::new(HashMap::new()),
        }
    }

    /// Get or compile a pipeline for the given kernel name.
    fn get_pipeline(
        &self,
        device: &candle_metal_kernels::metal::Device,
        source: &str,
        kernel_name: &str,
    ) -> Result<candle_metal_kernels::metal::ComputePipeline> {
        // Fast path: check read lock
        {
            let cache = self.pipelines.read().map_err(|e| {
                candle_core::Error::Msg(format!("pipeline cache lock poisoned: {e}"))
            })?;
            if let Some(pipeline) = cache.get(kernel_name) {
                return Ok(pipeline.clone());
            }
        }

        // Slow path: compile and insert
        let library = device.new_library_with_source(source, None).map_err(|e| {
            candle_core::Error::Msg(format!("Metal shader compilation failed: {e}"))
        })?;
        let function = library.get_function(kernel_name, None).map_err(|e| {
            candle_core::Error::Msg(format!(
                "Metal function '{kernel_name}' not found: {e}"
            ))
        })?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Metal pipeline creation failed for '{kernel_name}': {e}"
                ))
            })?;

        let mut cache = self.pipelines.write().map_err(|e| {
            candle_core::Error::Msg(format!("pipeline cache lock poisoned: {e}"))
        })?;
        cache.insert(kernel_name.to_string(), pipeline.clone());
        Ok(pipeline)
    }
}

/// Global pipeline cache (initialized once per process).
static KERNELS: OnceLock<PagedAttentionKernels> = OnceLock::new();

fn kernels() -> &'static PagedAttentionKernels {
    KERNELS.get_or_init(PagedAttentionKernels::new)
}

// ─── Helper: extract Metal device and storage ────────────────────────────

fn get_metal_device(tensor: &Tensor) -> Result<candle_core::MetalDevice> {
    match tensor.device() {
        Device::Metal(dev) => Ok(dev.clone()),
        _ => candle_core::bail!("expected Metal tensor"),
    }
}


// ─── Reshape and cache ───────────────────────────────────────────────────

/// Write K/V tokens into the paged KV cache.
///
/// # Arguments
/// - `key`: [num_tokens, num_kv_heads, head_size] — key projections
/// - `value`: [num_tokens, num_kv_heads, head_size] — value projections
/// - `key_cache`: [num_blocks, num_kv_heads, head_size/x, block_size, x] — paged key cache
/// - `value_cache`: [num_blocks, num_kv_heads, head_size, block_size] — paged value cache
/// - `slot_mapping`: [num_tokens] i32 — maps each token to a physical cache slot
pub fn reshape_and_cache(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    let device = get_metal_device(key)?;
    let dtype = key.dtype();

    let kernel_name = match dtype {
        DType::F32 => "reshape_and_cache_float",
        DType::F16 => "reshape_and_cache_half",
        d => candle_core::bail!("reshape_and_cache: unsupported dtype {d:?}"),
    };

    let dims = key.dims();
    let num_tokens = dims[0];
    let num_heads = dims[1];
    let head_size = dims[2];
    let block_size = BLOCK_SIZE as i32;
    let x = (16 / dtype.size_in_bytes()) as i32;

    let key_stride = (num_heads * head_size) as i32;
    let value_stride = (num_heads * head_size) as i32;

    let pipeline = kernels().get_pipeline(
        device.metal_device(),
        RESHAPE_AND_CACHE_SOURCE,
        kernel_name,
    )?;

    // `command_encoder()` returns a CommandsGuard holding the Commands mutex;
    // keep it alive until the dispatch is encoded.
    let guard = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    // Bind buffers — we need to access raw buffers within storage guard scope
    {
        let (k_store, k_layout) = key.storage_and_layout();
        let (v_store, v_layout) = value.storage_and_layout();
        let (kc_store, kc_layout) = key_cache.storage_and_layout();
        let (vc_store, vc_layout) = value_cache.storage_and_layout();
        let (sm_store, sm_layout) = slot_mapping.storage_and_layout();

        let k_buf = match &*k_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let v_buf = match &*v_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let kc_buf = match &*kc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let vc_buf = match &*vc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let sm_buf = match &*sm_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };

        let k_off = k_layout.start_offset() * dtype.size_in_bytes();
        let v_off = v_layout.start_offset() * dtype.size_in_bytes();
        let kc_off = kc_layout.start_offset() * dtype.size_in_bytes();
        let vc_off = vc_layout.start_offset() * dtype.size_in_bytes();
        let sm_off = sm_layout.start_offset() * slot_mapping.dtype().size_in_bytes();

        encoder.set_input_buffer(0, Some(k_buf), k_off);
        encoder.set_input_buffer(1, Some(v_buf), v_off);
        encoder.set_output_buffer(2, Some(kc_buf), kc_off);
        encoder.set_output_buffer(3, Some(vc_buf), vc_off);
        encoder.set_input_buffer(4, Some(sm_buf), sm_off);

        // Inline scalars
        set_bytes(encoder, 5, &key_stride);
        set_bytes(encoder, 6, &value_stride);
        set_bytes(encoder, 7, &(num_heads as i32));
        set_bytes(encoder, 8, &(head_size as i32));
        set_bytes(encoder, 9, &block_size);
        set_bytes(encoder, 10, &x);
    }

    let threads_per_tg = (num_heads * head_size).min(512);
    encoder.dispatch_thread_groups(
        MTLSize { width: num_tokens, height: 1, depth: 1 },
        MTLSize { width: threads_per_tg, height: 1, depth: 1 },
    );

    Ok(())
}

// ─── Copy blocks ─────────────────────────────────────────────────────────

/// Copy KV cache blocks for prefix sharing.
///
/// # Arguments
/// - `key_cache`: the full key cache tensor (mutated in place)
/// - `value_cache`: the full value cache tensor (mutated in place)
/// - `block_mapping`: flat i32 tensor of [src, dst] pairs
/// - `numel_per_block`: number of elements per block
pub fn copy_blocks(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_mapping: &Tensor,
    numel_per_block: usize,
) -> Result<()> {
    let device = get_metal_device(key_cache)?;
    let dtype = key_cache.dtype();

    let kernel_name = match dtype {
        DType::F32 => "copy_blocks_float",
        DType::F16 => "copy_blocks_half",
        d => candle_core::bail!("copy_blocks: unsupported dtype {d:?}"),
    };

    let num_pairs = block_mapping.dims()[0] / 2;
    if num_pairs == 0 {
        return Ok(());
    }

    let pipeline = kernels().get_pipeline(
        device.metal_device(),
        COPY_BLOCKS_SOURCE,
        kernel_name,
    )?;

    // `command_encoder()` returns a CommandsGuard holding the Commands mutex;
    // keep it alive until the dispatch is encoded.
    let guard = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    {
        let (kc_store, kc_layout) = key_cache.storage_and_layout();
        let (vc_store, vc_layout) = value_cache.storage_and_layout();
        let (bm_store, bm_layout) = block_mapping.storage_and_layout();

        let kc_buf = match &*kc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let vc_buf = match &*vc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let bm_buf = match &*bm_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };

        let kc_off = kc_layout.start_offset() * dtype.size_in_bytes();
        let vc_off = vc_layout.start_offset() * dtype.size_in_bytes();
        let bm_off = bm_layout.start_offset() * block_mapping.dtype().size_in_bytes();

        encoder.set_output_buffer(0, Some(kc_buf), kc_off);
        encoder.set_output_buffer(1, Some(vc_buf), vc_off);
        encoder.set_input_buffer(2, Some(bm_buf), bm_off);
        set_bytes(encoder, 3, &(numel_per_block as i32));
    }

    let threads_per_tg = numel_per_block.min(1024);
    encoder.dispatch_thread_groups(
        MTLSize { width: num_pairs, height: 1, depth: 1 },
        MTLSize { width: threads_per_tg, height: 1, depth: 1 },
    );

    Ok(())
}

// ─── Gather KV ───────────────────────────────────────────────────────────

/// Gather each sequence's cached context into contiguous `(K, V)` tensors,
/// each `[sum(ctx_lens), num_kv_heads, head_size]` in `out_dtype`.
///
/// Same contract as `KernelBackend::gather_kv`. Only `tok_seq` / `tok_pos`
/// are built on the host and uploaded; the block table is read on the GPU
/// (no device sync / host readback).
#[allow(clippy::too_many_arguments)]
pub fn gather_kv(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table: &Tensor,
    ctx_lens: &[usize],
    num_kv_heads: usize,
    head_size: usize,
    block_size: usize,
    out_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let cache_dtype = key_cache.dtype();
    if cache_dtype == DType::U8 {
        candle_core::bail!("quantized cache passed to float kernel (metal); use the *_quant methods")
    }
    let kernel_name = match cache_dtype {
        DType::F32 => "gather_kv_float",
        DType::F16 => "gather_kv_half",
        d => candle_core::bail!("gather_kv: unsupported cache dtype {d:?} on Metal (F32/F16 only)"),
    };
    if value_cache.dtype() != cache_dtype {
        candle_core::bail!(
            "gather_kv: key/value cache dtypes differ ({cache_dtype:?} vs {:?})",
            value_cache.dtype()
        );
    }
    if !key_cache.is_contiguous() || !value_cache.is_contiguous() {
        candle_core::bail!("gather_kv: caches must be contiguous");
    }
    let device = get_metal_device(key_cache)?;
    let dev = key_cache.device();
    if !block_table.device().same_device(dev) || !value_cache.device().same_device(dev) {
        candle_core::bail!("gather_kv: caches and block table must be on the same Metal device");
    }
    let total: usize = ctx_lens.iter().sum();
    let k_out = Tensor::zeros((total, num_kv_heads, head_size), cache_dtype, dev)?;
    let v_out = Tensor::zeros((total, num_kv_heads, head_size), cache_dtype, dev)?;
    let n = num_kv_heads * head_size;
    if total == 0 || n == 0 {
        return Ok((k_out.to_dtype(out_dtype)?, v_out.to_dtype(out_dtype)?));
    }

    // Host-side token -> (seq, pos) map: tok_seq in [0, total), tok_pos in
    // [total, 2 * total) of one small upload, no device sync. Dropping the
    // tensor before this dispatch runs is safe: the candle fork (d6bfeb0b)
    // only refills a pooled upload buffer when no GPU work is pending.
    let mut tok_map = Vec::with_capacity(2 * total);
    for (s, &len) in ctx_lens.iter().enumerate() {
        tok_map.extend(std::iter::repeat(s as i32).take(len));
    }
    for &len in ctx_lens {
        tok_map.extend(0..len as i32);
    }
    let tok_map = Tensor::from_vec(tok_map, 2 * total, dev)?;
    // Stays on the device: never read the block table back to the host.
    let block_table = if block_table.dtype() == DType::I32 {
        block_table.contiguous()?
    } else {
        block_table.to_dtype(DType::I32)?.contiguous()?
    };
    let bt_stride = if block_table.rank() == 2 {
        block_table.dims()[1]
    } else {
        block_table.elem_count()
    };
    let x = 16 / cache_dtype.size_in_bytes();

    let pipeline = kernels().get_pipeline(device.metal_device(), GATHER_KV_SOURCE, kernel_name)?;
    let threads_per_tg = n.min(256).min(pipeline.max_total_threads_per_threadgroup());

    // `command_encoder()` returns a CommandsGuard holding the Commands mutex;
    // keep it alive until the dispatch is encoded.
    let guard = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    {
        let (ko_store, ko_layout) = k_out.storage_and_layout();
        let (vo_store, vo_layout) = v_out.storage_and_layout();
        let (kc_store, kc_layout) = key_cache.storage_and_layout();
        let (vc_store, vc_layout) = value_cache.storage_and_layout();
        let (bt_store, bt_layout) = block_table.storage_and_layout();
        let (tok_store, _) = tok_map.storage_and_layout();

        let ko_buf = match &*ko_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let vo_buf = match &*vo_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let kc_buf = match &*kc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let vc_buf = match &*vc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let bt_buf = match &*bt_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let tok_buf = match &*tok_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };

        let es = cache_dtype.size_in_bytes();
        encoder.set_output_buffer(0, Some(ko_buf), ko_layout.start_offset() * es);
        encoder.set_output_buffer(1, Some(vo_buf), vo_layout.start_offset() * es);
        encoder.set_input_buffer(2, Some(kc_buf), kc_layout.start_offset() * es);
        encoder.set_input_buffer(3, Some(vc_buf), vc_layout.start_offset() * es);
        encoder.set_input_buffer(4, Some(bt_buf), bt_layout.start_offset() * 4);
        encoder.set_input_buffer(5, Some(tok_buf), 0);
        encoder.set_input_buffer(6, Some(tok_buf), total * 4);
        set_bytes(encoder, 7, &(bt_stride as i32));
        set_bytes(encoder, 8, &(num_kv_heads as i32));
        set_bytes(encoder, 9, &(head_size as i32));
        set_bytes(encoder, 10, &(block_size as i32));
        set_bytes(encoder, 11, &(x as i32));
    }
    encoder.dispatch_thread_groups(
        MTLSize { width: total, height: 1, depth: 1 },
        MTLSize { width: threads_per_tg, height: 1, depth: 1 },
    );
    drop(guard);

    Ok((k_out.to_dtype(out_dtype)?, v_out.to_dtype(out_dtype)?))
}

// ─── Paged attention ─────────────────────────────────────────────────────

/// Configuration for a paged attention dispatch.
pub struct PagedAttentionConfig {
    pub head_size: HeadSize,
    pub num_kv_heads: usize,
    pub scale: f32,
    pub max_context_len: usize,
}

/// Run paged attention over batched queries and paged KV cache.
///
/// Automatically selects V1 (single partition) or V2 (multi-partition + reduce)
/// based on context length and batch size.
///
/// # Arguments
/// - `output`: [num_seqs, num_heads, head_size] — pre-allocated output tensor
/// - `query`: [num_seqs, num_heads, head_size] — query projections
/// - `key_cache`: paged key cache
/// - `value_cache`: paged value cache
/// - `block_tables`: [num_seqs, max_blocks_per_seq] i32 — block table
/// - `context_lens`: [num_seqs] i32 — context length per sequence
/// - `config`: attention configuration
pub fn paged_attention(
    output: &Tensor,
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    config: &PagedAttentionConfig,
) -> Result<()> {
    let device = get_metal_device(query)?;
    let dtype = query.dtype();
    let head_size = config.head_size.value();

    let q_dims = query.dims();
    let num_seqs = q_dims[0];
    let num_heads = q_dims[1];

    let max_blocks_per_seq = block_tables.dims()[1];

    // V1 vs V2 decision. V1 keeps every logit of the longest context in
    // threadgroup memory, so it is only allowed when that fits the device
    // limit (32 KiB on Apple GPUs: ~8k tokens).
    let max_num_partitions = config.max_context_len.div_ceil(PARTITION_SIZE).max(1);
    let tg_limit = device.metal_device().as_ref().maxThreadgroupMemoryLength();
    let v1_tg_bytes = v1_shared_mem_size(config.max_context_len, head_size) + STATIC_SCRATCH_BYTES;
    let v2_tg_bytes = v2_shared_mem_size(config.max_context_len, head_size) + STATIC_SCRATCH_BYTES;
    let use_v1 = max_num_partitions == 1
        || (num_seqs * num_heads > 512
            && PARTITION_SIZE % BLOCK_SIZE == 0
            && v1_tg_bytes <= tg_limit);
    let tg_bytes = if use_v1 { v1_tg_bytes } else { v2_tg_bytes };
    if tg_bytes > tg_limit {
        candle_core::bail!(
            "paged_attention: {} needs {tg_bytes} bytes of threadgroup memory, device limit is {tg_limit} \
             (max_context_len {}, head_size {head_size})",
            if use_v1 { "V1" } else { "V2" },
            config.max_context_len
        );
    }

    let dtype_str = match dtype {
        DType::F32 => "float",
        DType::F16 => "half",
        d => candle_core::bail!("paged_attention: unsupported dtype {d:?}"),
    };

    if use_v1 {
        dispatch_paged_attention_v1(
            &device, output, query, key_cache, value_cache,
            block_tables, context_lens, config, dtype_str,
            num_seqs, num_heads, head_size, max_blocks_per_seq,
        )
    } else {
        dispatch_paged_attention_v2(
            &device, output, query, key_cache, value_cache,
            block_tables, context_lens, config, dtype_str,
            num_seqs, num_heads, head_size, max_blocks_per_seq,
            max_num_partitions,
        )
    }
}

fn dispatch_paged_attention_v1(
    device: &candle_core::MetalDevice,
    output: &Tensor,
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    config: &PagedAttentionConfig,
    dtype_str: &str,
    num_seqs: usize,
    num_heads: usize,
    head_size: usize,
    max_blocks_per_seq: usize,
) -> Result<()> {
    let dtype = query.dtype();
    let kernel_name = format!(
        "paged_attention_{dtype_str}_hs{head_size}_bs{BLOCK_SIZE}_ps0"
    );

    let pipeline = kernels().get_pipeline(
        device.metal_device(),
        PAGED_ATTENTION_SOURCE,
        &kernel_name,
    )?;

    // `command_encoder()` returns a CommandsGuard holding the Commands mutex;
    // keep it alive until the dispatch is encoded.
    let guard = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    // Compute strides
    // K cache layout: [num_blocks, num_kv_heads, head_size/x, block_size, x]
    // kv_block_stride = stride[0] = num_kv_heads * (head_size/x) * block_size * x
    //                              = num_kv_heads * head_size * block_size
    // kv_head_stride  = stride[1] = (head_size/x) * block_size * x
    //                              = head_size * block_size
    let q_stride = (num_heads * head_size) as i32;
    let kv_block_stride = (config.num_kv_heads * head_size * BLOCK_SIZE) as i32;
    let kv_head_stride = (head_size * BLOCK_SIZE) as i32;

    let shared_mem_size = v1_shared_mem_size(config.max_context_len, head_size);

    {
        let (o_store, o_layout) = output.storage_and_layout();
        let (q_store, q_layout) = query.storage_and_layout();
        let (kc_store, kc_layout) = key_cache.storage_and_layout();
        let (vc_store, vc_layout) = value_cache.storage_and_layout();
        let (bt_store, bt_layout) = block_tables.storage_and_layout();
        let (cl_store, cl_layout) = context_lens.storage_and_layout();

        let o_buf = match &*o_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let q_buf = match &*q_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let kc_buf = match &*kc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let vc_buf = match &*vc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let bt_buf = match &*bt_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let cl_buf = match &*cl_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };

        // buffer(0) = output
        encoder.set_output_buffer(0, Some(o_buf), o_layout.start_offset() * dtype.size_in_bytes());
        // buffer(1) = query
        encoder.set_input_buffer(1, Some(q_buf), q_layout.start_offset() * dtype.size_in_bytes());
        // buffer(2) = key_cache
        encoder.set_input_buffer(2, Some(kc_buf), kc_layout.start_offset() * dtype.size_in_bytes());
        // buffer(3) = value_cache
        encoder.set_input_buffer(3, Some(vc_buf), vc_layout.start_offset() * dtype.size_in_bytes());
        // buffer(4) = block_tables (u32)
        encoder.set_input_buffer(4, Some(bt_buf), bt_layout.start_offset() * block_tables.dtype().size_in_bytes());
        // buffer(5) = context_lens (u32)
        encoder.set_input_buffer(5, Some(cl_buf), cl_layout.start_offset() * context_lens.dtype().size_in_bytes());

        // Inline scalars
        set_bytes(encoder, 6, &(config.num_kv_heads as i32));
        set_bytes(encoder, 7, &config.scale);
        set_bytes(encoder, 8, &(max_blocks_per_seq as i32));
        set_bytes(encoder, 9, &q_stride);
        set_bytes(encoder, 10, &kv_block_stride);
        set_bytes(encoder, 11, &kv_head_stride);

        // V1: exp_sums and max_logits are not used but must be bound
        // Bind dummy (same as output, will be unused due to PARTITION_SIZE=0)
        encoder.set_output_buffer(12, Some(o_buf), 0);
        encoder.set_output_buffer(13, Some(o_buf), 0);
        set_bytes(encoder, 14, &1i32); // max_num_partitions (unused by V1)
    }

    // Threadgroup memory
    encoder.set_threadgroup_memory_length(0, shared_mem_size);

    // Dispatch: (num_heads, num_seqs, 1)
    encoder.dispatch_thread_groups(
        MTLSize { width: num_heads, height: num_seqs, depth: 1 },
        MTLSize { width: NUM_THREADS, height: 1, depth: 1 },
    );

    Ok(())
}

/// Largest `num_seqs` any V2 dispatch has seen in this process (test-only;
/// 20-04 asserts the engine ran V2 with several sequences in one batch).
/// Atomic, not thread-local: the serving engine runs on its own thread.
#[cfg(test)]
pub(crate) static V2_MAX_NUM_SEQS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn dispatch_paged_attention_v2(
    device: &candle_core::MetalDevice,
    output: &Tensor,
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    config: &PagedAttentionConfig,
    dtype_str: &str,
    num_seqs: usize,
    num_heads: usize,
    head_size: usize,
    max_blocks_per_seq: usize,
    max_num_partitions: usize,
) -> Result<()> {
    let dtype = query.dtype();
    #[cfg(test)]
    V2_MAX_NUM_SEQS.fetch_max(num_seqs, std::sync::atomic::Ordering::Relaxed);

    // Allocate temporary buffers for V2
    let exp_sums = Tensor::zeros(
        (num_seqs, num_heads, max_num_partitions),
        DType::F32,
        query.device(),
    )?;
    let max_logits = Tensor::zeros(
        (num_seqs, num_heads, max_num_partitions),
        DType::F32,
        query.device(),
    )?;
    let tmp_output = Tensor::zeros(
        (num_seqs, num_heads, max_num_partitions, head_size),
        dtype,
        query.device(),
    )?;

    // Pass 1: partitioned attention
    let kernel_name = format!(
        "paged_attention_{dtype_str}_hs{head_size}_bs{BLOCK_SIZE}_ps{PARTITION_SIZE}"
    );

    let pipeline = kernels().get_pipeline(
        device.metal_device(),
        PAGED_ATTENTION_SOURCE,
        &kernel_name,
    )?;

    // `command_encoder()` returns a CommandsGuard holding the Commands mutex;
    // keep it alive until the dispatch is encoded.
    let guard = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    let q_stride = (num_heads * head_size) as i32;
    let kv_block_stride = (config.num_kv_heads * head_size * BLOCK_SIZE) as i32;
    let kv_head_stride = (head_size * BLOCK_SIZE) as i32;

    let shared_mem_size = v2_shared_mem_size(config.max_context_len, head_size);

    {
        let (q_store, q_layout) = query.storage_and_layout();
        let (kc_store, kc_layout) = key_cache.storage_and_layout();
        let (vc_store, vc_layout) = value_cache.storage_and_layout();
        let (bt_store, bt_layout) = block_tables.storage_and_layout();
        let (cl_store, cl_layout) = context_lens.storage_and_layout();
        let (to_store, to_layout) = tmp_output.storage_and_layout();
        let (es_store, es_layout) = exp_sums.storage_and_layout();
        let (ml_store, ml_layout) = max_logits.storage_and_layout();

        let q_buf = match &*q_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let kc_buf = match &*kc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let vc_buf = match &*vc_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let bt_buf = match &*bt_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let cl_buf = match &*cl_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let to_buf = match &*to_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let es_buf = match &*es_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let ml_buf = match &*ml_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };

        // V2 pass 1 writes to tmp_output, with exp_sums and max_logits
        encoder.set_output_buffer(0, Some(to_buf), to_layout.start_offset() * dtype.size_in_bytes());
        encoder.set_input_buffer(1, Some(q_buf), q_layout.start_offset() * dtype.size_in_bytes());
        encoder.set_input_buffer(2, Some(kc_buf), kc_layout.start_offset() * dtype.size_in_bytes());
        encoder.set_input_buffer(3, Some(vc_buf), vc_layout.start_offset() * dtype.size_in_bytes());
        encoder.set_input_buffer(4, Some(bt_buf), bt_layout.start_offset() * block_tables.dtype().size_in_bytes());
        encoder.set_input_buffer(5, Some(cl_buf), cl_layout.start_offset() * context_lens.dtype().size_in_bytes());
        set_bytes(encoder, 6, &(config.num_kv_heads as i32));
        set_bytes(encoder, 7, &config.scale);
        set_bytes(encoder, 8, &(max_blocks_per_seq as i32));
        set_bytes(encoder, 9, &q_stride);
        set_bytes(encoder, 10, &kv_block_stride);
        set_bytes(encoder, 11, &kv_head_stride);
        encoder.set_output_buffer(12, Some(es_buf), es_layout.start_offset() * exp_sums.dtype().size_in_bytes());
        encoder.set_output_buffer(13, Some(ml_buf), ml_layout.start_offset() * max_logits.dtype().size_in_bytes());
        // Row stride of tmp_output / exp_sums / max_logits (global, not per sequence).
        set_bytes(encoder, 14, &(max_num_partitions as i32));
    }

    encoder.set_threadgroup_memory_length(0, shared_mem_size);
    encoder.dispatch_thread_groups(
        MTLSize {
            width: num_heads,
            height: num_seqs,
            depth: max_num_partitions,
        },
        MTLSize { width: NUM_THREADS, height: 1, depth: 1 },
    );

    // Release the Commands mutex before taking it again for pass 2
    // (`command_encoder()` would otherwise deadlock). Pass 2 reads the
    // buffers pass 1 declared as outputs, so candle inserts the barrier.
    drop(guard);

    // Pass 2: reduce partitions
    let reduce_name = format!(
        "paged_attention_v2_reduce_{dtype_str}_hs{head_size}"
    );
    let reduce_pipeline = kernels().get_pipeline(
        device.metal_device(),
        PAGED_ATTENTION_SOURCE,
        &reduce_name,
    )?;

    let guard2 = device.command_encoder()?;
    let encoder2: &ComputeCommandEncoder = guard2.as_ref();
    encoder2.set_compute_pipeline_state(&reduce_pipeline);

    {
        let (o_store, o_layout) = output.storage_and_layout();
        let (es_store, _) = exp_sums.storage_and_layout();
        let (ml_store, _) = max_logits.storage_and_layout();
        let (to_store, _) = tmp_output.storage_and_layout();
        let (cl_store, cl_layout) = context_lens.storage_and_layout();

        let o_buf = match &*o_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let es_buf = match &*es_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let ml_buf = match &*ml_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let to_buf = match &*to_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let cl_buf = match &*cl_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };

        encoder2.set_output_buffer(0, Some(o_buf), o_layout.start_offset() * dtype.size_in_bytes());
        encoder2.set_input_buffer(1, Some(es_buf), 0);
        encoder2.set_input_buffer(2, Some(ml_buf), 0);
        encoder2.set_input_buffer(3, Some(to_buf), 0);
        encoder2.set_input_buffer(4, Some(cl_buf), cl_layout.start_offset() * context_lens.dtype().size_in_bytes());
        set_bytes(encoder2, 5, &(max_num_partitions as i32));
        set_bytes(encoder2, 6, &(num_heads as i32));
    }

    // Metal requires threadgroup memory lengths in multiples of 16 bytes
    // (the API validation layer aborts on e.g. 24 for 3 partitions).
    let reduce_shared = (2 * max_num_partitions * 4).next_multiple_of(16);
    encoder2.set_threadgroup_memory_length(0, reduce_shared);
    encoder2.dispatch_thread_groups(
        MTLSize { width: num_heads, height: num_seqs, depth: 1 },
        MTLSize { width: NUM_THREADS, height: 1, depth: 1 },
    );

    Ok(())
}

// ─── Qwen4 QSA decode attention (23-10b) ────────────────────────────────

const QSA_PAGED_ATTENTION_SOURCE: &str = include_str!("qsa_paged_attention.metal");

/// Decode attention over the paged cache restricted to the selected QSA
/// blocks (`qsa_paged_attention.metal` pass 1, then the V2 reduce of
/// `paged_attention.metal`). Everything stays on the GPU: the selection
/// arrives as a device mask, so there is no readback.
///
/// - `output`: `[num_seqs, num_heads, head_size]`, `query`'s dtype
/// - `query`: `[num_seqs, num_heads, head_size]`, contiguous, cache dtype
/// - `block_tables` `[num_seqs, max_blocks]` i32, `context_lens` `[num_seqs]` i32
///   (a row = one decode query at position `context_len - 1`)
/// - `block_mask`: `[num_seqs, mask_stride]` f32, `> 0` = complete QSA block
///   (`ratio` tokens) selected; the incomplete tail is always attended
#[allow(clippy::too_many_arguments)]
pub fn qsa_paged_attention(
    output: &Tensor,
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    block_mask: &Tensor,
    ratio: usize,
    config: &PagedAttentionConfig,
) -> Result<()> {
    let device = get_metal_device(query)?;
    let dtype = query.dtype();
    let head_size = config.head_size.value();
    let (num_seqs, num_heads, hs) = query.dims3()?;
    if hs != head_size || !query.is_contiguous() || !block_mask.is_contiguous() || block_mask.dtype() != DType::F32 {
        candle_core::bail!("qsa_paged_attention: query [S, H, {head_size}] and an f32 block mask must be contiguous");
    }
    if key_cache.dtype() != dtype || value_cache.dtype() != dtype {
        candle_core::bail!("qsa_paged_attention: query {dtype:?} vs cache {:?}", key_cache.dtype());
    }
    let (mask_rows, mask_stride) = block_mask.dims2()?;
    if mask_rows != num_seqs || ratio == 0 {
        candle_core::bail!("qsa_paged_attention: mask rows {mask_rows} for {num_seqs} sequences (ratio {ratio})");
    }
    let dtype_str = match dtype {
        DType::F32 => "float",
        DType::F16 => "half",
        d => candle_core::bail!("qsa_paged_attention: unsupported dtype {d:?}"),
    };
    if !matches!(head_size, 16 | 256) {
        candle_core::bail!("qsa_paged_attention: head size {head_size} not instantiated (16, 256)");
    }
    let max_blocks_per_seq = block_tables.dims()[1];
    let max_num_partitions = config.max_context_len.div_ceil(PARTITION_SIZE).max(1);
    let tg_bytes = v2_shared_mem_size(config.max_context_len, head_size) + STATIC_SCRATCH_BYTES;
    let tg_limit = device.metal_device().as_ref().maxThreadgroupMemoryLength();
    if tg_bytes > tg_limit {
        candle_core::bail!("qsa_paged_attention: {tg_bytes} bytes of threadgroup memory > device limit {tg_limit}");
    }

    let exp_sums = Tensor::zeros((num_seqs, num_heads, max_num_partitions), DType::F32, query.device())?;
    let max_logits = Tensor::zeros((num_seqs, num_heads, max_num_partitions), DType::F32, query.device())?;
    let tmp_output = Tensor::zeros((num_seqs, num_heads, max_num_partitions, head_size), dtype, query.device())?;

    let pipeline = kernels().get_pipeline(
        device.metal_device(),
        QSA_PAGED_ATTENTION_SOURCE,
        &format!("qsa_paged_attention_{dtype_str}_hs{head_size}"),
    )?;
    let guard = device.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    let q_stride = (num_heads * head_size) as i32;
    let kv_block_stride = (config.num_kv_heads * head_size * BLOCK_SIZE) as i32;
    let kv_head_stride = (head_size * BLOCK_SIZE) as i32;
    {
        let buf = |t: &Tensor| -> Result<(candle_metal_kernels::metal::Buffer, usize)> {
            let (s, l) = t.storage_and_layout();
            match &*s {
                candle_core::Storage::Metal(m) => Ok((m.buffer().clone(), l.start_offset() * t.dtype().size_in_bytes())),
                _ => candle_core::bail!("qsa_paged_attention: expected Metal tensors"),
            }
        };
        let (to_buf, to_off) = buf(&tmp_output)?;
        let (q_buf, q_off) = buf(query)?;
        let (kc_buf, kc_off) = buf(key_cache)?;
        let (vc_buf, vc_off) = buf(value_cache)?;
        let (bt_buf, bt_off) = buf(block_tables)?;
        let (cl_buf, cl_off) = buf(context_lens)?;
        let (es_buf, es_off) = buf(&exp_sums)?;
        let (ml_buf, ml_off) = buf(&max_logits)?;
        let (bm_buf, bm_off) = buf(block_mask)?;
        encoder.set_output_buffer(0, Some(&to_buf), to_off);
        encoder.set_input_buffer(1, Some(&q_buf), q_off);
        encoder.set_input_buffer(2, Some(&kc_buf), kc_off);
        encoder.set_input_buffer(3, Some(&vc_buf), vc_off);
        encoder.set_input_buffer(4, Some(&bt_buf), bt_off);
        encoder.set_input_buffer(5, Some(&cl_buf), cl_off);
        set_bytes(encoder, 6, &(config.num_kv_heads as i32));
        set_bytes(encoder, 7, &config.scale);
        set_bytes(encoder, 8, &(max_blocks_per_seq as i32));
        set_bytes(encoder, 9, &q_stride);
        set_bytes(encoder, 10, &kv_block_stride);
        set_bytes(encoder, 11, &kv_head_stride);
        encoder.set_output_buffer(12, Some(&es_buf), es_off);
        encoder.set_output_buffer(13, Some(&ml_buf), ml_off);
        set_bytes(encoder, 14, &(max_num_partitions as i32));
        encoder.set_input_buffer(15, Some(&bm_buf), bm_off);
        set_bytes(encoder, 16, &(mask_stride as i32));
        set_bytes(encoder, 17, &(ratio as i32));
    }
    encoder.set_threadgroup_memory_length(0, v2_shared_mem_size(config.max_context_len, head_size));
    encoder.dispatch_thread_groups(
        MTLSize { width: num_heads, height: num_seqs, depth: max_num_partitions },
        MTLSize { width: NUM_THREADS, height: 1, depth: 1 },
    );
    drop(guard);

    // Pass 2: the unchanged V2 reduce.
    let reduce = kernels().get_pipeline(
        device.metal_device(),
        PAGED_ATTENTION_SOURCE,
        &format!("paged_attention_v2_reduce_{dtype_str}_hs{head_size}"),
    )?;
    let guard2 = device.command_encoder()?;
    let encoder2: &ComputeCommandEncoder = guard2.as_ref();
    encoder2.set_compute_pipeline_state(&reduce);
    {
        let (o_store, o_layout) = output.storage_and_layout();
        let (es_store, _) = exp_sums.storage_and_layout();
        let (ml_store, _) = max_logits.storage_and_layout();
        let (to_store, _) = tmp_output.storage_and_layout();
        let (cl_store, cl_layout) = context_lens.storage_and_layout();
        let o_buf = match &*o_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let es_buf = match &*es_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let ml_buf = match &*ml_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let to_buf = match &*to_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        let cl_buf = match &*cl_store { candle_core::Storage::Metal(s) => s.buffer(), _ => candle_core::bail!("Metal") };
        encoder2.set_output_buffer(0, Some(o_buf), o_layout.start_offset() * dtype.size_in_bytes());
        encoder2.set_input_buffer(1, Some(es_buf), 0);
        encoder2.set_input_buffer(2, Some(ml_buf), 0);
        encoder2.set_input_buffer(3, Some(to_buf), 0);
        encoder2.set_input_buffer(4, Some(cl_buf), cl_layout.start_offset() * context_lens.dtype().size_in_bytes());
        set_bytes(encoder2, 5, &(max_num_partitions as i32));
        set_bytes(encoder2, 6, &(num_heads as i32));
    }
    encoder2.set_threadgroup_memory_length(0, (2 * max_num_partitions * 4).next_multiple_of(16));
    encoder2.dispatch_thread_groups(
        MTLSize { width: num_heads, height: num_seqs, depth: 1 },
        MTLSize { width: NUM_THREADS, height: 1, depth: 1 },
    );
    Ok(())
}

// ─── Utility ─────────────────────────────────────────────────────────────

/// Static threadgroup arrays in the paged-attention kernel
/// (`threadgroup float scratch[NUM_SIMD_GROUPS]`), on top of the dynamic
/// `threadgroup(0)` buffer.
const STATIC_SCRATCH_BYTES: usize = (NUM_THREADS / 32) * 4;

/// Dynamic threadgroup memory for V1: every (block-padded) logit of the
/// longest context, at least the output scratch.
fn v1_shared_mem_size(max_context_len: usize, head_size: usize) -> usize {
    let padded_context = max_context_len.div_ceil(BLOCK_SIZE) * BLOCK_SIZE;
    let logits_size = padded_context * 4; // f32 per token
    let output_scratch = (NUM_THREADS / 32 / 2) * head_size * 4;
    logits_size.max(output_scratch)
}

/// Dynamic threadgroup memory for V2 pass 1: one partition of logits.
fn v2_shared_mem_size(max_context_len: usize, head_size: usize) -> usize {
    let padded_context = max_context_len.div_ceil(BLOCK_SIZE) * BLOCK_SIZE;
    let logits_size = PARTITION_SIZE.min(padded_context) * 4;
    let output_scratch = (NUM_THREADS / 32 / 2) * head_size * 4;
    logits_size.max(output_scratch)
}

/// Set inline bytes on a compute encoder at the given buffer index.
fn set_bytes<T>(encoder: &ComputeCommandEncoder, index: usize, data: &T) {
    encoder.set_bytes(index, data);
}

// ─── Allocate KV cache tensors ───────────────────────────────────────────

/// Allocate the KV cache tensors for the paged attention engine.
///
/// Returns `(key_caches, value_caches)` — one pair per layer.
///
/// K cache layout: [num_blocks, num_kv_heads, head_size/x, block_size, x]
/// V cache layout: [num_blocks, num_kv_heads, head_size, block_size]
pub fn allocate_kv_caches(
    num_layers: usize,
    num_blocks: usize,
    num_kv_heads: usize,
    head_size: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
    let x = 16 / dtype.size_in_bytes();
    let mut key_caches = Vec::with_capacity(num_layers);
    let mut value_caches = Vec::with_capacity(num_layers);

    for _ in 0..num_layers {
        let key_cache = Tensor::zeros(
            (num_blocks, num_kv_heads, head_size / x, BLOCK_SIZE, x),
            dtype,
            device,
        )?;
        let value_cache = Tensor::zeros(
            (num_blocks, num_kv_heads, head_size, BLOCK_SIZE),
            dtype,
            device,
        )?;
        key_caches.push(key_cache);
        value_caches.push(value_cache);
    }

    Ok((key_caches, value_caches))
}
