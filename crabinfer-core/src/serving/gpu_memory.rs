//! GPU memory profiling and automatic KV cache block calculation.
//!
//! Determines the optimal number of KV cache blocks based on available
//! device memory, model weight size, and a user-specified utilization ratio.
//! Also provides system memory queries for both macOS and Linux.

use super::kernels::BLOCK_SIZE;
use super::models::ModelConfig;

/// Result of GPU memory profiling at engine startup.
#[derive(Debug, Clone)]
pub struct GpuMemoryProfile {
    /// Total device memory in bytes (GPU VRAM or system RAM for CPU/unified).
    pub total_memory: usize,
    /// Estimated memory consumed by model weights in bytes.
    pub weights_memory: usize,
    /// Estimated memory for activations (intermediate tensors) in bytes.
    pub activation_memory: usize,
    /// Available memory for KV cache after subtracting weights + activations.
    pub available_for_kv_cache: usize,
    /// Number of KV cache blocks that fit in available memory.
    pub num_blocks: usize,
    /// Bytes consumed by a single KV cache block (across all layers).
    pub bytes_per_block: usize,
}

/// Calculate the number of bytes per KV cache block for the given model config.
///
/// Each block stores `BLOCK_SIZE` tokens of KV data across all layers:
/// - K cache: `[num_kv_heads, head_size/x, BLOCK_SIZE, x]` per layer
/// - V cache: `[num_kv_heads, head_size, BLOCK_SIZE]` per layer
///
/// For FP8 E4M3 (dtype_bytes=1), this returns the data-only size.
/// Scale factor overhead (~3% for head_size=128) is not included here
/// but is accounted for in the engine's total memory calculation.
pub fn kv_cache_block_bytes(
    model_config: &ModelConfig,
    dtype_bytes: usize,
) -> usize {
    kv_block_bytes(model_config, dtype_bytes, BLOCK_SIZE)
}

/// Like [`kv_cache_block_bytes`] but with an explicit `block_size` (tokens per block).
///
/// Data planes only (no scale planes). Callers sizing quantized KV caches
/// (`--kv int8|k8v4`) must use `KvCacheSpec::bytes_per_block` instead.
pub fn kv_block_bytes(model_config: &ModelConfig, dtype_bytes: usize, block_size: usize) -> usize {
    let per_block_per_layer =
        2 * model_config.num_kv_heads * model_config.head_size * block_size * dtype_bytes;
    per_block_per_layer * model_config.num_layers
}

/// Fixed slack added to the activation reserve for CUDA-graph pools, cuBLAS
/// workspaces and allocator fragmentation (not visible in the activation estimate).
pub const WORKSPACE_SLACK_BYTES: usize = 256 * 1024 * 1024;

/// Per-worker minimum KV blocks (below this the budget floor is overridden with a WARN).
pub const MIN_BLOCKS_PER_WORKER: usize = 16;
/// Minimum draft-model KV blocks.
pub const MIN_DRAFT_BLOCKS: usize = 4;
/// Per-worker KV block cap (matches `profile_gpu_memory`).
pub const MAX_BLOCKS_PER_WORKER: usize = 65536;

/// Activation reserve for `workers` engines: per-worker activation estimate
/// plus [`WORKSPACE_SLACK_BYTES`]. Logits are sized for
/// [`max_logits_rows`]`(max_num_batched_tokens, max_num_seqs)` rows.
pub fn activation_reserve(
    model_config: &ModelConfig,
    max_num_batched_tokens: usize,
    max_num_seqs: usize,
    workers: usize,
) -> usize {
    let rows = max_logits_rows(max_num_batched_tokens, max_num_seqs);
    estimate_activation_memory(model_config, max_num_batched_tokens, rows) * workers.max(1)
        + WORKSPACE_SLACK_BYTES
}

/// Most logits rows one engine step materializes. Plain steps (prefill
/// included) run lm_head only for each scheduled sequence's last row; a
/// speculative verify step reads `sum(k_i + 1)` rows, capped at
/// `max(max_verify_rows, num_seqs)`. Never more than the token budget.
pub fn max_logits_rows(max_num_batched_tokens: usize, max_num_seqs: usize) -> usize {
    let verify_rows = crate::serving::draft::SpecConfig::default().max_verify_rows;
    max_num_seqs.max(verify_rows).min(max_num_batched_tokens).max(1)
}

/// Where a [`MemoryBudget`]'s `total` / `used_now` came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetSource {
    /// Measured CUDA VRAM (total and used right now).
    CudaVram,
    /// Metal: `MTLDevice.recommendedMaxWorkingSetSize` and `currentAllocatedSize`.
    MetalWorkingSet,
    /// Legacy `min(RAM/4, 8 GiB)` heuristic (CPU, or a failed device query).
    RamHeuristic,
}

impl BudgetSource {
    /// Short label for logs (`source=...`).
    pub fn label(&self) -> &'static str {
        match self {
            Self::CudaVram => "cuda-vram",
            Self::MetalWorkingSet => "metal-working-set",
            Self::RamHeuristic => "ram-heuristic",
        }
    }
}

/// Memory budget for KV cache, measured after weights are loaded.
///
/// `kv_bytes = total * fraction - used_now - activation_reserve` (saturating).
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    /// Total memory of the device (VRAM on CUDA, the GPU working-set limit on
    /// Metal, the RAM heuristic otherwise).
    pub total: usize,
    /// Memory already in use right now (weights etc.), measured after load.
    pub used_now: usize,
    /// Fraction of `total` the server may use (`--gpu-memory-utilization`).
    pub fraction: f64,
    /// Reserve for activations / workspaces.
    pub activation_reserve: usize,
    /// Pinned KV byte budget (`--kv-cache-memory-bytes`). When set,
    /// [`kv_bytes`](Self::kv_bytes) returns it instead of the derived value.
    pub kv_bytes_override: Option<usize>,
    /// Where `total` / `used_now` came from.
    pub source: BudgetSource,
}

/// Result of splitting a [`MemoryBudget`] across workers (and a draft model).
#[derive(Debug, Clone)]
pub struct KvSplit {
    pub blocks_per_worker: usize,
    pub draft_blocks: Option<usize>,
    /// Total KV byte budget that was split.
    pub kv_bytes: usize,
    /// True if the minimum-block floor (or an exhausted budget) forced more
    /// memory than the budget allows; the caller must WARN.
    pub floor_override: bool,
}

impl MemoryBudget {
    /// Bytes available for KV cache.
    pub fn kv_bytes(&self) -> usize {
        if let Some(b) = self.kv_bytes_override {
            return b;
        }
        let allowed = (self.total as f64 * self.fraction) as usize;
        allowed
            .saturating_sub(self.used_now)
            .saturating_sub(self.activation_reserve)
    }

    /// Pin the KV byte budget (overrides the VRAM/RAM-derived value).
    /// `None` keeps the derived budget.
    pub fn with_kv_bytes_override(mut self, bytes: Option<usize>) -> Self {
        self.kv_bytes_override = bytes;
        self
    }

    /// Build a budget from the live device. On CUDA uses measured VRAM (total
    /// and used right now); on Metal the GPU working-set limit and the current
    /// allocation (see [`metal_budget`]); elsewhere keeps the legacy RAM
    /// heuristic (`min(RAM/4, 8 GiB)`) expressed as a budget.
    pub fn from_device(
        device: &candle_core::Device,
        fraction: f64,
        activation_reserve: usize,
    ) -> MemoryBudget {
        #[cfg(feature = "cuda")]
        if matches!(device, candle_core::Device::Cuda(_)) {
            if let Some(info) = query_gpu_memory_info() {
                return MemoryBudget {
                    total: info.total_bytes,
                    used_now: info.used_bytes,
                    fraction,
                    activation_reserve,
                    kv_bytes_override: None,
                    source: BudgetSource::CudaVram,
                };
            }
        }
        if let Some((ws, alloc)) = metal_memory(device) {
            return metal_budget(ws, alloc, fraction, activation_reserve);
        }
        let _ = device;
        let ram = query_system_memory();
        let budget = if ram > 0 {
            (ram / 4).min(8usize * 1024 * 1024 * 1024)
        } else {
            2usize * 1024 * 1024 * 1024
        };
        MemoryBudget {
            total: budget.max(1),
            used_now: 0,
            fraction: 1.0,
            activation_reserve: 0,
            kv_bytes_override: None,
            source: BudgetSource::RamHeuristic,
        }
    }

    /// Split the KV budget once across `workers` (and an optional draft share).
    pub fn split(
        &self,
        bytes_per_block: usize,
        workers: usize,
        draft_frac: Option<f64>,
    ) -> KvSplit {
        let workers = workers.max(1);
        let bpb = bytes_per_block.max(1);
        let kv_bytes = self.kv_bytes();
        let (target_bytes, draft_bytes) = match draft_frac {
            Some(f) => {
                let d = (kv_bytes as f64 * f) as usize;
                (kv_bytes - d, Some(d))
            }
            None => (kv_bytes, None),
        };
        let raw = target_bytes / bpb / workers;
        let mut floor_override = raw < MIN_BLOCKS_PER_WORKER;
        let blocks_per_worker = raw.clamp(MIN_BLOCKS_PER_WORKER, MAX_BLOCKS_PER_WORKER);
        let draft_blocks = draft_bytes.map(|d| {
            let raw = d / bpb;
            if raw < MIN_DRAFT_BLOCKS {
                floor_override = true;
            }
            raw.max(MIN_DRAFT_BLOCKS)
        });
        KvSplit {
            blocks_per_worker,
            draft_blocks,
            kv_bytes,
            floor_override,
        }
    }
}

/// Free memory on `device` after a sync (CUDA and Metal; `None` elsewhere).
///
/// CUDA: driver free VRAM, queried on the device's own context (no extra
/// context or handle is created). Metal: working-set limit minus the current
/// allocation, after waiting for queued work so freed pool buffers are dropped.
pub fn device_free_bytes(device: &candle_core::Device) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if let candle_core::Device::Cuda(d) = device {
        use candle_core::cuda_backend::cudarc::driver::result;
        device.synchronize().ok()?;
        d.cuda_stream().context().bind_to_thread().ok()?;
        return result::mem_get_info().ok().map(|(free, _total)| free);
    }
    if let Some((ws, alloc)) = metal_memory(device) {
        return Some(ws.saturating_sub(alloc));
    }
    let _ = device;
    None
}

/// KV budget on Metal (unified memory): `total` is the GPU working-set limit
/// (`MTLDevice.recommendedMaxWorkingSetSize`), `used_now` the current GPU
/// allocation (weights etc.), so `kv_bytes()` = `working_set * fraction -
/// allocated - activation_reserve` (saturating). Pure, for tests.
pub fn metal_budget(
    working_set: usize,
    allocated: usize,
    fraction: f64,
    activation_reserve: usize,
) -> MemoryBudget {
    MemoryBudget {
        total: working_set.max(1),
        used_now: allocated,
        fraction,
        activation_reserve,
        kv_bytes_override: None,
        source: BudgetSource::MetalWorkingSet,
    }
}

/// `(working_set, allocated)` for a Metal device after waiting for queued
/// work (so buffers freed by finished command buffers are dropped first);
/// `None` for other devices or if the wait fails.
#[cfg(feature = "metal")]
pub fn metal_memory(device: &candle_core::Device) -> Option<(usize, usize)> {
    if let candle_core::Device::Metal(d) = device {
        d.wait_until_completed().ok()?;
        return Some((d.metal_device().recommended_max_working_set_size(), d.current_allocated_size()));
    }
    None
}

/// Non-Metal build: always `None`.
#[cfg(not(feature = "metal"))]
pub fn metal_memory(_device: &candle_core::Device) -> Option<(usize, usize)> {
    None
}

/// Live GPU allocation in bytes (Metal: `currentAllocatedSize`; `None`
/// elsewhere). Does not sync, so it is safe to call from `/metrics`.
pub fn device_allocated_bytes(device: &candle_core::Device) -> Option<usize> {
    #[cfg(feature = "metal")]
    if let candle_core::Device::Metal(d) = device {
        return Some(d.current_allocated_size());
    }
    let _ = device;
    None
}

/// GPU working-set limit in bytes (Metal: `recommendedMaxWorkingSetSize`;
/// `None` elsewhere). Does not sync.
pub fn device_working_set_bytes(device: &candle_core::Device) -> Option<usize> {
    #[cfg(feature = "metal")]
    if let candle_core::Device::Metal(d) = device {
        return Some(d.metal_device().recommended_max_working_set_size());
    }
    let _ = device;
    None
}

/// KV block cap under expert offload: `max_batch` sequences of `max_model_len`
/// tokens each, `ceil(max_model_len / block_size)` blocks per sequence (the
/// ceil is the per-sequence slack). Under offload the KV cache is sized for
/// the batch cap, not all remaining VRAM, so the expert cache gets the rest.
pub fn offload_kv_blocks(max_batch: usize, max_model_len: usize, block_size: usize) -> usize {
    max_batch.max(1) * max_model_len.max(1).div_ceil(block_size.max(1))
}

impl MemoryBudget {
    /// [`split`](Self::split) capped at `cap_blocks` blocks per worker (expert
    /// offload). `None` is the plain split. The cap never goes below the
    /// per-worker floor, and a capped split reports the capped `kv_bytes`.
    pub fn split_capped(
        &self,
        bytes_per_block: usize,
        workers: usize,
        draft_frac: Option<f64>,
        cap_blocks: Option<usize>,
    ) -> KvSplit {
        let mut s = self.split(bytes_per_block, workers, draft_frac);
        if let Some(cap) = cap_blocks {
            let cap = cap.max(MIN_BLOCKS_PER_WORKER);
            if s.blocks_per_worker > cap {
                s.blocks_per_worker = cap;
                let draft = s.draft_blocks.unwrap_or(0) * bytes_per_block.max(1);
                s.kv_bytes = s.kv_bytes.min(cap * bytes_per_block.max(1) * workers.max(1) + draft);
            }
        }
        s
    }
}

/// Estimate model weight memory from the model configuration.
///
/// This is a rough estimate based on parameter counts. The actual memory
/// may differ for quantized models, but this gives a reasonable upper bound
/// for memory planning purposes.
fn estimate_weights_memory(model_config: &ModelConfig, weight_dtype_bytes: usize) -> usize {
    // Per transformer layer:
    //   QKV projection: hidden * (num_heads + 2*num_kv_heads) * head_size
    //   Output projection: hidden * hidden
    //   Gate + Up + Down MLP: 3 * hidden * intermediate
    //   RMSNorm: 2 * hidden (attention + post-attention)
    let h = model_config.hidden_size;
    let i = model_config.intermediate_size;
    let qkv_params = h * (model_config.num_heads + 2 * model_config.num_kv_heads)
        * model_config.head_size
        / h; // = (num_heads + 2*num_kv_heads) * head_size
    let qkv_total = h * qkv_params;
    let o_proj = h * h;
    let mlp = 3 * h * i;
    let norms = 2 * h;
    let per_layer = qkv_total + o_proj + mlp + norms;

    // Embedding + final norm + lm_head
    let embedding = model_config.vocab_size * h;
    let lm_head = model_config.vocab_size * h;
    let final_norm = h;

    let total_params = model_config.num_layers * per_layer + embedding + lm_head + final_norm;

    // Bytes per parameter depends on serving dtype (4 for F32, 2 for F16/BF16).
    // Quantized models use less, but we err on the side of overestimating.
    total_params * weight_dtype_bytes
}

/// Estimate activation memory (intermediate tensors during forward pass).
///
/// The main consumers are:
/// - Input embeddings: `max_batch_tokens * hidden_size * dtype_bytes`
/// - Attention: `max_batch_tokens * num_heads * max_seq_len * dtype_bytes`
///   (but paged attention avoids the full materialization)
/// - MLP intermediates: `max_batch_tokens * intermediate_size * dtype_bytes`
///
/// We use a conservative estimate assuming peak batch size.
fn estimate_activation_memory(
    model_config: &ModelConfig,
    max_num_batched_tokens: usize,
    logits_rows: usize,
) -> usize {
    let dtype_bytes = 4; // F32 activations

    // Embedding output
    let embed = max_num_batched_tokens * model_config.hidden_size * dtype_bytes;

    // MLP intermediates (gate + up, both are intermediate_size)
    let mlp = max_num_batched_tokens * model_config.intermediate_size * 2 * dtype_bytes;

    // Attention QKV + output (per layer, but only one layer active at a time)
    let attn = max_num_batched_tokens * model_config.hidden_size * 4 * dtype_bytes;

    // Logits output: only the sampled rows (see `max_logits_rows`), F32.
    let logits = logits_rows.min(max_num_batched_tokens) * model_config.vocab_size * dtype_bytes;

    // Only one layer's activations are live at a time, plus embeddings + logits
    embed + mlp.max(attn) + logits
}

/// Profile GPU memory and calculate the optimal number of KV cache blocks.
///
/// # Arguments
/// - `model_config`: Model architecture parameters
/// - `device`: The device being used (for memory queries)
/// - `gpu_memory_utilization`: Fraction of total memory to use (0.0–1.0)
/// - `max_num_batched_tokens`: Maximum tokens per batch step
/// - `kv_dtype_bytes`: Bytes per KV cache element (4 for F32, 2 for F16)
/// - `weight_dtype_bytes`: Bytes per model weight parameter (4 for F32, 2 for F16/BF16)
pub fn profile_gpu_memory(
    model_config: &ModelConfig,
    device: &candle_core::Device,
    gpu_memory_utilization: f64,
    max_num_batched_tokens: usize,
    kv_dtype_bytes: usize,
    weight_dtype_bytes: usize,
) -> GpuMemoryProfile {
    profile_gpu_memory_for_block_bytes(
        model_config,
        device,
        gpu_memory_utilization,
        max_num_batched_tokens,
        kv_cache_block_bytes(model_config, kv_dtype_bytes),
        weight_dtype_bytes,
    )
}

/// Like [`profile_gpu_memory`] but with an explicit per-block byte size
/// (`KvCacheSpec::bytes_per_block`, which includes quantized-KV scale planes).
pub fn profile_gpu_memory_for_block_bytes(
    model_config: &ModelConfig,
    device: &candle_core::Device,
    gpu_memory_utilization: f64,
    max_num_batched_tokens: usize,
    bytes_per_block: usize,
    weight_dtype_bytes: usize,
) -> GpuMemoryProfile {
    let total_memory = query_device_memory(device);
    let weights_memory = estimate_weights_memory(model_config, weight_dtype_bytes);
    // Legacy engine-side profile (no max_num_seqs here): keep the
    // conservative full-batch logits bound.
    let activation_memory = estimate_activation_memory(model_config, max_num_batched_tokens, max_num_batched_tokens);

    let usable_memory = (total_memory as f64 * gpu_memory_utilization) as usize;
    let available_for_kv_cache = usable_memory.saturating_sub(weights_memory + activation_memory);

    let num_blocks = if bytes_per_block > 0 {
        available_for_kv_cache / bytes_per_block
    } else {
        0
    };

    // Clamp to a reasonable range
    let num_blocks = num_blocks.clamp(16, 65536);

    GpuMemoryProfile {
        total_memory,
        weights_memory,
        activation_memory,
        available_for_kv_cache,
        num_blocks,
        bytes_per_block,
    }
}

/// Query total device memory for the given device.
///
/// - For CUDA: queries GPU VRAM via cudarc/nvidia-smi
/// - For Metal: the GPU working-set limit (`recommendedMaxWorkingSetSize`)
/// - For CPU: queries system physical RAM
fn query_device_memory(device: &candle_core::Device) -> usize {
    match device {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => query_cuda_memory(),
        _ => device_working_set_bytes(device).unwrap_or_else(query_system_memory),
    }
}

/// Query total system physical memory (macOS + Linux).
fn query_system_memory() -> usize {
    #[cfg(target_os = "macos")]
    {
        use std::mem;
        let mut size: u64 = 0;
        let mut len = mem::size_of::<u64>();
        let mib = [libc::CTL_HW, libc::HW_MEMSIZE];
        let ret = unsafe {
            libc::sysctl(
                mib.as_ptr() as *mut _,
                2,
                &mut size as *mut u64 as *mut _,
                &mut len as *mut _,
                std::ptr::null_mut(),
                0,
            )
        };
        if ret == 0 {
            size as usize
        } else {
            0
        }
    }

    #[cfg(target_os = "linux")]
    {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) } as usize;
        page_size * pages
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

/// Live GPU memory information from the CUDA driver.
#[derive(Debug, Clone)]
pub struct GpuMemoryInfo {
    /// Total GPU VRAM in bytes.
    pub total_bytes: usize,
    /// Free (unallocated) GPU VRAM in bytes.
    pub free_bytes: usize,
    /// Used GPU VRAM in bytes (`total - free`).
    pub used_bytes: usize,
    /// Utilization ratio (0.0–1.0).
    pub utilization: f64,
}

/// Query current GPU memory usage via the CUDA driver API.
///
/// Returns `None` if CUDA is not available or the query fails.
#[cfg(feature = "cuda")]
pub fn query_gpu_memory_info() -> Option<GpuMemoryInfo> {
    use candle_core::cuda_backend::cudarc::driver::sys;

    // cuMemGetInfo requires an active CUDA context. We create a device
    // handle (which sets the context) and then query.
    let _device = candle_core::CudaDevice::new_with_stream(0).ok()?;

    let mut free: usize = 0;
    let mut total: usize = 0;
    let result = unsafe { sys::cuMemGetInfo_v2(&mut free as *mut _, &mut total as *mut _) };
    if result != sys::CUresult::CUDA_SUCCESS {
        return None;
    }

    let used = total.saturating_sub(free);
    let utilization = if total > 0 {
        used as f64 / total as f64
    } else {
        0.0
    };

    Some(GpuMemoryInfo {
        total_bytes: total,
        free_bytes: free,
        used_bytes: used,
        utilization,
    })
}

#[cfg(not(feature = "cuda"))]
pub fn query_gpu_memory_info() -> Option<GpuMemoryInfo> {
    None
}

/// Query CUDA GPU memory (total VRAM in bytes).
#[cfg(feature = "cuda")]
fn query_cuda_memory() -> usize {
    // Use the CUDA driver API directly for accurate total memory.
    if let Some(info) = query_gpu_memory_info() {
        return info.total_bytes;
    }
    // Fallback: 6GB (common for RTX 3060 etc.)
    6 * 1024 * 1024 * 1024
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn test_model_config() -> ModelConfig {
        ModelConfig {
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 8,
            num_layers: 32,
            head_size: 128,
            vocab_size: 32000,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_dim: 128,
            max_seq_len: 4096,
        }
    }

    #[test]
    fn test_kv_cache_block_bytes() {
        let config = test_model_config();
        let bytes = kv_cache_block_bytes(&config, 4); // F32
        // 2(K+V) * 8 kv_heads * 128 head_size * 16 block_size * 4 bytes * 32 layers
        let expected = 2 * 8 * 128 * 16 * 4 * 32;
        assert_eq!(bytes, expected);
    }

    #[test]
    fn test_kv_cache_block_bytes_f16() {
        let config = test_model_config();
        let bytes = kv_cache_block_bytes(&config, 2); // F16
        let expected = 2 * 8 * 128 * 16 * 2 * 32;
        assert_eq!(bytes, expected);
    }

    #[test]
    fn test_kv_cache_block_bytes_fp8() {
        let config = test_model_config();
        let bytes_fp8 = kv_cache_block_bytes(&config, 1); // FP8 = 1 byte
        let bytes_f16 = kv_cache_block_bytes(&config, 2); // F16 = 2 bytes
        // FP8 data should be exactly half of F16
        assert_eq!(bytes_fp8 * 2, bytes_f16);
        // Verify absolute value
        let expected = 2 * 8 * 128 * 16 * 1 * 32;
        assert_eq!(bytes_fp8, expected);
    }

    #[test]
    fn test_estimate_weights_memory() {
        let config = test_model_config();
        let mem = estimate_weights_memory(&config, 2); // F16/BF16 = 2 bytes
        // Llama 7B has ~7B params → ~14GB at 2 bytes each
        // Our estimate should be in the right ballpark (5-20 GB)
        assert!(mem > 5_000_000_000, "weights memory too low: {mem}");
        assert!(mem < 20_000_000_000, "weights memory too high: {mem}");
    }

    #[test]
    fn test_estimate_activation_memory() {
        let config = test_model_config();
        let mem = estimate_activation_memory(&config, 2048, 2048);
        // Should be a few hundred MB to a few GB
        assert!(mem > 100_000_000, "activation memory too low: {mem}");
        assert!(mem < 5_000_000_000, "activation memory too high: {mem}");
    }

    /// Regression: the reserve assumed `[max_num_batched_tokens, V]` F32
    /// logits; lm_head now runs for the sampled rows only.
    #[test]
    fn activation_reserve_sizes_logits_for_sampled_rows() {
        // Qwen2.5-0.5B: the 7.7K-token single-shot prefill case.
        let qwen = ModelConfig {
            hidden_size: 896,
            intermediate_size: 4864,
            num_heads: 14,
            num_kv_heads: 2,
            num_layers: 24,
            head_size: 64,
            vocab_size: 151_936,
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            rope_dim: 64,
            max_seq_len: 32768,
        };
        let (mbt, seqs) = (8192usize, 64usize);
        assert_eq!(max_logits_rows(mbt, seqs), 64);
        assert_eq!(max_logits_rows(mbt, 4), 32, "verify rows (max_verify_rows) still fit");
        assert_eq!(max_logits_rows(16, 64), 16, "never above the token budget");
        let old = estimate_activation_memory(&qwen, mbt, mbt) + WORKSPACE_SLACK_BYTES;
        let new = activation_reserve(&qwen, mbt, seqs, 1);
        let saved = old - new;
        assert_eq!(saved, (mbt - 64) * qwen.vocab_size * 4);
        assert!(saved > 4_900_000_000, "saved {saved}");
        // Workers scale the per-worker estimate, not the slack.
        assert_eq!(activation_reserve(&qwen, mbt, seqs, 2) - new, new - WORKSPACE_SLACK_BYTES);
        // Server defaults (2048 tokens, 64 seqs).
        let d_old = estimate_activation_memory(&qwen, 2048, 2048) + WORKSPACE_SLACK_BYTES;
        assert_eq!(d_old - activation_reserve(&qwen, 2048, 64, 1), (2048 - 64) * qwen.vocab_size * 4);
    }

    #[test]
    fn test_profile_gpu_memory() {
        let config = test_model_config();
        let device = candle_core::Device::Cpu;
        let profile = profile_gpu_memory(&config, &device, 0.90, 2048, 4, 2);

        assert!(profile.num_blocks >= 16, "too few blocks: {}", profile.num_blocks);
        assert!(profile.bytes_per_block > 0);
        assert!(profile.weights_memory > 0);
        assert!(profile.activation_memory > 0);
    }

    #[test]
    fn test_query_system_memory() {
        let mem = query_system_memory();
        // Should be at least 1GB on any modern system running tests
        assert!(mem > 1_000_000_000, "system memory too low: {mem}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_query_gpu_memory_info() {
        if candle_core::Device::new_cuda(0).is_err() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let info = query_gpu_memory_info().expect("GPU memory query failed");
        // RTX 3060 has 6GB, should be at least 4GB total
        assert!(info.total_bytes > 4_000_000_000, "GPU total too low: {}", info.total_bytes);
        // Some memory should be free
        assert!(info.free_bytes > 0, "GPU free should be > 0");
        // Used = total - free
        assert_eq!(info.used_bytes, info.total_bytes - info.free_bytes);
        // Utilization should be between 0 and 1
        assert!(info.utilization >= 0.0 && info.utilization <= 1.0,
            "utilization out of range: {}", info.utilization);
    }

    // ─── MemoryBudget ─────────────────────────────────────────────────────

    const GIB: usize = 1024 * 1024 * 1024;

    fn budget(total: usize, frac: f64, used: usize, reserve: usize) -> MemoryBudget {
        MemoryBudget { total, used_now: used, fraction: frac, activation_reserve: reserve, kv_bytes_override: None, source: BudgetSource::CudaVram }
    }

    #[test]
    fn budget_kv_bytes() {
        let b = budget(6 * GIB, 0.9, GIB, GIB / 2);
        let expected = (6.0 * GIB as f64 * 0.9) as usize - GIB - GIB / 2;
        assert_eq!(b.kv_bytes(), expected);
    }

    #[test]
    fn budget_kv_bytes_override() {
        let b = budget(6 * GIB, 0.9, GIB, GIB / 2);
        let derived = b.kv_bytes();
        let pinned = b.clone().with_kv_bytes_override(Some(12_345_678));
        assert_eq!(pinned.kv_bytes(), 12_345_678);
        // The override applies even when it exceeds the derived budget.
        let big = b.clone().with_kv_bytes_override(Some(100 * GIB));
        assert_eq!(big.kv_bytes(), 100 * GIB);
        assert_eq!(b.clone().with_kv_bytes_override(None).kv_bytes(), derived);
        let s = pinned.split(1_000, 2, None);
        assert_eq!(s.kv_bytes, 12_345_678);
        assert_eq!(s.blocks_per_worker, 12_345_678 / 1_000 / 2);
    }

    #[test]
    fn budget_split_workers() {
        let b = budget(6 * GIB, 0.9, GIB, GIB / 2);
        let bpb = 1_000_000;
        let s = b.split(bpb, 3, None);
        assert_eq!(s.blocks_per_worker, b.kv_bytes() / bpb / 3);
        assert!(3 * s.blocks_per_worker * bpb <= s.kv_bytes);
        assert!(!s.floor_override);
    }

    #[test]
    fn budget_split_with_draft() {
        let b = budget(6 * GIB, 0.9, GIB, GIB / 2);
        let bpb = 1_000_000;
        let s = b.split(bpb, 2, Some(0.15));
        let total = 2 * s.blocks_per_worker * bpb + s.draft_blocks.unwrap() * bpb;
        assert!(total <= s.kv_bytes, "{total} > {}", s.kv_bytes);
    }

    #[test]
    fn budget_floor_warns() {
        let b = budget(GIB, 0.5, 0, 0);
        let s = b.split(100 * 1024 * 1024, 2, None); // ~2 blocks total
        assert_eq!(s.blocks_per_worker, 16);
        assert!(s.floor_override);
    }

    #[test]
    fn budget_used_exceeds_fraction() {
        let b = budget(6 * GIB, 0.5, 4 * GIB, 0);
        assert_eq!(b.kv_bytes(), 0);
        let s = b.split(1_000_000, 1, None);
        assert!(s.floor_override);
        assert_eq!(s.blocks_per_worker, 16);
    }

    #[test]
    fn kv_block_bytes_uses_block_size() {
        let config = test_model_config();
        assert_eq!(kv_block_bytes(&config, 2, 32), 2 * kv_block_bytes(&config, 2, 16));
    }

    #[test]
    fn kv_cap_pure() {
        assert_eq!(offload_kv_blocks(4, 8192, 16), 4 * 512);
        assert_eq!(offload_kv_blocks(1, 17, 16), 2, "partial block rounds up");
        let b = MemoryBudget {
            total: 6 << 30,
            used_now: 1 << 30,
            fraction: 0.9,
            activation_reserve: 256 << 20,
            kv_bytes_override: None,
            source: BudgetSource::CudaVram,
        };
        let bpb = 98_304;
        let plain = b.split(bpb, 1, None);
        let cap = offload_kv_blocks(4, 1024, 16);
        let capped = b.split_capped(bpb, 1, None, Some(cap));
        assert_eq!(capped.blocks_per_worker, plain.blocks_per_worker.min(cap));
        assert_eq!(capped.blocks_per_worker, 256);
        assert!(capped.blocks_per_worker * bpb <= capped.kv_bytes);
        // A cap above the plain split leaves it unchanged; None is the plain split.
        let big = b.split_capped(bpb, 1, None, Some(1 << 30));
        assert_eq!(big.blocks_per_worker, plain.blocks_per_worker);
        assert_eq!(b.split_capped(bpb, 1, None, None).blocks_per_worker, plain.blocks_per_worker);
    }

    #[test]
    fn budget_source_labels() {
        assert_eq!(BudgetSource::CudaVram.label(), "cuda-vram");
        assert_eq!(BudgetSource::MetalWorkingSet.label(), "metal-working-set");
        assert_eq!(BudgetSource::RamHeuristic.label(), "ram-heuristic");
        assert_eq!(MemoryBudget::from_device(&candle_core::Device::Cpu, 0.9, 0).source, BudgetSource::RamHeuristic);
        assert_eq!(metal_memory(&candle_core::Device::Cpu), None);
        assert_eq!(device_allocated_bytes(&candle_core::Device::Cpu), None);
        assert_eq!(device_working_set_bytes(&candle_core::Device::Cpu), None);
        assert_eq!(device_free_bytes(&candle_core::Device::Cpu), None);
    }

    #[test]
    fn metal_budget_pure() {
        // 128 GB-class Mac: 96 GiB working set, 40 GiB of weights, 0.9, 1 GiB reserve.
        let b = metal_budget(96 * GIB, 40 * GIB, 0.9, GIB);
        assert_eq!(b.source, BudgetSource::MetalWorkingSet);
        assert_eq!(b.total, 96 * GIB);
        assert_eq!(b.used_now, 40 * GIB);
        let expected = (96.0 * GIB as f64 * 0.9) as usize - 40 * GIB - GIB;
        assert_eq!(b.kv_bytes(), expected);
        let gib = b.kv_bytes() as f64 / GIB as f64;
        assert!((gib - 45.4).abs() < 0.01, "{gib}");
        // Weights above working_set * fraction -> no KV budget.
        assert_eq!(metal_budget(16 * GIB, 15 * GIB, 0.9, 0).kv_bytes(), 0);
        assert_eq!(metal_budget(16 * GIB, 20 * GIB, 0.9, GIB).kv_bytes(), 0);
        // A zero working set never divides by zero.
        assert_eq!(metal_budget(0, 0, 0.9, 0).total, 1);
    }

    #[test]
    fn split_capped_metal_cap() {
        // Small model on a big Mac: the uncapped split would take tens of GB;
        // the demand cap (max_num_seqs full-length sequences) bounds it.
        let b = metal_budget(96 * GIB, 2 * GIB, 0.9, GIB);
        let bpb = 196_608; // 0.5B-class F16 block
        let plain = b.split(bpb, 1, None);
        assert_eq!(plain.blocks_per_worker, MAX_BLOCKS_PER_WORKER, "uncapped hits the per-worker clamp");
        let cap = offload_kv_blocks(64, 4096, 16);
        let capped = b.split_capped(bpb, 1, None, Some(cap));
        assert_eq!(capped.blocks_per_worker, cap.min(plain.blocks_per_worker));
        assert_eq!(capped.blocks_per_worker, 16_384);
        assert_eq!(capped.kv_bytes, cap * bpb);
        assert!(capped.kv_bytes < plain.kv_bytes);
        // Budget below demand: the cap does not bind.
        let tight = metal_budget(8 * GIB, 6 * GIB, 0.9, GIB);
        let t = tight.split_capped(bpb, 1, None, Some(cap));
        assert_eq!(t.blocks_per_worker, tight.split(bpb, 1, None).blocks_per_worker);
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_memory_reports_working_set() {
        let Some(metal) = crate::serving::testing::metal_test_device() else {
            return;
        };
        // Keep a 64 MiB tensor alive so the allocation is non-zero.
        let n = 64 * 1024 * 1024 / 4;
        let t = candle_core::Tensor::zeros(n, candle_core::DType::F32, &metal).unwrap();
        let (ws, alloc) = metal_memory(&metal).expect("metal_memory on a Metal device");
        let ram = query_system_memory();
        eprintln!(
            "metal working_set={:.2} GiB allocated={:.3} GiB physical_ram={:.2} GiB",
            ws as f64 / GIB as f64,
            alloc as f64 / GIB as f64,
            ram as f64 / GIB as f64,
        );
        assert!(alloc >= 64 * 1024 * 1024, "allocated {alloc}");
        assert!(alloc < ws, "allocated {alloc} >= working set {ws}");
        assert!(ws <= ram, "working set {ws} > RAM {ram}");
        let b = MemoryBudget::from_device(&metal, 0.9, 0);
        assert_eq!(b.source, BudgetSource::MetalWorkingSet);
        assert_eq!(b.total, ws);
        assert_eq!(device_working_set_bytes(&metal), Some(ws));
        assert!(device_allocated_bytes(&metal).unwrap() >= 64 * 1024 * 1024);
        assert_eq!(query_device_memory(&metal), ws);
        let free = device_free_bytes(&metal).unwrap();
        assert!(free < ws && free > 0, "free {free}");
        drop(t);
    }
}
