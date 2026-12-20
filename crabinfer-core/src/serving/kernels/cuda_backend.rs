//! CUDA backend for paged attention operations on NVIDIA GPUs.
//!
//! Uses candle's re-exported `cudarc` (0.19) for GPU management and launches
//! custom CUDA kernels compiled from embedded source at first use.
//! All cudarc types come from `candle_core::cuda_backend::cudarc` to avoid
//! version conflicts with candle's own cudarc dependency.

use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::{DType, Device, Result, Tensor};
use half::{bf16, f16};

use super::backend::{KernelBackend, KvQuantLayer, PagedAttentionConfig};
use crate::serving::quantization::KvQuantMode;
use super::BLOCK_SIZE;

// ─── Embedded CUDA kernel source ──────────────────────────────────────────

const PAGED_ATTENTION_CU: &str = include_str!("paged_attention.cu");

/// Module name used for caching the compiled PTX in candle's CudaDevice.
const MODULE_NAME: &str = "crabinfer_paged_attn";

/// Number of paged-attention NVRTC compiles in this process (17-01 PTX cache).
pub static PAGED_ATTN_NVRTC_COMPILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// ─── CudaBackend ──────────────────────────────────────────────────────────

/// NVIDIA CUDA backend implementing `KernelBackend`.
///
/// Uses candle's `CudaDevice` for kernel compilation, loading, and launch.
/// CUDA source is compiled to PTX at construction time via NVRTC.
pub struct CudaBackend {
    device: candle_core::CudaDevice,
    /// Pre-compiled PTX from the paged attention CUDA source.
    compiled_ptx: String,
}

impl CudaBackend {
    /// Create a new CUDA backend, optionally sharing a `candle_core::Device`.
    ///
    /// If `shared_device` is `Some(Device::Cuda(..))`, the backend reuses that
    /// CUDA context so kernels run on the same device as model tensors.
    /// Otherwise, opens a new CUDA device at `ordinal`.
    ///
    /// Compiles the embedded CUDA kernels to PTX using NVRTC at construction time.
    pub fn new_with_device(shared_device: Option<&Device>, ordinal: usize) -> std::result::Result<Self, String> {
        let device = if let Some(Device::Cuda(cuda_dev)) = shared_device {
            cuda_dev.clone()
        } else {
            candle_core::CudaDevice::new_with_stream(ordinal)
                .map_err(|e| format!("failed to open CUDA device {ordinal}: {e}"))?
        };

        // Compile CUDA source to PTX using NVRTC.
        // We need to pass the CUDA include path for headers like cuda_fp16.h.
        let cuda_include = find_cuda_include_dir();
        let include_flag = format!("-I{cuda_include}");
        let mut options = vec![include_flag];
        // Target the actual device architecture. Without this NVRTC defaults to an old
        // virtual arch where fp16 intrinsics like `__hmul` are undefined.
        if let Some((major, minor)) = device_compute_capability(&device) {
            options.push(format!("--gpu-architecture=compute_{major}{minor}"));
        }
        let opts = candle_core::cuda_backend::cudarc::nvrtc::CompileOptions {
            use_fast_math: Some(true),
            options,
            ..Default::default()
        };
        // NVRTC runs once per process and option set (17-01: reloads after an
        // unload skip the compile). The options only vary by device arch.
        static PAGED_ATTN_PTX: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<Vec<String>, String>>> =
            std::sync::OnceLock::new();
        let cache = PAGED_ATTN_PTX.get_or_init(Default::default);
        let key = opts.options.clone();
        let cached = cache.lock().unwrap_or_else(|p| p.into_inner()).get(&key).cloned();
        let compiled_ptx = match cached {
            Some(src) => src,
            None => {
                let ptx = candle_core::cuda_backend::cudarc::nvrtc::safe::compile_ptx_with_opts(
                    PAGED_ATTENTION_CU,
                    opts,
                )
                .map_err(|e| format!("failed to compile CUDA kernels: {e}"))?;
                PAGED_ATTN_NVRTC_COMPILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Extract compiled PTX text so it can be loaded by candle's module system.
                // `to_src()` converts the NVRTC-compiled image into a PTX source string.
                let src = ptx.to_src();
                cache.lock().unwrap_or_else(|p| p.into_inner()).insert(key, src.clone());
                src
            }
        };

        // Log available kernel entry points for debugging
        let entries: Vec<&str> = compiled_ptx
            .lines()
            .filter(|l| l.contains(".entry"))
            .map(|l| l.trim())
            .collect();
        tracing::info!("CUDA PTX compiled: {} bytes, {} entry points", compiled_ptx.len(), entries.len());
        for entry in &entries {
            tracing::debug!("  PTX entry: {entry}");
        }

        Ok(Self {
            device,
            compiled_ptx,
        })
    }

    /// Create a new CUDA backend on the given device ordinal (usually 0).
    pub fn new(ordinal: usize) -> std::result::Result<Self, String> {
        Self::new_with_device(None, ordinal)
    }

    /// Get a CudaFunc for the named kernel, loading from pre-compiled PTX.
    fn get_func(&self, func_name: &str) -> Result<candle_core::cuda_backend::CudaFunc> {
        self.device
            .get_or_load_custom_func(func_name, MODULE_NAME, &self.compiled_ptx)
            .map_err(|e| {
                tracing::error!("Failed to load CUDA kernel '{func_name}' from module '{MODULE_NAME}': {e}");
                e
            })
    }
}

/// Query the (major, minor) compute capability of a CUDA device.
pub(crate) fn device_compute_capability(device: &candle_core::CudaDevice) -> Option<(i32, i32)> {
    use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute;
    let ctx = device.cuda_stream().context().clone();
    let major = ctx
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .ok()?;
    let minor = ctx
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .ok()?;
    Some((major, minor))
}

/// Find the CUDA toolkit include directory for NVRTC compilation.
///
/// Searches: `$CUDA_HOME/include`, `/usr/local/cuda/include`, and
/// versioned paths like `/usr/local/cuda-12.0/include`.
fn find_cuda_include_dir() -> String {
    // 1. CUDA_HOME environment variable
    if let Ok(home) = std::env::var("CUDA_HOME") {
        let p = format!("{home}/include");
        if std::path::Path::new(&p).join("cuda_fp16.h").exists() {
            return p;
        }
    }
    // 2. Common paths
    for candidate in &[
        "/usr/local/cuda/include",
        "/usr/local/cuda-12.0/include",
        "/usr/local/cuda-12/include",
        "/usr/local/cuda-12.2/include",
        "/usr/local/cuda-11.8/include",
        "/opt/cuda/include",
    ] {
        if std::path::Path::new(candidate)
            .join("cuda_fp16.h")
            .exists()
        {
            return candidate.to_string();
        }
    }
    // Fallback — NVRTC may find it via its own search
    "/usr/local/cuda/include".to_string()
}

/// Helper to extract CudaStorage from a tensor's storage guard.
fn as_cuda(
    storage: &candle_core::Storage,
) -> Result<&candle_core::cuda_backend::CudaStorage> {
    match storage {
        candle_core::Storage::Cuda(s) => Ok(s),
        _ => candle_core::bail!("expected CUDA tensor"),
    }
}

/// Launch paged_attention kernel for a specific float type.
///
/// Generic over `T` (f32 or f16) to handle typed CUDA slice access.
fn launch_paged_attention<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + candle_core::cuda_backend::CudaDType>(
    func: candle_core::cuda_backend::CudaFunc,
    cfg: LaunchConfig,
    output: &Tensor,
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    num_kv_heads: i32,
    scale: f32,
    max_blocks: i32,
    q_stride: i32,
    kv_block_stride: i32,
    kv_head_stride: i32,
    head_size: i32,
    block_size: i32,
) -> Result<()> {
    let (o_st, o_lay) = output.storage_and_layout();
    let (q_st, q_lay) = query.storage_and_layout();
    let (kc_st, kc_lay) = key_cache.storage_and_layout();
    let (vc_st, vc_lay) = value_cache.storage_and_layout();
    let (bt_st, bt_lay) = block_tables.storage_and_layout();
    let (cl_st, cl_lay) = context_lens.storage_and_layout();

    let o_slice = as_cuda(&o_st)?.as_cuda_slice::<T>()?;
    let q_slice = as_cuda(&q_st)?.as_cuda_slice::<T>()?;
    let kc_slice = as_cuda(&kc_st)?.as_cuda_slice::<T>()?;
    let vc_slice = as_cuda(&vc_st)?.as_cuda_slice::<T>()?;
    let bt_slice = as_cuda(&bt_st)?.as_cuda_slice::<i32>()?;
    let cl_slice = as_cuda(&cl_st)?.as_cuda_slice::<i32>()?;

    let o_view = o_slice.slice(o_lay.start_offset()..);
    let q_view = q_slice.slice(q_lay.start_offset()..);
    let kc_view = kc_slice.slice(kc_lay.start_offset()..);
    let vc_view = vc_slice.slice(vc_lay.start_offset()..);
    let bt_view = bt_slice.slice(bt_lay.start_offset()..);
    let cl_view = cl_slice.slice(cl_lay.start_offset()..);

    let mut builder = func.builder();
    builder.arg(&o_view);
    builder.arg(&q_view);
    builder.arg(&kc_view);
    builder.arg(&vc_view);
    builder.arg(&bt_view);
    builder.arg(&cl_view);
    builder.arg(&num_kv_heads);
    builder.arg(&scale);
    builder.arg(&max_blocks);
    builder.arg(&q_stride);
    builder.arg(&kv_block_stride);
    builder.arg(&kv_head_stride);
    builder.arg(&head_size);
    builder.arg(&block_size);

    unsafe {
        builder
            .launch(cfg)
            .map_err(|e| candle_core::Error::Msg(format!("CUDA launch paged_attention: {e}")))?;
    }
    Ok(())
}

/// Launch reshape_and_cache kernel for a specific float type.
fn launch_reshape_and_cache<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + candle_core::cuda_backend::CudaDType>(
    func: candle_core::cuda_backend::CudaFunc,
    cfg: LaunchConfig,
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
    key_stride: i32,
    value_stride: i32,
    num_heads: i32,
    head_size: i32,
    block_size: i32,
    x: i32,
) -> Result<()> {
    let (k_st, k_lay) = key.storage_and_layout();
    let (v_st, v_lay) = value.storage_and_layout();
    let (kc_st, kc_lay) = key_cache.storage_and_layout();
    let (vc_st, vc_lay) = value_cache.storage_and_layout();
    let (sm_st, sm_lay) = slot_mapping.storage_and_layout();

    let k_slice = as_cuda(&k_st)?.as_cuda_slice::<T>()?;
    let v_slice = as_cuda(&v_st)?.as_cuda_slice::<T>()?;
    let kc_slice = as_cuda(&kc_st)?.as_cuda_slice::<T>()?;
    let vc_slice = as_cuda(&vc_st)?.as_cuda_slice::<T>()?;
    let sm_slice = as_cuda(&sm_st)?.as_cuda_slice::<i32>()?;

    let k_view = k_slice.slice(k_lay.start_offset()..);
    let v_view = v_slice.slice(v_lay.start_offset()..);
    let kc_view = kc_slice.slice(kc_lay.start_offset()..);
    let vc_view = vc_slice.slice(vc_lay.start_offset()..);
    let sm_view = sm_slice.slice(sm_lay.start_offset()..);

    let mut builder = func.builder();
    builder.arg(&k_view);
    builder.arg(&v_view);
    builder.arg(&kc_view);
    builder.arg(&vc_view);
    builder.arg(&sm_view);
    builder.arg(&key_stride);
    builder.arg(&value_stride);
    builder.arg(&num_heads);
    builder.arg(&head_size);
    builder.arg(&block_size);
    builder.arg(&x);

    unsafe {
        builder.launch(cfg).map_err(|e| {
            candle_core::Error::Msg(format!("CUDA launch reshape_and_cache: {e}"))
        })?;
    }
    Ok(())
}

/// Launch copy_blocks kernel for a specific float type.
fn launch_copy_blocks<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + candle_core::cuda_backend::CudaDType>(
    func: candle_core::cuda_backend::CudaFunc,
    cfg: LaunchConfig,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_mapping: &Tensor,
    numel: i32,
) -> Result<()> {
    let (kc_st, kc_lay) = key_cache.storage_and_layout();
    let (vc_st, vc_lay) = value_cache.storage_and_layout();
    let (bm_st, bm_lay) = block_mapping.storage_and_layout();

    let kc_slice = as_cuda(&kc_st)?.as_cuda_slice::<T>()?;
    let vc_slice = as_cuda(&vc_st)?.as_cuda_slice::<T>()?;
    let bm_slice = as_cuda(&bm_st)?.as_cuda_slice::<i32>()?;

    let kc_view = kc_slice.slice(kc_lay.start_offset()..);
    let vc_view = vc_slice.slice(vc_lay.start_offset()..);
    let bm_view = bm_slice.slice(bm_lay.start_offset()..);

    let mut builder = func.builder();
    builder.arg(&kc_view);
    builder.arg(&vc_view);
    builder.arg(&bm_view);
    builder.arg(&numel);

    unsafe {
        builder
            .launch(cfg)
            .map_err(|e| candle_core::Error::Msg(format!("CUDA launch copy_blocks: {e}")))?;
    }
    Ok(())
}

/// Launch a single-plane `copy_blocks_plane_*` kernel (13-08).
fn launch_copy_plane<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + candle_core::cuda_backend::CudaDType>(
    func: candle_core::cuda_backend::CudaFunc,
    cfg: LaunchConfig,
    plane: &Tensor,
    block_mapping: &Tensor,
    numel: i32,
) -> Result<()> {
    let (p_st, p_lay) = plane.storage_and_layout();
    let (bm_st, bm_lay) = block_mapping.storage_and_layout();
    let p = as_cuda(&p_st)?.as_cuda_slice::<T>()?;
    let bm = as_cuda(&bm_st)?.as_cuda_slice::<i32>()?;
    let p_view = p.slice(p_lay.start_offset()..);
    let bm_view = bm.slice(bm_lay.start_offset()..);
    let mut builder = func.builder();
    builder.arg(&p_view);
    builder.arg(&bm_view);
    builder.arg(&numel);
    unsafe { builder.launch(cfg) }
        .map_err(|e| candle_core::Error::Msg(format!("CUDA launch copy_blocks_plane: {e}")))?;
    Ok(())
}

impl KernelBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn paged_attention(
        &self,
        output: &Tensor,
        query: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        config: &PagedAttentionConfig,
    ) -> Result<()> {
        if key_cache.dtype() == DType::U8 {
            candle_core::bail!("quantized cache passed to float kernel ({}); use the *_quant methods", self.name())
        }
        let num_seqs = query.dims()[0];
        let num_heads = query.dims()[1];
        let head_size = config.head_size;
        let num_kv_heads = config.num_kv_heads;
        let max_blocks_per_seq = block_tables.dims()[1];

        let func_name = match query.dtype() {
            DType::F32 => "paged_attention_v1_f32",
            DType::F16 => "paged_attention_v1_f16",
            DType::BF16 => "paged_attention_v1_bf16",
            d => candle_core::bail!("paged_attention: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, num_seqs as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let arg_num_kv_heads = num_kv_heads as i32;
        let arg_scale = config.scale;
        let arg_max_blocks = max_blocks_per_seq as i32;
        let arg_q_stride = (num_heads * head_size) as i32;
        let arg_kv_block_stride = (num_kv_heads * head_size * BLOCK_SIZE) as i32;
        let arg_kv_head_stride = (head_size * BLOCK_SIZE) as i32;
        let arg_head_size = head_size as i32;
        let arg_block_size = BLOCK_SIZE as i32;

        match query.dtype() {
            DType::F32 => launch_paged_attention::<f32>(
                func, cfg, output, query, key_cache, value_cache, block_tables, context_lens,
                arg_num_kv_heads, arg_scale, arg_max_blocks, arg_q_stride,
                arg_kv_block_stride, arg_kv_head_stride, arg_head_size, arg_block_size,
            ),
            DType::F16 => launch_paged_attention::<f16>(
                func, cfg, output, query, key_cache, value_cache, block_tables, context_lens,
                arg_num_kv_heads, arg_scale, arg_max_blocks, arg_q_stride,
                arg_kv_block_stride, arg_kv_head_stride, arg_head_size, arg_block_size,
            ),
            DType::BF16 => launch_paged_attention::<bf16>(
                func, cfg, output, query, key_cache, value_cache, block_tables, context_lens,
                arg_num_kv_heads, arg_scale, arg_max_blocks, arg_q_stride,
                arg_kv_block_stride, arg_kv_head_stride, arg_head_size, arg_block_size,
            ),
            d => candle_core::bail!("paged_attention: unsupported dtype {d:?}"),
        }
    }

    fn reshape_and_cache(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<()> {
        if key_cache.dtype() == DType::U8 {
            candle_core::bail!("quantized cache passed to float kernel ({}); use the *_quant methods", self.name())
        }
        let dims = key.dims();
        let num_tokens = dims[0];
        let num_heads = dims[1];
        let head_size = dims[2];
        let dtype_bytes = key.dtype().size_in_bytes();

        let func_name = match key.dtype() {
            DType::F32 => "reshape_and_cache_f32",
            DType::F16 => "reshape_and_cache_f16",
            DType::BF16 => "reshape_and_cache_bf16",
            d => candle_core::bail!("reshape_and_cache: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        let threads_per_block = (num_heads * head_size).min(512) as u32;
        let cfg = LaunchConfig {
            grid_dim: (num_tokens as u32, 1, 1),
            block_dim: (threads_per_block, 1, 1),
            shared_mem_bytes: 0,
        };

        let arg_key_stride = (num_heads * head_size) as i32;
        let arg_value_stride = arg_key_stride;
        let arg_num_heads = num_heads as i32;
        let arg_head_size = head_size as i32;
        let arg_block_size = BLOCK_SIZE as i32;
        let arg_x = (16 / dtype_bytes) as i32;

        match key.dtype() {
            DType::F32 => launch_reshape_and_cache::<f32>(
                func, cfg, key, value, key_cache, value_cache, slot_mapping,
                arg_key_stride, arg_value_stride, arg_num_heads, arg_head_size,
                arg_block_size, arg_x,
            ),
            DType::F16 => launch_reshape_and_cache::<f16>(
                func, cfg, key, value, key_cache, value_cache, slot_mapping,
                arg_key_stride, arg_value_stride, arg_num_heads, arg_head_size,
                arg_block_size, arg_x,
            ),
            DType::BF16 => launch_reshape_and_cache::<bf16>(
                func, cfg, key, value, key_cache, value_cache, slot_mapping,
                arg_key_stride, arg_value_stride, arg_num_heads, arg_head_size,
                arg_block_size, arg_x,
            ),
            d => candle_core::bail!("reshape_and_cache: unsupported dtype {d:?}"),
        }
    }

    fn copy_blocks(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_mapping: &Tensor,
        numel_per_block: usize,
    ) -> Result<()> {
        let num_pairs = block_mapping.dims()[0] / 2;
        if num_pairs == 0 {
            return Ok(());
        }

        let func_name = match key_cache.dtype() {
            DType::F32 => "copy_blocks_f32",
            DType::F16 => "copy_blocks_f16",
            DType::BF16 => "copy_blocks_bf16",
            d => candle_core::bail!("copy_blocks: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        let threads_per_block = numel_per_block.min(1024) as u32;
        let cfg = LaunchConfig {
            grid_dim: (num_pairs as u32, 1, 1),
            block_dim: (threads_per_block, 1, 1),
            shared_mem_bytes: 0,
        };

        let arg_numel = numel_per_block as i32;

        match key_cache.dtype() {
            DType::F32 => launch_copy_blocks::<f32>(
                func, cfg, key_cache, value_cache, block_mapping, arg_numel,
            ),
            DType::F16 => launch_copy_blocks::<f16>(
                func, cfg, key_cache, value_cache, block_mapping, arg_numel,
            ),
            DType::BF16 => launch_copy_blocks::<bf16>(
                func, cfg, key_cache, value_cache, block_mapping, arg_numel,
            ),
            d => candle_core::bail!("copy_blocks: unsupported dtype {d:?}"),
        }
    }

    fn allocate_kv_caches(
        &self,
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

    fn marlin_gemm(
        &self,
        input: &Tensor,
        qweight_marlin: &Tensor,
        scales: &Tensor,
        qzeros: &Tensor,
        group_size: usize,
    ) -> Result<Tensor> {
        self.marlin_gemm_impl(input, qweight_marlin, scales, qzeros, group_size)
    }

    fn moe_w4a16_indexed(
        &self,
        input: &Tensor,
        qweight_marlin: &Tensor,
        scales: &Tensor,
        qzeros: &Tensor,
        expert_of_row: &Tensor,
        row_w: Option<&Tensor>,
        in_div: usize,
        group_size: usize,
    ) -> Result<Tensor> {
        self.moe_w4a16_indexed_impl(input, qweight_marlin, scales, qzeros, expert_of_row, row_w, in_div, group_size)
    }

    fn embedding(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let (vocab, hidden) = table.dims2()?;
        let fallback = ids.dtype() != DType::I64
            || ids.rank() != 1
            || !ids.is_contiguous()
            || !table.is_contiguous()
            || !matches!(table.dtype(), DType::F32 | DType::F16 | DType::BF16);
        if fallback {
            return table.index_select(ids, 0);
        }
        let n = ids.dims1()?;
        let output = Tensor::zeros((n, hidden), table.dtype(), table.device())?;
        if n == 0 {
            return Ok(output);
        }
        let func_name = match table.dtype() {
            DType::F32 => "embedding_gather_f32",
            DType::F16 => "embedding_gather_f16",
            DType::BF16 => "embedding_gather_bf16",
            _ => unreachable!(),
        };
        let func = self.get_func(func_name)?;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: ((hidden as u32).min(256), 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let (o_st, _) = output.storage_and_layout();
            let (t_st, t_lay) = table.storage_and_layout();
            let (i_st, i_lay) = ids.storage_and_layout();
            let o_cuda = as_cuda(&o_st)?;
            let t_cuda = as_cuda(&t_st)?;
            let i_cuda = as_cuda(&i_st)?;
            let ids_slice = i_cuda.as_cuda_slice::<i64>()?;
            let ids_view = ids_slice.slice(i_lay.start_offset()..);
            let arg_hidden = hidden as i32;
            let arg_vocab = vocab as i64;
            macro_rules! launch {
                ($t:ty) => {{
                    let t_slice = t_cuda.as_cuda_slice::<$t>()?;
                    let t_view = t_slice.slice(t_lay.start_offset()..);
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<$t>()?);
                    builder.arg(&t_view);
                    builder.arg(&ids_view);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_vocab);
                    unsafe { builder.launch(cfg) }.map_err(|e| {
                        candle_core::Error::Msg(format!("{func_name} launch: {e}"))
                    })?;
                }};
            }
            match table.dtype() {
                DType::F32 => launch!(f32),
                DType::F16 => launch!(f16),
                DType::BF16 => launch!(bf16),
                _ => unreachable!(),
            }
        }
        Ok(output)
    }

    fn bias_add(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let fallback = x.rank() != 2
            || bias.rank() != 1
            || x.dtype() != bias.dtype()
            || x.dims()[1] != bias.dims()[0]
            || !x.is_contiguous()
            || !bias.is_contiguous()
            || !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16);
        if fallback {
            return x.broadcast_add(bias);
        }
        let total = x.elem_count();
        let n = bias.dims()[0];
        let output = Tensor::zeros(x.shape(), x.dtype(), x.device())?;
        if total == 0 {
            return Ok(output);
        }
        let func_name = match x.dtype() {
            DType::F32 => "bias_add_f32",
            DType::F16 => "bias_add_f16",
            DType::BF16 => "bias_add_bf16",
            _ => unreachable!(),
        };
        let func = self.get_func(func_name)?;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (((total as u32) + threads - 1) / threads, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let (o_st, _) = output.storage_and_layout();
            let (x_st, x_lay) = x.storage_and_layout();
            let (b_st, b_lay) = bias.storage_and_layout();
            let o_cuda = as_cuda(&o_st)?;
            let x_cuda = as_cuda(&x_st)?;
            let b_cuda = as_cuda(&b_st)?;
            let arg_total = total as i32;
            let arg_n = n as i32;
            macro_rules! launch {
                ($t:ty) => {{
                    let xs = x_cuda.as_cuda_slice::<$t>()?;
                    let x_view = xs.slice(x_lay.start_offset()..);
                    let bs = b_cuda.as_cuda_slice::<$t>()?;
                    let b_view = bs.slice(b_lay.start_offset()..);
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<$t>()?);
                    builder.arg(&x_view);
                    builder.arg(&b_view);
                    builder.arg(&arg_total);
                    builder.arg(&arg_n);
                    unsafe { builder.launch(cfg) }.map_err(|e| {
                        candle_core::Error::Msg(format!("{func_name} launch: {e}"))
                    })?;
                }};
            }
            match x.dtype() {
                DType::F32 => launch!(f32),
                DType::F16 => launch!(f16),
                DType::BF16 => launch!(bf16),
                _ => unreachable!(),
            }
        }
        Ok(output)
    }

    fn fused_silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        let total_elements = gate.elem_count();
        let output = Tensor::zeros(gate.shape(), gate.dtype(), gate.device())?;

        let func_name = match gate.dtype() {
            DType::F32 => "fused_silu_mul_f32",
            DType::F16 => "fused_silu_mul_f16",
            DType::BF16 => "fused_silu_mul_bf16",
            d => candle_core::bail!("fused_silu_mul: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        let threads = 256u32;
        let blocks = ((total_elements as u32) + threads - 1) / threads;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };

        {
            let (o_st, _) = output.storage_and_layout();
            let (g_st, _) = gate.storage_and_layout();
            let (u_st, _) = up.storage_and_layout();
            let o_cuda = as_cuda(&o_st)?;
            let g_cuda = as_cuda(&g_st)?;
            let u_cuda = as_cuda(&u_st)?;
            let arg_total = total_elements as i32;

            match gate.dtype() {
                DType::F32 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(g_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(u_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_total);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_silu_mul_f32 launch: {e}")))?;
                }
                DType::F16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(g_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(u_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(&arg_total);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_silu_mul_f16 launch: {e}")))?;
                }
                DType::BF16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(g_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(u_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(&arg_total);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_silu_mul_bf16 launch: {e}")))?;
                }
                _ => unreachable!(),
            }
        }

        Ok(output)
    }

    fn fused_rope(
        &self,
        x: &Tensor,
        positions: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        num_heads: usize,
        head_size: usize,
        rope_dim: usize,
        style: super::RopeStyle,
    ) -> Result<Tensor> {
        let total_tokens = x.dims()[0];
        let half_rope = rope_dim / 2;

        // We need contiguous data to write in-place. Clone to get an owned copy.
        let output = x.contiguous()?.copy()?;

        let func_name = match x.dtype() {
            DType::F32 => "fused_rope_f32",
            DType::F16 => "fused_rope_f16",
            DType::BF16 => "fused_rope_bf16",
            d => candle_core::bail!("fused_rope: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        // Positions should be U32 — the CUDA kernel accepts unsigned int*.
        let positions_u32 = if positions.dtype() != candle_core::DType::U32 {
            positions.to_dtype(candle_core::DType::U32)?
        } else {
            positions.contiguous()?
        };

        let threads_x = half_rope.min(256) as u32;
        let blocks_x = ((half_rope as u32) + threads_x - 1) / threads_x;
        let cfg = LaunchConfig {
            grid_dim: (blocks_x, num_heads as u32, total_tokens as u32),
            block_dim: (threads_x, 1, 1),
            shared_mem_bytes: 0,
        };

        // Get raw CUDA slices
        {
            let (o_st, _) = output.storage_and_layout();
            let (p_st, _) = positions_u32.storage_and_layout();
            let (c_st, _) = cos.storage_and_layout();
            let (s_st, _) = sin.storage_and_layout();

            let o_cuda = as_cuda(&o_st)?;
            let p_cuda = as_cuda(&p_st)?;
            let c_cuda = as_cuda(&c_st)?;
            let s_cuda = as_cuda(&s_st)?;

            let pos_slice = p_cuda.as_cuda_slice::<u32>()?;
            let cos_slice = c_cuda.as_cuda_slice::<f32>()?;
            let sin_slice = s_cuda.as_cuda_slice::<f32>()?;

            let arg_num_heads = num_heads as i32;
            let arg_head_size = head_size as i32;
            let arg_rope_dim = rope_dim as i32;
            let arg_neox: i32 = i32::from(style == super::RopeStyle::Neox);

            match x.dtype() {
                DType::F32 => {
                    let x_slice = o_cuda.as_cuda_slice::<f32>()?;
                    let mut builder = func.builder();
                    builder.arg(x_slice);
                    builder.arg(pos_slice);
                    builder.arg(cos_slice);
                    builder.arg(sin_slice);
                    builder.arg(&arg_num_heads);
                    builder.arg(&arg_head_size);
                    builder.arg(&arg_rope_dim);
                    builder.arg(&arg_neox);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_rope_f32 launch: {e}")))?;
                }
                DType::F16 => {
                    let x_slice = o_cuda.as_cuda_slice::<f16>()?;
                    let mut builder = func.builder();
                    builder.arg(x_slice);
                    builder.arg(pos_slice);
                    builder.arg(cos_slice);
                    builder.arg(sin_slice);
                    builder.arg(&arg_num_heads);
                    builder.arg(&arg_head_size);
                    builder.arg(&arg_rope_dim);
                    builder.arg(&arg_neox);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_rope_f16 launch: {e}")))?;
                }
                DType::BF16 => {
                    let x_slice = o_cuda.as_cuda_slice::<bf16>()?;
                    let mut builder = func.builder();
                    builder.arg(x_slice);
                    builder.arg(pos_slice);
                    builder.arg(cos_slice);
                    builder.arg(sin_slice);
                    builder.arg(&arg_num_heads);
                    builder.arg(&arg_head_size);
                    builder.arg(&arg_rope_dim);
                    builder.arg(&arg_neox);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_rope_bf16 launch: {e}")))?;
                }
                _ => unreachable!(),
            }
        }

        Ok(output)
    }

    fn fused_rmsnorm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let dims = x.dims();
        if dims.len() != 2 {
            candle_core::bail!("fused_rmsnorm: expected 2D input, got {:?}", dims);
        }
        let num_rows = dims[0];
        let hidden_size = dims[1];

        let output = Tensor::zeros(x.shape(), x.dtype(), x.device())?;

        let func_name = match x.dtype() {
            DType::F32 => "fused_rmsnorm_f32",
            DType::F16 => "fused_rmsnorm_f16",
            DType::BF16 => "fused_rmsnorm_bf16",
            d => candle_core::bail!("fused_rmsnorm: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        // One block per row, threads cooperate on the reduction.
        // Use min(hidden_size, 1024) threads, rounded to next power of 2 for tree reduction.
        let threads = (hidden_size as u32).min(1024).next_power_of_two();
        let cfg = LaunchConfig {
            grid_dim: (num_rows as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: threads * 4, // float per thread for reduction
        };

        // Weight must be F32 for the kernel
        let weight_f32 = weight.to_dtype(DType::F32)?;

        {
            let (o_st, _) = output.storage_and_layout();
            let (x_st, _) = x.storage_and_layout();
            let (w_st, _) = weight_f32.storage_and_layout();
            let o_cuda = as_cuda(&o_st)?;
            let x_cuda = as_cuda(&x_st)?;
            let w_cuda = as_cuda(&w_st)?;
            let arg_hidden = hidden_size as i32;
            let arg_eps = eps;

            match x.dtype() {
                DType::F32 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(x_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(w_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_rmsnorm_f32 launch: {e}")))?;
                }
                DType::F16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(x_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(w_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_rmsnorm_f16 launch: {e}")))?;
                }
                DType::BF16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(x_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(w_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_rmsnorm_bf16 launch: {e}")))?;
                }
                _ => unreachable!(),
            }
        }

        Ok(output)
    }

    fn fused_add_rmsnorm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor)> {
        let dims = x.dims();
        if dims.len() != 2 {
            candle_core::bail!("fused_add_rmsnorm: expected 2D input, got {:?}", dims);
        }
        let num_rows = dims[0];
        let hidden_size = dims[1];

        // x_buf will be modified in-place: x_buf = x + residual
        // output gets the normalized result
        let x_buf = x.copy()?;
        let output = Tensor::zeros(x.shape(), x.dtype(), x.device())?;

        let func_name = match x.dtype() {
            DType::F32 => "fused_add_rmsnorm_f32",
            DType::F16 => "fused_add_rmsnorm_f16",
            DType::BF16 => "fused_add_rmsnorm_bf16",
            d => candle_core::bail!("fused_add_rmsnorm: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        let threads = (hidden_size as u32).min(1024).next_power_of_two();
        let cfg = LaunchConfig {
            grid_dim: (num_rows as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: threads * 4,
        };

        let weight_f32 = weight.to_dtype(DType::F32)?;

        {
            let (o_st, _) = output.storage_and_layout();
            let (xb_st, _) = x_buf.storage_and_layout();
            let (r_st, _) = residual.storage_and_layout();
            let (w_st, _) = weight_f32.storage_and_layout();
            let o_cuda = as_cuda(&o_st)?;
            let xb_cuda = as_cuda(&xb_st)?;
            let r_cuda = as_cuda(&r_st)?;
            let w_cuda = as_cuda(&w_st)?;
            let arg_hidden = hidden_size as i32;
            let arg_eps = eps;

            match x.dtype() {
                DType::F32 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(xb_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(r_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(w_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_add_rmsnorm_f32 launch: {e}")))?;
                }
                DType::F16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(xb_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(r_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(w_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_add_rmsnorm_f16 launch: {e}")))?;
                }
                DType::BF16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(xb_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(r_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(w_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_add_rmsnorm_bf16 launch: {e}")))?;
                }
                _ => unreachable!(),
            }
        }

        Ok((output, x_buf))
    }

    fn fused_layernorm_linear(
        &self,
        x: &Tensor,
        norm_weight: &Tensor,
        eps: f32,
        linear_weight: &Tensor,
    ) -> Result<Tensor> {
        let dims = x.dims();
        if dims.len() != 2 {
            candle_core::bail!("fused_layernorm_linear: expected 2D input, got {:?}", dims);
        }
        let num_rows = dims[0];
        let hidden_size = dims[1];

        let lw_dims = linear_weight.dims();
        if lw_dims.len() != 2 || lw_dims[1] != hidden_size {
            candle_core::bail!(
                "fused_layernorm_linear: linear_weight shape mismatch: {:?} vs hidden_size={}",
                lw_dims,
                hidden_size
            );
        }
        let out_features = lw_dims[0];

        // For large hidden_size or non-F16 weights, fall back to unfused path.
        // The fused kernel targets the common case of moderate hidden_size.
        if hidden_size > 256 * 4 || !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            let normed = candle_nn::ops::rms_norm(x, norm_weight, eps)?;
            return normed.matmul(&linear_weight.t()?);
        }

        let output = Tensor::zeros(&[num_rows, out_features], x.dtype(), x.device())?;

        let func_name = match x.dtype() {
            DType::F32 => "fused_layernorm_linear_f32",
            DType::F16 => "fused_layernorm_linear_f16",
            DType::BF16 => "fused_layernorm_linear_bf16",
            d => candle_core::bail!("fused_layernorm_linear: unsupported dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (num_rows as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: threads * 4,
        };

        // Norm weight must be F32 for the kernel
        let weight_f32 = norm_weight.to_dtype(DType::F32)?;
        // Linear weight must match x's dtype
        let lw = linear_weight.to_dtype(x.dtype())?;

        {
            let (o_st, _) = output.storage_and_layout();
            let (x_st, _) = x.storage_and_layout();
            let (nw_st, _) = weight_f32.storage_and_layout();
            let (lw_st, _) = lw.storage_and_layout();
            let o_cuda = as_cuda(&o_st)?;
            let x_cuda = as_cuda(&x_st)?;
            let nw_cuda = as_cuda(&nw_st)?;
            let lw_cuda = as_cuda(&lw_st)?;
            let arg_hidden = hidden_size as i32;
            let arg_out = out_features as i32;
            let arg_eps = eps;

            match x.dtype() {
                DType::F32 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(x_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(nw_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(lw_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_out);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_layernorm_linear_f32 launch: {e}")))?;
                }
                DType::F16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(x_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(nw_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(lw_cuda.as_cuda_slice::<f16>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_out);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_layernorm_linear_f16 launch: {e}")))?;
                }
                DType::BF16 => {
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(x_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(nw_cuda.as_cuda_slice::<f32>()?);
                    builder.arg(lw_cuda.as_cuda_slice::<bf16>()?);
                    builder.arg(&arg_hidden);
                    builder.arg(&arg_out);
                    builder.arg(&arg_eps);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("fused_layernorm_linear_bf16 launch: {e}")))?;
                }
                _ => unreachable!(),
            }
        }

        Ok(output)
    }

    fn gather_kv(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_table: &Tensor,
        ctx_lens: &[usize],
        num_kv_heads: usize,
        head_size: usize,
        block_size: usize,
        out_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        if key_cache.dtype() == DType::U8 {
            candle_core::bail!("quantized cache passed to float kernel ({}); use the *_quant methods", self.name())
        }
        let cache_dtype = key_cache.dtype();
        let func_name = match cache_dtype {
            DType::F32 => "gather_kv_f32",
            DType::F16 => "gather_kv_f16",
            DType::BF16 => "gather_kv_bf16",
            d => candle_core::bail!("gather_kv: unsupported cache dtype {d:?}"),
        };
        if !key_cache.is_contiguous() || !value_cache.is_contiguous() {
            candle_core::bail!("gather_kv: caches must be contiguous");
        }
        let dev = key_cache.device();
        let total: usize = ctx_lens.iter().sum();
        let k_out = Tensor::zeros((total, num_kv_heads, head_size), cache_dtype, dev)?;
        let v_out = Tensor::zeros((total, num_kv_heads, head_size), cache_dtype, dev)?;
        if total == 0 {
            return Ok((k_out.to_dtype(out_dtype)?, v_out.to_dtype(out_dtype)?));
        }

        // Host-side token -> (seq, pos) map; small uploads, no device sync.
        let mut tok_seq = Vec::with_capacity(total);
        let mut tok_pos = Vec::with_capacity(total);
        for (s, &n) in ctx_lens.iter().enumerate() {
            for t in 0..n {
                tok_seq.push(s as i32);
                tok_pos.push(t as i32);
            }
        }
        let tok_seq = Tensor::from_vec(tok_seq, total, dev)?;
        let tok_pos = Tensor::from_vec(tok_pos, total, dev)?;
        let block_table = if block_table.dtype() == DType::I32 {
            block_table.contiguous()?
        } else {
            block_table.to_dtype(DType::I32)?.contiguous()?
        };
        let bt_stride = if block_table.rank() == 2 { block_table.dims()[1] } else { block_table.elem_count() };

        let func = self.get_func(func_name)?;
        let n = num_kv_heads * head_size;
        let cfg = LaunchConfig {
            grid_dim: (total as u32, 1, 1),
            block_dim: (n.min(1024) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let arg_bt_stride = bt_stride as i32;
        let arg_hkv = num_kv_heads as i32;
        let arg_hs = head_size as i32;
        let arg_bs = block_size as i32;
        let arg_x = (16 / cache_dtype.size_in_bytes()) as i32;
        {
            let (ko_st, _) = k_out.storage_and_layout();
            let (vo_st, _) = v_out.storage_and_layout();
            let (kc_st, kc_lay) = key_cache.storage_and_layout();
            let (vc_st, vc_lay) = value_cache.storage_and_layout();
            let (bt_st, bt_lay) = block_table.storage_and_layout();
            let (ts_st, ts_lay) = tok_seq.storage_and_layout();
            let (tp_st, tp_lay) = tok_pos.storage_and_layout();
            let bt_slice = as_cuda(&bt_st)?.as_cuda_slice::<i32>()?;
            let ts_slice = as_cuda(&ts_st)?.as_cuda_slice::<i32>()?;
            let tp_slice = as_cuda(&tp_st)?.as_cuda_slice::<i32>()?;
            let bt_view = bt_slice.slice(bt_lay.start_offset()..);
            let ts_view = ts_slice.slice(ts_lay.start_offset()..);
            let tp_view = tp_slice.slice(tp_lay.start_offset()..);
            macro_rules! launch {
                ($t:ty) => {{
                    let kc_slice = as_cuda(&kc_st)?.as_cuda_slice::<$t>()?;
                    let vc_slice = as_cuda(&vc_st)?.as_cuda_slice::<$t>()?;
                    let kc_view = kc_slice.slice(kc_lay.start_offset()..);
                    let vc_view = vc_slice.slice(vc_lay.start_offset()..);
                    let mut builder = func.builder();
                    builder.arg(as_cuda(&ko_st)?.as_cuda_slice::<$t>()?);
                    builder.arg(as_cuda(&vo_st)?.as_cuda_slice::<$t>()?);
                    builder.arg(&kc_view);
                    builder.arg(&vc_view);
                    builder.arg(&bt_view);
                    builder.arg(&arg_bt_stride);
                    builder.arg(&ts_view);
                    builder.arg(&tp_view);
                    builder.arg(&arg_hkv);
                    builder.arg(&arg_hs);
                    builder.arg(&arg_bs);
                    builder.arg(&arg_x);
                    unsafe { builder.launch(cfg) }.map_err(|e| {
                        candle_core::Error::Msg(format!("{func_name} launch: {e}"))
                    })?;
                }};
            }
            match cache_dtype {
                DType::F32 => launch!(f32),
                DType::F16 => launch!(f16),
                DType::BF16 => launch!(bf16),
                _ => unreachable!(),
            }
        }
        if out_dtype == cache_dtype {
            Ok((k_out, v_out))
        } else {
            Ok((k_out.to_dtype(out_dtype)?, v_out.to_dtype(out_dtype)?))
        }
    }

    // ─── int8 KV cache (13-04) ───────────────────────────────────────────

    fn supports_kv_quant(&self, mode: KvQuantMode) -> bool {
        matches!(mode, KvQuantMode::Int8 | KvQuantMode::K8V4)
    }

    /// Launch-only: no host sync, no allocation (graph-capturable).
    fn reshape_and_cache_quant(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        slot_mapping: &Tensor,
    ) -> Result<()> {
        let g = Int8Geom::check(self, "reshape_and_cache_quant", key_cache, value_cache, q)?;
        let (num_tokens, num_heads, head_size) = key.dims3()?;
        if num_heads != g.h || head_size != g.d || value.dims() != key.dims() {
            candle_core::bail!(
                "reshape_and_cache_quant: key {:?} / value {:?} do not match cache [_, {}, {}]",
                key.dims(), value.dims(), g.h, g.d
            );
        }
        if key.dtype() != value.dtype() {
            candle_core::bail!("reshape_and_cache_quant: key/value dtypes differ");
        }
        if !key.is_contiguous() || !value.is_contiguous() || !slot_mapping.is_contiguous() {
            candle_core::bail!("reshape_and_cache_quant: key, value and slot_mapping must be contiguous");
        }
        if slot_mapping.dtype() != DType::I32 {
            candle_core::bail!("reshape_and_cache_quant: slot_mapping must be I32");
        }
        if num_tokens == 0 {
            return Ok(());
        }
        let func_name = match (g.mode, key.dtype()) {
            (KvQuantMode::K8V4, DType::F32) => "reshape_and_cache_k8v4_f32",
            (KvQuantMode::K8V4, DType::F16) => "reshape_and_cache_k8v4_f16",
            (KvQuantMode::K8V4, DType::BF16) => "reshape_and_cache_k8v4_bf16",
            (_, DType::F32) => "reshape_and_cache_int8_f32",
            (_, DType::F16) => "reshape_and_cache_int8_f16",
            (_, DType::BF16) => "reshape_and_cache_int8_bf16",
            (_, d) => candle_core::bail!("reshape_and_cache_quant: unsupported activation dtype {d:?}"),
        };
        let func = self.get_func(func_name)?;
        let cfg = LaunchConfig {
            grid_dim: (num_tokens as u32, num_heads as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let arg_stride = (num_heads * head_size) as i32;
        let (arg_h, arg_d, arg_b) = (g.h as i32, g.d as i32, g.b as i32);

        let (k_st, k_lay) = key.storage_and_layout();
        let (v_st, v_lay) = value.storage_and_layout();
        let (kc_st, kc_lay) = key_cache.storage_and_layout();
        let (vc_st, vc_lay) = value_cache.storage_and_layout();
        let (ks_st, ks_lay) = q.k_scale.storage_and_layout();
        let (vs_st, vs_lay) = q.v_scale.storage_and_layout();
        let (sm_st, sm_lay) = slot_mapping.storage_and_layout();
        let ksm_guard = q.check_k_smooth("reshape_and_cache_quant", g.h, g.d)?.map(|t| t.storage_and_layout());
        let ksm_view = match &ksm_guard {
            Some((st, lay)) => Some(as_cuda(st)?.as_cuda_slice::<f32>()?.slice(lay.start_offset()..)),
            None => None,
        };
        let null_ptr: u64 = 0;
        let kc = as_cuda(&kc_st)?.as_cuda_slice::<u8>()?;
        let vc = as_cuda(&vc_st)?.as_cuda_slice::<u8>()?;
        let ks = as_cuda(&ks_st)?.as_cuda_slice::<f32>()?;
        let vs = as_cuda(&vs_st)?.as_cuda_slice::<f32>()?;
        let sm = as_cuda(&sm_st)?.as_cuda_slice::<i32>()?;
        let kc_view = kc.slice(kc_lay.start_offset()..);
        let vc_view = vc.slice(vc_lay.start_offset()..);
        let ks_view = ks.slice(ks_lay.start_offset()..);
        let vs_view = vs.slice(vs_lay.start_offset()..);
        let sm_view = sm.slice(sm_lay.start_offset()..);
        macro_rules! launch {
            ($t:ty) => {{
                let k = as_cuda(&k_st)?.as_cuda_slice::<$t>()?;
                let v = as_cuda(&v_st)?.as_cuda_slice::<$t>()?;
                let k_view = k.slice(k_lay.start_offset()..);
                let v_view = v.slice(v_lay.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&k_view);
                builder.arg(&v_view);
                builder.arg(&kc_view);
                builder.arg(&vc_view);
                builder.arg(&ks_view);
                builder.arg(&vs_view);
                builder.arg(&sm_view);
                builder.arg(&arg_stride);
                builder.arg(&arg_stride);
                builder.arg(&arg_h);
                builder.arg(&arg_d);
                builder.arg(&arg_b);
                match &ksm_view {
                    Some(v) => builder.arg(v),
                    None => builder.arg(&null_ptr),
                };
                unsafe { builder.launch(cfg) }
                    .map_err(|e| candle_core::Error::Msg(format!("{func_name} launch: {e}")))?;
            }};
        }
        match key.dtype() {
            DType::F32 => launch!(f32),
            DType::F16 => launch!(f16),
            DType::BF16 => launch!(bf16),
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Launch-only: no host sync, no allocation (graph-capturable).
    fn paged_attention_quant(
        &self,
        output: &Tensor,
        query: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        block_tables: &Tensor,
        context_lens: &Tensor,
        config: &PagedAttentionConfig,
    ) -> Result<()> {
        let g = Int8Geom::check(self, "paged_attention_quant", key_cache, value_cache, q)?;
        let (num_seqs, num_heads, head_size) = query.dims3()?;
        if head_size != g.d || config.head_size != g.d || config.num_kv_heads != g.h {
            candle_core::bail!("paged_attention_quant: query/config do not match the cache geometry");
        }
        if head_size > 1024 {
            candle_core::bail!("paged_attention_quant: head_size {head_size} > 1024");
        }
        if output.dtype() != query.dtype() || output.dims() != query.dims() {
            candle_core::bail!("paged_attention_quant: output must match query dtype and shape");
        }
        for t in [output, query, block_tables, context_lens] {
            if !t.is_contiguous() {
                candle_core::bail!("paged_attention_quant: output, query, block_tables and context_lens must be contiguous");
            }
        }
        if num_seqs == 0 {
            return Ok(());
        }
        let func_name = match (g.mode, query.dtype()) {
            (KvQuantMode::K8V4, DType::F32) => "paged_attention_v1_k8v4_f32",
            (KvQuantMode::K8V4, DType::F16) => "paged_attention_v1_k8v4_f16",
            (KvQuantMode::K8V4, DType::BF16) => "paged_attention_v1_k8v4_bf16",
            (_, DType::F32) => "paged_attention_v1_int8_f32",
            (_, DType::F16) => "paged_attention_v1_int8_f16",
            (_, DType::BF16) => "paged_attention_v1_int8_bf16",
            (_, d) => candle_core::bail!("paged_attention_quant: unsupported activation dtype {d:?}"),
        };
        let func = self.get_func(func_name)?;
        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, num_seqs as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let arg_hkv = g.h as i32;
        let arg_scale = config.scale;
        let arg_max_blocks = block_tables.dims()[1] as i32;
        let arg_q_stride = (num_heads * head_size) as i32;
        let arg_kv_block_stride = (g.h * g.d * g.b) as i32;
        let arg_kv_head_stride = (g.d * g.b) as i32;
        let arg_hs = g.d as i32;
        let arg_bs = g.b as i32;

        let (o_st, o_lay) = output.storage_and_layout();
        let (qy_st, qy_lay) = query.storage_and_layout();
        let (kc_st, kc_lay) = key_cache.storage_and_layout();
        let (vc_st, vc_lay) = value_cache.storage_and_layout();
        let (ks_st, ks_lay) = q.k_scale.storage_and_layout();
        let (vs_st, vs_lay) = q.v_scale.storage_and_layout();
        let (bt_st, bt_lay) = block_tables.storage_and_layout();
        let (cl_st, cl_lay) = context_lens.storage_and_layout();
        let ksm_guard = q.check_k_smooth("paged_attention_quant", g.h, g.d)?.map(|t| t.storage_and_layout());
        let ksm_view = match &ksm_guard {
            Some((st, lay)) => Some(as_cuda(st)?.as_cuda_slice::<f32>()?.slice(lay.start_offset()..)),
            None => None,
        };
        let null_ptr: u64 = 0;
        let kc = as_cuda(&kc_st)?.as_cuda_slice::<u8>()?;
        let vc = as_cuda(&vc_st)?.as_cuda_slice::<u8>()?;
        let ks = as_cuda(&ks_st)?.as_cuda_slice::<f32>()?;
        let vs = as_cuda(&vs_st)?.as_cuda_slice::<f32>()?;
        let bt = as_cuda(&bt_st)?.as_cuda_slice::<i32>()?;
        let cl = as_cuda(&cl_st)?.as_cuda_slice::<i32>()?;
        let kc_view = kc.slice(kc_lay.start_offset()..);
        let vc_view = vc.slice(vc_lay.start_offset()..);
        let ks_view = ks.slice(ks_lay.start_offset()..);
        let vs_view = vs.slice(vs_lay.start_offset()..);
        let bt_view = bt.slice(bt_lay.start_offset()..);
        let cl_view = cl.slice(cl_lay.start_offset()..);
        macro_rules! launch {
            ($t:ty) => {{
                let o = as_cuda(&o_st)?.as_cuda_slice::<$t>()?;
                let qy = as_cuda(&qy_st)?.as_cuda_slice::<$t>()?;
                let o_view = o.slice(o_lay.start_offset()..);
                let qy_view = qy.slice(qy_lay.start_offset()..);
                let mut builder = func.builder();
                builder.arg(&o_view);
                builder.arg(&qy_view);
                builder.arg(&kc_view);
                builder.arg(&vc_view);
                builder.arg(&ks_view);
                builder.arg(&vs_view);
                builder.arg(&bt_view);
                builder.arg(&cl_view);
                builder.arg(&arg_hkv);
                builder.arg(&arg_scale);
                builder.arg(&arg_max_blocks);
                builder.arg(&arg_q_stride);
                builder.arg(&arg_kv_block_stride);
                builder.arg(&arg_kv_head_stride);
                builder.arg(&arg_hs);
                builder.arg(&arg_bs);
                match &ksm_view {
                    Some(v) => builder.arg(v),
                    None => builder.arg(&null_ptr),
                };
                unsafe { builder.launch(cfg) }
                    .map_err(|e| candle_core::Error::Msg(format!("{func_name} launch: {e}")))?;
            }};
        }
        match query.dtype() {
            DType::F32 => launch!(f32),
            DType::F16 => launch!(f16),
            DType::BF16 => launch!(bf16),
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Allocates its outputs and uploads tok_seq/tok_pos (like `gather_kv`);
    /// no host sync.
    fn gather_kv_quant(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        block_table: &Tensor,
        ctx_lens: &[usize],
        num_kv_heads: usize,
        head_size: usize,
        block_size: usize,
        out_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let g = Int8Geom::check(self, "gather_kv_quant", key_cache, value_cache, q)?;
        if (num_kv_heads, head_size, block_size) != (g.h, g.d, g.b) {
            candle_core::bail!("gather_kv_quant: arguments do not match the cache geometry");
        }
        let func_name = match (g.mode, out_dtype) {
            (KvQuantMode::K8V4, DType::F32) => "gather_kv_k8v4_f32",
            (KvQuantMode::K8V4, DType::F16) => "gather_kv_k8v4_f16",
            (KvQuantMode::K8V4, DType::BF16) => "gather_kv_k8v4_bf16",
            (_, DType::F32) => "gather_kv_int8_f32",
            (_, DType::F16) => "gather_kv_int8_f16",
            (_, DType::BF16) => "gather_kv_int8_bf16",
            (_, d) => candle_core::bail!("gather_kv_quant: unsupported output dtype {d:?}"),
        };
        let dev = key_cache.device();
        let total: usize = ctx_lens.iter().sum();
        let k_out = Tensor::zeros((total, g.h, g.d), out_dtype, dev)?;
        let v_out = Tensor::zeros((total, g.h, g.d), out_dtype, dev)?;
        if total == 0 {
            return Ok((k_out, v_out));
        }
        let mut tok_seq = Vec::with_capacity(total);
        let mut tok_pos = Vec::with_capacity(total);
        for (s, &n) in ctx_lens.iter().enumerate() {
            for t in 0..n {
                tok_seq.push(s as i32);
                tok_pos.push(t as i32);
            }
        }
        let tok_seq = Tensor::from_vec(tok_seq, total, dev)?;
        let tok_pos = Tensor::from_vec(tok_pos, total, dev)?;
        let block_table = if block_table.dtype() == DType::I32 {
            block_table.contiguous()?
        } else {
            block_table.to_dtype(DType::I32)?.contiguous()?
        };
        let bt_stride = if block_table.rank() == 2 { block_table.dims()[1] } else { block_table.elem_count() };

        let func = self.get_func(func_name)?;
        let n = g.h * g.d;
        let cfg = LaunchConfig {
            grid_dim: (total as u32, 1, 1),
            block_dim: (n.min(1024) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let arg_bt_stride = bt_stride as i32;
        let (arg_h, arg_d, arg_b) = (g.h as i32, g.d as i32, g.b as i32);
        {
            let (ko_st, _) = k_out.storage_and_layout();
            let (vo_st, _) = v_out.storage_and_layout();
            let (kc_st, kc_lay) = key_cache.storage_and_layout();
            let (vc_st, vc_lay) = value_cache.storage_and_layout();
            let (ks_st, ks_lay) = q.k_scale.storage_and_layout();
            let (vs_st, vs_lay) = q.v_scale.storage_and_layout();
            let (bt_st, bt_lay) = block_table.storage_and_layout();
            let (ts_st, ts_lay) = tok_seq.storage_and_layout();
            let (tp_st, tp_lay) = tok_pos.storage_and_layout();
            let ksm_guard = q.check_k_smooth("gather_kv_quant", g.h, g.d)?.map(|t| t.storage_and_layout());
            let ksm_view = match &ksm_guard {
                Some((st, lay)) => Some(as_cuda(st)?.as_cuda_slice::<f32>()?.slice(lay.start_offset()..)),
                None => None,
            };
            let null_ptr: u64 = 0;
            let kc = as_cuda(&kc_st)?.as_cuda_slice::<u8>()?;
            let vc = as_cuda(&vc_st)?.as_cuda_slice::<u8>()?;
            let ks = as_cuda(&ks_st)?.as_cuda_slice::<f32>()?;
            let vs = as_cuda(&vs_st)?.as_cuda_slice::<f32>()?;
            let bt = as_cuda(&bt_st)?.as_cuda_slice::<i32>()?;
            let ts = as_cuda(&ts_st)?.as_cuda_slice::<i32>()?;
            let tp = as_cuda(&tp_st)?.as_cuda_slice::<i32>()?;
            let kc_view = kc.slice(kc_lay.start_offset()..);
            let vc_view = vc.slice(vc_lay.start_offset()..);
            let ks_view = ks.slice(ks_lay.start_offset()..);
            let vs_view = vs.slice(vs_lay.start_offset()..);
            let bt_view = bt.slice(bt_lay.start_offset()..);
            let ts_view = ts.slice(ts_lay.start_offset()..);
            let tp_view = tp.slice(tp_lay.start_offset()..);
            macro_rules! launch {
                ($t:ty) => {{
                    let mut builder = func.builder();
                    builder.arg(as_cuda(&ko_st)?.as_cuda_slice::<$t>()?);
                    builder.arg(as_cuda(&vo_st)?.as_cuda_slice::<$t>()?);
                    builder.arg(&kc_view);
                    builder.arg(&vc_view);
                    builder.arg(&ks_view);
                    builder.arg(&vs_view);
                    builder.arg(&bt_view);
                    builder.arg(&arg_bt_stride);
                    builder.arg(&ts_view);
                    builder.arg(&tp_view);
                    builder.arg(&arg_h);
                    builder.arg(&arg_d);
                    builder.arg(&arg_b);
                    match &ksm_view {
                        Some(v) => builder.arg(v),
                        None => builder.arg(&null_ptr),
                    };
                    unsafe { builder.launch(cfg) }.map_err(|e| {
                        candle_core::Error::Msg(format!("{func_name} launch: {e}"))
                    })?;
                }};
            }
            match out_dtype {
                DType::F32 => launch!(f32),
                DType::F16 => launch!(f16),
                DType::BF16 => launch!(bf16),
                _ => unreachable!(),
            }
        }
        Ok((k_out, v_out))
    }

    /// Launch-only: data planes via `copy_blocks_u8`, scale planes via
    /// `copy_blocks_f32` (elements per block differ per plane).
    fn copy_blocks_quant(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        block_mapping: &Tensor,
    ) -> Result<()> {
        let g = Int8Geom::check(self, "copy_blocks_quant", key_cache, value_cache, q)?;
        if block_mapping.dtype() != DType::I32 || !block_mapping.is_contiguous() {
            candle_core::bail!("copy_blocks_quant: block_mapping must be contiguous I32");
        }
        let num_pairs = block_mapping.elem_count() / 2;
        if num_pairs == 0 {
            return Ok(());
        }
        let num_blocks = key_cache.dims()[0];
        if g.mode == KvQuantMode::K8V4 {
            // k8v4 planes differ in elements per block: one launch per plane.
            let cfg = |n: usize| LaunchConfig {
                grid_dim: (num_pairs as u32, 1, 1),
                block_dim: (n.clamp(1, 1024) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            for plane in [key_cache, value_cache] {
                let n = plane.elem_count() / num_blocks;
                launch_copy_plane::<u8>(self.get_func("copy_blocks_plane_u8")?, cfg(n), plane, block_mapping, n as i32)?;
            }
            for plane in [q.k_scale, q.v_scale] {
                let n = plane.elem_count() / num_blocks;
                launch_copy_plane::<f32>(self.get_func("copy_blocks_plane_f32")?, cfg(n), plane, block_mapping, n as i32)?;
            }
            return Ok(());
        }
        let data_per_block = key_cache.elem_count() / num_blocks;
        let scale_per_block = q.k_scale.elem_count() / num_blocks;
        let cfg = |n: usize| LaunchConfig {
            grid_dim: (num_pairs as u32, 1, 1),
            block_dim: (n.clamp(1, 1024) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        launch_copy_blocks::<u8>(
            self.get_func("copy_blocks_u8")?,
            cfg(data_per_block),
            key_cache,
            value_cache,
            block_mapping,
            data_per_block as i32,
        )?;
        launch_copy_blocks::<f32>(
            self.get_func("copy_blocks_f32")?,
            cfg(scale_per_block),
            q.k_scale,
            q.v_scale,
            block_mapping,
            scale_per_block as i32,
        )
    }
}

/// Validated geometry `(H, D, B)` of an int8 or k8v4 cache layer on CUDA.
struct Int8Geom {
    h: usize,
    d: usize,
    b: usize,
    /// `Int8` or `K8V4` (13-08).
    mode: KvQuantMode,
}

impl Int8Geom {
    fn check(
        be: &CudaBackend,
        op: &str,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
    ) -> Result<Self> {
        match q.mode {
            KvQuantMode::Int8 => {}
            KvQuantMode::K8V4 => {}
            KvQuantMode::None => candle_core::bail!("{op} (none) not supported on {} backend", be.name()),
        }
        if key_cache.dtype() != DType::U8 || value_cache.dtype() != DType::U8 {
            candle_core::bail!("{op}: int8 caches must be U8");
        }
        if q.k_scale.dtype() != DType::F32 || q.v_scale.dtype() != DType::F32 {
            candle_core::bail!("{op}: int8 scale planes must be F32");
        }
        for t in [key_cache, value_cache, q.k_scale, q.v_scale] {
            if !t.is_contiguous() {
                candle_core::bail!("{op}: caches and scales must be contiguous");
            }
        }
        if q.mode == KvQuantMode::K8V4 {
            // k8v4: v [N,H,B,D/2], v_scale [N,H,B,D/32]; the kernels need whole
            // 32-dim warps and one dim per decode thread (KvCacheSpec already
            // enforces this; checked again before any launch).
            let (n, h, b, half) = value_cache.dims4()?;
            let d = half * 2;
            if d == 0 || d % 32 != 0 || d > 256 {
                candle_core::bail!("{op}: k8v4 requires head_size % 32 == 0 and head_size <= 256 (head_size = {d})");
            }
            if key_cache.dims() != [n, h, d / 16, b, 16] || q.k_scale.dims() != [n, h, b] || q.v_scale.dims() != [n, h, b, d / 32] {
                candle_core::bail!(
                    "{op}: k8v4 plane shapes k {:?} v {:?} ks {:?} vs {:?} are inconsistent",
                    key_cache.dims(), value_cache.dims(), q.k_scale.dims(), q.v_scale.dims()
                );
            }
            return Ok(Self { h, d, b, mode: q.mode });
        }
        let (n, h, d, b) = value_cache.dims4()?;
        if key_cache.dims() != [n, h, d / 16, b, 16] || q.k_scale.dims() != [n, h, b] || q.v_scale.dims() != [n, h, b] {
            candle_core::bail!(
                "{op}: int8 plane shapes k {:?} v {:?} ks {:?} vs {:?} are inconsistent",
                key_cache.dims(), value_cache.dims(), q.k_scale.dims(), q.v_scale.dims()
            );
        }
        Ok(Self { h, d, b, mode: q.mode })
    }
}

// ─── Marlin fused dequant+GEMM via CUDA kernel ──────────────────────────────

impl CudaBackend {
    /// Fused INT4 dequant + GEMM using the Marlin-style CUDA kernel.
    ///
    /// Weights must be pre-reformatted into Marlin tile layout `[K/16, N/64, 128]`
    /// via `GptqLinear::reformat_for_marlin()`.
    fn marlin_gemm_impl(
        &self,
        input: &Tensor,
        qweight_marlin: &Tensor,
        scales: &Tensor,
        qzeros: &Tensor,
        group_size: usize,
    ) -> Result<Tensor> {
        let (m, k) = input.dims2()?;

        // Infer N from qweight_marlin shape: [K/16, N/64, 128]
        let qw_dims = qweight_marlin.dims();
        if qw_dims.len() != 3 || qw_dims[0] * 16 != k || qw_dims[2] != 128 {
            candle_core::bail!("marlin_gemm: qweight_marlin {qw_dims:?} does not match input K={k}");
        }
        let n = qw_dims[1] * 64; // out_features

        let device = input.device().clone();

        // Allocate output: [M, N] as F16
        let output = Tensor::zeros((m, n), DType::F16, &device)?;
        if m == 0 {
            return Ok(output);
        }

        // Ensure input is F16 (contiguous; a narrow()ed view keeps its start
        // offset, which the slices below honor).
        let input_f16 = dense_layout(&input.to_dtype(DType::F16)?)?;
        let scales_f16 = dense_layout(&scales.to_dtype(DType::F16)?)?;
        let qweight_marlin = dense_layout(qweight_marlin)?;
        let qzeros = dense_layout(qzeros)?;

        let func = self.get_func("marlin_gemm_f16")?;

        // Grid: (N/64, M, 1), Block: (256, 1, 1)
        let cfg = LaunchConfig {
            grid_dim: ((n / 64) as u32, m as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4, // float per thread for K-reduction
        };

        {
            let (o_st, _) = output.storage_and_layout();
            let (i_st, i_lay) = input_f16.storage_and_layout();
            let (qw_st, qw_lay) = qweight_marlin.storage_and_layout();
            let (sc_st, sc_lay) = scales_f16.storage_and_layout();
            let (qz_st, qz_lay) = qzeros.storage_and_layout();

            let o_cuda = as_cuda(&o_st)?;
            let i_cuda = as_cuda(&i_st)?;
            let qw_cuda = as_cuda(&qw_st)?;
            let sc_cuda = as_cuda(&sc_st)?;
            let qz_cuda = as_cuda(&qz_st)?;

            let i_view = i_cuda.as_cuda_slice::<f16>()?.slice(i_lay.start_offset()..);
            let qw_view = qw_cuda.as_cuda_slice::<u32>()?.slice(qw_lay.start_offset()..);
            let sc_view = sc_cuda.as_cuda_slice::<f16>()?.slice(sc_lay.start_offset()..);
            let qz_view = qz_cuda.as_cuda_slice::<u32>()?.slice(qz_lay.start_offset()..);

            let arg_m = m as i32;
            let arg_n = n as i32;
            let arg_k = k as i32;
            let arg_group = group_size as i32;

            let mut builder = func.builder();
            builder.arg(o_cuda.as_cuda_slice::<f16>()?);
            builder.arg(&i_view);
            builder.arg(&qw_view);
            builder.arg(&sc_view);
            builder.arg(&qz_view);
            builder.arg(&arg_m);
            builder.arg(&arg_n);
            builder.arg(&arg_k);
            builder.arg(&arg_group);

            unsafe {
                builder
                    .launch(cfg)
                    .map_err(|e| candle_core::Error::Msg(format!("marlin_gemm_f16 launch: {e}")))?;
            }
        }

        Ok(output)
    }

    // ─── Expert-indexed W4A16 GEMM (12-07) ──────────────────────────────────

    /// Batched MoE W4A16 GEMM over stacked Marlin-layout experts (see
    /// `KernelBackend::moe_w4a16_indexed`). Every pointer argument is sliced at
    /// its layout's start offset; non-contiguous inputs are copied first.
    #[allow(clippy::too_many_arguments)]
    fn moe_w4a16_indexed_impl(
        &self,
        input: &Tensor,
        qweight_marlin: &Tensor,
        scales: &Tensor,
        qzeros: &Tensor,
        expert_of_row: &Tensor,
        row_w: Option<&Tensor>,
        in_div: usize,
        group_size: usize,
    ) -> Result<Tensor> {
        const OP: &str = "moe_w4a16_indexed";
        let (rows_in, k) = input.dims2()?;
        let (e, k16, n64, tile) = qweight_marlin.dims4()?;
        let n = n64 * 64;
        if tile != 128 || k16 * 16 != k {
            candle_core::bail!("{OP}: qweight_marlin {:?} does not match input K={k}", qweight_marlin.dims());
        }
        if group_size == 0 || group_size % 16 != 0 || k % group_size != 0 {
            candle_core::bail!("{OP}: group_size {group_size} must be a multiple of 16 dividing K={k}");
        }
        let groups = k / group_size;
        if scales.dims() != [e, groups, n] || scales.dtype() != DType::F16 {
            candle_core::bail!("{OP}: scales {:?} {:?}, expected [{e}, {groups}, {n}] F16", scales.dims(), scales.dtype());
        }
        if qzeros.dims() != [e, groups, n / 8] || qzeros.dtype() != DType::U32 {
            candle_core::bail!("{OP}: qzeros {:?} {:?}, expected [{e}, {groups}, {}] U32", qzeros.dims(), qzeros.dtype(), n / 8);
        }
        if qweight_marlin.dtype() != DType::U32 {
            candle_core::bail!("{OP}: qweight_marlin must be U32, got {:?}", qweight_marlin.dtype());
        }
        let r = expert_of_row.dims1()?;
        if expert_of_row.dtype() != DType::U32 {
            candle_core::bail!("{OP}: expert_of_row must be U32, got {:?}", expert_of_row.dtype());
        }
        if in_div == 0 || rows_in * in_div != r {
            candle_core::bail!("{OP}: {r} rows but input has {rows_in} rows with in_div {in_div}");
        }
        if let Some(w) = row_w {
            if w.dims() != [r] || w.dtype() != DType::F32 {
                candle_core::bail!("{OP}: row_w {:?} {:?}, expected [{r}] F32", w.dims(), w.dtype());
            }
        }
        let dtype = input.dtype();
        let func_name = match dtype {
            DType::F32 => "moe_w4a16_indexed_f32",
            DType::F16 => "moe_w4a16_indexed_f16",
            DType::BF16 => "moe_w4a16_indexed_bf16",
            d => candle_core::bail!("{OP}: unsupported activation dtype {d:?}"),
        };
        let output = Tensor::zeros((r, n), dtype, input.device())?;
        if r == 0 {
            return Ok(output);
        }
        let input = dense_layout(input)?;
        let qw = dense_layout(qweight_marlin)?;
        let sc = dense_layout(scales)?;
        let qz = dense_layout(qzeros)?;
        let ids = dense_layout(expert_of_row)?;
        let rw = row_w.map(dense_layout).transpose()?;

        let func = self.get_func(func_name)?;
        let cfg = LaunchConfig {
            grid_dim: (n64 as u32, r.min(65535) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let (o_st, _) = output.storage_and_layout();
            let (x_st, x_lay) = input.storage_and_layout();
            let (qw_st, qw_lay) = qw.storage_and_layout();
            let (sc_st, sc_lay) = sc.storage_and_layout();
            let (qz_st, qz_lay) = qz.storage_and_layout();
            let (id_st, id_lay) = ids.storage_and_layout();
            let rw_guard = rw.as_ref().map(|t| t.storage_and_layout());
            let o_cuda = as_cuda(&o_st)?;
            let x_cuda = as_cuda(&x_st)?;
            let qw_view = as_cuda(&qw_st)?.as_cuda_slice::<u32>()?.slice(qw_lay.start_offset()..);
            let sc_view = as_cuda(&sc_st)?.as_cuda_slice::<f16>()?.slice(sc_lay.start_offset()..);
            let qz_view = as_cuda(&qz_st)?.as_cuda_slice::<u32>()?.slice(qz_lay.start_offset()..);
            let id_view = as_cuda(&id_st)?.as_cuda_slice::<u32>()?.slice(id_lay.start_offset()..);
            let rw_view = match &rw_guard {
                Some((st, lay)) => Some(as_cuda(st)?.as_cuda_slice::<f32>()?.slice(lay.start_offset()..)),
                None => None,
            };
            let null_ptr: u64 = 0;
            let (arg_r, arg_n, arg_k) = (r as i32, n as i32, k as i32);
            let (arg_g, arg_div, arg_e) = (group_size as i32, in_div as i32, e as i32);
            macro_rules! launch {
                ($t:ty) => {{
                    let x_view = x_cuda.as_cuda_slice::<$t>()?.slice(x_lay.start_offset()..);
                    let mut builder = func.builder();
                    builder.arg(o_cuda.as_cuda_slice::<$t>()?);
                    builder.arg(&x_view);
                    builder.arg(&qw_view);
                    builder.arg(&sc_view);
                    builder.arg(&qz_view);
                    builder.arg(&id_view);
                    match &rw_view {
                        Some(v) => builder.arg(v),
                        None => builder.arg(&null_ptr),
                    };
                    builder.arg(&arg_r);
                    builder.arg(&arg_n);
                    builder.arg(&arg_k);
                    builder.arg(&arg_g);
                    builder.arg(&arg_div);
                    builder.arg(&arg_e);
                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("{func_name} launch: {e}")))?;
                }};
            }
            match dtype {
                DType::F32 => launch!(f32),
                DType::F16 => launch!(f16),
                DType::BF16 => launch!(bf16),
                _ => unreachable!(),
            }
        }
        Ok(output)
    }
}

/// `t` itself when contiguous (its start offset is honored by the caller's
/// slice), otherwise a dense copy. Raw-pointer kernels must never read a view
/// from storage offset 0 (Pitfall 1).
fn dense_layout(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.force_contiguous()
    }
}

// ─── end of expert-indexed W4A16 GEMM (12-07) ───────────────────────────────

// ─── GPTQ dequantization via CUDA kernel ──────────────────────────────────

impl CudaBackend {
    /// Dequantize GPTQ INT4 packed weights to F16/F32 using a CUDA kernel.
    ///
    /// This is much faster than the CPU path because it avoids unpacking
    /// and dequantizing element-by-element on the host.
    ///
    /// # Arguments
    /// - `qweight`: `[in_features / 8, out_features]` as U32
    /// - `scales`: `[num_groups, out_features]` as F16 or F32
    /// - `qzeros`: `[num_groups, out_features / 8]` as U32
    /// - `in_features`: number of input features
    /// - `out_features`: number of output features
    /// - `group_size`: GPTQ group size (typically 128)
    /// - `output_dtype`: DType::F16 or DType::F32
    ///
    /// Returns: `[out_features, in_features]` tensor in the requested dtype.
    pub fn gptq_dequantize(
        &self,
        qweight: &Tensor,
        scales: &Tensor,
        qzeros: &Tensor,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        output_dtype: DType,
    ) -> Result<Tensor> {
        let device = Device::Cuda(self.device.clone());

        // Allocate output tensor: [out_features, in_features]
        let output = Tensor::zeros((out_features, in_features), output_dtype, &device)?;

        // Select kernel variant
        let func_name = match output_dtype {
            DType::F16 => "gptq_dequant_f16",
            DType::F32 => "gptq_dequant_f32",
            d => candle_core::bail!("gptq_dequantize: unsupported output dtype {d:?}"),
        };

        let func = self.get_func(func_name)?;

        // Get raw CUDA slices
        {
            let (o_st, _) = output.storage_and_layout();
            let (qw_st, _) = qweight.storage_and_layout();
            let (sc_st, _) = scales.storage_and_layout();
            let (qz_st, _) = qzeros.storage_and_layout();

            let o_cuda = as_cuda(&o_st)?;
            let qw_cuda = as_cuda(&qw_st)?;
            let sc_cuda = as_cuda(&sc_st)?;
            let qz_cuda = as_cuda(&qz_st)?;

            // Launch config: one thread per (in_feature, out_feature) element
            let block_x = 16u32;
            let block_y = 16u32;
            let grid_x = ((in_features as u32) + block_x - 1) / block_x;
            let grid_y = ((out_features as u32) + block_y - 1) / block_y;
            let cfg = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (block_x, block_y, 1),
                shared_mem_bytes: 0,
            };

            let arg_in_features = in_features as i32;
            let arg_out_features = out_features as i32;
            let arg_group_size = group_size as i32;

            match output_dtype {
                DType::F16 => {
                    let o_slice = o_cuda.as_cuda_slice::<f16>()?;
                    let qw_slice = qw_cuda.as_cuda_slice::<u32>()?;
                    let sc_slice = sc_cuda.as_cuda_slice::<f16>()?;
                    let qz_slice = qz_cuda.as_cuda_slice::<u32>()?;

                    let mut builder = func.builder();
                    builder.arg(o_slice);
                    builder.arg(qw_slice);
                    builder.arg(sc_slice);
                    builder.arg(qz_slice);
                    builder.arg(&arg_in_features);
                    builder.arg(&arg_out_features);
                    builder.arg(&arg_group_size);

                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("gptq_dequant_f16 launch: {e}")))?;
                }
                DType::F32 => {
                    let o_slice = o_cuda.as_cuda_slice::<f32>()?;
                    let qw_slice = qw_cuda.as_cuda_slice::<u32>()?;
                    let sc_slice = sc_cuda.as_cuda_slice::<f32>()?;
                    let qz_slice = qz_cuda.as_cuda_slice::<u32>()?;

                    let mut builder = func.builder();
                    builder.arg(o_slice);
                    builder.arg(qw_slice);
                    builder.arg(sc_slice);
                    builder.arg(qz_slice);
                    builder.arg(&arg_in_features);
                    builder.arg(&arg_out_features);
                    builder.arg(&arg_group_size);

                    unsafe { builder.launch(cfg) }
                        .map_err(|e| candle_core::Error::Msg(format!("gptq_dequant_f32 launch: {e}")))?;
                }
                _ => unreachable!(),
            }
        }

        Ok(output)
    }
}

// ─── GPU Tests ───────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    /// Try to get a CUDA device, skip test if unavailable.
    fn cuda_device() -> Option<Device> {
        Device::new_cuda(0).ok()
    }

    #[test]
    fn test_cuda_backend_creation() {
        if cuda_device().is_none() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let backend = CudaBackend::new(0).expect("failed to create CudaBackend");
        assert_eq!(backend.name(), "cuda");
    }

    #[test]
    fn test_cuda_allocate_kv_caches() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let (kc, vc) = backend
            .allocate_kv_caches(2, 4, 8, 128, DType::F32, &dev)
            .expect("allocate_kv_caches failed");

        assert_eq!(kc.len(), 2);
        assert_eq!(vc.len(), 2);
        // x = 16/4 = 4 for F32
        assert_eq!(kc[0].dims(), &[4, 8, 32, BLOCK_SIZE, 4]);
        assert_eq!(vc[0].dims(), &[4, 8, 128, BLOCK_SIZE]);
        assert!(kc[0].device().is_cuda());
    }

    #[test]
    fn test_cuda_reshape_and_cache() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 2;
        let num_kv_heads = 2;
        let head_size = 8;
        let dtype = DType::F32;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Create key/value tensors with known values
        let key = Tensor::ones((1, num_kv_heads, head_size), dtype, &dev).unwrap();
        let value = Tensor::ones((1, num_kv_heads, head_size), dtype, &dev).unwrap();
        let slot_mapping = Tensor::new(&[3i32], &dev).unwrap();

        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .expect("reshape_and_cache failed on CUDA");

        // Copy to CPU and verify
        let vc_cpu: Vec<f32> = vc[0].flatten_all().unwrap().to_vec1().unwrap();
        // slot 3 -> block 0, offset 3
        // Value cache layout: [num_blocks, num_kv_heads, head_size, block_size]
        // For head=0, d=0, offset=3: index = 0 + 0 + 0 + 3 = 3
        assert_eq!(vc_cpu[3], 1.0, "value not written to slot 3");
    }

    #[test]
    fn test_cuda_reshape_and_cache_multiple_tokens() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 4;
        let num_kv_heads = 1;
        let head_size = 4;
        let dtype = DType::F32;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Write 3 tokens into different slots
        let key_data: Vec<f32> = (0..3 * head_size).map(|i| i as f32).collect();
        let key = Tensor::from_vec(key_data.clone(), (3, num_kv_heads, head_size), &dev).unwrap();
        let value = Tensor::from_vec(key_data, (3, num_kv_heads, head_size), &dev).unwrap();
        let slot_mapping = Tensor::new(&[0i32, 1, 16], &dev).unwrap(); // slot 16 = block 1, offset 0

        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        let vc_cpu: Vec<f32> = vc[0].flatten_all().unwrap().to_vec1().unwrap();
        // Token 0 goes to slot 0 (block 0, offset 0)
        // Value for token 0, head 0, d=0: should be 0.0
        assert_eq!(vc_cpu[0], 0.0);
        // Value for token 0, head 0, d=1 at block_size offset: 1.0
        // index = d * block_size + offset = 1 * 16 + 0 = 16
        assert_eq!(vc_cpu[16], 1.0);
    }

    #[test]
    fn test_cuda_copy_blocks() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 4;
        let num_kv_heads = 1;
        let head_size = 4;
        let dtype = DType::F32;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Write a token into block 0
        let key = Tensor::ones((1, num_kv_heads, head_size), dtype, &dev).unwrap();
        let value = Tensor::ones((1, num_kv_heads, head_size), dtype, &dev).unwrap();
        let slot_mapping = Tensor::new(&[0i32], &dev).unwrap();
        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        // Copy block 0 -> block 2
        let x = 16 / dtype.size_in_bytes();
        let numel_per_block = num_kv_heads * (head_size / x) * BLOCK_SIZE * x;
        let block_mapping = Tensor::new(&[0i32, 2], &dev).unwrap();
        backend
            .copy_blocks(&kc[0], &vc[0], &block_mapping, numel_per_block)
            .expect("copy_blocks failed on CUDA");

        // Verify block 0 and block 2 are identical
        let kc_cpu: Vec<f32> = kc[0].flatten_all().unwrap().to_vec1().unwrap();
        for i in 0..numel_per_block {
            assert_eq!(
                kc_cpu[i],
                kc_cpu[2 * numel_per_block + i],
                "key cache mismatch at offset {i}"
            );
        }
    }

    #[test]
    fn test_cuda_paged_attention_single_seq() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 2;
        let num_kv_heads = 1;
        let num_heads = 1;
        let head_size = 4;
        let dtype = DType::F32;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Cache 2 tokens:
        //   token 0: K=[1,0,0,0], V=[1,0,0,0]
        //   token 1: K=[0,1,0,0], V=[0,0,1,0]
        let key = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 0.0]], [[0.0f32, 1.0, 0.0, 0.0]]],
            &dev,
        )
        .unwrap();
        let value = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 0.0]], [[0.0f32, 0.0, 1.0, 0.0]]],
            &dev,
        )
        .unwrap();
        let slot_mapping = Tensor::new(&[0i32, 1], &dev).unwrap();
        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        // Query aligns with token 1's key [0,1,0,0]
        let query = Tensor::new(&[[[0.0f32, 1.0, 0.0, 0.0]]], &dev).unwrap();
        let output = Tensor::zeros((1, num_heads, head_size), dtype, &dev).unwrap();
        let block_tables = Tensor::new(&[[0i32]], &dev).unwrap();
        let context_lens = Tensor::new(&[2i32], &dev).unwrap();

        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads,
            scale: 1.0 / (head_size as f32).sqrt(),
            max_context_len: 2,
        };

        backend
            .paged_attention(
                &output,
                &query,
                &kc[0],
                &vc[0],
                &block_tables,
                &context_lens,
                &config,
            )
            .expect("paged_attention failed on CUDA");

        let out_cpu: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
        // Token 1's value [0,0,1,0] should dominate since query dot token1_key > query dot token0_key
        assert!(
            out_cpu[2] > out_cpu[0],
            "token 1 value should dominate: output={:?}",
            out_cpu
        );
    }

    #[test]
    fn test_cuda_paged_attention_gqa() {
        // Test Grouped-Query Attention: 4 query heads, 1 KV head
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 2;
        let num_kv_heads = 1;
        let num_heads = 4;
        let head_size = 8;
        let dtype = DType::F32;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Cache 1 token
        let key_data: Vec<f32> = (0..head_size).map(|i| (i as f32) * 0.1).collect();
        let key = Tensor::from_vec(key_data.clone(), (1, num_kv_heads, head_size), &dev).unwrap();
        let value = Tensor::from_vec(key_data, (1, num_kv_heads, head_size), &dev).unwrap();
        let slot_mapping = Tensor::new(&[0i32], &dev).unwrap();
        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        // All 4 query heads attend to the single KV head
        let q_data: Vec<f32> = (0..num_heads * head_size).map(|i| (i as f32) * 0.01).collect();
        let query = Tensor::from_vec(q_data, (1, num_heads, head_size), &dev).unwrap();
        let output = Tensor::zeros((1, num_heads, head_size), dtype, &dev).unwrap();
        let block_tables = Tensor::new(&[[0i32]], &dev).unwrap();
        let context_lens = Tensor::new(&[1i32], &dev).unwrap();

        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads,
            scale: 1.0 / (head_size as f32).sqrt(),
            max_context_len: 1,
        };

        backend
            .paged_attention(
                &output,
                &query,
                &kc[0],
                &vc[0],
                &block_tables,
                &context_lens,
                &config,
            )
            .expect("GQA paged_attention failed on CUDA");

        let out_cpu: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
        // With single cached token, softmax is trivially 1.0 so output = value
        // All heads should produce the same output (same KV head)
        let head0: Vec<f32> = out_cpu[..head_size].to_vec();
        let head1: Vec<f32> = out_cpu[head_size..2 * head_size].to_vec();
        for (a, b) in head0.iter().zip(head1.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "GQA heads should match: head0={:?} head1={:?}",
                head0,
                head1
            );
        }
    }

    #[test]
    fn test_cuda_paged_attention_multi_seq() {
        // Test batched attention with 2 sequences
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 4;
        let num_kv_heads = 1;
        let num_heads = 1;
        let head_size = 4;
        let dtype = DType::F32;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Seq 0: 1 token in block 0, K=[1,0,0,0], V=[1,0,0,0]
        // Seq 1: 1 token in block 1, K=[0,0,0,1], V=[0,0,0,1]
        let key = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 0.0]], [[0.0f32, 0.0, 0.0, 1.0]]],
            &dev,
        )
        .unwrap();
        let value = Tensor::new(
            &[[[1.0f32, 0.0, 0.0, 0.0]], [[0.0f32, 0.0, 0.0, 1.0]]],
            &dev,
        )
        .unwrap();
        let slot_mapping = Tensor::new(&[0i32, 16], &dev).unwrap(); // block 0 slot 0, block 1 slot 0
        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        // Both sequences query with identity-ish vectors
        let query = Tensor::new(
            &[
                [[1.0f32, 0.0, 0.0, 0.0]], // seq 0
                [[0.0f32, 0.0, 0.0, 1.0]], // seq 1
            ],
            &dev,
        )
        .unwrap();
        let output = Tensor::zeros((2, num_heads, head_size), dtype, &dev).unwrap();
        let block_tables = Tensor::new(&[[0i32], [1i32]], &dev).unwrap();
        let context_lens = Tensor::new(&[1i32, 1], &dev).unwrap();

        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads,
            scale: 1.0 / (head_size as f32).sqrt(),
            max_context_len: 1,
        };

        backend
            .paged_attention(
                &output,
                &query,
                &kc[0],
                &vc[0],
                &block_tables,
                &context_lens,
                &config,
            )
            .expect("batched paged_attention failed on CUDA");

        let out_cpu: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
        // Seq 0 output should be V0 = [1,0,0,0], Seq 1 output should be V1 = [0,0,0,1]
        assert!(
            out_cpu[0] > 0.9,
            "seq 0 output[0] should be ~1.0: {:?}",
            &out_cpu[..head_size]
        );
        assert!(
            out_cpu[head_size + 3] > 0.9,
            "seq 1 output[3] should be ~1.0: {:?}",
            &out_cpu[head_size..]
        );
    }

    /// Cross-validate CUDA results against CPU backend.
    #[test]
    fn test_cuda_vs_cpu_paged_attention() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let cuda_backend = CudaBackend::new(0).unwrap();
        let cpu_backend = crate::serving::kernels::CpuBackend::new();

        let num_blocks = 2;
        let num_kv_heads = 2;
        let num_heads = 2;
        let head_size = 8;
        let dtype = DType::F32;

        // Allocate caches on both devices
        let (kc_cuda, vc_cuda) = cuda_backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();
        let (kc_cpu, vc_cpu) = cpu_backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &Device::Cpu)
            .unwrap();

        // Same random-ish key/value data
        let n = 3; // 3 tokens
        let kv_data: Vec<f32> = (0..(n * num_kv_heads * head_size))
            .map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8)
            .collect();

        let key_cuda =
            Tensor::from_vec(kv_data.clone(), (n, num_kv_heads, head_size), &dev).unwrap();
        let val_cuda =
            Tensor::from_vec(kv_data.clone(), (n, num_kv_heads, head_size), &dev).unwrap();
        let key_cpu = Tensor::from_vec(
            kv_data.clone(),
            (n, num_kv_heads, head_size),
            &Device::Cpu,
        )
        .unwrap();
        let val_cpu =
            Tensor::from_vec(kv_data, (n, num_kv_heads, head_size), &Device::Cpu).unwrap();

        let slots = &[0i32, 1, 2];
        let sm_cuda = Tensor::new(slots, &dev).unwrap();
        let sm_cpu = Tensor::new(slots, &Device::Cpu).unwrap();

        cuda_backend
            .reshape_and_cache(&key_cuda, &val_cuda, &kc_cuda[0], &vc_cuda[0], &sm_cuda)
            .unwrap();
        cpu_backend
            .reshape_and_cache(&key_cpu, &val_cpu, &kc_cpu[0], &vc_cpu[0], &sm_cpu)
            .unwrap();

        // Verify caches match
        let kc_cuda_data: Vec<f32> = kc_cuda[0].flatten_all().unwrap().to_vec1().unwrap();
        let kc_cpu_data: Vec<f32> = kc_cpu[0].flatten_all().unwrap().to_vec1().unwrap();
        for (i, (a, b)) in kc_cuda_data.iter().zip(kc_cpu_data.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "key cache mismatch at {i}: cuda={a}, cpu={b}"
            );
        }

        // Now run paged attention on both
        let q_data: Vec<f32> = (0..(num_heads * head_size))
            .map(|i| ((i * 11 + 5) % 13) as f32 * 0.1 - 0.6)
            .collect();

        let q_cuda = Tensor::from_vec(q_data.clone(), (1, num_heads, head_size), &dev).unwrap();
        let q_cpu =
            Tensor::from_vec(q_data, (1, num_heads, head_size), &Device::Cpu).unwrap();

        let out_cuda = Tensor::zeros((1, num_heads, head_size), dtype, &dev).unwrap();
        let out_cpu = Tensor::zeros((1, num_heads, head_size), dtype, &Device::Cpu).unwrap();

        let bt_cuda = Tensor::new(&[[0i32]], &dev).unwrap();
        let bt_cpu = Tensor::new(&[[0i32]], &Device::Cpu).unwrap();
        let cl_cuda = Tensor::new(&[3i32], &dev).unwrap();
        let cl_cpu = Tensor::new(&[3i32], &Device::Cpu).unwrap();

        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads,
            scale: 1.0 / (head_size as f32).sqrt(),
            max_context_len: 3,
        };

        cuda_backend
            .paged_attention(
                &out_cuda,
                &q_cuda,
                &kc_cuda[0],
                &vc_cuda[0],
                &bt_cuda,
                &cl_cuda,
                &config,
            )
            .unwrap();
        cpu_backend
            .paged_attention(
                &out_cpu,
                &q_cpu,
                &kc_cpu[0],
                &vc_cpu[0],
                &bt_cpu,
                &cl_cpu,
                &config,
            )
            .unwrap();

        let cuda_out: Vec<f32> = out_cuda.flatten_all().unwrap().to_vec1().unwrap();
        let cpu_out: Vec<f32> = out_cpu.flatten_all().unwrap().to_vec1().unwrap();

        for (i, (a, b)) in cuda_out.iter().zip(cpu_out.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "attention output mismatch at {i}: cuda={a}, cpu={b}"
            );
        }
    }

    // ─── F16 Tests ───────────────────────────────────────────────────────

    /// Helper to convert f32 data to F16 tensor on CUDA device.
    fn f32_to_f16_tensor(data: &[f32], shape: impl Into<candle_core::Shape>, dev: &Device) -> Tensor {
        let f32_tensor = Tensor::from_vec(data.to_vec(), shape, dev).unwrap();
        f32_tensor.to_dtype(DType::F16).unwrap()
    }

    #[test]
    fn test_cuda_f16_allocate_kv_caches() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let (kc, vc) = backend
            .allocate_kv_caches(1, 4, 2, 8, DType::F16, &dev)
            .expect("allocate F16 KV caches failed");

        // x = 16/2 = 8 for F16
        assert_eq!(kc[0].dims(), &[4, 2, 1, BLOCK_SIZE, 8]);
        assert_eq!(vc[0].dims(), &[4, 2, 8, BLOCK_SIZE]);
        assert_eq!(kc[0].dtype(), DType::F16);
    }

    #[test]
    fn test_cuda_f16_reshape_and_cache() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 2;
        let num_kv_heads = 1;
        let head_size = 8;
        let dtype = DType::F16;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Write a token with known values in F16
        let data: Vec<f32> = (0..head_size).map(|i| (i as f32) * 0.5).collect();
        let key = f32_to_f16_tensor(&data, (1, num_kv_heads, head_size), &dev);
        let value = f32_to_f16_tensor(&data, (1, num_kv_heads, head_size), &dev);
        let slot_mapping = Tensor::new(&[0i32], &dev).unwrap();

        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .expect("F16 reshape_and_cache failed");

        // Read back as F32 to verify
        let vc_f32 = vc[0].to_dtype(DType::F32).unwrap();
        let vc_cpu: Vec<f32> = vc_f32.flatten_all().unwrap().to_vec1().unwrap();
        // Value at d=0, block_size offset=0 should be 0.0
        assert!((vc_cpu[0] - 0.0).abs() < 0.01, "F16 value d=0: {}", vc_cpu[0]);
        // Value at d=1, offset = d * block_size + 0 = 1 * 16 = 16
        assert!((vc_cpu[16] - 0.5).abs() < 0.01, "F16 value d=1: {}", vc_cpu[16]);
    }

    #[test]
    fn test_cuda_f16_copy_blocks() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 4;
        let num_kv_heads = 1;
        let head_size = 8;
        let dtype = DType::F16;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Write a token into block 0
        let data: Vec<f32> = (0..head_size).map(|i| (i as f32) + 1.0).collect();
        let key = f32_to_f16_tensor(&data, (1, num_kv_heads, head_size), &dev);
        let value = f32_to_f16_tensor(&data, (1, num_kv_heads, head_size), &dev);
        let slot_mapping = Tensor::new(&[0i32], &dev).unwrap();
        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        // Copy block 0 -> block 2
        let x = 16 / dtype.size_in_bytes();
        let numel_per_block = num_kv_heads * (head_size / x) * BLOCK_SIZE * x;
        let block_mapping = Tensor::new(&[0i32, 2], &dev).unwrap();
        backend
            .copy_blocks(&kc[0], &vc[0], &block_mapping, numel_per_block)
            .expect("F16 copy_blocks failed");

        // Verify blocks match
        let kc_f32 = kc[0].to_dtype(DType::F32).unwrap();
        let kc_cpu: Vec<f32> = kc_f32.flatten_all().unwrap().to_vec1().unwrap();
        for i in 0..numel_per_block {
            assert!(
                (kc_cpu[i] - kc_cpu[2 * numel_per_block + i]).abs() < 0.01,
                "F16 key cache mismatch at offset {i}"
            );
        }
    }

    #[test]
    fn test_cuda_f16_paged_attention() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let backend = CudaBackend::new(0).unwrap();
        let num_blocks = 2;
        let num_kv_heads = 1;
        let num_heads = 1;
        // F16 requires head_size >= 8 because x = 16/2 = 8 and key cache dim = head_size/x
        let head_size = 8;
        let dtype = DType::F16;

        let (kc, vc) = backend
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, &dev)
            .unwrap();

        // Cache 1 token: K=[1,0,0,0,0,0,0,0], V=[1,0,0,0,0,0,0,0]
        let mut k_data = vec![0.0f32; head_size];
        k_data[0] = 1.0;
        let key = f32_to_f16_tensor(&k_data, (1, num_kv_heads, head_size), &dev);
        let value = f32_to_f16_tensor(&k_data, (1, num_kv_heads, head_size), &dev);
        let slot_mapping = Tensor::new(&[0i32], &dev).unwrap();
        backend
            .reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        // Query = [1,0,0,0,...] — should match perfectly, output = V = [1,0,0,0,...]
        let query = f32_to_f16_tensor(&k_data, (1, num_heads, head_size), &dev);
        let output = Tensor::zeros((1, num_heads, head_size), dtype, &dev).unwrap();
        let block_tables = Tensor::new(&[[0i32]], &dev).unwrap();
        let context_lens = Tensor::new(&[1i32], &dev).unwrap();

        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads,
            scale: 1.0 / (head_size as f32).sqrt(),
            max_context_len: 1,
        };

        backend
            .paged_attention(
                &output, &query, &kc[0], &vc[0],
                &block_tables, &context_lens, &config,
            )
            .expect("F16 paged_attention failed");

        // Single cached token → softmax = 1.0 → output = value
        let out_f32 = output.to_dtype(DType::F32).unwrap();
        let out_cpu: Vec<f32> = out_f32.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            out_cpu[0] > 0.9,
            "F16 attention output[0] should be ~1.0: {:?}",
            out_cpu
        );
        assert!(
            out_cpu[1].abs() < 0.1,
            "F16 attention output[1] should be ~0.0: {:?}",
            out_cpu
        );
    }

    #[test]
    fn test_cuda_detect_backend() {
        if cuda_device().is_none() {
            eprintln!("SKIP: no CUDA device");
            return;
        }
        let backend = crate::serving::kernels::detect_backend(None);
        assert_eq!(backend.name(), "cuda");
    }

    #[test]
    fn test_cuda_gptq_dequant_f32() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        // Create a small GPTQ-quantized layer on CPU, then move to GPU
        let w = Tensor::randn(0f32, 0.1, (8, 16), &Device::Cpu).unwrap();
        let gl = crate::serving::quantization::GptqLinear::from_float(&w, None, 8).unwrap();

        // Get the CPU dequantized result for reference
        let w_cpu = gl.dequantize(DType::F32).unwrap();

        // Move packed data to GPU
        let qweight_gpu = gl.qweight.to_device(&dev).unwrap();
        let scales_gpu = gl.scales.to_dtype(DType::F32).unwrap().to_device(&dev).unwrap();
        let qzeros_gpu = gl.qzeros.to_device(&dev).unwrap();

        // Run CUDA dequant kernel
        let w_gpu = backend.gptq_dequantize(
            &qweight_gpu,
            &scales_gpu,
            &qzeros_gpu,
            16, // in_features
            8,  // out_features
            8,  // group_size
            DType::F32,
        ).unwrap();

        assert_eq!(w_gpu.dims(), &[8, 16]);

        // Compare GPU result with CPU reference
        let w_gpu_host: Vec<f32> = w_gpu.to_vec2().unwrap().into_iter().flatten().collect();
        let w_cpu_host: Vec<f32> = w_cpu.to_vec2().unwrap().into_iter().flatten().collect();

        let mut max_diff: f32 = 0.0;
        for (g, c) in w_gpu_host.iter().zip(w_cpu_host.iter()) {
            let diff = (g - c).abs();
            if diff > max_diff { max_diff = diff; }
        }

        assert!(
            max_diff < 0.01,
            "CUDA vs CPU GPTQ dequant max_diff = {max_diff} (should be < 0.01)"
        );
    }

    #[test]
    fn test_cuda_gptq_dequant_f16() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        let w = Tensor::randn(0f32, 0.1, (16, 32), &Device::Cpu).unwrap();
        let gl = crate::serving::quantization::GptqLinear::from_float(&w, None, 8).unwrap();

        // Move to GPU
        let qweight_gpu = gl.qweight.to_device(&dev).unwrap();
        let scales_gpu = gl.scales.to_dtype(DType::F16).unwrap().to_device(&dev).unwrap();
        let qzeros_gpu = gl.qzeros.to_device(&dev).unwrap();

        let w_gpu = backend.gptq_dequantize(
            &qweight_gpu,
            &scales_gpu,
            &qzeros_gpu,
            32, // in_features
            16, // out_features
            8,  // group_size
            DType::F16,
        ).unwrap();

        assert_eq!(w_gpu.dims(), &[16, 32]);
        assert_eq!(w_gpu.dtype(), DType::F16);

        // Verify not all zeros (basic sanity check)
        let sum: f32 = w_gpu.to_dtype(DType::F32).unwrap()
            .abs().unwrap()
            .sum_all().unwrap()
            .to_scalar().unwrap();
        assert!(sum > 0.01, "GPTQ F16 dequant should produce non-zero output, got sum={sum}");
    }

    // ─── Fused kernel CUDA tests ─────────────────────────────────────────

    #[test]
    fn test_cuda_fused_silu_mul() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        // Create test data on GPU
        let gate_data: Vec<f32> = (0..512).map(|i| (i as f32 - 256.0) * 0.01).collect();
        let up_data: Vec<f32> = (0..512).map(|i| ((i * 7 + 3) % 100) as f32 * 0.02 - 1.0).collect();

        let gate = Tensor::from_vec(gate_data.clone(), (4, 128), &dev).unwrap();
        let up = Tensor::from_vec(up_data.clone(), (4, 128), &dev).unwrap();

        let result = backend.fused_silu_mul(&gate, &up).unwrap();
        assert_eq!(result.dims(), &[4, 128]);

        // Compare with CPU reference
        let gate_cpu = Tensor::from_vec(gate_data, (4, 128), &Device::Cpu).unwrap();
        let up_cpu = Tensor::from_vec(up_data, (4, 128), &Device::Cpu).unwrap();
        let silu_gate = candle_nn::ops::silu(&gate_cpu).unwrap();
        let expected = (silu_gate * &up_cpu).unwrap();

        let result_host: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        let expected_host: Vec<f32> = expected.flatten_all().unwrap().to_vec1().unwrap();

        let mut max_diff: f32 = 0.0;
        for (r, e) in result_host.iter().zip(expected_host.iter()) {
            let diff = (r - e).abs();
            if diff > max_diff { max_diff = diff; }
        }
        assert!(
            max_diff < 1e-4,
            "CUDA fused_silu_mul vs CPU: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_cuda_fused_silu_mul_f16() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        let gate_data: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let up_data: Vec<f32> = (0..64).map(|i| ((i * 3 + 1) % 20) as f32 * 0.1 - 1.0).collect();

        let gate = Tensor::from_vec(gate_data, (2, 32), &dev).unwrap().to_dtype(DType::F16).unwrap();
        let up = Tensor::from_vec(up_data, (2, 32), &dev).unwrap().to_dtype(DType::F16).unwrap();

        let result = backend.fused_silu_mul(&gate, &up).unwrap();
        assert_eq!(result.dims(), &[2, 32]);
        assert_eq!(result.dtype(), DType::F16);

        // Verify non-zero output
        let sum: f32 = result.to_dtype(DType::F32).unwrap()
            .abs().unwrap().sum_all().unwrap().to_scalar().unwrap();
        assert!(sum > 0.01, "F16 fused_silu_mul should produce non-zero output");
    }

    /// Graph-safe bias add must match candle's broadcast_add (all dtypes,
    /// non-zero start offset for the bias view).
    #[test]
    fn test_cuda_bias_add_matches_broadcast_add() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();
        let x = Tensor::randn(0f32, 1.0, (5, 96), &dev).unwrap();
        let b_full = Tensor::randn(0f32, 1.0, 100, &dev).unwrap();
        let b = b_full.narrow(0, 4, 96).unwrap();
        for (dtype, tol) in [(DType::F32, 1e-6f32), (DType::F16, 1e-2), (DType::BF16, 5e-2)] {
            let (x, b) = (x.to_dtype(dtype).unwrap(), b.to_dtype(dtype).unwrap());
            let want: Vec<f32> = x.broadcast_add(&b).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let got: Vec<f32> = backend.bias_add(&x, &b).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < tol, "{dtype:?}: max diff {d}");
        }
        // Offset bias view (narrow) must also be honoured in F32 without a copy.
        let got: Vec<f32> = backend.bias_add(&x, &b_full.narrow(0, 4, 96).unwrap()).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let want: Vec<f32> = x.broadcast_add(&b).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, want);
    }

    /// The CUDA kernel must match the candle reference for both pairings,
    /// including partial rotary (rope_dim < head_size) and every dtype.
    /// Regression: the kernel was hard-wired to interleaved pairs, so every
    /// HF (NeoX) checkpoint got the wrong rotation on CUDA (Qwen2.5 garbage).
    #[test]
    fn test_cuda_fused_rope() {
        use crate::serving::kernels::backend::{rope_reference, RopeStyle};
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        let total_tokens = 4;
        let num_heads = 3;
        let pos = [0u32, 1, 5, 100];
        for (head_size, rope_dim) in [(8usize, 8usize), (64, 64), (16, 8)] {
            let n = total_tokens * num_heads * head_size;
            let x_data: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32) * 0.02 - 1.0).collect();
            let x_cpu = Tensor::from_vec(x_data, (total_tokens, num_heads, head_size), &Device::Cpu).unwrap();
            let positions_cpu = Tensor::new(&pos, &Device::Cpu).unwrap();
            let (cos, sin) = crate::serving::models::attention::precompute_rope(
                rope_dim, 10000.0, 128, &Device::Cpu,
            ).unwrap();
            let (cos_gpu, sin_gpu) = (cos.to_device(&dev).unwrap(), sin.to_device(&dev).unwrap());
            let positions = positions_cpu.to_device(&dev).unwrap();

            for style in [RopeStyle::Neox, RopeStyle::Interleaved] {
                let expected: Vec<f32> = rope_reference(
                    &x_cpu, &positions_cpu, &cos, &sin, head_size, rope_dim, style,
                ).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::F16, 5e-3), (DType::BF16, 3e-2)] {
                    let x = x_cpu.to_device(&dev).unwrap().to_dtype(dtype).unwrap();
                    let got: Vec<f32> = backend.fused_rope(
                        &x, &positions, &cos_gpu, &sin_gpu, num_heads, head_size, rope_dim, style,
                    ).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                    let max_diff = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                    assert!(
                        max_diff < tol,
                        "fused_rope {style:?} {dtype:?} head={head_size} rope={rope_dim}: max_diff={max_diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_cuda_fused_rope_position_zero_identity() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        let num_heads = 2;
        let head_size = 4;
        let rope_dim = 4;

        let x_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let x = Tensor::from_vec(x_data.clone(), (1, num_heads, head_size), &dev).unwrap();
        let positions = Tensor::new(&[0u32], &dev).unwrap();

        let (cos, sin) = crate::serving::models::attention::precompute_rope(
            rope_dim, 10000.0, 128, &Device::Cpu,
        ).unwrap();
        let cos_gpu = cos.to_device(&dev).unwrap();
        let sin_gpu = sin.to_device(&dev).unwrap();

        let result = backend.fused_rope(
            &x, &positions, &cos_gpu, &sin_gpu,
            num_heads, head_size, rope_dim, crate::serving::kernels::RopeStyle::Neox,
        ).unwrap();

        let result_host: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        for (i, (r, orig)) in result_host.iter().zip(x_data.iter()).enumerate() {
            assert!(
                (r - orig).abs() < 1e-4,
                "pos-0 CUDA identity failed at {i}: got {r}, expected {orig}"
            );
        }
    }

    #[test]
    fn test_cuda_fused_rmsnorm() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        let x = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();
        let weight = Tensor::randn(0f32, 1.0, 128, &Device::Cpu).unwrap();
        let eps = 1e-5f32;

        // CPU reference
        let reference = candle_nn::ops::rms_norm(&x, &weight, eps).unwrap();
        let ref_data: Vec<f32> = reference.flatten_all().unwrap().to_vec1().unwrap();

        // CUDA
        let x_gpu = x.to_device(&dev).unwrap();
        let weight_gpu = weight.to_device(&dev).unwrap();
        let result = backend.fused_rmsnorm(&x_gpu, &weight_gpu, eps).unwrap();
        let result_data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();

        let max_diff = ref_data.iter().zip(result_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "CUDA fused_rmsnorm vs CPU: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_cuda_fused_rmsnorm_f16() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();

        let x = Tensor::randn(0f32, 0.5, (4, 64), &Device::Cpu).unwrap();
        let x_f16 = x.to_dtype(DType::F16).unwrap().to_device(&dev).unwrap();
        let weight = Tensor::ones(64, DType::F32, &Device::Cpu).unwrap().to_device(&dev).unwrap();
        let eps = 1e-5f32;

        let result = backend.fused_rmsnorm(&x_f16, &weight, eps).unwrap();
        assert_eq!(result.dtype(), DType::F16);
        assert_eq!(result.dims(), &[4, 64]);

        let result_f32: Vec<f32> = result.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let sum: f32 = result_f32.iter().map(|v| v.abs()).sum();
        assert!(sum > 0.1, "F16 fused_rmsnorm should produce non-zero output, got sum={sum}");
    }

    #[test]
    fn test_cuda_fused_add_rmsnorm() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();
        let x = Tensor::randn(0f32, 1.0, (4, 64), &dev).unwrap();
        let residual = Tensor::randn(0f32, 1.0, (4, 64), &dev).unwrap();
        let weight = Tensor::randn(0f32, 1.0, 64, &dev).unwrap();
        let eps = 1e-5f32;

        let (normed, x_out) = backend.fused_add_rmsnorm(&x, &residual, &weight, eps).unwrap();
        assert_eq!(normed.dims(), &[4, 64]);
        assert_eq!(x_out.dims(), &[4, 64]);

        // Cross-validate against CPU reference
        let x_cpu = x.to_device(&Device::Cpu).unwrap();
        let res_cpu = residual.to_device(&Device::Cpu).unwrap();
        let w_cpu = weight.to_device(&Device::Cpu).unwrap();
        let ref_x = (&x_cpu + &res_cpu).unwrap();
        let ref_norm = candle_nn::ops::rms_norm(&ref_x, &w_cpu, eps).unwrap();

        let x_out_cpu: Vec<f32> = x_out.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let ref_x_data: Vec<f32> = ref_x.flatten_all().unwrap().to_vec1().unwrap();
        let x_max_diff: f32 = x_out_cpu.iter().zip(ref_x_data.iter())
            .map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(x_max_diff < 1e-4, "x_out diff={x_max_diff}");

        let normed_cpu: Vec<f32> = normed.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let ref_norm_data: Vec<f32> = ref_norm.flatten_all().unwrap().to_vec1().unwrap();
        let n_max_diff: f32 = normed_cpu.iter().zip(ref_norm_data.iter())
            .map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(n_max_diff < 1e-4, "normed diff={n_max_diff}");
    }

    #[test]
    fn test_cuda_fused_add_rmsnorm_f16() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => { eprintln!("SKIP: no CUDA device"); return; }
        };
        let backend = CudaBackend::new(0).unwrap();
        let x = Tensor::randn(0f32, 1.0, (4, 64), &dev).unwrap().to_dtype(DType::F16).unwrap();
        let residual = Tensor::randn(0f32, 1.0, (4, 64), &dev).unwrap().to_dtype(DType::F16).unwrap();
        let weight = Tensor::randn(0f32, 1.0, 64, &dev).unwrap();
        let eps = 1e-5f32;

        let (normed, x_out) = backend.fused_add_rmsnorm(&x, &residual, &weight, eps).unwrap();
        assert_eq!(normed.dtype(), DType::F16);
        assert_eq!(x_out.dtype(), DType::F16);
        assert_eq!(normed.dims(), &[4, 64]);
        assert_eq!(x_out.dims(), &[4, 64]);

        // Verify non-zero
        let sum: f32 = normed.to_dtype(DType::F32).unwrap().flatten_all().unwrap()
            .to_vec1::<f32>().unwrap().iter().map(|v| v.abs()).sum();
        assert!(sum > 0.1, "F16 fused_add_rmsnorm should produce non-zero output");
    }

    // ─── gather_kv + paged_attention_v1 race (13-01) ────────────────────

    /// CUDA gather_kv equals the CPU gather of the same cache contents and the
    /// tokens originally written, for f32/f16/bf16 caches with GQA.
    #[test]
    fn cuda_gather_kv_matches_cpu() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let (hkv, hs) = (2usize, 64usize);
        let table: [[i32; 3]; 3] = [[7, 2, 11], [4, 9, 1], [5, 3, 8]];
        let flat: Vec<i32> = table.iter().flatten().copied().collect();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for ctx_lens in [[1usize, 15, 40], [16, 17, 40]] {
                let (kc, vc) = cuda.allocate_kv_caches(1, 12, hkv, hs, dtype, &dev).unwrap();
                let mut want_k = Vec::new();
                let mut want_v = Vec::new();
                for (s, &n) in ctx_lens.iter().enumerate() {
                    let k: Vec<f32> = (0..n * hkv * hs)
                        .map(|i| ((s * 7919 + i * 31) % 997) as f32 / 97.0 - 5.0)
                        .collect();
                    let v: Vec<f32> = k.iter().map(|x| 0.5 - x).collect();
                    let slots: Vec<i32> = (0..n)
                        .map(|t| table[s][t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32)
                        .collect();
                    let kt = Tensor::from_vec(k.clone(), (n, hkv, hs), &dev).unwrap().to_dtype(dtype).unwrap();
                    let vt = Tensor::from_vec(v.clone(), (n, hkv, hs), &dev).unwrap().to_dtype(dtype).unwrap();
                    let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
                    cuda.reshape_and_cache(&kt, &vt, &kc[0], &vc[0], &sm).unwrap();
                    want_k.push(kt);
                    want_v.push(vt);
                }
                let want_k = Tensor::cat(&want_k, 0).unwrap();
                let want_v = Tensor::cat(&want_v, 0).unwrap();
                let bt = Tensor::from_vec(flat.clone(), (3, 3), &dev).unwrap();
                let (k, v) = cuda
                    .gather_kv(&kc[0], &vc[0], &bt, &ctx_lens, hkv, hs, BLOCK_SIZE, dtype)
                    .unwrap();
                assert_eq!(k.dtype(), dtype);
                let as_f32 = |t: &Tensor| -> Vec<f32> {
                    t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
                };
                assert_eq!(as_f32(&k), as_f32(&want_k), "{dtype:?} {ctx_lens:?} K");
                assert_eq!(as_f32(&v), as_f32(&want_v), "{dtype:?} {ctx_lens:?} V");

                // CPU gather over the same cache contents.
                let kc_cpu = kc[0].to_device(&Device::Cpu).unwrap();
                let vc_cpu = vc[0].to_device(&Device::Cpu).unwrap();
                let bt_cpu = bt.to_device(&Device::Cpu).unwrap();
                let (k2, v2) = cpu
                    .gather_kv(&kc_cpu, &vc_cpu, &bt_cpu, &ctx_lens, hkv, hs, BLOCK_SIZE, DType::F32)
                    .unwrap();
                assert_eq!(as_f32(&k), as_f32(&k2), "{dtype:?} {ctx_lens:?} K vs cpu");
                assert_eq!(as_f32(&v), as_f32(&v2), "{dtype:?} {ctx_lens:?} V vs cpu");

                // out_dtype cast path
                let (k3, _) = cuda
                    .gather_kv(&kc[0], &vc[0], &bt, &ctx_lens, hkv, hs, BLOCK_SIZE, DType::F32)
                    .unwrap();
                assert_eq!(k3.dtype(), DType::F32);
                assert_eq!(as_f32(&k3), as_f32(&k));
            }
        }
    }

    /// Long-context decode with head_size 256 (all 8 warps of the 256-thread
    /// block hold query dims) exercises the per-token shared-memory score
    /// handoff that used to race on warp_dots[0].
    #[test]
    fn cuda_paged_attention_v1_matches_cpu_long_context() {
        let dev = match cuda_device() {
            Some(d) => d,
            None => {
                eprintln!("SKIP: no CUDA device");
                return;
            }
        };
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let (nh, hkv, hs) = (4usize, 2usize, 256usize);
        let ctx = 300usize;
        let nblk = ctx.div_ceil(BLOCK_SIZE);
        let num_seqs = 2usize;
        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 2654435761usize) ^ seed) % 1000) as f32 / 500.0 - 1.0).collect()
        };
        let (kc_g, vc_g) = cuda.allocate_kv_caches(1, nblk * num_seqs, hkv, hs, DType::F32, &dev).unwrap();
        let (kc_c, vc_c) = cpu.allocate_kv_caches(1, nblk * num_seqs, hkv, hs, DType::F32, &Device::Cpu).unwrap();
        let mut bt = Vec::new();
        for s in 0..num_seqs {
            // Reverse block order per sequence so the table is non-trivial.
            let blocks: Vec<i32> = (0..nblk).rev().map(|b| (s * nblk + b) as i32).collect();
            let slots: Vec<i32> = (0..ctx)
                .map(|t| blocks[t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32)
                .collect();
            let k = gen(ctx * hkv * hs, 17 + s);
            let v = gen(ctx * hkv * hs, 91 + s);
            for (kc, vc, d) in [(&kc_g, &vc_g, &dev), (&kc_c, &vc_c, &Device::Cpu)] {
                let kt = Tensor::from_vec(k.clone(), (ctx, hkv, hs), d).unwrap();
                let vt = Tensor::from_vec(v.clone(), (ctx, hkv, hs), d).unwrap();
                let sm = Tensor::new(slots.as_slice(), d).unwrap();
                let backend: &dyn KernelBackend = if d.is_cuda() { &cuda } else { &cpu };
                backend.reshape_and_cache(&kt, &vt, &kc[0], &vc[0], &sm).unwrap();
            }
            bt.extend(blocks);
        }
        let q = gen(num_seqs * nh * hs, 5);
        let config = PagedAttentionConfig {
            head_size: hs,
            num_kv_heads: hkv,
            scale: 1.0 / (hs as f32).sqrt(),
            max_context_len: ctx,
        };
        let mut outs = Vec::new();
        for d in [&dev, &Device::Cpu] {
            let backend: &dyn KernelBackend = if d.is_cuda() { &cuda } else { &cpu };
            let (kc, vc) = if d.is_cuda() { (&kc_g, &vc_g) } else { (&kc_c, &vc_c) };
            let qt = Tensor::from_vec(q.clone(), (num_seqs, nh, hs), d).unwrap();
            let out = Tensor::zeros((num_seqs, nh, hs), DType::F32, d).unwrap();
            let btt = Tensor::from_vec(bt.clone(), (num_seqs, nblk), d).unwrap();
            let cl = Tensor::new(&vec![ctx as i32; num_seqs][..], d).unwrap();
            backend.paged_attention(&out, &qt, &kc[0], &vc[0], &btt, &cl, &config).unwrap();
            outs.push(out.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        }
        let max_diff = outs[0].iter().zip(&outs[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_diff < 1e-3, "paged_attention_v1 cuda vs cpu max diff {max_diff}");
        // Repeat on CUDA: the result must be deterministic across launches.
        for _ in 0..5 {
            let qt = Tensor::from_vec(q.clone(), (num_seqs, nh, hs), &dev).unwrap();
            let out = Tensor::zeros((num_seqs, nh, hs), DType::F32, &dev).unwrap();
            let btt = Tensor::from_vec(bt.clone(), (num_seqs, nblk), &dev).unwrap();
            let cl = Tensor::new(&vec![ctx as i32; num_seqs][..], &dev).unwrap();
            cuda.paged_attention(&out, &qt, &kc_g[0], &vc_g[0], &btt, &cl, &config).unwrap();
            let o: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(o, outs[0], "nondeterministic paged_attention_v1 output");
        }
    }

    // ─── int8 KV kernels (13-04) ─────────────────────────────────────────

    use crate::serving::kernels::kv_quant_ref::tests::{pseudo_random, Int8Planes};

    /// Serializes the int8 kernel tests with every other graph-capturing
    /// CUDA test (one process-wide lock: a capture is invalidated by
    /// concurrent work from another test thread). The command itself runs
    /// under the GPU flock.
    fn int8_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::serving::testing::gpu_test_lock()
    }

    fn host_f32(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
    }

    fn planes_to_cpu(p: &Int8Planes) -> Int8Planes {
        Int8Planes {
            k: p.k.to_device(&Device::Cpu).unwrap(),
            v: p.v.to_device(&Device::Cpu).unwrap(),
            ks: p.ks.to_device(&Device::Cpu).unwrap(),
            vs: p.vs.to_device(&Device::Cpu).unwrap(),
            sm: p.sm.as_ref().map(|s| s.to_device(&Device::Cpu).unwrap()),
        }
    }

    /// Writes `ctx[s]` tokens per sequence through CUDA reshape_and_cache_quant
    /// (activation dtype `dtype`) and the CPU reference (on the same rounded
    /// values). Returns (cuda planes, cpu planes, flat block table, max_blocks).
    #[allow(clippy::type_complexity)]
    fn int8_fill(
        cuda: &CudaBackend,
        dev: &Device,
        dtype: DType,
        ctx: &[usize],
        hkv: usize,
        hs: usize,
        seed: u64,
    ) -> (Int8Planes, Int8Planes, Vec<i32>, usize) {
        int8_fill_sm(cuda, dev, dtype, ctx, hkv, hs, seed, None)
    }

    /// [`int8_fill`] with an optional K smoothing plane (`[hkv * hs]`, 13-06b)
    /// on both the CUDA and the CPU planes.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn int8_fill_sm(
        cuda: &CudaBackend,
        dev: &Device,
        dtype: DType,
        ctx: &[usize],
        hkv: usize,
        hs: usize,
        seed: u64,
        smooth: Option<&[f32]>,
    ) -> (Int8Planes, Int8Planes, Vec<i32>, usize) {
        let cpu = crate::serving::kernels::CpuBackend::new();
        let max_blocks = ctx.iter().map(|c| c.div_ceil(BLOCK_SIZE)).max().unwrap().max(1);
        let num_blocks = max_blocks * ctx.len() + 1;
        // Reverse/interleaved physical blocks so the table is non-trivial.
        let mut bt = vec![0i32; ctx.len() * max_blocks];
        for s in 0..ctx.len() {
            for b in 0..max_blocks {
                bt[s * max_blocks + b] = (num_blocks - 1 - (b * ctx.len() + s)) as i32;
            }
        }
        let pg = Int8Planes::new(num_blocks, hkv, hs, BLOCK_SIZE, dev).with_smooth(smooth, hkv, hs, dev);
        let pc = Int8Planes::new(num_blocks, hkv, hs, BLOCK_SIZE, &Device::Cpu).with_smooth(smooth, hkv, hs, &Device::Cpu);
        for (s, &n) in ctx.iter().enumerate() {
            // Per-token magnitudes spanning 1e-2..1e2 plus an outlier channel.
            let mut k = pseudo_random(n * hkv * hs, seed + s as u64);
            let mut v = pseudo_random(n * hkv * hs, seed + 100 + s as u64);
            for t in 0..n * hkv {
                let mag = 10f32.powf(((t * 7) % 5) as f32 - 2.0);
                for d in 0..hs {
                    k[t * hs + d] *= mag;
                    // V stays O(1) so output-dtype rounding is below the decode tolerances.
                    v[t * hs + d] *= mag.min(1.0) * 0.5;
                }
                k[t * hs + (t % hs)] *= 4.0;
            }
            let mut slots: Vec<i32> = (0..n)
                .map(|t| bt[s * max_blocks + t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32)
                .collect();
            // One padding row per batch.
            slots.push(-1);
            k.extend(vec![9.0; hkv * hs]);
            v.extend(vec![9.0; hkv * hs]);
            let rows = n + 1;
            let kt = Tensor::from_vec(k, (rows, hkv, hs), dev).unwrap().to_dtype(dtype).unwrap();
            let vt = Tensor::from_vec(v, (rows, hkv, hs), dev).unwrap().to_dtype(dtype).unwrap();
            let sm = Tensor::new(slots.as_slice(), dev).unwrap();
            cuda.reshape_and_cache_quant(&kt, &vt, &pg.k, &pg.v, &pg.layer(), &sm).unwrap();
            let kc = Tensor::from_vec(host_f32(&kt), (rows, hkv, hs), &Device::Cpu).unwrap();
            let vc = Tensor::from_vec(host_f32(&vt), (rows, hkv, hs), &Device::Cpu).unwrap();
            let smc = Tensor::new(slots.as_slice(), &Device::Cpu).unwrap();
            cpu.reshape_and_cache_quant(&kc, &vc, &pc.k, &pc.v, &pc.layer(), &smc).unwrap();
        }
        (pg, pc, bt, max_blocks)
    }

    #[test]
    fn cuda_int8_reshape_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for hs in [16usize, 64, 128] {
                let (pg, pc, _, _) = int8_fill(&cuda, &dev, dtype, &[17, 40, 1], 2, hs, 3);
                let (gk, gv, gks, gvs) = planes_to_cpu(&pg).host();
                let (ck, cv, cks, cvs) = pc.host();
                let mut max_code = 0i32;
                let mut code_mismatch = 0usize;
                for (a, b) in gk.iter().zip(&ck).chain(gv.iter().zip(&cv)) {
                    let dq = ((*a as i8) as i32 - (*b as i8) as i32).abs();
                    max_code = max_code.max(dq);
                    code_mismatch += (dq != 0) as usize;
                }
                let tol = if dtype == DType::F32 { 0 } else { 1 };
                assert!(max_code <= tol, "{dtype:?} D={hs}: code diff {max_code} ({code_mismatch} codes)");
                let mut max_rel = 0f32;
                for (a, b) in gks.iter().zip(&cks).chain(gvs.iter().zip(&cvs)) {
                    let rel = (a - b).abs() / b.abs().max(1e-30);
                    max_rel = max_rel.max(if *b == 0.0 { (a - b).abs() } else { rel });
                }
                assert!(max_rel <= 1e-6, "{dtype:?} D={hs}: scale rel diff {max_rel}");
                eprintln!("cuda_int8 reshape {dtype:?} D={hs}: code mismatches {code_mismatch}, max scale rel {max_rel:e}");
            }
        }
    }

    #[test]
    fn cuda_int8_paged_attention_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let (nh, hkv) = (4usize, 2usize);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = if dtype == DType::F32 { 2e-3 } else { 2e-2 };
            for hs in [16usize, 64, 128] {
                for ctx in [[1usize, 16, 300], [17, 300, 16]] {
                    let (pg, pc, bt, mb) = int8_fill(&cuda, &dev, dtype, &ctx, hkv, hs, 50 + hs as u64);
                    let qh = pseudo_random(ctx.len() * nh * hs, 9 + hs as u64);
                    let q = Tensor::from_vec(qh, (ctx.len(), nh, hs), &dev).unwrap().to_dtype(dtype).unwrap();
                    let cfg = PagedAttentionConfig {
                        head_size: hs,
                        num_kv_heads: hkv,
                        scale: 1.0 / (hs as f32).sqrt(),
                        max_context_len: 300,
                    };
                    let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &dev).unwrap();
                    let clg = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
                    let out = Tensor::zeros((ctx.len(), nh, hs), dtype, &dev).unwrap();
                    cuda.paged_attention_quant(&out, &q, &pg.k, &pg.v, &pg.layer(), &btg, &clg, &cfg).unwrap();

                    let qc = Tensor::from_vec(host_f32(&q), (ctx.len(), nh, hs), &Device::Cpu).unwrap();
                    let btc = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &Device::Cpu).unwrap();
                    let clc = Tensor::new(&ctx.map(|c| c as i32)[..], &Device::Cpu).unwrap();
                    let outc = Tensor::zeros((ctx.len(), nh, hs), DType::F32, &Device::Cpu).unwrap();
                    cpu.paged_attention_quant(&outc, &qc, &pc.k, &pc.v, &pc.layer(), &btc, &clc, &cfg).unwrap();
                    let a = host_f32(&out);
                    let b = host_f32(&outc);
                    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    let mag = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    eprintln!("cuda_int8 paged_attention {dtype:?} D={hs} ctx={ctx:?}: max diff {diff:e} (|out| max {mag:.3})");
                    assert!(diff <= tol, "{dtype:?} D={hs} ctx={ctx:?}: diff {diff} > {tol}");
                    assert!(mag > 1e-3);
                }
            }
        }
    }

    #[test]
    fn cuda_int8_gather_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let (hkv, hs) = (2usize, 64usize);
        let ctx = [1usize, 17, 40];
        let (pg, pc, bt, mb) = int8_fill(&cuda, &dev, DType::BF16, &ctx, hkv, hs, 21);
        let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &dev).unwrap();
        let btc = Tensor::from_vec(bt, (ctx.len(), mb), &Device::Cpu).unwrap();
        for out_dtype in [DType::F32, DType::F16, DType::BF16] {
            let (k, v) = cuda
                .gather_kv_quant(&pg.k, &pg.v, &pg.layer(), &btg, &ctx, hkv, hs, BLOCK_SIZE, out_dtype)
                .unwrap();
            assert_eq!(k.dtype(), out_dtype);
            assert_eq!(k.dims(), &[58, hkv, hs]);
            // CPU reference over the CUDA-written bytes, f32 then output-dtype rounding.
            let pgc = planes_to_cpu(&pg);
            let (k2, v2) = cpu
                .gather_kv_quant(&pgc.k, &pgc.v, &pgc.layer(), &btc, &ctx, hkv, hs, BLOCK_SIZE, out_dtype)
                .unwrap();
            assert_eq!(host_f32(&k), host_f32(&k2), "{out_dtype:?} K");
            assert_eq!(host_f32(&v), host_f32(&v2), "{out_dtype:?} V");
            // And it matches the CPU-written cache (bf16 inputs may differ by one code on ties).
            let (k3, _) = cpu
                .gather_kv_quant(&pc.k, &pc.v, &pc.layer(), &btc, &ctx, hkv, hs, BLOCK_SIZE, DType::F32)
                .unwrap();
            let ks: Vec<f32> = pc.ks.flatten_all().unwrap().to_vec1().unwrap();
            let smax = ks.iter().fold(0f32, |m, v| m.max(*v));
            let diff = host_f32(&k).iter().zip(host_f32(&k3)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff <= smax * 1.01 + 0.5, "{out_dtype:?}: gather vs cpu-written diff {diff}");
        }
    }

    #[test]
    fn cuda_int8_nonfinite_input() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (nh, hkv, hs, n) = (4usize, 2usize, 64usize, 20usize);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let p = Int8Planes::new(2, hkv, hs, BLOCK_SIZE, &dev);
            let mut k = pseudo_random(n * hkv * hs, 1);
            let v = pseudo_random(n * hkv * hs, 2);
            k[5] = f32::NAN;
            k[hs + 3] = f32::INFINITY;
            k[3 * hs + 7] = f32::NEG_INFINITY;
            let mut v = v;
            v[2 * hs] = f32::NAN;
            v[4 * hs + 1] = f32::INFINITY;
            let kt = Tensor::from_vec(k, (n, hkv, hs), &dev).unwrap().to_dtype(dtype).unwrap();
            let vt = Tensor::from_vec(v, (n, hkv, hs), &dev).unwrap().to_dtype(dtype).unwrap();
            let slots: Vec<i32> = (0..n as i32).collect();
            let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
            cuda.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
            let (_, _, ks, vs) = planes_to_cpu(&p).host();
            assert!(ks.iter().chain(&vs).all(|s| s.is_finite()), "{dtype:?}: non-finite scale");
            // Token 0 / head 1 holds +Inf and token 1 / head 1 holds -Inf:
            // scale index (blk * H + h) * B + off = 16 and 17.
            for si in [16usize, 17] {
                assert!((ks[si] - 65504.0 / 127.0).abs() < 1e-2, "{dtype:?}: Inf scale {}", ks[si]);
            }
            let q = Tensor::from_vec(pseudo_random(nh * hs, 3), (1, nh, hs), &dev).unwrap().to_dtype(dtype).unwrap();
            let out = Tensor::zeros((1, nh, hs), dtype, &dev).unwrap();
            let bt = Tensor::new(&[[0i32, 1]], &dev).unwrap();
            let cl = Tensor::new(&[n as i32], &dev).unwrap();
            let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: n };
            cuda.paged_attention_quant(&out, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
            assert!(host_f32(&out).iter().all(|v| v.is_finite()), "{dtype:?}: non-finite attention output");
            let (gk, _) = cuda.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[n], hkv, hs, BLOCK_SIZE, dtype).unwrap();
            assert!(host_f32(&gk).iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn cuda_int8_supports() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        assert!(cuda.supports_kv_quant(KvQuantMode::Int8));
        assert!(cuda.supports_kv_quant(KvQuantMode::K8V4));
        assert!(!cuda.supports_kv_quant(KvQuantMode::None));
        // K8V4 over int8-shaped planes is refused by the k8v4 shape check (13-08).
        let p = Int8Planes::new(1, 1, 32, BLOCK_SIZE, &dev);
        let k8 = KvQuantLayer::new(KvQuantMode::K8V4, &p.ks, &p.vs);
        let x = Tensor::zeros((1, 1, 32), DType::F32, &dev).unwrap();
        let sm = Tensor::new(&[0i32], &dev).unwrap();
        let e = cuda.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &k8, &sm).unwrap_err().to_string();
        assert!(e.contains("k8v4"), "{e}");
    }

    #[test]
    fn cuda_int8_float_kernels_reject_u8_cache() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (h, d) = (1usize, 16usize);
        let p = Int8Planes::new(2, h, d, BLOCK_SIZE, &dev);
        let x = Tensor::zeros((1, h, d), DType::F16, &dev).unwrap();
        let sm = Tensor::new(&[0i32], &dev).unwrap();
        let bt = Tensor::new(&[[0i32]], &dev).unwrap();
        let cl = Tensor::new(&[1i32], &dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 1.0, max_context_len: 1 };
        let msg = "quantized cache passed to float kernel";
        let e1 = cuda.reshape_and_cache(&x, &x, &p.k, &p.v, &sm).unwrap_err().to_string();
        let e2 = cuda.paged_attention(&x, &x, &p.k, &p.v, &bt, &cl, &cfg).unwrap_err().to_string();
        let e3 = cuda.gather_kv(&p.k, &p.v, &bt, &[1], h, d, BLOCK_SIZE, DType::F16).unwrap_err().to_string();
        for e in [e1, e2, e3] {
            assert!(e.contains(msg), "{e}");
        }
    }

    // ─── K smoothing (13-06b) ────────────────────────────────────────────

    /// Smoothing factors with Qwen2.5-like outliers for `[hkv, hs]`.
    fn smooth_factors(hkv: usize, hs: usize, seed: u64) -> Vec<f32> {
        crate::serving::kernels::kv_quant_ref::tests::outlier_k(1, hkv, hs, seed).1
    }

    /// CUDA write / decode / gather with a K smoothing plane against the CPU
    /// reference: codes and scales bit-identical (f32), decode within the
    /// 13-04 tolerances, gather over the same bytes exactly equal.
    #[test]
    fn cuda_int8_smooth_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let (nh, hkv) = (4usize, 2usize);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = if dtype == DType::F32 { 2e-3 } else { 2e-2 };
            for hs in [16usize, 64, 128] {
                let s = smooth_factors(hkv, hs, 70 + hs as u64);
                let ctx = [17usize, 300, 16];
                let (pg, pc, bt, mb) = int8_fill_sm(&cuda, &dev, dtype, &ctx, hkv, hs, 60 + hs as u64, Some(&s));
                // Write: codes and scales.
                let (gk, gv, gks, gvs) = planes_to_cpu(&pg).host();
                let (ck, cv, cks, cvs) = pc.host();
                let mut max_code = 0i32;
                for (a, b) in gk.iter().zip(&ck).chain(gv.iter().zip(&cv)) {
                    max_code = max_code.max(((*a as i8) as i32 - (*b as i8) as i32).abs());
                }
                let code_tol = if dtype == DType::F32 { 0 } else { 1 };
                assert!(max_code <= code_tol, "{dtype:?} D={hs}: code diff {max_code}");
                if dtype == DType::F32 {
                    assert!(gks == cks && gvs == cvs, "{dtype:?} D={hs}: scales differ");
                }
                // Decode.
                let q = Tensor::from_vec(pseudo_random(ctx.len() * nh * hs, 19 + hs as u64), (ctx.len(), nh, hs), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 1.0 / (hs as f32).sqrt(), max_context_len: 300 };
                let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &dev).unwrap();
                let clg = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
                let out = Tensor::zeros((ctx.len(), nh, hs), dtype, &dev).unwrap();
                cuda.paged_attention_quant(&out, &q, &pg.k, &pg.v, &pg.layer(), &btg, &clg, &cfg).unwrap();
                let qc = Tensor::from_vec(host_f32(&q), (ctx.len(), nh, hs), &Device::Cpu).unwrap();
                let btc = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &Device::Cpu).unwrap();
                let clc = Tensor::new(&ctx.map(|c| c as i32)[..], &Device::Cpu).unwrap();
                let outc = Tensor::zeros((ctx.len(), nh, hs), DType::F32, &Device::Cpu).unwrap();
                cpu.paged_attention_quant(&outc, &qc, &pc.k, &pc.v, &pc.layer(), &btc, &clc, &cfg).unwrap();
                let (a, b) = (host_f32(&out), host_f32(&outc));
                let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                eprintln!("cuda_int8 smooth {dtype:?} D={hs}: code diff {max_code}, decode max diff {diff:e}");
                assert!(diff <= tol, "{dtype:?} D={hs}: decode diff {diff} > {tol}");
                // Gather over the CUDA bytes: exactly the CPU reference.
                let pgc = planes_to_cpu(&pg);
                for out_dtype in [DType::F32, DType::BF16] {
                    let (k, v) = cuda.gather_kv_quant(&pg.k, &pg.v, &pg.layer(), &btg, &ctx, hkv, hs, BLOCK_SIZE, out_dtype).unwrap();
                    let (k2, v2) = cpu.gather_kv_quant(&pgc.k, &pgc.v, &pgc.layer(), &btc, &ctx, hkv, hs, BLOCK_SIZE, out_dtype).unwrap();
                    assert_eq!(host_f32(&k), host_f32(&k2), "{dtype:?} D={hs} {out_dtype:?} K");
                    assert_eq!(host_f32(&v), host_f32(&v2), "{dtype:?} D={hs} {out_dtype:?} V");
                }
            }
        }
    }

    /// An all-ones smoothing plane is bit-identical to no plane on CUDA
    /// (write, decode and gather).
    #[test]
    fn cuda_int8_smooth_ones_is_identity() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (nh, hkv, hs) = (4usize, 2usize, 64usize);
        let ctx = [17usize, 40];
        let ones = vec![1.0f32; hkv * hs];
        let (p0, _, bt, mb) = int8_fill_sm(&cuda, &dev, DType::BF16, &ctx, hkv, hs, 5, None);
        let (p1, _, _, _) = int8_fill_sm(&cuda, &dev, DType::BF16, &ctx, hkv, hs, 5, Some(&ones));
        assert!(planes_to_cpu(&p0).host() == planes_to_cpu(&p1).host());
        let q = Tensor::from_vec(pseudo_random(ctx.len() * nh * hs, 6), (ctx.len(), nh, hs), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: 40 };
        let btg = Tensor::from_vec(bt, (ctx.len(), mb), &dev).unwrap();
        let clg = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
        let run = |p: &Int8Planes| {
            let out = Tensor::zeros((ctx.len(), nh, hs), DType::BF16, &dev).unwrap();
            cuda.paged_attention_quant(&out, &q, &p.k, &p.v, &p.layer(), &btg, &clg, &cfg).unwrap();
            let (k, _) = cuda.gather_kv_quant(&p.k, &p.v, &p.layer(), &btg, &ctx, hkv, hs, BLOCK_SIZE, DType::F32).unwrap();
            (host_f32(&out), host_f32(&k))
        };
        assert_eq!(run(&p0), run(&p1));
    }

    /// reshape_and_cache_quant + paged_attention_quant record into a CUDA
    /// graph (no host copies, syncs or allocations) and replay correctly
    /// with new inputs copied into the fixed buffers.
    #[test]
    fn cuda_int8_graph_capture() {
        int8_graph_capture_case(false);
    }

    /// Same with a K smoothing plane (13-06b): still exactly two kernel
    /// nodes (the plane is a fixed pointer) and replay equals eager.
    #[test]
    fn cuda_int8_smooth_graph_capture() {
        int8_graph_capture_case(true);
    }

    fn int8_graph_capture_case(smooth: bool) {
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
        let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else {
            eprintln!("SKIP: no CUDA device");
            return;
        };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (nh, hkv, hs) = (4usize, 2usize, 64usize);
        let mk = |n: usize, seed: u64| -> Tensor {
            Tensor::from_vec(pseudo_random(n * hkv * hs, seed), (n, hkv, hs), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: 64 };
        let bt = Tensor::new(&[[3i32, 1, 0, 2]], &dev).unwrap();
        let run_eager = |p: &Int8Planes, k: &Tensor, v: &Tensor, q: &Tensor, slot: i32, ctx: i32| -> Vec<f32> {
            let sm = Tensor::new(&[slot], &dev).unwrap();
            let cl = Tensor::new(&[ctx], &dev).unwrap();
            let out = Tensor::zeros((1, nh, hs), DType::BF16, &dev).unwrap();
            cuda.reshape_and_cache_quant(k, v, &p.k, &p.v, &p.layer(), &sm).unwrap();
            cuda.paged_attention_quant(&out, q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
            host_f32(&out)
        };
        // Prefill 40 tokens, then two decode steps (slots for t=40, 41).
        let slot_of = |t: usize| -> i32 { [3, 1, 0, 2][t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32 };
        let prefill_slots: Vec<i32> = (0..40).map(slot_of).collect();
        let sf = smooth.then(|| smooth_factors(hkv, hs, 77));
        let pe = Int8Planes::new(4, hkv, hs, BLOCK_SIZE, &dev).with_smooth(sf.as_deref(), hkv, hs, &dev);
        let pg = Int8Planes::new(4, hkv, hs, BLOCK_SIZE, &dev).with_smooth(sf.as_deref(), hkv, hs, &dev);
        let (k0, v0) = (mk(40, 1), mk(40, 2));
        let sm0 = Tensor::new(prefill_slots.as_slice(), &dev).unwrap();
        for p in [&pe, &pg] {
            cuda.reshape_and_cache_quant(&k0, &v0, &p.k, &p.v, &p.layer(), &sm0).unwrap();
        }
        let steps: Vec<(Tensor, Tensor, Tensor, i32, i32)> = (0..2)
            .map(|i| {
                let q = Tensor::from_vec(pseudo_random(nh * hs, 30 + i), (1, nh, hs), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                (mk(1, 10 + i), mk(1, 20 + i), q, slot_of(40 + i as usize), 41 + i as i32)
            })
            .collect();
        let eager: Vec<Vec<f32>> = steps.iter().map(|(k, v, q, s, c)| run_eager(&pe, k, v, q, *s, *c)).collect();

        // Fixed buffers.
        let (kb, vb) = (mk(1, 0), mk(1, 0));
        let qb = Tensor::zeros((1, nh, hs), DType::BF16, &dev).unwrap();
        let smb = Tensor::new(&[0i32], &dev).unwrap();
        let clb = Tensor::new(&[1i32], &dev).unwrap();
        let out = Tensor::zeros((1, nh, hs), DType::BF16, &dev).unwrap();
        let Device::Cuda(cd) = &dev else { unreachable!() };
        let stream = cd.cuda_stream();
        // Most CUDA tests in this module do not take the GPU test lock; their
        // implicit syncs can invalidate a capture in flight. A failed capture
        // executes nothing, so retry a few times on that specific error only.
        let mut attempt = 0;
        let graph = loop {
            attempt += 1;
            dev.synchronize().unwrap();
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
            let r1 = cuda.reshape_and_cache_quant(&kb, &vb, &pg.k, &pg.v, &pg.layer(), &smb);
            let r2 = cuda.paged_attention_quant(&out, &qb, &pg.k, &pg.v, &pg.layer(), &bt, &clb, &cfg);
            match crate::serving::cuda_graphs::CudaGraphExecHandle::end_capture(&stream) {
                Ok(g) => {
                    r1.unwrap();
                    r2.unwrap();
                    break g;
                }
                Err(e) if attempt < 5 && e.to_string().contains("INVALIDATED") => {
                    eprintln!("cuda_int8 graph capture attempt {attempt} invalidated by concurrent work; retrying");
                }
                Err(e) => panic!("int8 decode kernels must capture without host copies: {e}"),
            }
        };
        assert_eq!(graph.num_nodes(), 2, "exactly the two kernel launches");
        for ((k, v, q, s, c), want) in steps.iter().zip(&eager) {
            let sm = Tensor::new(&[*s], &dev).unwrap();
            let cl = Tensor::new(&[*c], &dev).unwrap();
            for (dst, src) in [(&kb, k), (&vb, v), (&qb, q), (&smb, &sm), (&clb, &cl)] {
                crate::serving::cuda_graphs::copy_tensor_data(dst, src).unwrap();
            }
            graph.launch().unwrap();
            assert_eq!(&host_f32(&out), want, "graph replay differs from eager");
        }
    }
    // ─── k8v4 KV kernels (13-08) ─────────────────────────────────────────

    use crate::serving::kernels::kv_quant_ref::tests::K8v4Planes;

    fn k8v4_to_cpu(p: &K8v4Planes) -> K8v4Planes {
        K8v4Planes {
            k: p.k.to_device(&Device::Cpu).unwrap(),
            v: p.v.to_device(&Device::Cpu).unwrap(),
            ks: p.ks.to_device(&Device::Cpu).unwrap(),
            vs: p.vs.to_device(&Device::Cpu).unwrap(),
            sm: p.sm.as_ref().map(|s| s.to_device(&Device::Cpu).unwrap()),
        }
    }

    /// [`int8_fill_sm`] for k8v4 planes: CUDA write vs CPU reference write
    /// on the same (dtype-rounded) inputs. V has per-token magnitudes and an
    /// outlier channel per row (what the H32 rotation is for).
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn k8v4_fill(
        cuda: &CudaBackend,
        dev: &Device,
        dtype: DType,
        ctx: &[usize],
        hkv: usize,
        hs: usize,
        seed: u64,
        smooth: Option<&[f32]>,
    ) -> (K8v4Planes, K8v4Planes, Vec<i32>, usize) {
        let cpu = crate::serving::kernels::CpuBackend::new();
        let max_blocks = ctx.iter().map(|c| c.div_ceil(BLOCK_SIZE)).max().unwrap().max(1);
        let num_blocks = max_blocks * ctx.len() + 1;
        let mut bt = vec![0i32; ctx.len() * max_blocks];
        for s in 0..ctx.len() {
            for b in 0..max_blocks {
                bt[s * max_blocks + b] = (num_blocks - 1 - (b * ctx.len() + s)) as i32;
            }
        }
        let pg = K8v4Planes::new(num_blocks, hkv, hs, BLOCK_SIZE, dev).with_smooth(smooth, hkv, hs, dev);
        let pc = K8v4Planes::new(num_blocks, hkv, hs, BLOCK_SIZE, &Device::Cpu).with_smooth(smooth, hkv, hs, &Device::Cpu);
        for (s, &n) in ctx.iter().enumerate() {
            let mut k = pseudo_random(n * hkv * hs, seed + s as u64);
            let mut v = pseudo_random(n * hkv * hs, seed + 100 + s as u64);
            for t in 0..n * hkv {
                let mag = 10f32.powf(((t * 7) % 5) as f32 - 2.0);
                for d in 0..hs {
                    k[t * hs + d] *= mag;
                    v[t * hs + d] *= mag.min(1.0) * 0.5;
                }
                k[t * hs + (t % hs)] *= 4.0;
                v[t * hs + (t * 5) % hs] *= 6.0;
            }
            let mut slots: Vec<i32> = (0..n)
                .map(|t| bt[s * max_blocks + t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32)
                .collect();
            slots.push(-1);
            k.extend(vec![9.0; hkv * hs]);
            v.extend(vec![9.0; hkv * hs]);
            let rows = n + 1;
            let kt = Tensor::from_vec(k, (rows, hkv, hs), dev).unwrap().to_dtype(dtype).unwrap();
            let vt = Tensor::from_vec(v, (rows, hkv, hs), dev).unwrap().to_dtype(dtype).unwrap();
            let sm = Tensor::new(slots.as_slice(), dev).unwrap();
            cuda.reshape_and_cache_quant(&kt, &vt, &pg.k, &pg.v, &pg.layer(), &sm).unwrap();
            let kc = Tensor::from_vec(host_f32(&kt), (rows, hkv, hs), &Device::Cpu).unwrap();
            let vc = Tensor::from_vec(host_f32(&vt), (rows, hkv, hs), &Device::Cpu).unwrap();
            let smc = Tensor::new(slots.as_slice(), &Device::Cpu).unwrap();
            cpu.reshape_and_cache_quant(&kc, &vc, &pc.k, &pc.v, &pc.layer(), &smc).unwrap();
        }
        (pg, pc, bt, max_blocks)
    }

    /// Max |code difference| over int8 K bytes and 4-bit V nibbles, and the
    /// number of differing codes.
    fn k8v4_code_diff(g: &K8v4Planes, c: &K8v4Planes) -> (i32, i32, usize) {
        let (gk, gv, _, _) = g.host();
        let (ck, cv, _, _) = c.host();
        let mut n = 0usize;
        let mut kd = 0i32;
        for (a, b) in gk.iter().zip(&ck) {
            let d = ((*a as i8) as i32 - (*b as i8) as i32).abs();
            kd = kd.max(d);
            n += (d != 0) as usize;
        }
        let mut vd = 0i32;
        for (a, b) in gv.iter().zip(&cv) {
            for sh in [0, 4] {
                let d = (((a >> sh) & 0xF) as i32 - ((b >> sh) & 0xF) as i32).abs();
                vd = vd.max(d);
                n += (d != 0) as usize;
            }
        }
        (kd, vd, n)
    }

    #[test]
    fn cuda_k8v4_h32_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let n = 32 * 37;
        let mut x = pseudo_random(n, 4242);
        x.iter_mut().enumerate().for_each(|(i, v)| *v *= [1e-3f32, 1.0, 300.0][i / 32 % 3]);
        let t = Tensor::from_vec(x.clone(), n, &dev).unwrap();
        {
            let (st, lay) = t.storage_and_layout();
            let sl = as_cuda(&st).unwrap().as_cuda_slice::<f32>().unwrap();
            let view = sl.slice(lay.start_offset()..);
            let func = cuda.get_func("kvq_h32_test").unwrap();
            let arg_n = n as i32;
            let mut b = func.builder();
            b.arg(&view);
            b.arg(&arg_n);
            let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg) }.unwrap();
        }
        let got = host_f32(&t);
        let mut worst = 0f32;
        for (r, row) in x.chunks_exact(32).enumerate() {
            let mut want: [f32; 32] = row.try_into().unwrap();
            crate::serving::kernels::kv_quant_ref::h32(&mut want);
            for (a, b) in got[r * 32..(r + 1) * 32].iter().zip(&want) {
                let e = (a - b).abs() / b.abs().max(1e-30);
                worst = worst.max(if *b == 0.0 { (a - b).abs() } else { e });
            }
        }
        eprintln!("cuda_k8v4 h32 vs cpu: max rel diff {worst:e}");
        assert!(worst <= 1e-6, "warp h32 != cpu h32 ({worst})");
    }

    #[test]
    fn cuda_k8v4_reshape_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for hs in [64usize, 128, 256] {
                for smooth in [false, true] {
                    let s = smooth.then(|| smooth_factors(2, hs, 90 + hs as u64));
                    let (pg, pc, _, _) = k8v4_fill(&cuda, &dev, dtype, &[17, 40, 1], 2, hs, 3, s.as_deref());
                    let pgc = k8v4_to_cpu(&pg);
                    let (kd, vd, n) = k8v4_code_diff(&pgc, &pc);
                    let (_, _, gks, gvs) = pgc.host();
                    let (_, _, cks, cvs) = pc.host();
                    let mut max_rel = 0f32;
                    for (a, b) in gks.iter().zip(&cks).chain(gvs.iter().zip(&cvs)) {
                        max_rel = max_rel.max(if *b == 0.0 { (a - b).abs() } else { (a - b).abs() / b.abs() });
                    }
                    eprintln!("cuda_k8v4 reshape {dtype:?} D={hs} smooth={smooth}: K code diff {kd}, V code diff {vd} ({n} codes), max scale rel {max_rel:e}");
                    assert!(kd <= 1 && vd <= 1, "{dtype:?} D={hs}: code diff K {kd} V {vd}");
                    assert!(max_rel <= 1e-6, "{dtype:?} D={hs}: scale rel diff {max_rel}");
                }
            }
        }
    }

    #[test]
    fn cuda_k8v4_paged_attention_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let (nh, hkv) = (4usize, 2usize);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = if dtype == DType::F32 { 2e-3 } else { 2e-2 };
            for hs in [64usize, 128] {
                for smooth in [false, true] {
                    let ctx = [1usize, 17, 300];
                    let s = smooth.then(|| smooth_factors(hkv, hs, 80 + hs as u64));
                    let (pg, pc, bt, mb) = k8v4_fill(&cuda, &dev, dtype, &ctx, hkv, hs, 50 + hs as u64, s.as_deref());
                    let q = Tensor::from_vec(pseudo_random(ctx.len() * nh * hs, 9 + hs as u64), (ctx.len(), nh, hs), &dev)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 1.0 / (hs as f32).sqrt(), max_context_len: 300 };
                    let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &dev).unwrap();
                    let clg = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
                    let out = Tensor::zeros((ctx.len(), nh, hs), dtype, &dev).unwrap();
                    cuda.paged_attention_quant(&out, &q, &pg.k, &pg.v, &pg.layer(), &btg, &clg, &cfg).unwrap();
                    let qc = Tensor::from_vec(host_f32(&q), (ctx.len(), nh, hs), &Device::Cpu).unwrap();
                    let btc = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &Device::Cpu).unwrap();
                    let clc = Tensor::new(&ctx.map(|c| c as i32)[..], &Device::Cpu).unwrap();
                    // CPU reference over the CUDA-written bytes (isolates the
                    // decode kernel) and over the CPU-written cache.
                    let pgc = k8v4_to_cpu(&pg);
                    let mut diffs = [0f32; 2];
                    let mut mag = 0f32;
                    for (i, p) in [&pgc, &pc].into_iter().enumerate() {
                        let outc = Tensor::zeros((ctx.len(), nh, hs), DType::F32, &Device::Cpu).unwrap();
                        cpu.paged_attention_quant(&outc, &qc, &p.k, &p.v, &p.layer(), &btc, &clc, &cfg).unwrap();
                        let (a, b) = (host_f32(&out), host_f32(&outc));
                        diffs[i] = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                        mag = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    }
                    eprintln!(
                        "cuda_k8v4 paged_attention {dtype:?} D={hs} smooth={smooth} ctx={ctx:?}: max diff {:e} (same bytes) {:e} (cpu-written), |out| max {mag:.3}",
                        diffs[0], diffs[1]
                    );
                    assert!(diffs[0] <= tol, "{dtype:?} D={hs}: diff {} > {tol}", diffs[0]);
                    assert!(diffs[1] <= tol, "{dtype:?} D={hs}: cpu-written diff {} > {tol}", diffs[1]);
                    assert!(mag > 1e-3);
                }
            }
        }
    }

    #[test]
    fn cuda_k8v4_gather_matches_cpu() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let cpu = crate::serving::kernels::CpuBackend::new();
        let hkv = 2usize;
        let ctx = [1usize, 17, 40];
        for hs in [64usize, 128] {
            for smooth in [false, true] {
                let s = smooth.then(|| smooth_factors(hkv, hs, 11));
                let (pg, pc, bt, mb) = k8v4_fill(&cuda, &dev, DType::BF16, &ctx, hkv, hs, 21, s.as_deref());
                let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &dev).unwrap();
                let btc = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &Device::Cpu).unwrap();
                let pgc = k8v4_to_cpu(&pg);
                for out_dtype in [DType::F32, DType::F16, DType::BF16] {
                    let (k, v) = cuda.gather_kv_quant(&pg.k, &pg.v, &pg.layer(), &btg, &ctx, hkv, hs, BLOCK_SIZE, out_dtype).unwrap();
                    assert_eq!(k.dtype(), out_dtype);
                    assert_eq!(v.dims(), &[58, hkv, hs]);
                    let (k2, v2) = cpu.gather_kv_quant(&pgc.k, &pgc.v, &pgc.layer(), &btc, &ctx, hkv, hs, BLOCK_SIZE, out_dtype).unwrap();
                    assert_eq!(host_f32(&k), host_f32(&k2), "D={hs} {out_dtype:?} K");
                    let (a, b) = (host_f32(&v), host_f32(&v2));
                    let vdiff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    assert!(vdiff <= 1e-6, "D={hs} {out_dtype:?}: V gather diff {vdiff}");
                    // Original basis: close to the CPU-written cache's values.
                    let (_, v3) = cpu.gather_kv_quant(&pc.k, &pc.v, &pc.layer(), &btc, &ctx, hkv, hs, BLOCK_SIZE, DType::F32).unwrap();
                    let vs: Vec<f32> = pc.vs.flatten_all().unwrap().to_vec1().unwrap();
                    let smax = vs.iter().fold(0f32, |m, v| m.max(*v));
                    let d3 = a.iter().zip(host_f32(&v3)).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    assert!(d3 <= smax * 1.01 + 1e-2, "D={hs} {out_dtype:?}: gather vs cpu-written V diff {d3}");
                    if out_dtype == DType::F32 {
                        eprintln!("cuda_k8v4 gather D={hs} smooth={smooth}: V max diff {vdiff:e} (same bytes), {d3:e} (cpu-written)");
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_k8v4_nonfinite_input() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (nh, hkv, hs, n) = (4usize, 2usize, 64usize, 20usize);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let p = K8v4Planes::new(2, hkv, hs, BLOCK_SIZE, &dev);
            let mut k = pseudo_random(n * hkv * hs, 1);
            let mut v = pseudo_random(n * hkv * hs, 2);
            k[5] = f32::NAN;
            k[hs + 3] = f32::INFINITY;
            v[2 * hs] = f32::NAN;
            v[4 * hs + 1] = f32::INFINITY;
            v[6 * hs + 40] = f32::NEG_INFINITY;
            let kt = Tensor::from_vec(k, (n, hkv, hs), &dev).unwrap().to_dtype(dtype).unwrap();
            let vt = Tensor::from_vec(v, (n, hkv, hs), &dev).unwrap().to_dtype(dtype).unwrap();
            let slots: Vec<i32> = (0..n as i32).collect();
            let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
            cuda.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
            let (_, _, ks, vs) = k8v4_to_cpu(&p).host();
            assert!(ks.iter().chain(&vs).all(|s| s.is_finite()), "{dtype:?}: non-finite scale");
            let q = Tensor::from_vec(pseudo_random(nh * hs, 3), (1, nh, hs), &dev).unwrap().to_dtype(dtype).unwrap();
            let out = Tensor::zeros((1, nh, hs), dtype, &dev).unwrap();
            let bt = Tensor::new(&[[0i32, 1]], &dev).unwrap();
            let cl = Tensor::new(&[n as i32], &dev).unwrap();
            let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: n };
            cuda.paged_attention_quant(&out, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
            assert!(host_f32(&out).iter().all(|v| v.is_finite()), "{dtype:?}: non-finite attention output");
            let (gk, gv) = cuda.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[n], hkv, hs, BLOCK_SIZE, DType::F32).unwrap();
            assert!(host_f32(&gk).iter().chain(host_f32(&gv).iter()).all(|v| v.is_finite()));
        }
    }

    #[test]
    fn cuda_k8v4_rejects_bad_geometry() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        for hs in [48usize, 288] {
            let p = K8v4Planes::new(1, 1, hs, BLOCK_SIZE, &dev);
            let x = Tensor::zeros((1, 1, hs), DType::F32, &dev).unwrap();
            let sm = Tensor::new(&[0i32], &dev).unwrap();
            let e = cuda.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &p.layer(), &sm).unwrap_err().to_string();
            assert!(e.contains("head_size % 32 == 0 and head_size <= 256"), "{e}");
        }
    }

    /// An all-ones smoothing plane is bit-identical to no plane (k8v4).
    #[test]
    fn cuda_k8v4_smooth_ones_is_identity() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (nh, hkv, hs) = (4usize, 2usize, 64usize);
        let ctx = [17usize, 40];
        let ones = vec![1.0f32; hkv * hs];
        let (p0, _, bt, mb) = k8v4_fill(&cuda, &dev, DType::BF16, &ctx, hkv, hs, 5, None);
        let (p1, _, _, _) = k8v4_fill(&cuda, &dev, DType::BF16, &ctx, hkv, hs, 5, Some(&ones));
        assert!(k8v4_to_cpu(&p0).host() == k8v4_to_cpu(&p1).host());
        let q = Tensor::from_vec(pseudo_random(ctx.len() * nh * hs, 6), (ctx.len(), nh, hs), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: 40 };
        let btg = Tensor::from_vec(bt, (ctx.len(), mb), &dev).unwrap();
        let clg = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
        let run = |p: &K8v4Planes| {
            let out = Tensor::zeros((ctx.len(), nh, hs), DType::BF16, &dev).unwrap();
            cuda.paged_attention_quant(&out, &q, &p.k, &p.v, &p.layer(), &btg, &clg, &cfg).unwrap();
            let (k, v) = cuda.gather_kv_quant(&p.k, &p.v, &p.layer(), &btg, &ctx, hkv, hs, BLOCK_SIZE, DType::F32).unwrap();
            (host_f32(&out), host_f32(&k), host_f32(&v))
        };
        assert_eq!(run(&p0), run(&p1));
    }

    /// copy_blocks_quant copies all four k8v4 planes (each with its own
    /// elements per block): gathering the copies equals the source.
    #[test]
    fn cuda_k8v4_copy_blocks_quant() {
        let Some(dev) = cuda_device() else { eprintln!("SKIP: no CUDA device"); return; };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (hkv, hs, n) = (2usize, 64usize, 20usize);
        let p = K8v4Planes::new(8, hkv, hs, BLOCK_SIZE, &dev);
        let k = Tensor::from_vec(pseudo_random(n * hkv * hs, 1), (n, hkv, hs), &dev).unwrap();
        let v = Tensor::from_vec(pseudo_random(n * hkv * hs, 2), (n, hkv, hs), &dev).unwrap();
        let slots: Vec<i32> = (0..n as i32).map(|t| [3, 0][t as usize / BLOCK_SIZE] * BLOCK_SIZE as i32 + t % BLOCK_SIZE as i32).collect();
        cuda.reshape_and_cache_quant(&k, &v, &p.k, &p.v, &p.layer(), &Tensor::new(slots.as_slice(), &dev).unwrap()).unwrap();
        cuda.copy_blocks_quant(&p.k, &p.v, &p.layer(), &Tensor::new(&[3i32, 5, 0, 6], &dev).unwrap()).unwrap();
        let gather = |t: [i32; 2]| {
            let bt = Tensor::new(&[t], &dev).unwrap();
            let (a, b) = cuda.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[n], hkv, hs, BLOCK_SIZE, DType::F32).unwrap();
            (host_f32(&a), host_f32(&b))
        };
        let (a, b) = (gather([3, 0]), gather([5, 6]));
        assert_eq!(a, b, "copied k8v4 blocks differ from the source");
        assert!(a.1.iter().any(|&x| x != 0.0));
    }

    /// k8v4 write + decode record into a CUDA graph as exactly two kernel
    /// nodes and replay equals eager (plain and with K smoothing).
    #[test]
    fn cuda_k8v4_graph_capture() {
        k8v4_graph_capture_case(false);
    }

    #[test]
    fn cuda_k8v4_smooth_graph_capture() {
        k8v4_graph_capture_case(true);
    }

    fn k8v4_graph_capture_case(smooth: bool) {
        use candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode;
        let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else {
            eprintln!("SKIP: no CUDA device");
            return;
        };
        let _g = int8_lock();
        let cuda = CudaBackend::new_with_device(Some(&dev), 0).unwrap();
        let (nh, hkv, hs) = (4usize, 2usize, 64usize);
        let mk = |n: usize, seed: u64| -> Tensor {
            Tensor::from_vec(pseudo_random(n * hkv * hs, seed), (n, hkv, hs), &dev).unwrap().to_dtype(DType::BF16).unwrap()
        };
        let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: 64 };
        let bt = Tensor::new(&[[3i32, 1, 0, 2]], &dev).unwrap();
        let run_eager = |p: &K8v4Planes, k: &Tensor, v: &Tensor, q: &Tensor, slot: i32, ctx: i32| -> Vec<f32> {
            let sm = Tensor::new(&[slot], &dev).unwrap();
            let cl = Tensor::new(&[ctx], &dev).unwrap();
            let out = Tensor::zeros((1, nh, hs), DType::BF16, &dev).unwrap();
            cuda.reshape_and_cache_quant(k, v, &p.k, &p.v, &p.layer(), &sm).unwrap();
            cuda.paged_attention_quant(&out, q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
            host_f32(&out)
        };
        let slot_of = |t: usize| -> i32 { [3, 1, 0, 2][t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32 };
        let prefill_slots: Vec<i32> = (0..40).map(slot_of).collect();
        let sf = smooth.then(|| smooth_factors(hkv, hs, 77));
        let pe = K8v4Planes::new(4, hkv, hs, BLOCK_SIZE, &dev).with_smooth(sf.as_deref(), hkv, hs, &dev);
        let pg = K8v4Planes::new(4, hkv, hs, BLOCK_SIZE, &dev).with_smooth(sf.as_deref(), hkv, hs, &dev);
        let (k0, v0) = (mk(40, 1), mk(40, 2));
        let sm0 = Tensor::new(prefill_slots.as_slice(), &dev).unwrap();
        for p in [&pe, &pg] {
            cuda.reshape_and_cache_quant(&k0, &v0, &p.k, &p.v, &p.layer(), &sm0).unwrap();
        }
        let steps: Vec<(Tensor, Tensor, Tensor, i32, i32)> = (0..2)
            .map(|i| {
                let q = Tensor::from_vec(pseudo_random(nh * hs, 30 + i), (1, nh, hs), &dev).unwrap().to_dtype(DType::BF16).unwrap();
                (mk(1, 10 + i), mk(1, 20 + i), q, slot_of(40 + i as usize), 41 + i as i32)
            })
            .collect();
        let eager: Vec<Vec<f32>> = steps.iter().map(|(k, v, q, s, c)| run_eager(&pe, k, v, q, *s, *c)).collect();
        let (kb, vb) = (mk(1, 0), mk(1, 0));
        let qb = Tensor::zeros((1, nh, hs), DType::BF16, &dev).unwrap();
        let smb = Tensor::new(&[0i32], &dev).unwrap();
        let clb = Tensor::new(&[1i32], &dev).unwrap();
        let out = Tensor::zeros((1, nh, hs), DType::BF16, &dev).unwrap();
        let Device::Cuda(cd) = &dev else { unreachable!() };
        let stream = cd.cuda_stream();
        let mut attempt = 0;
        let graph = loop {
            attempt += 1;
            dev.synchronize().unwrap();
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).unwrap();
            let r1 = cuda.reshape_and_cache_quant(&kb, &vb, &pg.k, &pg.v, &pg.layer(), &smb);
            let r2 = cuda.paged_attention_quant(&out, &qb, &pg.k, &pg.v, &pg.layer(), &bt, &clb, &cfg);
            match crate::serving::cuda_graphs::CudaGraphExecHandle::end_capture(&stream) {
                Ok(g) => {
                    r1.unwrap();
                    r2.unwrap();
                    break g;
                }
                Err(e) if attempt < 5 && e.to_string().contains("INVALIDATED") => {
                    eprintln!("cuda_k8v4 graph capture attempt {attempt} invalidated by concurrent work; retrying");
                }
                Err(e) => panic!("k8v4 decode kernels must capture without host copies: {e}"),
            }
        };
        assert_eq!(graph.num_nodes(), 2, "exactly the two kernel launches");
        for ((k, v, q, s, c), want) in steps.iter().zip(&eager) {
            let sm = Tensor::new(&[*s], &dev).unwrap();
            let cl = Tensor::new(&[*c], &dev).unwrap();
            for (dst, src) in [(&kb, k), (&vb, v), (&qb, q), (&smb, &sm), (&clb, &cl)] {
                crate::serving::cuda_graphs::copy_tensor_data(dst, src).unwrap();
            }
            graph.launch().unwrap();
            assert_eq!(&host_f32(&out), want, "k8v4 graph replay differs from eager");
        }
    }
}
