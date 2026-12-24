//! Weight quantization for serving.
//!
//! Implements INT8 weight-only quantization (W8A16): weights are stored as
//! `i8` with per-channel scale factors, and dequantized to the activation
//! dtype (F16/F32) on-the-fly during matrix multiplication.
//!
//! This is useful when you want to halve memory usage compared to FP16 without
//! needing pre-quantized checkpoints (GPTQ/AWQ). The quantization happens at
//! model load time with no calibration data required.

use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;

// ─── Quantization config ─────────────────────────────────────────────────

/// Quantization method for model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationMethod {
    /// No additional quantization — use weights as-is from GGUF.
    None,
    /// INT8 weight-only (W8A16): 8-bit signed weights, FP16/F32 activations.
    /// Per-channel symmetric quantization: `w_float = w_int8 * scale`.
    Int8WeightOnly,
    /// GPTQ 4-bit (W4A16): 4-bit weights packed into i32, FP16 activations.
    /// Group-wise asymmetric quantization with zero points.
    /// `w_float = (w_int4 - zeros) * scales`
    Gptq,
    /// AWQ 4-bit (W4A16): Activation-Aware Weight Quantization.
    /// Same INT4 packed format as GPTQ but uses activation-aware calibration
    /// for better accuracy. Dequantization: `w_float = (w_int4 - zeros) * scales`
    Awq,
    /// FP8 E4M3 weight-only (W8A16): 8-bit floating point weights, FP16/FP32 activations.
    /// Per-tensor scaling: `w_float = fp8_to_f32(w_fp8) * scale`.
    /// ~2x memory savings vs FP16 with ~98% throughput retention on Hopper+ GPUs.
    Fp8,
}

impl Default for QuantizationMethod {
    fn default() -> Self {
        Self::None
    }
}

impl std::fmt::Display for QuantizationMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "none"),
            Self::Int8WeightOnly => write!(f, "int8"),
            Self::Gptq => write!(f, "gptq"),
            Self::Awq => write!(f, "awq"),
            Self::Fp8 => write!(f, "fp8"),
        }
    }
}

impl std::str::FromStr for QuantizationMethod {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "none" | "" => Ok(Self::None),
            "int8" | "int8-wo" | "w8a16" => Ok(Self::Int8WeightOnly),
            "gptq" | "w4a16" => Ok(Self::Gptq),
            "awq" => Ok(Self::Awq),
            "fp8" | "fp8-e4m3" | "w8a16-fp8" => Ok(Self::Fp8),
            other => Err(format!("unknown quantization method: {other}")),
        }
    }
}

// ─── KV Cache dtype ──────────────────────────────────────────────────────

/// Data type for the KV cache.
///
/// Lower precision KV caches trade minimal accuracy for significant memory
/// savings, allowing longer context lengths or more concurrent sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KVCacheDType {
    /// Use the model's native compute dtype (currently F32).
    Auto,
    /// FP16 — 2x memory savings vs F32. Good for most models.
    F16,
    /// BF16 — 2x memory savings with better dynamic range than F16.
    /// Preferred for large models that produce extreme KV values.
    BF16,
    /// FP8 E4M3 — 4x memory savings vs F32 (1 byte per element).
    /// Stores KV cache in 8-bit floating point with per-head scaling factors.
    /// Enables 2x longer context vs FP16 at the cost of slight accuracy loss.
    ///
    /// Parseable so the engine can reject it with a specific message
    /// (see [`KvCacheSpec::new`]); not implemented.
    Fp8E4M3,
    /// INT8 K and V with one f32 scale per token-head for each (plan 13-02 layout).
    Int8,
    /// INT8 K (per token-head scale) and 4-bit V (per 32-element group scale).
    K8V4,
}

impl Default for KVCacheDType {
    fn default() -> Self {
        Self::Auto
    }
}

impl KVCacheDType {
    /// Resolve to a concrete `DType`. `Auto` maps to the provided default.
    ///
    /// For `Fp8E4M3`, returns `U8` since candle has no native FP8 dtype.
    /// The actual FP8 encoding/decoding is handled by the KV cache quantization layer.
    pub fn resolve(&self, default: DType) -> DType {
        match self {
            Self::Auto => default,
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
            Self::Fp8E4M3 | Self::Int8 | Self::K8V4 => DType::U8,
        }
    }

    /// The quantized-KV mode this dtype selects (`None` for float caches).
    pub fn quant_mode(&self) -> KvQuantMode {
        match self {
            Self::Int8 => KvQuantMode::Int8,
            Self::K8V4 => KvQuantMode::K8V4,
            _ => KvQuantMode::None,
        }
    }

    /// Returns the number of bytes per KV cache element for this dtype.
    ///
    /// This accounts for the storage overhead:
    /// - F16/BF16: 2 bytes per element
    /// - Fp8E4M3: 1 byte per element (scale factors stored separately)
    /// - Auto: defers to the provided default size
    pub fn storage_bytes_per_element(&self, default_dtype_bytes: usize) -> usize {
        match self {
            Self::Auto => default_dtype_bytes,
            Self::F16 | Self::BF16 => 2,
            Self::Fp8E4M3 | Self::Int8 | Self::K8V4 => 1,
        }
    }

    /// Whether this dtype requires separate scale tensors for quantization.
    pub fn needs_scales(&self) -> bool {
        matches!(self, Self::Fp8E4M3 | Self::Int8 | Self::K8V4)
    }
}

impl std::fmt::Display for KVCacheDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::F16 => write!(f, "fp16"),
            Self::BF16 => write!(f, "bf16"),
            Self::Fp8E4M3 => write!(f, "fp8"),
            Self::Int8 => write!(f, "int8"),
            Self::K8V4 => write!(f, "k8v4"),
        }
    }
}

impl std::str::FromStr for KVCacheDType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "fp16" | "f16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "fp8" | "fp8e4m3" | "fp8_e4m3" => Ok(Self::Fp8E4M3),
            "int8" | "i8" => Ok(Self::Int8),
            "k8v4" => Ok(Self::K8V4),
            other => Err(format!(
                "unknown KV cache dtype: {other} (valid: auto, fp16, bf16, int8, k8v4, fp8)"
            )),
        }
    }
}

// ─── Quantized KV cache spec ─────────────────────────────────────────────

/// Quantization mode of the paged KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    /// Float cache (the serving / KV float dtype), no scale planes.
    None,
    /// INT8 K and V, f32 scale per token-head.
    Int8,
    /// INT8 K (f32 scale per token-head), 4-bit V (f32 scale per 32-element group).
    K8V4,
}

impl KvQuantMode {
    /// Short name used in logs and errors (`none`, `int8`, `k8v4`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8 => "int8",
            Self::K8V4 => "k8v4",
        }
    }
}

impl std::fmt::Display for KvQuantMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Block-hash tag for INT8 KV caches (layout v1).
///
/// Mixed into the first block's hash so prefix-cache entries from different
/// KV layouts never alias. Bump the version if the on-device layout ever changes.
pub const KV_TAG_INT8_V1: u64 = 0x4b56_4938_0000_0001;
/// Block-hash tag for K8V4 KV caches (layout v1). Bump the version if the
/// on-device layout ever changes.
pub const KV_TAG_K8V4_V1: u64 = 0x4b56_4b34_0000_0001;

/// Values per V scale group in K8V4 mode.
pub const K8V4_V_GROUP: usize = 32;

/// Error returned for `--kv fp8`.
pub const FP8_KV_UNSUPPORTED: &str = "FP8 KV requires sm_89+ and is not implemented; use --kv int8";

/// One KV cache tensor per layer, described per block.
#[derive(Debug, Clone)]
pub struct PlaneSpec {
    /// `"k"`, `"v"`, `"k_scale"` or `"v_scale"`.
    pub name: &'static str,
    /// Shape of ONE block (the allocated tensor is `[num_blocks, ..shape]`).
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl PlaneSpec {
    /// Bytes of this plane for one block of one layer.
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size_in_bytes()
    }
}

/// Allocated KV cache planes: data planes per layer plus, for quantized
/// modes, the f32 scale planes per layer.
pub struct KvPlanes {
    pub caches: Vec<(Tensor, Tensor)>,
    pub scales: Option<Vec<(Tensor, Tensor)>>,
}

/// Borrowed view of the quantized-KV state passed alongside the data caches.
#[derive(Clone, Copy)]
pub struct KvQuantView<'a> {
    pub mode: KvQuantMode,
    /// Per-layer `(k_scale, v_scale)`.
    pub scales: &'a [(Tensor, Tensor)],
    /// Per-layer static K smoothing planes, F32 `[num_kv_heads, head_size]`
    /// (13-06b, see `serving::kv_smooth`). Empty, shorter than the layer
    /// count, or `None` for a layer means no smoothing for that layer.
    pub k_smooth: &'a [Option<Tensor>],
}

impl<'a> KvQuantView<'a> {
    /// A view without K smoothing.
    pub fn new(mode: KvQuantMode, scales: &'a [(Tensor, Tensor)]) -> Self {
        Self { mode, scales, k_smooth: &[] }
    }

    /// The K smoothing plane of `layer`, if any.
    pub fn k_smooth_for(&self, layer: usize) -> Option<&'a Tensor> {
        self.k_smooth.get(layer).and_then(|s| s.as_ref())
    }
}

/// Single source of truth for the paged KV cache layout, byte budget and
/// block-hash tag.
///
/// Plane layouts per layer (B = block_size, D = head_size, H = num_kv_heads,
/// N = num_blocks):
/// - None:  k `[N,H,D/x,B,x]` (x = 16/sizeof(dtype)), v `[N,H,D,B]`
/// - Int8:  k U8 `[N,H,D/16,B,16]`, v U8 `[N,H,D,B]`, k_scale F32 `[N,H,B]`, v_scale F32 `[N,H,B]`
/// - K8V4:  k U8 `[N,H,D/16,B,16]`, v U8 `[N,H,B,D/2]`, k_scale F32 `[N,H,B]`, v_scale F32 `[N,H,B,D/32]`
#[derive(Debug, Clone)]
pub struct KvCacheSpec {
    pub mode: KvQuantMode,
    /// Float dtype for `None`, `U8` for quantized modes.
    pub data_dtype: DType,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_size: usize,
    pub block_size: usize,
}

impl KvCacheSpec {
    /// Build the spec. `num_kv_layers` must be `model.num_kv_layers()`
    /// (MTP runners allocate extra KV layers), not `cfg.num_layers`.
    pub fn new(
        kv: KVCacheDType,
        serving_dtype: DType,
        cfg: &super::models::ModelConfig,
        num_kv_layers: usize,
        block_size: usize,
    ) -> std::result::Result<Self, String> {
        if kv == KVCacheDType::Fp8E4M3 {
            return Err(FP8_KV_UNSUPPORTED.to_string());
        }
        let mode = kv.quant_mode();
        let d = cfg.head_size;
        match mode {
            KvQuantMode::None => {}
            KvQuantMode::Int8 => {
                if d == 0 || d % 16 != 0 {
                    return Err(format!(
                        "--kv int8 requires head_size % 16 == 0 (head_size = {d})"
                    ));
                }
            }
            KvQuantMode::K8V4 => {
                if d == 0 || d % K8V4_V_GROUP != 0 || d > 256 {
                    return Err(format!(
                        "--kv k8v4 requires head_size % 32 == 0 and head_size <= 256 (head_size = {d}); use --kv int8"
                    ));
                }
            }
        }
        let data_dtype = match mode {
            KvQuantMode::None => kv.resolve(serving_dtype),
            _ => DType::U8,
        };
        Ok(Self {
            mode,
            data_dtype,
            num_layers: num_kv_layers,
            num_kv_heads: cfg.num_kv_heads,
            head_size: d,
            block_size,
        })
    }

    /// Whether this spec stores quantized data plus scale planes.
    pub fn is_quantized(&self) -> bool {
        self.mode != KvQuantMode::None
    }

    /// Per-layer planes, each described for ONE block.
    pub fn planes(&self) -> Vec<PlaneSpec> {
        let (h, d, b) = (self.num_kv_heads, self.head_size, self.block_size);
        match self.mode {
            KvQuantMode::None => {
                let x = 16 / self.data_dtype.size_in_bytes();
                vec![
                    PlaneSpec { name: "k", shape: vec![h, d / x, b, x], dtype: self.data_dtype },
                    PlaneSpec { name: "v", shape: vec![h, d, b], dtype: self.data_dtype },
                ]
            }
            KvQuantMode::Int8 => vec![
                PlaneSpec { name: "k", shape: vec![h, d / 16, b, 16], dtype: DType::U8 },
                PlaneSpec { name: "v", shape: vec![h, d, b], dtype: DType::U8 },
                PlaneSpec { name: "k_scale", shape: vec![h, b], dtype: DType::F32 },
                PlaneSpec { name: "v_scale", shape: vec![h, b], dtype: DType::F32 },
            ],
            KvQuantMode::K8V4 => vec![
                PlaneSpec { name: "k", shape: vec![h, d / 16, b, 16], dtype: DType::U8 },
                PlaneSpec { name: "v", shape: vec![h, b, d / 2], dtype: DType::U8 },
                PlaneSpec { name: "k_scale", shape: vec![h, b], dtype: DType::F32 },
                PlaneSpec { name: "v_scale", shape: vec![h, b, d / K8V4_V_GROUP], dtype: DType::F32 },
            ],
        }
    }

    /// Bytes of one block across all layers and all planes (data + scales).
    pub fn bytes_per_block(&self) -> usize {
        self.planes().iter().map(PlaneSpec::bytes).sum::<usize>() * self.num_layers
    }

    /// Block-hash tag: 0 for float caches (hashes unchanged), else a
    /// per-mode, per-layout-version constant.
    pub fn hash_tag(&self) -> u64 {
        match self.mode {
            KvQuantMode::None => 0,
            KvQuantMode::Int8 => KV_TAG_INT8_V1,
            KvQuantMode::K8V4 => KV_TAG_K8V4_V1,
        }
    }

    /// Allocate zeroed planes for `num_blocks` blocks on `device`.
    ///
    /// For `None` the shapes are identical to `engine_loop::allocate_kv_caches`.
    pub fn allocate(&self, num_blocks: usize, device: &Device) -> Result<KvPlanes> {
        let planes = self.planes();
        let alloc = |p: &PlaneSpec| -> Result<Tensor> {
            let mut shape = Vec::with_capacity(p.shape.len() + 1);
            shape.push(num_blocks);
            shape.extend_from_slice(&p.shape);
            Tensor::zeros(shape, p.dtype, device)
        };
        let mut caches = Vec::with_capacity(self.num_layers);
        let mut scales = if self.is_quantized() { Some(Vec::with_capacity(self.num_layers)) } else { None };
        for _ in 0..self.num_layers {
            caches.push((alloc(&planes[0])?, alloc(&planes[1])?));
            if let Some(s) = scales.as_mut() {
                s.push((alloc(&planes[2])?, alloc(&planes[3])?));
            }
        }
        Ok(KvPlanes { caches, scales })
    }
}

// ─── Serving dtype ───────────────────────────────────────────────────────

/// Data type for model weight computation during serving.
///
/// Controls whether the serving engine runs model weights in BF16, F16, or F32.
/// `Auto` selects the best dtype for the detected hardware:
/// - CUDA sm_80+ (Ampere, Hopper): BF16
/// - CUDA sm_70+ (Volta, Turing): F16
/// - Metal: F16 (the Metal kernels are F32/F16 only; BF16 is refused)
/// - CPU / older CUDA: F32
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServingDType {
    /// Automatically select the best dtype for the device.
    Auto,
    /// 32-bit float — compatible with all devices but 2x memory vs F16/BF16.
    F32,
    /// 16-bit float — 2x memory savings, supported on Volta+ GPUs.
    F16,
    /// Brain float 16 — 2x memory savings with better dynamic range than F16.
    /// Requires Ampere (sm_80+) or newer GPUs on CUDA. Supported on CPU.
    BF16,
}

impl Default for ServingDType {
    fn default() -> Self {
        Self::Auto
    }
}

impl std::fmt::Display for ServingDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::F32 => write!(f, "f32"),
            Self::F16 => write!(f, "f16"),
            Self::BF16 => write!(f, "bf16"),
        }
    }
}

impl std::str::FromStr for ServingDType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            other => Err(format!(
                "unknown serving dtype: {other} (valid: auto, f32, f16, bf16)"
            )),
        }
    }
}

/// Detect the best dtype for the given device based on hardware capabilities.
///
/// For CUDA devices, queries the compute capability:
/// - sm_80+ (Ampere, Hopper): BF16 (better dynamic range, native support)
/// - sm_70+ (Volta, Turing): F16
/// - older: F32
///
/// For CPU/Metal: always returns F32.
#[cfg(feature = "cuda")]
fn detect_best_dtype(device: &Device) -> DType {
    if let Device::Cuda(cuda_dev) = device {
        match cuda_dev.cuda_stream().context().compute_capability() {
            Ok((major, _minor)) => {
                if major >= 8 {
                    DType::BF16
                } else if major >= 7 {
                    DType::F16
                } else {
                    DType::F32
                }
            }
            Err(_) => DType::F32,
        }
    } else {
        DType::F32
    }
}

#[cfg(not(feature = "cuda"))]
fn detect_best_dtype(_device: &Device) -> DType {
    DType::F32
}

/// Resolve a [`ServingDType`] to a concrete [`DType`] for the given device.
///
/// - `Auto`: calls [`detect_best_dtype`] and logs the rationale.
/// - `BF16` on CUDA: validates that the device has Ampere (sm_80+) compute capability.
///   Returns an error with a helpful suggestion if not.
/// - `BF16` on non-CUDA: allowed (candle CPU supports BF16).
/// - `F16`/`F32`: always honoured without hardware checks.
/// - Metal: see [`metal_serving_dtype`] (`Auto` -> F16, `BF16` refused).
pub fn resolve_serving_dtype(dtype: ServingDType, device: &Device) -> Result<DType> {
    if device.is_metal() {
        let d = metal_serving_dtype(dtype)?;
        if dtype == ServingDType::Auto {
            tracing::info!(
                "Auto-selecting serving dtype: F16 (Metal: kernels support F32/F16; F16 is the Metal default)"
            );
        }
        tracing::info!("Serving dtype: {:?}", d);
        return Ok(d);
    }
    let resolved = match dtype {
        ServingDType::Auto => {
            let best = detect_best_dtype(device);
            let rationale = match best {
                DType::BF16 => "CUDA sm_80+ detected — using BF16 (Ampere+ native)",
                DType::F16 => "CUDA sm_70+ detected — using F16",
                _ => "CPU or old CUDA — using F32",
            };
            tracing::info!("Auto-selecting serving dtype: {:?} ({})", best, rationale);
            best
        }
        ServingDType::BF16 => {
            #[cfg(feature = "cuda")]
            {
                if let Device::Cuda(cuda_dev) = device {
                    match cuda_dev.cuda_stream().context().compute_capability() {
                        Ok((major, minor)) => {
                            if major < 8 {
                                let sm = major * 10 + minor;
                                return Err(candle_core::Error::Msg(format!(
                                    "BF16 requires Ampere (sm_80+) GPU, detected sm_{sm}. \
                                     Use --dtype f16 or --dtype auto instead."
                                )));
                            }
                        }
                        Err(_) => {
                            return Err(candle_core::Error::Msg(
                                "BF16 selected but could not query CUDA compute capability. \
                                 Use --dtype f16 or --dtype auto instead."
                                    .to_string(),
                            ));
                        }
                    }
                }
            }
            DType::BF16
        }
        ServingDType::F16 => DType::F16,
        ServingDType::F32 => DType::F32,
    };

    tracing::info!("Serving dtype: {:?}", resolved);
    Ok(resolved)
}

/// Serving dtype policy on Metal (device-free so it is testable anywhere).
///
/// The Metal paged-attention, reshape_and_cache and gather_kv kernels are
/// F32/F16 only, so `Auto` resolves to F16 and `BF16` is refused up front
/// (before the weight load) instead of failing inside a kernel.
pub fn metal_serving_dtype(requested: ServingDType) -> Result<DType> {
    match requested {
        ServingDType::Auto | ServingDType::F16 => Ok(DType::F16),
        ServingDType::F32 => Ok(DType::F32),
        ServingDType::BF16 => Err(candle_core::Error::Msg(
            "--dtype bf16 is not supported on Metal: the Metal paged-attention kernels are \
             F32/F16 only; use --dtype f16 (the Metal default) or --dtype f32"
                .to_string(),
        )),
    }
}

/// Refuse KV-cache data dtypes the device's kernels cannot handle.
///
/// On Metal a BF16 KV cache is refused (F32/F16 kernels). Quantized (U8) int8
/// KV is allowed on Metal since 22-02 (22-01 kernels); k8v4 on Metal is
/// refused by `engine_loop::kv_quant_device_rule`. This only covers the float
/// modes. Everything else is accepted unchanged.
pub fn check_kv_dtype_for_device(
    kv_data_dtype: DType,
    device: &Device,
) -> std::result::Result<(), String> {
    if device.is_metal() && kv_data_dtype == DType::BF16 {
        return Err(
            "--kv-cache-dtype bf16 is not supported on Metal (F32/F16 kernels); \
             use --kv-cache-dtype auto or f16"
                .to_string(),
        );
    }
    Ok(())
}

/// Returns `true` for weight tensor names that must remain in full precision (F32)
/// even when the model is loaded in a reduced precision dtype.
///
/// These are typically:
/// - Embedding tables (`embed_tokens.weight`, `embed.weight`)
/// - Layer normalisation weights (any `*_norm.weight`, `.ln_1.weight`, etc.)
/// - The final model norm (`model.norm.weight`)
///
/// Projection weights (`q_proj`, `k_proj`, `gate_proj`, etc.) return `false`
/// and will be cast to the serving dtype.
pub fn is_fp32_weight(name: &str) -> bool {
    name.ends_with("embed_tokens.weight")
        || name.ends_with("embed.weight")
        || name == "model.norm.weight"
        || name.ends_with(".input_layernorm.weight")
        || name.ends_with(".post_attention_layernorm.weight")
        || name.ends_with("_norm.weight")
        || name.ends_with(".ln_1.weight")
        || name.ends_with(".ln_2.weight")
}

// ─── INT8 quantized linear layer ─────────────────────────────────────────

/// A linear layer with INT8 weight-only quantization.
///
/// Stores weights as `i8` with per-output-channel scale factors.
/// During forward, weights are dequantized to the input dtype and
/// a standard matmul is performed.
///
/// Memory layout:
/// - `weights_int8`: `[out_features, in_features]` as `i8` (stored as U8 tensor)
/// - `scales`: `[out_features]` as `F32`
/// - Optional `bias`: `[out_features]` as `F32`
///
/// Compared to FP16:
/// - 2x memory reduction for weights
/// - Slight overhead from dequantization (typically <5% for large matrices)
#[derive(Clone)]
pub struct QuantizedLinear {
    /// Quantized weight matrix `[out_features, in_features]` stored as U8
    /// (representing signed i8 values via offset: stored = i8_val + 128).
    weights_u8: Tensor,
    /// Per-output-channel scale factors `[out_features]`.
    scales: Tensor,
    /// Optional bias `[out_features]`.
    bias: Option<Tensor>,
    /// Output features count (for reshaping).
    out_features: usize,
}

impl QuantizedLinear {
    /// Quantize a floating-point weight tensor to INT8.
    ///
    /// Uses symmetric per-channel quantization:
    /// - For each output channel, find `max_abs = max(|w|)`
    /// - `scale = max_abs / 127.0`
    /// - `w_int8 = round(w / scale)`, clamped to `[-128, 127]`
    ///
    /// The weight tensor should be `[out_features, in_features]`.
    pub fn from_float(weight: &Tensor, bias: Option<&Tensor>) -> Result<Self> {
        let dims = weight.dims();
        if dims.len() != 2 {
            return Err(candle_core::Error::Msg(format!(
                "QuantizedLinear expects 2D weight, got shape {:?}",
                dims
            )));
        }
        let out_features = dims[0];

        // Compute per-channel absolute maximum: [out_features]
        let w_f32 = weight.to_dtype(DType::F32)?;
        let abs_max = w_f32.abs()?.max(1)?; // [out_features]

        // Scale = abs_max / 127.0 (avoid division by zero)
        let epsilon = Tensor::new(&[1e-10f32], weight.device())?
            .broadcast_as(abs_max.shape())?;
        let scales = (abs_max.maximum(&epsilon)? / 127.0)?;

        // Quantize: w_int8 = round(w / scale), clamped to [-128, 127]
        let scales_col = scales.reshape((out_features, 1))?;
        let w_scaled = w_f32.broadcast_div(&scales_col)?;
        let w_rounded = w_scaled.round()?;
        let w_clamped = w_rounded.clamp(-128.0f32, 127.0f32)?;

        // Store as U8 with offset: stored = int8_val + 128
        // This avoids needing a signed integer dtype in candle.
        let w_offset = (w_clamped + 128.0f64)?;
        let weights_u8 = w_offset.to_dtype(DType::U8)?;

        let bias = match bias {
            Some(b) => Some(b.to_dtype(DType::F32)?.reshape(out_features)?),
            None => None,
        };

        Ok(Self {
            weights_u8,
            scales: scales.reshape(out_features)?,
            bias,
            out_features,
        })
    }

    /// Create from pre-quantized INT8 data (for loading saved quantized models).
    pub fn from_parts(
        weights_u8: Tensor,
        scales: Tensor,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        let out_features = weights_u8.dim(0)?;
        Ok(Self {
            weights_u8,
            scales,
            bias,
            out_features,
        })
    }

    /// Dequantize weights to the given dtype.
    ///
    /// `w_float = (w_u8 - 128) * scale`
    fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        // Convert U8 to F32, subtract offset to get signed values
        let w_f32 = (self.weights_u8.to_dtype(DType::F32)? - 128.0f64)?;
        // Multiply by per-channel scale
        let scales_col = self.scales.reshape((self.out_features, 1))?;
        let w_dequant = w_f32.broadcast_mul(&scales_col)?;
        w_dequant.to_dtype(dtype)
    }

    /// Memory usage in bytes for this layer's quantized weights.
    pub fn memory_bytes(&self) -> usize {
        let w_bytes = self.weights_u8.elem_count(); // 1 byte per element
        let s_bytes = self.scales.elem_count() * 4; // f32 scales
        let b_bytes = self.bias.as_ref().map_or(0, |b| b.elem_count() * 4);
        w_bytes + s_bytes + b_bytes
    }

    /// Memory that would be used if weights were stored as FP16.
    pub fn fp16_memory_bytes(&self) -> usize {
        self.weights_u8.elem_count() * 2
    }
}

impl Module for QuantizedLinear {
    /// Forward pass: dequantize weights and perform matmul.
    ///
    /// Input `xs` shape: `[..., in_features]`
    /// Output shape: `[..., out_features]`
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let input_dtype = xs.dtype();
        let w = self.dequantize(input_dtype)?;

        // xs: [..., in_features], w: [out_features, in_features]
        // matmul needs w transposed: [..., in_features] @ [in_features, out_features]
        let w_t = w.t()?;
        let output = xs.matmul(&w_t)?;

        match &self.bias {
            Some(b) => {
                let b = b.to_dtype(input_dtype)?;
                output.broadcast_add(&b)
            }
            None => Ok(output),
        }
    }
}

// ─── GPTQ 4-bit quantized linear layer ────────────────────────────────────

/// GPTQ 4-bit group-wise quantized linear layer (W4A16).
///
/// Stores weights as 4-bit integers packed into `u32` values (8 weights per u32),
/// with per-group scale factors and zero points for asymmetric dequantization.
///
/// Memory layout:
/// - `qweight`: `[in_features / 8, out_features]` as `U32` — packed 4-bit weights
/// - `scales`: `[in_features / group_size, out_features]` as `F16/F32` — per-group scales
/// - `qzeros`: `[in_features / group_size, out_features / 8]` as `U32` — packed 4-bit zeros
/// - Optional `bias`: `[out_features]`
///
/// Dequantization formula: `w_float = (w_int4 - zero) * scale`
///
/// Compared to FP16:
/// - 4x memory reduction for weights (4-bit vs 16-bit)
/// - Slight overhead from dequantization
/// - Group size 128 is typical (tradeoff: smaller groups = better accuracy, more scales)
#[derive(Clone)]
pub struct GptqLinear {
    /// Packed 4-bit weights `[in_features / 8, out_features]` as U32.
    /// Each u32 stores 8 INT4 values in the low bits: bits[3:0] = w0, bits[7:4] = w1, etc.
    pub qweight: Tensor,
    /// Per-group scale factors `[num_groups, out_features]`.
    pub scales: Tensor,
    /// Packed 4-bit zero points `[num_groups, out_features / 8]` as U32.
    pub qzeros: Tensor,
    /// Optional bias `[out_features]`.
    pub bias: Option<Tensor>,
    /// Group size (number of input features sharing the same scale/zero).
    group_size: usize,
    /// Number of input features.
    in_features: usize,
    /// Number of output features.
    out_features: usize,
    /// Weights reformatted into Marlin tile layout for fast CUDA GEMM.
    /// `None` until `reformat_for_marlin()` is called (Plan 03).
    pub(crate) qweight_marlin: Option<Tensor>,
    /// Kernel backend for dispatching fused ops (set after model load in Plan 03).
    /// `None` when running on CPU or Metal.
    pub(crate) backend: Option<Arc<dyn super::kernels::backend::KernelBackend>>,
}

impl GptqLinear {
    /// Create a GPTQ linear layer from pre-quantized components.
    ///
    /// This is used when loading GPTQ model checkpoints (e.g., from HuggingFace).
    pub fn from_parts(
        qweight: Tensor,
        scales: Tensor,
        qzeros: Tensor,
        bias: Option<Tensor>,
        group_size: usize,
    ) -> Result<Self> {
        let qw_dims = qweight.dims();
        if qw_dims.len() != 2 {
            return Err(candle_core::Error::Msg(format!(
                "GptqLinear: qweight must be 2D, got {:?}",
                qw_dims
            )));
        }
        let in_features = qw_dims[0] * 8; // 8 INT4 values packed per u32
        let out_features = qw_dims[1];

        Ok(Self {
            qweight,
            scales,
            qzeros,
            bias,
            group_size,
            in_features,
            out_features,
            qweight_marlin: None,
            backend: None,
        })
    }

    /// Quantize a floating-point weight tensor to GPTQ 4-bit format.
    ///
    /// This is a simplified quantization (no calibration data / Hessian-based
    /// optimization like the original GPTQ algorithm). It uses simple
    /// min/max group-wise quantization as a baseline.
    pub fn from_float(weight: &Tensor, bias: Option<&Tensor>, group_size: usize) -> Result<Self> {
        let dims = weight.dims();
        if dims.len() != 2 {
            return Err(candle_core::Error::Msg(format!(
                "GptqLinear expects 2D weight [out, in], got {:?}",
                dims
            )));
        }
        let out_features = dims[0];
        let in_features = dims[1];

        if in_features % group_size != 0 {
            return Err(candle_core::Error::Msg(format!(
                "in_features ({in_features}) must be divisible by group_size ({group_size})"
            )));
        }
        if in_features % 8 != 0 {
            return Err(candle_core::Error::Msg(format!(
                "in_features ({in_features}) must be divisible by 8 for INT4 packing"
            )));
        }

        let dev = weight.device();
        let w_f32 = weight.to_dtype(DType::F32)?;
        let num_groups = in_features / group_size;

        // Transpose to [in_features, out_features] for column-major GPTQ packing
        let w_t = w_f32.t()?;

        // Process group by group
        let mut all_scales = Vec::new();
        let mut all_zeros = Vec::new();
        let mut all_qweights = Vec::new();

        for g in 0..num_groups {
            let start = g * group_size;
            let end = start + group_size;
            // Slice [start:end, :] from [in_features, out_features]
            let group_w = w_t.narrow(0, start, group_size)?;

            // Find min/max per output channel across this group
            let gmin = group_w.min(0)?; // [out_features]
            let gmax = group_w.max(0)?; // [out_features]

            // Asymmetric quantization to [0, 15]:
            // scale = (max - min) / 15
            // zero = round(-min / scale)
            // w_int4 = round(w / scale) + zero, clamped to [0, 15]
            let range = (&gmax - &gmin)?;
            let epsilon = Tensor::new(&[1e-10f32], dev)?.broadcast_as(range.shape())?;
            let scale = (range.maximum(&epsilon)? / 15.0)?;

            // zero = round(-min / scale), clamped to [0, 15]
            let neg_min = gmin.neg()?;
            let zero_f = (neg_min.broadcast_div(&scale))?;
            let zero_clamped = zero_f.round()?.clamp(0.0f32, 15.0f32)?;

            all_scales.push(scale);
            all_zeros.push(zero_clamped);

            // Quantize: w_int4 = round(w / scale) + zero, clamped to [0, 15]
            let scale_col = all_scales.last().unwrap().unsqueeze(0)?; // [1, out_features]
            let zero_col = all_zeros.last().unwrap().unsqueeze(0)?;
            let w_scaled = group_w.broadcast_div(&scale_col)?;
            let w_int4 = w_scaled
                .broadcast_add(&zero_col)?
                .round()?
                .clamp(0.0f32, 15.0f32)?;
            all_qweights.push(w_int4);
        }

        // Stack scales: [num_groups, out_features]
        let scales = Tensor::stack(&all_scales, 0)?;

        // Pack zeros: each u32 holds 8 INT4 zero values
        // zeros shape before packing: [num_groups, out_features]
        // After packing: [num_groups, out_features / 8]
        let zeros_stacked = Tensor::stack(&all_zeros, 0)?; // [num_groups, out_features]
        let qzeros = pack_int4_tensor(&zeros_stacked, 1)?; // pack along dim 1

        // Stack and pack qweights:
        // qweights shape before packing: [in_features, out_features]
        // After packing: [in_features / 8, out_features]
        let qweights_stacked = Tensor::cat(&all_qweights, 0)?; // [in_features, out_features]
        let qweight = pack_int4_tensor(&qweights_stacked, 0)?; // pack along dim 0

        let bias = bias.map(|b| b.to_dtype(DType::F32).unwrap());

        Ok(Self {
            qweight,
            scales,
            qzeros,
            bias,
            group_size,
            in_features,
            out_features,
            qweight_marlin: None,
            backend: None,
        })
    }

    /// Reformat weights into Marlin tile layout (call once at load time on CUDA).
    ///
    /// Returns `Ok(true)` if reformatted, `Ok(false)` if skipped (non-CUDA or unaligned
    /// dimensions).
    ///
    /// Alignment requirement: `out_features` (N) must be a multiple of 64 and
    /// `in_features` (K) must be a multiple of 16 for the Marlin tile layout.
    ///
    /// The Marlin tile layout packs weights into `[K/16, N/64, 128]` u32 tiles,
    /// where each 128-element u32 block encodes a 16x64 sub-tile of INT4 weights.
    /// Within each tile, values are packed as:
    ///   linear_idx = row * 64 + col  (0..1023)
    ///   u32_idx = linear_idx / 8
    ///   bit_pos = linear_idx % 8
    pub fn reformat_for_marlin(
        &mut self,
        backend: &dyn super::kernels::backend::KernelBackend,
    ) -> Result<bool> {
        self.reformat_for_marlin_impl(backend, false)
    }

    /// [`reformat_for_marlin`](Self::reformat_for_marlin), then keep the
    /// original packed `qweight` on the host (15-07, `--weights-via-host`).
    /// The device copy is freed BEFORE the Marlin tile is uploaded, so the
    /// repack reuses its memory (no per-layer fragmentation growth). The
    /// Marlin forward never reads `qweight`; the host copy keeps the shape and
    /// the naive dequant fallback.
    pub fn reformat_for_marlin_parked(
        &mut self,
        backend: &dyn super::kernels::backend::KernelBackend,
    ) -> Result<bool> {
        self.reformat_for_marlin_impl(backend, true)
    }

    fn reformat_for_marlin_impl(
        &mut self,
        backend: &dyn super::kernels::backend::KernelBackend,
        park: bool,
    ) -> Result<bool> {
        // Only reformat on CUDA backend
        if backend.name() != "cuda" {
            return Ok(false);
        }
        // The raw copy was released after an earlier reformat (offload VRAM diet).
        if self.raw_qweight_released() {
            return Ok(false);
        }

        let (pack_rows, out_features) = self.qweight.dims2()?;
        let in_features = pack_rows * 8;

        // Alignment check: Marlin requires N % 64 == 0 and K % 16 == 0
        if out_features % 64 != 0 || in_features % 16 != 0 {
            tracing::warn!(
                "Skipping Marlin reformat for layer with N={out_features}, K={in_features} (alignment)"
            );
            return Ok(false);
        }

        // Reformat on CPU then transfer to device
        let device = self.qweight.device().clone();
        let qw_cpu = self.qweight.to_device(&Device::Cpu)?;
        let qw_data: Vec<u32> = qw_cpu.flatten_all()?.to_vec1()?;
        if park {
            self.qweight = qw_cpu;
        }

        let marlin_data = reformat_gptq_to_marlin(&qw_data, in_features, out_features);
        let marlin_tensor = Tensor::from_vec(
            marlin_data,
            (in_features / 16, out_features / 64, 128),
            &Device::Cpu,
        )?
        .to_device(&device)?;

        self.qweight_marlin = Some(marlin_tensor);
        Ok(true)
    }

    /// True once [`release_raw_qweight`](Self::release_raw_qweight) dropped the
    /// raw packed weights (only the Marlin copy is left).
    pub fn raw_qweight_released(&self) -> bool {
        self.in_features > 0 && self.qweight.dims().first() == Some(&0)
    }

    /// Expert offload VRAM diet (14-07): drop the raw packed `qweight` once the
    /// Marlin copy and its backend exist, because the forward then only uses
    /// the Marlin path. CPU layers (no Marlin) keep it. Returns the device bytes
    /// released (0 if nothing was dropped). [`dequantize`](Self::dequantize)
    /// errors afterwards.
    pub fn release_raw_qweight(&mut self) -> Result<usize> {
        if self.qweight_marlin.is_none() || self.backend.is_none() || self.raw_qweight_released() {
            return Ok(0);
        }
        if !self.qweight.device().is_cuda() {
            return Ok(0);
        }
        let bytes = self.qweight.elem_count() * 4;
        self.qweight = Tensor::zeros((0, self.out_features), DType::U32, &Device::Cpu)?;
        Ok(bytes)
    }

    /// Device bytes held by this layer: raw qweight (unless released), Marlin
    /// copy, scales, zeros and bias.
    pub fn device_bytes(&self) -> usize {
        let b = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        let raw = if self.raw_qweight_released() { 0 } else { b(&self.qweight) };
        raw + self.qweight_marlin.as_ref().map_or(0, b) + b(&self.scales) + b(&self.qzeros) + self.bias.as_ref().map_or(0, b)
    }

    /// Dequantize weights to the given dtype.
    ///
    /// Returns `[out_features, in_features]` (standard linear layer layout).
    pub fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        if self.raw_qweight_released() {
            return Err(candle_core::Error::Msg(
                "GptqLinear::dequantize: raw qweight was released after the Marlin reformat (expert offload)".into(),
            ));
        }
        let dev = self.qweight.device();

        // Unpack qweight: [in_features / 8, out_features] → [in_features, out_features]
        let w_int4 = unpack_int4_tensor(&self.qweight, 0, self.in_features)?;

        // Unpack qzeros: [num_groups, out_features / 8] → [num_groups, out_features]
        let zeros = unpack_int4_tensor(&self.qzeros, 1, self.out_features)?;
        let zeros_f32 = zeros.to_dtype(DType::F32)?;

        let w_f32 = w_int4.to_dtype(DType::F32)?;
        let scales_f32 = self.scales.to_dtype(DType::F32)?;

        let num_groups = self.in_features / self.group_size;

        // Dequantize group by group, then concat
        let mut dequant_groups = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            let start = g * self.group_size;
            // w_group: [group_size, out_features]
            let w_group = w_f32.narrow(0, start, self.group_size)?;

            // scale, zero: [out_features] → [1, out_features]
            let scale = scales_f32.get(g)?.unsqueeze(0)?;
            let zero = zeros_f32.get(g)?.unsqueeze(0)?;

            // dequant = (w_int4 - zero) * scale
            let dequant = (w_group.broadcast_sub(&zero))?.broadcast_mul(&scale)?;
            dequant_groups.push(dequant);
        }

        // Concat: [in_features, out_features], then transpose to [out_features, in_features]
        let w_full = Tensor::cat(&dequant_groups, 0)?;
        w_full.t()?.to_dtype(dtype)
    }

    /// Memory usage in bytes for this layer's quantized weights.
    pub fn memory_bytes(&self) -> usize {
        let qw_bytes = self.qweight.elem_count() * 4; // u32
        let s_bytes = self.scales.elem_count() * 2; // f16 typical
        let qz_bytes = self.qzeros.elem_count() * 4; // u32
        let b_bytes = self.bias.as_ref().map_or(0, |b| b.elem_count() * 4);
        qw_bytes + s_bytes + qz_bytes + b_bytes
    }

    /// Memory that would be used if weights were stored as FP16.
    pub fn fp16_memory_bytes(&self) -> usize {
        self.in_features * self.out_features * 2
    }

    /// Input features.
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output features.
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Group size.
    pub fn group_size(&self) -> usize {
        self.group_size
    }
}

impl Module for GptqLinear {
    /// Forward pass: dequantize INT4 weights and perform matmul.
    ///
    /// Dispatch order:
    /// 1. Marlin fast path: fused dequant+GEMM via backend kernel (requires both
    ///    `qweight_marlin` and `backend` to be populated at model load time)
    /// 2. Naive fallback: dequantize then matmul (always available)
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // Marlin fast path: requires both reformatted weights AND a backend
        if let (Some(ref qw_marlin), Some(ref backend)) = (&self.qweight_marlin, &self.backend) {
            // The Marlin kernel computes in F16 (input cast inside) and returns F16;
            // hand the result back in the caller's activation dtype so the residual
            // stream (FP32 for quantized models, DTYPE-04) stays uniform.
            let result = backend.marlin_gemm(xs, qw_marlin, &self.scales, &self.qzeros, self.group_size)?;
            let result = if result.dtype() != xs.dtype() { result.to_dtype(xs.dtype())? } else { result };
            return match &self.bias {
                Some(b) => {
                    let b = b.to_dtype(result.dtype())?;
                    result.broadcast_add(&b)
                }
                None => Ok(result),
            };
        }

        // Naive dequant + matmul fallback
        let input_dtype = xs.dtype();
        let w = self.dequantize(input_dtype)?;

        // xs: [..., in_features], w: [out_features, in_features]
        let w_t = w.t()?;
        let output = xs.matmul(&w_t)?;

        match &self.bias {
            Some(b) => {
                let b = b.to_dtype(input_dtype)?;
                output.broadcast_add(&b)
            }
            None => Ok(output),
        }
    }
}

// ─── AWQ 4-bit quantized linear layer ──────────────────────────────────────

/// AWQ (Activation-Aware Weight Quantization) 4-bit linear layer (W4A16).
///
/// AWQ uses the same INT4 packed weight format as GPTQ — the difference is in
/// the calibration algorithm (activation-aware scaling) which happens offline.
/// At inference time, the dequantization is identical:
///
///   `w_float = (w_int4 - zero) * scale`
///
/// Memory layout matches GPTQ:
/// - `qweight`: `[in_features / 8, out_features]` as `U32` — packed 4-bit weights
/// - `scales`: `[in_features / group_size, out_features]` as `F16/F32`
/// - `qzeros`: `[in_features / group_size, out_features / 8]` as `U32` — packed 4-bit zeros
/// - Optional `bias`: `[out_features]`
#[derive(Clone)]
pub struct AwqLinear {
    /// The underlying GPTQ-format layer. AWQ reuses the same packed format.
    inner: GptqLinear,
}

impl AwqLinear {
    /// Create an AWQ linear layer from pre-quantized components.
    ///
    /// This is used when loading AWQ model checkpoints (e.g., from HuggingFace).
    /// The packed format is identical to GPTQ.
    pub fn from_parts(
        qweight: Tensor,
        scales: Tensor,
        qzeros: Tensor,
        bias: Option<Tensor>,
        group_size: usize,
    ) -> Result<Self> {
        let inner = GptqLinear::from_parts(qweight, scales, qzeros, bias, group_size)?;
        Ok(Self { inner })
    }

    /// Quantize a floating-point weight tensor to AWQ 4-bit format.
    ///
    /// This is a simplified quantization without activation-aware calibration.
    /// For production use, pre-quantized AWQ checkpoints from AutoAWQ should be
    /// loaded via `from_parts` instead. This method uses the same simple min/max
    /// quantization as GPTQ as a baseline.
    pub fn from_float(weight: &Tensor, bias: Option<&Tensor>, group_size: usize) -> Result<Self> {
        let inner = GptqLinear::from_float(weight, bias, group_size)?;
        Ok(Self { inner })
    }

    /// Dequantize weights to the given dtype.
    pub fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        self.inner.dequantize(dtype)
    }

    /// Memory usage in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    /// Memory that would be used if weights were FP16.
    pub fn fp16_memory_bytes(&self) -> usize {
        self.inner.fp16_memory_bytes()
    }

    /// Input features.
    pub fn in_features(&self) -> usize {
        self.inner.in_features()
    }

    /// Output features.
    pub fn out_features(&self) -> usize {
        self.inner.out_features()
    }

    /// Group size.
    pub fn group_size(&self) -> usize {
        self.inner.group_size()
    }

    /// Mutable access to the inner GptqLinear (for Marlin reformatting).
    pub fn inner_mut(&mut self) -> &mut GptqLinear {
        &mut self.inner
    }
}

impl Module for AwqLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.inner.forward(xs)
    }
}

// ─── AutoAWQ packing (12-07) ──────────────────────────────────────────────

/// AutoAWQ GEMM nibble order: nibble `i` of a packed int32 holds column
/// `8 * c + AWQ_PACK_ORDER[i]` (AutoAWQ `WQLinear_GEMM.from_linear`
/// `order_map`; transformers/vLLM unpack with the inverse `[0,4,1,5,2,6,3,7]`).
pub(crate) const AWQ_PACK_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// Convert AutoAWQ GEMM packing to the GPTQ layout `GptqLinear` uses.
///
/// AutoAWQ: `qweight [K, N/8]` and `qzeros [G, N/8]`, both packed along the
/// output dim in `AWQ_PACK_ORDER`, true (not offset) zeros, `scales [G, N]`.
/// GPTQ: `qweight [K/8, N]` packed along K (nibble `b` = row `8p + b`) and
/// `qzeros [G, N/8]` packed along N in sequential order. Scales are unchanged.
/// Runs on the host; results go back to `qweight`'s device.
pub(crate) fn awq_to_gptq_layout(qweight: &Tensor, qzeros: &Tensor) -> Result<(Tensor, Tensor)> {
    let (k, n8) = qweight.dims2()?;
    let (g, zn8) = qzeros.dims2()?;
    if k % 8 != 0 || zn8 != n8 {
        candle_core::bail!("awq_to_gptq_layout: qweight [{k}, {n8}] / qzeros [{g}, {zn8}] are not AutoAWQ GEMM shapes");
    }
    let n = n8 * 8;
    let dev = qweight.device().clone();
    let qw: Vec<u32> = qweight.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
    let qz: Vec<u32> = qzeros.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
    let mut out_w = vec![0u32; k / 8 * n];
    for row in 0..k {
        let (pr, shift) = (row / 8, 4 * (row % 8) as u32);
        for c in 0..n8 {
            let packed = qw[row * n8 + c];
            for (i, &o) in AWQ_PACK_ORDER.iter().enumerate() {
                let v = (packed >> (4 * i as u32)) & 0xF;
                out_w[pr * n + 8 * c + o] |= v << shift;
            }
        }
    }
    let mut out_z = vec![0u32; g * n8];
    for (dst, &packed) in out_z.iter_mut().zip(&qz) {
        for (i, &o) in AWQ_PACK_ORDER.iter().enumerate() {
            *dst |= ((packed >> (4 * i as u32)) & 0xF) << (4 * o as u32);
        }
    }
    Ok((
        Tensor::from_vec(out_w, (k / 8, n), &Device::Cpu)?.to_device(&dev)?,
        Tensor::from_vec(out_z, (g, n8), &Device::Cpu)?.to_device(&dev)?,
    ))
}

// ─── Marlin tile layout reformatting ──────────────────────────────────────

/// Reformat GPTQ packed INT4 weights into Marlin tile layout.
///
/// Input: `qw` is flat `[K/8, N]` u32 data (8 INT4 values packed per u32, along K dim).
/// Output: `[K/16, N/64, 128]` u32 data in Marlin tile layout.
///
/// Each output tile is a 16x64 sub-matrix of the weight matrix. Within each tile,
/// the 1024 INT4 values are packed into 128 u32 values (8 nibbles each):
///   linear_idx = row * 64 + col
///   u32_idx = linear_idx / 8
///   bit_pos = linear_idx % 8
pub(crate) fn reformat_gptq_to_marlin(qw: &[u32], k: usize, n: usize) -> Vec<u32> {
    let num_k_tiles = k / 16;
    let num_n_tiles = n / 64;
    let total_u32 = num_k_tiles * num_n_tiles * 128;
    let mut out = vec![0u32; total_u32];

    // Helper: extract INT4 value at position (row, col) in the original GPTQ layout.
    // GPTQ layout: qw is [K/8, N] where each u32 at [pack_row, col] holds 8 INT4 values
    // for rows pack_row*8 .. pack_row*8+7.
    let get_int4 = |row: usize, col: usize| -> u32 {
        let pack_row = row / 8;
        let bit_pos = row % 8;
        let packed = qw[pack_row * n + col];
        (packed >> (bit_pos as u32 * 4)) & 0xF
    };

    for kt in 0..num_k_tiles {
        for nt in 0..num_n_tiles {
            let tile_base = (kt * num_n_tiles + nt) * 128;
            // Pack 16x64 = 1024 INT4 values into 128 u32 values
            for r in 0..16usize {
                for c in 0..64usize {
                    let linear_idx = r * 64 + c;
                    let u32_idx = linear_idx / 8;
                    let bit_pos = linear_idx % 8;
                    let row = kt * 16 + r;
                    let col = nt * 64 + c;
                    let nibble = get_int4(row, col);
                    out[tile_base + u32_idx] |= nibble << (bit_pos as u32 * 4);
                }
            }
        }
    }

    out
}

// ─── INT4 packing / unpacking helpers ─────────────────────────────────────

/// Pack a tensor of INT4 values (stored as F32 in [0, 15]) into u32.
///
/// Packs 8 consecutive values along `pack_dim` into one u32.
/// Input shape along `pack_dim` must be divisible by 8.
fn pack_int4_tensor(values: &Tensor, pack_dim: usize) -> Result<Tensor> {
    let dev = values.device();
    let shape = values.dims().to_vec();
    let n = shape[pack_dim];

    if n % 8 != 0 {
        return Err(candle_core::Error::Msg(format!(
            "pack_int4: dimension {pack_dim} size {n} must be divisible by 8"
        )));
    }

    let values_f32 = values.to_dtype(DType::F32)?;
    let flat: Vec<f32> = values_f32.flatten_all()?.to_vec1()?;

    // Compute strides for the packing dimension
    let outer: usize = shape[..pack_dim].iter().product();
    let inner: usize = shape[pack_dim + 1..].iter().product();
    let packed_n = n / 8;

    let mut packed = vec![0u32; outer * packed_n * inner];

    for o in 0..outer {
        for p in 0..packed_n {
            for i in 0..inner {
                let mut val = 0u32;
                for bit in 0..8u32 {
                    let src_idx = o * n * inner + (p * 8 + bit as usize) * inner + i;
                    let nibble = (flat[src_idx] as u32) & 0xF;
                    val |= nibble << (bit * 4);
                }
                let dst_idx = o * packed_n * inner + p * inner + i;
                packed[dst_idx] = val;
            }
        }
    }

    let mut packed_shape = shape;
    packed_shape[pack_dim] = packed_n;

    // Store as U32 tensor
    Tensor::from_vec(packed, packed_shape, dev)
}

/// Unpack a u32 tensor of packed INT4 values back to individual values.
///
/// Each u32 produces 8 INT4 values along `pack_dim`.
/// `target_size` is the unpacked size along that dimension.
fn unpack_int4_tensor(packed: &Tensor, pack_dim: usize, target_size: usize) -> Result<Tensor> {
    let dev = packed.device();
    let shape = packed.dims().to_vec();
    let packed_n = shape[pack_dim];

    if target_size != packed_n * 8 {
        return Err(candle_core::Error::Msg(format!(
            "unpack_int4: target_size {target_size} != packed_n {packed_n} * 8"
        )));
    }

    let outer: usize = shape[..pack_dim].iter().product();
    let inner: usize = shape[pack_dim + 1..].iter().product();

    // Read packed values as u32 (for bit manipulation).
    // Safetensors stores GPTQ packed weights as I32 (torch.int32),
    // but the bit pattern is identical to U32 for packed INT4 nibbles.
    let flat_u32: Vec<u32> = {
        let flat = packed.flatten_all()?;
        match flat.dtype() {
            DType::U32 => flat.to_vec1::<u32>()?,
            DType::I32 => flat.to_vec1::<i32>()?.into_iter().map(|v| v as u32).collect(),
            other => return Err(candle_core::Error::Msg(format!(
                "unpack_int4: expected U32 or I32 packed tensor, got {other:?}"
            ))),
        }
    };

    let mut unpacked = vec![0u8; outer * target_size * inner];

    for o in 0..outer {
        for p in 0..packed_n {
            for i in 0..inner {
                let src_idx = o * packed_n * inner + p * inner + i;
                let val = flat_u32[src_idx];
                for bit in 0..8usize {
                    let nibble = ((val >> (bit as u32 * 4)) & 0xF) as u8;
                    let dst_idx = o * target_size * inner + (p * 8 + bit) * inner + i;
                    unpacked[dst_idx] = nibble;
                }
            }
        }
    }

    let mut unpacked_shape = shape;
    unpacked_shape[pack_dim] = target_size;

    Tensor::from_vec(unpacked, unpacked_shape, dev)
}

// ─── Wrapper enum for optional quantization ──────────────────────────────

/// A linear layer that may or may not be quantized.
///
/// This is the main interface used by model code — it wraps either a
/// standard `QMatMul` (from GGUF) or an `Int8` quantized linear layer.
#[derive(Clone)]
pub enum MaybeQuantizedLinear {
    /// Standard candle quantized matmul (GGUF native quantization).
    QMatMul(candle_core::quantized::QMatMul),
    /// INT8 weight-only quantization (W8A16).
    Int8(QuantizedLinear),
    /// GPTQ 4-bit quantization (W4A16).
    Gptq(GptqLinear),
    /// AWQ 4-bit quantization (W4A16).
    Awq(AwqLinear),
    /// FP8 E4M3 weight-only quantization (W8A16).
    Fp8(super::fp8::Fp8Linear),
}

impl Module for MaybeQuantizedLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QMatMul(qmm) => match qmm {
                // candle's quantized (GGUF) matmul kernels only accept F32
                // activations; keep the caller's dtype on the way out.
                candle_core::quantized::QMatMul::QTensor(_) if xs.dtype() != DType::F32 => {
                    qmm.forward(&xs.to_dtype(DType::F32)?)?.to_dtype(xs.dtype())
                }
                // candle cc239bac Metal: the quantized mm path (inputs with
                // more than one row, `QMetalStorage::fwd`) rebuilds the input
                // layout from offset 0 and drops the storage start offset, so
                // a `narrow`ed row block (e.g. one sequence of a batch) reads
                // the rows at the start of the buffer instead. Hand it a fresh
                // tensor (23-08; the 1-row mv path keeps the offset).
                candle_core::quantized::QMatMul::QTensor(_)
                    if xs.device().is_metal() && xs.layout().start_offset() != 0 =>
                {
                    qmm.forward(&xs.force_contiguous()?)
                }
                // Dense weights kept in a different precision than the
                // activations (e.g. FP32 lm_head per DTYPE-04 behind BF16
                // layers): compute in the weight's dtype. The output follows
                // the weight dtype, so an FP32 lm_head yields FP32 logits.
                candle_core::quantized::QMatMul::Tensor(w) if w.dtype() != xs.dtype() => {
                    qmm.forward(&xs.to_dtype(w.dtype())?)
                }
                _ => qmm.forward(xs),
            },
            Self::Int8(ql) => ql.forward(xs),
            Self::Gptq(gl) => gl.forward(xs),
            Self::Awq(al) => al.forward(xs),
            Self::Fp8(fl) => fl.forward(xs),
        }
    }
}

/// Helper: dequantize a QMatMul to F32.
fn dequant_qmatmul(
    qmm: &candle_core::quantized::QMatMul,
    device: &Device,
) -> Result<Tensor> {
    match qmm {
        candle_core::quantized::QMatMul::QTensor(qt) => qt.dequantize(device),
        candle_core::quantized::QMatMul::Tensor(t) => t.to_dtype(DType::F32),
        candle_core::quantized::QMatMul::TensorF16(t) => t.to_dtype(DType::F32),
    }
}

impl MaybeQuantizedLinear {
    /// Activation dtype this layer computes in natively, if it is a dense
    /// weight (`QMatMul::Tensor`). Quantized GGUF weights compute in F32;
    /// INT8/FP8/GPTQ/AWQ adapt to the input dtype (`None`).
    pub fn compute_dtype(&self) -> Option<DType> {
        match self {
            Self::QMatMul(candle_core::quantized::QMatMul::Tensor(t)) => Some(t.dtype()),
            Self::QMatMul(candle_core::quantized::QMatMul::QTensor(_)) => Some(DType::F32),
            _ => None,
        }
    }

    /// True for packed INT4 layers (GPTQ/AWQ).
    pub fn is_packed_int4(&self) -> bool {
        matches!(self, Self::Gptq(_) | Self::Awq(_))
    }

    /// True when the layer applies its own bias in `forward` (GPTQ/AWQ layers
    /// load `{prefix}.bias` alongside the packed weights). Callers that add a
    /// separately loaded bias must skip it in that case.
    pub fn owns_bias(&self) -> bool {
        self.owned_bias().is_some()
    }

    /// The bias a GPTQ/AWQ layer applies itself (see [`Self::owns_bias`]).
    pub fn owned_bias(&self) -> Option<&Tensor> {
        match self {
            Self::Gptq(g) => g.bias.as_ref(),
            Self::Awq(a) => a.inner.bias.as_ref(),
            _ => None,
        }
    }

    /// Return a reference to the dense weight tensor, if this linear is unquantized.
    ///
    /// Returns `Some(&Tensor)` for `QMatMul::Tensor` and `QMatMul::TensorF16` variants,
    /// `None` for quantized variants (QTensor, Int8, Gptq, Awq).
    /// The returned tensor has shape `[out_features, in_features]`.
    pub fn weight_tensor(&self) -> Option<&Tensor> {
        match self {
            Self::QMatMul(qmm) => match qmm {
                candle_core::quantized::QMatMul::Tensor(t) => Some(t),
                candle_core::quantized::QMatMul::TensorF16(t) => Some(t),
                candle_core::quantized::QMatMul::QTensor(_) => None,
            },
            _ => None,
        }
    }

    /// Create from a candle QMatMul, optionally quantizing to INT8 or GPTQ.
    pub fn from_qmatmul(
        qmm: candle_core::quantized::QMatMul,
        method: QuantizationMethod,
        device: &Device,
    ) -> Result<Self> {
        match method {
            QuantizationMethod::None => Ok(Self::QMatMul(qmm)),
            QuantizationMethod::Int8WeightOnly => {
                let w_f32 = dequant_qmatmul(&qmm, device)?;
                let ql = QuantizedLinear::from_float(&w_f32, None)?;
                Ok(Self::Int8(ql))
            }
            QuantizationMethod::Gptq => {
                // Dequantize to F32, then re-quantize to GPTQ 4-bit
                let w_f32 = dequant_qmatmul(&qmm, device)?;
                let gl = GptqLinear::from_float(&w_f32, None, 128)?;
                Ok(Self::Gptq(gl))
            }
            QuantizationMethod::Awq => {
                // Dequantize to F32, then re-quantize to AWQ 4-bit
                let w_f32 = dequant_qmatmul(&qmm, device)?;
                let al = AwqLinear::from_float(&w_f32, None, 128)?;
                Ok(Self::Awq(al))
            }
            QuantizationMethod::Fp8 => {
                // Dequantize to F32, then re-quantize to FP8 E4M3
                let w_f32 = dequant_qmatmul(&qmm, device)?;
                let fl = super::fp8::Fp8Linear::from_float(
                    &w_f32,
                    None,
                    super::fp8::Fp8Config::default(),
                )?;
                Ok(Self::Fp8(fl))
            }
        }
    }
}

// ─── Utility ─────────────────────────────────────────────────────────────

/// Compute total INT8 model memory for logging.
pub fn estimate_int8_memory(num_params: usize) -> usize {
    // 1 byte per weight + 4 bytes per output channel (amortized ~1.01 bytes/param)
    num_params
}

/// Compute FP16 model memory for comparison.
pub fn estimate_fp16_memory(num_params: usize) -> usize {
    num_params * 2
}

// ─── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    #[test]
    fn test_quantize_dequantize_identity_small() {
        // Small weight matrix — quantize and dequantize should be close to original
        let w = Tensor::new(
            &[[1.0f32, -0.5, 0.25], [0.75, -1.0, 0.0]],
            &Device::Cpu,
        )
        .unwrap();
        let ql = QuantizedLinear::from_float(&w, None).unwrap();
        let w_deq = ql.dequantize(DType::F32).unwrap();
        let diff = (&w - &w_deq).unwrap().abs().unwrap();
        let max_err: f32 = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        // Per-channel INT8 with 127 levels: max error ≈ max_abs/127
        assert!(
            max_err < 0.02,
            "max quantization error {max_err} too large"
        );
    }

    #[test]
    fn test_quantize_zeros() {
        let w = Tensor::zeros((4, 8), DType::F32, &Device::Cpu).unwrap();
        let ql = QuantizedLinear::from_float(&w, None).unwrap();
        let w_deq = ql.dequantize(DType::F32).unwrap();
        let max_val: f32 = w_deq
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(max_val < 1e-6, "dequantized zeros should be ~0, got {max_val}");
    }

    #[test]
    fn test_quantized_linear_forward_shape() {
        let w = Tensor::randn(0f32, 1.0, (16, 32), &Device::Cpu).unwrap();
        let ql = QuantizedLinear::from_float(&w, None).unwrap();
        let x = Tensor::randn(0f32, 1.0, (4, 32), &Device::Cpu).unwrap();
        let y = ql.forward(&x).unwrap();
        assert_eq!(y.dims(), &[4, 16]);
    }

    #[test]
    fn test_quantized_linear_forward_with_bias() {
        let w = Tensor::randn(0f32, 1.0, (8, 16), &Device::Cpu).unwrap();
        let b = Tensor::ones(8, DType::F32, &Device::Cpu).unwrap();
        let ql = QuantizedLinear::from_float(&w, Some(&b)).unwrap();
        let x = Tensor::zeros((2, 16), DType::F32, &Device::Cpu).unwrap();
        let y = ql.forward(&x).unwrap();
        // With zero input, output should be bias
        let data: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        for v in &data {
            assert!(
                (v - 1.0).abs() < 1e-4,
                "expected ~1.0 (bias), got {v}"
            );
        }
    }

    #[test]
    fn test_quantized_linear_closeness() {
        // Compare quantized forward to full-precision forward
        let w = Tensor::randn(0f32, 0.1, (64, 128), &Device::Cpu).unwrap();
        let x = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();

        // Full-precision result
        let y_fp = x.matmul(&w.t().unwrap()).unwrap();

        // Quantized result
        let ql = QuantizedLinear::from_float(&w, None).unwrap();
        let y_q = ql.forward(&x).unwrap();

        // Relative error should be small
        let diff = (&y_fp - &y_q).unwrap().abs().unwrap();
        let y_abs = y_fp.abs().unwrap();
        let max_diff: f32 = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        let max_val: f32 = y_abs
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        let rel_err = max_diff / (max_val + 1e-8);
        assert!(
            rel_err < 0.05,
            "relative error {rel_err:.4} too large (max_diff={max_diff}, max_val={max_val})"
        );
    }

    #[test]
    fn test_memory_savings() {
        let w = Tensor::randn(0f32, 1.0, (1024, 4096), &Device::Cpu).unwrap();
        let ql = QuantizedLinear::from_float(&w, None).unwrap();
        let int8_bytes = ql.memory_bytes();
        let fp16_bytes = ql.fp16_memory_bytes();
        // INT8 should be roughly half of FP16
        assert!(
            int8_bytes < fp16_bytes,
            "INT8 ({int8_bytes}) should be less than FP16 ({fp16_bytes})"
        );
        let ratio = int8_bytes as f64 / fp16_bytes as f64;
        assert!(
            ratio < 0.55,
            "INT8/FP16 ratio {ratio:.2} should be < 0.55"
        );
    }

    #[test]
    fn test_quantization_method_parse() {
        assert_eq!(
            "int8".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Int8WeightOnly
        );
        assert_eq!(
            "w8a16".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Int8WeightOnly
        );
        assert_eq!(
            "none".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::None
        );
        assert_eq!(
            "gptq".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Gptq
        );
        assert_eq!(
            "w4a16".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Gptq
        );
        assert_eq!(
            "fp8".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Fp8
        );
        assert_eq!(
            "fp8-e4m3".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Fp8
        );
    }

    #[test]
    fn test_quantization_method_display() {
        assert_eq!(QuantizationMethod::None.to_string(), "none");
        assert_eq!(QuantizationMethod::Int8WeightOnly.to_string(), "int8");
        assert_eq!(QuantizationMethod::Gptq.to_string(), "gptq");
    }

    #[test]
    fn test_maybe_quantized_linear_qmatmul() {
        // Verify MaybeQuantizedLinear::QMatMul variant works
        let w = Tensor::randn(0f32, 1.0, (8, 16), &Device::Cpu).unwrap();
        let qmm = candle_core::quantized::QMatMul::Tensor(w);
        let mql =
            MaybeQuantizedLinear::from_qmatmul(qmm, QuantizationMethod::None, &Device::Cpu)
                .unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 16), &Device::Cpu).unwrap();
        let y = mql.forward(&x).unwrap();
        assert_eq!(y.dims(), &[2, 8]);
    }

    #[test]
    fn test_maybe_quantized_linear_int8() {
        // Verify MaybeQuantizedLinear::Int8 variant works via from_qmatmul
        let w = Tensor::randn(0f32, 1.0, (8, 16), &Device::Cpu).unwrap();
        let qmm = candle_core::quantized::QMatMul::Tensor(w);
        let mql = MaybeQuantizedLinear::from_qmatmul(
            qmm,
            QuantizationMethod::Int8WeightOnly,
            &Device::Cpu,
        )
        .unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 16), &Device::Cpu).unwrap();
        let y = mql.forward(&x).unwrap();
        assert_eq!(y.dims(), &[2, 8]);
    }

    #[test]
    fn test_from_parts() {
        let weights_u8 =
            Tensor::new(&[[128u8, 129, 127], [128, 128, 128]], &Device::Cpu).unwrap();
        let scales = Tensor::new(&[0.01f32, 0.02], &Device::Cpu).unwrap();
        let ql = QuantizedLinear::from_parts(weights_u8, scales, None).unwrap();
        let x = Tensor::ones((1, 3), DType::F32, &Device::Cpu).unwrap();
        let y = ql.forward(&x).unwrap();
        assert_eq!(y.dims(), &[1, 2]);
    }

    // ── GPTQ tests ──────────────────────────────────────────────────────

    #[test]
    fn test_int4_pack_unpack_roundtrip() {
        // Create a [2, 8] tensor of INT4 values [0..15]
        let data: Vec<f32> = (0..16).map(|i| (i % 16) as f32).collect();
        let t = Tensor::from_vec(data.clone(), (2, 8), &Device::Cpu).unwrap();

        // Pack along dim 1: [2, 8] → [2, 1]
        let packed = pack_int4_tensor(&t, 1).unwrap();
        assert_eq!(packed.dims(), &[2, 1]);

        // Unpack: [2, 1] → [2, 8]
        let unpacked = unpack_int4_tensor(&packed, 1, 8).unwrap();
        assert_eq!(unpacked.dims(), &[2, 8]);

        // Verify roundtrip
        let unpacked_data: Vec<u8> = unpacked.flatten_all().unwrap().to_vec1().unwrap();
        for (i, (&orig, &rt)) in data.iter().zip(unpacked_data.iter()).enumerate() {
            assert_eq!(
                orig as u8, rt,
                "mismatch at index {i}: expected {orig}, got {rt}"
            );
        }
    }

    #[test]
    fn test_int4_pack_unpack_dim0() {
        // Pack along dim 0: [8, 4] → [1, 4]
        let data: Vec<f32> = (0..32).map(|i| (i % 16) as f32).collect();
        let t = Tensor::from_vec(data.clone(), (8, 4), &Device::Cpu).unwrap();

        let packed = pack_int4_tensor(&t, 0).unwrap();
        assert_eq!(packed.dims(), &[1, 4]);

        let unpacked = unpack_int4_tensor(&packed, 0, 8).unwrap();
        assert_eq!(unpacked.dims(), &[8, 4]);

        let unpacked_data: Vec<u8> = unpacked.flatten_all().unwrap().to_vec1().unwrap();
        for (i, (&orig, &rt)) in data.iter().zip(unpacked_data.iter()).enumerate() {
            assert_eq!(
                orig as u8, rt,
                "mismatch at index {i}: expected {orig}, got {rt}"
            );
        }
    }

    #[test]
    fn test_gptq_from_float_shape() {
        // [out=16, in=32], group_size=8 → 4 groups
        let w = Tensor::randn(0f32, 0.1, (16, 32), &Device::Cpu).unwrap();
        let gl = GptqLinear::from_float(&w, None, 8).unwrap();

        assert_eq!(gl.in_features(), 32);
        assert_eq!(gl.out_features(), 16);
        assert_eq!(gl.group_size(), 8);

        // qweight: [32/8, 16] = [4, 16]
        assert_eq!(gl.qweight.dims(), &[4, 16]);
        // scales: [4, 16] (4 groups)
        assert_eq!(gl.scales.dims(), &[4, 16]);
        // qzeros: [4, 16/8] = [4, 2]
        assert_eq!(gl.qzeros.dims(), &[4, 2]);
    }

    #[test]
    fn test_gptq_forward_shape() {
        let w = Tensor::randn(0f32, 0.1, (16, 64), &Device::Cpu).unwrap();
        let gl = GptqLinear::from_float(&w, None, 8).unwrap();
        let x = Tensor::randn(0f32, 1.0, (4, 64), &Device::Cpu).unwrap();
        let y = gl.forward(&x).unwrap();
        assert_eq!(y.dims(), &[4, 16]);
    }

    #[test]
    fn test_gptq_dequantize_closeness() {
        // Quantize → dequantize should be close to original
        let w = Tensor::randn(0f32, 0.1, (32, 128), &Device::Cpu).unwrap();
        let gl = GptqLinear::from_float(&w, None, 128).unwrap();
        let w_deq = gl.dequantize(DType::F32).unwrap();

        let diff = (&w - &w_deq).unwrap().abs().unwrap();
        let max_err: f32 = diff.max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let w_max: f32 = w.abs().unwrap().max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let rel_err = max_err / (w_max + 1e-8);

        // 4-bit quantization with 16 levels: expect ~6% max relative error
        assert!(
            rel_err < 0.15,
            "GPTQ relative error {rel_err:.4} too large (max_err={max_err:.6}, w_max={w_max:.4})"
        );
    }

    #[test]
    fn test_gptq_forward_closeness() {
        // GPTQ forward should be close to full-precision forward
        let w = Tensor::randn(0f32, 0.1, (32, 128), &Device::Cpu).unwrap();
        let x = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();

        let y_fp = x.matmul(&w.t().unwrap()).unwrap();

        let gl = GptqLinear::from_float(&w, None, 128).unwrap();
        let y_q = gl.forward(&x).unwrap();

        let diff = (&y_fp - &y_q).unwrap().abs().unwrap();
        let max_diff: f32 = diff.max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let max_val: f32 = y_fp.abs().unwrap().max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let rel_err = max_diff / (max_val + 1e-8);

        assert!(
            rel_err < 0.20,
            "GPTQ forward relative error {rel_err:.4} too large"
        );
    }

    #[test]
    fn test_gptq_memory_savings() {
        // GPTQ should use ~4x less memory than FP16
        let w = Tensor::randn(0f32, 1.0, (1024, 4096), &Device::Cpu).unwrap();
        let gl = GptqLinear::from_float(&w, None, 128).unwrap();

        let gptq_bytes = gl.memory_bytes();
        let fp16_bytes = gl.fp16_memory_bytes();

        assert!(
            gptq_bytes < fp16_bytes,
            "GPTQ ({gptq_bytes}) should be less than FP16 ({fp16_bytes})"
        );
        let ratio = gptq_bytes as f64 / fp16_bytes as f64;
        // With scales and zeros overhead, ratio should be ~0.3
        assert!(
            ratio < 0.40,
            "GPTQ/FP16 ratio {ratio:.2} should be < 0.40"
        );
    }

    #[test]
    fn test_gptq_with_bias() {
        let w = Tensor::randn(0f32, 0.1, (8, 16), &Device::Cpu).unwrap();
        let b = Tensor::ones(8, DType::F32, &Device::Cpu).unwrap();
        let gl = GptqLinear::from_float(&w, Some(&b), 8).unwrap();

        let x = Tensor::zeros((2, 16), DType::F32, &Device::Cpu).unwrap();
        let y = gl.forward(&x).unwrap();
        assert_eq!(y.dims(), &[2, 8]);

        // With zero input, output should be ~bias (plus quantization noise in dequant * 0)
        let data: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        for v in &data {
            assert!(
                (v - 1.0).abs() < 0.1,
                "expected ~1.0 (bias), got {v}"
            );
        }
    }

    #[test]
    fn test_gptq_from_parts() {
        // Manual construction with known packed data
        // 8 INT4 values per u32: values [0,1,2,...,7] packed = 0x76543210
        let packed_val: u32 = 0x76543210;
        let qweight = Tensor::from_vec(vec![packed_val; 8], (1, 8), &Device::Cpu).unwrap();
        let scales = Tensor::from_vec(vec![0.1f32; 8], (1, 8), &Device::Cpu).unwrap();
        // zeros packed: 8 zero values of 0 → all packed to 0
        let qzeros = Tensor::from_vec(vec![0u32; 1], (1, 1), &Device::Cpu).unwrap();

        let gl = GptqLinear::from_parts(qweight, scales, qzeros, None, 8).unwrap();
        assert_eq!(gl.in_features(), 8);
        assert_eq!(gl.out_features(), 8);

        let x = Tensor::ones((1, 8), DType::F32, &Device::Cpu).unwrap();
        let y = gl.forward(&x).unwrap();
        assert_eq!(y.dims(), &[1, 8]);
    }

    #[test]
    fn test_maybe_quantized_linear_gptq() {
        // in_features must be divisible by 128 (group_size) and 8 (INT4 packing)
        let w = Tensor::randn(0f32, 1.0, (16, 128), &Device::Cpu).unwrap();
        let qmm = candle_core::quantized::QMatMul::Tensor(w);
        let mql = MaybeQuantizedLinear::from_qmatmul(
            qmm,
            QuantizationMethod::Gptq,
            &Device::Cpu,
        )
        .unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 128), &Device::Cpu).unwrap();
        let y = mql.forward(&x).unwrap();
        assert_eq!(y.dims(), &[2, 16]);
    }

    // ── KV cache dtype tests ────────────────────────────────────────────

    #[test]
    fn test_kv_cache_dtype_parse() {
        assert_eq!("auto".parse::<KVCacheDType>().unwrap(), KVCacheDType::Auto);
        assert_eq!("fp16".parse::<KVCacheDType>().unwrap(), KVCacheDType::F16);
        assert_eq!("f16".parse::<KVCacheDType>().unwrap(), KVCacheDType::F16);
        assert_eq!("half".parse::<KVCacheDType>().unwrap(), KVCacheDType::F16);
        assert_eq!("bf16".parse::<KVCacheDType>().unwrap(), KVCacheDType::BF16);
        assert_eq!("bfloat16".parse::<KVCacheDType>().unwrap(), KVCacheDType::BF16);
        assert_eq!("fp8".parse::<KVCacheDType>().unwrap(), KVCacheDType::Fp8E4M3);
        assert_eq!("fp8e4m3".parse::<KVCacheDType>().unwrap(), KVCacheDType::Fp8E4M3);
        assert_eq!("fp8_e4m3".parse::<KVCacheDType>().unwrap(), KVCacheDType::Fp8E4M3);
    }

    #[test]
    fn test_kv_cache_dtype_resolve() {
        assert_eq!(KVCacheDType::Auto.resolve(DType::F32), DType::F32);
        assert_eq!(KVCacheDType::Auto.resolve(DType::F16), DType::F16);
        assert_eq!(KVCacheDType::F16.resolve(DType::F32), DType::F16);
        assert_eq!(KVCacheDType::BF16.resolve(DType::F32), DType::BF16);
        assert_eq!(KVCacheDType::Fp8E4M3.resolve(DType::F32), DType::U8);
    }

    #[test]
    fn test_kv_cache_dtype_display() {
        assert_eq!(KVCacheDType::Auto.to_string(), "auto");
        assert_eq!(KVCacheDType::F16.to_string(), "fp16");
        assert_eq!(KVCacheDType::BF16.to_string(), "bf16");
        assert_eq!(KVCacheDType::Fp8E4M3.to_string(), "fp8");
    }

    // ── AWQ tests ───────────────────────────────────────────────────────

    #[test]
    fn test_awq_from_float_shape() {
        let w = Tensor::randn(0f32, 0.1, (16, 32), &Device::Cpu).unwrap();
        let al = AwqLinear::from_float(&w, None, 8).unwrap();
        assert_eq!(al.in_features(), 32);
        assert_eq!(al.out_features(), 16);
        assert_eq!(al.group_size(), 8);
    }

    #[test]
    fn test_awq_forward_shape() {
        let w = Tensor::randn(0f32, 0.1, (16, 64), &Device::Cpu).unwrap();
        let al = AwqLinear::from_float(&w, None, 8).unwrap();
        let x = Tensor::randn(0f32, 1.0, (4, 64), &Device::Cpu).unwrap();
        let y = al.forward(&x).unwrap();
        assert_eq!(y.dims(), &[4, 16]);
    }

    #[test]
    fn test_awq_dequantize_closeness() {
        let w = Tensor::randn(0f32, 0.1, (32, 128), &Device::Cpu).unwrap();
        let al = AwqLinear::from_float(&w, None, 128).unwrap();
        let w_deq = al.dequantize(DType::F32).unwrap();

        let diff = (&w - &w_deq).unwrap().abs().unwrap();
        let max_err: f32 = diff.max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let w_max: f32 = w.abs().unwrap().max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let rel_err = max_err / (w_max + 1e-8);

        assert!(
            rel_err < 0.15,
            "AWQ relative error {rel_err:.4} too large (max_err={max_err:.6}, w_max={w_max:.4})"
        );
    }

    #[test]
    fn test_awq_forward_closeness() {
        let w = Tensor::randn(0f32, 0.1, (32, 128), &Device::Cpu).unwrap();
        let x = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();
        let y_fp = x.matmul(&w.t().unwrap()).unwrap();

        let al = AwqLinear::from_float(&w, None, 128).unwrap();
        let y_q = al.forward(&x).unwrap();

        let diff = (&y_fp - &y_q).unwrap().abs().unwrap();
        let max_diff: f32 = diff.max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let max_val: f32 = y_fp.abs().unwrap().max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        let rel_err = max_diff / (max_val + 1e-8);

        assert!(
            rel_err < 0.20,
            "AWQ forward relative error {rel_err:.4} too large"
        );
    }

    #[test]
    fn test_awq_memory_savings() {
        let w = Tensor::randn(0f32, 1.0, (1024, 4096), &Device::Cpu).unwrap();
        let al = AwqLinear::from_float(&w, None, 128).unwrap();

        let awq_bytes = al.memory_bytes();
        let fp16_bytes = al.fp16_memory_bytes();

        assert!(awq_bytes < fp16_bytes);
        let ratio = awq_bytes as f64 / fp16_bytes as f64;
        assert!(
            ratio < 0.40,
            "AWQ/FP16 ratio {ratio:.2} should be < 0.40"
        );
    }

    #[test]
    fn test_awq_from_parts() {
        let packed_val: u32 = 0x76543210;
        let qweight = Tensor::from_vec(vec![packed_val; 8], (1, 8), &Device::Cpu).unwrap();
        let scales = Tensor::from_vec(vec![0.1f32; 8], (1, 8), &Device::Cpu).unwrap();
        let qzeros = Tensor::from_vec(vec![0u32; 1], (1, 1), &Device::Cpu).unwrap();

        let al = AwqLinear::from_parts(qweight, scales, qzeros, None, 8).unwrap();
        assert_eq!(al.in_features(), 8);
        assert_eq!(al.out_features(), 8);

        let x = Tensor::ones((1, 8), DType::F32, &Device::Cpu).unwrap();
        let y = al.forward(&x).unwrap();
        assert_eq!(y.dims(), &[1, 8]);
    }

    #[test]
    fn test_awq_with_bias() {
        let w = Tensor::randn(0f32, 0.1, (8, 16), &Device::Cpu).unwrap();
        let b = Tensor::ones(8, DType::F32, &Device::Cpu).unwrap();
        let al = AwqLinear::from_float(&w, Some(&b), 8).unwrap();

        let x = Tensor::zeros((2, 16), DType::F32, &Device::Cpu).unwrap();
        let y = al.forward(&x).unwrap();
        assert_eq!(y.dims(), &[2, 8]);

        let data: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        for v in &data {
            assert!(
                (v - 1.0).abs() < 0.1,
                "expected ~1.0 (bias), got {v}"
            );
        }
    }

    #[test]
    fn test_quantization_method_awq_parse() {
        assert_eq!(
            "awq".parse::<QuantizationMethod>().unwrap(),
            QuantizationMethod::Awq
        );
    }

    #[test]
    fn test_quantization_method_awq_display() {
        assert_eq!(QuantizationMethod::Awq.to_string(), "awq");
    }

    #[test]
    fn test_maybe_quantized_linear_awq() {
        let w = Tensor::randn(0f32, 1.0, (16, 128), &Device::Cpu).unwrap();
        let qmm = candle_core::quantized::QMatMul::Tensor(w);
        let mql = MaybeQuantizedLinear::from_qmatmul(
            qmm,
            QuantizationMethod::Awq,
            &Device::Cpu,
        )
        .unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 128), &Device::Cpu).unwrap();
        let y = mql.forward(&x).unwrap();
        assert_eq!(y.dims(), &[2, 16]);
    }

    #[test]
    fn test_kv_cache_memory_savings() {
        use crate::serving::kv_cache::KVCacheConfig;

        let f32_config = KVCacheConfig {
            block_size: 16,
            num_blocks: 100,
            num_kv_heads: 8,
            head_size: 128,
            num_layers: 32,
            enable_prefix_cache: false,
            dtype_bytes: 4, // F32
        };
        let f16_config = KVCacheConfig {
            dtype_bytes: 2, // F16
            ..f32_config.clone()
        };

        let f32_bytes = f32_config.total_memory_bytes();
        let f16_bytes = f16_config.total_memory_bytes();
        assert_eq!(f16_bytes * 2, f32_bytes, "F16 should be exactly half of F32");
    }
}

#[cfg(test)]
mod serving_dtype_tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_serving_dtype_fromstr() {
        // Valid parses
        assert_eq!("auto".parse::<ServingDType>().unwrap(), ServingDType::Auto);
        assert_eq!("".parse::<ServingDType>().unwrap(), ServingDType::Auto);
        assert_eq!("bf16".parse::<ServingDType>().unwrap(), ServingDType::BF16);
        assert_eq!("bfloat16".parse::<ServingDType>().unwrap(), ServingDType::BF16);
        assert_eq!("f16".parse::<ServingDType>().unwrap(), ServingDType::F16);
        assert_eq!("fp16".parse::<ServingDType>().unwrap(), ServingDType::F16);
        assert_eq!("half".parse::<ServingDType>().unwrap(), ServingDType::F16);
        assert_eq!("f32".parse::<ServingDType>().unwrap(), ServingDType::F32);
        assert_eq!("fp32".parse::<ServingDType>().unwrap(), ServingDType::F32);
        assert_eq!("float32".parse::<ServingDType>().unwrap(), ServingDType::F32);
        // Case-insensitive
        assert_eq!("BF16".parse::<ServingDType>().unwrap(), ServingDType::BF16);
        assert_eq!("AUTO".parse::<ServingDType>().unwrap(), ServingDType::Auto);
        // Invalid
        assert!("invalid".parse::<ServingDType>().is_err());
        assert!("int8".parse::<ServingDType>().is_err());
        assert!("fp8".parse::<ServingDType>().is_err());
    }

    #[test]
    fn test_serving_dtype_display() {
        assert_eq!(ServingDType::Auto.to_string(), "auto");
        assert_eq!(ServingDType::F32.to_string(), "f32");
        assert_eq!(ServingDType::F16.to_string(), "f16");
        assert_eq!(ServingDType::BF16.to_string(), "bf16");
    }

    #[test]
    fn test_serving_dtype_default() {
        assert_eq!(ServingDType::default(), ServingDType::Auto);
    }

    #[test]
    fn test_is_fp32_weight_embed_tokens() {
        assert!(is_fp32_weight("model.embed_tokens.weight"));
        assert!(is_fp32_weight("model.embed.weight"));
        // Negative: lm_head is a projection, not an embedding
        assert!(!is_fp32_weight("lm_head.weight"));
    }

    #[test]
    fn test_is_fp32_weight_rms_norm() {
        assert!(is_fp32_weight("model.norm.weight"));
        assert!(is_fp32_weight("model.layers.0.input_layernorm.weight"));
        assert!(is_fp32_weight("model.layers.0.post_attention_layernorm.weight"));
        assert!(is_fp32_weight("model.layers.0.self_attn.q_norm.weight"));
        assert!(is_fp32_weight("model.layers.0.self_attn.k_norm.weight"));
        assert!(is_fp32_weight("model.layers.31.input_layernorm.weight"));
    }

    #[test]
    fn test_is_fp32_weight_linear_proj() {
        assert!(!is_fp32_weight("model.layers.0.self_attn.q_proj.weight"));
        assert!(!is_fp32_weight("model.layers.0.self_attn.k_proj.weight"));
        assert!(!is_fp32_weight("model.layers.0.self_attn.v_proj.weight"));
        assert!(!is_fp32_weight("model.layers.0.self_attn.o_proj.weight"));
        assert!(!is_fp32_weight("model.layers.0.mlp.gate_proj.weight"));
        assert!(!is_fp32_weight("model.layers.0.mlp.up_proj.weight"));
        assert!(!is_fp32_weight("model.layers.0.mlp.down_proj.weight"));
    }

    #[test]
    fn test_resolve_serving_dtype_auto_cpu() {
        // On CPU, Auto should resolve to F32
        let result = resolve_serving_dtype(ServingDType::Auto, &Device::Cpu).unwrap();
        assert_eq!(result, candle_core::DType::F32);
    }

    #[test]
    fn test_resolve_serving_dtype_explicit_f16() {
        // Explicit F16 should always be honoured regardless of device
        let result = resolve_serving_dtype(ServingDType::F16, &Device::Cpu).unwrap();
        assert_eq!(result, candle_core::DType::F16);
    }

    #[test]
    fn test_resolve_serving_dtype_explicit_bf16_cpu() {
        // BF16 on CPU should be allowed (candle supports CPU BF16)
        let result = resolve_serving_dtype(ServingDType::BF16, &Device::Cpu).unwrap();
        assert_eq!(result, candle_core::DType::BF16);
    }

    #[test]
    fn test_resolve_serving_dtype_explicit_f32() {
        let result = resolve_serving_dtype(ServingDType::F32, &Device::Cpu).unwrap();
        assert_eq!(result, candle_core::DType::F32);
    }

    #[test]
    fn metal_serving_dtype_policy() {
        use candle_core::DType;
        assert_eq!(metal_serving_dtype(ServingDType::Auto).unwrap(), DType::F16);
        assert_eq!(metal_serving_dtype(ServingDType::F16).unwrap(), DType::F16);
        assert_eq!(metal_serving_dtype(ServingDType::F32).unwrap(), DType::F32);
        let msg = metal_serving_dtype(ServingDType::BF16).unwrap_err().to_string();
        assert!(msg.contains("--dtype bf16 is not supported on Metal"), "{msg}");
        assert!(msg.contains("F32/F16 only"), "{msg}");
        assert!(msg.contains("--dtype f16"), "{msg}");
        assert!(msg.contains("--dtype f32"), "{msg}");
    }

    #[test]
    fn check_kv_dtype_for_device_cpu_allows_bf16() {
        use candle_core::DType;
        for dt in [DType::BF16, DType::F16, DType::F32, DType::U8] {
            assert!(check_kv_dtype_for_device(dt, &Device::Cpu).is_ok(), "{dt:?}");
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_resolve_serving_dtype_auto_is_f16() {
        use candle_core::DType;
        let Some(metal) = crate::serving::testing::metal_test_device() else {
            return;
        };
        assert_eq!(resolve_serving_dtype(ServingDType::Auto, &metal).unwrap(), DType::F16);
        assert_eq!(resolve_serving_dtype(ServingDType::F16, &metal).unwrap(), DType::F16);
        assert_eq!(resolve_serving_dtype(ServingDType::F32, &metal).unwrap(), DType::F32);
        let err = resolve_serving_dtype(ServingDType::BF16, &metal).unwrap_err().to_string();
        assert!(err.contains("not supported on Metal"), "{err}");
        let kv_err = check_kv_dtype_for_device(DType::BF16, &metal).unwrap_err();
        assert!(kv_err.contains("--kv-cache-dtype bf16 is not supported on Metal"), "{kv_err}");
        assert!(check_kv_dtype_for_device(DType::F16, &metal).is_ok());
        assert!(check_kv_dtype_for_device(DType::F32, &metal).is_ok());
    }
}

#[cfg(test)]
mod kv_quant_spec_tests {
    use super::*;
    use crate::serving::gpu_memory::kv_block_bytes;
    use crate::serving::models::ModelConfig;

    fn cfg(layers: usize, kv_heads: usize, d: usize) -> ModelConfig {
        ModelConfig {
            hidden_size: kv_heads * d * 3,
            intermediate_size: 4 * kv_heads * d,
            num_heads: kv_heads * 3,
            num_kv_heads: kv_heads,
            num_layers: layers,
            head_size: d,
            vocab_size: 1000,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_dim: d,
            max_seq_len: 2048,
        }
    }

    fn spec(kv: KVCacheDType, c: &ModelConfig) -> KvCacheSpec {
        KvCacheSpec::new(kv, DType::F32, c, c.num_layers, 16).unwrap()
    }

    #[test]
    fn kv_quant_spec_bytes_none_matches_kv_block_bytes() {
        let c = cfg(32, 5, 64); // SmolLM2-360M shape
        for (kv, bytes) in [(KVCacheDType::F16, 2), (KVCacheDType::BF16, 2), (KVCacheDType::Auto, 4)] {
            let s = spec(kv, &c);
            assert_eq!(s.mode, KvQuantMode::None);
            assert_eq!(s.bytes_per_block(), kv_block_bytes(&c, bytes, 16), "{kv}");
        }
    }

    #[test]
    fn kv_quant_spec_ratio_int8() {
        for (d, min) in [(64, 1.85), (128, 1.9)] {
            let c = cfg(32, 5, d);
            let r = spec(KVCacheDType::F16, &c).bytes_per_block() as f64
                / spec(KVCacheDType::Int8, &c).bytes_per_block() as f64;
            assert!(r >= min, "D={d}: ratio {r}");
        }
        let c = cfg(1, 1, 64);
        assert_eq!(spec(KVCacheDType::Int8, &c).bytes_per_block(), 16 * 136);
    }

    #[test]
    fn kv_quant_spec_ratio_k8v4() {
        let c = cfg(32, 5, 64);
        let f16 = spec(KVCacheDType::F16, &c).bytes_per_block() as f64;
        let i8 = spec(KVCacheDType::Int8, &c).bytes_per_block() as f64;
        let k8v4 = spec(KVCacheDType::K8V4, &c).bytes_per_block() as f64;
        assert!(f16 / k8v4 >= 2.3, "ratio {}", f16 / k8v4);
        let r = k8v4 / i8;
        assert!((r - 108.0 / 136.0).abs() < 1e-9, "k8v4/int8 {r}");
        assert_eq!(spec(KVCacheDType::K8V4, &cfg(1, 1, 64)).bytes_per_block(), 16 * 108);
    }

    #[test]
    fn kv_quant_spec_planes_shapes() {
        let c = cfg(3, 2, 64);
        let i8 = spec(KVCacheDType::Int8, &c).planes();
        let got: Vec<_> = i8.iter().map(|p| (p.name, p.shape.clone(), p.dtype)).collect();
        assert_eq!(got, vec![
            ("k", vec![2, 4, 16, 16], DType::U8),
            ("v", vec![2, 64, 16], DType::U8),
            ("k_scale", vec![2, 16], DType::F32),
            ("v_scale", vec![2, 16], DType::F32),
        ]);
        let k8 = spec(KVCacheDType::K8V4, &c).planes();
        let got: Vec<_> = k8.iter().map(|p| (p.name, p.shape.clone(), p.dtype)).collect();
        assert_eq!(got, vec![
            ("k", vec![2, 4, 16, 16], DType::U8),
            ("v", vec![2, 16, 32], DType::U8),
            ("k_scale", vec![2, 16], DType::F32),
            ("v_scale", vec![2, 16, 2], DType::F32),
        ]);
        let f16 = spec(KVCacheDType::F16, &c).planes();
        assert_eq!(f16[0].shape, vec![2, 8, 16, 8]);
        assert_eq!(f16[1].shape, vec![2, 64, 16]);
        for kv in [KVCacheDType::F16, KVCacheDType::Int8, KVCacheDType::K8V4] {
            let s = spec(kv, &c);
            let blocks = 7;
            let per_layer: usize = s.planes().iter().map(|p| p.bytes()).sum();
            assert_eq!(per_layer * s.num_layers * blocks, s.bytes_per_block() * blocks);
        }
    }

    #[test]
    fn kv_quant_spec_rejects() {
        let c = cfg(2, 2, 64);
        let e = KvCacheSpec::new(KVCacheDType::Fp8E4M3, DType::F16, &c, 2, 16).unwrap_err();
        assert!(e.contains("sm_89") && e.contains("--kv int8"), "{e}");
        for d in [16, 320] {
            let e = KvCacheSpec::new(KVCacheDType::K8V4, DType::F16, &cfg(2, 2, d), 2, 16).unwrap_err();
            assert!(e.contains("head_size"), "{e}");
        }
        assert!(KvCacheSpec::new(KVCacheDType::Int8, DType::F16, &cfg(2, 2, 16), 2, 16).is_ok());
    }

    #[test]
    fn kv_quant_hash_tags() {
        let c = cfg(2, 2, 64);
        assert_eq!(spec(KVCacheDType::F16, &c).hash_tag(), 0);
        assert_eq!(spec(KVCacheDType::Auto, &c).hash_tag(), 0);
        let i = spec(KVCacheDType::Int8, &c).hash_tag();
        let k = spec(KVCacheDType::K8V4, &c).hash_tag();
        assert!(i != 0 && k != 0 && i != k);
        assert_eq!(i, 0x4b56_4938_0000_0001);
        assert_eq!(k, 0x4b56_4b34_0000_0001);
    }

    #[test]
    fn kv_quant_parse() {
        assert_eq!("int8".parse::<KVCacheDType>().unwrap(), KVCacheDType::Int8);
        assert_eq!("I8".parse::<KVCacheDType>().unwrap(), KVCacheDType::Int8);
        assert_eq!("k8v4".parse::<KVCacheDType>().unwrap(), KVCacheDType::K8V4);
        assert_eq!("fp8".parse::<KVCacheDType>().unwrap(), KVCacheDType::Fp8E4M3);
        for kv in [KVCacheDType::Auto, KVCacheDType::F16, KVCacheDType::BF16, KVCacheDType::Fp8E4M3,
                   KVCacheDType::Int8, KVCacheDType::K8V4] {
            assert_eq!(kv.to_string().parse::<KVCacheDType>().unwrap(), kv);
        }
        let e = "q4".parse::<KVCacheDType>().unwrap_err();
        assert!(e.contains("int8") && e.contains("k8v4"), "{e}");
        assert_eq!(KVCacheDType::Int8.quant_mode(), KvQuantMode::Int8);
        assert_eq!(KVCacheDType::K8V4.quant_mode(), KvQuantMode::K8V4);
        assert_eq!(KVCacheDType::BF16.quant_mode(), KvQuantMode::None);
        assert_eq!(KVCacheDType::Int8.resolve(DType::BF16), DType::U8);
    }

    #[test]
    fn kv_quant_allocate_cpu() {
        let c = cfg(2, 2, 64);
        let none = spec(KVCacheDType::Auto, &c).allocate(4, &Device::Cpu).unwrap();
        assert!(none.scales.is_none());
        assert_eq!(none.caches.len(), 2);
        assert_eq!(none.caches[0].0.dims(), &[4, 2, 16, 16, 4]);
        assert_eq!(none.caches[0].1.dims(), &[4, 2, 64, 16]);
        for kv in [KVCacheDType::Int8, KVCacheDType::K8V4] {
            let s = spec(kv, &c);
            let p = s.allocate(4, &Device::Cpu).unwrap();
            let planes = s.planes();
            let scales = p.scales.as_ref().expect("quantized mode has scales");
            assert_eq!(p.caches.len(), 2);
            assert_eq!(scales.len(), 2);
            for l in 0..2 {
                let ts = [&p.caches[l].0, &p.caches[l].1, &scales[l].0, &scales[l].1];
                for (t, ps) in ts.iter().zip(planes.iter()) {
                    assert_eq!(&t.dims()[1..], ps.shape.as_slice(), "{kv} {}", ps.name);
                    assert_eq!(t.dims()[0], 4);
                    assert_eq!(t.dtype(), ps.dtype);
                    let sum = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap()
                        .abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
                    assert_eq!(sum, 0.0);
                }
            }
        }
    }
}
