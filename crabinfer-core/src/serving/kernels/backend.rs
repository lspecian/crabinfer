//! Kernel backend abstraction for paged attention operations.
//!
//! The `KernelBackend` trait decouples paged attention operations from a specific
//! GPU API. Implementations exist for Metal (Apple Silicon), CUDA (NVIDIA GPUs),
//! and CPU (fallback for CI / testing).

use candle_core::{DType, Device, Result, Tensor};

use crate::serving::quantization::KvQuantMode;

/// `candle_nn::ops::rms_norm` with the norm weight cast to the activation
/// dtype when they differ. The loaders keep norm weights FP32 (DTYPE-04, the
/// CUDA kernels take an FP32 weight), but candle's CPU/Metal rms_norm needs
/// both operands in one dtype, so F16 activations on Metal failed with
/// "rmsnorm is not implemented for F16 F32" (20-04). The cast is a
/// `[hidden]` vector per call.
pub(crate) fn rms_norm_mixed(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    if weight.dtype() == x.dtype() {
        candle_nn::ops::rms_norm(x, weight, eps)
    } else {
        candle_nn::ops::rms_norm(x, &weight.to_dtype(x.dtype())?, eps)
    }
}

/// Abstract interface for the three core paged-attention kernel operations.
///
/// Every GPU backend (Metal, CUDA) and the CPU fallback implement this trait.
/// The `ForwardContext` carries a `&dyn KernelBackend` so attention layers
/// dispatch through the trait without compile-time feature flags.
pub trait KernelBackend: Send + Sync {
    /// Human-readable name for logging (e.g. "metal", "cuda", "cpu").
    fn name(&self) -> &'static str;

    /// Run paged attention over batched queries and a paged KV cache.
    ///
    /// Writes the result into `output` (pre-allocated).
    ///
    /// # Arguments
    /// - `output`:       `[num_seqs, num_heads, head_size]`
    /// - `query`:        `[num_seqs, num_heads, head_size]`
    /// - `key_cache`:    paged key cache (layout is backend-specific)
    /// - `value_cache`:  paged value cache
    /// - `block_tables`: `[num_seqs, max_blocks_per_seq]` i32
    /// - `context_lens`: `[num_seqs]` i32
    /// - `config`:       attention parameters
    fn paged_attention(
        &self,
        output: &Tensor,
        query: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        config: &PagedAttentionConfig,
    ) -> Result<()>;

    /// Write new K/V tokens into the paged KV cache.
    ///
    /// # Arguments
    /// - `key`:         `[num_tokens, num_kv_heads, head_size]`
    /// - `value`:       `[num_tokens, num_kv_heads, head_size]`
    /// - `key_cache`:   paged key cache (mutated in place)
    /// - `value_cache`: paged value cache (mutated in place)
    /// - `slot_mapping`: `[num_tokens]` i32 — physical slot index per token
    fn reshape_and_cache(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<()>;

    /// Copy KV cache blocks for prefix sharing / CoW.
    ///
    /// # Arguments
    /// - `key_cache`:       paged key cache (mutated in place)
    /// - `value_cache`:     paged value cache (mutated in place)
    /// - `block_mapping`:   flat i32 tensor of `[src, dst]` pairs
    /// - `numel_per_block`: number of elements in each block
    fn copy_blocks(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_mapping: &Tensor,
        numel_per_block: usize,
    ) -> Result<()>;

    /// Allocate KV cache tensors for all layers.
    ///
    /// Returns `(key_caches, value_caches)` — one pair per layer.
    ///
    /// K cache layout: `[num_blocks, num_kv_heads, head_size/x, block_size, x]`
    /// V cache layout: `[num_blocks, num_kv_heads, head_size, block_size]`
    fn allocate_kv_caches(
        &self,
        num_layers: usize,
        num_blocks: usize,
        num_kv_heads: usize,
        head_size: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<(Vec<Tensor>, Vec<Tensor>)>;

    // ─── Fused kernels (optional, with default fallbacks) ────────────────

    /// FP8 E4M3 dequantize + GEMM.
    ///
    /// Default: dequantize FP8 weights to the input dtype, then perform standard matmul.
    /// On Hopper GPUs (H100/H200), the CUDA backend can override this with
    /// `cublasLtMatmul` using native `CUDA_R_8F_E4M3` input types.
    ///
    /// # Arguments
    /// - `input`: `[M, K]` activations in FP16/FP32
    /// - `weight_fp8`: `[N, K]` weights stored as U8 (FP8 E4M3 bit patterns)
    /// - `scale`: `[1]` or `[N]` per-tensor or per-channel scale factors
    /// - `bias`: optional `[N]` bias
    /// - `per_channel`: whether scale is per-channel
    ///
    /// # Returns
    /// `[M, N]` output tensor in input dtype
    fn fp8_gemm(
        &self,
        _input: &Tensor,
        _weight_fp8: &Tensor,
        _scale: &Tensor,
        _bias: Option<&Tensor>,
        _per_channel: bool,
    ) -> Result<Tensor> {
        candle_core::bail!("fp8_gemm not supported on {} backend", self.name())
    }

    /// Fused INT4 dequant + GEMM (Marlin-style).
    ///
    /// Performs a fused dequantization and matrix multiplication for GPTQ/AWQ INT4
    /// weights that have been pre-reformatted into Marlin tile layout. Eliminates
    /// the intermediate FP16 weight materialization in global memory.
    ///
    /// # Arguments
    /// - `input`: `[M, K]` FP16 activations
    /// - `qweight_marlin`: `[K/16, N/64, 128]` u32 Marlin tile layout
    /// - `scales`: `[K/group_size, N]` FP16 per-group scale factors
    /// - `qzeros`: `[K/group_size, N/8]` u32 packed INT4 zero points
    /// - `group_size`: number of input features sharing the same scale/zero
    ///
    /// # Returns
    /// `[M, N]` FP16 output tensor
    fn marlin_gemm(
        &self,
        _input: &Tensor,
        _qweight_marlin: &Tensor,
        _scales: &Tensor,
        _qzeros: &Tensor,
        _group_size: usize,
    ) -> Result<Tensor> {
        candle_core::bail!("marlin_gemm not supported on {} backend", self.name())
    }

    /// Expert-indexed W4A16 GEMM for batched MoE (12-07, `IndexedW4A16`).
    ///
    /// Output row `r` is `row_w[r] * (input[r / in_div] @ dequant(W_e)^T)` with
    /// `e = expert_of_row[r]`, for every expert's GPTQ weights stacked in the
    /// Marlin tile layout. No host reads: every argument stays on the device.
    ///
    /// - `input`: `[R / in_div, K]` f32/f16/bf16 activations
    /// - `qweight_marlin`: `[E, K/16, N/64, 128]` u32
    /// - `scales`: `[E, K/group_size, N]` f16
    /// - `qzeros`: `[E, K/group_size, N/8]` u32 (true zeros)
    /// - `expert_of_row`: `[R]` u32
    /// - `row_w`: optional `[R]` f32 per-row multiplier (routing weights)
    /// - `in_div`: input row divisor (`top_k` for gate/up, 1 for down)
    ///
    /// Returns `[R, N]` in `input`'s dtype.
    #[allow(clippy::too_many_arguments)]
    fn moe_w4a16_indexed(
        &self,
        _input: &Tensor,
        _qweight_marlin: &Tensor,
        _scales: &Tensor,
        _qzeros: &Tensor,
        _expert_of_row: &Tensor,
        _row_w: Option<&Tensor>,
        _in_div: usize,
        _group_size: usize,
    ) -> Result<Tensor> {
        candle_core::bail!("moe_w4a16_indexed not supported on {} backend", self.name())
    }

    /// Token embedding lookup: `table[ids]` along dim 0.
    ///
    /// - `table`: `[vocab_size, hidden_size]`
    /// - `ids`: `[num_tokens]` token ids
    ///
    /// Returns `[num_tokens, hidden_size]`. The CUDA backend overrides this
    /// with a gather kernel: candle's `index_select` uploads the ids layout
    /// from host memory on every call, which cannot be captured in a CUDA
    /// graph.
    fn embedding(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor> {
        table.index_select(ids, 0)
    }

    /// Row-broadcast bias add: `x[t, :] + bias[:]`.
    ///
    /// - `x`: `[num_tokens, n]`
    /// - `bias`: `[n]`, same dtype as `x`
    ///
    /// The CUDA backend overrides this with a flat kernel: candle's
    /// `broadcast_add` uploads the broadcast layout from host memory when
    /// `num_tokens > 1`, which cannot be recorded in a CUDA graph.
    fn bias_add(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        x.broadcast_add(bias)
    }

    /// Fused SiLU activation + element-wise multiply.
    ///
    /// Computes `output = silu(gate) * up` in a single kernel pass,
    /// eliminating 2 intermediate tensor allocations.
    ///
    /// # Arguments
    /// - `gate`: `[total_tokens, intermediate_size]` — output of gate projection
    /// - `up`: `[total_tokens, intermediate_size]` — output of up projection
    ///
    /// # Returns
    /// `[total_tokens, intermediate_size]`
    fn fused_silu_mul(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        // Default: unfused path using candle ops
        let silu_gate = candle_nn::ops::silu(gate)?;
        silu_gate.mul(up)
    }

    /// Fused RMS Layer Normalization.
    ///
    /// Computes `output[i] = (x[i] / rms) * weight[i]` where `rms = sqrt(mean(x^2) + eps)`
    /// in a single kernel pass, avoiding intermediate tensor allocations.
    ///
    /// # Arguments
    /// - `x`: `[num_rows, hidden_size]` — input tensor
    /// - `weight`: `[hidden_size]` — normalization scale weights
    /// - `eps`: small constant for numerical stability
    ///
    /// # Returns
    /// `[num_rows, hidden_size]`
    fn fused_rmsnorm(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        // Default: use candle_nn's rms_norm
        rms_norm_mixed(x, weight, eps)
    }

    /// Fused residual add + RMSNorm.
    ///
    /// Computes `x = x + residual` then `output = rmsnorm(x, weight, eps)` in a single
    /// kernel pass, eliminating one intermediate tensor write. Also returns the updated
    /// `x` (with residual added) for use as the next layer's residual.
    ///
    /// # Arguments
    /// - `x`: `[num_rows, hidden_size]` — input tensor (consumed, modified in-place on CUDA)
    /// - `residual`: `[num_rows, hidden_size]` — residual to add
    /// - `weight`: `[hidden_size]` — normalization scale weights
    /// - `eps`: small constant for numerical stability
    ///
    /// # Returns
    /// `(normed, x_with_residual)` — the normalized output and x+residual
    fn fused_add_rmsnorm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor)> {
        // Default unfused path: add then normalize
        let x_plus_res = (x + residual)?;
        let normed = rms_norm_mixed(&x_plus_res, weight, eps)?;
        Ok((normed, x_plus_res))
    }

    /// Fused RMSNorm + linear projection.
    ///
    /// Computes `output = rmsnorm(x, norm_weight, eps) @ linear_weight^T` in a single
    /// kernel pass, eliminating the intermediate normalized tensor in global memory.
    ///
    /// # Arguments
    /// - `x`: `[num_rows, hidden_size]` input
    /// - `norm_weight`: `[hidden_size]` RMSNorm scale
    /// - `eps`: normalization epsilon
    /// - `linear_weight`: `[out_features, hidden_size]` projection weight
    ///
    /// # Returns
    /// `[num_rows, out_features]`
    fn fused_layernorm_linear(
        &self,
        x: &Tensor,
        norm_weight: &Tensor,
        eps: f32,
        linear_weight: &Tensor,
    ) -> Result<Tensor> {
        // Default: unfused path
        let normed = rms_norm_mixed(x, norm_weight, eps)?;
        normed.matmul(&linear_weight.t()?)
    }

    /// Fused RoPE (Rotary Positional Embedding) applied in-place.
    ///
    /// Applies rotary embeddings directly to `[total_tokens, num_heads, head_size]`
    /// tensors without the transpose/unsqueeze/contiguous overhead of the unfused path.
    /// Only the first `rope_dim` features of each head are rotated (partial rotary);
    /// the rest pass through unchanged.
    ///
    /// # Arguments
    /// - `x`: `[total_tokens, num_heads, head_size]` — Q or K tensor (modified in-place)
    /// - `positions`: `[total_tokens]` u32 — position index per token
    /// - `cos`: `[max_seq_len, rope_dim/2]` f32 — precomputed cosine table
    /// - `sin`: `[max_seq_len, rope_dim/2]` f32 — precomputed sine table
    /// - `rope_dim`: rotary embedding dimension (typically == head_size)
    /// - `style`: how features are paired for rotation (see [`RopeStyle`])
    ///
    /// # Returns
    /// `[total_tokens, num_heads, head_size]` (may be the same allocation or a new tensor)
    #[allow(clippy::too_many_arguments)]
    fn fused_rope(
        &self,
        x: &Tensor,
        positions: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        _num_heads: usize,
        head_size: usize,
        rope_dim: usize,
        style: RopeStyle,
    ) -> Result<Tensor> {
        rope_reference(x, positions, cos, sin, head_size, rope_dim, style)
    }

    /// Gather each sequence's full cached context into contiguous tensors.
    ///
    /// Returns `(K, V)`, each `[sum(ctx_lens), num_kv_heads, head_size]` in
    /// `out_dtype` (float), sequences concatenated in order. Token `t` of
    /// sequence `s` is read from slot `block_table[s][t / block_size] *
    /// block_size + t % block_size` (float caches, layouts as in
    /// [`KernelBackend::allocate_kv_caches`]).
    ///
    /// - `block_table`: the `ForwardContext` block table `[num_seqs, max_blocks]` i32
    /// - `ctx_lens`: host context length per sequence (tokens `[0, ctx_len)`)
    #[allow(clippy::too_many_arguments)]
    fn gather_kv(
        &self,
        _key_cache: &Tensor,
        _value_cache: &Tensor,
        _block_table: &Tensor,
        _ctx_lens: &[usize],
        _num_kv_heads: usize,
        _head_size: usize,
        _block_size: usize,
        _out_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        candle_core::bail!("gather_kv not supported on {} backend", self.name())
    }

    // ─── Quantized KV cache (13-04) ──────────────────────────────────────

    /// Whether `reshape_and_cache_quant` / `paged_attention_quant` /
    /// `gather_kv_quant` are implemented for `mode`.
    fn supports_kv_quant(&self, _mode: KvQuantMode) -> bool {
        false
    }

    /// Quantize-on-write: like [`KernelBackend::reshape_and_cache`] but into
    /// U8 caches plus per-(token, head) f32 scale planes (layouts in
    /// `KvCacheSpec::planes`). `slot_mapping[t] < 0` marks padding (skipped).
    #[allow(clippy::too_many_arguments)]
    fn reshape_and_cache_quant(
        &self,
        _key: &Tensor,
        _value: &Tensor,
        _key_cache: &Tensor,
        _value_cache: &Tensor,
        q: &KvQuantLayer,
        _slot_mapping: &Tensor,
    ) -> Result<()> {
        candle_core::bail!("reshape_and_cache_quant ({}) not supported on {} backend", q.mode, self.name())
    }

    /// Decode attention over quantized pages; dequantization happens inside
    /// the kernel. Query and output stay in the activation dtype.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_quant(
        &self,
        _output: &Tensor,
        _query: &Tensor,
        _key_cache: &Tensor,
        _value_cache: &Tensor,
        q: &KvQuantLayer,
        _block_tables: &Tensor,
        _context_lens: &Tensor,
        _config: &PagedAttentionConfig,
    ) -> Result<()> {
        candle_core::bail!("paged_attention_quant ({}) not supported on {} backend", q.mode, self.name())
    }

    /// Dequantizing [`KernelBackend::gather_kv`]: returns float `(K, V)`
    /// `[sum(ctx_lens), num_kv_heads, head_size]` in `out_dtype`.
    #[allow(clippy::too_many_arguments)]
    fn gather_kv_quant(
        &self,
        _key_cache: &Tensor,
        _value_cache: &Tensor,
        q: &KvQuantLayer,
        _block_table: &Tensor,
        _ctx_lens: &[usize],
        _num_kv_heads: usize,
        _head_size: usize,
        _block_size: usize,
        _out_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        candle_core::bail!("gather_kv_quant ({}) not supported on {} backend", q.mode, self.name())
    }

    /// [`KernelBackend::copy_blocks`] for a quantized layer: copies the U8
    /// K/V data planes and both F32 scale planes of each `[src, dst]` pair in
    /// `block_mapping` (flat i32). Elements per block are derived per plane.
    fn copy_blocks_quant(
        &self,
        _key_cache: &Tensor,
        _value_cache: &Tensor,
        q: &KvQuantLayer,
        _block_mapping: &Tensor,
    ) -> Result<()> {
        candle_core::bail!("copy_blocks_quant ({}) not supported on {} backend", q.mode, self.name())
    }
}

/// Scale planes and mode of one layer's quantized KV cache.
///
/// Int8: `k_scale` / `v_scale` are F32 `[num_blocks, num_kv_heads, block_size]`.
///
/// `k_smooth` (13-06b) is the optional static per-channel K smoothing plane,
/// F32 `[num_kv_heads, head_size]`, every entry >= 1: K channel `d` of head
/// `h` is quantized as `k[d] / k_smooth[h, d]` and every read multiplies it
/// back (see `kv_quant_ref`). `None` keeps the plain per-(token, head)
/// scheme bit for bit. It applies to every mode whose K is int8 per token
/// (Int8 and K8V4); V is never smoothed.
#[derive(Clone, Copy)]
pub struct KvQuantLayer<'a> {
    pub mode: KvQuantMode,
    pub k_scale: &'a Tensor,
    pub v_scale: &'a Tensor,
    pub k_smooth: Option<&'a Tensor>,
}

impl<'a> KvQuantLayer<'a> {
    /// A layer without K smoothing.
    pub fn new(mode: KvQuantMode, k_scale: &'a Tensor, v_scale: &'a Tensor) -> Self {
        Self { mode, k_scale, v_scale, k_smooth: None }
    }

    /// Validate `k_smooth` against the cache geometry `(H, D)` and return it
    /// as a host-independent reference (`None` when smoothing is off).
    pub fn check_k_smooth(&self, op: &str, h: usize, d: usize) -> Result<Option<&'a Tensor>> {
        let Some(s) = self.k_smooth else { return Ok(None) };
        if s.dtype() != candle_core::DType::F32 || s.dims() != [h, d] || !s.is_contiguous() {
            candle_core::bail!(
                "{op}: k_smooth must be a contiguous F32 [{h}, {d}] plane, got {:?} {:?}",
                s.dtype(),
                s.dims()
            );
        }
        if !s.device().same_device(self.k_scale.device()) {
            candle_core::bail!("{op}: k_smooth is on a different device than the scale planes");
        }
        Ok(Some(s))
    }
}

/// Feature pairing used by rotary position embeddings.
///
/// The two conventions rotate different pairs of features, so a checkpoint
/// only works with the style its q/k projections were trained (or permuted) for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeStyle {
    /// GPT-NeoX / HF `rotate_half`: rotates `(x[i], x[i + rope_dim/2])`.
    /// Used by HF safetensors Llama, Mistral, Qwen2/3, Phi-3, and by llama.cpp
    /// GGUF architectures with `LLAMA_ROPE_TYPE_NEOX` (qwen2, qwen3, phi3, ...).
    #[default]
    Neox,
    /// GPT-J / Meta original: rotates adjacent pairs `(x[2i], x[2i+1])`.
    /// Used by GGUF `llama` (llama.cpp permutes q/k at conversion) and by
    /// DeepSeek-V2/V3 MLA rope heads.
    Interleaved,
}

impl RopeStyle {
    /// RoPE style for a GGUF `general.architecture`, following llama.cpp's
    /// `llama_model_rope_type` (NEOX vs NORM).
    pub fn for_gguf_arch(arch: &str) -> Self {
        let a = arch.to_ascii_lowercase();
        const NEOX: &[&str] = &[
            "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "phi2", "phi3", "phimoe",
            "gemma", "gemma2", "gemma3", "starcoder2", "stablelm", "gptneox", "falcon",
            "olmo2", "olmoe", "openelm", "bert", "nomic-bert", "exaone", "minicpm3",
            "codeshell", "orion", "plamo", "nemotron", "bitnet",
        ];
        if NEOX.contains(&a.as_str()) {
            Self::Neox
        } else {
            Self::Interleaved
        }
    }
}

/// Unfused RoPE using candle's `rope` (NeoX) / `rope_i` (interleaved).
///
/// Reference implementation shared by CPU/Metal and the CUDA kernel tests.
pub fn rope_reference(
    x: &Tensor,
    positions: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    head_size: usize,
    rope_dim: usize,
    style: RopeStyle,
) -> Result<Tensor> {
    let dtype = x.dtype();
    let cos_g = cos.index_select(positions, 0)?.to_dtype(dtype)?;
    let sin_g = sin.index_select(positions, 0)?.to_dtype(dtype)?;
    let partial = rope_dim < head_size;
    let rot = if partial { x.narrow(2, 0, rope_dim)? } else { x.clone() };
    let rot = rot.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
    let rot = match style {
        RopeStyle::Neox => candle_nn::rotary_emb::rope(&rot, &cos_g, &sin_g)?,
        RopeStyle::Interleaved => candle_nn::rotary_emb::rope_i(&rot, &cos_g, &sin_g)?,
    };
    let rot = rot.squeeze(0)?.transpose(0, 1)?;
    if partial {
        let pass = x.narrow(2, rope_dim, head_size - rope_dim)?;
        Tensor::cat(&[&rot, &pass], 2)?.contiguous()
    } else {
        rot.contiguous()
    }
}

/// Configuration for a paged attention dispatch.
#[derive(Debug, Clone)]
pub struct PagedAttentionConfig {
    pub head_size: usize,
    pub num_kv_heads: usize,
    pub scale: f32,
    pub max_context_len: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::kernels::cpu_backend::CpuBackend;

    // KERN-01 + KERN-02: Fused LayerNorm+linear

    #[test]
    fn test_fused_layernorm_linear_produces_correct_shape() {
        // backend.fused_layernorm_linear(x, norm_weight, eps, linear_weight) returns [batch, out_features]
        let b = CpuBackend::new();
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (4, 64), dev).unwrap();
        let norm_weight = Tensor::ones(64, DType::F32, dev).unwrap();
        // linear_weight: [out_features, hidden_size] = [128, 64]
        let linear_weight = Tensor::randn(0f32, 1.0, (128, 64), dev).unwrap();
        let result = b
            .fused_layernorm_linear(&x, &norm_weight, 1e-5, &linear_weight)
            .unwrap();
        assert_eq!(result.dims(), &[4, 128]);
    }

    #[test]
    fn test_fused_layernorm_linear_matches_unfused() {
        // Fused result matches sequential rmsnorm then matmul within tolerance
        let b = CpuBackend::new();
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (8, 64), dev).unwrap();
        let norm_weight = Tensor::randn(0f32, 1.0, 64, dev).unwrap();
        let linear_weight = Tensor::randn(0f32, 1.0, (128, 64), dev).unwrap();
        let eps = 1e-5f32;

        // Fused path (via default impl)
        let fused = b
            .fused_layernorm_linear(&x, &norm_weight, eps, &linear_weight)
            .unwrap();

        // Manual unfused reference
        let normed = candle_nn::ops::rms_norm(&x, &norm_weight, eps).unwrap();
        let unfused = normed.matmul(&linear_weight.t().unwrap()).unwrap();

        let diff = (&fused - &unfused).unwrap().abs().unwrap();
        let max_diff: f32 = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(
            max_diff < 1e-3,
            "fused vs unfused max_diff={max_diff}"
        );
    }

    #[test]
    fn test_fused_layernorm_linear_default_fallback() {
        // Default trait impl (used by CpuBackend) produces valid output
        let b = CpuBackend::new();
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (4, 32), dev).unwrap();
        let norm_weight = Tensor::ones(32, DType::F32, dev).unwrap();
        let linear_weight = Tensor::randn(0f32, 1.0, (16, 32), dev).unwrap();

        let result = b
            .fused_layernorm_linear(&x, &norm_weight, 1e-5, &linear_weight)
            .unwrap();

        // Output should be finite and have correct shape
        assert_eq!(result.dims(), &[4, 16]);
        let data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        for (i, v) in data.iter().enumerate() {
            assert!(v.is_finite(), "non-finite at index {i}: {v}");
        }
    }

    // RoPE styles

    #[test]
    fn test_rope_style_for_gguf_arch() {
        assert_eq!(RopeStyle::for_gguf_arch("llama"), RopeStyle::Interleaved);
        assert_eq!(RopeStyle::for_gguf_arch("deepseek2"), RopeStyle::Interleaved);
        for a in ["qwen2", "Qwen2", "qwen3", "qwen2moe", "qwen3moe", "phi3", "gemma2", "olmoe"] {
            assert_eq!(RopeStyle::for_gguf_arch(a), RopeStyle::Neox, "{a}");
        }
    }

    /// Hand-computed rotation by 90 degrees (cos=0, sin=1) pins down which
    /// features each style pairs: NeoX (i, i+d/2), interleaved (2i, 2i+1).
    #[test]
    fn test_rope_reference_pairing() {
        let dev = &Device::Cpu;
        let x = Tensor::new(&[[[1f32, 2., 3., 4.]]], dev).unwrap(); // [1 token, 1 head, 4]
        let pos = Tensor::new(&[0u32], dev).unwrap();
        let cos = Tensor::zeros((1, 2), DType::F32, dev).unwrap();
        let sin = Tensor::ones((1, 2), DType::F32, dev).unwrap();
        let run = |style| -> Vec<f32> {
            rope_reference(&x, &pos, &cos, &sin, 4, 4, style).unwrap().flatten_all().unwrap().to_vec1().unwrap()
        };
        // NeoX: (x0,x2) -> (-x2, x0), (x1,x3) -> (-x3, x1)
        assert_eq!(run(RopeStyle::Neox), vec![-3., -4., 1., 2.]);
        // Interleaved: (x0,x1) -> (-x1, x0), (x2,x3) -> (-x3, x2)
        assert_eq!(run(RopeStyle::Interleaved), vec![-2., 1., -4., 3.]);
    }

    #[test]
    fn test_rope_reference_partial_rotary_passthrough() {
        let dev = &Device::Cpu;
        let x = Tensor::new(&[[[1f32, 2., 3., 4., 5., 6.]]], dev).unwrap();
        let pos = Tensor::new(&[0u32], dev).unwrap();
        let cos = Tensor::zeros((1, 2), DType::F32, dev).unwrap();
        let sin = Tensor::ones((1, 2), DType::F32, dev).unwrap();
        let out: Vec<f32> = rope_reference(&x, &pos, &cos, &sin, 6, 4, RopeStyle::Neox)
            .unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(out, vec![-3., -4., 1., 2., 5., 6.]);
    }
}
