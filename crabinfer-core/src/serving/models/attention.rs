//! Paged attention layer shared across all model architectures.
//!
//! Handles both prefill (standard SDPA) and decode (paged attention kernel).
//! During both modes, new K/V tokens are written to the paged cache via
//! `reshape_and_cache` so subsequent decode steps can read them.
//!
//! Dispatch is through the `KernelBackend` trait (Metal, CUDA, or CPU)
//! carried on `ForwardContext::backend`.

use candle_core::{DType, Device, Result, Tensor};

use super::ForwardContext;
use crate::serving::kernels::backend::{KvQuantLayer, PagedAttentionConfig, RopeStyle};

/// Maximum query rows per SDPA score tile: peak score memory per sequence is
/// `[num_heads, SDPA_QUERY_TILE, ctx_len]` instead of `[num_heads, q_len, ctx_len]`.
pub(crate) const SDPA_QUERY_TILE: usize = 256;

/// Byte cap for one `[num_heads, tile, ctx_len]` F32 score tile. Long contexts
/// shrink the tile height toward [`SDPA_MIN_QUERY_TILE`] so the transient
/// scores (matmul, scale, mask, softmax copies) stay bounded. Under
/// `--expert-offload` the expert cache fills VRAM to the floor, and fixed
/// 256-row tiles at a 4K context (~0.5 GiB of score copies for 32 heads)
/// OOMed a 2K-4K prompt on a 6 GB GPU (14-09).
pub(crate) const SDPA_TILE_SCORE_BYTES: usize = 32 * 1024 * 1024;

/// Smallest tile height [`sdpa_tile_rows`] returns (above cuBLAS's M <= 16 kernel switch).
pub(crate) const SDPA_MIN_QUERY_TILE: usize = 32;

/// Query rows per SDPA tile for `num_heads` heads over `kv_len` keys:
/// [`SDPA_QUERY_TILE`] while a tile's F32 scores fit [`SDPA_TILE_SCORE_BYTES`],
/// else fewer rows, never below [`SDPA_MIN_QUERY_TILE`]. Per-row results do
/// not depend on the tile height for tiles of more than 16 rows.
pub fn sdpa_tile_rows(num_heads: usize, kv_len: usize) -> usize {
    let per_row = num_heads.max(1) * kv_len.max(1) * 4;
    (SDPA_TILE_SCORE_BYTES / per_row).clamp(SDPA_MIN_QUERY_TILE, SDPA_QUERY_TILE)
}

/// Peak transient bytes of one SDPA prefill call over `kv_len` keys: the
/// gathered and transposed K/V (`num_kv_heads`), the K/V repeated to
/// `num_heads` heads (all F32) and four score-tile copies (QK^T, scale,
/// mask, softmax) at [`sdpa_tile_rows`] height.
pub fn sdpa_prefill_peak_bytes(num_heads: usize, num_kv_heads: usize, head_dim: usize, kv_len: usize) -> usize {
    let kv = 2 * kv_len * (2 * num_kv_heads + num_heads) * head_dim * 4;
    let tile = sdpa_tile_rows(num_heads, kv_len);
    kv + 4 * num_heads * tile * kv_len * 4
}

/// Number of `flash_attn_varlen` prefill calls (fresh and context-aware).
pub static FA2_VARLEN_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Quantized-KV layer calls with more than one query row over cached
/// context: decode batches of several rows (including speculative verify,
/// whose k+1 rows per sequence are expanded into decode rows) through
/// `paged_attention_quant`, and context prefill (chunked prefill, prefix-hit
/// suffix, mixed batches) through `gather_kv_quant`. Test/diagnostic counter.
pub static KV_QUANT_MULTI_ROW_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Calls of the per-sequence candle fallback in `gather_context` (a
    /// backend without a native `gather_kv`) on this thread. Thread-local so
    /// tests using mock backends on other test threads cannot disturb the
    /// count; forward-level tests run the model on the test thread.
    pub(crate) static GATHER_FALLBACK_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// ─── PagedAttentionLayer ──────────────────────────────────────────────────

/// Shared attention layer that dispatches to paged attention for decode
/// and standard SDPA for prefill.
///
/// Each transformer layer creates one of these. The RoPE cos/sin tables
/// can be shared across layers by cloning (Tensor clone is O(1) via Arc).
#[derive(Clone)]
pub struct PagedAttentionLayer {
    pub(crate) num_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_size: usize,
    scale: f32,
    /// Precomputed RoPE cosines `[max_seq_len, rope_dim/2]`.
    pub(crate) cos: Tensor,
    /// Precomputed RoPE sines `[max_seq_len, rope_dim/2]`.
    pub(crate) sin: Tensor,
    /// Feature pairing the checkpoint's q/k projections expect.
    pub(crate) rope_style: RopeStyle,
}

impl PagedAttentionLayer {
    /// Create a new layer, precomputing RoPE tables.
    pub fn new(
        num_heads: usize,
        num_kv_heads: usize,
        head_size: usize,
        rope_theta: f32,
        rope_dim: usize,
        max_seq_len: usize,
        rope_style: RopeStyle,
        device: &Device,
    ) -> Result<Self> {
        let (cos, sin) = precompute_rope(rope_dim, rope_theta, max_seq_len, device)?;
        Ok(Self::with_rope(num_heads, num_kv_heads, head_size, cos, sin, rope_style))
    }

    /// Create a new layer with pre-computed RoPE tables (avoids recomputation).
    pub fn with_rope(
        num_heads: usize,
        num_kv_heads: usize,
        head_size: usize,
        cos: Tensor,
        sin: Tensor,
        rope_style: RopeStyle,
    ) -> Self {
        let scale = 1.0 / (head_size as f32).sqrt();
        Self {
            num_heads,
            num_kv_heads,
            head_size,
            scale,
            cos,
            sin,
            rope_style,
        }
    }

    /// Apply attention with paged KV cache.
    ///
    /// Steps:
    /// 1. Reshape Q/K/V to `[total_tokens, num_heads, head_size]`
    /// 2. Apply RoPE to Q and K using position tensor
    /// 3. Write K, V to paged cache via backend's `reshape_and_cache`
    /// 4. Compute attention:
    ///    - Decode (all seqs have 1 token): backend's paged attention kernel
    ///    - Prefill: standard SDPA per sequence
    ///
    /// # Arguments
    /// - `query`: `[total_tokens, num_heads * head_size]`
    /// - `key`: `[total_tokens, num_kv_heads * head_size]`
    /// - `value`: `[total_tokens, num_kv_heads * head_size]`
    /// - `ctx`: forward context with paged attention state
    /// - `layer_idx`: which layer's KV cache to use
    ///
    /// # Returns
    /// `[total_tokens, num_heads * head_size]`
    pub fn forward(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        ctx: &ForwardContext,
        layer_idx: usize,
    ) -> Result<Tensor> {
        self.forward_impl(query, key, value, ctx, layer_idx, true)
    }

    /// [`Self::forward`] with FlashAttention-2 optionally disabled (tests
    /// compare the FA2 and tiled-SDPA prefill paths on the same inputs).
    pub(crate) fn forward_impl(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        ctx: &ForwardContext,
        layer_idx: usize,
        allow_fa2: bool,
    ) -> Result<Tensor> {
        let total_tokens = query.dims()[0];

        // Reshape to [total_tokens, num_heads, head_size]
        let q = query.reshape((total_tokens, self.num_heads, self.head_size))?;
        let k = key.reshape((total_tokens, self.num_kv_heads, self.head_size))?;
        let v = value.reshape((total_tokens, self.num_kv_heads, self.head_size))?;

        // Apply RoPE using fused kernel (CUDA) or unfused path (CPU/Metal)
        let q = ctx.backend.fused_rope(
            &q, ctx.positions, &self.cos, &self.sin,
            self.num_heads, self.head_size, self.cos.dims()[1] * 2, self.rope_style,
        )?;
        let k = ctx.backend.fused_rope(
            &k, ctx.positions, &self.cos, &self.sin,
            self.num_kv_heads, self.head_size, self.cos.dims()[1] * 2, self.rope_style,
        )?;
        self.attend_roped(&q, &k, &v, ctx, layer_idx, allow_fa2)
    }

    /// [`Self::forward`] for Q/K that the caller already rotated (Qwen4 applies
    /// its own partial / M-RoPE): `q` `[T, num_heads, head_size]`, `k`/`v`
    /// `[T, num_kv_heads, head_size]`. Writes K/V to the paged cache and
    /// attends exactly as `forward` does after its RoPE step.
    pub(crate) fn forward_roped(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        ctx: &ForwardContext,
        layer_idx: usize,
    ) -> Result<Tensor> {
        self.attend_roped(q, k, v, ctx, layer_idx, true)
    }

    /// Cache write + attention after RoPE (shared by `forward_impl` and
    /// `forward_roped`).
    fn attend_roped(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        ctx: &ForwardContext,
        layer_idx: usize,
        allow_fa2: bool,
    ) -> Result<Tensor> {
        let (q, k, v) = (q.clone(), k.clone(), v.clone());
        // K smoothing warmup calibration (13-06b): only during the startup
        // calibration prefill on this thread; never during serving or capture.
        if crate::serving::kv_smooth::calibrating() {
            crate::serving::kv_smooth::record_k(layer_idx, &k)?;
        }

        // Write K, V to paged cache via backend.
        //
        // The KV cache dtype can differ from the activation dtype: GGUF models
        // compute in F32 (candle's quantized CUDA matmul requires F32 input)
        // while the cache follows the serving dtype (BF16/F16 on Ampere+), and
        // `--kv-cache-dtype` can override it explicitly. The cache kernels are
        // typed on a single scalar type, so cast K/V (and Q for decode) to the
        // cache dtype at this boundary and cast the attention output back.
        let (key_cache, value_cache) = &ctx.kv_caches[layer_idx];
        // Quantized KV (13-06): quantize-on-write, fused-dequant decode and
        // dequantizing context gather. K/V/Q stay in the activation dtype;
        // nothing is ever cast to the U8 cache dtype.
        if let Some(view) = ctx.kv_quant.as_ref() {
            let (k_scale, v_scale) = view.scales.get(layer_idx).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "kv_quant: no scale planes for layer {layer_idx} ({} layers)",
                    view.scales.len()
                ))
            })?;
            let kq = KvQuantLayer { mode: view.mode, k_scale, v_scale, k_smooth: view.k_smooth_for(layer_idx) };
            return self.forward_quant(&q, &k, &v, key_cache, value_cache, &kq, ctx, allow_fa2);
        }
        if key_cache.dtype() == DType::U8 {
            candle_core::bail!(
                "layer {layer_idx}: quantized (U8) KV cache but ForwardContext.kv_quant is None"
            );
        }
        let cache_dtype = key_cache.dtype();
        let needs_cast = cache_dtype != k.dtype() && cache_dtype.is_float();
        if needs_cast {
            let k_c = k.to_dtype(cache_dtype)?;
            let v_c = v.to_dtype(cache_dtype)?;
            ctx.backend
                .reshape_and_cache(&k_c, &v_c, key_cache, value_cache, ctx.slot_mapping)?;
        } else {
            ctx.backend
                .reshape_and_cache(&k, &v, key_cache, value_cache, ctx.slot_mapping)?;
        }

        // Dispatch attention
        if ctx.is_all_decode {
            if needs_cast {
                let act_dtype = q.dtype();
                let q_c = q.to_dtype(cache_dtype)?;
                self.decode_attention(&q_c, key_cache, value_cache, ctx)?
                    .to_dtype(act_dtype)
            } else {
                self.decode_attention(&q, key_cache, value_cache, ctx)
            }
        } else {
            // Sequences whose context is longer than their new tokens (prefix
            // cache hit, chunked prefill continuation, decode rows of a mixed
            // batch) also attend to the earlier K/V, gathered from the paged
            // cache (which already holds this step's K/V as well).
            self.prefill_attention(&q, &k, &v, key_cache, value_cache, ctx, allow_fa2, None)
        }
    }

    /// [`Self::forward_impl`] over a quantized KV cache (after RoPE).
    #[allow(clippy::too_many_arguments)]
    fn forward_quant(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        kq: &KvQuantLayer,
        ctx: &ForwardContext,
        allow_fa2: bool,
    ) -> Result<Tensor> {
        if key_cache.dtype() != DType::U8 || value_cache.dtype() != DType::U8 {
            candle_core::bail!(
                "kv_quant ({}) set but the KV cache dtype is {:?}",
                kq.mode,
                key_cache.dtype()
            );
        }
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        ctx.backend
            .reshape_and_cache_quant(&k, &v, key_cache, value_cache, kq, ctx.slot_mapping)?;
        if ctx.is_all_decode {
            let q = q.contiguous()?;
            let num_seqs = ctx.seq_lens.len();
            if num_seqs > 1 {
                KV_QUANT_MULTI_ROW_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let output = Tensor::zeros((num_seqs, self.num_heads, self.head_size), q.dtype(), q.device())?;
            let config = PagedAttentionConfig {
                head_size: self.head_size,
                num_kv_heads: self.num_kv_heads,
                scale: self.scale,
                max_context_len: ctx.max_context_len,
            };
            ctx.backend.paged_attention_quant(
                &output,
                &q,
                key_cache,
                value_cache,
                kq,
                ctx.block_table,
                ctx.context_lens,
                &config,
            )?;
            output.reshape((num_seqs, self.num_heads * self.head_size))
        } else {
            if has_cached_context(ctx) {
                KV_QUANT_MULTI_ROW_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.prefill_attention(q, &k, &v, key_cache, value_cache, ctx, allow_fa2, Some(kq))
        }
    }

    /// Decode attention: dispatch to backend's paged attention kernel.
    ///
    /// All sequences have exactly 1 new token, so query is `[num_seqs, num_heads, head_size]`.
    fn decode_attention(
        &self,
        query: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        ctx: &ForwardContext,
    ) -> Result<Tensor> {
        let num_seqs = ctx.seq_lens.len();

        let output = Tensor::zeros(
            (num_seqs, self.num_heads, self.head_size),
            query.dtype(),
            query.device(),
        )?;

        let config = PagedAttentionConfig {
            head_size: self.head_size,
            num_kv_heads: self.num_kv_heads,
            scale: self.scale,
            max_context_len: ctx.max_context_len,
        };

        ctx.backend.paged_attention(
            &output,
            query,
            key_cache,
            value_cache,
            ctx.block_table,
            ctx.context_lens,
            &config,
        )?;

        // Reshape to [num_seqs, num_heads * head_size]
        output.reshape((num_seqs, self.num_heads * self.head_size))
    }

    /// Prefill attention (any batch that is not all-decode).
    ///
    /// - No sequence has cached context: attention over the fresh K/V, via
    ///   FlashAttention-2 when built and supported, else tiled SDPA.
    /// - Otherwise (context path): every sequence's full context
    ///   `[0, seq_len)` is gathered from the paged cache with
    ///   `KernelBackend::gather_kv`, then FA2 varlen with separate key lengths
    ///   (bottom-right causal) or tiled SDPA with an offset causal mask.
    #[allow(clippy::too_many_arguments)]
    fn prefill_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        ctx: &ForwardContext,
        allow_fa2: bool,
        quant: Option<&KvQuantLayer>,
    ) -> Result<Tensor> {
        let cached = has_cached_context(ctx);
        // FA2 eligibility / dtype treat a quantized cache like an F16 cache
        // (its dequantized values are gathered in a half dtype).
        #[cfg(feature = "flash-attn")]
        let logical_cache_dtype = if quant.is_some() { DType::F16 } else { key_cache.dtype() };
        #[cfg(feature = "flash-attn")]
        {
            if allow_fa2 && self.fa2_supported(query, logical_cache_dtype) {
                return if cached {
                    let half = fa2_dtype(query.dtype(), logical_cache_dtype);
                    let (k_ctx, v_ctx) = self.gather_context(key_cache, value_cache, ctx, half, quant)?;
                    let seqlens_k = cumsum(ctx.seq_lens);
                    self.flash_attn_prefill(query, &k_ctx, &v_ctx, ctx.query_start_loc, &seqlens_k, ctx.seq_lens)
                } else {
                    let q_lens: Vec<usize> = ctx.query_start_loc.windows(2).map(|w| w[1] - w[0]).collect();
                    self.flash_attn_prefill(query, key, value, ctx.query_start_loc, ctx.query_start_loc, &q_lens)
                };
            }
        }
        let _ = allow_fa2;
        if cached {
            let (k_ctx, v_ctx) = self.gather_context(key_cache, value_cache, ctx, query.dtype(), quant)?;
            self.sdpa_prefill(query, &k_ctx, &v_ctx, ctx, true)
        } else {
            self.sdpa_prefill(query, key, value, ctx, false)
        }
    }

    /// Gather every sequence's context `[0, seq_lens[i])` from the paged
    /// cache as `[sum(seq_lens), Hkv, D]` in `out_dtype`.
    ///
    /// Backends without a native `gather_kv` (test mocks) fall back to
    /// the per-sequence candle gather shared with DeepSeek MLA.
    fn gather_context(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        ctx: &ForwardContext,
        out_dtype: DType,
        quant: Option<&KvQuantLayer>,
    ) -> Result<(Tensor, Tensor)> {
        let block_size = key_cache.dims()[3];
        if let Some(kq) = quant {
            // Dequantizing gather (no fallback: quantized KV is CPU/CUDA only).
            return ctx.backend.gather_kv_quant(
                key_cache,
                value_cache,
                kq,
                ctx.block_table,
                ctx.seq_lens,
                self.num_kv_heads,
                self.head_size,
                block_size,
                out_dtype,
            );
        }
        match ctx.backend.gather_kv(
            key_cache,
            value_cache,
            ctx.block_table,
            ctx.seq_lens,
            self.num_kv_heads,
            self.head_size,
            block_size,
            out_dtype,
        ) {
            Ok(kv) => Ok(kv),
            Err(e) if e.to_string().contains("gather_kv not supported") => {
                #[cfg(test)]
                GATHER_FALLBACK_CALLS.with(|c| c.set(c.get() + 1));
                let mut ks = Vec::with_capacity(ctx.seq_lens.len());
                let mut vs = Vec::with_capacity(ctx.seq_lens.len());
                for (i, &n) in ctx.seq_lens.iter().enumerate() {
                    if n == 0 {
                        continue;
                    }
                    let (k, v) = gather_cached_kv(key_cache, value_cache, ctx.block_table, i, n)?;
                    ks.push(k.to_dtype(out_dtype)?);
                    vs.push(v.to_dtype(out_dtype)?);
                }
                Ok((Tensor::cat(&ks, 0)?, Tensor::cat(&vs, 0)?))
            }
            Err(e) => Err(e),
        }
    }

    /// Whether FlashAttention-2 can run this prefill (CUDA, supported head size).
    ///
    /// F32 activations (GGUF) take FA2 through a half cast only over a
    /// half-precision KV cache, whose K/V are half-rounded anyway; an all-F32
    /// configuration stays on F32 SDPA so its precision is unchanged.
    #[cfg(feature = "flash-attn")]
    fn fa2_supported(&self, query: &Tensor, cache_dtype: DType) -> bool {
        let dtype_ok = match query.dtype() {
            DType::F16 | DType::BF16 => true,
            DType::F32 => matches!(cache_dtype, DType::F16 | DType::BF16),
            _ => false,
        };
        matches!(query.device(), Device::Cuda(_))
            && self.head_size % 8 == 0
            && (32..=256).contains(&self.head_size)
            && dtype_ok
    }

    /// FlashAttention-2 prefill using variable-length batching.
    ///
    /// `key`/`value` are `[total_k, Hkv, D]` packed per sequence with
    /// cumulative offsets `cu_k`; queries `[total_q, H, D]` with `cu_q`.
    /// When `cu_k != cu_q` (cached context), FA2's causal mask is aligned to
    /// the bottom-right, so query `i` of a chunk starting at `start_pos` sees
    /// keys `[0, start_pos + i]`. F32 activations (GGUF) are cast to a half
    /// type for the kernel and the output is cast back. GQA is native.
    #[cfg(feature = "flash-attn")]
    fn flash_attn_prefill(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        cu_q: &[usize],
        cu_k: &[usize],
        k_lens: &[usize],
    ) -> Result<Tensor> {
        static FA2_ONCE: std::sync::Once = std::sync::Once::new();
        FA2_ONCE.call_once(|| {
            tracing::info!("FA2 varlen prefill active (context-aware, cu_seqlens_k)");
        });
        FA2_VARLEN_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let act_dtype = query.dtype();
        let half = fa2_dtype(act_dtype, key.dtype());
        let dev = query.device();
        let to_u32 = |v: &[usize]| -> Vec<u32> { v.iter().map(|&x| x as u32).collect() };
        let seqlens_q = Tensor::new(to_u32(cu_q).as_slice(), dev)?;
        let seqlens_k = Tensor::new(to_u32(cu_k).as_slice(), dev)?;
        let max_q = cu_q.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let max_k = k_lens.iter().copied().max().unwrap_or(0);

        let q = query.to_dtype(half)?.contiguous()?;
        let k = key.to_dtype(half)?.contiguous()?;
        let v = value.to_dtype(half)?.contiguous()?;
        // candle-flash-attn launches on the legacy default stream
        // (flash_api.cu: `cudaStream_t stream = 0`), while the serving device
        // runs candle ops on its own stream (cuda_graphs::new_capturable_cuda_device),
        // which does not order against it. Synchronize the context so the
        // inputs are complete before the kernel and its output (and the
        // inputs' lifetime) are settled before later ops on our stream.
        let sync = || -> Result<()> {
            if let Device::Cuda(d) = dev {
                d.cuda_stream()
                    .context()
                    .synchronize()
                    .map_err(|e| candle_core::Error::Msg(format!("FA2 context sync: {e}")))?;
            }
            Ok(())
        };
        sync()?;
        let out = candle_flash_attn::flash_attn_varlen(
            &q, &k, &v, &seqlens_q, &seqlens_k, max_q, max_k, self.scale, true,
        )?;
        sync()?;
        let total_tokens = query.dims()[0];
        out.to_dtype(act_dtype)?
            .reshape((total_tokens, self.num_heads * self.head_size))
    }

    /// SDPA prefill, per sequence, tiled over [`sdpa_tile_rows`] query rows.
    ///
    /// - `with_context == false`: `key`/`value` are the fresh tokens, packed
    ///   like the queries (`query_start_loc`); every `start_pos` is 0.
    /// - `with_context == true`: `key`/`value` are the gathered contexts
    ///   `[sum(seq_lens), Hkv, D]`; sequence `i`'s queries sit at positions
    ///   `[seq_lens[i] - q_len_i, seq_lens[i])`.
    fn sdpa_prefill(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        ctx: &ForwardContext,
        with_context: bool,
    ) -> Result<Tensor> {
        let num_seqs = ctx.query_start_loc.len() - 1;
        let mut outputs = Vec::with_capacity(num_seqs);
        let mut k_off = 0usize;

        for seq_idx in 0..num_seqs {
            let start = ctx.query_start_loc[seq_idx];
            let q_len = ctx.query_start_loc[seq_idx + 1] - start;
            let kv_len = if with_context { ctx.seq_lens[seq_idx] } else { q_len };
            let (k_start, start_pos) = if with_context {
                (k_off, kv_len - q_len)
            } else {
                (start, 0)
            };
            k_off += kv_len;
            if q_len == 0 {
                continue;
            }
            let q_seq = query.narrow(0, start, q_len)?;
            let k_seq = key.narrow(0, k_start, kv_len)?;
            let v_seq = value.narrow(0, k_start, kv_len)?;
            let tile = sdpa_tile_rows(self.num_heads, kv_len);
            outputs.push(self.sdpa_tiled(&q_seq, &k_seq, &v_seq, start_pos, tile)?);
        }

        if outputs.len() == 1 {
            Ok(outputs.into_iter().next().unwrap())
        } else {
            Tensor::cat(&outputs, 0)
        }
    }

    /// Causal SDPA for one sequence, tiled over query rows.
    ///
    /// - `q`: `[q_len, H, D]` at absolute positions `[start_pos, start_pos + q_len)`
    /// - `k`, `v`: `[start_pos + q_len, Hkv, D]` (the whole visible context)
    ///
    /// Tile rows `[r0, r1)` see keys `[0, start_pos + r1)` with key `j` masked
    /// iff `j > start_pos + i`. Returns `[q_len, H * D]`.
    ///
    /// Numerics: per-row results do not depend on the tile height except
    /// through cuBLAS kernel selection. On CUDA (sm_86, F32) SGEMM picks a
    /// different kernel for M <= 16 rows, so a final prefill chunk or
    /// prefix-hit suffix of <= 16 tokens differs from single-shot prefill at
    /// the ulp level (17+ rows are bit-exact). See
    /// `testing::gguf_real::smollm2_final_chunk_size_drift_is_bounded`.
    pub(crate) fn sdpa_tiled(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        start_pos: usize,
        tile: usize,
    ) -> Result<Tensor> {
        let q_len = q.dims()[0];
        let n_rep = self.num_heads / self.num_kv_heads;
        // [1, H, kv_len, D]; contiguous after transpose for GPU GEMM strides.
        let k = repeat_kv(k.transpose(0, 1)?.unsqueeze(0)?.contiguous()?, n_rep)?;
        let v = repeat_kv(v.transpose(0, 1)?.unsqueeze(0)?.contiguous()?, n_rep)?;
        let tile = tile.max(1);
        let mut outs = Vec::with_capacity(q_len.div_ceil(tile));
        let mut r0 = 0;
        while r0 < q_len {
            let r1 = (r0 + tile).min(q_len);
            let t = r1 - r0;
            let kv_n = start_pos + r1;
            let q_t = q.narrow(0, r0, t)?.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
            // A narrowed view, not a copy: the GEMM reads rows of stride D with
            // a head stride of kv_len * D (same values, same M/N/K). Copying
            // per tile allocated a growing [H, kv_n, D] pair on every tile, which
            // the stream-ordered pool could not reuse within the layer (14-09:
            // VRAM grew ~100 MiB per 1K context on a 6 GB offload run).
            let (k_t, v_t) = if kv_n == k.dims()[2] {
                (k.clone(), v.clone())
            } else {
                (k.narrow(2, 0, kv_n)?, v.narrow(2, 0, kv_n)?)
            };
            // Scoped so the scaled and masked score copies drop before P @ V.
            let w = {
                let w = (q_t.matmul(&k_t.t()?)? * (self.scale as f64))?;
                let mask = causal_mask_device(t, start_pos + r0, q.device())?;
                let w = masked_fill(&w, &mask)?;
                candle_nn::ops::softmax_last_dim(&w)?
            };
            let o = w.matmul(&v_t)?;
            outs.push(
                o.squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((t, self.num_heads * self.head_size))?,
            );
            r0 = r1;
        }
        if outs.len() == 1 {
            Ok(outs.into_iter().next().unwrap())
        } else {
            Tensor::cat(&outs, 0)
        }
    }
}

/// Half-precision dtype for FlashAttention-2: BF16 if the activations or the
/// cache are BF16, else F16.
#[cfg(feature = "flash-attn")]
fn fa2_dtype(act: DType, cache: DType) -> DType {
    if act == DType::BF16 || cache == DType::BF16 {
        DType::BF16
    } else {
        DType::F16
    }
}

/// `[0, l0, l0+l1, ...]` (length `lens.len() + 1`).
#[cfg(feature = "flash-attn")]
fn cumsum(lens: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(lens.len() + 1);
    out.push(0);
    for &l in lens {
        out.push(out.last().unwrap() + l);
    }
    out
}

/// Device-built equivalent of [`causal_mask_with_offset`]: `[t, offset + t]`
/// u8, 1 where key `j > offset + i` (no host-built mask upload per tile).
fn causal_mask_device(t: usize, offset: usize, device: &Device) -> Result<Tensor> {
    let kv = offset + t;
    let cols = Tensor::arange(0u32, kv as u32, device)?.reshape((1, kv))?;
    let rows = Tensor::arange(offset as u32, kv as u32, device)?.reshape((t, 1))?;
    cols.broadcast_gt(&rows)
}

// ─── Helpers ──────────────────────────────────────────────────────────────

/// Precompute RoPE cosine and sine tables for all positions up to `max_seq_len`.
///
/// Returns `(cos, sin)` each of shape `[max_seq_len, head_dim/2]`.
pub fn precompute_rope(
    head_dim: usize,
    theta: f32,
    max_seq_len: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half_dim = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half_dim)
        .map(|i| 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32))
        .collect();
    let inv_freq = Tensor::new(&inv_freq[..], device)?;

    let positions: Vec<f32> = (0..max_seq_len).map(|i| i as f32).collect();
    let positions = Tensor::new(&positions[..], device)?.reshape((max_seq_len, 1))?;

    let freqs = positions.matmul(&inv_freq.reshape((1, half_dim))?)?;
    let cos = freqs.cos()?;
    let sin = freqs.sin()?;

    Ok((cos, sin))
}

/// Repeat KV heads for Grouped Query Attention (GQA).
///
/// Input: `[batch, num_kv_heads, seq_len, head_size]`
/// Output: `[batch, num_kv_heads * n_rep, seq_len, head_size]`
fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (batch, num_kv_heads, seq_len, head_size) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((batch, num_kv_heads, n_rep, seq_len, head_size))?
        .reshape((batch, num_kv_heads * n_rep, seq_len, head_size))
}

/// Create a causal attention mask (upper triangle of 1s).
///
/// Returns a `[seq_len, seq_len]` u8 tensor where positions that should be
/// masked (future tokens) are 1 and visible positions are 0.
#[cfg_attr(not(test), allow(dead_code))]
fn causal_mask(seq_len: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<u8> = (0..seq_len)
        .flat_map(|i| (0..seq_len).map(move |j| u8::from(j > i)))
        .collect();
    Tensor::from_slice(&mask, (seq_len, seq_len), device)
}

/// Causal mask for `seq_len` new queries that follow `offset` cached tokens.
///
/// Returns a `[seq_len, offset + seq_len]` u8 tensor: query `i` (absolute
/// position `offset + i`) may see key `j` iff `j <= offset + i`.
pub(crate) fn causal_mask_with_offset(seq_len: usize, offset: usize, device: &Device) -> Result<Tensor> {
    let kv_len = offset + seq_len;
    let mask: Vec<u8> = (0..seq_len)
        .flat_map(|i| (0..kv_len).map(move |j| u8::from(j > offset + i)))
        .collect();
    Tensor::from_slice(&mask, (seq_len, kv_len), device)
}

/// Whether any sequence in the batch has K/V in the paged cache from before
/// this step (context length longer than its new tokens).
fn has_cached_context(ctx: &ForwardContext) -> bool {
    ctx.query_start_loc
        .windows(2)
        .zip(ctx.seq_lens.iter())
        .any(|(w, &ctx_len)| ctx_len > w[1] - w[0])
}

/// Read the first `num_tokens` cached K/V entries of one sequence from the
/// paged cache.
///
/// Layouts (see `allocate_kv_caches`):
/// - key cache `[num_blocks, num_kv_heads, head_size/x, block_size, x]`
/// - value cache `[num_blocks, num_kv_heads, head_size, block_size]`
///
/// Returns `(k, v)`, each `[num_tokens, num_kv_heads, head_size]` in the
/// cache dtype.
pub(crate) fn gather_cached_kv(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table: &Tensor,
    seq_idx: usize,
    num_tokens: usize,
) -> Result<(Tensor, Tensor)> {
    let (_, num_kv_heads, v_head_size, block_size) = value_cache.dims4()?;
    let (_, _, k_outer, _, k_x) = key_cache.dims5()?;
    let k_head_size = k_outer * k_x;
    let num_blocks = (num_tokens + block_size - 1) / block_size;

    // Block table is small; read this row on the host.
    let row: Vec<i64> = block_table
        .get(seq_idx)?
        .narrow(0, 0, num_blocks)?
        .to_device(&Device::Cpu)?
        .to_dtype(candle_core::DType::I64)?
        .to_vec1()?;
    let ids: Vec<u32> = row.iter().map(|&b| b as u32).collect();
    let ids = Tensor::from_vec(ids, num_blocks, key_cache.device())?;

    // K: [nb, H, D/x, BS, x] -> [nb, BS, H, D/x, x] -> [nb*BS, H, D]
    let k = key_cache
        .index_select(&ids, 0)?
        .permute((0, 3, 1, 2, 4))?
        .contiguous()?
        .reshape((num_blocks * block_size, num_kv_heads, k_head_size))?
        .narrow(0, 0, num_tokens)?;
    // V: [nb, H, D, BS] -> [nb, BS, H, D] -> [nb*BS, H, D]
    let v = value_cache
        .index_select(&ids, 0)?
        .permute((0, 3, 1, 2))?
        .contiguous()?
        .reshape((num_blocks * block_size, num_kv_heads, v_head_size))?
        .narrow(0, 0, num_tokens)?;
    Ok((k, v))
}

/// Apply mask: where mask == 1, fill with -infinity.
fn masked_fill(tensor: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let neg_inf = Tensor::new(f32::NEG_INFINITY, tensor.device())?
        .to_dtype(tensor.dtype())?
        .broadcast_as(tensor.shape())?;
    let mask = mask.broadcast_as(tensor.shape())?;
    mask.where_cond(&neg_inf, tensor)
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn test_precompute_rope_shape() {
        let (cos, sin) = precompute_rope(128, 10000.0, 4096, &Device::Cpu).unwrap();
        assert_eq!(cos.dims(), &[4096, 64]);
        assert_eq!(sin.dims(), &[4096, 64]);
    }

    #[test]
    fn test_precompute_rope_values() {
        let (cos, sin) = precompute_rope(4, 10000.0, 2, &Device::Cpu).unwrap();
        // Position 0: cos(0) = 1.0, sin(0) = 0.0
        let cos_data: Vec<f32> = cos.flatten_all().unwrap().to_vec1().unwrap();
        assert!((cos_data[0] - 1.0).abs() < 1e-6); // cos(0) = 1
        assert!((cos_data[1] - 1.0).abs() < 1e-6); // cos(0) = 1

        let sin_data: Vec<f32> = sin.flatten_all().unwrap().to_vec1().unwrap();
        assert!(sin_data[0].abs() < 1e-6); // sin(0) = 0
        assert!(sin_data[1].abs() < 1e-6); // sin(0) = 0
    }

    #[test]
    fn test_causal_mask() {
        let mask = causal_mask(4, &Device::Cpu).unwrap();
        let data: Vec<u8> = mask.flatten_all().unwrap().to_vec1().unwrap();
        // Upper triangle:
        // 0 1 1 1
        // 0 0 1 1
        // 0 0 0 1
        // 0 0 0 0
        assert_eq!(
            data,
            vec![0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0]
        );
    }

    #[test]
    fn test_causal_mask_size_1() {
        let mask = causal_mask(1, &Device::Cpu).unwrap();
        let data: Vec<u8> = mask.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(data, vec![0]);
    }

    #[test]
    fn test_repeat_kv_no_repeat() {
        let x = Tensor::zeros((1, 8, 10, 128), DType::F32, &Device::Cpu).unwrap();
        let y = repeat_kv(x, 1).unwrap();
        assert_eq!(y.dims(), &[1, 8, 10, 128]);
    }

    #[test]
    fn test_repeat_kv_4x() {
        let x = Tensor::zeros((1, 8, 10, 128), DType::F32, &Device::Cpu).unwrap();
        let y = repeat_kv(x, 4).unwrap();
        assert_eq!(y.dims(), &[1, 32, 10, 128]);
    }

    #[test]
    fn test_repeat_kv_preserves_values() {
        let x = Tensor::arange(0f32, 8.0, &Device::Cpu)
            .unwrap()
            .reshape((1, 2, 1, 4))
            .unwrap();
        let y = repeat_kv(x, 2).unwrap();
        assert_eq!(y.dims(), &[1, 4, 1, 4]);
        let data: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        // Head 0: [0,1,2,3], Head 0 repeat: [0,1,2,3], Head 1: [4,5,6,7], Head 1 repeat: [4,5,6,7]
        assert_eq!(
            data,
            vec![0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 4.0, 5.0, 6.0, 7.0]
        );
    }

    #[test]
    fn test_masked_fill() {
        let tensor = Tensor::ones((2, 2), DType::F32, &Device::Cpu).unwrap();
        let mask = Tensor::new(&[[0u8, 1], [0, 0]], &Device::Cpu).unwrap();
        let result = masked_fill(&tensor, &mask).unwrap();
        let data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(data[0], 1.0);
        assert!(data[1].is_infinite() && data[1] < 0.0);
        assert_eq!(data[2], 1.0);
        assert_eq!(data[3], 1.0);
    }

    #[test]
    fn test_paged_attention_layer_creation() {
        let layer =
            PagedAttentionLayer::new(32, 8, 128, 10000.0, 128, 4096, RopeStyle::Neox, &Device::Cpu).unwrap();
        assert_eq!(layer.num_heads, 32);
        assert_eq!(layer.num_kv_heads, 8);
        assert_eq!(layer.head_size, 128);
        assert_eq!(layer.cos.dims(), &[4096, 64]);
    }

    #[test]
    fn test_paged_attention_layer_with_rope() {
        let (cos, sin) = precompute_rope(128, 10000.0, 2048, &Device::Cpu).unwrap();
        let layer = PagedAttentionLayer::with_rope(32, 8, 128, cos.clone(), sin.clone(), RopeStyle::Neox);
        assert_eq!(layer.cos.dims(), cos.dims());
        assert_eq!(layer.sin.dims(), sin.dims());
    }

    #[test]
    fn test_causal_mask_with_offset() {
        let m = causal_mask_with_offset(2, 3, &Device::Cpu).unwrap();
        let v: Vec<Vec<u8>> = m.to_vec2().unwrap();
        assert_eq!(v, vec![vec![0, 0, 0, 0, 1], vec![0, 0, 0, 0, 0]]);
    }

    /// Deterministic pseudo-random tensor (no Tensor::randn on CPU fixtures).
    fn det_tensor(n: usize, shape: (usize, usize), seed: u64) -> Tensor {
        let mut x = seed;
        let data: Vec<f32> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x % 2000) as f32 / 1000.0) - 1.0
            })
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
    }

    /// Run one prefill step of `num_new` tokens starting at `start` for a
    /// single sequence whose blocks are `blocks`.
    #[allow(clippy::too_many_arguments)]
    fn run_prefill(
        layer: &PagedAttentionLayer,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        start: usize,
        num_new: usize,
        blocks: &[i32],
        kv: &[(Tensor, Tensor)],
    ) -> Tensor {
        use crate::serving::kernels::{CpuBackend, BLOCK_SIZE};
        let dev = Device::Cpu;
        let positions: Vec<i64> = (start..start + num_new).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start..start + num_new)
            .map(|p| blocks[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32)
            .collect();
        let positions = Tensor::new(positions.as_slice(), &dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), &dev).unwrap();
        let block_table = Tensor::new(blocks, &dev).unwrap().reshape((1, blocks.len())).unwrap();
        let ctx_len = start + num_new;
        let context_lens = Tensor::new(&[ctx_len as i32], &dev).unwrap();
        let qsl = [0, num_new];
        let seq_lens = [ctx_len];
        let backend = CpuBackend::new();
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: kv,
            max_context_len: ctx_len,
            is_all_decode: false,
            backend: &backend,
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        layer
            .forward(
                &q.narrow(0, start, num_new).unwrap(),
                &k.narrow(0, start, num_new).unwrap(),
                &v.narrow(0, start, num_new).unwrap(),
                &ctx,
                0,
            )
            .unwrap()
    }

    /// Prefill of the suffix with the prefix already in the paged cache must
    /// equal the same rows of a full-prompt prefill (prefix cache hit path).
    #[test]
    fn test_prefill_with_cached_prefix_matches_full_prefill() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::BLOCK_SIZE;
        let dev = Device::Cpu;
        let (nh, nkv, hs) = (4, 2, 16);
        let total = 40;
        let prefix = 32;
        let (cos, sin) = precompute_rope(hs, 10000.0, 128, &dev).unwrap();
        let layer = PagedAttentionLayer::with_rope(nh, nkv, hs, cos, sin, RopeStyle::Neox);
        let q = det_tensor(total * nh * hs, (total, nh * hs), 1);
        let k = det_tensor(total * nkv * hs, (total, nkv * hs), 2);
        let v = det_tensor(total * nkv * hs, (total, nkv * hs), 3);

        // Full prefill into blocks [5, 2, 7].
        let kv_full = allocate_kv_caches(1, 8, nkv, hs, BLOCK_SIZE, DType::F32, &dev).unwrap();
        let full = run_prefill(&layer, &q, &k, &v, 0, total, &[5, 2, 7], &kv_full);

        // Prefix prefill, then suffix prefill reusing the cached prefix blocks.
        let kv = allocate_kv_caches(1, 8, nkv, hs, BLOCK_SIZE, DType::F32, &dev).unwrap();
        let _ = run_prefill(&layer, &q, &k, &v, 0, prefix, &[5, 2], &kv);
        let suffix = run_prefill(&layer, &q, &k, &v, prefix, total - prefix, &[5, 2, 7], &kv);

        let want: Vec<Vec<f32>> = full.narrow(0, prefix, total - prefix).unwrap().to_vec2().unwrap();
        let got: Vec<Vec<f32>> = suffix.to_vec2().unwrap();
        for (a, b) in want.iter().flatten().zip(got.iter().flatten()) {
            assert!((a - b).abs() < 1e-5, "mismatch {a} vs {b}");
        }
    }

    // ─── Context-aware prefill (13-01) ──────────────────────────────────

    #[test]
    fn causal_mask_device_matches_causal_mask_with_offset() {
        for (t, off) in [(1, 0), (4, 0), (3, 5), (7, 17)] {
            let a: Vec<Vec<u8>> = causal_mask_device(t, off, &Device::Cpu).unwrap().to_vec2().unwrap();
            let b: Vec<Vec<u8>> = causal_mask_with_offset(t, off, &Device::Cpu).unwrap().to_vec2().unwrap();
            assert_eq!(a, b, "t={t} off={off}");
        }
    }

    /// Tiling over 256 query rows equals the untiled result, for a context
    /// chunk (q 600 over ctx 900) and a fresh prompt (q 700, start_pos 0);
    /// tile boundaries at 256 and 512.
    #[test]
    fn context_prefill_tiled_sdpa_matches_untiled() {
        let dev = Device::Cpu;
        let (nh, nkv, hs) = (4, 2, 16);
        let (cos, sin) = precompute_rope(hs, 10000.0, 16, &dev).unwrap();
        let layer = PagedAttentionLayer::with_rope(nh, nkv, hs, cos, sin, RopeStyle::Neox);
        for (q_len, ctx_len) in [(600usize, 900usize), (700, 700)] {
            let q = det_tensor(q_len * nh * hs, (q_len, nh * hs), 11).reshape((q_len, nh, hs)).unwrap();
            let k = det_tensor(ctx_len * nkv * hs, (ctx_len, nkv * hs), 12).reshape((ctx_len, nkv, hs)).unwrap();
            let v = det_tensor(ctx_len * nkv * hs, (ctx_len, nkv * hs), 13).reshape((ctx_len, nkv, hs)).unwrap();
            let start = ctx_len - q_len;
            let tiled = layer.sdpa_tiled(&q, &k, &v, start, SDPA_QUERY_TILE).unwrap();
            let untiled = layer.sdpa_tiled(&q, &k, &v, start, q_len).unwrap();
            assert_eq!(tiled.dims(), &[q_len, nh * hs]);
            let d: f32 = (tiled - untiled).unwrap().abs().unwrap().flatten_all().unwrap()
                .max(0).unwrap().to_scalar().unwrap();
            assert!(d <= 1e-5, "q_len {q_len} ctx {ctx_len}: tiled vs untiled max diff {d}");
        }
    }

    /// Long contexts shrink the SDPA tile so one F32 score tile stays within
    /// SDPA_TILE_SCORE_BYTES; short ones keep 256 rows; never below 32.
    #[test]
    fn sdpa_tile_rows_bounds_score_tile() {
        assert_eq!(sdpa_tile_rows(32, 1024), SDPA_QUERY_TILE);
        assert_eq!(sdpa_tile_rows(32, 2048), 128);
        assert_eq!(sdpa_tile_rows(32, 4096), 64);
        assert_eq!(sdpa_tile_rows(32, 8192), 32);
        assert_eq!(sdpa_tile_rows(32, 1 << 20), SDPA_MIN_QUERY_TILE);
        for ctx in [512usize, 3000, 8192, 32768] {
            let t = sdpa_tile_rows(32, ctx);
            assert!(t == SDPA_MIN_QUERY_TILE || 32 * t * ctx * 4 <= SDPA_TILE_SCORE_BYTES, "ctx {ctx}");
        }
        // Qwen3-30B-A3B at 8K: 2 x 8192 x (2x4 + 32) x 128 x 4 + 4 x 32 MiB
        assert_eq!(sdpa_prefill_peak_bytes(32, 4, 128, 8192), 335_544_320 + 134_217_728);
    }

    /// Tiles of 32/64/128 rows (the long-context heights) equal the untiled result.
    #[test]
    fn small_tile_sdpa_matches_untiled() {
        let dev = Device::Cpu;
        let (nh, nkv, hs) = (4, 2, 16);
        let (cos, sin) = precompute_rope(hs, 10000.0, 16, &dev).unwrap();
        let layer = PagedAttentionLayer::with_rope(nh, nkv, hs, cos, sin, RopeStyle::Neox);
        let (q_len, ctx_len) = (300usize, 500usize);
        let q = det_tensor(q_len * nh * hs, (q_len, nh * hs), 21).reshape((q_len, nh, hs)).unwrap();
        let k = det_tensor(ctx_len * nkv * hs, (ctx_len, nkv * hs), 22).reshape((ctx_len, nkv, hs)).unwrap();
        let v = det_tensor(ctx_len * nkv * hs, (ctx_len, nkv * hs), 23).reshape((ctx_len, nkv, hs)).unwrap();
        let untiled = layer.sdpa_tiled(&q, &k, &v, ctx_len - q_len, q_len).unwrap();
        for tile in [32usize, 64, 128] {
            let tiled = layer.sdpa_tiled(&q, &k, &v, ctx_len - q_len, tile).unwrap();
            let d: f32 = (tiled - &untiled).unwrap().abs().unwrap().flatten_all().unwrap()
                .max(0).unwrap().to_scalar().unwrap();
            assert!(d <= 1e-5, "tile {tile}: max diff {d}");
        }
    }

    /// The backend gather (used by PagedAttentionLayer) and 11-05's
    /// `gather_cached_kv` (used by DeepSeek MLA) read identical K/V.
    #[test]
    fn gather_kv_matches_gather_cached_kv() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::{CpuBackend, KernelBackend, BLOCK_SIZE};
        let dev = Device::Cpu;
        let (nkv, hs) = (2, 16);
        let kv = allocate_kv_caches(1, 8, nkv, hs, BLOCK_SIZE, DType::F32, &dev).unwrap();
        let (kc, vc) = &kv[0];
        let backend = CpuBackend::new();
        let tables: [[i32; 3]; 2] = [[5, 2, 7], [1, 6, 3]];
        let lens = [40usize, 19];
        for (s, &n) in lens.iter().enumerate() {
            let k = det_tensor(n * nkv * hs, (n, nkv * hs), 20 + s as u64).reshape((n, nkv, hs)).unwrap();
            let v = det_tensor(n * nkv * hs, (n, nkv * hs), 30 + s as u64).reshape((n, nkv, hs)).unwrap();
            let slots: Vec<i32> = (0..n)
                .map(|t| tables[s][t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32)
                .collect();
            backend.reshape_and_cache(&k, &v, kc, vc, &Tensor::new(slots.as_slice(), &dev).unwrap()).unwrap();
        }
        let flat: Vec<i32> = tables.iter().flatten().copied().collect();
        let bt = Tensor::from_vec(flat, (2, 3), &dev).unwrap();
        let (gk, gv) = backend.gather_kv(kc, vc, &bt, &lens, nkv, hs, BLOCK_SIZE, DType::F32).unwrap();
        let mut off = 0;
        for (s, &n) in lens.iter().enumerate() {
            let (k, v) = gather_cached_kv(kc, vc, &bt, s, n).unwrap();
            let a: Vec<f32> = gk.narrow(0, off, n).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let b: Vec<f32> = k.flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(a, b, "K seq {s}");
            let a: Vec<f32> = gv.narrow(0, off, n).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let b: Vec<f32> = v.flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(a, b, "V seq {s}");
            off += n;
        }
    }

    /// One mixed step (a decode row over a 37-token context, a fresh 20-token
    /// prompt, and a 30-token chunk after a 16-token prefix) equals each
    /// sequence's rows from a single full prefill.
    #[test]
    fn context_prefill_mixed_batch_matches_full_prefill_cpu() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::{CpuBackend, BLOCK_SIZE};
        let dev = Device::Cpu;
        let (nh, nkv, hs) = (4, 2, 16);
        let (cos, sin) = precompute_rope(hs, 10000.0, 128, &dev).unwrap();
        let layer = PagedAttentionLayer::with_rope(nh, nkv, hs, cos, sin, RopeStyle::Neox);
        // (start_pos, num_new, blocks)
        let seqs: [(usize, usize, [i32; 3]); 3] = [(37, 1, [3, 8, 1]), (0, 20, [6, 2, 0]), (16, 30, [4, 7, 5])];
        let data: Vec<(Tensor, Tensor, Tensor)> = seqs
            .iter()
            .enumerate()
            .map(|(i, &(s, n, _))| {
                let t = s + n;
                let i = i as u64 * 10;
                (
                    det_tensor(t * nh * hs, (t, nh * hs), 100 + i),
                    det_tensor(t * nkv * hs, (t, nkv * hs), 101 + i),
                    det_tensor(t * nkv * hs, (t, nkv * hs), 102 + i),
                )
            })
            .collect();

        // Reference: each sequence alone, full prefill from position 0.
        let mut want = Vec::new();
        for (&(s, n, blocks), (q, k, v)) in seqs.iter().zip(&data) {
            let kv = allocate_kv_caches(1, 10, nkv, hs, BLOCK_SIZE, DType::F32, &dev).unwrap();
            let full = run_prefill(&layer, q, k, v, 0, s + n, &blocks, &kv);
            want.push(full.narrow(0, s, n).unwrap());
        }
        let want = Tensor::cat(&want, 0).unwrap();

        // Batched: write each prefix, then one step with all three.
        let kv = allocate_kv_caches(1, 10, nkv, hs, BLOCK_SIZE, DType::F32, &dev).unwrap();
        for (&(s, _, blocks), (q, k, v)) in seqs.iter().zip(&data) {
            if s > 0 {
                let _ = run_prefill(&layer, q, k, v, 0, s, &blocks, &kv);
            }
        }
        let (mut qs, mut ks, mut vs, mut pos, mut slots, mut qsl, mut seq_lens, mut bt) =
            (vec![], vec![], vec![], vec![], vec![], vec![0usize], vec![], vec![]);
        for (&(s, n, blocks), (q, k, v)) in seqs.iter().zip(&data) {
            qs.push(q.narrow(0, s, n).unwrap());
            ks.push(k.narrow(0, s, n).unwrap());
            vs.push(v.narrow(0, s, n).unwrap());
            for p in s..s + n {
                pos.push(p as i64);
                slots.push(blocks[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32);
            }
            qsl.push(qsl.last().unwrap() + n);
            seq_lens.push(s + n);
            bt.extend(blocks);
        }
        let positions = Tensor::new(pos.as_slice(), &dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), &dev).unwrap();
        let block_table = Tensor::from_vec(bt, (3, 3), &dev).unwrap();
        let cl: Vec<i32> = seq_lens.iter().map(|&x| x as i32).collect();
        let context_lens = Tensor::new(cl.as_slice(), &dev).unwrap();
        let backend = CpuBackend::new();
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: &kv,
            max_context_len: *seq_lens.iter().max().unwrap(),
            is_all_decode: false,
            backend: &backend,
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        let got = layer
            .forward(
                &Tensor::cat(&qs, 0).unwrap(),
                &Tensor::cat(&ks, 0).unwrap(),
                &Tensor::cat(&vs, 0).unwrap(),
                &ctx,
                0,
            )
            .unwrap();
        let d: f32 = (got - want).unwrap().abs().unwrap().flatten_all().unwrap()
            .max(0).unwrap().to_scalar().unwrap();
        assert!(d < 1e-5, "mixed batch vs per-sequence full prefill: max diff {d}");
    }
}
