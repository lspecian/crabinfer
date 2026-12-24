//! Metal backend wrapping the existing `metal_dispatch` module.
//!
//! Zero-overhead delegation — each method calls the corresponding
//! free function in `metal_dispatch.rs` (float caches) or
//! `metal_kv_quant.rs` (int8 caches, Phase 22).

use candle_core::{DType, Device, Result, Tensor};

use super::backend::{KernelBackend, KvQuantLayer, PagedAttentionConfig};
use super::metal_dispatch;
use super::metal_kv_quant;
use super::HeadSize;
use crate::serving::quantization::KvQuantMode;

/// Float kernels must never see a U8 (quantized) cache: they would write
/// float bytes into it or read codes as floats.
fn reject_u8(key_cache: &Tensor, value_cache: &Tensor) -> Result<()> {
    if key_cache.dtype() == DType::U8 || value_cache.dtype() == DType::U8 {
        candle_core::bail!("quantized cache passed to float kernel (metal); use the *_quant methods")
    }
    Ok(())
}

/// Metal GPU backend for Apple Silicon.
pub struct MetalBackend;

impl MetalBackend {
    pub fn new() -> Self {
        Self
    }
}

impl KernelBackend for MetalBackend {
    fn name(&self) -> &'static str {
        "metal"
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
        reject_u8(key_cache, value_cache)?;
        let head_size = HeadSize::from_usize(config.head_size).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "unsupported head size {} for Metal paged attention (supported: 16, 64, 128, 256)",
                config.head_size
            ))
        })?;

        let metal_config = metal_dispatch::PagedAttentionConfig {
            head_size,
            num_kv_heads: config.num_kv_heads,
            scale: config.scale,
            max_context_len: config.max_context_len,
        };

        metal_dispatch::paged_attention(
            output,
            query,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            &metal_config,
        )
    }

    fn reshape_and_cache(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<()> {
        reject_u8(key_cache, value_cache)?;
        metal_dispatch::reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)
    }

    fn copy_blocks(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_mapping: &Tensor,
        numel_per_block: usize,
    ) -> Result<()> {
        reject_u8(key_cache, value_cache)?;
        metal_dispatch::copy_blocks(key_cache, value_cache, block_mapping, numel_per_block)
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
        metal_dispatch::gather_kv(
            key_cache,
            value_cache,
            block_table,
            ctx_lens,
            num_kv_heads,
            head_size,
            block_size,
            out_dtype,
        )
    }

    // ─── Quantized KV cache (Phase 22: int8 only) ───────────────────────

    /// Int8 only. K8V4 is experimental, never auto-selected, and stays
    /// CUDA/CPU only.
    fn supports_kv_quant(&self, mode: KvQuantMode) -> bool {
        mode == KvQuantMode::Int8
    }

    fn reshape_and_cache_quant(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        slot_mapping: &Tensor,
    ) -> Result<()> {
        metal_kv_quant::reshape_and_cache_int8(key, value, key_cache, value_cache, q, slot_mapping)
    }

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
        metal_kv_quant::paged_attention_int8(output, query, key_cache, value_cache, q, block_tables, context_lens, config)
    }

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
        metal_kv_quant::gather_kv_int8(
            key_cache,
            value_cache,
            q,
            block_table,
            ctx_lens,
            num_kv_heads,
            head_size,
            block_size,
            out_dtype,
        )
    }

    fn copy_blocks_quant(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        block_mapping: &Tensor,
    ) -> Result<()> {
        metal_kv_quant::copy_blocks_quant(key_cache, value_cache, q, block_mapping)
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
        metal_dispatch::allocate_kv_caches(num_layers, num_blocks, num_kv_heads, head_size, dtype, device)
    }
}
