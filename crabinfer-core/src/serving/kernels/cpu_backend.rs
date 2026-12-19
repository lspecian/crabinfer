//! CPU fallback backend for paged attention operations.
//!
//! Pure scalar Rust — no GPU required. Enables `cargo test` on Linux CI
//! and any platform without Metal or CUDA. Not performance-optimized.

use candle_core::{DType, Device, Result, Tensor, WithDType};

use super::backend::{KernelBackend, KvQuantLayer, PagedAttentionConfig};
use super::kv_quant_ref;
use crate::serving::quantization::KvQuantMode;
use super::BLOCK_SIZE;

/// CPU fallback implementing `KernelBackend` with scalar loops.
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

/// Float KV cache element types the CPU kernels read and write. Activations
/// are cast to the cache dtype at the attention boundary (as on CUDA), so
/// F32 activations may meet an F16/BF16 cache.
macro_rules! dispatch_cache_dtype {
    ($dtype:expr, $op:literal, |$t:ident| $body:expr) => {
        match $dtype {
            DType::F32 => { type $t = f32; $body }
            DType::F16 => { type $t = half::f16; $body }
            DType::BF16 => { type $t = half::bf16; $body }
            d => candle_core::bail!("{}: unsupported KV cache dtype {d:?}", $op),
        }
    };
}

impl KernelBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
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
        let gqa_ratio = num_heads / num_kv_heads;

        // Compute in F32 whatever the query/cache dtype (F16/BF16 caches hold
        // activations cast at the attention boundary). The caches are borrowed
        // in place and only the blocks in the block tables are read: copying
        // (or converting) the whole cache here made every layer of every
        // decode step O(num_blocks) (seconds per token with a RAM-sized cache).
        let q_data: Vec<f32> = query.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let bt_data: Vec<i32> = block_tables.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let cl_data: Vec<i32> = context_lens.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let geom = DecodeGeom {
            num_seqs,
            num_heads,
            num_kv_heads,
            head_size,
            gqa_ratio,
            max_blocks_per_seq: block_tables.dims()[1],
            // Key layout packing follows the cache element size.
            x: 16 / key_cache.dtype().size_in_bytes(),
            scale: config.scale,
        };
        let mut out_slice = vec![0f32; output.elem_count()];
        dispatch_cache_dtype!(key_cache.dtype(), "paged_attention", |T| {
            // SAFETY: single-threaded engine loop; nothing writes the caches
            // while this kernel runs (same contract as `cpu_slice_mut`).
            let (kc, vc) = unsafe { (cpu_slice_ref::<T>(key_cache)?, cpu_slice_ref::<T>(value_cache)?) };
            paged_attention_typed(&mut out_slice, &q_data, kc, vc, &bt_data, &cl_data, &geom)?;
        });

        // SAFETY: Single-threaded engine loop, output is freshly allocated by caller.
        dispatch_cache_dtype!(output.dtype(), "paged_attention output", |T| {
            let out = unsafe { cpu_slice_mut::<T>(output)? };
            for (o, &v) in out.iter_mut().zip(&out_slice) {
                *o = T::from_f64(v as f64);
            }
        });
        Ok(())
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

        // Key layout packing follows the cache element size.
        let dtype_bytes = key_cache.dtype().size_in_bytes();
        let x = 16 / dtype_bytes;

        let slots: Vec<i32> = slot_mapping.flatten_all()?.to_vec1()?;
        let k_data: Vec<f32> = key.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let v_data: Vec<f32> = value.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;

        dispatch_cache_dtype!(key_cache.dtype(), "reshape_and_cache", |T| {
            // SAFETY: Single-threaded engine loop, caches are only accessed here.
            let kc_data = unsafe { cpu_slice_mut::<T>(key_cache)? };
            let vc_data = unsafe { cpu_slice_mut::<T>(value_cache)? };
            write_kv_slots(&k_data, &v_data, kc_data, vc_data, &slots, num_tokens, num_heads, head_size, x);
        });
        Ok(())
    }


    fn copy_blocks(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_mapping: &Tensor,
        numel_per_block: usize,
    ) -> Result<()> {
        let mapping: Vec<i32> = block_mapping.flatten_all()?.to_vec1()?;
        let num_pairs = mapping.len() / 2;
        if num_pairs == 0 {
            return Ok(());
        }

        dispatch_cache_dtype!(key_cache.dtype(), "copy_blocks", |T| {
            // SAFETY: Single-threaded engine loop, caches are only accessed here.
            let kc_data = unsafe { cpu_slice_mut::<T>(key_cache)? };
            let vc_data = unsafe { cpu_slice_mut::<T>(value_cache)? };

            for i in 0..num_pairs {
                let src = mapping[i * 2] as usize;
                let dst = mapping[i * 2 + 1] as usize;
                let src_start = src * numel_per_block;
                let dst_start = dst * numel_per_block;
                kc_data.copy_within(src_start..src_start + numel_per_block, dst_start);
                vc_data.copy_within(src_start..src_start + numel_per_block, dst_start);
            }
        });

        Ok(())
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
        let bt: Vec<i32> = block_table.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let bt_stride = if block_table.rank() == 2 { block_table.dims()[1] } else { bt.len() };
        let spec = GatherSpec {
            bt: &bt,
            bt_stride,
            ctx_lens,
            num_kv_heads,
            head_size,
            block_size,
            x: 16 / key_cache.dtype().size_in_bytes(),
        };
        let (k, v) = match key_cache.dtype() {
            DType::F32 => gather_kv_typed::<f32>(key_cache, value_cache, &spec)?,
            DType::F16 => gather_kv_typed::<half::f16>(key_cache, value_cache, &spec)?,
            DType::BF16 => gather_kv_typed::<half::bf16>(key_cache, value_cache, &spec)?,
            d => candle_core::bail!("gather_kv: unsupported cache dtype {d:?}"),
        };
        Ok((k.to_dtype(out_dtype)?, v.to_dtype(out_dtype)?))
    }

    fn supports_kv_quant(&self, mode: KvQuantMode) -> bool {
        matches!(mode, KvQuantMode::Int8 | KvQuantMode::K8V4)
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
        let g = Int8Planes::check(self, "reshape_and_cache_quant", key_cache, value_cache, q)?;
        let (_, num_heads, head_size) = key.dims3()?;
        if num_heads != g.h || head_size != g.d {
            candle_core::bail!(
                "reshape_and_cache_quant: key [_, {num_heads}, {head_size}] does not match cache [_, {}, {}]",
                g.h, g.d
            );
        }
        let slots: Vec<i32> = slot_mapping.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let k: Vec<f32> = key.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let v: Vec<f32> = value.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        // SAFETY: single-threaded engine loop; the caches are only accessed here
        // (same contract as `cpu_slice_mut`).
        let (kc, vc, ks, vs) = unsafe {
            (
                cpu_slice_mut::<u8>(key_cache)?,
                cpu_slice_mut::<u8>(value_cache)?,
                cpu_slice_mut::<f32>(q.k_scale)?,
                cpu_slice_mut::<f32>(q.v_scale)?,
            )
        };
        let ksm = smooth_host(q, "reshape_and_cache_quant", g.h, g.d)?;
        if g.mode == KvQuantMode::K8V4 {
            kv_quant_ref::reshape_and_cache_k8v4(&k, &v, kc, vc, ks, vs, &slots, g.h, g.d, g.b, ksm.as_deref());
        } else {
            kv_quant_ref::reshape_and_cache_int8(&k, &v, kc, vc, ks, vs, &slots, g.h, g.d, g.b, ksm.as_deref());
        }
        Ok(())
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
        let g = Int8Planes::check(self, "paged_attention_quant", key_cache, value_cache, q)?;
        let (num_seqs, num_heads, head_size) = query.dims3()?;
        if head_size != g.d || config.num_kv_heads != g.h {
            candle_core::bail!("paged_attention_quant: query/config do not match the cache geometry");
        }
        let qv: Vec<f32> = query.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let bt: Vec<i32> = block_tables.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let cl: Vec<i32> = context_lens.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let geom = kv_quant_ref::Int8DecodeGeom {
            num_heads,
            num_kv_heads: g.h,
            head_size,
            block_size: g.b,
            bt_stride: block_tables.dims()[1],
            scale: config.scale,
        };
        let mut out = vec![0f32; num_seqs * num_heads * head_size];
        {
            // Borrowed in place: copying the planes made each call O(cache).
            // SAFETY: single-threaded engine loop (same contract as `cpu_slice_mut`).
            let (kc, vc, ks, vs) = unsafe {
                (
                    cpu_slice_ref::<u8>(key_cache)?,
                    cpu_slice_ref::<u8>(value_cache)?,
                    cpu_slice_ref::<f32>(q.k_scale)?,
                    cpu_slice_ref::<f32>(q.v_scale)?,
                )
            };
            let ksm = smooth_host(q, "paged_attention_quant", g.h, g.d)?;
            if g.mode == KvQuantMode::K8V4 {
                kv_quant_ref::paged_attention_k8v4(&mut out, &qv, kc, vc, ks, vs, &bt, &cl, &geom, ksm.as_deref());
            } else {
                kv_quant_ref::paged_attention_int8(&mut out, &qv, kc, vc, ks, vs, &bt, &cl, &geom, ksm.as_deref());
            }
        }
        // SAFETY: output is freshly allocated by the caller (as in paged_attention).
        unsafe {
            match output.dtype() {
                DType::F32 => cpu_slice_mut::<f32>(output)?[..out.len()].copy_from_slice(&out),
                DType::F16 => {
                    let o = cpu_slice_mut::<half::f16>(output)?;
                    for (d, s) in o.iter_mut().zip(&out) {
                        *d = half::f16::from_f32(*s);
                    }
                }
                DType::BF16 => {
                    let o = cpu_slice_mut::<half::bf16>(output)?;
                    for (d, s) in o.iter_mut().zip(&out) {
                        *d = half::bf16::from_f32(*s);
                    }
                }
                d => candle_core::bail!("paged_attention_quant: unsupported output dtype {d:?}"),
            }
        }
        Ok(())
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
        let g = Int8Planes::check(self, "gather_kv_quant", key_cache, value_cache, q)?;
        if (num_kv_heads, head_size, block_size) != (g.h, g.d, g.b) {
            candle_core::bail!("gather_kv_quant: arguments do not match the cache geometry");
        }
        let bt: Vec<i32> = block_table.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let bt_stride = if block_table.rank() == 2 { block_table.dims()[1] } else { bt.len() };
        let total: usize = ctx_lens.iter().sum();
        let (k, v) = {
            // Borrowed in place: copying the planes made each call O(cache).
            // SAFETY: single-threaded engine loop (same contract as `cpu_slice_mut`).
            let (kc, vc, ks, vs) = unsafe {
                (
                    cpu_slice_ref::<u8>(key_cache)?,
                    cpu_slice_ref::<u8>(value_cache)?,
                    cpu_slice_ref::<f32>(q.k_scale)?,
                    cpu_slice_ref::<f32>(q.v_scale)?,
                )
            };
            let ksm = smooth_host(q, "gather_kv_quant", g.h, g.d)?;
            if g.mode == KvQuantMode::K8V4 {
                kv_quant_ref::gather_k8v4(kc, vc, ks, vs, &bt, bt_stride, ctx_lens, g.h, g.d, g.b, ksm.as_deref())
            } else {
                kv_quant_ref::gather_int8(kc, vc, ks, vs, &bt, bt_stride, ctx_lens, g.h, g.d, g.b, ksm.as_deref())
            }
        };
        let dev = key_cache.device();
        // Casts below act on dequantized f32 values, never on the int8 cache.
        let k = Tensor::from_vec(k, (total, g.h, g.d), dev)?.to_dtype(out_dtype)?;
        let v = Tensor::from_vec(v, (total, g.h, g.d), dev)?.to_dtype(out_dtype)?;
        Ok((k, v))
    }

    fn copy_blocks_quant(
        &self,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
        block_mapping: &Tensor,
    ) -> Result<()> {
        let _ = Int8Planes::check(self, "copy_blocks_quant", key_cache, value_cache, q)?;
        let mapping: Vec<i32> = block_mapping.to_dtype(DType::I32)?.flatten_all()?.to_vec1()?;
        let num_blocks = key_cache.dims()[0];
        // Elements per block are per plane (k8v4's V and V-scale planes
        // differ from K's; for int8 all pairs are equal).
        let k_per_block = key_cache.elem_count() / num_blocks;
        let v_per_block = value_cache.elem_count() / num_blocks;
        let ks_per_block = q.k_scale.elem_count() / num_blocks;
        let vs_per_block = q.v_scale.elem_count() / num_blocks;
        // SAFETY: single-threaded engine loop (same contract as `cpu_f32_mut`).
        let (kc, vc, ks, vs) = unsafe {
            (
                cpu_slice_mut::<u8>(key_cache)?,
                cpu_slice_mut::<u8>(value_cache)?,
                cpu_slice_mut::<f32>(q.k_scale)?,
                cpu_slice_mut::<f32>(q.v_scale)?,
            )
        };
        for pair in mapping.chunks_exact(2) {
            let (src, dst) = (pair[0] as usize, pair[1] as usize);
            if src >= num_blocks || dst >= num_blocks {
                candle_core::bail!("copy_blocks_quant: block pair ({src}, {dst}) out of range ({num_blocks})");
            }
            kc.copy_within(src * k_per_block..(src + 1) * k_per_block, dst * k_per_block);
            vc.copy_within(src * v_per_block..(src + 1) * v_per_block, dst * v_per_block);
            ks.copy_within(src * ks_per_block..(src + 1) * ks_per_block, dst * ks_per_block);
            vs.copy_within(src * vs_per_block..(src + 1) * vs_per_block, dst * vs_per_block);
        }
        Ok(())
    }
}

/// Host-side description of a `gather_kv` request.
struct GatherSpec<'a> {
    bt: &'a [i32],
    bt_stride: usize,
    ctx_lens: &'a [usize],
    num_kv_heads: usize,
    head_size: usize,
    block_size: usize,
    x: usize,
}

/// Gather `[sum(ctx_lens), Hkv, D]` K/V from paged caches of element type `T`.
fn gather_kv_typed<T: candle_core::WithDType>(
    key_cache: &Tensor,
    value_cache: &Tensor,
    g: &GatherSpec<'_>,
) -> Result<(Tensor, Tensor)> {
    if !key_cache.is_contiguous() || !value_cache.is_contiguous() {
        candle_core::bail!("gather_kv: caches must be contiguous");
    }
    let total: usize = g.ctx_lens.iter().sum();
    let (hkv, d, bs, x) = (g.num_kv_heads, g.head_size, g.block_size, g.x);
    let mut k_out: Vec<T> = Vec::with_capacity(total * hkv * d);
    let mut v_out: Vec<T> = Vec::with_capacity(total * hkv * d);
    {
        let (kc_st, kc_lay) = key_cache.storage_and_layout();
        let (vc_st, vc_lay) = value_cache.storage_and_layout();
        // Only the blocks referenced are read; borrow without copying the cache.
        let kc = match &*kc_st {
            candle_core::Storage::Cpu(c) => &c.as_slice::<T>()?[kc_lay.start_offset()..],
            _ => candle_core::bail!("expected CPU tensor"),
        };
        let vc = match &*vc_st {
            candle_core::Storage::Cpu(c) => &c.as_slice::<T>()?[vc_lay.start_offset()..],
            _ => candle_core::bail!("expected CPU tensor"),
        };
        let head_stride = d * bs;
        let block_stride = hkv * head_stride;
        for (s, &ctx_len) in g.ctx_lens.iter().enumerate() {
            for t in 0..ctx_len {
                let blk = g.bt[s * g.bt_stride + t / bs] as usize;
                let off = t % bs;
                for h in 0..hkv {
                    let base = blk * block_stride + h * head_stride;
                    for dd in 0..d {
                        k_out.push(kc[base + (dd / x) * bs * x + off * x + dd % x]);
                    }
                    for dd in 0..d {
                        v_out.push(vc[base + dd * bs + off]);
                    }
                }
            }
        }
    }
    let dev = key_cache.device();
    Ok((
        Tensor::from_vec(k_out, (total, hkv, d), dev)?,
        Tensor::from_vec(v_out, (total, hkv, d), dev)?,
    ))
}

// ─── Int8 KV helpers (13-04) ──────────────────────────────────────────────

/// Validated geometry of an int8 or k8v4 cache layer: `(H, D, B)`.
struct Int8Planes {
    h: usize,
    d: usize,
    b: usize,
    /// `Int8` or `K8V4` (13-08).
    mode: KvQuantMode,
}

impl Int8Planes {
    fn check(
        be: &CpuBackend,
        op: &str,
        key_cache: &Tensor,
        value_cache: &Tensor,
        q: &KvQuantLayer,
    ) -> Result<Self> {
        if !matches!(q.mode, KvQuantMode::Int8 | KvQuantMode::K8V4) {
            candle_core::bail!("{op} ({}) not supported on {} backend", q.mode, be.name());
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
            return Self::check_k8v4(op, key_cache, value_cache, q);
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

    /// k8v4 planes: k `[N,H,D/16,B,16]`, v `[N,H,B,D/2]`, ks `[N,H,B]`,
    /// vs `[N,H,B,D/32]`; D % 32 == 0 and D <= 256.
    fn check_k8v4(op: &str, key_cache: &Tensor, value_cache: &Tensor, q: &KvQuantLayer) -> Result<Self> {
        let (n, h, b, half) = value_cache.dims4()?;
        let d = half * 2;
        if d == 0 || d % kv_quant_ref::V4_GROUP != 0 || d > 256 {
            candle_core::bail!("{op}: k8v4 requires head_size % 32 == 0 and head_size <= 256 (head_size = {d})");
        }
        if key_cache.dims() != [n, h, d / 16, b, 16]
            || q.k_scale.dims() != [n, h, b]
            || q.v_scale.dims() != [n, h, b, d / kv_quant_ref::V4_GROUP]
        {
            candle_core::bail!(
                "{op}: k8v4 plane shapes k {:?} v {:?} ks {:?} vs {:?} are inconsistent",
                key_cache.dims(), value_cache.dims(), q.k_scale.dims(), q.v_scale.dims()
            );
        }
        Ok(Self { h, d, b, mode: KvQuantMode::K8V4 })
    }
}

/// Host copy of the layer's K smoothing plane (`[H * D]`), if any.
fn smooth_host(q: &KvQuantLayer, op: &str, h: usize, d: usize) -> Result<Option<Vec<f32>>> {
    q.check_k_smooth(op, h, d)?.map(cpu_slice::<f32>).transpose()
}

/// Host copy of a CPU tensor's elements (no dtype conversion; the CPU path
/// favours simplicity over speed).
fn cpu_slice<T: candle_core::WithDType>(tensor: &Tensor) -> Result<Vec<T>> {
    tensor.flatten_all()?.to_vec1::<T>()
}

/// Mutable view of a CPU tensor's storage of element type `T`.
///
/// # Safety
/// Caller must ensure exclusive access to the tensor's data. This mirrors
/// GPU backends, which mutate buffer memory through shared tensor references
/// (kernel launches); candle's `storage_mut_and_layout` is pub(crate), and the
/// engine loop is single-threaded with caches outliving every operation.
unsafe fn cpu_slice_mut<T: candle_core::WithDType>(tensor: &Tensor) -> Result<&mut [T]> {
    let (storage, layout) = tensor.storage_and_layout();
    let offset = layout.start_offset();
    match &*storage {
        candle_core::Storage::Cpu(cpu_storage) => {
            let data = cpu_storage.as_slice::<T>()?;
            let ptr = data.as_ptr() as *mut T;
            let len = data.len() - offset;
            Ok(std::slice::from_raw_parts_mut(ptr.add(offset), len))
        }
        _ => candle_core::bail!("expected CPU tensor"),
    }
}

/// Shared view of a contiguous CPU tensor's storage of element type `T`
/// (from the layout's start offset), without copying.
///
/// # Safety
/// Nothing may write the tensor through `cpu_slice_mut` while the slice is
/// alive (single-threaded engine loop, as for `cpu_slice_mut`).
unsafe fn cpu_slice_ref<'a, T: candle_core::WithDType>(tensor: &'a Tensor) -> Result<&'a [T]> {
    if !tensor.is_contiguous() {
        candle_core::bail!("expected a contiguous CPU tensor");
    }
    let (storage, layout) = tensor.storage_and_layout();
    let offset = layout.start_offset();
    match &*storage {
        candle_core::Storage::Cpu(cpu_storage) => {
            let data = cpu_storage.as_slice::<T>()?;
            // The storage is owned by the tensor's Arc and outlives `tensor`.
            Ok(std::slice::from_raw_parts(data.as_ptr().add(offset), tensor.elem_count()))
        }
        _ => candle_core::bail!("expected CPU tensor"),
    }
}

/// Geometry of a float paged-attention decode call.
struct DecodeGeom {
    num_seqs: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_size: usize,
    gqa_ratio: usize,
    max_blocks_per_seq: usize,
    /// Key packing factor (16 bytes / cache element size).
    x: usize,
    scale: f32,
}

/// Decode attention over a paged float cache of element type `T`, reading
/// only the blocks named in the block tables (accumulates in F32).
fn paged_attention_typed<T: candle_core::WithDType>(
    out: &mut [f32],
    q_data: &[f32],
    kc: &[T],
    vc: &[T],
    bt: &[i32],
    cl: &[i32],
    g: &DecodeGeom,
) -> Result<()> {
    let (head_size, x) = (g.head_size, g.x);
    let vc_head_stride = head_size * BLOCK_SIZE;
    let vc_block_stride = g.num_kv_heads * vc_head_stride;
    let kc_head_stride = (head_size / x) * BLOCK_SIZE * x;
    let kc_block_stride = g.num_kv_heads * kc_head_stride;
    let mut k_row = vec![0f32; head_size];
    let mut scores = Vec::new();

    for seq in 0..g.num_seqs {
        let ctx_len = cl[seq] as usize;
        if ctx_len == 0 {
            continue;
        }
        let num_blocks_needed = ctx_len.div_ceil(BLOCK_SIZE);
        if num_blocks_needed > g.max_blocks_per_seq {
            candle_core::bail!("paged_attention: context {ctx_len} exceeds the block table ({} blocks)", g.max_blocks_per_seq);
        }
        let table = &bt[seq * g.max_blocks_per_seq..seq * g.max_blocks_per_seq + num_blocks_needed];
        if let Some(&b) = table.iter().find(|&&b| b < 0 || (b as usize + 1) * kc_block_stride > kc.len()) {
            candle_core::bail!("paged_attention: block {b} out of range");
        }

        for head in 0..g.num_heads {
            let kv_head = head / g.gqa_ratio;
            let q_offset = (seq * g.num_heads + head) * head_size;
            let q_vec = &q_data[q_offset..q_offset + head_size];

            scores.clear();
            for tok in 0..ctx_len {
                let physical_block = table[tok / BLOCK_SIZE] as usize;
                let block_offset = tok % BLOCK_SIZE;
                let base = physical_block * kc_block_stride + kv_head * kc_head_stride + block_offset * x;
                for (d, k) in k_row.iter_mut().enumerate() {
                    *k = kc[base + (d / x) * BLOCK_SIZE * x + d % x].to_f64() as f32;
                }
                let dot: f32 = q_vec.iter().zip(&k_row).map(|(a, b)| a * b).sum();
                scores.push(dot * g.scale);
            }

            // Softmax
            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exp_sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_score).exp();
                exp_sum += *s;
            }
            if exp_sum > 0.0 {
                for s in scores.iter_mut() {
                    *s /= exp_sum;
                }
            }

            // Weighted sum of values
            let o = &mut out[q_offset..q_offset + head_size];
            for (tok, &weight) in scores.iter().enumerate() {
                let physical_block = table[tok / BLOCK_SIZE] as usize;
                let base = physical_block * vc_block_stride + kv_head * vc_head_stride + tok % BLOCK_SIZE;
                for (d, od) in o.iter_mut().enumerate() {
                    *od += weight * vc[base + d * BLOCK_SIZE].to_f64() as f32;
                }
            }
        }
    }
    Ok(())
}

/// Scatter `[num_tokens, num_heads, head_size]` K/V (as F32) into a paged
/// cache of element type `T` at `slots`.
#[allow(clippy::too_many_arguments)]
fn write_kv_slots<T: candle_core::WithDType>(
    k_data: &[f32],
    v_data: &[f32],
    kc_data: &mut [T],
    vc_data: &mut [T],
    slots: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_size: usize,
    x: usize,
) {
    let kc_head_stride = (head_size / x) * BLOCK_SIZE * x;
    let kc_block_stride = num_heads * kc_head_stride;
    let vc_head_stride = head_size * BLOCK_SIZE;
    let vc_block_stride = num_heads * vc_head_stride;

    for token in 0..num_tokens {
        let slot = slots[token] as usize;
        let block_idx = slot / BLOCK_SIZE;
        let block_offset = slot % BLOCK_SIZE;

        for head in 0..num_heads {
            let src_offset = (token * num_heads + head) * head_size;

            for d in 0..head_size {
                let d_outer = d / x;
                let d_inner = d % x;
                let kc_idx = block_idx * kc_block_stride
                    + head * kc_head_stride
                    + d_outer * BLOCK_SIZE * x
                    + block_offset * x
                    + d_inner;
                kc_data[kc_idx] = T::from_f64(k_data[src_offset + d] as f64);
            }

            for d in 0..head_size {
                let vc_idx = block_idx * vc_block_stride
                    + head * vc_head_stride
                    + d * BLOCK_SIZE
                    + block_offset;
                vc_data[vc_idx] = T::from_f64(v_data[src_offset + d] as f64);
            }
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    fn make_cpu_backend() -> CpuBackend {
        CpuBackend::new()
    }

    #[test]
    fn test_cpu_backend_name() {
        let b = make_cpu_backend();
        assert_eq!(b.name(), "cpu");
    }

    #[test]
    fn test_allocate_kv_caches() {
        let b = make_cpu_backend();
        let (kc, vc) = b
            .allocate_kv_caches(2, 4, 8, 128, DType::F32, &Device::Cpu)
            .unwrap();
        assert_eq!(kc.len(), 2);
        assert_eq!(vc.len(), 2);
        assert_eq!(kc[0].dims(), &[4, 8, 32, BLOCK_SIZE, 4]);
        assert_eq!(vc[0].dims(), &[4, 8, 128, BLOCK_SIZE]);
    }

    #[test]
    fn test_reshape_and_cache_single_token() {
        let b = make_cpu_backend();
        let num_blocks = 2;
        let num_kv_heads = 2;
        let head_size = 8;
        let dtype = DType::F32;
        let dev = &Device::Cpu;

        let (kc, vc) = b
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, dev)
            .unwrap();

        let key = Tensor::ones((1, num_kv_heads, head_size), dtype, dev).unwrap();
        let value = Tensor::ones((1, num_kv_heads, head_size), dtype, dev).unwrap();
        let slot_mapping = Tensor::new(&[3i32], dev).unwrap();

        b.reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        let vc_data: Vec<f32> = vc[0].flatten_all().unwrap().to_vec1().unwrap();
        let idx = 3; // block=0, head=0, d=0, offset=3
        assert_eq!(vc_data[idx], 1.0);
    }

    #[test]
    fn test_paged_attention_single_seq() {
        let b = make_cpu_backend();
        let num_blocks = 2;
        let num_kv_heads = 1;
        let num_heads = 1;
        let head_size = 4;
        let dtype = DType::F32;
        let dev = &Device::Cpu;

        let (kc, vc) = b
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, dev)
            .unwrap();

        let key = Tensor::new(&[[[1.0f32, 0.0, 0.0, 0.0]], [[0.0f32, 1.0, 0.0, 0.0]]], dev)
            .unwrap();
        let value = Tensor::new(&[[[1.0f32, 0.0, 0.0, 0.0]], [[0.0f32, 0.0, 1.0, 0.0]]], dev)
            .unwrap();
        let slot_mapping = Tensor::new(&[0i32, 1], dev).unwrap();
        b.reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        let query = Tensor::new(&[[[0.0f32, 1.0, 0.0, 0.0]]], dev).unwrap();
        let output = Tensor::zeros((1, num_heads, head_size), dtype, dev).unwrap();
        let block_tables = Tensor::new(&[[0i32]], dev).unwrap();
        let context_lens = Tensor::new(&[2i32], dev).unwrap();

        let config = PagedAttentionConfig {
            head_size,
            num_kv_heads,
            scale: 1.0 / (head_size as f32).sqrt(),
            max_context_len: 2,
        };

        b.paged_attention(
            &output, &query, &kc[0], &vc[0], &block_tables, &context_lens, &config,
        )
        .unwrap();

        let out_data: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            out_data[2] > out_data[0],
            "second token should dominate: {:?}",
            out_data
        );
    }

    #[test]
    fn test_copy_blocks() {
        let b = make_cpu_backend();
        let num_blocks = 4;
        let num_kv_heads = 1;
        let head_size = 4;
        let dtype = DType::F32;
        let dev = &Device::Cpu;

        let (kc, vc) = b
            .allocate_kv_caches(1, num_blocks, num_kv_heads, head_size, dtype, dev)
            .unwrap();

        let key = Tensor::ones((1, num_kv_heads, head_size), dtype, dev).unwrap();
        let value = Tensor::ones((1, num_kv_heads, head_size), dtype, dev).unwrap();
        let slot_mapping = Tensor::new(&[0i32], dev).unwrap();
        b.reshape_and_cache(&key, &value, &kc[0], &vc[0], &slot_mapping)
            .unwrap();

        let x = 16 / dtype.size_in_bytes();
        let numel_per_block = num_kv_heads * (head_size / x) * BLOCK_SIZE * x;
        let block_mapping = Tensor::new(&[0i32, 2], dev).unwrap();
        b.copy_blocks(&kc[0], &vc[0], &block_mapping, numel_per_block)
            .unwrap();

        let kc_data: Vec<f32> = kc[0].flatten_all().unwrap().to_vec1().unwrap();
        for i in 0..numel_per_block {
            assert_eq!(
                kc_data[i],
                kc_data[2 * numel_per_block + i],
                "key cache mismatch at offset {i}"
            );
        }
    }

    // ─── Fused kernel tests ──────────────────────────────────────────────

    /// Regression: half-precision caches (F32 activations cast to the cache
    /// dtype at the attention boundary, as on CUDA) must work on CPU:
    /// write, decode attention and block copy, matching an F32 cache.
    #[test]
    fn half_kv_cache_matches_f32() {
        let b = make_cpu_backend();
        let dev = &Device::Cpu;
        let (blocks, hkv, nh, d, n) = (3usize, 2usize, 4usize, 16usize, 20usize);
        let k = (Tensor::arange(0f32, (n * hkv * d) as f32, dev).unwrap() * 0.013).unwrap().sin().unwrap()
            .reshape((n, hkv, d)).unwrap();
        let v = (Tensor::arange(0f32, (n * hkv * d) as f32, dev).unwrap() * 0.029).unwrap().cos().unwrap()
            .reshape((n, hkv, d)).unwrap();
        let q = (Tensor::arange(0f32, (nh * d) as f32, dev).unwrap() * 0.07).unwrap().sin().unwrap()
            .reshape((1, nh, d)).unwrap();
        let slots: Vec<i32> = (0..n as i32).collect();
        let slots = Tensor::new(slots.as_slice(), dev).unwrap();
        let bt = Tensor::new(&[[0i32, 1]], dev).unwrap();
        let cl = Tensor::new(&[n as i32], dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: hkv, scale: 0.25, max_context_len: n };

        let run = |dt: DType| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let (kc, vc) = b.allocate_kv_caches(1, blocks, hkv, d, dt, dev)?;
            b.reshape_and_cache(&k.to_dtype(dt)?, &v.to_dtype(dt)?, &kc[0], &vc[0], &slots)?;
            let qc = q.to_dtype(dt)?;
            let out = Tensor::zeros((1, nh, d), dt, dev)?;
            b.paged_attention(&out, &qc, &kc[0], &vc[0], &bt, &cl, &cfg)?;
            // Copy block 1 -> 2; block 2 must then equal block 1.
            let numel = kc[0].elem_count() / blocks;
            b.copy_blocks(&kc[0], &vc[0], &Tensor::new(&[1i32, 2], dev)?, numel)?;
            let k1 = kc[0].get(1)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let k2 = kc[0].get(2)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let v1 = vc[0].get(1)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let v2 = vc[0].get(2)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(k1, k2, "{dt:?}: key block copy");
            assert_eq!(v1, v2, "{dt:?}: value block copy");
            // gather_kv reads back what reshape_and_cache wrote.
            let (gk, _) = b.gather_kv(&kc[0], &vc[0], &bt, &[n], hkv, d, BLOCK_SIZE, DType::F32)?;
            Ok((out.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?, gk.flatten_all()?.to_vec1()?, k1))
        };
        let (want, want_k, _) = run(DType::F32).unwrap();
        for dt in [DType::F16, DType::BF16] {
            let (got, got_k, _) = run(dt).unwrap_or_else(|e| panic!("{dt:?} cache: {e}"));
            let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff < 2e-2, "{dt:?}: attention max|diff| {diff}");
            let kd = got_k.iter().zip(&want_k).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(kd < 1e-2, "{dt:?}: gathered K max|diff| {kd}");
        }
    }

    /// Regression (Bug E): decode attention must read only the blocks in the
    /// block table, not copy/convert the whole cache per call. A RAM-sized
    /// CPU cache (21k blocks x 24 layers for Qwen2.5-0.5B) made that ~5 s per
    /// token. A 1-token context over a 512 MiB cache must cost the same as
    /// over a 2-block cache: a full copy takes >100 ms even in release, the
    /// fixed kernel well under a millisecond (best of 3, 50 ms bound).
    #[test]
    fn paged_attention_cost_is_independent_of_cache_size() {
        let b = make_cpu_backend();
        let dev = &Device::Cpu;
        let (hkv, nh, d) = (2usize, 4usize, 64usize);
        let k = Tensor::ones((1, hkv, d), DType::F32, dev).unwrap();
        let v = (Tensor::ones((1, hkv, d), DType::F32, dev).unwrap() * 0.5).unwrap();
        let q = Tensor::ones((1, nh, d), DType::F32, dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: hkv, scale: 0.125, max_context_len: 1 };
        let run = |blocks: usize| -> (Vec<f32>, std::time::Duration) {
            // F32 zeros are calloc'd: the big cache costs no time until read.
            let (kc, vc) = b.allocate_kv_caches(1, blocks, hkv, d, DType::F32, dev).unwrap();
            let last = (blocks - 1) as i32;
            let slot = Tensor::new(&[last * BLOCK_SIZE as i32], dev).unwrap();
            b.reshape_and_cache(&k, &v, &kc[0], &vc[0], &slot).unwrap();
            let bt = Tensor::new(&[[last]], dev).unwrap();
            let cl = Tensor::new(&[1i32], dev).unwrap();
            let out = Tensor::zeros((1, nh, d), DType::F32, dev).unwrap();
            let mut best = std::time::Duration::MAX;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                b.paged_attention(&out, &q, &kc[0], &vc[0], &bt, &cl, &cfg).unwrap();
                best = best.min(t.elapsed());
            }
            (out.flatten_all().unwrap().to_vec1().unwrap(), best)
        };
        let (small, _) = run(2);
        let (big, t_big) = run(32 * 1024);
        assert_eq!(small, big, "attention output must not depend on unrelated blocks");
        assert!(small.iter().all(|&o| (o - 0.5).abs() < 1e-6), "{small:?}");
        assert!(
            t_big < std::time::Duration::from_millis(50),
            "paged_attention over a 32k-block cache took {t_big:?}: the kernel is O(cache), not O(context)"
        );
    }

    #[test]
    fn test_fused_silu_mul_shape() {
        let b = make_cpu_backend();
        let gate = Tensor::randn(0f32, 1.0, (4, 128), &Device::Cpu).unwrap();
        let up = Tensor::randn(0f32, 1.0, (4, 128), &Device::Cpu).unwrap();
        let result = b.fused_silu_mul(&gate, &up).unwrap();
        assert_eq!(result.dims(), &[4, 128]);
    }

    #[test]
    fn test_fused_silu_mul_values() {
        let b = make_cpu_backend();
        let gate = Tensor::new(&[[1.0f32, -1.0, 0.0, 2.0]], &Device::Cpu).unwrap();
        let up = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0]], &Device::Cpu).unwrap();
        let result = b.fused_silu_mul(&gate, &up).unwrap();
        let data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();

        // silu(x) = x * sigmoid(x)
        // silu(1.0) = 1.0 * 0.7311 = 0.7311
        // silu(-1.0) = -1.0 * 0.2689 = -0.2689
        // silu(0.0) = 0.0
        // silu(2.0) = 2.0 * 0.8808 = 1.7616
        assert!((data[0] - 0.7311).abs() < 0.01, "silu(1)={}", data[0]);
        assert!((data[1] - (-0.2689)).abs() < 0.01, "silu(-1)={}", data[1]);
        assert!(data[2].abs() < 0.001, "silu(0)={}", data[2]);
        assert!((data[3] - 1.7616).abs() < 0.01, "silu(2)={}", data[3]);
    }

    #[test]
    fn test_fused_silu_mul_matches_unfused() {
        let b = make_cpu_backend();
        let gate = Tensor::randn(0f32, 1.0, (8, 64), &Device::Cpu).unwrap();
        let up = Tensor::randn(0f32, 1.0, (8, 64), &Device::Cpu).unwrap();

        // Fused path
        let fused = b.fused_silu_mul(&gate, &up).unwrap();

        // Unfused reference
        let silu_gate = candle_nn::ops::silu(&gate).unwrap();
        let unfused = (silu_gate * &up).unwrap();

        let fused_data: Vec<f32> = fused.flatten_all().unwrap().to_vec1().unwrap();
        let unfused_data: Vec<f32> = unfused.flatten_all().unwrap().to_vec1().unwrap();
        for (i, (f, u)) in fused_data.iter().zip(unfused_data.iter()).enumerate() {
            assert!(
                (f - u).abs() < 1e-5,
                "mismatch at {i}: fused={f}, unfused={u}"
            );
        }
    }

    #[test]
    fn test_fused_rope_shape() {
        let b = make_cpu_backend();
        let total_tokens = 4;
        let num_heads = 8;
        let head_size = 64;
        let rope_dim = 64;

        let x = Tensor::randn(0f32, 1.0, (total_tokens, num_heads, head_size), &Device::Cpu).unwrap();
        let positions = Tensor::new(&[0u32, 1, 2, 3], &Device::Cpu).unwrap();

        let (cos, sin) = crate::serving::models::attention::precompute_rope(
            rope_dim, 10000.0, 128, &Device::Cpu,
        ).unwrap();

        let result = b.fused_rope(&x, &positions, &cos, &sin, num_heads, head_size, rope_dim, crate::serving::kernels::RopeStyle::Neox).unwrap();
        assert_eq!(result.dims(), &[total_tokens, num_heads, head_size]);
    }

    #[test]
    fn test_fused_rope_position_zero_is_identity() {
        // At position 0, cos=1 sin=0, so RoPE should be close to identity
        let b = make_cpu_backend();
        let num_heads = 2;
        let head_size = 4;
        let rope_dim = 4;

        let x = Tensor::new(&[[[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]], &Device::Cpu).unwrap();
        let positions = Tensor::new(&[0u32], &Device::Cpu).unwrap();

        let (cos, sin) = crate::serving::models::attention::precompute_rope(
            rope_dim, 10000.0, 128, &Device::Cpu,
        ).unwrap();

        let result = b.fused_rope(&x, &positions, &cos, &sin, num_heads, head_size, rope_dim, crate::serving::kernels::RopeStyle::Neox).unwrap();
        let result_data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        let x_data: Vec<f32> = x.flatten_all().unwrap().to_vec1().unwrap();

        // At position 0, cos(0)=1, sin(0)=0, so output should equal input
        for (i, (r, orig)) in result_data.iter().zip(x_data.iter()).enumerate() {
            assert!(
                (r - orig).abs() < 1e-4,
                "pos-0 identity failed at {i}: got {r}, expected {orig}"
            );
        }
    }

    // ── Fused RMSNorm tests ────────────────────────────────────────────

    #[test]
    fn test_fused_rmsnorm_shape() {
        let b = make_cpu_backend();
        let x = Tensor::randn(0f32, 1.0, (4, 64), &Device::Cpu).unwrap();
        let weight = Tensor::ones(64, DType::F32, &Device::Cpu).unwrap();
        let result = b.fused_rmsnorm(&x, &weight, 1e-5).unwrap();
        assert_eq!(result.dims(), &[4, 64]);
    }

    #[test]
    fn test_fused_rmsnorm_values() {
        let b = make_cpu_backend();
        // [1, 4] with values [2, 2, 2, 2], weight = [1, 1, 1, 1]
        // RMS = sqrt(mean(4,4,4,4) + eps) = sqrt(4 + eps) ≈ 2
        // output = x / rms * weight ≈ [1, 1, 1, 1]
        let x = Tensor::new(&[[2.0f32, 2.0, 2.0, 2.0]], &Device::Cpu).unwrap();
        let weight = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
        let result = b.fused_rmsnorm(&x, &weight, 1e-6).unwrap();
        let data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        for v in &data {
            assert!((v - 1.0).abs() < 1e-4, "expected ~1.0, got {v}");
        }
    }

    #[test]
    fn test_fused_rmsnorm_matches_candle() {
        let b = make_cpu_backend();
        let x = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();
        let weight = Tensor::randn(0f32, 1.0, 128, &Device::Cpu).unwrap();
        let eps = 1e-5f32;

        let fused = b.fused_rmsnorm(&x, &weight, eps).unwrap();
        let reference = candle_nn::ops::rms_norm(&x, &weight, eps).unwrap();

        let diff = (&fused - &reference).unwrap().abs().unwrap();
        let max_diff: f32 = diff.max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(max_diff < 1e-5, "fused vs candle max_diff={max_diff}");
    }

    #[test]
    fn test_fused_rope_different_positions_differ() {
        let b = make_cpu_backend();
        let num_heads = 2;
        let head_size = 4;
        let rope_dim = 4;

        let x = Tensor::ones((2, num_heads, head_size), DType::F32, &Device::Cpu).unwrap();
        let positions = Tensor::new(&[0u32, 10], &Device::Cpu).unwrap();

        let (cos, sin) = crate::serving::models::attention::precompute_rope(
            rope_dim, 10000.0, 128, &Device::Cpu,
        ).unwrap();

        let result = b.fused_rope(&x, &positions, &cos, &sin, num_heads, head_size, rope_dim, crate::serving::kernels::RopeStyle::Neox).unwrap();
        let data: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();

        // Token at position 0 and position 10 should produce different outputs
        let tok0: Vec<f32> = data[..num_heads * head_size].to_vec();
        let tok1: Vec<f32> = data[num_heads * head_size..].to_vec();
        let differs = tok0.iter().zip(tok1.iter()).any(|(a, b)| (a - b).abs() > 1e-4);
        assert!(differs, "different positions should produce different RoPE outputs");
    }

    #[test]
    fn test_fused_add_rmsnorm_shape() {
        let b = make_cpu_backend();
        let x = Tensor::randn(0f32, 1.0, (4, 64), &Device::Cpu).unwrap();
        let residual = Tensor::randn(0f32, 1.0, (4, 64), &Device::Cpu).unwrap();
        let weight = Tensor::ones(64, DType::F32, &Device::Cpu).unwrap();
        let (normed, x_out) = b.fused_add_rmsnorm(&x, &residual, &weight, 1e-5).unwrap();
        assert_eq!(normed.dims(), &[4, 64]);
        assert_eq!(x_out.dims(), &[4, 64]);
    }

    #[test]
    fn test_fused_add_rmsnorm_values() {
        let b = make_cpu_backend();
        let x = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0]], &Device::Cpu).unwrap();
        let residual = Tensor::new(&[[1.0f32, 1.0, 1.0, 1.0]], &Device::Cpu).unwrap();
        let weight = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
        let (normed, x_out) = b.fused_add_rmsnorm(&x, &residual, &weight, 1e-6).unwrap();
        // x_out = [2,2,2,2]
        let x_data: Vec<f32> = x_out.flatten_all().unwrap().to_vec1().unwrap();
        for v in &x_data {
            assert!((v - 2.0).abs() < 1e-4, "expected ~2.0, got {v}");
        }
        // rmsnorm([2,2,2,2]) = [1,1,1,1] with weight=1
        let n_data: Vec<f32> = normed.flatten_all().unwrap().to_vec1().unwrap();
        for v in &n_data {
            assert!((v - 1.0).abs() < 1e-4, "expected ~1.0, got {v}");
        }
    }

    #[test]
    fn test_fused_add_rmsnorm_matches_unfused() {
        let b = make_cpu_backend();
        let x = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();
        let residual = Tensor::randn(0f32, 1.0, (8, 128), &Device::Cpu).unwrap();
        let weight = Tensor::randn(0f32, 1.0, 128, &Device::Cpu).unwrap();
        let eps = 1e-5f32;

        let (fused_norm, fused_x) = b.fused_add_rmsnorm(&x, &residual, &weight, eps).unwrap();

        // Reference: separate add + rmsnorm
        let ref_x = (&x + &residual).unwrap();
        let ref_norm = candle_nn::ops::rms_norm(&ref_x, &weight, eps).unwrap();

        let x_diff: f32 = (&fused_x - &ref_x).unwrap().abs().unwrap()
            .max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(x_diff < 1e-5, "x_out diff={x_diff}");

        let n_diff: f32 = (&fused_norm - &ref_norm).unwrap().abs().unwrap()
            .max(0).unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(n_diff < 1e-5, "normed diff={n_diff}");
    }

    // ─── gather_kv (13-01) ──────────────────────────────────────────────

    /// Write distinct K/V per token through `reshape_and_cache` into a
    /// shuffled block table, gather each sequence's context back and compare
    /// exactly.
    #[test]
    fn gather_kv_cpu_matches_written_tokens() {
        let b = make_cpu_backend();
        let dev = &Device::Cpu;
        let (hkv, hs) = (2usize, 8usize);
        let ctx_lens = [17usize, 40, 1];
        let max_blocks = 3usize;
        // Shuffled physical blocks per sequence (padding with 0 is unused).
        let table: [[i32; 3]; 3] = [[7, 2, 0], [4, 9, 1], [5, 0, 0]];
        let (kc, vc) = b.allocate_kv_caches(1, 10, hkv, hs, DType::F32, dev).unwrap();
        let mut want_k = Vec::new();
        let mut want_v = Vec::new();
        for (s, &n) in ctx_lens.iter().enumerate() {
            let k: Vec<f32> = (0..n * hkv * hs).map(|i| (s * 10_000 + i) as f32).collect();
            let v: Vec<f32> = k.iter().map(|x| -x - 0.5).collect();
            let slots: Vec<i32> = (0..n)
                .map(|t| table[s][t / BLOCK_SIZE] * BLOCK_SIZE as i32 + (t % BLOCK_SIZE) as i32)
                .collect();
            let kt = Tensor::from_vec(k.clone(), (n, hkv, hs), dev).unwrap();
            let vt = Tensor::from_vec(v.clone(), (n, hkv, hs), dev).unwrap();
            let sm = Tensor::new(slots.as_slice(), dev).unwrap();
            b.reshape_and_cache(&kt, &vt, &kc[0], &vc[0], &sm).unwrap();
            want_k.extend(k);
            want_v.extend(v);
        }
        let flat: Vec<i32> = table.iter().flatten().copied().collect();
        let bt = Tensor::from_vec(flat, (3, max_blocks), dev).unwrap();
        let (k, v) = b
            .gather_kv(&kc[0], &vc[0], &bt, &ctx_lens, hkv, hs, BLOCK_SIZE, DType::F32)
            .unwrap();
        assert_eq!(k.dims(), &[58, hkv, hs]);
        assert_eq!(v.dims(), &[58, hkv, hs]);
        let gk: Vec<f32> = k.flatten_all().unwrap().to_vec1().unwrap();
        let gv: Vec<f32> = v.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(gk, want_k);
        assert_eq!(gv, want_v);

        // out_dtype cast and empty contexts
        let (k16, _) = b
            .gather_kv(&kc[0], &vc[0], &bt, &[0, 2, 0], hkv, hs, BLOCK_SIZE, DType::BF16)
            .unwrap();
        assert_eq!(k16.dtype(), DType::BF16);
        assert_eq!(k16.dims(), &[2, hkv, hs]);
    }
}
