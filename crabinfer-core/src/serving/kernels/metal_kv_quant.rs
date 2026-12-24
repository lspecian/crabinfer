//! Metal int8 KV-cache kernels (Phase 22, MKV-01): quantize-on-write,
//! decode attention over int8 pages, dequantizing gather and quant
//! copy_blocks. Shader: `kv_quant_int8.metal`; CPU oracle: `kv_quant_ref.rs`.
//!
//! The library is compiled with its own options and pipeline cache: fast
//! math OFF. Under fast math the compiler may assume there are no NaN/Inf
//! values and fold away `isnan` in the sanitize step and the +-Inf clamp, and
//! it may use approximate division. Either changes codes and scales relative
//! to the CPU reference, which the write and gather paths match bit for bit.
//! (`metal_dispatch`'s cache compiles with candle's defaults, fast math on.)
//!
//! Only `KvQuantMode::Int8` is implemented. K8V4 stays CUDA/CPU only.

use candle_core::{DType, Device, Result, Tensor};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use objc2_metal::{MTLCompileOptions, MTLSize};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use super::backend::{KvQuantLayer, PagedAttentionConfig};
use super::BLOCK_SIZE;
use crate::serving::quantization::KvQuantMode;

const SOURCE: &str = include_str!("kv_quant_int8.metal");

/// Threads per threadgroup of `reshape_and_cache_int8_*` (4 simdgroups; the
/// shader's KVQ_WRITE_THREADS).
const WRITE_THREADS: usize = 128;
/// Threads per threadgroup of `paged_attention_int8_*` (8 simdgroups).
const DECODE_THREADS: usize = 256;

// ─── Pipeline cache (own library, fast math off) ─────────────────────────

static PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

fn pipeline(device: &candle_metal_kernels::metal::Device, name: &str) -> Result<ComputePipeline> {
    let cache = PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let r = cache.read().map_err(|e| candle_core::Error::Msg(format!("int8 pipeline cache poisoned: {e}")))?;
        if let Some(p) = r.get(name) {
            return Ok(p.clone());
        }
    }
    let opts = MTLCompileOptions::new();
    // Fast math off. `setFastMathEnabled` is honoured on every macOS / iOS
    // version we run on; `setMathMode(Safe)` needs macOS 15 / iOS 18 and a
    // runtime availability check (objc2's `available!`, not a direct
    // dependency here). Divisions are precise::divide in the shader anyway.
    #[allow(deprecated)]
    opts.setFastMathEnabled(false);
    let library = device
        .new_library_with_source(SOURCE, Some(&opts))
        .map_err(|e| candle_core::Error::Msg(format!("Metal int8 KV shader compilation failed: {e}")))?;
    let function = library
        .get_function(name, None)
        .map_err(|e| candle_core::Error::Msg(format!("Metal function '{name}' not found: {e}")))?;
    let p = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|e| candle_core::Error::Msg(format!("Metal pipeline creation failed for '{name}': {e}")))?;
    let mut w = cache.write().map_err(|e| candle_core::Error::Msg(format!("int8 pipeline cache poisoned: {e}")))?;
    w.insert(name.to_string(), p.clone());
    Ok(p)
}

fn metal_device(t: &Tensor) -> Result<candle_core::MetalDevice> {
    match t.device() {
        Device::Metal(d) => Ok(d.clone()),
        _ => candle_core::bail!("expected Metal tensor"),
    }
}

/// Inline scalar at `index` (copy of metal_dispatch's helper).
fn set_bytes<T>(encoder: &ComputeCommandEncoder, index: usize, data: &T) {
    encoder.set_bytes(index, data);
}

/// Metal buffer and byte offset of a tensor. Keep `$guard` alive while the
/// buffer is bound.
macro_rules! buf {
    ($t:expr, $guard:ident) => {{
        let (st, lay) = &$guard;
        let b = match &**st {
            candle_core::Storage::Metal(s) => s.buffer(),
            _ => candle_core::bail!("expected Metal storage"),
        };
        (b, lay.start_offset() * $t.dtype().size_in_bytes())
    }};
}

// ─── Geometry checks ─────────────────────────────────────────────────────

/// Validated geometry `(H, D, B)` of an int8 cache layer on Metal (mirrors
/// `cuda_backend.rs::Int8Geom::check`, Int8 only).
pub(crate) struct Int8Geom {
    pub h: usize,
    pub d: usize,
    pub b: usize,
}

impl Int8Geom {
    pub(crate) fn check(op: &str, key_cache: &Tensor, value_cache: &Tensor, q: &KvQuantLayer) -> Result<Self> {
        match q.mode {
            KvQuantMode::Int8 => {}
            KvQuantMode::K8V4 => candle_core::bail!("{op}: k8v4 KV is not implemented on Metal; use --kv int8"),
            KvQuantMode::None => candle_core::bail!("{op} (none) not supported on metal backend"),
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
            if !matches!(t.device(), Device::Metal(_)) || !t.device().same_device(key_cache.device()) {
                candle_core::bail!("{op}: caches and scales must be on the same Metal device");
            }
        }
        let (n, h, d, b) = value_cache.dims4()?;
        if key_cache.dims() != [n, h, d / 16, b, 16] || q.k_scale.dims() != [n, h, b] || q.v_scale.dims() != [n, h, b] {
            candle_core::bail!(
                "{op}: int8 plane shapes k {:?} v {:?} ks {:?} vs {:?} are inconsistent",
                key_cache.dims(),
                value_cache.dims(),
                q.k_scale.dims(),
                q.v_scale.dims()
            );
        }
        if d % 16 != 0 || !(16..=256).contains(&d) {
            candle_core::bail!("{op}: Metal int8 KV needs head_size % 16 == 0 and 16 <= head_size <= 256 (head_size = {d})");
        }
        if b != BLOCK_SIZE {
            candle_core::bail!("{op}: block size {b} != {BLOCK_SIZE}");
        }
        q.check_k_smooth(op, h, d)?;
        Ok(Self { h, d, b })
    }
}

/// `"float"` / `"half"` kernel suffix for an activation dtype.
fn suffix(op: &str, dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("float"),
        DType::F16 => Ok("half"),
        d => candle_core::bail!("{op}: unsupported dtype {d:?} on Metal (F32/F16 only)"),
    }
}

/// Contiguous I32 copy of an index tensor on its device (never read back).
fn i32_contiguous(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::I32 {
        t.contiguous()
    } else {
        t.to_dtype(DType::I32)?.contiguous()
    }
}

// ─── reshape_and_cache (quantize-on-write) ───────────────────────────────

/// Quantize `key` / `value` `[T, H, D]` (F32 or F16) into the int8 planes at
/// `slot_mapping` (I32; `< 0` = padding, skipped).
///
/// BF16 activations (BF16-on-disk safetensors keep BF16 weights on Metal, see
/// `safetensors_loader::load_tensor`) are widened to F32 first. BF16 -> F32 is
/// exact and the kernel quantizes in f32, so the codes and scales are those of
/// the CPU reference over the same BF16 values.
pub(crate) fn reshape_and_cache_int8(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    q: &KvQuantLayer,
    slot_mapping: &Tensor,
) -> Result<()> {
    const OP: &str = "reshape_and_cache_quant";
    if key.dtype() == DType::BF16 && value.dtype() == DType::BF16 {
        let (k32, v32) = (key.to_dtype(DType::F32)?, value.to_dtype(DType::F32)?);
        return reshape_and_cache_int8(&k32, &v32, key_cache, value_cache, q, slot_mapping);
    }
    let g = Int8Geom::check(OP, key_cache, value_cache, q)?;
    let (num_tokens, num_heads, head_size) = key.dims3()?;
    if num_heads != g.h || head_size != g.d || value.dims() != key.dims() {
        candle_core::bail!(
            "{OP}: key {:?} / value {:?} do not match cache [_, {}, {}]",
            key.dims(),
            value.dims(),
            g.h,
            g.d
        );
    }
    if key.dtype() != value.dtype() {
        candle_core::bail!("{OP}: key/value dtypes differ");
    }
    if slot_mapping.dims1()? != num_tokens {
        candle_core::bail!("{OP}: slot_mapping has {} entries for {num_tokens} tokens", slot_mapping.dims1()?);
    }
    let name = format!("reshape_and_cache_int8_{}", suffix(OP, key.dtype())?);
    if num_tokens == 0 {
        return Ok(());
    }
    let key = key.contiguous()?;
    let value = value.contiguous()?;
    let slot_mapping = i32_contiguous(slot_mapping)?;
    let device = metal_device(key_cache)?;
    for t in [&key, &value, &slot_mapping] {
        if !t.device().same_device(key_cache.device()) {
            candle_core::bail!("{OP}: inputs and caches must be on the same Metal device");
        }
    }
    let smooth = q.check_k_smooth(OP, g.h, g.d)?;
    let pipe = pipeline(device.metal_device(), &name)?;

    let guard = device.command_encoder()?;
    let enc: &ComputeCommandEncoder = guard.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    {
        let kg = key.storage_and_layout();
        let vg = value.storage_and_layout();
        let kcg = key_cache.storage_and_layout();
        let vcg = value_cache.storage_and_layout();
        let ksg = q.k_scale.storage_and_layout();
        let vsg = q.v_scale.storage_and_layout();
        let smg = slot_mapping.storage_and_layout();
        let (kb, ko) = buf!(key, kg);
        let (vb, vo) = buf!(value, vg);
        let (kcb, kco) = buf!(key_cache, kcg);
        let (vcb, vco) = buf!(value_cache, vcg);
        let (ksb, kso) = buf!(q.k_scale, ksg);
        let (vsb, vso) = buf!(q.v_scale, vsg);
        let (smb, smo) = buf!(slot_mapping, smg);
        enc.set_input_buffer(0, Some(kb), ko);
        enc.set_input_buffer(1, Some(vb), vo);
        enc.set_output_buffer(2, Some(kcb), kco);
        enc.set_output_buffer(3, Some(vcb), vco);
        enc.set_output_buffer(4, Some(ksb), kso);
        enc.set_output_buffer(5, Some(vsb), vso);
        enc.set_input_buffer(6, Some(smb), smo);
        let ksm_guard = smooth.map(|t| t.storage_and_layout());
        match (&ksm_guard, smooth) {
            (Some(gd), Some(t)) => {
                let (b, o) = buf!(t, gd);
                enc.set_input_buffer(7, Some(b), o);
            }
            // Dummy binding (never read when has_smooth == 0).
            _ => enc.set_input_buffer(7, Some(ksb), kso),
        }
        set_bytes(enc, 8, &(g.h as i32));
        set_bytes(enc, 9, &(g.d as i32));
        set_bytes(enc, 10, &(g.b as i32));
        set_bytes(enc, 11, &(smooth.is_some() as i32));
        enc.dispatch_thread_groups(
            MTLSize { width: num_tokens, height: g.h, depth: 1 },
            MTLSize { width: WRITE_THREADS, height: 1, depth: 1 },
        );
    }
    drop(guard);
    Ok(())
}

// ─── gather_kv (dequantizing) ────────────────────────────────────────────

/// Dequantized `(K, V)` `[sum(ctx_lens), H, D]` in `out_dtype` (F32/F16;
/// BF16 is dequantized in F32 and then rounded, like the CPU reference).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_kv_int8(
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
    const OP: &str = "gather_kv_quant";
    if out_dtype == DType::BF16 {
        let (k, v) = gather_kv_int8(
            key_cache,
            value_cache,
            q,
            block_table,
            ctx_lens,
            num_kv_heads,
            head_size,
            block_size,
            DType::F32,
        )?;
        return Ok((k.to_dtype(DType::BF16)?, v.to_dtype(DType::BF16)?));
    }
    let g = Int8Geom::check(OP, key_cache, value_cache, q)?;
    if (num_kv_heads, head_size, block_size) != (g.h, g.d, g.b) {
        candle_core::bail!("{OP}: arguments do not match the cache geometry");
    }
    let name = format!("gather_kv_int8_{}", suffix(OP, out_dtype)?);
    let dev = key_cache.device();
    if !block_table.device().same_device(dev) {
        candle_core::bail!("{OP}: block table must be on the cache's Metal device");
    }
    let total: usize = ctx_lens.iter().sum();
    let k_out = Tensor::zeros((total, g.h, g.d), out_dtype, dev)?;
    let v_out = Tensor::zeros((total, g.h, g.d), out_dtype, dev)?;
    if total == 0 {
        return Ok((k_out, v_out));
    }
    // tok_seq in [0, total), tok_pos in [total, 2 * total) of one upload.
    // Safe to drop before the dispatch runs: the candle fork (d6bfeb0b) only
    // refills a pooled upload buffer when no GPU work is pending.
    let mut tok_map = Vec::with_capacity(2 * total);
    for (s, &len) in ctx_lens.iter().enumerate() {
        tok_map.extend(std::iter::repeat_n(s as i32, len));
    }
    for &len in ctx_lens {
        tok_map.extend(0..len as i32);
    }
    let tok_map = Tensor::from_vec(tok_map, 2 * total, dev)?;
    let block_table = i32_contiguous(block_table)?;
    let bt_stride = if block_table.rank() == 2 { block_table.dims()[1] } else { block_table.elem_count() };
    let smooth = q.check_k_smooth(OP, g.h, g.d)?;
    let device = metal_device(key_cache)?;
    let pipe = pipeline(device.metal_device(), &name)?;
    let threads = (g.h * g.d).min(256).min(pipe.max_total_threads_per_threadgroup());

    let guard = device.command_encoder()?;
    let enc: &ComputeCommandEncoder = guard.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    {
        let kog = k_out.storage_and_layout();
        let vog = v_out.storage_and_layout();
        let kcg = key_cache.storage_and_layout();
        let vcg = value_cache.storage_and_layout();
        let ksg = q.k_scale.storage_and_layout();
        let vsg = q.v_scale.storage_and_layout();
        let btg = block_table.storage_and_layout();
        let tmg = tok_map.storage_and_layout();
        let (kob, koo) = buf!(k_out, kog);
        let (vob, voo) = buf!(v_out, vog);
        let (kcb, kco) = buf!(key_cache, kcg);
        let (vcb, vco) = buf!(value_cache, vcg);
        let (ksb, kso) = buf!(q.k_scale, ksg);
        let (vsb, vso) = buf!(q.v_scale, vsg);
        let (btb, bto) = buf!(block_table, btg);
        let (tmb, tmo) = buf!(tok_map, tmg);
        enc.set_output_buffer(0, Some(kob), koo);
        enc.set_output_buffer(1, Some(vob), voo);
        enc.set_input_buffer(2, Some(kcb), kco);
        enc.set_input_buffer(3, Some(vcb), vco);
        enc.set_input_buffer(4, Some(ksb), kso);
        enc.set_input_buffer(5, Some(vsb), vso);
        enc.set_input_buffer(6, Some(btb), bto);
        enc.set_input_buffer(7, Some(tmb), tmo);
        enc.set_input_buffer(8, Some(tmb), tmo + total * 4);
        let ksm_guard = smooth.map(|t| t.storage_and_layout());
        match (&ksm_guard, smooth) {
            (Some(gd), Some(t)) => {
                let (b, o) = buf!(t, gd);
                enc.set_input_buffer(9, Some(b), o);
            }
            _ => enc.set_input_buffer(9, Some(ksb), kso),
        }
        set_bytes(enc, 10, &(bt_stride as i32));
        set_bytes(enc, 11, &(g.h as i32));
        set_bytes(enc, 12, &(g.d as i32));
        set_bytes(enc, 13, &(g.b as i32));
        set_bytes(enc, 14, &(smooth.is_some() as i32));
        enc.dispatch_thread_groups(
            MTLSize { width: total, height: 1, depth: 1 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
    }
    drop(guard);
    Ok((k_out, v_out))
}

// ─── copy_blocks (quantized layer) ───────────────────────────────────────

/// Copy the two U8 data planes and both F32 scale planes for each
/// `[src, dst]` pair of `block_mapping` (flat I32).
pub(crate) fn copy_blocks_quant(
    key_cache: &Tensor,
    value_cache: &Tensor,
    q: &KvQuantLayer,
    block_mapping: &Tensor,
) -> Result<()> {
    const OP: &str = "copy_blocks_quant";
    let _ = Int8Geom::check(OP, key_cache, value_cache, q)?;
    let num_pairs = block_mapping.elem_count() / 2;
    if num_pairs == 0 {
        return Ok(());
    }
    let mapping = i32_contiguous(&block_mapping.flatten_all()?)?;
    if !mapping.device().same_device(key_cache.device()) {
        candle_core::bail!("{OP}: block_mapping must be on the cache's Metal device");
    }
    let num_blocks = key_cache.dims()[0];
    let device = metal_device(key_cache)?;
    let pipe = pipeline(device.metal_device(), "copy_blocks_bytes")?;
    for plane in [key_cache, value_cache, q.k_scale, q.v_scale] {
        let bytes_per_block = plane.elem_count() / num_blocks * plane.dtype().size_in_bytes();
        let (st, lay) = plane.storage_and_layout();
        let off = lay.start_offset() * plane.dtype().size_in_bytes();
        if bytes_per_block % 4 != 0 || off % 4 != 0 {
            candle_core::bail!("{OP}: plane blocks are not whole 4-byte words ({bytes_per_block} B, offset {off})");
        }
        let words = bytes_per_block / 4;
        let guard = device.command_encoder()?;
        let enc: &ComputeCommandEncoder = guard.as_ref();
        enc.set_compute_pipeline_state(&pipe);
        let b = match &*st {
            candle_core::Storage::Metal(s) => s.buffer(),
            _ => candle_core::bail!("expected Metal storage"),
        };
        let mg = mapping.storage_and_layout();
        let (mb, mo) = buf!(mapping, mg);
        enc.set_output_buffer(0, Some(b), off);
        enc.set_input_buffer(1, Some(mb), mo);
        set_bytes(enc, 2, &(words as i32));
        set_bytes(enc, 3, &(num_blocks as i32));
        enc.dispatch_thread_groups(
            MTLSize { width: num_pairs, height: 1, depth: 1 },
            MTLSize { width: words.clamp(1, 1024).min(pipe.max_total_threads_per_threadgroup()), height: 1, depth: 1 },
        );
        drop(guard);
    }
    Ok(())
}

// ─── paged attention (decode) ────────────────────────────────────────────

/// Decode attention over int8 pages (see `paged_attention_int8` in the
/// shader). Query / output `[num_seqs, num_heads, D]` in F32 or F16. A BF16
/// query/output runs the F32 kernel on the widened (exact) query and rounds
/// the result into `output`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_attention_int8(
    output: &Tensor,
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    q: &KvQuantLayer,
    block_tables: &Tensor,
    context_lens: &Tensor,
    config: &PagedAttentionConfig,
) -> Result<()> {
    const OP: &str = "paged_attention_quant";
    if query.dtype() == DType::BF16 {
        if output.dtype() != DType::BF16 || output.dims() != query.dims() || !output.is_contiguous() {
            candle_core::bail!("{OP}: output must match query dtype and shape and be contiguous");
        }
        let q32 = query.to_dtype(DType::F32)?;
        let out32 = Tensor::zeros(q32.dims(), DType::F32, q32.device())?;
        paged_attention_int8(&out32, &q32, key_cache, value_cache, q, block_tables, context_lens, config)?;
        return output.slice_set(&out32.to_dtype(DType::BF16)?, 0, 0);
    }
    let g = Int8Geom::check(OP, key_cache, value_cache, q)?;
    let (num_seqs, num_heads, head_size) = query.dims3()?;
    if head_size != g.d || config.head_size != g.d || config.num_kv_heads != g.h {
        candle_core::bail!("{OP}: query/config do not match the cache geometry");
    }
    if num_heads == 0 || num_heads % g.h != 0 {
        candle_core::bail!("{OP}: num_heads {num_heads} is not a multiple of num_kv_heads {}", g.h);
    }
    if output.dtype() != query.dtype() || output.dims() != query.dims() {
        candle_core::bail!("{OP}: output must match query dtype and shape");
    }
    if !output.is_contiguous() {
        candle_core::bail!("{OP}: output must be contiguous");
    }
    let name = format!("paged_attention_int8_{}", suffix(OP, query.dtype())?);
    if block_tables.rank() != 2 || block_tables.dims()[0] < num_seqs || context_lens.elem_count() < num_seqs {
        candle_core::bail!(
            "{OP}: block_tables {:?} / context_lens {:?} do not cover {num_seqs} sequences",
            block_tables.dims(),
            context_lens.dims()
        );
    }
    if num_seqs == 0 {
        return Ok(());
    }
    let dev = key_cache.device();
    for t in [output, query, block_tables, context_lens] {
        if !t.device().same_device(dev) {
            candle_core::bail!("{OP}: all tensors must be on the cache's Metal device");
        }
    }
    let query = query.contiguous()?;
    // Stays on the device: never read back.
    let block_tables = i32_contiguous(block_tables)?;
    let context_lens = i32_contiguous(context_lens)?;
    let max_blocks_per_seq = block_tables.dims()[1];
    let smooth = q.check_k_smooth(OP, g.h, g.d)?;
    let device = metal_device(key_cache)?;
    let pipe = pipeline(device.metal_device(), &name)?;

    let guard = device.command_encoder()?;
    let enc: &ComputeCommandEncoder = guard.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    {
        let og = output.storage_and_layout();
        let qg = query.storage_and_layout();
        let kcg = key_cache.storage_and_layout();
        let vcg = value_cache.storage_and_layout();
        let ksg = q.k_scale.storage_and_layout();
        let vsg = q.v_scale.storage_and_layout();
        let btg = block_tables.storage_and_layout();
        let clg = context_lens.storage_and_layout();
        let (ob, oo) = buf!(output, og);
        let (qb, qo) = buf!(query, qg);
        let (kcb, kco) = buf!(key_cache, kcg);
        let (vcb, vco) = buf!(value_cache, vcg);
        let (ksb, kso) = buf!(q.k_scale, ksg);
        let (vsb, vso) = buf!(q.v_scale, vsg);
        let (btb, bto) = buf!(block_tables, btg);
        let (clb, clo) = buf!(context_lens, clg);
        enc.set_output_buffer(0, Some(ob), oo);
        enc.set_input_buffer(1, Some(qb), qo);
        enc.set_input_buffer(2, Some(kcb), kco);
        enc.set_input_buffer(3, Some(vcb), vco);
        enc.set_input_buffer(4, Some(ksb), kso);
        enc.set_input_buffer(5, Some(vsb), vso);
        enc.set_input_buffer(6, Some(btb), bto);
        enc.set_input_buffer(7, Some(clb), clo);
        let ksm_guard = smooth.map(|t| t.storage_and_layout());
        match (&ksm_guard, smooth) {
            (Some(gd), Some(t)) => {
                let (b, o) = buf!(t, gd);
                enc.set_input_buffer(8, Some(b), o);
            }
            _ => enc.set_input_buffer(8, Some(ksb), kso),
        }
        set_bytes(enc, 9, &(num_heads as i32));
        set_bytes(enc, 10, &(g.h as i32));
        set_bytes(enc, 11, &(g.d as i32));
        set_bytes(enc, 12, &(g.b as i32));
        set_bytes(enc, 13, &(max_blocks_per_seq as i32));
        set_bytes(enc, 14, &config.scale);
        set_bytes(enc, 15, &(smooth.is_some() as i32));
        enc.dispatch_thread_groups(
            MTLSize { width: num_heads, height: num_seqs, depth: 1 },
            MTLSize { width: DECODE_THREADS, height: 1, depth: 1 },
        );
    }
    drop(guard);
    Ok(())
}

#[cfg(test)]
mod tests {
    //! `metal_int8_*`: local-only GPU tests (ignored in CI; run with
    //! `CRABINFER_REQUIRE_METAL=1 cargo test ... -- --ignored metal_int8_`).
    //! Write and gather are compared bit for bit with the CPU reference
    //! (`kv_quant_ref` through `CpuBackend`); decode within the 13-04
    //! tolerances.
    use super::*;
    use crate::serving::kernels::kv_quant_ref::tests::{outlier_k, pseudo_random, Int8Planes};
    use crate::serving::kernels::{CpuBackend, KernelBackend};

    const B: usize = BLOCK_SIZE;

    fn metal() -> Option<Device> {
        crate::serving::testing::metal_test_device()
    }

    /// Host f32 copy: moved to the CPU first, then converted there (exact
    /// for F16), so no Metal cast sits between the kernel and the check.
    fn host_f32(t: &Tensor) -> Vec<f32> {
        t.to_device(&Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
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

    /// Writes `rows` (`[n, h, d]` f32, `slots[n]`) through Metal and the CPU
    /// reference. The activation tensor is built on the CPU in `dtype`, then
    /// uploaded, so both sides quantize exactly the same values.
    fn write_both(
        metal: &Device,
        dtype: DType,
        k: Vec<f32>,
        v: Vec<f32>,
        slots: &[i32],
        (h, d): (usize, usize),
        pg: &Int8Planes,
        pc: &Int8Planes,
    ) {
        let n = slots.len();
        let kc = Tensor::from_vec(k, (n, h, d), &Device::Cpu).unwrap().to_dtype(dtype).unwrap();
        let vc = Tensor::from_vec(v, (n, h, d), &Device::Cpu).unwrap().to_dtype(dtype).unwrap();
        let (kg, vg) = (kc.to_device(metal).unwrap(), vc.to_device(metal).unwrap());
        let smg = Tensor::new(slots, metal).unwrap();
        reshape_and_cache_int8(&kg, &vg, &pg.k, &pg.v, &pg.layer(), &smg).unwrap();
        let smc = Tensor::new(slots, &Device::Cpu).unwrap();
        CpuBackend::new().reshape_and_cache_quant(&kc, &vc, &pc.k, &pc.v, &pc.layer(), &smc).unwrap();
    }

    /// Port of cuda_backend's `int8_fill_sm`: `ctx[s]` tokens per sequence on
    /// a reversed/interleaved block table, per-token magnitudes 1e-2..1e2, one
    /// 4x outlier channel per token and one padding row (slot -1, values 9).
    /// Returns (metal planes, cpu planes, flat block table, max_blocks).
    #[allow(clippy::type_complexity)]
    fn fill(
        metal: &Device,
        dtype: DType,
        ctx: &[usize],
        hkv: usize,
        hs: usize,
        seed: u64,
        smooth: Option<&[f32]>,
    ) -> (Int8Planes, Int8Planes, Vec<i32>, usize) {
        let max_blocks = ctx.iter().map(|c| c.div_ceil(B)).max().unwrap().max(1);
        let num_blocks = max_blocks * ctx.len() + 1;
        let mut bt = vec![0i32; ctx.len() * max_blocks];
        for s in 0..ctx.len() {
            for b in 0..max_blocks {
                bt[s * max_blocks + b] = (num_blocks - 1 - (b * ctx.len() + s)) as i32;
            }
        }
        let pg = Int8Planes::new(num_blocks, hkv, hs, B, metal).with_smooth(smooth, hkv, hs, metal);
        let pc = Int8Planes::new(num_blocks, hkv, hs, B, &Device::Cpu).with_smooth(smooth, hkv, hs, &Device::Cpu);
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
            }
            let mut slots: Vec<i32> =
                (0..n).map(|t| bt[s * max_blocks + t / B] * B as i32 + (t % B) as i32).collect();
            slots.push(-1);
            k.extend(vec![9.0; hkv * hs]);
            v.extend(vec![9.0; hkv * hs]);
            write_both(metal, dtype, k, v, &slots, (hkv, hs), &pg, &pc);
        }
        (pg, pc, bt, max_blocks)
    }

    /// (code mismatches, scale bit mismatches) between Metal and CPU planes;
    /// panics with the first mismatch spelled out.
    fn compare_planes(tag: &str, pg: &Int8Planes, pc: &Int8Planes) -> (usize, usize) {
        let (gk, gv, gks, gvs) = planes_to_cpu(pg).host();
        let (ck, cv, cks, cvs) = pc.host();
        let codes = gk.iter().zip(&ck).chain(gv.iter().zip(&cv)).filter(|(a, b)| a != b).count();
        let scales = gks.iter().zip(&cks).chain(gvs.iter().zip(&cvs)).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if codes + scales > 0 {
            let first_k = gk.iter().zip(&ck).position(|(a, b)| a != b);
            let first_v = gv.iter().zip(&cv).position(|(a, b)| a != b);
            let first_s = gks.iter().zip(&cks).position(|(a, b)| a.to_bits() != b.to_bits());
            let first_vs = gvs.iter().zip(&cvs).position(|(a, b)| a.to_bits() != b.to_bits());
            panic!(
                "{tag}: {codes} code / {scales} scale mismatches; first K {:?} V {:?} ks {:?} vs {:?}",
                first_k.map(|i| (i, gk[i] as i8, ck[i] as i8)),
                first_v.map(|i| (i, gv[i] as i8, cv[i] as i8)),
                first_s.map(|i| (i, gks[i], cks[i])),
                first_vs.map(|i| (i, gvs[i], cvs[i])),
            );
        }
        (codes, scales)
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_reshape_matches_cpu() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        for dtype in [DType::F32, DType::F16] {
            for hs in [16usize, 64, 128, 256] {
                for smooth in [false, true] {
                    let s = smooth.then(|| outlier_k(1, 2, hs, 40 + hs as u64).1);
                    let (pg, pc, _, _) = fill(&metal, dtype, &[17, 40, 1], 2, hs, 3 + hs as u64, s.as_deref());
                    let tag = format!("reshape {dtype:?} D={hs} smooth={smooth}");
                    let (c, s) = compare_planes(&tag, &pg, &pc);
                    // Block 0 is never in the table: the padding row (slot -1)
                    // must not have written there (or anywhere).
                    let k0: Vec<u8> = pg.k.get(0).unwrap().flatten_all().unwrap().to_vec1().unwrap();
                    assert!(k0.iter().all(|&b| b == 0), "{tag}: block 0 written");
                    let (_, _, ks, _) = pc.host();
                    assert!(ks.iter().any(|&x| x != 0.0), "{tag}: nothing written");
                    println!("metal_int8 {tag}: code mismatches {c}, scale bit diffs {s}");
                }
            }
        }
    }

    /// Hand-built (token, head) vectors of one head: (label, row). `f` is
    /// head 0's K smoothing row of the smoothed runs (used to build quotients
    /// that underflow).
    fn outlier_cases(d: usize, f: &[f32]) -> Vec<(&'static str, Vec<f32>)> {
        let pr = |seed: u64, mag: f32| -> Vec<f32> { pseudo_random(d, seed).into_iter().map(|x| x * mag).collect() };
        let mut cases = Vec::new();
        let mut spike = pr(1, 1e-2);
        spike[d / 3] = 1e4;
        cases.push(("1e4 spike among 1e-2", spike));
        let mut big = pr(2, 3.0);
        big[1] = 7e4;
        big[5] = -1e9;
        big[9] = f32::INFINITY;
        big[d - 1] = f32::NEG_INFINITY;
        cases.push(("7e4/-1e9/+-Inf", big));
        let mut nan = pr(3, 2.0);
        nan[0] = f32::NAN;
        nan[d / 2] = f32::NAN;
        cases.push(("NaN entries", nan));
        cases.push(("all zero", vec![0.0; d]));
        let mut sub = vec![0.0; d];
        sub[2] = 1e-40;
        sub[7] = -1e-41;
        cases.push(("absmax 1e-40 (subnormal)", sub));
        // absmax 127 -> s = 1, inv = 1: entries k + 0.5 tie to even.
        let mut ties: Vec<f32> = (0..d).map(|i| ((i as f32) - (d as f32) / 2.0) + 0.5).collect();
        ties[0] = 127.0;
        ties[1] = 2.5;
        ties[2] = -3.5;
        ties[3] = 0.5;
        ties[4] = -0.5;
        ties[5] = 1.5;
        ties[6] = 126.5;
        cases.push(("ties to even (absmax 127)", ties));
        let mut neg = pr(4, 3.0);
        neg[d / 4] = -5.0;
        cases.push(("one channel at -absmax", neg));
        // s = 1e-36 / 127 < FLT_MIN: scale collapses to 0, all codes 0.
        let mut coll: Vec<f32> = pr(5, 1e-39);
        coll[3] = 1e-36;
        cases.push(("absmax 1e-36: scale -> 0", coll));
        // Normal scale (1e-30 / 127) with subnormal entries: v * inv ~ 1e-7, code 0.
        let mut norm: Vec<f32> = pr(6, 1e-39);
        norm[4] = 1e-30;
        cases.push(("absmax 1e-30, subnormal entries", norm));
        // Smallest normal scale (absmax 1.5e-36 -> s ~ 1.18e-38) with subnormal
        // entries near it: v * inv ~ 0.1..0.95, so some codes are +-1 when the
        // subnormal inputs are kept (kv_quant_ref does keep them).
        let mut edge: Vec<f32> = pr(7, 1.1e-38);
        edge[0] = 1.5e-36;
        cases.push(("absmax 1.5e-36, subnormal entries -> +-1", edge));
        // f16-subnormal magnitudes (< 6.1e-5); normal in f32.
        let mut hsub = pr(8, 3e-5);
        hsub[d - 2] = 4e-5;
        cases.push(("f16-subnormal range", hsub));
        // Qwen-like outlier K row (bias up to ~147 on a few channels).
        cases.push(("Qwen-like outlier row", outlier_k(1, 1, d, 99).0));
        // Smoothed runs: normal entries whose quotient x / f underflows, next
        // to an absmax quotient of ~2e-36 (normal scale), so codes are nonzero.
        let c = (0..d).max_by(|&a, &b| f[a].total_cmp(&f[b])).unwrap();
        let mut under: Vec<f32> = pr(9, 1.0).iter().enumerate().map(|(i, x)| x * f[i] * 1.6e-38).collect();
        under[(c + 1) % d] = 2e-36 * f[(c + 1) % d];
        under[c] = 1.3e-38 * f[c]; // normal input, subnormal quotient on the large factor
        cases.push(("smoothing underflow", under));
        // Random tiny tokens: absmax in [1.3e-36, 4e-36], entries spread
        // over normal and subnormal magnitudes.
        for (i, label) in ["tiny random 1", "tiny random 2", "tiny random 3", "tiny random 4"].into_iter().enumerate() {
            let r = pseudo_random(d, 300 + i as u64);
            let mut row: Vec<f32> = r.iter().enumerate().map(|(j, x)| x * 10f32.powi(-36 - (j % 4) as i32) * 3.0).collect();
            row[(i * 5) % d] = (1.3 + i as f32 * 0.9) * 1e-36;
            cases.push((label, row));
        }
        cases
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_outliers_bit_exact() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        for d in [64usize, 128] {
            let h = 2usize;
            let plane = outlier_k(1, h, d, 123).1;
            let cases = outlier_cases(d, &plane[..d]);
            let n = cases.len();
            // One token per case, head 0 = the case, head 1 = the case reversed
            // and negated (so V sees it at other channels too).
            let mut k = Vec::with_capacity(n * h * d);
            let mut v = Vec::with_capacity(n * h * d);
            for (_, row) in &cases {
                let rev: Vec<f32> = row.iter().rev().map(|x| -x).collect();
                k.extend(row);
                k.extend(&rev);
                v.extend(&rev);
                v.extend(row);
            }
            // Distinct, scattered slots (gcd(7, nb * B) = 1).
            let slots: Vec<i32> = (0..n as i32).map(|t| (t * 7 + 5) % ((n.div_ceil(B) * 3 + 1) * B) as i32).collect();
            for dtype in [DType::F32, DType::F16] {
                for smooth in [false, true] {
                    let s = smooth.then(|| plane.clone());
                    let nb = n.div_ceil(B) * 3 + 1;
                    let pg = Int8Planes::new(nb, h, d, B, &metal).with_smooth(s.as_deref(), h, d, &metal);
                    let pc = Int8Planes::new(nb, h, d, B, &Device::Cpu).with_smooth(s.as_deref(), h, d, &Device::Cpu);
                    // One case per write call, so a mismatch names its case.
                    for (t, (label, _)) in cases.iter().enumerate() {
                        let o = t * h * d;
                        write_both(
                            &metal,
                            dtype,
                            k[o..o + h * d].to_vec(),
                            v[o..o + h * d].to_vec(),
                            &slots[t..t + 1],
                            (h, d),
                            &pg,
                            &pc,
                        );
                        compare_planes(&format!("outliers {dtype:?} D={d} smooth={smooth} case '{label}'"), &pg, &pc);
                    }
                    // Spot checks on the CPU reference itself.
                    let (ck, _, cks, _) = pc.host();
                    let si = |t: usize, head: usize| crate::serving::kernels::kv_quant_ref::scale_index(slots[t] as usize, head, h, B);
                    let ki = |t: usize, dd: usize| crate::serving::kernels::kv_quant_ref::k_index(slots[t] as usize, 0, dd, h, d, B);
                    if !smooth && dtype == DType::F32 {
                        assert_eq!(cks[si(3, 0)], 0.0, "all-zero scale");
                        assert_eq!(cks[si(4, 0)], 0.0, "subnormal absmax scale");
                        assert_eq!(cks[si(7, 0)], 0.0, "1e-36 absmax scale");
                        assert!((cks[si(1, 0)] - 65504.0 / 127.0).abs() < 1e-2, "Inf scale {}", cks[si(1, 0)]);
                        let codes: Vec<i8> = (1..7).map(|dd| ck[ki(5, dd)] as i8).collect();
                        assert_eq!(codes, vec![2, -4, 0, 0, 2, 126], "ties to even");
                        assert_eq!(ck[ki(6, d / 4)] as i8, -127, "-absmax channel");
                        let edge: Vec<i8> = (1..d).map(|dd| ck[ki(9, dd)] as i8).collect();
                        let nz = edge.iter().filter(|&&c| c != 0).count();
                        assert!(nz > 0, "the subnormal-edge case must exercise nonzero codes");
                        println!("metal_int8 outliers D={d}: subnormal-edge case has {nz} non-zero codes from subnormal inputs");
                    }
                    if smooth && dtype == DType::F32 {
                        let nz = (0..d).filter(|&dd| ck[ki(12, dd)] != 0).count();
                        assert!(nz > 1, "smoothing-underflow case must produce nonzero codes ({nz})");
                    }
                    println!("metal_int8 outliers {dtype:?} D={d} smooth={smooth}: {n} cases, 0 code mismatches, 0 scale bit diffs");
                }
            }
        }
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_gather_matches_cpu() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let cpu = CpuBackend::new();
        let hkv = 2usize;
        for hs in [16usize, 64, 128] {
            for ctx in [[1usize, 17, 40], [5, 0, 300]] {
                for smooth in [false, true] {
                    for in_dtype in [DType::F32, DType::F16] {
                        let s = smooth.then(|| outlier_k(1, hkv, hs, 7 + hs as u64).1);
                        let (pg, pc, bt, mb) = fill(&metal, in_dtype, &ctx, hkv, hs, 21 + hs as u64, s.as_deref());
                        let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &metal).unwrap();
                        let btc = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &Device::Cpu).unwrap();
                        let total: usize = ctx.iter().sum();
                        let pgc = planes_to_cpu(&pg);
                        for out_dtype in [DType::F32, DType::F16] {
                            let tag = format!("gather D={hs} ctx={ctx:?} smooth={smooth} in={in_dtype:?} out={out_dtype:?}");
                            let (k, v) = gather_kv_int8(&pg.k, &pg.v, &pg.layer(), &btg, &ctx, hkv, hs, B, out_dtype).unwrap();
                            assert_eq!(k.dtype(), out_dtype);
                            assert_eq!(k.dims(), &[total, hkv, hs], "{tag}");
                            assert_eq!(v.dims(), &[total, hkv, hs], "{tag}");
                            let (gk, gv) = (host_f32(&k), host_f32(&v));
                            // Same bytes on the CPU.
                            let (k2, v2) = cpu.gather_kv_quant(&pgc.k, &pgc.v, &pgc.layer(), &btc, &ctx, hkv, hs, B, out_dtype).unwrap();
                            let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                            assert_eq!(bits(&gk, &host_f32(&k2)), 0, "{tag}: K vs CPU over Metal bytes");
                            assert_eq!(bits(&gv, &host_f32(&v2)), 0, "{tag}: V vs CPU over Metal bytes");
                            // CPU-written cache (identical codes, so exact too).
                            let (k3, v3) = cpu.gather_kv_quant(&pc.k, &pc.v, &pc.layer(), &btc, &ctx, hkv, hs, B, out_dtype).unwrap();
                            assert_eq!(bits(&gk, &host_f32(&k3)), 0, "{tag}: K vs CPU-written cache");
                            assert_eq!(bits(&gv, &host_f32(&v3)), 0, "{tag}: V vs CPU-written cache");
                            assert!(gk.iter().any(|&x| x != 0.0), "{tag}: all zeros");
                        }
                    }
                }
            }
            println!("metal_int8 gather D={hs}: exact (F32/F16 in and out, smooth on/off, 2 ctx sets)");
        }
        // total == 0: [0, H, D] without a 0-byte readback (deferred item 6).
        let (pg, _, bt, mb) = fill(&metal, DType::F32, &[3, 4], hkv, 64, 1, None);
        let btg = Tensor::from_vec(bt, (2, mb), &metal).unwrap();
        let (k, v) = gather_kv_int8(&pg.k, &pg.v, &pg.layer(), &btg, &[0, 0], hkv, 64, B, DType::F16).unwrap();
        assert_eq!(k.dims(), &[0, hkv, 64]);
        assert_eq!(v.dims(), &[0, hkv, 64]);
        assert_eq!(k.dtype(), DType::F16);
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_copy_blocks_quant() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        // Engine-level helper: reshape -> copy_blocks_quant -> gather through
        // detect_backend (MetalBackend) on the Metal device.
        crate::serving::testing::tiny_llama::int8::copy_blocks_quant_roundtrip(&metal);
        // Every plane is copied, byte for byte (incl. both scale planes).
        let (h, d) = (2usize, 64usize);
        let (pg, _, _, _) = fill(&metal, DType::F32, &[20, 33], h, d, 11, None);
        let nb = pg.k.dims()[0];
        let mapping = Tensor::new(&[nb as i32 - 1, 0, nb as i32 - 2, 1], &metal).unwrap();
        copy_blocks_quant(&pg.k, &pg.v, &pg.layer(), &mapping).unwrap();
        let (k, v, ks, vs) = planes_to_cpu(&pg).host();
        let blk = |x: &[u8], b: usize| x[b * x.len() / nb..(b + 1) * x.len() / nb].to_vec();
        let blkf = |x: &[f32], b: usize| x[b * x.len() / nb..(b + 1) * x.len() / nb].to_vec();
        for (src, dst) in [(nb - 1, 0usize), (nb - 2, 1)] {
            assert_eq!(blk(&k, src), blk(&k, dst));
            assert_eq!(blk(&v, src), blk(&v, dst));
            assert_eq!(blkf(&ks, src), blkf(&ks, dst));
            assert_eq!(blkf(&vs, src), blkf(&vs, dst));
            assert!(blkf(&ks, dst).iter().any(|&x| x != 0.0));
        }
        println!("metal_int8 copy_blocks_quant: data and scale planes copied exactly");
    }

    // ─── decode ──────────────────────────────────────────────────────────

    /// Planes + inputs of one decode case on both devices.
    struct Decode {
        pg: Int8Planes,
        pc: Int8Planes,
        qg: Tensor,
        qc: Tensor,
        btg: Tensor,
        btc: Tensor,
        clg: Tensor,
        clc: Tensor,
        cfg: PagedAttentionConfig,
        dtype: DType,
    }

    impl Decode {
        #[allow(clippy::too_many_arguments)]
        fn new(metal: &Device, dtype: DType, hs: usize, (nh, hkv): (usize, usize), ctx: &[usize], smooth: bool, seed: u64) -> Self {
            let s = smooth.then(|| outlier_k(1, hkv, hs, seed + 7).1);
            let (pg, pc, bt, mb) = fill(metal, dtype, ctx, hkv, hs, seed, s.as_deref());
            let ns = ctx.len();
            let qc = Tensor::from_vec(pseudo_random(ns * nh * hs, seed + 9), (ns, nh, hs), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let cl: Vec<i32> = ctx.iter().map(|&c| c as i32).collect();
            Self {
                pg,
                pc,
                qg: qc.to_device(metal).unwrap(),
                qc,
                btg: Tensor::from_vec(bt.clone(), (ns, mb), metal).unwrap(),
                btc: Tensor::from_vec(bt, (ns, mb), &Device::Cpu).unwrap(),
                clg: Tensor::new(cl.as_slice(), metal).unwrap(),
                clc: Tensor::new(cl.as_slice(), &Device::Cpu).unwrap(),
                cfg: PagedAttentionConfig {
                    head_size: hs,
                    num_kv_heads: hkv,
                    scale: 1.0 / (hs as f32).sqrt(),
                    max_context_len: ctx.iter().copied().max().unwrap_or(0),
                },
                dtype,
            }
        }

        fn metal(&self) -> Vec<f32> {
            let out = Tensor::zeros(self.qg.dims(), self.dtype, self.qg.device()).unwrap();
            paged_attention_int8(&out, &self.qg, &self.pg.k, &self.pg.v, &self.pg.layer(), &self.btg, &self.clg, &self.cfg)
                .unwrap();
            host_f32(&out)
        }

        /// CPU reference in F32 over the same (rounded) query values.
        fn cpu(&self) -> Vec<f32> {
            let out = Tensor::zeros(self.qc.dims(), DType::F32, &Device::Cpu).unwrap();
            CpuBackend::new()
                .paged_attention_quant(&out, &self.qc, &self.pc.k, &self.pc.v, &self.pc.layer(), &self.btc, &self.clc, &self.cfg)
                .unwrap();
            host_f32(&out)
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    fn tol(dtype: DType) -> f32 {
        if dtype == DType::F32 { 2e-3 } else { 2e-2 }
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_paged_attention_matches_cpu() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let mut worst = [0f32; 2];
        for (di, dtype) in [DType::F32, DType::F16].into_iter().enumerate() {
            for hs in [16usize, 64, 128, 256] {
                for heads in [(4usize, 2usize), (16, 2), (32, 8)] {
                    for ctx in [&[1usize, 16, 300][..], &[17, 300, 16], &[600, 1100, 513]] {
                        for smooth in [false, true] {
                            let c = Decode::new(&metal, dtype, hs, heads, ctx, smooth, 50 + hs as u64);
                            let (a, b) = (c.metal(), c.cpu());
                            let diff = max_abs_diff(&a, &b);
                            let mag = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                            let tag = format!("decode {dtype:?} D={hs} heads={heads:?} ctx={ctx:?} smooth={smooth}");
                            println!("metal_int8 {tag}: max diff {diff:.2e} (|out| max {mag:.3})");
                            assert!(diff <= tol(dtype), "{tag}: diff {diff} > {}", tol(dtype));
                            assert!(mag > 1e-3, "{tag}: CPU output ~0");
                            assert!(a.iter().all(|v| v.is_finite()), "{tag}: non-finite");
                            worst[di] = worst[di].max(diff);
                        }
                    }
                }
            }
        }
        println!("metal_int8 decode worst max diff: F32 {:.2e}, F16 {:.2e}", worst[0], worst[1]);
    }

    /// BF16 activations (BF16-on-disk safetensors on Metal, 22-04): write and
    /// gather are bit-exact with the CPU reference over the same BF16 values,
    /// and decode is within the F16 tolerance of the CPU F32 reference.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_bf16_activations() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let cpu = CpuBackend::new();
        let hkv = 2usize;
        for hs in [64usize, 128] {
            for smooth in [false, true] {
                let ctx = [17usize, 300, 40];
                let s = smooth.then(|| outlier_k(1, hkv, hs, 5 + hs as u64).1);
                let (pg, pc, bt, mb) = fill(&metal, DType::BF16, &ctx, hkv, hs, 61 + hs as u64, s.as_deref());
                let tag = format!("bf16 D={hs} smooth={smooth}");
                let (c, sc) = compare_planes(&tag, &pg, &pc);
                let btg = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &metal).unwrap();
                let btc = Tensor::from_vec(bt.clone(), (ctx.len(), mb), &Device::Cpu).unwrap();
                let (k, v) = gather_kv_int8(&pg.k, &pg.v, &pg.layer(), &btg, &ctx, hkv, hs, B, DType::BF16).unwrap();
                assert_eq!(k.dtype(), DType::BF16, "{tag}");
                let (k2, v2) = cpu.gather_kv_quant(&pc.k, &pc.v, &pc.layer(), &btc, &ctx, hkv, hs, B, DType::BF16).unwrap();
                let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                assert_eq!(bits(&host_f32(&k), &host_f32(&k2)), 0, "{tag}: gather K");
                assert_eq!(bits(&host_f32(&v), &host_f32(&v2)), 0, "{tag}: gather V");
                for heads in [(4usize, 2usize), (16, 2)] {
                    let d = Decode::new(&metal, DType::BF16, hs, heads, &ctx, smooth, 61 + hs as u64);
                    let (a, b) = (d.metal(), d.cpu());
                    let diff = max_abs_diff(&a, &b);
                    assert!(diff <= tol(DType::F16), "{tag} heads={heads:?}: decode diff {diff}");
                    assert!(a.iter().all(|x| x.is_finite()) && b.iter().any(|x| x.abs() > 1e-3), "{tag}");
                    println!("metal_int8 {tag} heads={heads:?}: codes {c}, scale bits {sc}, gather exact, decode max diff {diff:.2e}");
                }
            }
        }
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_paged_attention_long_context() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        for dtype in [DType::F32, DType::F16] {
            for (hs, heads) in [(64usize, (520usize, 4usize)), (128, (4, 2))] {
                for ctx in [3000usize, 9000] {
                    let c = Decode::new(&metal, dtype, hs, heads, &[ctx], false, 77);
                    let (a, b) = (c.metal(), c.cpu());
                    let diff = max_abs_diff(&a, &b);
                    let tag = format!("long {dtype:?} D={hs} heads={heads:?} ctx={ctx}");
                    println!("metal_int8 {tag}: max diff {diff:.2e}");
                    assert!(diff <= tol(dtype), "{tag}: diff {diff}");
                    assert!(b.iter().any(|v| v.abs() > 1e-3));
                }
            }
        }
        decode_timing(&metal);
    }

    /// Informational (22-04 doc): one (32 heads, 8 kv, D 128) decode at ctx
    /// 8192, int8 vs the float V2 kernel on the same shapes, F16 activations,
    /// wall time with a sync, mean of 20 after 3 warm-ups. The GPU may be
    /// shared with other jobs (contended timing).
    fn decode_timing(metal: &Device) {
        use crate::serving::kernels::MetalBackend;
        let (nh, hkv, hs, ctx, dtype) = (32usize, 8usize, 128usize, 8192usize, DType::F16);
        let nb = ctx / B;
        let bt: Vec<i32> = (0..nb as i32).collect();
        let btg = Tensor::from_vec(bt, (1, nb), metal).unwrap();
        let clg = Tensor::new(&[ctx as i32], metal).unwrap();
        let k = Tensor::from_vec(pseudo_random(ctx * hkv * hs, 1), (ctx, hkv, hs), metal).unwrap().to_dtype(dtype).unwrap();
        let v = Tensor::from_vec(pseudo_random(ctx * hkv * hs, 2), (ctx, hkv, hs), metal).unwrap().to_dtype(dtype).unwrap();
        let slots = Tensor::new((0..ctx as i32).collect::<Vec<_>>().as_slice(), metal).unwrap();
        let q = Tensor::from_vec(pseudo_random(nh * hs, 3), (1, nh, hs), metal).unwrap().to_dtype(dtype).unwrap();
        let out = Tensor::zeros((1, nh, hs), dtype, metal).unwrap();
        let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 1.0 / (hs as f32).sqrt(), max_context_len: ctx };
        let p = Int8Planes::new(nb, hkv, hs, B, metal);
        reshape_and_cache_int8(&k, &v, &p.k, &p.v, &p.layer(), &slots).unwrap();
        let be = MetalBackend::new();
        let (fk, fv) = be.allocate_kv_caches(1, nb, hkv, hs, dtype, metal).unwrap();
        be.reshape_and_cache(&k, &v, &fk[0], &fv[0], &slots).unwrap();
        metal.synchronize().unwrap();
        let time = |f: &dyn Fn()| -> f64 {
            for _ in 0..3 {
                f();
            }
            metal.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                f();
                metal.synchronize().unwrap();
            }
            t0.elapsed().as_secs_f64() * 1e3 / 20.0
        };
        let t_int8 = time(&|| paged_attention_int8(&out, &q, &p.k, &p.v, &p.layer(), &btg, &clg, &cfg).unwrap());
        let t_float = time(&|| be.paged_attention(&out, &q, &fk[0], &fv[0], &btg, &clg, &cfg).unwrap());
        println!(
            "metal_int8 timing (contended, wall + sync, mean of 20): (32 heads, 8 kv, D 128) ctx 8192 F16: \
             int8 {t_int8:.3} ms, float V2 {t_float:.3} ms"
        );
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_paged_attention_zero_ctx() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        for dtype in [DType::F32, DType::F16] {
            for ctx in [&[0usize, 37][..], &[25, 0, 0]] {
                let (nh, hs) = (4usize, 64usize);
                let c = Decode::new(&metal, dtype, hs, (nh, 2), ctx, false, 5);
                // Poison the output first: zeros must be written, not left.
                let out = Tensor::ones(c.qg.dims(), dtype, &metal).unwrap();
                paged_attention_int8(&out, &c.qg, &c.pg.k, &c.pg.v, &c.pg.layer(), &c.btg, &c.clg, &c.cfg).unwrap();
                let a = host_f32(&out);
                let b = c.cpu();
                for (s, &n) in ctx.iter().enumerate() {
                    let row = &a[s * nh * hs..(s + 1) * nh * hs];
                    if n == 0 {
                        assert!(row.iter().all(|&x| x.to_bits() == 0), "{dtype:?} {ctx:?}: seq {s} not exact zeros");
                    } else {
                        assert!(max_abs_diff(row, &b[s * nh * hs..(s + 1) * nh * hs]) <= tol(dtype));
                    }
                }
            }
        }
        println!("metal_int8 zero_ctx: empty sequences give exact zeros");
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_nonfinite_input() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let (nh, hkv, hs, n) = (4usize, 2usize, 64usize, 20usize);
        for dtype in [DType::F32, DType::F16] {
            let p = Int8Planes::new(2, hkv, hs, B, &metal);
            let mut k = pseudo_random(n * hkv * hs, 1);
            let mut v = pseudo_random(n * hkv * hs, 2);
            k[5] = f32::NAN;
            k[hs + 3] = f32::INFINITY;
            k[3 * hs + 7] = f32::NEG_INFINITY;
            v[2 * hs] = f32::NAN;
            v[4 * hs + 1] = f32::INFINITY;
            let kt = Tensor::from_vec(k, (n, hkv, hs), &Device::Cpu).unwrap().to_dtype(dtype).unwrap().to_device(&metal).unwrap();
            let vt = Tensor::from_vec(v, (n, hkv, hs), &Device::Cpu).unwrap().to_dtype(dtype).unwrap().to_device(&metal).unwrap();
            let slots: Vec<i32> = (0..n as i32).collect();
            let sm = Tensor::new(slots.as_slice(), &metal).unwrap();
            reshape_and_cache_int8(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
            let (_, _, ks, vs) = planes_to_cpu(&p).host();
            assert!(ks.iter().chain(&vs).all(|s| s.is_finite()), "{dtype:?}: non-finite scale");
            for si in [16usize, 17] {
                assert!((ks[si] - 65504.0 / 127.0).abs() < 1e-2, "{dtype:?}: Inf scale {}", ks[si]);
            }
            let q = Tensor::from_vec(pseudo_random(nh * hs, 3), (1, nh, hs), &Device::Cpu).unwrap().to_dtype(dtype).unwrap().to_device(&metal).unwrap();
            let out = Tensor::zeros((1, nh, hs), dtype, &metal).unwrap();
            let bt = Tensor::new(&[[0i32, 1]], &metal).unwrap();
            let cl = Tensor::new(&[n as i32], &metal).unwrap();
            let cfg = PagedAttentionConfig { head_size: hs, num_kv_heads: hkv, scale: 0.125, max_context_len: n };
            paged_attention_int8(&out, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
            assert!(host_f32(&out).iter().all(|v| v.is_finite()), "{dtype:?}: non-finite attention output");
            let (gk, gv) = gather_kv_int8(&p.k, &p.v, &p.layer(), &bt, &[n], hkv, hs, B, dtype).unwrap();
            assert!(host_f32(&gk).iter().chain(host_f32(&gv).iter()).all(|v| v.is_finite()));
        }
        println!("metal_int8 nonfinite: finite scales (Inf -> 65504/127), decode and gather");
    }

    /// Decode bit-identical run to run and within tolerance of CPU, while a
    /// second thread loads the same GPU (own command queue) with matmuls.
    /// `CRABINFER_METAL_STRESS_ITERS` iterations per case (default 20).
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_decode_deterministic() {
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let iters: usize = std::env::var("CRABINFER_METAL_STRESS_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let load = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let Ok(dev) = Device::new_metal(0) else { return 0usize };
                let a = Tensor::from_vec(pseudo_random(512 * 512, 1), (512, 512), &dev).unwrap();
                let mut n = 0usize;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = a.matmul(&a).unwrap().sum_all().unwrap().to_vec0::<f32>().unwrap();
                    n += 1;
                }
                n
            })
        };
        for (hs, heads, ctx, dtype) in [
            (64usize, (520usize, 4usize), &[9000usize][..], DType::F32),
            (128, (4, 2), &[600, 700], DType::F32),
            (128, (4, 2), &[600, 700], DType::F16),
        ] {
            let c = Decode::new(&metal, dtype, hs, heads, ctx, true, 33);
            let want = c.cpu();
            let first = c.metal();
            let mut failures = Vec::new();
            let mut worst = 0f32;
            for i in 0..iters {
                let a = if i == 0 { first.clone() } else { c.metal() };
                let d = max_abs_diff(&a, &want);
                worst = worst.max(d);
                let same = a.iter().zip(&first).all(|(x, y)| x.to_bits() == y.to_bits());
                if d > tol(dtype) || !same {
                    failures.push((i, d, same));
                }
            }
            println!(
                "metal_int8 deterministic D={hs} {heads:?} {ctx:?} {dtype:?} smooth: {iters} iterations, {} failures, worst max diff {worst:.2e}",
                failures.len()
            );
            assert!(failures.is_empty(), "(iteration, max diff, identical to run 0): {failures:?}");
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let n = load.join().unwrap();
        println!("metal_int8 deterministic: background GPU load ran {n} matmuls meanwhile");
    }

    // ─── MetalBackend wiring ─────────────────────────────────────────────

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_supports() {
        use crate::serving::kernels::MetalBackend;
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let be = MetalBackend::new();
        assert!(be.supports_kv_quant(KvQuantMode::Int8));
        assert!(!be.supports_kv_quant(KvQuantMode::K8V4));
        assert!(!be.supports_kv_quant(KvQuantMode::None));
        let p = Int8Planes::new(1, 1, 32, B, &metal);
        let x = Tensor::zeros((1, 1, 32), DType::F32, &metal).unwrap();
        let sm = Tensor::new(&[0i32], &metal).unwrap();
        let k8 = KvQuantLayer::new(KvQuantMode::K8V4, &p.ks, &p.vs);
        let e = be.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &k8, &sm).unwrap_err().to_string();
        assert!(e.contains("k8v4"), "{e}");
        let bt = Tensor::new(&[[0i32]], &metal).unwrap();
        let e = be.gather_kv_quant(&p.k, &p.v, &k8, &bt, &[1], 1, 32, B, DType::F32).unwrap_err().to_string();
        assert!(e.contains("k8v4"), "{e}");
        let none = KvQuantLayer::new(KvQuantMode::None, &p.ks, &p.vs);
        assert!(be.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &none, &sm).is_err());
        // Unsupported geometry is refused before any dispatch.
        let p48 = Int8Planes::new(1, 1, 48, B, &metal);
        let x48 = Tensor::zeros((1, 1, 48), DType::F32, &metal).unwrap();
        assert!(be.reshape_and_cache_quant(&x48, &x48, &p48.k, &p48.v, &p48.layer(), &sm).is_ok(), "D=48 is a multiple of 16");
        let p8 = Int8Planes::new(1, 1, 272, B, &metal);
        let x8 = Tensor::zeros((1, 1, 272), DType::F32, &metal).unwrap();
        let e = be.reshape_and_cache_quant(&x8, &x8, &p8.k, &p8.v, &p8.layer(), &sm).unwrap_err().to_string();
        assert!(e.contains("head_size"), "{e}");
        // BF16 activations are widened to F32 (22-04); other dtypes are refused.
        let xb = Tensor::zeros((1, 1, 32), DType::BF16, &metal).unwrap();
        assert!(be.reshape_and_cache_quant(&xb, &xb, &p.k, &p.v, &p.layer(), &sm).is_ok(), "BF16 accepted");
        let xu = Tensor::zeros((1, 1, 32), DType::U8, &metal).unwrap();
        let e = be.reshape_and_cache_quant(&xu, &xu, &p.k, &p.v, &p.layer(), &sm).unwrap_err().to_string();
        assert!(e.contains("unsupported dtype"), "{e}");
        println!("metal_int8 supports: Int8 only; k8v4 / none / bad geometry / U8 refused, BF16 widened");
    }

    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_int8_float_kernels_reject_u8_cache() {
        use crate::serving::kernels::MetalBackend;
        let Some(metal) = metal() else { eprintln!("SKIP: no Metal device"); return };
        let be = MetalBackend::new();
        let (h, d) = (1usize, 16usize);
        let p = Int8Planes::new(2, h, d, B, &metal);
        let x = Tensor::zeros((1, h, d), DType::F16, &metal).unwrap();
        let sm = Tensor::new(&[0i32], &metal).unwrap();
        let bt = Tensor::new(&[[0i32]], &metal).unwrap();
        let cl = Tensor::new(&[1i32], &metal).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 1.0, max_context_len: 1 };
        let mapping = Tensor::new(&[0i32, 1], &metal).unwrap();
        let before = planes_to_cpu(&p).host();
        let msg = "quantized cache passed to float kernel";
        let e1 = be.reshape_and_cache(&x, &x, &p.k, &p.v, &sm).unwrap_err().to_string();
        let e2 = be.paged_attention(&x, &x, &p.k, &p.v, &bt, &cl, &cfg).unwrap_err().to_string();
        let e3 = be.gather_kv(&p.k, &p.v, &bt, &[1], h, d, B, DType::F16).unwrap_err().to_string();
        let e4 = be.copy_blocks(&p.k, &p.v, &mapping, h * d * B).unwrap_err().to_string();
        for e in [e1, e2, e3, e4] {
            assert!(e.contains(msg), "{e}");
        }
        assert!(before == planes_to_cpu(&p).host(), "a float kernel touched the U8 planes");
        println!("metal_int8 float kernels reject U8 caches (reshape, paged_attention, gather_kv, copy_blocks)");
    }
}
