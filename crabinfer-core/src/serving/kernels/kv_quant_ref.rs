//! Scalar reference for int8 KV-cache quantization (plan 13-04).
//!
//! Pure slice-based functions shared by `CpuBackend`'s quant ops and the CUDA
//! parity tests. Int8 planes per layer (see `KvCacheSpec::planes`):
//!
//! - k:       U8 `[N, H, D/16, B, 16]` (bytes are `i8` reinterpreted)
//! - v:       U8 `[N, H, D, B]`
//! - k_scale: F32 `[N, H, B]`
//! - v_scale: F32 `[N, H, B]`
//!
//! Slot `s` lives in block `s / B` at offset `s % B`; its scale for head `h`
//! is `scale[(blk * H + h) * B + off]`.
//!
//! Quantization is symmetric per (token, kv_head): `s = absmax / 127`,
//! `q = clamp(rint(v / s), -127, 127)` (ties to even, like CUDA
//! `__float2int_rn`). Inputs are sanitized first (NaN -> 0, clamp to
//! +-65504) so scales and dequantized values are always finite. `i8` is
//! stored in `u8` buffers with `as` casts only, never through a candle dtype
//! conversion.
//!
//! Static per-channel K smoothing (13-06b): an optional F32 `[H, D]` plane
//! `ksm` (all entries >= 1) per layer. On write, K channel `d` of head `h`
//! is stored as `quantize(sanitize(k[d]) / ksm[h, d])` with the usual
//! per-(token, head) absmax scale; every read multiplies the channel back:
//! gather dequantizes `(q * ks) * ksm[h, d]` and decode folds the factor
//! into the query, `score = (sum_d (q[d] * ksm[h, d]) * k_i8[d]) * ks * scale`.
//! The factor cancels exactly, so only quantization error changes. V is never
//! smoothed. `ksm = None` is the pre-13-06b scheme, bit for bit.

/// Values are clamped to the f16 finite range before quantization.
pub const KV_FINITE_MAX: f32 = 65504.0;
/// Largest int8 magnitude used (symmetric; -128 is never produced).
pub const INT8_QMAX: f32 = 127.0;
/// Inner K-layout width for 1-byte elements (`16 / sizeof(u8)`).
pub const INT8_X: usize = 16;

/// NaN -> 0, +-Inf and out-of-range values clamp to +-65504.
pub fn sanitize(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-KV_FINITE_MAX, KV_FINITE_MAX)
    }
}

/// Scale for a sanitized absmax. Subnormal or zero scales collapse to 0
/// (all codes 0), matching the CUDA kernel, which runs with flush-to-zero.
pub fn int8_scale(absmax: f32) -> f32 {
    let s = absmax / INT8_QMAX;
    if s >= f32::MIN_POSITIVE {
        s
    } else {
        0.0
    }
}

/// Quantize one value with a precomputed `inv = 1 / s` (0 when `s == 0`).
pub fn quantize_int8_value(v: f32, inv: f32) -> i8 {
    (sanitize(v) * inv).round_ties_even().clamp(-INT8_QMAX, INT8_QMAX) as i8
}

/// Symmetric int8 quantization of one (token, head) vector.
pub fn quantize_int8(src: &[f32]) -> (Vec<i8>, f32) {
    let absmax = src.iter().fold(0f32, |m, &v| m.max(sanitize(v).abs()));
    let s = int8_scale(absmax);
    if s == 0.0 {
        return (vec![0; src.len()], 0.0);
    }
    let inv = 1.0 / s;
    (src.iter().map(|&v| quantize_int8_value(v, inv)).collect(), s)
}

/// `q * scale` per element.
pub fn dequantize_int8(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&x| x as f32 * scale).collect()
}

/// Index of element `d` of (slot, head) in the int8 K plane.
pub fn k_index(slot: usize, head: usize, d: usize, h: usize, dim: usize, b: usize) -> usize {
    let (blk, off) = (slot / b, slot % b);
    blk * h * dim * b + head * dim * b + (d / INT8_X) * b * INT8_X + off * INT8_X + d % INT8_X
}

/// Index of element `d` of (slot, head) in the int8 V plane.
pub fn v_index(slot: usize, head: usize, d: usize, h: usize, dim: usize, b: usize) -> usize {
    let (blk, off) = (slot / b, slot % b);
    blk * h * dim * b + head * dim * b + d * b + off
}

/// Index of (slot, head) in a `[N, H, B]` scale plane.
pub fn scale_index(slot: usize, head: usize, h: usize, b: usize) -> usize {
    let (blk, off) = (slot / b, slot % b);
    (blk * h + head) * b + off
}

/// K smoothing factors of `head` from an optional `[H, D]` plane.
pub fn smooth_row(ksm: Option<&[f32]>, head: usize, dim: usize) -> Option<&[f32]> {
    ksm.map(|s| &s[head * dim..(head + 1) * dim])
}

/// `sanitize(k[d]) / s[d]` (the K vector actually quantized when smoothing).
pub fn smooth_k(k: &[f32], s: &[f32]) -> Vec<f32> {
    k.iter().zip(s).map(|(&v, &f)| sanitize(v) / f).collect()
}

/// Quantize and store one (token, head) K/V pair at `slot`. `ksm` is the
/// optional `[H, D]` K smoothing plane (see the module docs).
#[allow(clippy::too_many_arguments)]
pub fn write_int8_token(
    k_cache: &mut [u8],
    v_cache: &mut [u8],
    k_scale: &mut [f32],
    v_scale: &mut [f32],
    slot: usize,
    head: usize,
    k: &[f32],
    v: &[f32],
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) {
    let (kq, ks) = match smooth_row(ksm, head, dim) {
        Some(s) => quantize_int8(&smooth_k(k, s)),
        None => quantize_int8(k),
    };
    let (vq, vs) = quantize_int8(v);
    for d in 0..dim {
        k_cache[k_index(slot, head, d, h, dim, b)] = kq[d] as u8;
        v_cache[v_index(slot, head, d, h, dim, b)] = vq[d] as u8;
    }
    k_scale[scale_index(slot, head, h, b)] = ks;
    v_scale[scale_index(slot, head, h, b)] = vs;
}

/// Raw codes and scales of one (slot, head).
#[allow(clippy::too_many_arguments)]
pub fn read_int8_codes(
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    slot: usize,
    head: usize,
    h: usize,
    dim: usize,
    b: usize,
) -> (Vec<i8>, f32, Vec<i8>, f32) {
    let kq = (0..dim).map(|d| k_cache[k_index(slot, head, d, h, dim, b)] as i8).collect();
    let vq = (0..dim).map(|d| v_cache[v_index(slot, head, d, h, dim, b)] as i8).collect();
    let si = scale_index(slot, head, h, b);
    (kq, k_scale[si], vq, v_scale[si])
}

/// Dequantized K and V of one (slot, head); K channels are multiplied by
/// the smoothing factors (`(q * ks) * ksm[head, d]`) when `ksm` is Some.
#[allow(clippy::too_many_arguments)]
pub fn read_int8_token(
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    slot: usize,
    head: usize,
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let (kq, ks, vq, vs) = read_int8_codes(k_cache, v_cache, k_scale, v_scale, slot, head, h, dim, b);
    let mut k = dequantize_int8(&kq, ks);
    if let Some(s) = smooth_row(ksm, head, dim) {
        k.iter_mut().zip(s).for_each(|(x, f)| *x *= f);
    }
    (k, dequantize_int8(&vq, vs))
}

/// Quantize-on-write for a batch: `key`/`value` are `[T, H, D]` row-major,
/// `slots[t] < 0` marks padding (skipped).
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_int8(
    key: &[f32],
    value: &[f32],
    k_cache: &mut [u8],
    v_cache: &mut [u8],
    k_scale: &mut [f32],
    v_scale: &mut [f32],
    slots: &[i32],
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) {
    for (t, &slot) in slots.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        for head in 0..h {
            let o = (t * h + head) * dim;
            write_int8_token(
                k_cache, v_cache, k_scale, v_scale, slot as usize, head,
                &key[o..o + dim], &value[o..o + dim], h, dim, b, ksm,
            );
        }
    }
}

/// Geometry of a paged int8 decode-attention call.
#[derive(Debug, Clone, Copy)]
pub struct Int8DecodeGeom {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_size: usize,
    pub block_size: usize,
    /// Row stride of `block_tables` (max blocks per sequence).
    pub bt_stride: usize,
    pub scale: f32,
}

/// Decode attention over int8 pages, in the same order as the CUDA kernel:
/// `score = (sum_d q'[d] * k_i8[d]) * ks * scale`, `out = sum_t p_t * vs_t * v_i8`,
/// where `q'[d] = q[d] * ksm[kv_head, d]` when K smoothing is on (else `q`).
///
/// `q`/`out` are `[num_seqs, num_heads, head_size]`. Sequences with
/// `context_lens[s] == 0` produce zeros.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_int8(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    block_tables: &[i32],
    context_lens: &[i32],
    g: &Int8DecodeGeom,
    ksm: Option<&[f32]>,
) {
    let (nh, hkv, dim, b) = (g.num_heads, g.num_kv_heads, g.head_size, g.block_size);
    let gqa = nh / hkv;
    out.iter_mut().for_each(|v| *v = 0.0);
    for (seq, &cl) in context_lens.iter().enumerate() {
        let ctx = cl.max(0) as usize;
        if ctx == 0 {
            continue;
        }
        let slot_of = |t: usize| -> usize {
            block_tables[seq * g.bt_stride + t / b] as usize * b + t % b
        };
        for head in 0..nh {
            let kvh = head / gqa;
            let qo = (seq * nh + head) * dim;
            let qv: Vec<f32> = match smooth_row(ksm, kvh, dim) {
                Some(s) => q[qo..qo + dim].iter().zip(s).map(|(a, f)| a * f).collect(),
                None => q[qo..qo + dim].to_vec(),
            };
            let mut scores = Vec::with_capacity(ctx);
            for t in 0..ctx {
                let slot = slot_of(t);
                let mut dot = 0f32;
                for (d, &qd) in qv.iter().enumerate() {
                    dot += qd * (k_cache[k_index(slot, kvh, d, hkv, dim, b)] as i8) as f32;
                }
                scores.push(dot * k_scale[scale_index(slot, kvh, hkv, b)] * g.scale);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            if sum <= 0.0 {
                continue;
            }
            let o = &mut out[qo..qo + dim];
            for (t, &p) in scores.iter().enumerate() {
                let slot = slot_of(t);
                let pv = p / sum * v_scale[scale_index(slot, kvh, hkv, b)];
                for (d, od) in o.iter_mut().enumerate() {
                    *od += pv * (v_cache[v_index(slot, kvh, d, hkv, dim, b)] as i8) as f32;
                }
            }
        }
    }
}

/// Dequantizing gather: `[sum(ctx_lens), H, D]` K and V (f32), sequences in
/// order, token `t` of sequence `s` at slot `bt[s][t / B] * B + t % B`.
#[allow(clippy::too_many_arguments)]
pub fn gather_int8(
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    block_table: &[i32],
    bt_stride: usize,
    ctx_lens: &[usize],
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let total: usize = ctx_lens.iter().sum();
    let mut ko = Vec::with_capacity(total * h * dim);
    let mut vo = Vec::with_capacity(total * h * dim);
    for (s, &n) in ctx_lens.iter().enumerate() {
        for t in 0..n {
            let slot = block_table[s * bt_stride + t / b] as usize * b + t % b;
            for head in 0..h {
                let (k, v) = read_int8_token(k_cache, v_cache, k_scale, v_scale, slot, head, h, dim, b, ksm);
                ko.extend(k);
                vo.extend(v);
            }
        }
    }
    (ko, vo)
}

// ─── k8v4: int8 K, H32-rotated 4-bit V (13-08) ─────────────────────────────
//
// Planes (see `KvCacheSpec::planes`):
//
// - k:       U8 `[N, H, D/16, B, 16]`  (int8, exactly as `--kv int8`)
// - k_scale: F32 `[N, H, B]`
// - v:       U8 `[N, H, B, D/2]`  (token-major; byte j holds dims 2j (low
//            nibble) and 2j+1 (high nibble))
// - v_scale: F32 `[N, H, B, D/32]` (one scale per 32-element group)
//
// V write, per 32-element group: y = H32(sanitize(v)), s = absmax(y) / 7,
// q = clamp(rint(y / s), -8, 7), stored as q + 8. H32 is the normalized
// Walsh-Hadamard transform (`h32`), its own inverse. Decode accumulates
// p * s_g * (code - 8) in the rotated domain and applies H32 once per group
// to the normalized output; gather applies H32 per token-group. K (with its
// optional 13-06b smoothing) is identical to int8.

/// Values per V group (and H32 size).
pub const V4_GROUP: usize = 32;
/// Largest 4-bit code magnitude used for the scale (`s = absmax / 7`).
pub const V4_QMAX: f32 = 7.0;
/// `1 / sqrt(32)` as f32 (the CUDA kernel uses the same literal).
pub const H32_NORM: f32 = 0.176_776_695_296_636_87;

/// Normalized 32-point fast Walsh-Hadamard transform in place (Sylvester
/// order). Butterflies m = 1, 2, 4, 8, 16 exactly like the CUDA warp version
/// (lane i: `o = x[i ^ m]`, `x[i] = (i & m) ? o - x[i] : x[i] + o`), then a
/// scale by 1/sqrt(32). Bit-identical to the kernel; an involution up to
/// rounding.
pub fn h32(x: &mut [f32; 32]) {
    let mut m = 1;
    while m < V4_GROUP {
        for i in 0..V4_GROUP {
            if i & m == 0 {
                let (a, b) = (x[i], x[i | m]);
                x[i] = a + b;
                x[i | m] = a - b;
            }
        }
        m <<= 1;
    }
    x.iter_mut().for_each(|v| *v *= H32_NORM);
}

/// Scale for a 4-bit group absmax (0 when subnormal or zero, like int8).
pub fn v4_scale(absmax: f32) -> f32 {
    let s = absmax / V4_QMAX;
    if s >= f32::MIN_POSITIVE {
        s
    } else {
        0.0
    }
}

/// Symmetric 4-bit quantization of one (already rotated, finite) group:
/// `s = absmax / 7`, `q = clamp(rint(y * (1 / s)), -8, 7) + 8`, packed as
/// low nibble = even element, high nibble = odd element. A zero group gives
/// scale 0 and code 8 (value 0) everywhere.
pub fn quantize_v4_group(y: &[f32; 32]) -> ([u8; 16], f32) {
    let absmax = y.iter().fold(0f32, |m, &v| m.max(v.abs()));
    let s = v4_scale(absmax);
    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
    let code = |v: f32| -> u8 { ((v * inv).round_ties_even().clamp(-8.0, V4_QMAX) as i32 + 8) as u8 };
    let mut out = [0u8; 16];
    for (j, o) in out.iter_mut().enumerate() {
        *o = code(y[2 * j]) | (code(y[2 * j + 1]) << 4);
    }
    (out, s)
}

/// 4-bit code (0..=15) of element `i` of a packed group.
pub fn v4_code(packed: &[u8], i: usize) -> u8 {
    (packed[i / 2] >> ((i & 1) * 4)) & 0xF
}

/// `(code - 8) * s` per element (rotated domain).
pub fn dequantize_v4_group(packed: &[u8; 16], s: f32) -> [f32; 32] {
    let mut y = [0f32; 32];
    for (i, v) in y.iter_mut().enumerate() {
        *v = (v4_code(packed, i) as i32 - 8) as f32 * s;
    }
    y
}

/// Index of byte `j` (dims 2j, 2j+1) of (slot, head) in the k8v4 V plane.
pub fn v4_index(slot: usize, head: usize, j: usize, h: usize, dim: usize, b: usize) -> usize {
    scale_index(slot, head, h, b) * (dim / 2) + j
}

/// Index of group `g` of (slot, head) in the k8v4 `[N, H, B, D/32]` V scale plane.
pub fn v4_scale_index(slot: usize, head: usize, g: usize, h: usize, dim: usize, b: usize) -> usize {
    scale_index(slot, head, h, b) * (dim / V4_GROUP) + g
}

/// Quantize and store one (token, head) K/V pair at `slot` in k8v4 planes.
/// K exactly as [`write_int8_token`] (incl. smoothing); V per 32-group:
/// sanitize, [`h32`], [`quantize_v4_group`].
#[allow(clippy::too_many_arguments)]
pub fn write_k8v4_token(
    k_cache: &mut [u8],
    v_cache: &mut [u8],
    k_scale: &mut [f32],
    v_scale: &mut [f32],
    slot: usize,
    head: usize,
    k: &[f32],
    v: &[f32],
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) {
    let (kq, ks) = match smooth_row(ksm, head, dim) {
        Some(s) => quantize_int8(&smooth_k(k, s)),
        None => quantize_int8(k),
    };
    for (d, &c) in kq.iter().enumerate() {
        k_cache[k_index(slot, head, d, h, dim, b)] = c as u8;
    }
    k_scale[scale_index(slot, head, h, b)] = ks;
    for g in 0..dim / V4_GROUP {
        let mut y = [0f32; 32];
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = sanitize(v[g * V4_GROUP + i]);
        }
        h32(&mut y);
        let (packed, s) = quantize_v4_group(&y);
        let base = v4_index(slot, head, g * V4_GROUP / 2, h, dim, b);
        v_cache[base..base + 16].copy_from_slice(&packed);
        v_scale[v4_scale_index(slot, head, g, h, dim, b)] = s;
    }
}

/// Dequantized K (smoothing multiplied back) and original-basis V
/// (`h32(deq(..))` per group) of one (slot, head).
#[allow(clippy::too_many_arguments)]
pub fn read_k8v4_token(
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    slot: usize,
    head: usize,
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let ks = k_scale[scale_index(slot, head, h, b)];
    let mut k: Vec<f32> = (0..dim).map(|d| (k_cache[k_index(slot, head, d, h, dim, b)] as i8) as f32 * ks).collect();
    if let Some(s) = smooth_row(ksm, head, dim) {
        k.iter_mut().zip(s).for_each(|(x, f)| *x *= f);
    }
    let mut v = Vec::with_capacity(dim);
    for g in 0..dim / V4_GROUP {
        let base = v4_index(slot, head, g * V4_GROUP / 2, h, dim, b);
        let packed: [u8; 16] = v_cache[base..base + 16].try_into().unwrap();
        let mut y = dequantize_v4_group(&packed, v_scale[v4_scale_index(slot, head, g, h, dim, b)]);
        h32(&mut y);
        v.extend_from_slice(&y);
    }
    (k, v)
}

/// Quantize-on-write for a batch into k8v4 planes (`[T, H, D]` row-major
/// inputs, `slots[t] < 0` skipped).
#[allow(clippy::too_many_arguments)]
pub fn reshape_and_cache_k8v4(
    key: &[f32],
    value: &[f32],
    k_cache: &mut [u8],
    v_cache: &mut [u8],
    k_scale: &mut [f32],
    v_scale: &mut [f32],
    slots: &[i32],
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) {
    for (t, &slot) in slots.iter().enumerate() {
        if slot < 0 {
            continue;
        }
        for head in 0..h {
            let o = (t * h + head) * dim;
            write_k8v4_token(
                k_cache, v_cache, k_scale, v_scale, slot as usize, head,
                &key[o..o + dim], &value[o..o + dim], h, dim, b, ksm,
            );
        }
    }
}

/// Decode attention over k8v4 pages, following the CUDA kernel: scores as
/// int8 (`(sum_d q'[d] * k_i8[d]) * ks * scale`), V accumulated in the
/// rotated domain `o_rot[d] = sum_t p_t * vs_t[d / 32] * (code_t[d] - 8)`,
/// then one [`h32`] per 32-group of the normalized output.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_k8v4(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    block_tables: &[i32],
    context_lens: &[i32],
    g: &Int8DecodeGeom,
    ksm: Option<&[f32]>,
) {
    let (nh, hkv, dim, b) = (g.num_heads, g.num_kv_heads, g.head_size, g.block_size);
    let gqa = nh / hkv;
    out.iter_mut().for_each(|v| *v = 0.0);
    for (seq, &cl) in context_lens.iter().enumerate() {
        let ctx = cl.max(0) as usize;
        if ctx == 0 {
            continue;
        }
        let slot_of = |t: usize| -> usize { block_tables[seq * g.bt_stride + t / b] as usize * b + t % b };
        for head in 0..nh {
            let kvh = head / gqa;
            let qo = (seq * nh + head) * dim;
            let qv: Vec<f32> = match smooth_row(ksm, kvh, dim) {
                Some(s) => q[qo..qo + dim].iter().zip(s).map(|(a, f)| a * f).collect(),
                None => q[qo..qo + dim].to_vec(),
            };
            let mut scores = Vec::with_capacity(ctx);
            for t in 0..ctx {
                let slot = slot_of(t);
                let mut dot = 0f32;
                for (d, &qd) in qv.iter().enumerate() {
                    dot += qd * (k_cache[k_index(slot, kvh, d, hkv, dim, b)] as i8) as f32;
                }
                scores.push(dot * k_scale[scale_index(slot, kvh, hkv, b)] * g.scale);
            }
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            if sum <= 0.0 {
                continue;
            }
            let o = &mut out[qo..qo + dim];
            for (t, &p) in scores.iter().enumerate() {
                let slot = slot_of(t);
                let pn = p / sum;
                let base = v4_index(slot, kvh, 0, hkv, dim, b);
                let row = &v_cache[base..base + dim / 2];
                for (d, od) in o.iter_mut().enumerate() {
                    let vs = v_scale[v4_scale_index(slot, kvh, d / V4_GROUP, hkv, dim, b)];
                    *od += pn * vs * (v4_code(row, d) as i32 - 8) as f32;
                }
            }
            for grp in o.chunks_exact_mut(V4_GROUP) {
                let a: &mut [f32; 32] = grp.try_into().unwrap();
                h32(a);
            }
        }
    }
}

/// Dequantizing gather over k8v4 pages: `[sum(ctx_lens), H, D]` K and
/// original-basis V (f32), same order as [`gather_int8`].
#[allow(clippy::too_many_arguments)]
pub fn gather_k8v4(
    k_cache: &[u8],
    v_cache: &[u8],
    k_scale: &[f32],
    v_scale: &[f32],
    block_table: &[i32],
    bt_stride: usize,
    ctx_lens: &[usize],
    h: usize,
    dim: usize,
    b: usize,
    ksm: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let total: usize = ctx_lens.iter().sum();
    let mut ko = Vec::with_capacity(total * h * dim);
    let mut vo = Vec::with_capacity(total * h * dim);
    for (s, &n) in ctx_lens.iter().enumerate() {
        for t in 0..n {
            let slot = block_table[s * bt_stride + t / b] as usize * b + t % b;
            for head in 0..h {
                let (k, v) = read_k8v4_token(k_cache, v_cache, k_scale, v_scale, slot, head, h, dim, b, ksm);
                ko.extend(k);
                vo.extend(v);
            }
        }
    }
    (ko, vo)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::serving::kernels::backend::{KernelBackend, KvQuantLayer, PagedAttentionConfig};
    use crate::serving::kernels::CpuBackend;
    use crate::serving::quantization::KvQuantMode;
    use candle_core::{DType, Device, Tensor};

    /// Deterministic xorshift values in [-1, 1).
    pub(crate) fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Error bound used by the roundtrip tests: half a step, plus slack for
    /// the f32 rounding of `v * inv` and `q * s` (relative 1e-5) and 1e-6.
    pub(crate) fn int8_bound(absmax: f32) -> f32 {
        absmax / 254.0 * (1.0 + 1e-5) + 1e-6
    }

    #[test]
    fn int8_roundtrip() {
        let mut worst = 0f32;
        for &dim in &[16usize, 64, 128] {
            for (i, &mag) in [1e-3f32, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3].iter().enumerate() {
                for rep in 0..20u64 {
                    let x: Vec<f32> = pseudo_random(dim, (dim as u64) * 1000 + i as u64 * 50 + rep)
                        .into_iter()
                        .map(|v| v * mag)
                        .collect();
                    let absmax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let (q, s) = quantize_int8(&x);
                    assert!((s - absmax / 127.0).abs() <= 1e-6 * s.max(1e-30));
                    let y = dequantize_int8(&q, s);
                    for (a, b) in x.iter().zip(&y) {
                        let e = (a - b).abs();
                        assert!(e <= int8_bound(absmax), "D={dim} mag={mag} err {e} > {}", int8_bound(absmax));
                        worst = worst.max(e / absmax);
                    }
                    assert!(q.iter().all(|&c| c >= -127));
                }
            }
        }
        eprintln!("kv_quant int8 roundtrip worst err/absmax = {worst:.6} (bound 1/254 = {:.6})", 1.0 / 254.0);
    }

    #[test]
    fn int8_zero_vector() {
        let (q, s) = quantize_int8(&[0.0; 64]);
        assert_eq!(s, 0.0);
        assert!(q.iter().all(|&c| c == 0));
        let y = dequantize_int8(&q, s);
        assert!(y.iter().all(|v| *v == 0.0 && !v.is_nan()));
        // Subnormal absmax also collapses to an all-zero code.
        let (q2, s2) = quantize_int8(&[1e-40, -1e-41, 0.0, 0.0]);
        assert_eq!(s2, 0.0);
        assert!(q2.iter().all(|&c| c == 0));
    }

    #[test]
    fn int8_nonfinite() {
        let mut x = pseudo_random(64, 7);
        x[3] = f32::NAN;
        x[10] = f32::INFINITY;
        x[20] = f32::NEG_INFINITY;
        let (q, s) = quantize_int8(&x);
        assert!(s.is_finite() && s > 0.0);
        assert!((s - KV_FINITE_MAX / 127.0).abs() < 1e-3);
        let y = dequantize_int8(&q, s);
        assert!(y.iter().all(|v| v.is_finite()));
        assert_eq!(y[3], 0.0, "NaN maps to 0");
        assert!((y[10] - KV_FINITE_MAX).abs() <= s, "+Inf -> {}", y[10]);
        assert!((y[20] + KV_FINITE_MAX).abs() <= s, "-Inf -> {}", y[20]);
        assert_eq!(sanitize(f32::NAN), 0.0);
        assert_eq!(sanitize(1e9), KV_FINITE_MAX);
        assert_eq!(sanitize(-1e9), -KV_FINITE_MAX);
    }

    /// Allocated int8 planes for `num_blocks` blocks on `dev`.
    pub(crate) struct Int8Planes {
        pub k: Tensor,
        pub v: Tensor,
        pub ks: Tensor,
        pub vs: Tensor,
        /// Optional K smoothing plane `[H, D]` (13-06b).
        pub sm: Option<Tensor>,
    }

    impl Int8Planes {
        pub fn new(num_blocks: usize, h: usize, d: usize, b: usize, dev: &Device) -> Self {
            Self {
                k: Tensor::zeros((num_blocks, h, d / 16, b, 16), DType::U8, dev).unwrap(),
                v: Tensor::zeros((num_blocks, h, d, b), DType::U8, dev).unwrap(),
                ks: Tensor::zeros((num_blocks, h, b), DType::F32, dev).unwrap(),
                vs: Tensor::zeros((num_blocks, h, b), DType::F32, dev).unwrap(),
                sm: None,
            }
        }
        /// Same planes with a K smoothing plane (`[h * d]` factors).
        pub fn with_smooth(mut self, s: Option<&[f32]>, h: usize, d: usize, dev: &Device) -> Self {
            self.sm = s.map(|s| Tensor::from_vec(s.to_vec(), (h, d), dev).unwrap());
            self
        }
        pub fn layer(&self) -> KvQuantLayer<'_> {
            KvQuantLayer { mode: KvQuantMode::Int8, k_scale: &self.ks, v_scale: &self.vs, k_smooth: self.sm.as_ref() }
        }
        pub fn host(&self) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
            (
                self.k.flatten_all().unwrap().to_vec1().unwrap(),
                self.v.flatten_all().unwrap().to_vec1().unwrap(),
                self.ks.flatten_all().unwrap().to_vec1().unwrap(),
                self.vs.flatten_all().unwrap().to_vec1().unwrap(),
            )
        }
    }

    const B: usize = 16;

    #[test]
    fn cpu_int8_reshape_then_gather() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (h, d) = (2usize, 64usize);
        let table: [[i32; 3]; 2] = [[5, 0, 3], [2, 4, 1]];
        let ctx = [17usize, 40];
        let p = Int8Planes::new(6, h, d, B, &dev);
        let mut want_k = Vec::new();
        let mut want_v = Vec::new();
        for (s, &n) in ctx.iter().enumerate() {
            let k: Vec<f32> = pseudo_random(n * h * d, 11 + s as u64).iter().map(|v| v * 3.0).collect();
            let v: Vec<f32> = pseudo_random(n * h * d, 77 + s as u64);
            let slots: Vec<i32> = (0..n).map(|t| table[s][t / B] * B as i32 + (t % B) as i32).collect();
            let kt = Tensor::from_vec(k.clone(), (n, h, d), &dev).unwrap();
            let vt = Tensor::from_vec(v.clone(), (n, h, d), &dev).unwrap();
            let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
            cpu.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
            for t in 0..n * h {
                let (kq, ks) = quantize_int8(&k[t * d..(t + 1) * d]);
                let (vq, vs) = quantize_int8(&v[t * d..(t + 1) * d]);
                want_k.extend(dequantize_int8(&kq, ks));
                want_v.extend(dequantize_int8(&vq, vs));
            }
        }
        let flat: Vec<i32> = table.iter().flatten().copied().collect();
        let bt = Tensor::from_vec(flat, (2, 3), &dev).unwrap();
        let (k, v) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &ctx, h, d, B, DType::F32).unwrap();
        assert_eq!(k.dims(), &[57, h, d]);
        assert_eq!(k.flatten_all().unwrap().to_vec1::<f32>().unwrap(), want_k);
        assert_eq!(v.flatten_all().unwrap().to_vec1::<f32>().unwrap(), want_v);
        // Output dtype cast happens on the dequantized float values.
        let (k16, _) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &ctx, h, d, B, DType::BF16).unwrap();
        assert_eq!(k16.dtype(), DType::BF16);
        // Padding slots (< 0) are skipped and leave the cache untouched.
        let before = p.host();
        let kt = Tensor::ones((1, h, d), DType::F32, &dev).unwrap();
        let sm = Tensor::new(&[-1i32], &dev).unwrap();
        cpu.reshape_and_cache_quant(&kt, &kt, &p.k, &p.v, &p.layer(), &sm).unwrap();
        assert!(before == p.host());
    }

    #[test]
    fn cpu_int8_decode_matches_float_on_dequant() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (nh, h, d) = (4usize, 2usize, 64usize);
        let ctx = [1usize, 17, 40];
        let max_blocks = 3usize;
        let num_blocks = 9usize;
        // Shuffled block table.
        let table: Vec<i32> = vec![8, 0, 0, 3, 6, 0, 1, 7, 4];
        let p = Int8Planes::new(num_blocks, h, d, B, &dev);
        let (fk, fv) = cpu.allocate_kv_caches(1, num_blocks, h, d, DType::F32, &dev).unwrap();
        for (s, &n) in ctx.iter().enumerate() {
            let k: Vec<f32> = pseudo_random(n * h * d, 300 + s as u64).iter().map(|v| v * 2.0).collect();
            let v: Vec<f32> = pseudo_random(n * h * d, 400 + s as u64);
            let slots: Vec<i32> = (0..n)
                .map(|t| table[s * max_blocks + t / B] * B as i32 + (t % B) as i32)
                .collect();
            let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
            let kt = Tensor::from_vec(k.clone(), (n, h, d), &dev).unwrap();
            let vt = Tensor::from_vec(v.clone(), (n, h, d), &dev).unwrap();
            cpu.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
            // Float cache holding the dequantized values.
            let dq = |x: &[f32]| -> Vec<f32> {
                x.chunks(d).flat_map(|c| { let (q, s) = quantize_int8(c); dequantize_int8(&q, s) }).collect()
            };
            let kd = Tensor::from_vec(dq(&k), (n, h, d), &dev).unwrap();
            let vd = Tensor::from_vec(dq(&v), (n, h, d), &dev).unwrap();
            cpu.reshape_and_cache(&kd, &vd, &fk[0], &fv[0], &sm).unwrap();
        }
        let q = Tensor::from_vec(pseudo_random(ctx.len() * nh * d, 9), (ctx.len(), nh, d), &dev).unwrap();
        let bt = Tensor::from_vec(table, (ctx.len(), max_blocks), &dev).unwrap();
        let cl = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 1.0 / (d as f32).sqrt(), max_context_len: 40 };
        let out_q = Tensor::zeros((ctx.len(), nh, d), DType::F32, &dev).unwrap();
        let out_f = Tensor::zeros((ctx.len(), nh, d), DType::F32, &dev).unwrap();
        cpu.paged_attention_quant(&out_q, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
        cpu.paged_attention(&out_f, &q, &fk[0], &fv[0], &bt, &cl, &cfg).unwrap();
        let a: Vec<f32> = out_q.flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = out_f.flatten_all().unwrap().to_vec1().unwrap();
        let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff < 1e-5, "int8 decode vs float-on-dequant max diff {diff}");
        assert!(a.iter().any(|v| v.abs() > 1e-3));
        // f16 query/output path also runs (written in the output dtype).
        let qh: Vec<half::f16> = q.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(half::f16::from_f32).collect();
        let q16 = Tensor::from_vec(qh, (ctx.len(), nh, d), &dev).unwrap();
        let out16 = Tensor::zeros((ctx.len(), nh, d), DType::F16, &dev).unwrap();
        cpu.paged_attention_quant(&out16, &q16, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
        let c: Vec<f32> = out16.flatten_all().unwrap().to_vec1::<half::f16>().unwrap().into_iter().map(f32::from).collect();
        let diff16 = a.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff16 < 1e-2, "f16 path diff {diff16}");
    }

    // ─── K smoothing (13-06b) ───────────────────────────────────────────

    /// K with Qwen2.5-like outlier channels per head (bias up to ~110x the
    /// median) and the factors derived from that bias (alpha 1).
    pub(crate) fn outlier_k(n: usize, h: usize, d: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut bias = pseudo_random(h * d, seed);
        bias.iter_mut().for_each(|b| *b *= 2.7);
        for head in 0..h {
            bias[head * d + d - 1] = 147.0 - 20.0 * head as f32;
            bias[head * d + d - 2] = -120.0;
            bias[head * d + d / 2 - 4] = 40.0;
        }
        let s = crate::serving::kv_smooth::factors_from_bias(&bias, h, d, 1.0).unwrap();
        let noise = pseudo_random(n * h * d, seed + 1);
        let k = (0..n * h * d).map(|i| bias[i % (h * d)] + 1.5 * noise[i]).collect();
        (k, s)
    }

    #[test]
    fn cpu_int8_smooth_reshape_then_gather() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (h, d, n) = (2usize, 64usize, 40usize);
        let (k, s) = outlier_k(n, h, d, 900);
        let v = pseudo_random(n * h * d, 901);
        let slots: Vec<i32> = (0..n as i32).map(|t| [2, 0, 1][t as usize / B] * B as i32 + t % B as i32).collect();
        let bt = Tensor::new(&[[2i32, 0, 1]], &dev).unwrap();
        let kt = Tensor::from_vec(k.clone(), (n, h, d), &dev).unwrap();
        let vt = Tensor::from_vec(v.clone(), (n, h, d), &dev).unwrap();
        let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
        let plain = Int8Planes::new(3, h, d, B, &dev);
        let smooth = Int8Planes::new(3, h, d, B, &dev).with_smooth(Some(&s), h, d, &dev);
        let ones = Int8Planes::new(3, h, d, B, &dev).with_smooth(Some(&vec![1.0; h * d]), h, d, &dev);
        for p in [&plain, &smooth, &ones] {
            cpu.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
        }
        // An all-ones plane is bit-identical to no plane.
        assert!(plain.host() == ones.host());
        let gather = |p: &Int8Planes| -> (Vec<f32>, Vec<f32>) {
            let (k, v) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[n], h, d, B, DType::F32).unwrap();
            (k.flatten_all().unwrap().to_vec1().unwrap(), v.flatten_all().unwrap().to_vec1().unwrap())
        };
        let (kp, vp) = gather(&plain);
        let (ks, vs) = gather(&smooth);
        // V is never smoothed.
        assert_eq!(vp, vs);
        // Exact expected values: (q * scale) * s.
        let mut want = Vec::new();
        for t in 0..n * h {
            let row = &s[(t % h) * d..(t % h + 1) * d];
            let (q, sc) = quantize_int8(&smooth_k(&k[t * d..(t + 1) * d], row));
            want.extend(dequantize_int8(&q, sc).iter().zip(row).map(|(x, f)| x * f));
        }
        assert_eq!(ks, want);
        // Ordinary channels (factor 1) are reconstructed much better.
        let (mut ep, mut es, mut m) = (0f64, 0f64, 0usize);
        for i in 0..k.len() {
            if s[i % (h * d)] == 1.0 {
                ep += ((k[i] - kp[i]) as f64).powi(2);
                es += ((k[i] - ks[i]) as f64).powi(2);
                m += 1;
            }
        }
        let (rp, rs) = ((ep / m as f64).sqrt(), (es / m as f64).sqrt());
        eprintln!("kv_quant smooth gather: ordinary-channel RMS err plain {rp:.4} smoothed {rs:.4}");
        assert!(rs * 10.0 < rp, "{rp} vs {rs}");
        // Overall K error also drops.
        let tot = |a: &[f32]| (k.iter().zip(a).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / k.len() as f64).sqrt();
        assert!(tot(&ks) < tot(&kp), "overall {} vs {}", tot(&ks), tot(&kp));
        // A wrong-shaped plane is refused.
        let bad = Int8Planes::new(3, h, d, B, &dev).with_smooth(Some(&vec![1.0; d]), 1, d, &dev);
        let e = cpu.reshape_and_cache_quant(&kt, &vt, &bad.k, &bad.v, &bad.layer(), &sm).unwrap_err().to_string();
        assert!(e.contains("k_smooth"), "{e}");
    }

    #[test]
    fn cpu_int8_smooth_decode_matches_float_on_dequant() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (nh, h, d, n) = (4usize, 2usize, 64usize, 40usize);
        let (k, s) = outlier_k(n, h, d, 910);
        let v = pseudo_random(n * h * d, 911);
        let slots: Vec<i32> = (0..n as i32).map(|t| [2, 0, 1][t as usize / B] * B as i32 + t % B as i32).collect();
        let bt = Tensor::new(&[[2i32, 0, 1]], &dev).unwrap();
        let kt = Tensor::from_vec(k.clone(), (n, h, d), &dev).unwrap();
        let vt = Tensor::from_vec(v.clone(), (n, h, d), &dev).unwrap();
        let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
        let p = Int8Planes::new(3, h, d, B, &dev).with_smooth(Some(&s), h, d, &dev);
        cpu.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
        // Float cache over the smoothed-back dequantized K/V.
        let (kd, vd) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[n], h, d, B, DType::F32).unwrap();
        let (fk, fv) = cpu.allocate_kv_caches(1, 3, h, d, DType::F32, &dev).unwrap();
        cpu.reshape_and_cache(&kd, &vd, &fk[0], &fv[0], &sm).unwrap();
        let (exk, exv) = cpu.allocate_kv_caches(1, 3, h, d, DType::F32, &dev).unwrap();
        cpu.reshape_and_cache(&kt, &vt, &exk[0], &exv[0], &sm).unwrap();
        let q = Tensor::from_vec(pseudo_random(nh * d, 912), (1, nh, d), &dev).unwrap();
        let cl = Tensor::new(&[n as i32], &dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 1.0 / (d as f32).sqrt(), max_context_len: n };
        let run = |f: &dyn Fn(&Tensor)| -> Vec<f32> {
            let o = Tensor::zeros((1, nh, d), DType::F32, &dev).unwrap();
            f(&o);
            o.flatten_all().unwrap().to_vec1().unwrap()
        };
        let a = run(&|o| cpu.paged_attention_quant(o, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap());
        let b = run(&|o| cpu.paged_attention(o, &q, &fk[0], &fv[0], &bt, &cl, &cfg).unwrap());
        let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff < 1e-4, "smoothed int8 decode vs float-on-dequant max diff {diff}");
        // And it is closer to exact float attention than unsmoothed int8.
        let plain = Int8Planes::new(3, h, d, B, &dev);
        cpu.reshape_and_cache_quant(&kt, &vt, &plain.k, &plain.v, &plain.layer(), &sm).unwrap();
        let c = run(&|o| cpu.paged_attention_quant(o, &q, &plain.k, &plain.v, &plain.layer(), &bt, &cl, &cfg).unwrap());
        let e = run(&|o| cpu.paged_attention(o, &q, &exk[0], &exv[0], &bt, &cl, &cfg).unwrap());
        let err = |x: &[f32]| x.iter().zip(&e).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        eprintln!("kv_quant smooth decode: max err vs exact plain {:.4e} smoothed {:.4e}", err(&c), err(&a));
        assert!(err(&a) < err(&c));
    }

    // ─── k8v4 (13-08) ──────────────────────────────────────────────────

    /// Allocated k8v4 planes for `num_blocks` blocks on `dev`.
    pub(crate) struct K8v4Planes {
        pub k: Tensor,
        pub v: Tensor,
        pub ks: Tensor,
        pub vs: Tensor,
        pub sm: Option<Tensor>,
    }

    impl K8v4Planes {
        pub fn new(num_blocks: usize, h: usize, d: usize, b: usize, dev: &Device) -> Self {
            Self {
                k: Tensor::zeros((num_blocks, h, d / 16, b, 16), DType::U8, dev).unwrap(),
                v: Tensor::zeros((num_blocks, h, b, d / 2), DType::U8, dev).unwrap(),
                ks: Tensor::zeros((num_blocks, h, b), DType::F32, dev).unwrap(),
                vs: Tensor::zeros((num_blocks, h, b, d / V4_GROUP), DType::F32, dev).unwrap(),
                sm: None,
            }
        }
        pub fn with_smooth(mut self, s: Option<&[f32]>, h: usize, d: usize, dev: &Device) -> Self {
            self.sm = s.map(|s| Tensor::from_vec(s.to_vec(), (h, d), dev).unwrap());
            self
        }
        pub fn layer(&self) -> KvQuantLayer<'_> {
            KvQuantLayer { mode: KvQuantMode::K8V4, k_scale: &self.ks, v_scale: &self.vs, k_smooth: self.sm.as_ref() }
        }
        pub fn host(&self) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
            (
                self.k.flatten_all().unwrap().to_vec1().unwrap(),
                self.v.flatten_all().unwrap().to_vec1().unwrap(),
                self.ks.flatten_all().unwrap().to_vec1().unwrap(),
                self.vs.flatten_all().unwrap().to_vec1().unwrap(),
            )
        }
    }

    /// Independent per-row reference: original-basis V after the k8v4
    /// round trip, `h32(deq(q(h32(sanitize(v)))))` per 32-group.
    pub(crate) fn k8v4_v_roundtrip(v: &[f32]) -> Vec<f32> {
        v.chunks_exact(V4_GROUP)
            .flat_map(|c| {
                let mut y: [f32; 32] = std::array::from_fn(|i| sanitize(c[i]));
                h32(&mut y);
                let (p, s) = quantize_v4_group(&y);
                let mut r = dequantize_v4_group(&p, s);
                h32(&mut r);
                r
            })
            .collect()
    }

    fn arr32(v: &[f32]) -> [f32; 32] {
        v.try_into().unwrap()
    }

    #[test]
    fn k8v4_h32_involution() {
        let mut worst = (0f32, 0f32);
        for seed in 0..200u64 {
            let mag = [1e-3f32, 1.0, 37.0, 1e3][seed as usize % 4];
            let x: Vec<f32> = pseudo_random(32, 5000 + seed).into_iter().map(|v| v * mag).collect();
            let mut y = arr32(&x);
            h32(&mut y);
            let n0: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let n1: f32 = y.iter().map(|v| v * v).sum::<f32>().sqrt();
            let nrel = (n0 - n1).abs() / n0;
            assert!(nrel <= 1e-5, "norm not preserved: {n0} vs {n1}");
            h32(&mut y);
            for (a, b) in x.iter().zip(&y) {
                let e = (a - b).abs() / mag;
                assert!(e <= 1e-6, "h32(h32(x)) != x: {a} vs {b} (rel {e})");
                worst.0 = worst.0.max(e);
            }
            worst.1 = worst.1.max(nrel);
        }
        // A unit vector maps to a constant +-1/sqrt(32) row of H.
        let mut e0 = [0f32; 32];
        e0[0] = 1.0;
        h32(&mut e0);
        assert!(e0.iter().all(|&v| v == H32_NORM));
        eprintln!("kv_quant k8v4 h32: max |h32(h32(x)) - x|/mag {:.2e}, max norm rel err {:.2e}", worst.0, worst.1);
    }

    #[test]
    fn k8v4_v4_roundtrip() {
        for seed in 0..300u64 {
            let mag = [1e-4f32, 0.1, 1.0, 50.0, 6e4][seed as usize % 5];
            let y = arr32(&pseudo_random(32, 7000 + seed).into_iter().map(|v| v * mag).collect::<Vec<_>>());
            let absmax = y.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (p, s) = quantize_v4_group(&y);
            assert!((s - absmax / 7.0).abs() <= 1e-6 * s);
            let r = dequantize_v4_group(&p, s);
            for (a, b) in y.iter().zip(&r) {
                assert!((a - b).abs() <= s / 2.0 * (1.0 + 1e-5) + 1e-6, "{a} vs {b} (s {s})");
            }
            // Codes span -7..=7 (absmax maps to +-7; -8 is never needed).
            assert!((0..32).all(|i| (1..=15).contains(&v4_code(&p, i))));
            // Packing: low nibble = even element.
            let q0 = (y[0] / s).round_ties_even() as i32 + 8;
            assert_eq!((p[0] & 0xF) as i32, q0);
        }
        let (p, s) = quantize_v4_group(&[0.0; 32]);
        assert_eq!(s, 0.0);
        assert!(p.iter().all(|&b| b == 0x88), "zero group codes are 8");
        assert!(dequantize_v4_group(&p, s).iter().all(|&v| v == 0.0));
        // Subnormal absmax collapses too.
        let mut tiny = [0f32; 32];
        tiny[3] = 1e-40;
        assert_eq!(quantize_v4_group(&tiny).1, 0.0);
    }

    #[test]
    fn k8v4_value_error_bound() {
        let mut worst = 0f32;
        for seed in 0..200u64 {
            let mut v = pseudo_random(128, 9000 + seed);
            // Outlier channels (what the rotation is for).
            v[5] *= 40.0;
            v[70] = -25.0;
            let r = k8v4_v_roundtrip(&v);
            for g in 0..4 {
                let c = &v[g * 32..(g + 1) * 32];
                let mut y = arr32(c);
                h32(&mut y);
                let s = v4_scale(y.iter().fold(0f32, |m, x| m.max(x.abs())));
                let err: f32 = c.iter().zip(&r[g * 32..(g + 1) * 32]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
                let bound = (32f32).sqrt() * s / 2.0 * (1.0 + 1e-4) + 1e-6;
                assert!(err <= bound, "group {g}: L2 err {err} > {bound}");
                worst = worst.max(err / bound);
            }
        }
        eprintln!("kv_quant k8v4 V error: worst L2 / bound {worst:.3}");
    }

    #[test]
    fn k8v4_nonfinite() {
        let dev = Device::Cpu;
        let cpu = CpuBackend::new();
        let (h, d) = (1usize, 64usize);
        let mut v = pseudo_random(d, 41);
        v[1] = f32::NAN;
        v[33] = f32::INFINITY;
        v[40] = f32::NEG_INFINITY;
        let mut k = pseudo_random(d, 42);
        k[0] = f32::NAN;
        k[9] = f32::INFINITY;
        let p = K8v4Planes::new(1, h, d, B, &dev);
        let kt = Tensor::from_vec(k, (1, h, d), &dev).unwrap();
        let vt = Tensor::from_vec(v.clone(), (1, h, d), &dev).unwrap();
        let sm = Tensor::new(&[3i32], &dev).unwrap();
        cpu.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
        let (_, _, ks, vs) = p.host();
        assert!(ks.iter().chain(&vs).all(|x| x.is_finite()));
        let bt = Tensor::new(&[[0i32]], &dev).unwrap();
        let (gk, gv) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[4], h, d, B, DType::F32).unwrap();
        let gk: Vec<f32> = gk.flatten_all().unwrap().to_vec1().unwrap();
        let gv: Vec<f32> = gv.flatten_all().unwrap().to_vec1().unwrap();
        assert!(gk.iter().chain(&gv).all(|x| x.is_finite()));
        // Group 1 holds +-65504; the reconstruction stays within one step.
        let row = &gv[3 * d..4 * d];
        assert!((row[33] - KV_FINITE_MAX).abs() < 65504.0 * 0.15, "{}", row[33]);
        let q = Tensor::from_vec(pseudo_random(2 * d, 43), (1, 2, d), &dev).unwrap();
        let cl = Tensor::new(&[4i32], &dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 0.125, max_context_len: 4 };
        let o = Tensor::zeros((1, 2, d), DType::F32, &dev).unwrap();
        cpu.paged_attention_quant(&o, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
        assert!(o.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().all(|x| x.is_finite()));
    }

    /// Writes `ctx` sequences (shuffled table) into k8v4 planes and a float
    /// cache that holds the independently dequantized K and inverse-rotated V.
    #[allow(clippy::type_complexity)]
    fn k8v4_fill_cpu(
        ctx: &[usize],
        h: usize,
        d: usize,
        seed: u64,
        ksm: Option<&[f32]>,
    ) -> (K8v4Planes, (Tensor, Tensor), Tensor, usize) {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let max_blocks = ctx.iter().map(|c| c.div_ceil(B)).max().unwrap();
        let num_blocks = ctx.len() * max_blocks + 1;
        // Shuffled, disjoint blocks per sequence.
        let mut table = vec![0i32; ctx.len() * max_blocks];
        for (i, t) in table.iter_mut().enumerate() {
            *t = ((i * 7 + 3) % (num_blocks - 1)) as i32 + 1;
        }
        let p = K8v4Planes::new(num_blocks, h, d, B, &dev).with_smooth(ksm, h, d, &dev);
        let (fk, fv) = cpu.allocate_kv_caches(1, num_blocks, h, d, DType::F32, &dev).unwrap();
        for (s, &n) in ctx.iter().enumerate() {
            let k: Vec<f32> = pseudo_random(n * h * d, seed + s as u64).iter().map(|v| v * 2.0).collect();
            let mut v: Vec<f32> = pseudo_random(n * h * d, seed + 100 + s as u64);
            v.iter_mut().step_by(29).for_each(|x| *x *= 9.0);
            let slots: Vec<i32> =
                (0..n).map(|t| table[s * max_blocks + t / B] * B as i32 + (t % B) as i32).collect();
            let sm = Tensor::new(slots.as_slice(), &dev).unwrap();
            let kt = Tensor::from_vec(k.clone(), (n, h, d), &dev).unwrap();
            let vt = Tensor::from_vec(v.clone(), (n, h, d), &dev).unwrap();
            cpu.reshape_and_cache_quant(&kt, &vt, &p.k, &p.v, &p.layer(), &sm).unwrap();
            let mut kd = Vec::new();
            let mut vd = Vec::new();
            for r in 0..n * h {
                let row = &k[r * d..(r + 1) * d];
                let s = smooth_row(ksm, r % h, d);
                let (q, sc) = match s {
                    Some(f) => quantize_int8(&smooth_k(row, f)),
                    None => quantize_int8(row),
                };
                let mut x = dequantize_int8(&q, sc);
                if let Some(f) = s {
                    x.iter_mut().zip(f).for_each(|(a, f)| *a *= f);
                }
                kd.extend(x);
                vd.extend(k8v4_v_roundtrip(&v[r * d..(r + 1) * d]));
            }
            let kd = Tensor::from_vec(kd, (n, h, d), &dev).unwrap();
            let vd = Tensor::from_vec(vd, (n, h, d), &dev).unwrap();
            cpu.reshape_and_cache(&kd, &vd, &fk[0], &fv[0], &sm).unwrap();
        }
        let bt = Tensor::from_vec(table, (ctx.len(), max_blocks), &dev).unwrap();
        (p, (fk.into_iter().next().unwrap(), fv.into_iter().next().unwrap()), bt, max_blocks)
    }

    fn cpu_k8v4_decode_case(ksm_fn: impl Fn(usize, usize) -> Option<Vec<f32>>, label: &str) {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (nh, h) = (4usize, 2usize);
        for &d in &[64usize, 128] {
            let ctx = [1usize, 17, 40];
            let ksm = ksm_fn(h, d);
            let (p, (fk, fv), bt, _) = k8v4_fill_cpu(&ctx, h, d, 600 + d as u64, ksm.as_deref());
            let q = Tensor::from_vec(pseudo_random(ctx.len() * nh * d, 19), (ctx.len(), nh, d), &dev).unwrap();
            let cl = Tensor::new(&ctx.map(|c| c as i32)[..], &dev).unwrap();
            let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 1.0 / (d as f32).sqrt(), max_context_len: 40 };
            let out_q = Tensor::zeros((ctx.len(), nh, d), DType::F32, &dev).unwrap();
            let out_f = Tensor::zeros((ctx.len(), nh, d), DType::F32, &dev).unwrap();
            cpu.paged_attention_quant(&out_q, &q, &p.k, &p.v, &p.layer(), &bt, &cl, &cfg).unwrap();
            cpu.paged_attention(&out_f, &q, &fk, &fv, &bt, &cl, &cfg).unwrap();
            let a: Vec<f32> = out_q.flatten_all().unwrap().to_vec1().unwrap();
            let b: Vec<f32> = out_f.flatten_all().unwrap().to_vec1().unwrap();
            let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let mag = b.iter().fold(0f32, |m, x| m.max(x.abs()));
            eprintln!("kv_quant k8v4 {label} D={d}: rotated decode vs dequant-then-attend max diff {diff:.2e} (|out| max {mag:.3})");
            assert!(diff <= 1e-5 * mag.max(1.0), "k8v4 {label} D={d}: max diff {diff}");
            assert!(mag > 1e-2);
        }
    }

    #[test]
    fn cpu_k8v4_decode_rotated_equals_dequant_then_attend() {
        cpu_k8v4_decode_case(|_, _| None, "plain");
    }

    #[test]
    fn cpu_k8v4_smooth_decode_rotated_equals_dequant_then_attend() {
        cpu_k8v4_decode_case(|h, d| Some(outlier_k(1, h, d, 77).1), "smooth");
    }

    #[test]
    fn cpu_k8v4_gather_returns_original_basis() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (h, d) = (2usize, 64usize);
        let ctx = [17usize, 40];
        for ksm in [None, Some(outlier_k(1, h, d, 31).1)] {
            let (p, (fk, fv), bt, _) = k8v4_fill_cpu(&ctx, h, d, 700, ksm.as_deref());
            let (gk, gv) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &ctx, h, d, B, DType::F32).unwrap();
            assert_eq!(gk.dims(), &[57, h, d]);
            // Equals the float cache of the independent dequant reference.
            let (wk, wv) = cpu.gather_kv(&fk, &fv, &bt, &ctx, h, d, B, DType::F32).unwrap();
            assert_eq!(gk.flatten_all().unwrap().to_vec1::<f32>().unwrap(), wk.flatten_all().unwrap().to_vec1::<f32>().unwrap());
            assert_eq!(gv.flatten_all().unwrap().to_vec1::<f32>().unwrap(), wv.flatten_all().unwrap().to_vec1::<f32>().unwrap());
            // And V is h32(deq(..)) of the raw plane bytes.
            let (_, vb, _, vsc) = p.host();
            let gv: Vec<f32> = gv.flatten_all().unwrap().to_vec1().unwrap();
            let bt_h: Vec<i32> = bt.flatten_all().unwrap().to_vec1().unwrap();
            let mb = bt.dims()[1];
            let mut i = 0;
            for (s, &n) in ctx.iter().enumerate() {
                for t in 0..n {
                    let slot = bt_h[s * mb + t / B] as usize * B + t % B;
                    for head in 0..h {
                        for g in 0..d / V4_GROUP {
                            let base = v4_index(slot, head, g * 16, h, d, B);
                            let mut y = dequantize_v4_group(&vb[base..base + 16].try_into().unwrap(), vsc[v4_scale_index(slot, head, g, h, d, B)]);
                            h32(&mut y);
                            assert_eq!(&gv[i..i + 32], &y[..]);
                            i += 32;
                        }
                    }
                }
            }
            assert_eq!(i, gv.len());
        }
        // Padding slots are skipped and leave the planes untouched.
        let p = K8v4Planes::new(2, h, d, B, &dev);
        let before = p.host();
        let x = Tensor::ones((1, h, d), DType::F32, &dev).unwrap();
        cpu.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &p.layer(), &Tensor::new(&[-1i32], &dev).unwrap()).unwrap();
        assert!(before == p.host());
    }

    #[test]
    fn cpu_k8v4_rejects_bad_geometry() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        // D = 48 is not a multiple of 32.
        let p = K8v4Planes::new(1, 1, 48, B, &dev);
        let x = Tensor::zeros((1, 1, 48), DType::F32, &dev).unwrap();
        let sm = Tensor::new(&[0i32], &dev).unwrap();
        let e = cpu.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &p.layer(), &sm).unwrap_err().to_string();
        assert!(e.contains("head_size % 32"), "{e}");
        // int8-shaped planes under the k8v4 mode are refused.
        let i8p = Int8Planes::new(1, 1, 64, B, &dev);
        let x = Tensor::zeros((1, 1, 64), DType::F32, &dev).unwrap();
        let k8 = KvQuantLayer::new(KvQuantMode::K8V4, &i8p.ks, &i8p.vs);
        assert!(cpu.reshape_and_cache_quant(&x, &x, &i8p.k, &i8p.v, &k8, &sm).is_err());
    }

    #[test]
    fn cpu_k8v4_copy_blocks_quant() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (h, d, n) = (2usize, 64usize, 20usize);
        let p = K8v4Planes::new(8, h, d, B, &dev);
        let k = Tensor::from_vec(pseudo_random(n * h * d, 1), (n, h, d), &dev).unwrap();
        let v = Tensor::from_vec(pseudo_random(n * h * d, 2), (n, h, d), &dev).unwrap();
        let slots: Vec<i32> = (0..n as i32).map(|t| [3, 0][t as usize / B] * B as i32 + t % B as i32).collect();
        cpu.reshape_and_cache_quant(&k, &v, &p.k, &p.v, &p.layer(), &Tensor::new(slots.as_slice(), &dev).unwrap()).unwrap();
        cpu.copy_blocks_quant(&p.k, &p.v, &p.layer(), &Tensor::new(&[3i32, 5, 0, 6], &dev).unwrap()).unwrap();
        let gather = |t: [i32; 2]| {
            let bt = Tensor::new(&[t], &dev).unwrap();
            let (a, b) = cpu.gather_kv_quant(&p.k, &p.v, &p.layer(), &bt, &[n], h, d, B, DType::F32).unwrap();
            (a.flatten_all().unwrap().to_vec1::<f32>().unwrap(), b.flatten_all().unwrap().to_vec1::<f32>().unwrap())
        };
        let (a, b) = (gather([3, 0]), gather([5, 6]));
        assert_eq!(a, b, "copied k8v4 blocks differ from the source");
        assert!(a.1.iter().any(|&x| x != 0.0));
    }

    struct NoQuant;
    impl KernelBackend for NoQuant {
        fn name(&self) -> &'static str { "noquant" }
        fn paged_attention(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor, _: &PagedAttentionConfig) -> candle_core::Result<()> { Ok(()) }
        fn reshape_and_cache(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor) -> candle_core::Result<()> { Ok(()) }
        fn copy_blocks(&self, _: &Tensor, _: &Tensor, _: &Tensor, _: usize) -> candle_core::Result<()> { Ok(()) }
        fn allocate_kv_caches(&self, _: usize, _: usize, _: usize, _: usize, _: DType, _: &Device) -> candle_core::Result<(Vec<Tensor>, Vec<Tensor>)> { Ok((vec![], vec![])) }
    }

    #[test]
    fn cpu_supports() {
        let cpu = CpuBackend::new();
        assert!(cpu.supports_kv_quant(KvQuantMode::Int8));
        assert!(cpu.supports_kv_quant(KvQuantMode::K8V4));
        assert!(!cpu.supports_kv_quant(KvQuantMode::None));
        let nq = NoQuant;
        assert!(!nq.supports_kv_quant(KvQuantMode::Int8));
        let dev = Device::Cpu;
        let p = Int8Planes::new(1, 1, 16, B, &dev);
        let x = Tensor::zeros((1, 1, 16), DType::F32, &dev).unwrap();
        let sm = Tensor::new(&[0i32], &dev).unwrap();
        let err = nq.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &p.layer(), &sm).unwrap_err().to_string();
        assert!(err.contains("noquant") && err.contains("int8"), "{err}");
        // K8V4 with int8-shaped planes is refused (shape check, 13-08).
        let k8 = KvQuantLayer::new(KvQuantMode::K8V4, &p.ks, &p.vs);
        assert!(cpu.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &k8, &sm).is_err());
        let none = KvQuantLayer::new(KvQuantMode::None, &p.ks, &p.vs);
        assert!(cpu.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &none, &sm).is_err());
    }

    #[test]
    fn float_kernels_reject_u8_cache_cpu() {
        let cpu = CpuBackend::new();
        let dev = Device::Cpu;
        let (h, d) = (1usize, 16usize);
        let p = Int8Planes::new(2, h, d, B, &dev);
        let x = Tensor::zeros((1, h, d), DType::F32, &dev).unwrap();
        let sm = Tensor::new(&[0i32], &dev).unwrap();
        let bt = Tensor::new(&[[0i32]], &dev).unwrap();
        let cl = Tensor::new(&[1i32], &dev).unwrap();
        let cfg = PagedAttentionConfig { head_size: d, num_kv_heads: h, scale: 1.0, max_context_len: 1 };
        let msg = "quantized cache passed to float kernel";
        let e1 = cpu.reshape_and_cache(&x, &x, &p.k, &p.v, &sm).unwrap_err().to_string();
        let e2 = cpu.paged_attention(&x, &x, &p.k, &p.v, &bt, &cl, &cfg).unwrap_err().to_string();
        let e3 = cpu.gather_kv(&p.k, &p.v, &bt, &[1], h, d, B, DType::F32).unwrap_err().to_string();
        for e in [e1, e2, e3] {
            assert!(e.contains(msg), "{e}");
        }
    }
}
