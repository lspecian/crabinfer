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
        assert!(!cpu.supports_kv_quant(KvQuantMode::K8V4));
        assert!(!cpu.supports_kv_quant(KvQuantMode::None));
        let nq = NoQuant;
        assert!(!nq.supports_kv_quant(KvQuantMode::Int8));
        let dev = Device::Cpu;
        let p = Int8Planes::new(1, 1, 16, B, &dev);
        let x = Tensor::zeros((1, 1, 16), DType::F32, &dev).unwrap();
        let sm = Tensor::new(&[0i32], &dev).unwrap();
        let err = nq.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &p.layer(), &sm).unwrap_err().to_string();
        assert!(err.contains("noquant") && err.contains("int8"), "{err}");
        // K8V4 is refused by the CPU backend until 13-08.
        let k8 = KvQuantLayer::new(KvQuantMode::K8V4, &p.ks, &p.vs);
        assert!(cpu.reshape_and_cache_quant(&x, &x, &p.k, &p.v, &k8, &sm).is_err());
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
