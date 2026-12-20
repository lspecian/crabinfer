//! CPU expert kernel for offloaded MoE experts (Phase 14, plan 14-01).
//!
//! Weights are ggml Q4_0 blocks (see [`super::BLOCK_Q4_0_BYTES`]), activations
//! are quantized to ggml Q8_0 blocks once per row, and the dot product is
//! Q4_0 x Q8_0 with an f32 accumulator.
//!
//! Candle's own `GgmlType::vec_dot` picks its AVX2 path with
//! `cfg(target_feature = "avx2")`, i.e. at compile time. This workspace sets no
//! target-feature flags, so candle's CPU quantized path is scalar here
//! (14-RESEARCH Pitfall 4). This module selects AVX2 + FMA (+ F16C for the
//! block scales) at runtime with `is_x86_feature_detected!` instead.
//!
//! Determinism: every function here is a pure, single-threaded computation
//! with a fixed reduction order. The pool ([`super::cpu_pool`]) splits work so
//! each output element is produced by exactly one call, which keeps results
//! independent of the thread count.

use std::ops::Range;
use std::sync::OnceLock;

use half::f16;

use super::{ExpertProj, ExpertShape, BLOCK_Q4_0_BYTES, BLOCK_Q8_0_BYTES, QK};

/// Maximum activation rows per kernel call (batch cap / verify window).
pub const MAX_ROWS: usize = 8;

#[inline(always)]
fn f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

/// Number of bytes of a Q4_0 row of `k` weights.
#[inline]
pub fn q4_0_row_bytes(k: usize) -> usize {
    (k / QK) * BLOCK_Q4_0_BYTES
}

/// Number of bytes of a Q8_0 row of `k` values.
#[inline]
pub fn q8_0_row_bytes(k: usize) -> usize {
    (k / QK) * BLOCK_Q8_0_BYTES
}

// ---------------------------------------------------------------------------
// Quantize / dequantize (ggml semantics)
// ---------------------------------------------------------------------------

/// ggml `quantize_row_q4_0`: per 32-block, take the value with the largest
/// magnitude (with its sign), `d = max / -8`, `q = min(15, (x / d + 8.5) as u8)`.
///
/// Test and reference helper; production Q4_0 comes from the GPTQ repack (14-02).
pub fn quantize_row_q4_0(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % QK, 0, "quantize_row_q4_0: len {} not a multiple of {QK}", x.len());
    let nb = x.len() / QK;
    assert!(out.len() >= nb * BLOCK_Q4_0_BYTES, "quantize_row_q4_0: output too small");
    for b in 0..nb {
        let xs = &x[b * QK..(b + 1) * QK];
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in xs {
            if amax < v.abs() {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut out[b * BLOCK_Q4_0_BYTES..(b + 1) * BLOCK_Q4_0_BYTES];
        blk[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..QK / 2 {
            let x0 = xs[j] * id;
            let x1 = xs[QK / 2 + j] * id;
            let q0 = ((x0 + 8.5) as u8).min(15);
            let q1 = ((x1 + 8.5) as u8).min(15);
            blk[2 + j] = q0 | (q1 << 4);
        }
    }
}

/// ggml `dequantize_row_q4_0`: `value = d * (q - 8)`.
pub fn dequantize_row_q4_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK, 0);
    let nb = out.len() / QK;
    assert!(blocks.len() >= nb * BLOCK_Q4_0_BYTES, "dequantize_row_q4_0: input too small");
    for b in 0..nb {
        let blk = &blocks[b * BLOCK_Q4_0_BYTES..(b + 1) * BLOCK_Q4_0_BYTES];
        let d = f16_le(blk);
        for j in 0..QK / 2 {
            let x0 = (blk[2 + j] & 0x0F) as i32 - 8;
            let x1 = (blk[2 + j] >> 4) as i32 - 8;
            out[b * QK + j] = x0 as f32 * d;
            out[b * QK + j + QK / 2] = x1 as f32 * d;
        }
    }
}

/// ggml `quantize_row_q8_0`: `d = amax / 127`, `q = round(x / d)`, d stored as f16.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % QK, 0, "quantize_row_q8_0: len {} not a multiple of {QK}", x.len());
    let nb = x.len() / QK;
    assert!(out.len() >= nb * BLOCK_Q8_0_BYTES, "quantize_row_q8_0: output too small");
    for b in 0..nb {
        let xs = &x[b * QK..(b + 1) * QK];
        let mut amax = 0f32;
        for &v in xs {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut out[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        blk[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..QK {
            blk[2 + j] = ((xs[j] * id).round() as i8) as u8;
        }
    }
}

/// ggml `dequantize_row_q8_0`: `value = d * q`.
pub fn dequantize_row_q8_0(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK, 0);
    let nb = out.len() / QK;
    assert!(blocks.len() >= nb * BLOCK_Q8_0_BYTES, "dequantize_row_q8_0: input too small");
    for b in 0..nb {
        let blk = &blocks[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let d = f16_le(blk);
        for j in 0..QK {
            out[b * QK + j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
}

// ---------------------------------------------------------------------------
// Dot kernels
// ---------------------------------------------------------------------------

/// Which dot kernel [`selected_dot`] picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    /// AVX2 + FMA (+ F16C for the block scales), x86_64 only.
    Avx2Fma,
    /// Portable scalar fallback.
    Scalar,
}

impl KernelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            KernelKind::Avx2Fma => "avx2+fma",
            KernelKind::Scalar => "scalar",
        }
    }
}

/// Q4_0 x Q8_0 dot over `nblocks` blocks. `w` points at `nblocks` Q4_0 blocks,
/// `x` at `nblocks` Q8_0 blocks.
pub type DotFn = unsafe fn(nblocks: usize, w: *const u8, x: *const u8) -> f32;

/// Scalar Q4_0 x Q8_0 dot: exact i32 sum per block, then `acc += dw * dx * isum`.
///
/// # Safety
/// `w` must be valid for `nblocks * 18` bytes and `x` for `nblocks * 34` bytes.
pub unsafe fn dot_q4_0_q8_0_scalar(nblocks: usize, w: *const u8, x: *const u8) -> f32 {
    let w = std::slice::from_raw_parts(w, nblocks * BLOCK_Q4_0_BYTES);
    let x = std::slice::from_raw_parts(x, nblocks * BLOCK_Q8_0_BYTES);
    let mut acc = 0f32;
    for b in 0..nblocks {
        let wb = &w[b * BLOCK_Q4_0_BYTES..(b + 1) * BLOCK_Q4_0_BYTES];
        let xb = &x[b * BLOCK_Q8_0_BYTES..(b + 1) * BLOCK_Q8_0_BYTES];
        let mut isum = 0i32;
        for j in 0..QK / 2 {
            let q0 = (wb[2 + j] & 0x0F) as i32 - 8;
            let q1 = (wb[2 + j] >> 4) as i32 - 8;
            isum += q0 * (xb[2 + j] as i8) as i32;
            isum += q1 * (xb[2 + j + QK / 2] as i8) as i32;
        }
        acc += f16_le(wb) * f16_le(xb) * isum as f32;
    }
    acc
}

/// AVX2 Q4_0 x Q8_0 dot.
///
/// Port of candle-core `quantized/avx.rs::vec_dot_q4_0_q8_0` (candle is
/// Apache-2.0/MIT), itself derived from ggml's `ggml_vec_dot_q4_0_q8_0`
/// (MIT). Changes: raw block pointers instead of `BlockQ4_0`/`BlockQ8_0`
/// slices, F16C for the f16 scales, and two accumulators for ILP.
///
/// # Safety
/// Same pointer requirements as [`dot_q4_0_q8_0_scalar`]; the CPU must support
/// AVX2, FMA and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4_0_q8_0_avx2(nblocks: usize, w: *const u8, x: *const u8) -> f32 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn scale(p: *const u8) -> f32 {
        let bits = std::ptr::read_unaligned(p as *const u16);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
    }

    #[inline(always)]
    unsafe fn block(wb: *const u8, xb: *const u8) -> (__m256, __m256) {
        let low_mask = _mm256_set1_epi8(0x0F);
        let off = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let d = _mm256_set1_ps(scale(wb) * scale(xb));
        // bytes_from_nibbles_32: low nibbles -> q[0..16], high nibbles -> q[16..32].
        let tmp = _mm_loadu_si128(wb.add(2) as *const __m128i);
        let bx = _mm256_insertf128_si256::<1>(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4));
        let bx = _mm256_sub_epi8(_mm256_and_si256(low_mask, bx), off);
        let by = _mm256_loadu_si256(xb.add(2) as *const __m256i);
        // mul_sum_i8_pairs_float: |x| * sign(y, x) as u8 x i8 pairs -> i16 -> i32 -> f32.
        let ax = _mm256_sign_epi8(bx, bx);
        let sy = _mm256_sign_epi8(by, bx);
        let dot = _mm256_maddubs_epi16(ax, sy);
        let q = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, dot));
        (d, q)
    }

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut b = 0;
    while b + 2 <= nblocks {
        let (d0, q0) = block(w.add(b * BLOCK_Q4_0_BYTES), x.add(b * BLOCK_Q8_0_BYTES));
        let (d1, q1) =
            block(w.add((b + 1) * BLOCK_Q4_0_BYTES), x.add((b + 1) * BLOCK_Q8_0_BYTES));
        acc0 = _mm256_fmadd_ps(d0, q0, acc0);
        acc1 = _mm256_fmadd_ps(d1, q1, acc1);
        b += 2;
    }
    if b < nblocks {
        let (d0, q0) = block(w.add(b * BLOCK_Q4_0_BYTES), x.add(b * BLOCK_Q8_0_BYTES));
        acc0 = _mm256_fmadd_ps(d0, q0, acc0);
    }
    let acc = _mm256_add_ps(acc0, acc1);
    // hsum_float_8
    let res = _mm256_extractf128_ps(acc, 1);
    let res = _mm_add_ps(res, _mm256_castps256_ps128(acc));
    let res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    let res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

fn detect() -> (DotFn, KernelKind) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return (dot_q4_0_q8_0_avx2 as DotFn, KernelKind::Avx2Fma);
        }
    }
    (dot_q4_0_q8_0_scalar as DotFn, KernelKind::Scalar)
}

/// The Q4_0 x Q8_0 dot kernel for this CPU, detected once at runtime.
pub fn selected_dot() -> (DotFn, KernelKind) {
    static SELECTED: OnceLock<(DotFn, KernelKind)> = OnceLock::new();
    *SELECTED.get_or_init(|| {
        let sel = detect();
        tracing::info!("expert offload: CPU Q4_0xQ8_0 kernel = {}", sel.1.as_str());
        sel
    })
}

/// Safe Q4_0 x Q8_0 dot of one weight row and one activation row using the
/// selected kernel. Both slices must hold the same number of blocks.
pub fn dot_q4_0_q8_0(w: &[u8], x: &[u8]) -> f32 {
    let nb = w.len() / BLOCK_Q4_0_BYTES;
    assert_eq!(w.len(), nb * BLOCK_Q4_0_BYTES, "dot: weight row not whole Q4_0 blocks");
    assert!(x.len() >= nb * BLOCK_Q8_0_BYTES, "dot: activation row too short");
    let (dot, _) = selected_dot();
    // SAFETY: lengths checked above; the selected kernel's CPU features were detected.
    unsafe { dot(nb, w.as_ptr(), x.as_ptr()) }
}

// ---------------------------------------------------------------------------
// GEMV over a row range, m <= 8 activation rows
// ---------------------------------------------------------------------------

/// Output channels `rows` of `W x` for `m = xq.len() <= 8` Q8_0 activation rows.
///
/// `w` is the full `[n, k]` Q4_0 matrix. `out[r]` has length `rows.len()`:
/// `out[r][i] = dot(W[rows.start + i], xq[r])`. Loop order is output row
/// outer, activation row inner, so each weight row is read from DRAM once per
/// call and stays in L1 across the `m` rows.
pub fn gemv_q4_0_rows(
    w: &[u8],
    n: usize,
    k: usize,
    rows: Range<usize>,
    xq: &[&[u8]],
    out: &mut [&mut [f32]],
) {
    let m = xq.len();
    assert!(m <= MAX_ROWS, "gemv_q4_0_rows: m = {m} > {MAX_ROWS}");
    assert_eq!(out.len(), m, "gemv_q4_0_rows: out rows != xq rows");
    assert_eq!(k % QK, 0);
    assert!(rows.end <= n, "gemv_q4_0_rows: rows {rows:?} out of [0, {n})");
    let nb = k / QK;
    let wrow = nb * BLOCK_Q4_0_BYTES;
    assert!(w.len() >= n * wrow, "gemv_q4_0_rows: weight blob too small");
    for r in 0..m {
        assert!(xq[r].len() >= nb * BLOCK_Q8_0_BYTES, "gemv_q4_0_rows: xq[{r}] too short");
        assert!(out[r].len() >= rows.len(), "gemv_q4_0_rows: out[{r}] too short");
    }
    let (dot, _) = selected_dot();
    let wp = w.as_ptr();
    for (i, row) in rows.enumerate() {
        // SAFETY: bounds asserted above.
        let wr = unsafe { wp.add(row * wrow) };
        for r in 0..m {
            out[r][i] = unsafe { dot(nb, wr, xq[r].as_ptr()) };
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Intermediate channels `rows` of `h = silu(W_g x) * (W_u x)` for each of the
/// `m <= 8` Q8_0 activation rows. `h_out[r]` has length `rows.len()`.
pub fn expert_gate_up_rows(
    shape: &ExpertShape,
    blob: &[u8],
    xq: &[&[u8]],
    rows: Range<usize>,
    h_out: &mut [&mut [f32]],
) {
    let m = xq.len();
    assert!(m <= MAX_ROWS, "expert_gate_up_rows: m = {m} > {MAX_ROWS}");
    assert_eq!(h_out.len(), m);
    assert!(blob.len() >= shape.expert_bytes(), "expert blob too small");
    let (n, k) = shape.dims(ExpertProj::Gate);
    assert!(rows.end <= n);
    let nb = k / QK;
    let wrow = nb * BLOCK_Q4_0_BYTES;
    for r in 0..m {
        assert!(xq[r].len() >= nb * BLOCK_Q8_0_BYTES);
        assert!(h_out[r].len() >= rows.len());
    }
    let (dot, _) = selected_dot();
    let gate = blob[shape.proj_offset(ExpertProj::Gate)..].as_ptr();
    let up = blob[shape.proj_offset(ExpertProj::Up)..].as_ptr();
    for (i, row) in rows.enumerate() {
        // SAFETY: blob length and row bounds asserted above.
        let (g_row, u_row) = unsafe { (gate.add(row * wrow), up.add(row * wrow)) };
        for r in 0..m {
            let g = unsafe { dot(nb, g_row, xq[r].as_ptr()) };
            let u = unsafe { dot(nb, u_row, xq[r].as_ptr()) };
            h_out[r][i] = silu(g) * u;
        }
    }
}

/// Output channels `rows` of `W_d hq` for the `m <= 8` Q8_0 intermediate rows
/// (unweighted). `out[r]` has length `rows.len()`.
pub fn expert_down_rows(
    shape: &ExpertShape,
    blob: &[u8],
    hq: &[&[u8]],
    rows: Range<usize>,
    out: &mut [&mut [f32]],
) {
    assert!(blob.len() >= shape.expert_bytes(), "expert blob too small");
    let (n, k) = shape.dims(ExpertProj::Down);
    let off = shape.proj_offset(ExpertProj::Down);
    gemv_q4_0_rows(&blob[off..off + shape.proj_bytes(ExpertProj::Down)], n, k, rows, hq, out);
}

/// Reusable buffers for [`expert_forward`].
#[derive(Debug, Default)]
pub struct ExpertScratch {
    /// `h = silu(gate) * up`, `[m x inter]` f32.
    pub h: Vec<f32>,
    /// Q8_0 of `h`, `[m x inter/32 x 34]` bytes.
    pub hq: Vec<u8>,
    /// Down projection output, `[m x hidden]` f32.
    pub down: Vec<f32>,
}

impl ExpertScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure(&mut self, shape: &ExpertShape, m: usize) {
        let h = m * shape.inter;
        let hq = m * q8_0_row_bytes(shape.inter);
        let d = m * shape.hidden;
        if self.h.len() < h {
            self.h.resize(h, 0.0);
        }
        if self.hq.len() < hq {
            self.hq.resize(hq, 0);
        }
        if self.down.len() < d {
            self.down.resize(d, 0.0);
        }
    }
}

/// One SwiGLU expert for `m <= 8` Q8_0 activation rows:
/// `out[r][i] += row_weights[r] * down(silu(gate(x_r)) * up(x_r))[i]`.
pub fn expert_forward(
    shape: &ExpertShape,
    blob: &[u8],
    xq: &[&[u8]],
    row_weights: &[f32],
    out: &mut [&mut [f32]],
    scratch: &mut ExpertScratch,
) {
    let m = xq.len();
    assert!(m <= MAX_ROWS, "expert_forward: m = {m} > {MAX_ROWS}");
    assert_eq!(row_weights.len(), m);
    assert_eq!(out.len(), m);
    if m == 0 {
        return;
    }
    scratch.ensure(shape, m);
    let inter = shape.inter;
    let hidden = shape.hidden;
    let hq_row = q8_0_row_bytes(inter);

    {
        let mut h_rows: Vec<&mut [f32]> = scratch.h[..m * inter].chunks_mut(inter).collect();
        expert_gate_up_rows(shape, blob, xq, 0..inter, &mut h_rows);
    }
    for r in 0..m {
        quantize_row_q8_0(
            &scratch.h[r * inter..(r + 1) * inter],
            &mut scratch.hq[r * hq_row..(r + 1) * hq_row],
        );
    }
    {
        let hq_rows: Vec<&[u8]> = scratch.hq[..m * hq_row].chunks(hq_row).collect();
        let mut d_rows: Vec<&mut [f32]> =
            scratch.down[..m * hidden].chunks_mut(hidden).collect();
        expert_down_rows(shape, blob, &hq_rows, 0..hidden, &mut d_rows);
    }
    for r in 0..m {
        let w = row_weights[r];
        let d = &scratch.down[r * hidden..(r + 1) * hidden];
        for (o, &v) in out[r][..hidden].iter_mut().zip(d) {
            *o += w * v;
        }
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    /// SplitMix64-based deterministic RNG for kernel/pool tests.
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Rng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
        }
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in [-1, 1).
        pub fn uniform(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.uniform() * scale).collect()
        }
    }

    /// Random Q4_0 expert blob of `shape`, plus its dequantized f32 matrices
    /// (gate, up, down) in row-major [n, k].
    pub fn random_expert(
        shape: &super::ExpertShape,
        rng: &mut Rng,
    ) -> (Vec<u8>, [Vec<f32>; 3]) {
        use super::super::ExpertProj;
        let mut blob = vec![0u8; shape.expert_bytes()];
        let mut mats: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (pi, p) in [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down].into_iter().enumerate() {
            let (n, k) = shape.dims(p);
            let scale = 1.0 / (k as f32).sqrt();
            let w = rng.vec(n * k, scale * 1.7);
            let off = shape.proj_offset(p);
            let rb = super::q4_0_row_bytes(k);
            let mut deq = vec![0f32; n * k];
            for row in 0..n {
                let dst = &mut blob[off + row * rb..off + (row + 1) * rb];
                super::quantize_row_q4_0(&w[row * k..(row + 1) * k], dst);
                super::dequantize_row_q4_0(dst, &mut deq[row * k..(row + 1) * k]);
            }
            mats[pi] = deq;
        }
        (blob, mats)
    }

    /// f32 reference: `w_r * down(silu(gate x) * up x)` with dequantized
    /// weights and unquantized x.
    pub fn reference_expert(shape: &super::ExpertShape, mats: &[Vec<f32>; 3], x: &[f32]) -> Vec<f32> {
        let (h, i) = (shape.hidden, shape.inter);
        let mut hv = vec![0f32; i];
        for n in 0..i {
            let mut g = 0f64;
            let mut u = 0f64;
            for k in 0..h {
                g += mats[0][n * h + k] as f64 * x[k] as f64;
                u += mats[1][n * h + k] as f64 * x[k] as f64;
            }
            let g = g as f32;
            hv[n] = g / (1.0 + (-g).exp()) * u as f32;
        }
        let mut out = vec![0f32; h];
        for n in 0..h {
            let mut s = 0f64;
            for k in 0..i {
                s += mats[2][n * i + k] as f64 * hv[k] as f64;
            }
            out[n] = s as f32;
        }
        out
    }

    pub fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0f64;
        let mut den = 0f64;
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;

    #[test]
    fn q4_roundtrip() {
        let mut rng = Rng::new(1);
        for _ in 0..50 {
            let x = rng.vec(256, 3.0);
            let mut q = vec![0u8; q4_0_row_bytes(256)];
            quantize_row_q4_0(&x, &mut q);
            let mut y = vec![0f32; 256];
            dequantize_row_q4_0(&q, &mut y);
            for b in 0..256 / QK {
                let xs = &x[b * QK..(b + 1) * QK];
                let mut amax = 0f32;
                let mut max = 0f32;
                for &v in xs {
                    if amax < v.abs() {
                        amax = v.abs();
                        max = v;
                    }
                }
                let d32 = max / -8.0;
                let d16 = f16_le(&q[b * BLOCK_Q4_0_BYTES..]);
                // f16 storage of the scale adds |q - 8| * |d16 - d32| <= 8 * |d16 - d32|.
                let slack = 8.0 * (d16 - d32).abs() + 1e-6;
                for j in 0..QK {
                    let err = (xs[j] - y[b * QK + j]).abs();
                    // q = 16 is clipped to 15 (the value -max lands one level away).
                    let clipped = xs[j] / d32 + 8.5 >= 16.0;
                    let bound = if clipped { d32.abs() } else { d32.abs() / 2.0 };
                    assert!(err <= bound + slack, "block {b} j {j}: err {err} > {bound}");
                }
            }
        }
    }

    #[test]
    fn q8_roundtrip() {
        let mut rng = Rng::new(2);
        for _ in 0..50 {
            let x = rng.vec(256, 5.0);
            let mut q = vec![0u8; q8_0_row_bytes(256)];
            quantize_row_q8_0(&x, &mut q);
            let mut y = vec![0f32; 256];
            dequantize_row_q8_0(&q, &mut y);
            for b in 0..256 / QK {
                let xs = &x[b * QK..(b + 1) * QK];
                let amax = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
                let d32 = amax / 127.0;
                let d16 = f16_le(&q[b * BLOCK_Q8_0_BYTES..]);
                let slack = 127.0 * (d16 - d32).abs() + 1e-6;
                for j in 0..QK {
                    let err = (xs[j] - y[b * QK + j]).abs();
                    assert!(err <= d32 / 2.0 + slack, "block {b}: err {err} > d/2 {}", d32 / 2.0);
                }
            }
        }
    }

    fn rand_pair(rng: &mut Rng, k: usize) -> (Vec<u8>, Vec<u8>) {
        let w = rng.vec(k, 1.0);
        let x = rng.vec(k, 2.0);
        let mut wq = vec![0u8; q4_0_row_bytes(k)];
        let mut xq = vec![0u8; q8_0_row_bytes(k)];
        quantize_row_q4_0(&w, &mut wq);
        quantize_row_q8_0(&x, &mut xq);
        (wq, xq)
    }

    #[test]
    fn dot_scalar_matches_f32() {
        let mut rng = Rng::new(3);
        for &k in &[32usize, 768, 2048] {
            for _ in 0..100 {
                let (wq, xq) = rand_pair(&mut rng, k);
                let mut wf = vec![0f32; k];
                let mut xf = vec![0f32; k];
                dequantize_row_q4_0(&wq, &mut wf);
                dequantize_row_q8_0(&xq, &mut xf);
                let refd: f64 = wf.iter().zip(&xf).map(|(a, b)| *a as f64 * *b as f64).sum();
                let got = unsafe { dot_q4_0_q8_0_scalar(k / QK, wq.as_ptr(), xq.as_ptr()) };
                // Relative to the L1 magnitude of the products (dots can cancel to ~0).
                let mag: f64 = wf.iter().zip(&xf).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                let err = (got as f64 - refd).abs() / mag.max(1e-30);
                assert!(err <= 1e-5, "k {k}: scalar {got} vs f32 {refd} rel {err}");
            }
        }
    }

    #[test]
    fn dot_avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c"))
            {
                eprintln!("dot_avx2_matches_scalar: AVX2/FMA/F16C absent, skipping");
                return;
            }
            let mut rng = Rng::new(4);
            for &k in &[32usize, 768, 2048] {
                for _ in 0..1000 {
                    let (wq, xq) = rand_pair(&mut rng, k);
                    let s = unsafe { dot_q4_0_q8_0_scalar(k / QK, wq.as_ptr(), xq.as_ptr()) };
                    let a = unsafe { dot_q4_0_q8_0_avx2(k / QK, wq.as_ptr(), xq.as_ptr()) };
                    let mut wf = vec![0f32; k];
                    let mut xf = vec![0f32; k];
                    dequantize_row_q4_0(&wq, &mut wf);
                    dequantize_row_q8_0(&xq, &mut xf);
                    let mag: f32 = wf.iter().zip(&xf).map(|(a, b)| (a * b).abs()).sum();
                    let err = (a - s).abs() / mag.max(1e-30);
                    assert!(err <= 1e-4, "k {k}: avx2 {a} vs scalar {s} rel {err}");
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        eprintln!("dot_avx2_matches_scalar: not x86_64, skipping");
    }

    #[test]
    fn avx2_selected_when_available() {
        let (_, kind) = selected_dot();
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                assert_eq!(kind, KernelKind::Avx2Fma);
                return;
            }
        }
        assert_eq!(kind, KernelKind::Scalar);
    }

    fn check_forward(shape: ExpertShape, ms: &[usize], seed: u64) {
        let mut rng = Rng::new(seed);
        let (blob, mats) = random_expert(&shape, &mut rng);
        let mut scratch = ExpertScratch::new();
        for &m in ms {
            let xs: Vec<Vec<f32>> = (0..m).map(|_| rng.vec(shape.hidden, 1.0)).collect();
            let xq: Vec<Vec<u8>> = xs
                .iter()
                .map(|x| {
                    let mut q = vec![0u8; q8_0_row_bytes(shape.hidden)];
                    quantize_row_q8_0(x, &mut q);
                    q
                })
                .collect();
            let xq_refs: Vec<&[u8]> = xq.iter().map(|v| v.as_slice()).collect();
            let weights: Vec<f32> = (0..m).map(|r| 0.1 + 0.1 * r as f32).collect();
            let mut out = vec![vec![0f32; shape.hidden]; m];
            {
                let mut out_refs: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
                expert_forward(&shape, &blob, &xq_refs, &weights, &mut out_refs, &mut scratch);
            }
            for r in 0..m {
                let mut refo = reference_expert(&shape, &mats, &xs[r]);
                refo.iter_mut().for_each(|v| *v *= weights[r]);
                let e = rel_l2(&out[r], &refo);
                assert!(e <= 2e-2, "shape {shape:?} m {m} row {r}: rel L2 {e}");
            }
        }
    }

    #[test]
    fn expert_forward_matches_reference() {
        check_forward(ExpertShape { hidden: 128, inter: 64 }, &[1, 3, 8], 5);
        check_forward(ExpertShape { hidden: 2048, inter: 768 }, &[1, 3, 8], 6);
    }

    #[test]
    fn expert_forward_accumulates() {
        let shape = ExpertShape { hidden: 128, inter: 64 };
        let mut rng = Rng::new(7);
        let (blob, _) = random_expert(&shape, &mut rng);
        let x = rng.vec(shape.hidden, 1.0);
        let mut xq = vec![0u8; q8_0_row_bytes(shape.hidden)];
        quantize_row_q8_0(&x, &mut xq);
        let mut scratch = ExpertScratch::new();
        let mut a = vec![0f32; shape.hidden];
        let mut b = vec![0f32; shape.hidden];
        expert_forward(&shape, &blob, &[&xq], &[0.25], &mut [a.as_mut_slice()], &mut scratch);
        expert_forward(&shape, &blob, &[&xq], &[0.75], &mut [a.as_mut_slice()], &mut scratch);
        expert_forward(&shape, &blob, &[&xq], &[1.0], &mut [b.as_mut_slice()], &mut scratch);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-5 * y.abs().max(1.0), "{x} vs {y}");
        }
    }

    #[test]
    fn row_range_variants_compose() {
        // Splitting gate/up and down into row chunks gives bit-identical output.
        let shape = ExpertShape { hidden: 128, inter: 96 };
        let mut rng = Rng::new(8);
        let (blob, _) = random_expert(&shape, &mut rng);
        let x = rng.vec(shape.hidden, 1.0);
        let mut xq = vec![0u8; q8_0_row_bytes(shape.hidden)];
        quantize_row_q8_0(&x, &mut xq);
        let mut full = vec![0f32; shape.hidden];
        expert_forward(&shape, &blob, &[&xq], &[1.0], &mut [full.as_mut_slice()], &mut ExpertScratch::new());

        let mut h = vec![0f32; shape.inter];
        for c in (0..shape.inter).step_by(40) {
            let end = (c + 40).min(shape.inter);
            expert_gate_up_rows(&shape, &blob, &[&xq], c..end, &mut [&mut h[c..end]]);
        }
        let mut hq = vec![0u8; q8_0_row_bytes(shape.inter)];
        quantize_row_q8_0(&h, &mut hq);
        let mut d = vec![0f32; shape.hidden];
        for c in (0..shape.hidden).step_by(50) {
            let end = (c + 50).min(shape.hidden);
            expert_down_rows(&shape, &blob, &[&hq], c..end, &mut [&mut d[c..end]]);
        }
        assert_eq!(full, d);
    }
}
