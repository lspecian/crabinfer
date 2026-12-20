//! Exact GPTQ (sym, desc_act=false) -> GGUF Q4_0 repack (OFFL-01).
//!
//! A symmetric GPTQ weight is `s * (q - 8)` with an f16 scale per (group, column):
//! the definition of Q4_0. Each 32-wide Q4_0 block along K copies its group's
//! f16 scale bytes unchanged and re-packs the nibbles as ggml does
//! (`qs[j] = q[j] | q[j + 16] << 4`), so `dequant(Q4_0) == GptqLinear::dequantize`
//! bit-for-bit in f32. The repack is in-memory only (never written to disk).
//!
//! Input layout (HF GPTQ, little-endian raw bytes straight from the safetensors mmap):
//! - `qweight` I32 `[K/8, N]`: nibble `kk % 8` of element `(kk / 8, n)`;
//! - `qzeros`  I32 `[K/g, N/8]`: nibble `n % 8` of element `(g, n / 8)`;
//! - `scales`  F16 `[K/g, N]`;
//! - `g_idx`   I32 `[K]` (optional; must be `i / g`).
//!
//! Output: `[N rows][K/32 blocks]` of 18-byte Q4_0 blocks (rows = output channels).

use std::path::Path;

use rayon::prelude::*;

use super::{BLOCK_Q4_0_BYTES, QK};

/// How a checkpoint stores GPTQ zero points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroConvention {
    /// v1 "gptq" checkpoints store `zero - 1` (sym => stored 7).
    V1Offset,
    /// `gptq_v2` stores the true zero (sym => 8).
    True,
}

impl ZeroConvention {
    pub fn from_model_dir(dir: &Path) -> Self {
        if crate::serving::safetensors_loader::gptq_zeros_are_offset(dir) {
            ZeroConvention::V1Offset
        } else {
            ZeroConvention::True
        }
    }

    fn offset(self) -> u8 {
        match self {
            ZeroConvention::V1Offset => 1,
            ZeroConvention::True => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepackError {
    Shape(String),
    /// A true zero point other than 8 (asymmetric quantization).
    Asymmetric { tensor: String, group: usize, col: usize, zero: u8 },
    /// `g_idx[i] != i / group` (act-order / desc_act checkpoint).
    DescAct { tensor: String },
    Dtype(String),
}

impl std::fmt::Display for RepackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RepackError::Shape(s) => write!(f, "GPTQ->Q4_0 repack: bad shape: {s}"),
            RepackError::Asymmetric { tensor, group, col, zero } => write!(
                f,
                "GPTQ->Q4_0 repack: {tensor} is asymmetric (true zero {zero} at group {group}, column {col}); \
                 expert offload requires symmetric GPTQ (sym=true)"
            ),
            RepackError::DescAct { tensor } => write!(
                f,
                "GPTQ->Q4_0 repack: {tensor} uses act-order (g_idx is not i/group); \
                 expert offload requires desc_act=false"
            ),
            RepackError::Dtype(s) => write!(f, "GPTQ->Q4_0 repack: bad dtype: {s}"),
        }
    }
}

impl std::error::Error for RepackError {}

/// One GPTQ projection as raw little-endian bytes.
#[derive(Debug, Clone, Copy)]
pub struct GptqProjBytes<'a> {
    pub qweight: &'a [u8],
    pub scales: &'a [u8],
    pub qzeros: &'a [u8],
    pub g_idx: Option<&'a [u8]>,
    /// Output features (columns of qweight).
    pub n: usize,
    /// Input features.
    pub k: usize,
    pub group_size: usize,
    /// Tensor prefix for error messages.
    pub name: &'a str,
}

/// Bytes of the Q4_0 blob for an `[n, k]` matrix.
pub fn q4_0_bytes(n: usize, k: usize) -> usize {
    n * (k / QK) * BLOCK_Q4_0_BYTES
}

#[inline]
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

fn validate(p: &GptqProjBytes, out_len: usize) -> Result<(), RepackError> {
    let (n, k, g) = (p.n, p.k, p.group_size);
    let shape = |m: String| Err(RepackError::Shape(format!("{}: {m}", p.name)));
    if n == 0 || k == 0 || g == 0 {
        return shape(format!("n {n}, k {k}, group {g} must be non-zero"));
    }
    if k % QK != 0 || g % QK != 0 {
        return shape(format!("k {k} and group {g} must be multiples of {QK}"));
    }
    if k % g != 0 {
        return shape(format!("k {k} is not a multiple of group {g}"));
    }
    if n % 8 != 0 {
        return shape(format!("n {n} must be a multiple of 8 (packed zeros)"));
    }
    let groups = k / g;
    let want = [
        ("qweight", p.qweight.len(), (k / 8) * n * 4),
        ("scales", p.scales.len(), groups * n * 2),
        ("qzeros", p.qzeros.len(), groups * (n / 8) * 4),
        ("out", out_len, q4_0_bytes(n, k)),
    ];
    for (what, got, exp) in want {
        if got != exp {
            return shape(format!("{what} has {got} bytes, expected {exp} for [n {n}, k {k}, group {g}]"));
        }
    }
    if let Some(gi) = p.g_idx {
        if gi.len() != k * 4 {
            return shape(format!("g_idx has {} bytes, expected {}", gi.len(), k * 4));
        }
    }
    Ok(())
}

/// Repack one sym GPTQ projection into `out` (`q4_0_bytes(n, k)` bytes).
pub fn repack_gptq_sym_to_q4_0(
    p: &GptqProjBytes,
    zc: ZeroConvention,
    out: &mut [u8],
) -> Result<(), RepackError> {
    validate(p, out.len())?;
    let (n, k, g) = (p.n, p.k, p.group_size);

    // Every true zero must be 8.
    let off = zc.offset();
    let words_per_group = n / 8;
    for grp in 0..k / g {
        for w in 0..words_per_group {
            let v = u32_at(p.qzeros, grp * words_per_group + w);
            if (v == 0x7777_7777 && off == 1) || (v == 0x8888_8888 && off == 0) {
                continue;
            }
            for nib in 0..8 {
                let zero = ((v >> (4 * nib)) & 0xF) as u8 + off;
                if zero != 8 {
                    return Err(RepackError::Asymmetric {
                        tensor: format!("{}.qzeros", p.name),
                        group: grp,
                        col: w * 8 + nib,
                        zero,
                    });
                }
            }
        }
    }
    if let Some(gi) = p.g_idx {
        for i in 0..k {
            if u32_at(gi, i) as i32 != (i / g) as i32 {
                return Err(RepackError::DescAct { tensor: format!("{}.g_idx", p.name) });
            }
        }
    }

    let blocks = k / QK;
    let row_bytes = blocks * BLOCK_Q4_0_BYTES;
    out.par_chunks_mut(row_bytes).enumerate().for_each(|(row, dst)| {
        for b in 0..blocks {
            let blk = &mut dst[b * BLOCK_Q4_0_BYTES..(b + 1) * BLOCK_Q4_0_BYTES];
            let s = ((b * QK / g) * n + row) * 2;
            blk[0] = p.scales[s];
            blk[1] = p.scales[s + 1];
            // 32 weights along K = qweight rows 4b..4b+4 at column `row`.
            let w = |r: usize| u32_at(p.qweight, (4 * b + r) * n + row);
            let (w0, w1, w2, w3) = (w(0), w(1), w(2), w(3));
            for j in 0..16 {
                let (lo_w, hi_w) = if j < 8 { (w0, w2) } else { (w1, w3) };
                let sh = 4 * (j % 8);
                let lo = (lo_w >> sh) & 0xF;
                let hi = (hi_w >> sh) & 0xF;
                blk[2 + j] = (lo | (hi << 4)) as u8;
            }
        }
    });
    Ok(())
}

/// Reference dequantization of an `[n, k]` Q4_0 blob to row-major f32.
pub fn dequant_q4_0(blob: &[u8], n: usize, k: usize) -> Vec<f32> {
    let row_bytes = (k / QK) * BLOCK_Q4_0_BYTES;
    assert_eq!(blob.len(), n * row_bytes, "dequant_q4_0: blob size");
    let mut out = vec![0f32; n * k];
    for (r, row) in out.chunks_mut(k).enumerate() {
        super::cpu_kernel::dequantize_row_q4_0(&blob[r * row_bytes..(r + 1) * row_bytes], row);
    }
    out
}

/// Packed GPTQ tensors as raw LE bytes (I32 qweight/qzeros/g_idx, F16 scales).
#[cfg(any(test, feature = "test-fixtures"))]
#[derive(Debug, Clone)]
pub struct GptqPacked {
    pub qweight: Vec<u8>,
    pub scales: Vec<u8>,
    pub qzeros: Vec<u8>,
    pub g_idx: Vec<u8>,
}

/// AutoGPTQ-style symmetric quantization of `w` (`[n, k]` row-major, rows = outputs):
/// `scale = 2 * amax / 15` per (group, column) (2/15 when amax == 0), stored as
/// f16; `q = clamp(round(w / scale16) + 8, 0, 15)`; zero 8 (stored 7 for V1Offset).
#[cfg(any(test, feature = "test-fixtures"))]
pub fn pack_gptq_sym(
    w: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
    zc: ZeroConvention,
) -> GptqPacked {
    use half::f16;
    assert_eq!(w.len(), n * k);
    assert!(k % 8 == 0 && n % 8 == 0 && k % group_size == 0);
    let groups = k / group_size;
    let mut scales = vec![0f32; groups * n];
    let mut sbytes = Vec::with_capacity(groups * n * 2);
    for g in 0..groups {
        for col in 0..n {
            let row = &w[col * k + g * group_size..col * k + (g + 1) * group_size];
            let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s = if amax > 0.0 { 2.0 * amax / 15.0 } else { 2.0 / 15.0 };
            let s16 = f16::from_f32(s);
            scales[g * n + col] = s16.to_f32();
            sbytes.extend_from_slice(&s16.to_le_bytes());
        }
    }
    let mut qw = vec![0u32; (k / 8) * n];
    for col in 0..n {
        for kk in 0..k {
            let s = scales[(kk / group_size) * n + col];
            let q = ((w[col * k + kk] / s).round() + 8.0).clamp(0.0, 15.0) as u32;
            qw[(kk / 8) * n + col] |= q << (4 * (kk % 8));
        }
    }
    let z = 8 - zc.offset() as u32;
    let zword = (0..8).fold(0u32, |a, i| a | (z << (4 * i)));
    let qz = vec![zword; groups * (n / 8)];
    let le = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let gi: Vec<u32> = (0..k).map(|i| (i / group_size) as u32).collect();
    GptqPacked { qweight: le(&qw), scales: sbytes, qzeros: le(&qz), g_idx: le(&gi) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::quantization::GptqLinear;
    use candle_core::{DType, Device, Tensor};

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f() * 0.1).collect()
        }
    }

    fn u32s(b: &[u8]) -> Vec<u32> {
        b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn proj<'a>(pk: &'a GptqPacked, n: usize, k: usize, g: usize) -> GptqProjBytes<'a> {
        GptqProjBytes {
            qweight: &pk.qweight,
            scales: &pk.scales,
            qzeros: &pk.qzeros,
            g_idx: Some(&pk.g_idx),
            n,
            k,
            group_size: g,
            name: "model.layers.0.mlp.experts.0.gate_proj",
        }
    }

    fn check_exact(n: usize, k: usize, g: usize, seed: u64) {
        let w = Rng(seed).vec(n * k);
        let pk = pack_gptq_sym(&w, n, k, g, ZeroConvention::True);
        let mut out = vec![0u8; q4_0_bytes(n, k)];
        repack_gptq_sym_to_q4_0(&proj(&pk, n, k, g), ZeroConvention::True, &mut out).unwrap();
        let ours = dequant_q4_0(&out, n, k);

        let cpu = Device::Cpu;
        let qweight = Tensor::from_vec(u32s(&pk.qweight), (k / 8, n), &cpu).unwrap();
        let scales_f16: Vec<half::f16> = pk
            .scales
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let scales = Tensor::from_vec(scales_f16, (k / g, n), &cpu).unwrap();
        let qzeros = Tensor::from_vec(u32s(&pk.qzeros), (k / g, n / 8), &cpu).unwrap();
        let lin = GptqLinear::from_parts(qweight, scales, qzeros, None, g).unwrap();
        let reference = lin.dequantize(DType::F32).unwrap();
        // GptqLinear::dequantize returns [out_features, in_features] = [n, k].
        assert_eq!(reference.dims(), &[n, k]);
        let reference: Vec<f32> = reference.flatten_all().unwrap().to_vec1().unwrap();
        let mismatches = ours
            .iter()
            .zip(&reference)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(mismatches, 0, "n {n} k {k} g {g}: {mismatches} f32 mismatches");
        // And the quantization tracks the input (sanity).
        let err = ours.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 0.1 / 7.0 + 1e-3, "max err {err}");
    }

    #[test]
    fn repack_exact() {
        check_exact(96, 256, 128, 1);
        check_exact(96, 256, 32, 2);
        check_exact(2048, 768, 128, 3); // down_proj shape, 6 groups
    }

    #[test]
    fn repack_v1_zeros() {
        let (n, k, g) = (64, 256, 32);
        let w = Rng(9).vec(n * k);
        let t = pack_gptq_sym(&w, n, k, g, ZeroConvention::True);
        let v1 = pack_gptq_sym(&w, n, k, g, ZeroConvention::V1Offset);
        assert_ne!(t.qzeros, v1.qzeros);
        let mut a = vec![0u8; q4_0_bytes(n, k)];
        let mut b = vec![0u8; q4_0_bytes(n, k)];
        repack_gptq_sym_to_q4_0(&proj(&t, n, k, g), ZeroConvention::True, &mut a).unwrap();
        repack_gptq_sym_to_q4_0(&proj(&v1, n, k, g), ZeroConvention::V1Offset, &mut b).unwrap();
        assert_eq!(a, b);
        // Wrong convention is caught as asymmetric.
        let e = repack_gptq_sym_to_q4_0(&proj(&v1, n, k, g), ZeroConvention::True, &mut b);
        assert!(matches!(e, Err(RepackError::Asymmetric { zero: 7, .. })));
    }

    #[test]
    fn repack_rejects_asym() {
        let (n, k, g) = (64, 128, 32);
        let mut pk = pack_gptq_sym(&Rng(4).vec(n * k), n, k, g, ZeroConvention::True);
        // Group 2, column 13 -> word (2 * 8 + 1), nibble 5 := 9.
        let wi = 2 * (n / 8) + 13 / 8;
        let mut v = u32_at(&pk.qzeros, wi);
        v = (v & !(0xF << 20)) | (9 << 20);
        pk.qzeros[4 * wi..4 * wi + 4].copy_from_slice(&v.to_le_bytes());
        let mut out = vec![0u8; q4_0_bytes(n, k)];
        let e = repack_gptq_sym_to_q4_0(&proj(&pk, n, k, g), ZeroConvention::True, &mut out)
            .unwrap_err();
        assert_eq!(
            e,
            RepackError::Asymmetric {
                tensor: "model.layers.0.mlp.experts.0.gate_proj.qzeros".into(),
                group: 2,
                col: 13,
                zero: 9
            }
        );
        assert!(e.to_string().contains("gate_proj.qzeros"));
    }

    #[test]
    fn repack_rejects_desc_act() {
        let (n, k, g) = (64, 128, 32);
        let mut pk = pack_gptq_sym(&Rng(5).vec(n * k), n, k, g, ZeroConvention::True);
        // Swap g_idx[31] (group 0) and g_idx[32] (group 1).
        let (a, b) = (31 * 4, 32 * 4);
        for i in 0..4 {
            pk.g_idx.swap(a + i, b + i);
        }
        let mut out = vec![0u8; q4_0_bytes(n, k)];
        let e = repack_gptq_sym_to_q4_0(&proj(&pk, n, k, g), ZeroConvention::True, &mut out)
            .unwrap_err();
        assert!(matches!(e, RepackError::DescAct { ref tensor } if tensor.ends_with(".g_idx")));
    }

    #[test]
    fn repack_rejects_shape() {
        let (n, k) = (64, 128);
        let pk = pack_gptq_sym(&Rng(6).vec(n * k), n, k, 32, ZeroConvention::True);
        let mut out = vec![0u8; q4_0_bytes(n, k)];
        // group 16 is not a multiple of 32.
        let mut p = proj(&pk, n, k, 16);
        assert!(matches!(
            repack_gptq_sym_to_q4_0(&p, ZeroConvention::True, &mut out),
            Err(RepackError::Shape(_))
        ));
        // k not a multiple of 32.
        p.group_size = 32;
        p.k = 120;
        assert!(matches!(
            repack_gptq_sym_to_q4_0(&p, ZeroConvention::True, &mut out),
            Err(RepackError::Shape(_))
        ));
        // Wrong output size.
        let p = proj(&pk, n, k, 32);
        let mut small = vec![0u8; 10];
        assert!(matches!(
            repack_gptq_sym_to_q4_0(&p, ZeroConvention::True, &mut small),
            Err(RepackError::Shape(_))
        ));
    }
}
