//! Host-side PLE n-gram table for `qwen4exp` (`per_layer_token_embd.weight`).
//!
//! The real table is `[128, 160003584]` Q5_0 (14 GB; 82 GB as F32), so it is
//! never loaded as a `QTensor` (research Pitfall 2 / Pattern 5). [`PleTable`]
//! memory-maps the GGUF file, locates the tensor at
//! `ct.tensor_data_offset + tensor_infos[name].offset`, and dequantizes only
//! the gathered rows on the host (ports of ggml `dequantize_row_q5_0` /
//! `dequantize_row_q8_0`, bit-identical to candle's `to_float`).
//!
//! Row ids: [`ngram_context`] + [`ple_rows`] mirror llama.cpp
//! `llm_graph_input_qwen4exp_ple::set_input` (qwen4exp.cpp, b12977):
//! wrapping u64 multiply/XOR of the n-gram, `% vocab[h] + offset[h]` per head,
//! an EOS at or before a predecessor cuts the window, a missing predecessor
//! reads as EOS, and the token's own EOS does not cut its own context.

use std::fs::File;
use std::sync::Arc;

use candle_core::quantized::{gguf_file, GgmlDType};
use candle_core::Result;

/// GGUF name of the table.
pub const PLE_TABLE_TENSOR: &str = "per_layer_token_embd.weight";

fn fail(m: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("qwen4exp PLE table: {m}"))
}

/// Memory-mapped `per_layer_token_embd` (GGUF dims `[dim, rows]`).
#[derive(Clone)]
pub struct PleTable {
    mmap: Arc<memmap2::Mmap>,
    /// Byte offset of row 0 in the file.
    start: usize,
    dtype: GgmlDType,
    rows: usize,
    dim: usize,
    row_bytes: usize,
}

impl std::fmt::Debug for PleTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleTable")
            .field("dtype", &self.dtype)
            .field("rows", &self.rows)
            .field("dim", &self.dim)
            .field("start", &self.start)
            .finish()
    }
}

/// Bytes of one row of `dim` values of `dtype`, for the dtypes the host
/// dequantizer supports.
fn row_bytes(dtype: GgmlDType, dim: usize) -> Result<usize> {
    let (block, bytes) = match dtype {
        GgmlDType::Q5_0 => (32, 22),
        GgmlDType::Q8_0 => (32, 34),
        GgmlDType::F16 => (1, 2),
        GgmlDType::F32 => (1, 4),
        other => return Err(fail(format!("{PLE_TABLE_TENSOR} has type {other:?}; the host table reads Q5_0, Q8_0, F16 or F32"))),
    };
    if !dim.is_multiple_of(block) {
        return Err(fail(format!("row length {dim} is not a multiple of the {dtype:?} block size {block}")));
    }
    Ok(dim / block * bytes)
}

impl PleTable {
    /// Map `file` (the GGUF `ct` was read from) and locate the table.
    pub fn open(file: &File, ct: &gguf_file::Content) -> Result<Self> {
        Self::open_tensor(file, ct, PLE_TABLE_TENSOR)
    }

    /// Any 2-D `[rows, dim]` tensor of a host-readable type (Q5_0, Q8_0,
    /// F16, F32) as a host row table. 23-04 uses it for `token_embd` too
    /// (Q8_0 in the real file), so embedding rows are dequantized on the
    /// host from the mmap like llama.cpp's CPU `get_rows`.
    pub fn open_tensor(file: &File, ct: &gguf_file::Content, name: &str) -> Result<Self> {
        let info = ct.tensor_infos.get(name).ok_or_else(|| fail(format!("no tensor {name}")))?;
        let (rows, dim) = info.shape.dims2().map_err(|e| fail(format!("{name}: {e}")))?;
        let rb = row_bytes(info.ggml_dtype, dim).map_err(|e| fail(format!("{name}: {e}")))?;
        // SAFETY: read-only map of a model file; like every mmap-based model
        // loader this assumes the file is not truncated while mapped.
        let mmap = unsafe { memmap2::Mmap::map(file) }.map_err(|e| fail(format!("mmap: {e}")))?;
        let start = ct.tensor_data_offset.checked_add(info.offset).ok_or_else(|| fail("offset overflow"))? as usize;
        let need = start.checked_add(rows.checked_mul(rb).ok_or_else(|| fail("size overflow"))?).ok_or_else(|| fail("size overflow"))?;
        if need > mmap.len() {
            return Err(fail(format!("table needs bytes {start}..{need}, file has {}", mmap.len())));
        }
        Ok(Self { mmap: Arc::new(mmap), start, dtype: info.ggml_dtype, rows, dim, row_bytes: rb })
    }

    /// Whether [`Self::open_tensor`] can read a tensor of `dtype`.
    pub fn host_readable(dtype: GgmlDType) -> bool {
        matches!(dtype, GgmlDType::Q5_0 | GgmlDType::Q8_0 | GgmlDType::F16 | GgmlDType::F32)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Values per row (`embedding_length_per_layer_input`).
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    /// Raw bytes of row `r`.
    pub fn row_raw(&self, r: usize) -> Result<&[u8]> {
        if r >= self.rows {
            return Err(fail(format!("row {r} out of range ({} rows)", self.rows)));
        }
        let o = self.start + r * self.row_bytes;
        Ok(&self.mmap[o..o + self.row_bytes])
    }

    /// Dequantize `rows` into `out` (`rows.len() * dim` values, row-major).
    pub fn gather(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        if out.len() != rows.len() * self.dim {
            return Err(fail(format!("gather: out has {} values for {} rows x {}", out.len(), rows.len(), self.dim)));
        }
        for (r, y) in rows.iter().zip(out.chunks_exact_mut(self.dim)) {
            let src = self.row_raw(*r as usize)?;
            match self.dtype {
                GgmlDType::Q5_0 => dequantize_row_q5_0(src, y),
                GgmlDType::Q8_0 => dequantize_row_q8_0(src, y),
                GgmlDType::F16 => {
                    for (v, b) in y.iter_mut().zip(src.chunks_exact(2)) {
                        *v = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                    }
                }
                GgmlDType::F32 => {
                    for (v, b) in y.iter_mut().zip(src.chunks_exact(4)) {
                        *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
                _ => unreachable!("checked in open"),
            }
        }
        Ok(())
    }

    /// PLE embeddings `[tokens.len(), n_heads * dim]` (row-major, heads in
    /// order, as llama.cpp's `ple_embd`) for `tokens`, where `history` holds
    /// the tokens before `tokens[0]` in the same sequence (oldest first; empty
    /// at the sequence start).
    pub fn embed_tokens(&self, cfg: &PleHashConfig, history: &[u32], tokens: &[u32]) -> Result<Vec<f32>> {
        let nh = cfg.n_heads();
        let mut ids = vec![0u32; nh];
        let mut out = vec![0f32; tokens.len() * nh * self.dim];
        let mut ctx_tokens: Vec<u32> = history.iter().rev().take(cfg.ngram_size - 1).rev().copied().collect();
        for (i, &t) in tokens.iter().enumerate() {
            let ctx = ngram_context(&ctx_tokens, t, cfg.eos_token_id);
            ple_rows(ctx, &cfg.layer_multipliers, &cfg.head_vocab_sizes, &cfg.head_offsets, cfg.heads_per_ngram, &mut ids);
            self.gather(&ids, &mut out[i * nh * self.dim..(i + 1) * nh * self.dim])?;
            ctx_tokens.push(t);
            if ctx_tokens.len() > cfg.ngram_size - 1 {
                ctx_tokens.remove(0);
            }
        }
        Ok(out)
    }
}

/// The hash constants of `qwen4exp.ple.*` (n-gram size 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHashConfig {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleHashConfig {
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
}

/// `ctx[0] = token`, `ctx[1]`, `ctx[2]` = the previous tokens (from
/// `history`, oldest first), cut to `eos` as llama.cpp `set_input` does:
/// once a predecessor is missing or equals `eos`, it and every older slot
/// read as `eos`. The token's own value is never replaced.
pub fn ngram_context(history: &[u32], token: u32, eos: u32) -> [i64; 3] {
    let mut ctx = [token as i64, eos as i64, eos as i64];
    let mut cut = false;
    for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
        let t = if cut { None } else { history.len().checked_sub(s).map(|i| history[i]) };
        cut = cut || t.is_none() || t == Some(eos);
        *slot = if cut { eos as i64 } else { t.unwrap() as i64 };
    }
    ctx
}

/// The `2 * per_gram` table rows of one token: for n in {2, 3},
/// `mixed = XOR_{j<n} (ctx[j] as u64).wrapping_mul(mult[j])` and
/// `row[h] = mixed % vocab[h] + off[h]` for the `per_gram` heads of order n
/// (llama.cpp `set_input`; `(uint64_t) ctx * mult` wraps in C as well).
pub fn ple_rows(ctx: [i64; 3], mult: &[u64], vocab: &[u64], off: &[u64], per_gram: usize, out: &mut [u32]) {
    for n in 2..=3usize {
        let mut mixed = (ctx[0] as u64).wrapping_mul(mult[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(mult[j]);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            out[h] = (mixed % vocab[h] + off[h]) as u32;
        }
    }
}

/// ggml `dequantize_row_q5_0`: blocks of `d: f16, qh: u32, qs: [u8; 16]`.
fn dequantize_row_q5_0(src: &[u8], y: &mut [f32]) {
    for (b, yb) in src.chunks_exact(22).zip(y.chunks_exact_mut(32)) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..22];
        for j in 0..16 {
            let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((qs[j] & 0x0F) | xh_0) as i32 - 16;
            let x1 = ((qs[j] >> 4) | xh_1) as i32 - 16;
            yb[j] = (x0 as f32) * d;
            yb[j + 16] = (x1 as f32) * d;
        }
    }
}

/// ggml `dequantize_row_q8_0`: blocks of `d: f16, qs: [i8; 32]`.
fn dequantize_row_q8_0(src: &[u8], y: &mut [f32]) {
    for (b, yb) in src.chunks_exact(34).zip(y.chunks_exact_mut(32)) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        for j in 0..32 {
            yb[j] = (b[2 + j] as i8 as f32) * d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::testing::tiny_moe::Xorshift;
    use crate::serving::testing::tiny_qwen4_gguf::{
        load_qwen4_fixture_golden, write_tiny_qwen4_gguf, TinyQwen4Params, ENDOFTEXT_ID,
    };
    use candle_core::quantized::QTensor;
    use candle_core::{Device, Tensor};

    fn hash_cfg(p: &TinyQwen4Params) -> PleHashConfig {
        PleHashConfig {
            ngram_size: p.ple_ngram,
            heads_per_ngram: p.ple_heads_per_ngram,
            eos_token_id: ENDOFTEXT_ID,
            layer_multipliers: p.ple_multipliers.to_vec(),
            head_offsets: p.ple_head_offsets(),
            head_vocab_sizes: p.ple_vocab_sizes.clone(),
        }
    }

    fn open(path: &std::path::Path) -> (PleTable, gguf_file::Content) {
        let mut f = File::open(path).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        (PleTable::open(&f, &ct).unwrap(), ct)
    }

    /// 50 random rows: host gather == candle `QTensor::dequantize` of the
    /// whole (tiny) table, bit for bit; for the fixture's Q5_0 table and for
    /// Q8_0 / F16 / F32 tables written here.
    #[test]
    fn qwen4_ple_table_rows_match_dequantize() {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen4_gguf(&d.path().join("fx"), &TinyQwen4Params::default()).unwrap();
        let mut rng = Xorshift(0x51E_0042);
        let mut check = |path: &std::path::Path, want: GgmlDType| {
            let (t, ct) = open(path);
            assert_eq!(t.dtype(), want);
            let full = ct
                .tensor(&mut File::open(path).unwrap(), PLE_TABLE_TENSOR, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            assert_eq!((full.len(), full[0].len()), (t.rows(), t.dim()));
            let rows: Vec<u32> = (0..50).map(|_| (rng.next() % t.rows() as u64) as u32).collect();
            let mut out = vec![0f32; rows.len() * t.dim()];
            t.gather(&rows, &mut out).unwrap();
            for (r, got) in rows.iter().zip(out.chunks_exact(t.dim())) {
                let want: Vec<u32> = full[*r as usize].iter().map(|v| v.to_bits()).collect();
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want, "{want_t:?} row {r}", want_t = t.dtype());
            }
            assert!(t.row_raw(t.rows()).is_err());
        };
        check(&s.gguf_path, GgmlDType::Q5_0);
        for dt in [GgmlDType::Q8_0, GgmlDType::F16, GgmlDType::F32] {
            let vals = Xorshift(7).vec(96 * 64, 1.0);
            let q = QTensor::quantize(&Tensor::from_vec(vals, (96, 64), &Device::Cpu).unwrap(), dt).unwrap();
            let p = d.path().join(format!("{dt:?}.gguf"));
            let arch = gguf_file::Value::String("qwen4exp".into());
            gguf_file::write(&mut File::create(&p).unwrap(), &[("general.architecture", &arch)], &[(PLE_TABLE_TENSOR, &q)])
                .unwrap();
            check(&p, dt);
        }
    }

    /// Context cut rules (llama.cpp `set_input`) and the u64 wrapping hash.
    #[test]
    fn qwen4_ple_ngram_context_rules() {
        const E: u32 = 9;
        assert_eq!(ngram_context(&[], 5, E), [5, 9, 9], "sequence start: missing predecessors read as EOS");
        assert_eq!(ngram_context(&[4], 5, E), [5, 4, 9]);
        assert_eq!(ngram_context(&[3, 4], 5, E), [5, 4, 3]);
        assert_eq!(ngram_context(&[1, 3, 4], 5, E), [5, 4, 3], "only the last two count");
        assert_eq!(ngram_context(&[3, E], 5, E), [5, 9, 9], "EOS right before cuts everything at or before it");
        assert_eq!(ngram_context(&[E, 4], 5, E), [5, 4, 9], "EOS two back cuts only that slot");
        assert_eq!(ngram_context(&[3, 4], E, E), [9, 4, 3], "the token's own EOS does not cut its context");
        // hash: wrapping u64 products (the real multipliers overflow at once)
        let m = [23703573157769u64, 20109073645365, 8052911324071];
        let (v, o) = ([101u64, 103, 107, 109], [0u64, 101, 204, 311]);
        let mut out = [0u32; 4];
        ple_rows([263, 46, 116], &m, &v, &o, 2, &mut out);
        let m2 = 263u64.wrapping_mul(m[0]) ^ 46u64.wrapping_mul(m[1]);
        let m3 = m2 ^ 116u64.wrapping_mul(m[2]);
        assert_eq!(out, [(m2 % 101) as u32, (m2 % 103 + 101) as u32, (m3 % 107 + 204) as u32, (m3 % 109 + 311) as u32]);
    }

    /// The dense golden's prompt ("...mat.<|endoftext|>Hi", 24 ids): the host
    /// `[T, 256]` PLE embeddings equal llama.cpp's `ple_embd` node (printed
    /// edge values of rows 0-2 and 21-23 = sequence start, the EOS itself and
    /// the two tokens it cuts; plus the sum over all values).
    #[test]
    fn qwen4_ple_rows_match_llamacpp() {
        let g = load_qwen4_fixture_golden("fixture_dense.json").unwrap();
        assert!(g.llama_refused.is_none());
        assert!(g.prompt_ids.contains(&ENDOFTEXT_ID), "dense golden prompt carries the PLE reset token");
        let p = TinyQwen4Params::dense_f32();
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen4_gguf(d.path(), &p).unwrap();
        assert_eq!(crate::serving::testing::tiny_moe::sha256_file(&s.gguf_path).unwrap(), g.fixture_sha256, "fixture drifted: rerun scripts/qwen4-fixture-golden.sh");
        let (t, _) = open(&s.gguf_path);
        let emb = t.embed_tokens(&hash_cfg(&p), &[], &g.prompt_ids).unwrap();
        let width = p.hidden;
        assert_eq!(emb.len(), g.prompt_ids.len() * width);

        let node = g.nodes.iter().find(|n| n["name"] == "ple_embd").expect("ple_embd node");
        let shape: Vec<usize> = node["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        assert_eq!(shape[..2], [width, g.prompt_ids.len()]);
        let f = |v: &serde_json::Value| v.as_f64().unwrap();
        let rows = node["rows"].as_array().unwrap();
        let idx = node["row_index"].as_array().unwrap();
        assert!(!rows.is_empty());
        // printed values have 4 decimals: half a unit of the last digit
        let tol = 5e-5 + 1e-6;
        for (r, ix) in rows.iter().zip(idx) {
            let tok = ix[2].as_u64().unwrap() as usize;
            let row = &emb[tok * width..(tok + 1) * width];
            let (head, tail) = (r[0].as_array().unwrap(), r[1].as_array().unwrap());
            for (k, v) in head.iter().enumerate() {
                assert!((row[k] as f64 - f(v)).abs() <= tol, "token {tok} col {k}: {} vs {}", row[k], f(v));
            }
            for (k, v) in tail.iter().enumerate() {
                let c = width - tail.len() + k;
                assert!((row[c] as f64 - f(v)).abs() <= tol, "token {tok} col {c}: {} vs {}", row[c], f(v));
            }
        }
        let sum: f64 = emb.iter().map(|&v| v as f64).sum();
        let want = f(&node["sum"]);
        assert!((sum - want).abs() <= 1e-3 + 1e-5 * want.abs(), "sum {sum} vs llama.cpp {want}");
        eprintln!("qwen4_ple_rows_match_llamacpp: {} tokens, sum {sum:.6} vs {want}", g.prompt_ids.len());

        // A wrong cut rule must be visible: treating the EOS as cutting its own
        // token's context changes the EOS row.
        let eos_at = g.prompt_ids.iter().position(|&t| t == ENDOFTEXT_ID).unwrap();
        let cfg = hash_cfg(&p);
        let mut good = vec![0u32; cfg.n_heads()];
        let mut bad = good.clone();
        let hist = &g.prompt_ids[..eos_at];
        ple_rows(ngram_context(hist, ENDOFTEXT_ID, ENDOFTEXT_ID), &cfg.layer_multipliers, &cfg.head_vocab_sizes, &cfg.head_offsets, cfg.heads_per_ngram, &mut good);
        let e = ENDOFTEXT_ID as i64;
        ple_rows([e, e, e], &cfg.layer_multipliers, &cfg.head_vocab_sizes, &cfg.head_offsets, cfg.heads_per_ngram, &mut bad);
        assert_ne!(good, bad);
    }
}
