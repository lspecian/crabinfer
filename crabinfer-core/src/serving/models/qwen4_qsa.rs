//! Qwen4 QSA (the sparse-attention block indexer of the `qwen4exp`
//! attention layers): the key pool and dense fast path (23-04) and the
//! selection path past the dense bound ([`select_and_attend`], 23-05; its
//! semantics and readbacks are documented above it).
//!
//! Semantics (llama.cpp qwen4exp.cpp `build_qsa_sel`, b12977):
//! - every token of an attention layer appends its raw indexer key
//!   `k_raw = Wk_i . x` (no norm, no RoPE: "pooling precedes norm and
//!   rotation, so the raw key gets neither");
//! - each complete block of `compress_ratio` consecutive tokens gets one
//!   pooled key `rope(rmsnorm(mean(k_raw over the block)) * k_norm,
//!   pos = the block's first token)`;
//! - a query scores the visible complete blocks with
//!   `sum_h relu(q_h . k_pool) / sqrt(d_idx)` and attends to the top
//!   `top_k / compress_ratio` blocks plus the incomplete tail block.
//!
//! While a sequence has at most `top_k / compress_ratio` complete blocks
//! (`total <= 2051` tokens on the real file, `<= 11` on the qsa fixture)
//! every block is selected, so QSA equals dense causal attention
//! ([`dense_ok`]); the model then uses the paged attention path and never
//! computes indexer queries or scores. The keys are still appended so that
//! crossing the bound later is correct.

use candle_core::{Result, Tensor};

use super::qwen4::{Qwen4Config, Qwen4Indexer};
use super::ForwardContext;
use crate::serving::kernels::backend::{rope_reference, RopeStyle};

/// The indexer weights of one attention layer (`q_proj`, `k_proj`,
/// `q_norm`, `k_norm`, all F32; loaded by 23-03 as [`Qwen4Indexer`]).
pub(crate) type IndexerWeights = Qwen4Indexer;

/// RoPE positions of a chunk's rows. `Linear`: text (t = h = w, where
/// interleaved M-RoPE equals 1-D NeoX RoPE). `ThreeD` (23-12): a batch with
/// image tokens; `index` is every row's token index in its sequence (KV
/// slot, causality, QSA block visibility: all in token order) and `thw` its
/// Qwen3-VL M-RoPE position `(t, h, w)` (t = h = w for text rows).
#[derive(Debug, Clone, Copy)]
pub(crate) enum RopePositions<'a> {
    Linear(&'a [usize]),
    ThreeD { index: &'a [usize], thw: &'a [[usize; 3]] },
}

impl<'a> RopePositions<'a> {
    pub(crate) fn len(&self) -> usize {
        self.index().len()
    }

    /// Token index of every row (= the RoPE position for `Linear`).
    pub(crate) fn index(&self) -> &'a [usize] {
        match *self {
            RopePositions::Linear(p) => p,
            RopePositions::ThreeD { index, .. } => index,
        }
    }

    /// Rows `a..b`.
    pub(crate) fn slice(&self, a: usize, b: usize) -> Self {
        match *self {
            RopePositions::Linear(p) => RopePositions::Linear(&p[a..b]),
            RopePositions::ThreeD { index, thw } => RopePositions::ThreeD { index: &index[a..b], thw: &thw[a..b] },
        }
    }

    /// The M-RoPE `(t, h, w)` of row `i`.
    pub(crate) fn thw(&self, i: usize) -> [usize; 3] {
        match *self {
            RopePositions::Linear(p) => [p[i]; 3],
            RopePositions::ThreeD { thw, .. } => thw[i],
        }
    }
}

/// Interleaved M-RoPE (`GGML_ROPE_TYPE_IMROPE`, Qwen3-VL / Qwen3.5): the
/// position axis (0 = t, 1 = h, 2 = w) of each of the `half` frequency
/// pairs, from `rope.dimension_sections`. ggml-cpu `ggml_mrope_cache_init`
/// with `is_imrope`: `sector = pair % sum(sections)`; `sector % 3 == 1 &&
/// sector < 3 * s[1]` -> h, `sector % 3 == 2 && sector < 3 * s[2]` -> w,
/// `sector % 3 == 0 && sector < 3 * s[0]` -> t, otherwise the fourth axis.
/// transformers `apply_interleaved_mrope` is the same map (h at pairs
/// `1, 4, .. < 3 * s[1]`, w at `2, 5, .. < 3 * s[2]`, t elsewhere). The real
/// file's [11, 11, 10, 0] gives t at 0, 3, .. 30, h at 1, 4, .. 31 and w at
/// 2, 5, .. 29. `None` when a pair would use the fourth axis (not a
/// Qwen3-VL layout; images are then refused).
pub(crate) fn mrope_axes(sections: &[i64], half: usize) -> Option<Vec<u8>> {
    let s: Vec<usize> = (0..4).map(|i| sections.get(i).copied().unwrap_or(0).max(0) as usize).collect();
    let total: usize = s.iter().sum();
    if total == 0 {
        return None;
    }
    (0..half)
        .map(|i| {
            let sector = i % total;
            if sector % 3 == 1 && sector < 3 * s[1] {
                Some(1)
            } else if sector % 3 == 2 && sector < 3 * s[2] {
                Some(2)
            } else if sector % 3 == 0 && sector < 3 * s[0] {
                Some(0)
            } else {
                None
            }
        })
        .collect()
}

/// Per-row RoPE tables `[T, half]` for M-RoPE positions: row `r`, pair `i`
/// reads the 1-D table at the position of pair `i`'s axis,
/// `cos[thw[r][axis(i)], i]` (gathered, so a text row's values are the
/// 1-D table row bit for bit).
pub(crate) fn mrope_tables(cos: &Tensor, sin: &Tensor, thw: &[[usize; 3]], axes: &[u8]) -> Result<(Tensor, Tensor)> {
    let half = cos.dims()[1];
    if axes.len() != half {
        candle_core::bail!("qwen4 M-RoPE: {} section axes for {half} frequency pairs (rope.dimension_sections not a 3-D layout)", axes.len());
    }
    let max_pos = cos.dims()[0];
    let mut idx = Vec::with_capacity(thw.len() * half);
    for p in thw {
        for (i, &a) in axes.iter().enumerate() {
            let pos = p[a as usize];
            if pos >= max_pos {
                candle_core::bail!("qwen4 M-RoPE: position {pos} past the {max_pos}-row RoPE table");
            }
            idx.push((pos * half + i) as u32);
        }
    }
    let n = thw.len();
    let idx = Tensor::from_vec(idx, n * half, cos.device())?;
    let g = |t: &Tensor| t.flatten_all()?.index_select(&idx, 0)?.reshape((n, half));
    Ok((g(cos)?, g(sin)?))
}

/// NeoX RoPE of `[n, heads, d]` rows at `positions` over the first
/// `rope_dim` dims: 1-D table rows for `Linear`, interleaved M-RoPE for
/// `ThreeD` ([`mrope_tables`], then the same `rope_reference`).
pub(crate) fn rope_any(
    x: &Tensor,
    positions: RopePositions<'_>,
    cos: &Tensor,
    sin: &Tensor,
    rope_dim: usize,
    axes: Option<&[u8]>,
) -> Result<Tensor> {
    let d = x.dims()[2];
    match positions {
        RopePositions::Linear(p) => {
            let pos: Vec<u32> = p.iter().map(|&p| p as u32).collect();
            let pos = Tensor::new(pos.as_slice(), x.device())?;
            rope_reference(x, &pos, cos, sin, d, rope_dim, RopeStyle::Neox)
        }
        RopePositions::ThreeD { thw, .. } => {
            let axes = axes.ok_or_else(|| {
                candle_core::Error::Msg("qwen4: rope.dimension_sections is not an interleaved M-RoPE layout; 3-D positions unsupported".into())
            })?;
            let (c, s) = mrope_tables(cos, sin, thw, axes)?;
            let n = thw.len() as u32;
            let ar = Tensor::arange(0u32, n, x.device())?;
            rope_reference(x, &ar, &c, &s, d, rope_dim, RopeStyle::Neox)
        }
    }
}

/// QSA / indexer parameters (one per model; every QSA layer shares the
/// compress ratio, see `Qwen4Config::validate`).
#[derive(Clone)]
pub(crate) struct QsaConfig {
    pub n_idx_heads: usize,
    pub d_idx: usize,
    pub top_k: usize,
    /// Block size of the pooled keys (`attention.compress_ratios` on
    /// attention layers; 0 = no QSA, always dense).
    pub compress_ratio: usize,
    /// Score scale `1 / sqrt(d_idx)`.
    pub scale: f32,
    pub rms_eps: f32,
    /// Rotary dims of the indexer heads (`rope.dimension_count`, NeoX pairs).
    pub rope_dim: usize,
    pub rope_theta: f32,
    /// RoPE tables `[max_pos, rope_dim / 2]` (shared with the attention layers).
    pub cos: Tensor,
    pub sin: Tensor,
    /// Interleaved M-RoPE axis per frequency pair ([`mrope_axes`]); `None`
    /// = 1-D positions only.
    pub mrope_axes: Option<Vec<u8>>,
}

impl QsaConfig {
    pub(crate) fn new(cfg: &Qwen4Config, cos: Tensor, sin: Tensor) -> Self {
        Self {
            n_idx_heads: cfg.indexer_heads,
            d_idx: cfg.indexer_head_dim,
            top_k: cfg.indexer_top_k,
            compress_ratio: cfg.qsa_block(),
            scale: 1.0 / (cfg.indexer_head_dim as f32).sqrt(),
            rms_eps: cfg.rms_eps,
            rope_dim: cfg.rope_dim,
            rope_theta: cfg.rope_theta,
            mrope_axes: mrope_axes(&cfg.rope_sections, cfg.rope_dim / 2),
            cos,
            sin,
        }
    }

    /// Complete blocks a query may select (`top_k / compress_ratio`).
    pub(crate) fn max_blocks(&self) -> usize {
        self.top_k.checked_div(self.compress_ratio).unwrap_or(usize::MAX)
    }

    /// Longest context that is still exactly dense: `max_blocks` complete
    /// blocks plus a full-but-one tail (2051 on the real file).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn dense_bound(&self) -> usize {
        if self.compress_ratio == 0 {
            return usize::MAX;
        }
        self.max_blocks() * self.compress_ratio + self.compress_ratio - 1
    }
}

/// Whether a sequence of `total_len` tokens (context after this chunk) is
/// still on the exact-dense side: `complete_blocks <= top_k / compress_ratio`.
pub(crate) fn dense_ok(total_len: usize, cfg: &QsaConfig) -> bool {
    cfg.compress_ratio == 0 || total_len / cfg.compress_ratio <= cfg.max_blocks()
}

/// One sequence's indexer keys for one attention layer.
#[derive(Clone, Default)]
pub(crate) struct IndexerLayerState {
    /// Raw keys of the incomplete tail block `[r, d_idx]`, `r < compress_ratio`.
    pub raw_tail: Option<Tensor>,
    /// Token indices of the tail rows.
    pub tail_pos: Vec<usize>,
    /// M-RoPE positions of the tail rows (the first one ropes the pooled
    /// key: llama.cpp `new_pool_pos` = the block's first member's position).
    pub tail_thw: Vec<[usize; 3]>,
    /// Pooled keys of the complete blocks `[n_blocks, d_idx]` (normed + roped).
    pub pooled: Option<Tensor>,
    /// Tokens appended so far.
    pub n_tokens: usize,
}

impl IndexerLayerState {
    pub(crate) fn n_blocks(&self) -> usize {
        self.pooled.as_ref().map(|p| p.dims()[0]).unwrap_or(0)
    }
    pub(crate) fn tail_len(&self) -> usize {
        self.raw_tail.as_ref().map(|p| p.dims()[0]).unwrap_or(0)
    }
}

/// `rope(x)` for `[n, heads, d]` rows at host `positions` (NeoX pairs over
/// the first `rope_dim` dims), using the shared tables.
pub(crate) fn rope_rows(x: &Tensor, positions: &[usize], cfg: &QsaConfig) -> Result<Tensor> {
    rope_any(x, RopePositions::Linear(positions), &cfg.cos, &cfg.sin, cfg.rope_dim, cfg.mrope_axes.as_deref())
}

/// [`rope_rows`] at M-RoPE positions; rows whose `t = h = w` everywhere
/// take the 1-D path (same values).
pub(crate) fn rope_rows_thw(x: &Tensor, thw: &[[usize; 3]], cfg: &QsaConfig) -> Result<Tensor> {
    if thw.iter().all(|p| p[0] == p[1] && p[1] == p[2]) {
        let lin: Vec<usize> = thw.iter().map(|p| p[0]).collect();
        return rope_rows(x, &lin, cfg);
    }
    let index: Vec<usize> = (0..thw.len()).collect();
    rope_any(x, RopePositions::ThreeD { index: &index, thw }, &cfg.cos, &cfg.sin, cfg.rope_dim, cfg.mrope_axes.as_deref())
}

/// Append one chunk's raw indexer keys (`x_rows` `[T, hidden]` = the layer's
/// mixed input) and pool every block the chunk completes
/// (qwen4exp.cpp `build_qsa_sel`: `indexer_k_raw`, then
/// `indexer_pool_k_new` = mean -> `index_k_norm` RMSNorm -> RoPE at the
/// block's first position). Returns the raw keys `[T, d_idx]` (for capture).
pub(crate) fn append_indexer_keys(
    cfg: &QsaConfig,
    w: &IndexerWeights,
    x_rows: &Tensor,
    positions: RopePositions<'_>,
    state: &mut IndexerLayerState,
) -> Result<Tensor> {
    let pos = positions.index();
    let t = x_rows.dims()[0];
    if pos.len() != t {
        candle_core::bail!("qwen4 indexer: {} positions for {t} rows", pos.len());
    }
    let k_raw = x_rows.matmul(&w.k_proj.t()?)?; // [T, d_idx]
    let r = cfg.compress_ratio;
    if r == 0 || t == 0 {
        state.n_tokens += t;
        return Ok(k_raw);
    }
    let all = match &state.raw_tail {
        Some(tail) => Tensor::cat(&[tail, &k_raw], 0)?,
        None => k_raw.clone(),
    };
    let mut all_pos = std::mem::take(&mut state.tail_pos);
    all_pos.extend_from_slice(pos);
    let mut all_thw = std::mem::take(&mut state.tail_thw);
    all_thw.extend((0..t).map(|i| positions.thw(i)));
    let n = all.dims()[0];
    let complete = n / r;
    if complete > 0 {
        let d = cfg.d_idx;
        // [complete, r, d] -> mean over the block members
        let blocks = all.narrow(0, 0, complete * r)?.reshape((complete, r, d))?;
        let mean = (blocks.sum(1)? / r as f64)?;
        let normed = candle_nn::ops::rms_norm(&mean.contiguous()?, &w.k_norm, cfg.rms_eps)?;
        let first: Vec<[usize; 3]> = (0..complete).map(|b| all_thw[b * r]).collect();
        let roped = rope_rows_thw(&normed.reshape((complete, 1, d))?, &first, cfg)?.reshape((complete, d))?;
        state.pooled = Some(match &state.pooled {
            Some(p) => Tensor::cat(&[p, &roped], 0)?,
            None => roped,
        });
    }
    let rest = n - complete * r;
    state.raw_tail = if rest > 0 { Some(all.narrow(0, complete * r, rest)?.contiguous()?) } else { None };
    state.tail_pos = all_pos.split_off(complete * r);
    state.tail_thw = all_thw.split_off(complete * r);
    state.n_tokens += t;
    Ok(k_raw)
}

// ─── Selection path (23-05) ───────────────────────────────────────────────
//
// Semantics, confirmed from the sources (transformers `modeling_qwen4.py`
// `Qwen4TextQSAIndexer` + `select_compression_indices`, llama.cpp
// `build_qsa_sel` / `build_attn_qsa`):
// - selection is per query row, also in prefill: row `t` at position `p`
//   sees the complete blocks `b < (p + 1) / r` (a block is visible once its
//   last member is at or before `p`; later blocks score `-inf`);
// - `score[t, b] = sum_h relu(q_i[t, h] . k_pool[b]) / sqrt(d_idx)` with
//   `q_i = rope(rmsnorm(Wq_i x) * q_norm)` at the row's position;
// - the row keeps its top `min(top_k / r, visible)` blocks (4 tokens each)
//   plus the incomplete tail `[(p + 1) / r * r, p]` (empty when `p` closes a
//   block; the row then sees its own token only if its block is selected);
// - ties: llama.cpp's `ggml_top_k` set is unordered; we take candle's
//   descending `arg_sort_last_dim` (CPU: stable, lower block first on a
//   tie). Tie order only matters for exactly equal scores at the k-th place;
//   the brute-force reference uses the stable (score desc, block asc) rule.
//
// Decode rows on Metal (23-10b) never read back: the top-k ids become a
// device block mask for the masked paged decode kernel ([`decode_on_device`]).
// 23-10 measured the host path below at ~12.5 ms per layer call at 4k
// context (5.4 ms gather + 9.8 ms attention of the gathered copies; the two
// readbacks were ~0.25 ms), i.e. ~6x slower decode past the bound.
//
// Readbacks of the host path (CPU, prefill chunks, `CRABINFER_QWEN4_QSA=host`),
// per QSA layer per sequence per step:
// - the sequence's block-table row up to its last selected paged block
//   (`ceil(ctx / 16) * 4` B: 8 KB at 32k context);
// - when the sequence has more than `top_k / r` complete blocks, the top-k
//   block ids `T * (top_k / r) * 4` B (2 KB per decode row on the real
//   model).
// Both are needed to turn the selection into gather indices on the host. A
// prefill chunk also uploads one `[tile, |union|]` u8 mask per row tile. An
// all-GPU gather (device-side top-k -> slot ids) is a later optimisation.

/// Complete blocks row `p` may select from: `(p + 1) / r`, capped at `n_blocks`.
fn visible_blocks(p: usize, r: usize, n_blocks: usize) -> usize {
    ((p + 1) / r).min(n_blocks)
}

/// Indexer queries `q_i = rope(rmsnorm(Wq_i x) * q_norm)` `[T, n_idx_heads, d_idx]`
/// (llama.cpp `indexer_q`).
pub(crate) fn indexer_queries(cfg: &QsaConfig, w: &IndexerWeights, x_rows: &Tensor, positions: RopePositions<'_>) -> Result<Tensor> {
    let t = x_rows.dims()[0];
    let q = x_rows.matmul(&w.q_proj.t()?)?.reshape((t, cfg.n_idx_heads, cfg.d_idx))?;
    let q = candle_nn::ops::rms_norm(&q.contiguous()?, &w.q_norm, cfg.rms_eps)?;
    rope_any(&q, positions, &cfg.cos, &cfg.sin, cfg.rope_dim, cfg.mrope_axes.as_deref())
}

/// Block scores `[T, n_blocks]`: `sum_h relu(q_h . k_pool) * scale`, `-inf`
/// for the blocks a row cannot see yet (llama.cpp `indexer_score`).
pub(crate) fn block_scores(cfg: &QsaConfig, q_idx: &Tensor, pooled: &Tensor, positions: &[usize]) -> Result<Tensor> {
    let (t, h, d) = q_idx.dims3()?;
    let nb = pooled.dims()[0];
    let dev = q_idx.device();
    let s = q_idx.reshape((t * h, d))?.matmul(&pooled.t()?)?.relu()?.reshape((t, h, nb))?.sum(1)?;
    let s = (s * cfg.scale as f64)?;
    let lim: Vec<u32> = positions.iter().map(|&p| visible_blocks(p, cfg.compress_ratio, nb) as u32).collect();
    if lim.iter().all(|&l| l as usize == nb) {
        return Ok(s);
    }
    let cols = Tensor::arange(0u32, nb as u32, dev)?.reshape((1, nb))?;
    let lim = Tensor::new(lim.as_slice(), dev)?.reshape((t, 1))?;
    let hidden = cols.broadcast_ge(&lim)?;
    let ninf = Tensor::new(f32::NEG_INFINITY, dev)?.to_dtype(s.dtype())?.broadcast_as(s.shape())?;
    hidden.where_cond(&ninf, &s)
}

/// Selected complete blocks per row (in arg_sort order). With at most
/// `top_k / r` complete blocks every visible block is selected and nothing
/// is sorted or read back.
fn select_blocks(cfg: &QsaConfig, scores: Option<&Tensor>, positions: &[usize], n_blocks: usize) -> Result<Vec<Vec<u32>>> {
    let kmax = cfg.max_blocks();
    let r = cfg.compress_ratio;
    if n_blocks <= kmax {
        return Ok(positions.iter().map(|&p| (0..visible_blocks(p, r, n_blocks) as u32).collect()).collect());
    }
    let scores = scores.ok_or_else(|| candle_core::Error::Msg("qwen4 QSA: scores missing".into()))?;
    // Descending; the -inf (invisible) blocks sort after every visible
    // score (a relu sum is >= 0), so a row's first `visible` ids are its picks.
    let top: Vec<Vec<u32>> = scores
        .contiguous()?
        .arg_sort_last_dim(false)?
        .narrow(1, 0, kmax)?
        .contiguous()?
        .to_device(&candle_core::Device::Cpu)?
        .to_vec2()?;
    Ok(top
        .into_iter()
        .zip(positions)
        .map(|(mut row, &p)| {
            row.truncate(kmax.min(visible_blocks(p, r, n_blocks)));
            row
        })
        .collect())
}

/// Sorted token positions row `p` attends to: the selected blocks' tokens
/// plus the incomplete tail block `[(p + 1) / r * r, p]`.
fn row_tokens(blocks: &[u32], p: usize, r: usize) -> Vec<usize> {
    let mut v: Vec<usize> = blocks.iter().flat_map(|&b| (b as usize * r)..(b as usize * r + r)).collect();
    v.extend(((p + 1) / r * r)..=p);
    v.sort_unstable();
    v
}

/// Gather the cached K/V of `tokens` (sorted, unique positions) of block-table
/// row `seq_index`: the paged blocks they touch are selected whole, then the
/// rows are picked. Returns `[|tokens|, kv_heads, head_dim]` each.
fn gather_tokens(key_cache: &Tensor, value_cache: &Tensor, block_table: &Tensor, seq_index: usize, tokens: &[usize]) -> Result<(Tensor, Tensor)> {
    let (_, nkv, vhd, bs) = value_cache.dims4()?;
    let (_, _, k_outer, _, k_x) = key_cache.dims5()?;
    let dev = key_cache.device();
    let Some(&last) = tokens.last() else {
        candle_core::bail!("qwen4 QSA: empty selection");
    };
    let need = last / bs + 1;
    let row: Vec<i64> = block_table
        .get(seq_index)?
        .narrow(0, 0, need)?
        .to_device(&candle_core::Device::Cpu)?
        .to_dtype(candle_core::DType::I64)?
        .to_vec1()?;
    let mut logical: Vec<usize> = tokens.iter().map(|&p| p / bs).collect();
    logical.dedup();
    let mut slot_of = vec![usize::MAX; need];
    for (i, &b) in logical.iter().enumerate() {
        slot_of[b] = i;
    }
    let phys: Vec<u32> = logical.iter().map(|&b| row[b] as u32).collect();
    let local: Vec<u32> = tokens.iter().map(|&p| (slot_of[p / bs] * bs + p % bs) as u32).collect();
    let n = phys.len();
    let ids = Tensor::from_vec(phys, n, dev)?;
    // K: [nb, H, D/x, BS, x] -> [nb, BS, H, D/x, x] -> [nb*BS, H, D]
    let k = key_cache.index_select(&ids, 0)?.permute((0, 3, 1, 2, 4))?.contiguous()?.reshape((n * bs, nkv, k_outer * k_x))?;
    // V: [nb, H, D, BS] -> [nb, BS, H, D] -> [nb*BS, H, D]
    let v = value_cache.index_select(&ids, 0)?.permute((0, 3, 1, 2))?.contiguous()?.reshape((n * bs, nkv, vhd))?;
    let li = Tensor::from_vec(local, tokens.len(), dev)?;
    Ok((k.index_select(&li, 0)?, v.index_select(&li, 0)?))
}

/// `[kv_heads, n, d]` -> `[kv_heads * n_rep, n, d]` (kv head `j` serves
/// query heads `j * n_rep ..`).
fn repeat_heads(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (h, n, d) = x.dims3()?;
    x.unsqueeze(1)?.expand((h, n_rep, n, d))?.reshape((h * n_rep, n, d))
}

/// Attention of `q` `[T, H, D]` over the gathered union keys `k`/`v`
/// `[U, Hkv, D]` (positions `union`), row `i` restricted to `rows[i]` by an
/// additive mask (skipped when every row sees the whole union, e.g. decode).
/// Tiled over rows like the dense SDPA. Returns `[T, H, D]`.
fn attend_selected(q: &Tensor, k: &Tensor, v: &Tensor, rows: &[Vec<usize>], union: &[usize]) -> Result<Tensor> {
    let (t, nh, hd) = q.dims3()?;
    let nkv = k.dims()[1];
    let u = union.len();
    let scale = 1.0 / (hd as f64).sqrt();
    let k = repeat_heads(&k.to_dtype(q.dtype())?.transpose(0, 1)?.contiguous()?, nh / nkv)?; // [H, U, D]
    let v = repeat_heads(&v.to_dtype(q.dtype())?.transpose(0, 1)?.contiguous()?, nh / nkv)?;
    let need_mask = rows.iter().any(|r| r.len() != u);
    let tile = super::attention::sdpa_tile_rows(nh, u);
    let mut outs = Vec::with_capacity(t.div_ceil(tile));
    let mut r0 = 0;
    while r0 < t {
        let r1 = (r0 + tile).min(t);
        let n = r1 - r0;
        let q_t = q.narrow(0, r0, n)?.transpose(0, 1)?.contiguous()?; // [H, n, D]
        let w = (q_t.matmul(&k.t()?)? * scale)?; // [H, n, U]
        let w = if need_mask {
            let mut m = vec![1u8; n * u];
            for (i, row) in rows[r0..r1].iter().enumerate() {
                for p in row {
                    let j = union.binary_search(p).map_err(|_| candle_core::Error::Msg("qwen4 QSA: token not in union".into()))?;
                    m[i * u + j] = 0;
                }
            }
            let m = Tensor::from_vec(m, (1, n, u), q.device())?.broadcast_as(w.shape())?;
            let ninf = Tensor::new(f32::NEG_INFINITY, q.device())?.to_dtype(w.dtype())?.broadcast_as(w.shape())?;
            m.where_cond(&ninf, &w)?
        } else {
            w
        };
        let p = candle_nn::ops::softmax_last_dim(&w)?;
        outs.push(p.matmul(&v)?.transpose(0, 1)?.contiguous()?); // [n, H, D]
        r0 = r1;
    }
    if outs.len() == 1 {
        Ok(outs.pop().unwrap())
    } else {
        Tensor::cat(&outs, 0)
    }
}

/// Whether a decode row past the bound on Metal takes the all-GPU path
/// ([`decode_on_device`], the default) or the host-gather path
/// (`CRABINFER_QWEN4_QSA=host`, for A/B runs). Tests can override it per
/// thread with [`trace::force_host`].
#[cfg(feature = "metal")]
fn device_decode_enabled() -> bool {
    #[cfg(test)]
    if trace::host_forced() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRABINFER_QWEN4_QSA").map(|v| v != "host").unwrap_or(true))
}

/// One decode row (position `context_len - 1`) past the bound, entirely on
/// the GPU (23-10b): device top-k (`arg_sort_last_dim`, the same op and order
/// as [`select_blocks`]) -> `scatter` into a per-block f32 mask -> the masked
/// paged decode kernel (`qsa_paged_attention.metal`), which reads the paged
/// cache directly and always attends the incomplete tail. No readback, no
/// gather. Returns `[1, n_heads, head_dim]` in `q`'s dtype.
#[cfg(feature = "metal")]
fn decode_on_device(
    cfg: &QsaConfig,
    q: &Tensor,
    scores: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    ctx: &ForwardContext<'_>,
    seq_index: usize,
) -> Result<Tensor> {
    use candle_core::DType;

    use crate::serving::kernels::{metal_dispatch, HeadSize};
    let kmax = cfg.max_blocks();
    let (_, nb) = scores.dims2()?;
    let dev = q.device();
    let ids = scores.contiguous()?.arg_sort_last_dim(false)?.narrow(1, 0, kmax)?.contiguous()?;
    let mask = Tensor::zeros((1, nb), DType::F32, dev)?.scatter(&ids, &Tensor::ones((1, kmax), DType::F32, dev)?, 1)?;
    let (_, nh, hd) = q.dims3()?;
    let nkv = value_cache.dims()[1];
    let (act, cache) = (q.dtype(), key_cache.dtype());
    let qc = q.to_dtype(cache)?.contiguous()?;
    let out = Tensor::zeros((1, nh, hd), cache, dev)?;
    let config = metal_dispatch::PagedAttentionConfig {
        head_size: HeadSize::from_usize(hd).ok_or_else(|| candle_core::Error::Msg(format!("qwen4 QSA: head size {hd}")))?,
        num_kv_heads: nkv,
        scale: 1.0 / (hd as f32).sqrt(),
        max_context_len: ctx.seq_lens[seq_index],
    };
    metal_dispatch::qsa_paged_attention(
        &out,
        &qc,
        key_cache,
        value_cache,
        &ctx.block_table.narrow(0, seq_index, 1)?,
        &ctx.context_lens.narrow(0, seq_index, 1)?,
        &mask,
        cfg.compress_ratio,
        &config,
    )?;
    out.to_dtype(act)
}

/// QSA selection + attention for one sequence whose context is past the
/// dense bound. Pinned signature (23-04); 23-05 fills in the body without a
/// call-site or signature change.
///
/// - `x_rows` `[T, hidden]`: this layer's mixed input rows of the chunk
///   (the indexer query input);
/// - `q` `[T, n_heads, head_dim]`: normed + roped main-attention queries;
/// - `positions`: RoPE positions of the `T` rows;
/// - `state`: this sequence's indexer keys for this layer, already appended
///   for the chunk (the chunk's K/V are already in the paged cache);
/// - `seq_index`: the sequence's index in `ctx` (`query_start_loc` /
///   block-table row); `kv_index`: index into `ctx.kv_caches`.
///
/// Returns `[T, n_heads, head_dim]`: the attention output before the output
/// gate and `o_proj`. Exact for any context (at or below the dense bound it
/// selects every causal token, i.e. equals dense attention).
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_and_attend(
    cfg: &QsaConfig,
    w: &IndexerWeights,
    x_rows: &Tensor,
    q: &Tensor,
    positions: RopePositions<'_>,
    state: &mut IndexerLayerState,
    ctx: &ForwardContext<'_>,
    seq_index: usize,
    kv_index: usize,
) -> candle_core::Result<Tensor> {
    // Token indices: causality / block visibility; `positions` ropes the indexer queries.
    let pos = positions.index();
    let t = x_rows.dims()[0];
    let r = cfg.compress_ratio;
    if r == 0 {
        candle_core::bail!("qwen4 QSA: selection path called on a layer without a compress ratio");
    }
    if pos.len() != t || q.dims()[0] != t {
        candle_core::bail!("qwen4 QSA: {} positions / {} query rows for {t} input rows", pos.len(), q.dims()[0]);
    }
    if ctx.kv_quant.is_some() {
        candle_core::bail!("qwen4 QSA: quantized KV is not supported");
    }
    if pos.iter().any(|&p| p >= state.n_tokens) {
        candle_core::bail!("qwen4 QSA: row position past the {} indexed tokens (keys not appended?)", state.n_tokens);
    }
    let nb = state.n_blocks();
    #[cfg(test)]
    let tracing = trace::active();
    #[cfg(not(test))]
    let tracing = false;
    let need_scores = nb > cfg.max_blocks();
    let (q_idx, scores) = match &state.pooled {
        Some(pooled) if need_scores || tracing => {
            let q_idx = indexer_queries(cfg, w, x_rows, positions)?;
            let s = block_scores(cfg, &q_idx, pooled, pos)?;
            (Some(q_idx), Some(s))
        }
        _ => (None, None),
    };
    #[cfg(feature = "metal")]
    if let Some(s) = scores.as_ref() {
        let seq_len = ctx.seq_lens.get(seq_index).copied().unwrap_or(0);
        if t == 1
            && need_scores
            && device_decode_enabled()
            && matches!(q.device(), candle_core::Device::Metal(_))
            && seq_len == state.n_tokens
            && pos[0] + 1 == seq_len
            && nb == seq_len / r
        {
            let (kc, vc) = ctx
                .kv_caches
                .get(kv_index)
                .ok_or_else(|| candle_core::Error::Msg(format!("qwen4 QSA: no KV cache {kv_index}")))?;
            let out = decode_on_device(cfg, q, s, kc, vc, ctx, seq_index)?;
            #[cfg(test)]
            if tracing {
                let blocks = select_blocks(cfg, Some(s), pos, nb)?;
                let rows: Vec<Vec<usize>> = blocks.iter().zip(pos).map(|(b, &p)| row_tokens(b, p, r)).collect();
                trace::record(&q_idx, &scores, state.pooled.as_ref(), pos, &blocks, &rows)?;
            }
            return Ok(out);
        }
    }
    let blocks = select_blocks(cfg, scores.as_ref(), pos, nb)?;
    let rows: Vec<Vec<usize>> = blocks.iter().zip(pos).map(|(b, &p)| row_tokens(b, p, r)).collect();
    let mut union: Vec<usize> = rows.iter().flatten().copied().collect();
    union.sort_unstable();
    union.dedup();
    #[cfg(test)]
    if tracing {
        trace::record(&q_idx, &scores, state.pooled.as_ref(), pos, &blocks, &rows)?;
    }
    let _ = q_idx;
    let (kc, vc) = ctx
        .kv_caches
        .get(kv_index)
        .ok_or_else(|| candle_core::Error::Msg(format!("qwen4 QSA: no KV cache {kv_index}")))?;
    let (k, v) = gather_tokens(kc, vc, ctx.block_table, seq_index, &union)?;
    attend_selected(q, &k, &v, &rows, &union)
}

/// Test-only trace of the selection path (thread-local, so the parallel
/// test runner cannot mix runs): what llama.cpp prints as `indexer_q`,
/// `indexer_score`, `indexer_top_k` and `kq_mask_qsa`, one entry per
/// `select_and_attend` call.
#[cfg(test)]
pub(crate) mod trace {
    use std::cell::RefCell;

    use candle_core::{Device, Result, Tensor};

    #[derive(Debug, Clone)]
    pub(crate) struct QsaTrace {
        pub positions: Vec<usize>,
        /// `indexer_q` `[T, n_idx_heads, d_idx]` values and dims.
        pub q_idx: Option<(Vec<usize>, Vec<f32>)>,
        /// `[T][n_blocks]`, `-inf` = invisible.
        pub scores: Option<Vec<Vec<f32>>>,
        /// Pooled keys `[n_blocks][d_idx]`.
        pub pooled: Option<Vec<Vec<f32>>>,
        pub blocks: Vec<Vec<u32>>,
        /// Sorted attended positions per row.
        pub tokens: Vec<Vec<usize>>,
    }

    thread_local! {
        static TRACE: RefCell<Option<Vec<QsaTrace>>> = const { RefCell::new(None) };
        static FORCE_HOST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Force the host-gather selection path on this thread (Metal A/B tests).
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) fn force_host(on: bool) {
        FORCE_HOST.with(|f| f.set(on));
    }
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) fn host_forced() -> bool {
        FORCE_HOST.with(|f| f.get())
    }

    pub(crate) fn start() {
        TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
    }
    pub(crate) fn take() -> Vec<QsaTrace> {
        TRACE.with(|t| t.borrow_mut().take()).unwrap_or_default()
    }
    pub(crate) fn active() -> bool {
        TRACE.with(|t| t.borrow().is_some())
    }

    pub(super) fn record(
        q_idx: &Option<Tensor>,
        scores: &Option<Tensor>,
        pooled: Option<&Tensor>,
        positions: &[usize],
        blocks: &[Vec<u32>],
        tokens: &[Vec<usize>],
    ) -> Result<()> {
        let host = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(candle_core::DType::F32);
        let q_idx = match q_idx {
            Some(q) => Some((q.dims().to_vec(), host(q)?.flatten_all()?.to_vec1()?)),
            None => None,
        };
        let scores = match scores {
            Some(s) => Some(host(s)?.to_vec2()?),
            None => None,
        };
        let pooled = match pooled {
            Some(p) => Some(host(p)?.to_vec2()?),
            None => None,
        };
        let e = QsaTrace { positions: positions.to_vec(), q_idx, scores, pooled, blocks: blocks.to_vec(), tokens: tokens.to_vec() };
        TRACE.with(|t| {
            if let Some(v) = t.borrow_mut().as_mut() {
                v.push(e);
            }
        });
        Ok(())
    }
}

/// Plain-Rust QSA reference over host f32 data (tests).
#[cfg(test)]
pub(crate) struct BruteForceInput<'a> {
    /// `[T, hidden]` indexer input rows.
    pub x_rows: &'a [f32],
    pub hidden: usize,
    /// `[n_idx_heads * d_idx, hidden]`.
    pub q_proj: &'a [f32],
    pub q_norm: &'a [f32],
    /// `[n_blocks, d_idx]` pooled keys.
    pub pooled: &'a [f32],
    /// RoPE tables `[max_pos, rope_dim / 2]`.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub positions: &'a [usize],
    /// `[T, heads, head_dim]` main queries (roped).
    pub q: &'a [f32],
    /// `[ctx, kv_heads, head_dim]` (position order).
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

#[cfg(test)]
pub(crate) struct BruteForceOutput {
    /// `[T][n_blocks]` scores (`-inf` invisible).
    pub scores: Vec<Vec<f32>>,
    /// Selected blocks per row, sorted ascending.
    pub blocks: Vec<Vec<usize>>,
    /// Attended positions per row, sorted.
    pub tokens: Vec<Vec<usize>>,
    /// `[T, heads, head_dim]`.
    pub out: Vec<f32>,
}

/// Brute-force QSA: indexer q (matmul, RMSNorm, NeoX partial RoPE), block
/// scores, stable top-k (score desc, block asc), token expansion + tail,
/// masked softmax attention. Everything in f32/f64 on the host.
#[cfg(test)]
pub(crate) fn brute_force_reference(cfg: &QsaConfig, inp: &BruteForceInput<'_>) -> BruteForceOutput {
    let (ih, d, r) = (cfg.n_idx_heads, cfg.d_idx, cfg.compress_ratio);
    let hidden = inp.hidden;
    let nb = inp.pooled.len() / d;
    let half = cfg.rope_dim / 2;
    let t = inp.positions.len();
    let (nh, nkv, hd) = (inp.heads, inp.kv_heads, inp.head_dim);
    let mut scores = Vec::with_capacity(t);
    let mut blocks = Vec::with_capacity(t);
    let mut tokens = Vec::with_capacity(t);
    let mut out = vec![0f32; t * nh * hd];
    for (ti, &p) in inp.positions.iter().enumerate() {
        let x = &inp.x_rows[ti * hidden..(ti + 1) * hidden];
        // indexer q per head
        let mut qh = vec![vec![0f32; d]; ih];
        for (h, qv) in qh.iter_mut().enumerate() {
            for (j, o) in qv.iter_mut().enumerate() {
                let wrow = &inp.q_proj[(h * d + j) * hidden..(h * d + j + 1) * hidden];
                *o = wrow.iter().zip(x).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32;
            }
            let ms = qv.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>() / d as f64;
            let inv = 1.0 / (ms + cfg.rms_eps as f64).sqrt();
            for (j, o) in qv.iter_mut().enumerate() {
                *o = (*o as f64 * inv) as f32 * inp.q_norm[j];
            }
            let (c, s) = (&inp.cos[p * half..(p + 1) * half], &inp.sin[p * half..(p + 1) * half]);
            for i in 0..half {
                let (a, b) = (qv[i], qv[i + half]);
                qv[i] = a * c[i] - b * s[i];
                qv[i + half] = b * c[i] + a * s[i];
            }
        }
        let vis = visible_blocks(p, r, nb);
        let row: Vec<f32> = (0..nb)
            .map(|b| {
                if b >= vis {
                    return f32::NEG_INFINITY;
                }
                let kb = &inp.pooled[b * d..(b + 1) * d];
                let s: f64 = qh.iter().map(|qv| qv.iter().zip(kb).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>().max(0.0)).sum();
                (s * cfg.scale as f64) as f32
            })
            .collect();
        let mut order: Vec<usize> = (0..vis).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        order.truncate(cfg.max_blocks().min(vis));
        order.sort_unstable();
        let toks = row_tokens(&order.iter().map(|&b| b as u32).collect::<Vec<_>>(), p, r);
        // attention
        let scale = 1.0 / (hd as f64).sqrt();
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let qv = &inp.q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
            let logits: Vec<f64> = toks
                .iter()
                .map(|&j| {
                    let kv = &inp.k[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                    qv.iter().zip(kv).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() * scale
                })
                .collect();
            let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f64 = e.iter().sum();
            let mut acc = vec![0f64; hd];
            for (wgt, &j) in e.iter().zip(&toks) {
                let vv = &inp.v[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                for (a, &x) in acc.iter_mut().zip(vv) {
                    *a += wgt / z * x as f64;
                }
            }
            for (o, a) in out[(ti * nh + h) * hd..(ti * nh + h + 1) * hd].iter_mut().zip(acc) {
                *o = a as f32;
            }
        }
        scores.push(row);
        blocks.push(order);
        tokens.push(toks);
    }
    BruteForceOutput { scores, blocks, tokens, out }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::*;
    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::attention::{precompute_rope, PagedAttentionLayer};

    // Real Qwen4-35B-A3B dims of an attention layer (the hidden size only
    // feeds the indexer projections, so a small one keeps the test fast).
    const HIDDEN: usize = 64;
    const IDX_HEADS: usize = 4;
    const D_IDX: usize = 128;
    const TOP_K: usize = 2048;
    const RATIO: usize = 4;
    const HEADS: usize = 16;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const ROPE_DIM: usize = 64;
    const MAX_POS: usize = 4096;

    /// splitmix64 + Box-Muller (no rand dependency, stable across platforms).
    struct Rng(u64);
    impl Rng {
        fn u(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }
        fn n(&mut self) -> f32 {
            let (a, b) = (self.u().max(1e-300), self.u());
            ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
        }
        fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
            (0..n).map(|_| self.n() * s).collect()
        }
    }

    /// Host data of one synthetic sequence of `ctx` tokens.
    struct Synth {
        ctx: usize,
        x: Vec<f32>,
        q_proj: Vec<f32>,
        k_proj: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        /// main queries of the last `Q_ROWS` positions `[Q_ROWS, H, D]`
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        /// logical block -> physical block (shuffled)
        table: Vec<i32>,
    }

    /// Query rows generated (the decode row is the last of them).
    const Q_ROWS: usize = 7;

    impl Synth {
        fn new(ctx: usize, seed: u64) -> Self {
            let mut r = Rng(seed);
            let hs = 1.0 / (HIDDEN as f32).sqrt();
            let n_phys = ctx.div_ceil(BLOCK_SIZE) + 29;
            let mut table: Vec<i32> = (0..n_phys as i32).collect();
            for i in (1..table.len()).rev() {
                let j = (r.u() * (i + 1) as f64) as usize % (i + 1);
                table.swap(i, j);
            }
            Self {
                ctx,
                x: r.vec(ctx * HIDDEN, 1.0),
                q_proj: r.vec(IDX_HEADS * D_IDX * HIDDEN, hs),
                k_proj: r.vec(D_IDX * HIDDEN, hs),
                q_norm: (0..D_IDX).map(|_| 1.0 + 0.1 * r.n()).collect(),
                k_norm: (0..D_IDX).map(|_| 1.0 + 0.1 * r.n()).collect(),
                q: r.vec(Q_ROWS * HEADS * HEAD_DIM, 1.0),
                k: r.vec(ctx * KV_HEADS * HEAD_DIM, 1.0),
                v: r.vec(ctx * KV_HEADS * HEAD_DIM, 1.0),
                table,
            }
        }
    }

    fn qsa_config(dev: &Device) -> QsaConfig {
        let (cos, sin) = precompute_rope(ROPE_DIM, 1e7, MAX_POS, dev).unwrap();
        QsaConfig {
            n_idx_heads: IDX_HEADS,
            d_idx: D_IDX,
            top_k: TOP_K,
            compress_ratio: RATIO,
            scale: 1.0 / (D_IDX as f32).sqrt(),
            rms_eps: 1e-6,
            rope_dim: ROPE_DIM,
            rope_theta: 1e7,
            cos,
            sin,
            mrope_axes: None,
        }
    }

    /// The synthetic sequence on `dev`: weights, indexer state (keys
    /// appended in two chunks: `ctx - Q_ROWS`, then the query rows), the
    /// paged cache filled through the backend at the shuffled slots.
    struct Setup {
        cfg: QsaConfig,
        w: IndexerWeights,
        x: Tensor,
        q: Tensor,
        state: IndexerLayerState,
        kv: Vec<(Tensor, Tensor)>,
        table: Tensor,
        backend: Box<dyn KernelBackend>,
        dev: Device,
    }

    impl Setup {
        fn new(s: &Synth, dev: &Device) -> Self {
            Self::new_with(s, dev, DType::F32)
        }

        /// As [`Self::new`] with a `kv_dtype` paged cache (K/V cast on write).
        fn new_with(s: &Synth, dev: &Device, kv_dtype: DType) -> Self {
            let cfg = qsa_config(dev);
            let w = IndexerWeights {
                q_proj: Tensor::from_slice(&s.q_proj, (IDX_HEADS * D_IDX, HIDDEN), dev).unwrap(),
                k_proj: Tensor::from_slice(&s.k_proj, (D_IDX, HIDDEN), dev).unwrap(),
                q_norm: Tensor::from_slice(&s.q_norm, D_IDX, dev).unwrap(),
                k_norm: Tensor::from_slice(&s.k_norm, D_IDX, dev).unwrap(),
            };
            let x = Tensor::from_slice(&s.x, (s.ctx, HIDDEN), dev).unwrap();
            let mut state = IndexerLayerState::default();
            let split = s.ctx - Q_ROWS;
            let pos: Vec<usize> = (0..s.ctx).collect();
            append_indexer_keys(&cfg, &w, &x.narrow(0, 0, split).unwrap(), RopePositions::Linear(&pos[..split]), &mut state).unwrap();
            append_indexer_keys(&cfg, &w, &x.narrow(0, split, Q_ROWS).unwrap(), RopePositions::Linear(&pos[split..]), &mut state).unwrap();
            assert_eq!(state.n_tokens, s.ctx);
            assert_eq!(state.n_blocks(), s.ctx / RATIO);

            let backend = detect_backend(Some(dev));
            let kv = allocate_kv_caches(1, s.table.len(), KV_HEADS, HEAD_DIM, BLOCK_SIZE, kv_dtype, dev).unwrap();
            let slots: Vec<i32> = (0..s.ctx).map(|p| s.table[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32).collect();
            let k = Tensor::from_slice(&s.k, (s.ctx, KV_HEADS, HEAD_DIM), dev).unwrap().to_dtype(kv_dtype).unwrap();
            let v = Tensor::from_slice(&s.v, (s.ctx, KV_HEADS, HEAD_DIM), dev).unwrap().to_dtype(kv_dtype).unwrap();
            let sm = Tensor::from_slice(&slots, s.ctx, dev).unwrap();
            backend.reshape_and_cache(&k, &v, &kv[0].0, &kv[0].1, &sm).unwrap();
            let table = Tensor::from_slice(&s.table, (1, s.table.len()), dev).unwrap();
            let q = Tensor::from_slice(&s.q, (Q_ROWS, HEADS, HEAD_DIM), dev).unwrap();
            Self { cfg, w, x, q, state, kv, table, backend, dev: dev.clone() }
        }

        /// `select_and_attend` for the last `rows` positions (1 = decode).
        /// Returns (selected blocks per row from the trace, output host).
        fn run(&mut self, ctx_len: usize, rows: usize) -> (Vec<Vec<u32>>, Vec<f32>) {
            let pos: Vec<usize> = (ctx_len - rows..ctx_len).collect();
            let parts = ctx_parts(&self.table, &self.kv, self.backend.as_ref(), &self.dev, ctx_len, rows);
            let ctx = parts.ctx();
            let x = self.x.narrow(0, ctx_len - rows, rows).unwrap();
            let q = self.q.narrow(0, Q_ROWS - rows, rows).unwrap();
            trace::start();
            let out = select_and_attend(&self.cfg, &self.w, &x, &q, RopePositions::Linear(&pos), &mut self.state, &ctx, 0, 0).unwrap();
            let tr = trace::take();
            assert_eq!(out.dims(), &[rows, HEADS, HEAD_DIM]);
            let out: Vec<f32> = out.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            (tr.into_iter().next().unwrap().blocks, out)
        }

        /// One untraced decode call (no readback; timing).
        #[cfg(feature = "metal")]
        fn call(&mut self, ctx_len: usize) -> Tensor {
            let pos = [ctx_len - 1];
            let parts = ctx_parts(&self.table, &self.kv, self.backend.as_ref(), &self.dev, ctx_len, 1);
            let x = self.x.narrow(0, ctx_len - 1, 1).unwrap();
            let q = self.q.narrow(0, Q_ROWS - 1, 1).unwrap();
            select_and_attend(&self.cfg, &self.w, &x, &q, RopePositions::Linear(&pos), &mut self.state, &parts.ctx(), 0, 0).unwrap()
        }

        #[cfg(feature = "metal")]
        fn ctx_for(&self, ctx_len: usize, rows: usize) -> CtxParts<'_> {
            ctx_parts(&self.table, &self.kv, self.backend.as_ref(), &self.dev, ctx_len, rows)
        }

        fn cos_sin_host(&self) -> (Vec<f32>, Vec<f32>) {
            let h = |t: &Tensor| t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            (h(&self.cfg.cos), h(&self.cfg.sin))
        }

        fn pooled_host(&self) -> Vec<f32> {
            self.state.pooled.as_ref().unwrap().to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap()
        }
    }

    /// The owned tensors of a single-sequence [`ForwardContext`].
    struct CtxParts<'a> {
        table: &'a Tensor,
        kv: &'a [(Tensor, Tensor)],
        backend: &'a dyn KernelBackend,
        positions: Tensor,
        slots: Tensor,
        cl: Tensor,
        seq_lens: [usize; 1],
        qsl: [usize; 2],
        rows: usize,
    }

    impl CtxParts<'_> {
        fn ctx(&self) -> ForwardContext<'_> {
            ForwardContext {
                positions: &self.positions,
                block_table: self.table,
                slot_mapping: &self.slots,
                context_lens: &self.cl,
                query_start_loc: &self.qsl,
                seq_lens: &self.seq_lens,
                kv_caches: self.kv,
                max_context_len: self.seq_lens[0],
                is_all_decode: self.rows == 1,
                backend: self.backend,
                kv_quant: None,
                seq_ids: None,
                token_ids: None,
            }
        }
    }

    fn ctx_parts<'a>(table: &'a Tensor, kv: &'a [(Tensor, Tensor)], backend: &'a dyn KernelBackend, dev: &Device, ctx_len: usize, rows: usize) -> CtxParts<'a> {
        let pos_i: Vec<i64> = (ctx_len - rows..ctx_len).map(|p| p as i64).collect();
        CtxParts {
            table,
            kv,
            backend,
            positions: Tensor::from_slice(&pos_i, rows, dev).unwrap(),
            slots: Tensor::zeros(rows, DType::I32, dev).unwrap(),
            cl: Tensor::from_slice(&[ctx_len as i32], 1, dev).unwrap(),
            seq_lens: [ctx_len],
            qsl: [0, rows],
            rows,
        }
    }

    fn brute(setup: &Setup, s: &Synth, rows: usize) -> BruteForceOutput {
        let (cos, sin) = setup.cos_sin_host();
        let pooled = setup.pooled_host();
        let pos: Vec<usize> = (s.ctx - rows..s.ctx).collect();
        let qh = HEADS * HEAD_DIM;
        brute_force_reference(
            &setup.cfg,
            &BruteForceInput {
                x_rows: &s.x[(s.ctx - rows) * HIDDEN..],
                hidden: HIDDEN,
                q_proj: &s.q_proj,
                q_norm: &s.q_norm,
                pooled: &pooled,
                cos: &cos,
                sin: &sin,
                positions: &pos,
                q: &s.q[(Q_ROWS - rows) * qh..],
                k: &s.k,
                v: &s.v,
                heads: HEADS,
                kv_heads: KV_HEADS,
                head_dim: HEAD_DIM,
            },
        )
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    fn sorted(v: &[u32]) -> Vec<usize> {
        let mut v: Vec<usize> = v.iter().map(|&b| b as usize).collect();
        v.sort_unstable();
        v
    }

    /// Smallest gap at the top-k boundary over the rows (inf when a row
    /// selects every visible block).
    fn boundary_gap(b: &BruteForceOutput, kmax: usize) -> f32 {
        b.scores
            .iter()
            .map(|row| {
                let mut s: Vec<f32> = row.iter().copied().filter(|v| v.is_finite()).collect();
                if s.len() <= kmax {
                    return f32::INFINITY;
                }
                s.sort_by(|a, b| b.total_cmp(a));
                s[kmax - 1] - s[kmax]
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// The first seed (from 1) whose 2,600-token data has no near-tie at
    /// the top-k boundary, so the selection is well defined in f32.
    fn separated_synth(ctx: usize) -> Synth {
        for seed in 1..32u64 {
            let s = Synth::new(ctx, seed);
            let setup = Setup::new(&s, &Device::Cpu);
            let b = brute(&setup, &s, Q_ROWS);
            if boundary_gap(&b, setup.cfg.max_blocks()) > 1e-3 {
                return s;
            }
        }
        panic!("no well-separated seed");
    }

    const CTX_SPARSE: usize = 2600;

    /// 2,600 tokens (650 blocks > 512) at real dims, paged with a shuffled
    /// block table: a decode row and a 7-row prefill chunk select the same
    /// blocks as the brute-force reference and agree to < 1e-4.
    #[test]
    fn qwen4_qsa_selection_matches_bruteforce() {
        let s = separated_synth(CTX_SPARSE);
        let mut setup = Setup::new(&s, &Device::Cpu);
        let kmax = setup.cfg.max_blocks();
        assert_eq!(kmax, 512);
        assert!(!dense_ok(CTX_SPARSE, &setup.cfg));
        let b = brute(&setup, &s, Q_ROWS);
        for rows in [1, Q_ROWS] {
            let (blocks, out) = setup.run(CTX_SPARSE, rows);
            let off = Q_ROWS - rows;
            for (i, got) in blocks.iter().enumerate() {
                assert_eq!(got.len(), kmax, "row {i}: a full top-k");
                assert_eq!(sorted(got), b.blocks[off + i], "rows={rows} row {i}: selected blocks");
            }
            let want = &b.out[off * HEADS * HEAD_DIM..];
            let d = max_abs(&out, want);
            assert!(d < 1e-4, "rows={rows}: max |d| {d:e} vs brute force");
            eprintln!("qwen4_qsa_selection_matches_bruteforce: rows={rows} max |d| {d:.2e}");
        }
        // the selection is sparse: 650 - 512 blocks dropped per row, and the
        // last row (p = 2599 closes block 649) has no tail
        assert_eq!(b.tokens[Q_ROWS - 1].len(), kmax * RATIO);
        assert_eq!(b.tokens[Q_ROWS - 2].len(), kmax * RATIO + 3, "p = 2598: 649 visible blocks, 3-token tail");
    }

    /// At exactly the dense bound (2051 tokens: 512 complete blocks + a
    /// 3-token tail) the selection path equals dense paged attention, for a
    /// decode row and a 7-row chunk; one token more is past the bound.
    #[test]
    fn qwen4_qsa_dense_bound_is_exact() {
        let s = Synth::new(2051, 7);
        let mut setup = Setup::new(&s, &Device::Cpu);
        let cfg = setup.cfg.clone();
        assert_eq!(cfg.dense_bound(), 2051);
        assert!(dense_ok(2051, &cfg) && !dense_ok(2052, &cfg));
        assert_eq!(setup.state.n_blocks(), cfg.max_blocks());
        let paged = PagedAttentionLayer::with_rope(HEADS, KV_HEADS, HEAD_DIM, cfg.cos.clone(), cfg.sin.clone(), RopeStyle::Neox);
        for rows in [1, Q_ROWS] {
            let (blocks, out) = setup.run(2051, rows);
            assert!(blocks.iter().zip(2051 - rows..).all(|(b, p)| b.len() == visible_blocks(p, RATIO, 512)));
            // dense reference: the paged layer over the same cache (it
            // rewrites the chunk's K/V with the same values)
            let pos: Vec<i64> = (2051 - rows..2051).map(|p| p as i64).collect();
            let slots: Vec<i32> = (2051 - rows..2051).map(|p| s.table[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32).collect();
            let positions = Tensor::from_slice(&pos, rows, &Device::Cpu).unwrap();
            let sm = Tensor::from_slice(&slots, rows, &Device::Cpu).unwrap();
            let cl = Tensor::from_slice(&[2051i32], 1, &Device::Cpu).unwrap();
            let kvr = |src: &[f32]| Tensor::from_slice(&src[(2051 - rows) * KV_HEADS * HEAD_DIM..], (rows, KV_HEADS, HEAD_DIM), &Device::Cpu).unwrap();
            let ctx = ForwardContext {
                positions: &positions,
                block_table: &setup.table,
                slot_mapping: &sm,
                context_lens: &cl,
                query_start_loc: &[0, rows],
                seq_lens: &[2051],
                kv_caches: &setup.kv,
                max_context_len: 2051,
                is_all_decode: rows == 1,
                backend: setup.backend.as_ref(),
                kv_quant: None,
                seq_ids: None,
                token_ids: None,
            };
            let q = setup.q.narrow(0, Q_ROWS - rows, rows).unwrap();
            let dense = paged.forward_roped(&q, &kvr(&s.k), &kvr(&s.v), &ctx, 0).unwrap();
            let dense: Vec<f32> = dense.flatten_all().unwrap().to_vec1().unwrap();
            let d = max_abs(&out, &dense);
            assert!(d < 1e-4, "rows={rows}: selection vs dense max |d| {d:e}");
            eprintln!("qwen4_qsa_dense_bound_is_exact: rows={rows} max |d| {d:.2e}");
        }
    }

    /// The brute-force data on Metal vs CPU: same selected blocks, output
    /// within 1e-3 (f32).
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_qsa_selection_matches_cpu() {
        let Some(metal) = crate::serving::testing::metal_test_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let _g = crate::serving::testing::gpu_test_lock();
        let s = separated_synth(CTX_SPARSE);
        let mut cpu = Setup::new(&s, &Device::Cpu);
        let mut gpu = Setup::new(&s, &metal);
        for rows in [1, Q_ROWS] {
            let (bc, oc) = cpu.run(CTX_SPARSE, rows);
            let (bg, og) = gpu.run(CTX_SPARSE, rows);
            for (i, (a, b)) in bc.iter().zip(&bg).enumerate() {
                assert_eq!(sorted(a), sorted(b), "rows={rows} row {i}: Metal vs CPU selection");
            }
            let d = max_abs(&oc, &og);
            assert!(d < 1e-3, "rows={rows}: Metal vs CPU max |d| {d:e}");
            eprintln!("metal_qsa_selection_matches_cpu: rows={rows} max |d| {d:.2e}");
        }
    }

    /// Metal: the all-GPU decode path (device top-k -> mask -> masked paged
    /// kernel) against the host-gather path on the same device and cache,
    /// for F32 and F16 caches and tails of 0..3 tokens: same selected blocks,
    /// same output (F16: the kernel also rounds q and the output to f16).
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_qsa_decode_kernel_matches_host() {
        let Some(metal) = crate::serving::testing::metal_test_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let _g = crate::serving::testing::gpu_test_lock();
        for (ctx_len, dt, seed) in [(2052, DType::F32, 11), (2053, DType::F16, 12), (2600, DType::F32, 13), (2603, DType::F16, 14), (4074, DType::F32, 15), (4075, DType::F16, 16)] {
            let s = Synth::new(ctx_len, seed);
            let mut g = Setup::new_with(&s, &metal, dt);
            trace::force_host(true);
            let (bh, oh) = g.run(ctx_len, 1);
            trace::force_host(false);
            let (bd, od) = g.run(ctx_len, 1);
            assert_eq!(bh, bd, "ctx {ctx_len} {dt:?}: device vs host selection");
            assert_eq!(bd[0].len(), g.cfg.max_blocks());
            let d = max_abs(&oh, &od);
            let tol = if dt == DType::F32 { 1e-4 } else { 5e-4 };
            assert!(d < tol, "ctx {ctx_len} {dt:?}: device vs host max |d| {d:e}");
            eprintln!("metal_qsa_decode_kernel_matches_host: ctx={ctx_len} {dt:?} max |d| {d:.2e}");
        }
        // A whole 512-token kernel partition with no selected block (scores
        // of blocks 0..128 forced to 0): the masked partition must drop out.
        let ctx_len = 4074;
        let s = Synth::new(ctx_len, 17);
        let g = Setup::new(&s, &metal);
        let nb = g.state.n_blocks();
        let mut sc: Vec<f32> = (0..nb).map(|b| 1.0 + ((b * 7919) % 1013) as f32 / 1013.0).collect();
        sc[..128].iter_mut().for_each(|v| *v = 0.0);
        let scores = Tensor::from_vec(sc, (1, nb), &metal).unwrap();
        let p = ctx_len - 1;
        let blocks = select_blocks(&g.cfg, Some(&scores), &[p], nb).unwrap();
        assert!(blocks[0].iter().all(|&b| b >= 128));
        let rows: Vec<Vec<usize>> = blocks.iter().map(|b| row_tokens(b, p, RATIO)).collect();
        let (k, v) = gather_tokens(&g.kv[0].0, &g.kv[0].1, &g.table, 0, &rows[0]).unwrap();
        let q = g.q.narrow(0, Q_ROWS - 1, 1).unwrap();
        let host = attend_selected(&q, &k, &v, &rows, &rows[0]).unwrap();
        let ctx = g.ctx_for(ctx_len, 1);
        let dev_out = decode_on_device(&g.cfg, &q, &scores, &g.kv[0].0, &g.kv[0].1, &ctx.ctx(), 0).unwrap();
        let h = |t: &Tensor| t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (a, b) = (h(&host), h(&dev_out));
        assert!(b.iter().all(|v| v.is_finite()), "masked partition produced non-finite output");
        let d = max_abs(&a, &b);
        assert!(d < 1e-4, "masked partition: device vs host max |d| {d:e}");
        eprintln!("metal_qsa_decode_kernel_matches_host: masked partition max |d| {d:.2e}");
    }

    /// Timing probe (informational): one decode `select_and_attend` call at
    /// real attention dims on Metal (host-gather path vs the all-GPU path,
    /// F32 and F16 caches) next to the dense paged decode over the same
    /// context. Run with `--release ... qsa_probe_decode_timing -- --ignored --nocapture`.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu timing probe"]
    fn qsa_probe_decode_timing() {
        let Some(metal) = crate::serving::testing::metal_test_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let _g = crate::serving::testing::gpu_test_lock();
        let iters = 30;
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        for dt in [DType::F32, DType::F16] {
            for ctx_len in [2600, 4074] {
                let s = Synth::new(ctx_len, 3);
                let mut g = Setup::new_with(&s, &metal, dt);
                let mut line = format!("qsa_timing ctx={ctx_len} kv={dt:?}");
                for host in [true, false] {
                    trace::force_host(host);
                    for _ in 0..3 {
                        g.call(ctx_len);
                    }
                    metal.synchronize().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        g.call(ctx_len);
                    }
                    metal.synchronize().unwrap();
                    line += &format!(" {}_ms={:.3}", if host { "host" } else { "device" }, ms(t0) / iters as f64);
                }
                trace::force_host(false);
                // dense paged decode over the same context (what <= 2051 runs)
                let paged = PagedAttentionLayer::with_rope(HEADS, KV_HEADS, HEAD_DIM, g.cfg.cos.clone(), g.cfg.sin.clone(), RopeStyle::Neox);
                let p = ctx_len - 1;
                let kvr = |src: &[f32]| Tensor::from_slice(&src[p * KV_HEADS * HEAD_DIM..], (1, KV_HEADS, HEAD_DIM), &metal).unwrap();
                let (k1, v1) = (kvr(&s.k), kvr(&s.v));
                let q = g.q.narrow(0, Q_ROWS - 1, 1).unwrap();
                let mut c = g.ctx_for(ctx_len, 1);
                c.slots = Tensor::from_slice(&[s.table[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32], 1, &metal).unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = paged.forward_roped(&q, &k1, &v1, &c.ctx(), 0).unwrap();
                }
                metal.synchronize().unwrap();
                line += &format!(" dense_paged_ms={:.3}", ms(t0) / iters as f64);
                eprintln!("{line}");
            }
        }
    }
}
