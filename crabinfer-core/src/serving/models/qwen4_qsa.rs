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

/// RoPE positions of a chunk's rows. 23-04 uses `Linear` only (text:
/// t = h = w, where interleaved M-RoPE equals 1-D NeoX RoPE); 23-12 adds the
/// image path's `ThreeD` `(t, h, w)` positions.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RopePositions<'a> {
    Linear(&'a [usize]),
    ThreeD(&'a [[usize; 3]]),
}

impl RopePositions<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            RopePositions::Linear(p) => p.len(),
            RopePositions::ThreeD(p) => p.len(),
        }
    }

    /// The text (1-D) positions; 3-D positions are 23-12's.
    pub(crate) fn linear(&self) -> Result<&[usize]> {
        match self {
            RopePositions::Linear(p) => Ok(p),
            RopePositions::ThreeD(_) => {
                Err(candle_core::Error::Msg("qwen4: 3-D (M-RoPE) positions arrive with plan 23-12".into()))
            }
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
    /// Positions of the tail rows (the first one ropes the pooled key).
    pub tail_pos: Vec<usize>,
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
    let d = x.dims()[2];
    let pos: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
    let pos = Tensor::new(pos.as_slice(), x.device())?;
    rope_reference(x, &pos, &cfg.cos, &cfg.sin, d, cfg.rope_dim, RopeStyle::Neox)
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
    let pos = positions.linear()?;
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
    let n = all.dims()[0];
    let complete = n / r;
    if complete > 0 {
        let d = cfg.d_idx;
        // [complete, r, d] -> mean over the block members
        let blocks = all.narrow(0, 0, complete * r)?.reshape((complete, r, d))?;
        let mean = (blocks.sum(1)? / r as f64)?;
        let normed = candle_nn::ops::rms_norm(&mean.contiguous()?, &w.k_norm, cfg.rms_eps)?;
        let first: Vec<usize> = (0..complete).map(|b| all_pos[b * r]).collect();
        let roped = rope_rows(&normed.reshape((complete, 1, d))?, &first, cfg)?.reshape((complete, d))?;
        state.pooled = Some(match &state.pooled {
            Some(p) => Tensor::cat(&[p, &roped], 0)?,
            None => roped,
        });
    }
    let rest = n - complete * r;
    state.raw_tail = if rest > 0 { Some(all.narrow(0, complete * r, rest)?.contiguous()?) } else { None };
    state.tail_pos = all_pos.split_off(complete * r);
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
// Readbacks (selection path only, never on the dense path), per QSA layer
// per sequence per step:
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
pub(crate) fn indexer_queries(cfg: &QsaConfig, w: &IndexerWeights, x_rows: &Tensor, positions: &[usize]) -> Result<Tensor> {
    let t = x_rows.dims()[0];
    let q = x_rows.matmul(&w.q_proj.t()?)?.reshape((t, cfg.n_idx_heads, cfg.d_idx))?;
    let q = candle_nn::ops::rms_norm(&q.contiguous()?, &w.q_norm, cfg.rms_eps)?;
    rope_rows(&q, positions, cfg)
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
    let pos = positions.linear()?;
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
            let q_idx = indexer_queries(cfg, w, x_rows, pos)?;
            let s = block_scores(cfg, &q_idx, pooled, pos)?;
            (Some(q_idx), Some(s))
        }
        _ => (None, None),
    };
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
