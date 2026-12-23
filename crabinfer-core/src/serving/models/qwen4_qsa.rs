//! Qwen4 QSA (the sparse-attention block indexer of the `qwen4exp`
//! attention layers): the dense part (23-04) and the pinned entry point of
//! the selection path (23-05 fills in [`select_and_attend`]).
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
                Err(candle_core::Error::Msg("qwen4: 3-D (M-RoPE) positions are not implemented yet (plan 23-12)".into()))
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
/// gate and `o_proj`.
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
    let _ = (w, x_rows, q, positions, state, kv_index);
    let n = ctx.seq_lens.get(seq_index).copied().unwrap_or(0);
    Err(candle_core::Error::Msg(format!(
        "qwen4 QSA selection path not implemented yet (context {n} > bound {})",
        cfg.dense_bound()
    )))
}
