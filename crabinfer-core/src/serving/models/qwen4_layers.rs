//! Qwen4 (`qwen4exp`) layer math as device-generic candle ops (plan 23-04).
//!
//! Every function mirrors one llama.cpp graph builder of
//! `~/.crabinfer/qwen4-ref/llamacpp/qwen4exp.cpp` (b12977), cited above each
//! block. Row tensors are `[T, ...]` (candle row-major), i.e. the llama.cpp
//! dims reversed: llama.cpp `hc_mixed [n_embd, T]` is `[T, n_embd]` here,
//! the residual streams `[n_embd, hc, T]` are `[T, hc, n_embd]`.
//!
//! Per-sequence state (GDN conv + delta state, PLE conv history) is passed in
//! as `&mut Tensor` for ONE sequence chunk; the model loops the sequences of
//! a batch (`query_start_loc`). Stateless per-token blocks (HC mix/combine,
//! MoE, the attention projections) run on the whole batch.
//!
//! GGUF pitfalls honoured here (research "Common Pitfalls"): no `+1` on any
//! norm (all gammas are folded or plain), `ssm_a` is already `-exp(A_log)`,
//! GDN V heads are tiled (v-head j uses k-head `j mod k_heads`), the GDN
//! output gate is `sigmoid(z)`, and the hyper-connection grouped RMSNorms
//! replace every layer norm (the final mixer replaces `output_norm`).

use std::collections::HashMap;

use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Result, Tensor, D};

use super::attention::PagedAttentionLayer;
use super::moe::{ExecutorChoice, MoeBlock, MoeStats, RouterConfig, SharedExpert};
use super::qwen4::{Qwen4Attn, Qwen4Config, Qwen4FinalMix, Qwen4Gdn, Qwen4HcMix, Qwen4Moe, Qwen4Ple};
use super::qwen4_qsa::{self, IndexerLayerState, QsaConfig, RopePositions};
use super::{ForwardContext, SwiGluMlp};
use crate::serving::kernels::backend::RopeStyle;
use crate::serving::quantization::MaybeQuantizedLinear;

// ─── Node capture (test / debug only) ─────────────────────────────────────

/// Statistics of one captured node, in llama-eval-callback's format.
#[derive(Debug, Clone)]
pub struct NodeStat {
    /// llama.cpp node name (`hc_mixed-0`, `result_output`, ...).
    pub name: String,
    /// 0-based repeat of `name` within one forward (names like `hc_mixed-N`
    /// occur twice per layer).
    pub occurrence: usize,
    /// ggml shape `[ne0, ne1, ne2, ne3]` (= candle dims reversed, padded with 1).
    pub shape: [usize; 4],
    /// Sum over all values (f64 accumulation).
    pub sum: f64,
    /// Printed edge rows: `(first values, last values)` along ne0, as
    /// llama-eval-callback prints them (all values in `.0` when ne0 <= 6).
    pub rows: Vec<(Vec<f32>, Vec<f32>)>,
    /// `[i3, i2, i1]` of each printed row (first/last 3 of each outer dim).
    pub row_index: Vec<[usize; 3]>,
    /// Every value, candle row-major (= ggml ne0-fastest) order.
    pub values: Vec<f32>,
}

/// Indices llama-eval-callback prints along a dim of size `n` (n = 3).
pub(crate) fn edge_indices(n: usize) -> Vec<usize> {
    if n <= 6 {
        (0..n).collect()
    } else {
        vec![0, 1, 2, n - 3, n - 2, n - 1]
    }
}

impl NodeStat {
    fn from_values(name: String, occurrence: usize, dims: &[usize], values: Vec<f32>) -> Self {
        let mut shape = [1usize; 4];
        for (i, &d) in dims.iter().rev().take(4).enumerate() {
            shape[i] = d;
        }
        // dims beyond 4 fold into ne3 (never happens for the named nodes)
        if dims.len() > 4 {
            shape[3] = dims[..dims.len() - 3].iter().product();
        }
        let sum = values.iter().map(|&v| v as f64).sum();
        let [ne0, ne1, ne2, ne3] = shape;
        let mut rows = Vec::new();
        let mut row_index = Vec::new();
        for i3 in edge_indices(ne3) {
            for i2 in edge_indices(ne2) {
                for i1 in edge_indices(ne1) {
                    let base = ((i3 * ne2 + i2) * ne1 + i1) * ne0;
                    let row = &values[base..base + ne0];
                    let (head, tail) = if ne0 <= 6 {
                        (row.to_vec(), Vec::new())
                    } else {
                        (row[..3].to_vec(), row[ne0 - 3..].to_vec())
                    };
                    rows.push((head, tail));
                    row_index.push([i3, i2, i1]);
                }
            }
        }
        Self { name, occurrence, shape, sum, rows, row_index, values }
    }
}

/// Collects [`NodeStat`]s during a forward. Off by default: the model holds
/// `Option<NodeCapture>` and every capture point is one `if let Some(..)`,
/// so the production path never reads anything back.
#[derive(Debug, Default)]
pub struct NodeCapture {
    /// Names to record: a full name (`hc_mixed-0`) or a base name without
    /// the layer suffix (`hc_mixed` = every layer). `None` = everything.
    filter: Option<Vec<String>>,
    occ: HashMap<String, usize>,
    pub stats: Vec<NodeStat>,
}

fn base_name(name: &str) -> &str {
    match name.rsplit_once('-') {
        Some((b, n)) if !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) => b,
        _ => name,
    }
}

impl NodeCapture {
    pub fn new(filter: Option<Vec<String>>) -> Self {
        Self { filter, occ: HashMap::new(), stats: Vec::new() }
    }

    pub fn wants(&self, name: &str) -> bool {
        match &self.filter {
            None => true,
            Some(f) => f.iter().any(|n| n == name || n == base_name(name)),
        }
    }

    /// Record `t` (any float dtype/device; copied to the host as F32).
    pub fn record(&mut self, name: &str, t: &Tensor) -> Result<()> {
        if !self.wants(name) {
            return Ok(());
        }
        let occ = self.occ.entry(name.to_string()).or_insert(0);
        let o = *occ;
        *occ += 1;
        let dims = t.dims().to_vec();
        let values: Vec<f32> = t.to_dtype(DType::F32)?.flatten_all()?.to_device(&Device::Cpu)?.to_vec1()?;
        self.stats.push(NodeStat::from_values(name.to_string(), o, &dims, values));
        Ok(())
    }

    /// Reset the per-forward occurrence counters (one forward = one graph).
    pub fn begin_forward(&mut self) {
        self.occ.clear();
    }
}

/// Capture `t` as `name()` when capture is on (the name is only formatted then).
#[inline]
pub(crate) fn rec(cap: &mut Option<NodeCapture>, name: impl FnOnce() -> String, t: &Tensor) -> Result<()> {
    if let Some(c) = cap {
        c.record(&name(), t)?;
    }
    Ok(())
}

// ─── Small helpers ────────────────────────────────────────────────────────

/// `x / sqrt(mean(x^2) + eps)` over the last dim (ggml `rms_norm`, no gamma).
pub(crate) fn rms_unit(x: &Tensor, eps: f32) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    x.broadcast_div(&(ms + eps as f64)?.sqrt()?)
}

/// `rms_norm(x) * gamma` over the last dim with a `[d]` gamma (candle's fused op).
pub(crate) fn rms_gamma(x: &Tensor, gamma: &Tensor, eps: f32) -> Result<Tensor> {
    candle_nn::ops::rms_norm(&x.contiguous()?, gamma, eps)
}

/// Numerically stable `softplus(x) = log(1 + exp(x))` (ggml `softplus`).
pub(crate) fn softplus(x: &Tensor) -> Result<Tensor> {
    // relu(x) + log(1 + exp(-|x|))
    let tail = (x.abs()?.neg()?.exp()? + 1.0)?.log()?;
    x.relu()? + tail
}

/// Causal depthwise conv over rows with a carried history.
///
/// `x` `[T, C]`, `state` `[S, C]` with `S = (K - 1) * dilation`, `w` `[C, K]`:
/// `out[t] = sum_k w[:, k] * cat(state, x)[t + k * dilation]` (so tap
/// `K - 1` reads `x[t]`), and the new state is the last `S` rows of
/// `cat(state, x)`. GDN: `ggml_ssm_conv` after `build_conv_state_at`
/// (dilation 1); PLE: the im2col dilated conv of `build_ple` (dilation =
/// n-gram size). Chunked calls equal one call over the concatenation.
pub(crate) fn causal_conv(x: &Tensor, state: &mut Tensor, w: &Tensor, dilation: usize) -> Result<Tensor> {
    let (t, c) = x.dims2()?;
    let (s, sc) = state.dims2()?;
    let (wc, k) = w.dims2()?;
    if sc != c || wc != c || s != (k - 1) * dilation {
        candle_core::bail!("causal_conv: x {:?} state {:?} w {:?} dilation {dilation}", x.dims(), state.dims(), w.dims());
    }
    let input = Tensor::cat(&[&*state, x], 0)?; // [S + T, C]
    let wt = w.t()?.contiguous()?; // [K, C]
    let mut out: Option<Tensor> = None;
    for kk in 0..k {
        let tap = input.narrow(0, kk * dilation, t)?.broadcast_mul(&wt.narrow(0, kk, 1)?)?;
        out = Some(match out {
            None => tap,
            Some(o) => (o + tap)?,
        });
    }
    *state = input.narrow(0, t, s)?.contiguous()?;
    out.ok_or_else(|| candle_core::Error::Msg("causal_conv: kernel size 0".into()))
}

/// `t` with every head repeated as a whole block `rep` times along dim 1
/// (`[T, h, d]` -> `[T, h * rep, d]`, head `j` = input head `j mod h`): the
/// GGUF's tiled V-head order (research Pitfall 3; not `repeat_interleave`).
pub(crate) fn tile_heads(t: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(t.clone());
    }
    Tensor::cat(&vec![t; rep], 1)
}

// ─── Hyper-connections ────────────────────────────────────────────────────

/// Grouped RMSNorm of the residual streams: per stream over `n_embd`, times
/// the `[hc * n_embd]` gamma (already `1 + w`), flattened to `[N, hc * n_embd]`
/// (qwen4exp.cpp `build_hc_mix`: `hc_norm`).
fn hc_norm(res: &Tensor, gamma: &Tensor, eps: f32) -> Result<Tensor> {
    let (n, hc, h) = res.dims3()?;
    rms_unit(res, eps)?.broadcast_mul(&gamma.reshape((1, hc, h))?)?.reshape((n, hc * h))
}

/// `mean_s(xn_s * sigmoid(gate_s))` -> `[N, n_embd]` (`hc_mixed`).
fn hc_gate_mean(xn: &Tensor, gate: &Tensor, hc: usize) -> Result<Tensor> {
    let (n, hcd) = xn.dims2()?;
    let gated = (xn * candle_nn::ops::sigmoid(gate)?)?.reshape((n, hc, hcd / hc))?;
    gated.sum(1)? / hc as f64
}

/// One hyper-connection mixer (qwen4exp.cpp `build_hc_mix`): returns the
/// block input `mixed [N, n_embd]` and the scatter weights `inject [N, hc]`.
/// `[lo | inj] = W_down_inject . xn / hc` (the fused rows were split at
/// load; both halves scale by `1 / hc`), `gate = W_up . silu(lo)`.
pub(crate) fn hc_mix(
    m: &Qwen4HcMix,
    res: &Tensor,
    eps: f32,
    il: usize,
    cap: &mut Option<NodeCapture>,
) -> Result<(Tensor, Tensor)> {
    let hc = res.dims()[1];
    let xn = hc_norm(res, &m.norm, eps)?;
    let lo = (m.down.forward(&xn)? / hc as f64)?;
    let inject = (m.inject.forward(&xn)? / hc as f64)?;
    rec(cap, || format!("hc_inject-{il}"), &inject)?;
    let gate = m.up.forward(&candle_nn::ops::silu(&lo)?)?;
    let mixed = hc_gate_mean(&xn, &gate, hc)?;
    rec(cap, || format!("hc_mixed-{il}"), &mixed)?;
    Ok((mixed, inject))
}

/// `res + 2 * sigmoid(inject)[s] * block_out` per stream
/// (qwen4exp.cpp `build_hc_combine`).
pub(crate) fn hc_combine(res: &Tensor, block_out: &Tensor, inject: &Tensor) -> Result<Tensor> {
    let w = (candle_nn::ops::sigmoid(inject)? * 2.0)?.unsqueeze(2)?; // [N, hc, 1]
    res + block_out.unsqueeze(1)?.broadcast_mul(&w)?
}

/// The final mixer (qwen4exp.cpp graph: `build_hc_mix(res_hc, hc_head_*,
/// nullptr, nullptr, -1)`, then `result_norm`): the mix without inject; it
/// replaces `output_norm`.
pub(crate) fn final_mixer(m: &Qwen4FinalMix, res: &Tensor, eps: f32) -> Result<Tensor> {
    let hc = res.dims()[1];
    let xn = hc_norm(res, &m.norm, eps)?;
    let lo = (xn.matmul(&m.down.t()?)? / hc as f64)?;
    let gate = candle_nn::ops::silu(&lo)?.matmul(&m.up.t()?)?;
    hc_gate_mean(&xn, &gate, hc)
}

// ─── Gated DeltaNet ───────────────────────────────────────────────────────

/// GDN dims (`ssm.*`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct GdnDims {
    pub k_heads: usize,
    pub v_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl GdnDims {
    pub(crate) fn new(c: &Qwen4Config) -> Self {
        Self {
            k_heads: c.ssm_group_count,
            v_heads: c.ssm_time_step_rank,
            head_dim: c.ssm_state_size,
            conv_kernel: c.ssm_conv_kernel,
            eps: c.rms_eps,
        }
    }
    pub(crate) fn key_dim(&self) -> usize {
        self.k_heads * self.head_dim
    }
    pub(crate) fn value_dim(&self) -> usize {
        self.v_heads * self.head_dim
    }
    pub(crate) fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// The CPU oracle of the gated delta-rule scan (HF
/// `torch_recurrent_gated_delta_rule`, ggml `kernel_gated_delta_net_impl`),
/// sequential over the `T` tokens of one sequence, written with candle ops
/// so it runs on any device.
///
/// - `q`, `k` `[T, k_heads, d_k]` (L2-normed), `v` `[T, v_heads, d_v]`,
///   `g` `[T, v_heads]` (log decay, `<= 0`), `beta` `[T, v_heads]` (sigmoided);
/// - v-head `h` reads k-head `h mod k_heads` (tiled GGUF heads);
/// - `state` f32 `[v_heads, d_v, d_k]`, updated in place.
///
/// **State layout**: `state[h, i, j]` is HF's `S[j, i]` (row `i` = the
/// output / value index, contiguous over the key index `j`). That is
/// exactly the transposed per-head matrix `M[i20][is] = S[is][i20]` of
/// llama.cpp `gated_delta_net.metal` (ggml state `[S_v, S_v, H_v, n_seqs]`,
/// ne0 = key index), so the 23-06 Metal kernel can read and write this
/// buffer directly with no layout change.
///
/// Per token, per head (kernel order): `M *= exp(g)`; `s_k = M k`;
/// `d = (v - s_k) * beta`; `M += d k^T`; `o = (M q) / sqrt(d_k)`.
/// Returns `o` `[T, v_heads, d_v]`.
pub(crate) fn gdn_scan_reference(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (t, kh, dk) = q.dims3()?;
    let (_, vh, dv) = v.dims3()?;
    if !vh.is_multiple_of(kh) || state.dims() != [vh, dv, dk] {
        candle_core::bail!("gdn_scan: q {:?} v {:?} state {:?}", q.dims(), v.dims(), state.dims());
    }
    let rep = vh / kh;
    let scale = 1.0 / (dk as f64).sqrt();
    let qt = tile_heads(q, rep)?; // [T, vh, dk]
    let kt = tile_heads(k, rep)?;
    let decay = g.exp()?; // [T, vh]
    let mut s = state.clone();
    let mut outs = Vec::with_capacity(t);
    for ti in 0..t {
        let q_i = qt.get(ti)?.unsqueeze(2)?; // [vh, dk, 1]
        let k_col = kt.get(ti)?.unsqueeze(2)?; // [vh, dk, 1]
        let k_row = kt.get(ti)?.unsqueeze(1)?; // [vh, 1, dk]
        let v_i = v.get(ti)?.unsqueeze(2)?; // [vh, dv, 1]
        s = s.broadcast_mul(&decay.get(ti)?.reshape((vh, 1, 1))?)?;
        let s_k = s.matmul(&k_col)?; // [vh, dv, 1]
        let d = (v_i - s_k)?.broadcast_mul(&beta.get(ti)?.reshape((vh, 1, 1))?)?;
        s = (s + d.matmul(&k_row)?)?; // M[i][j] += d[i] k[j]
        outs.push((s.matmul(&q_i)? * scale)?.squeeze(2)?); // [vh, dv]
    }
    *state = s;
    Tensor::stack(&outs, 0)
}

/// `CRABINFER_QWEN4_GDN=reference` forces [`gdn_scan_reference`] on Metal
/// (debug A/B against the kernel). Read once per process.
#[cfg(feature = "metal")]
fn gdn_force_reference() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| std::env::var("CRABINFER_QWEN4_GDN").is_ok_and(|v| v.eq_ignore_ascii_case("reference")))
}

/// Scan dispatcher. On Metal: the ported llama.cpp `gated_delta_net`
/// kernel ([`crate::serving::kernels::metal_gdn::gdn_scan_metal`], one
/// dispatch per call, `state` updated in place on the GPU); everywhere
/// else (and with `CRABINFER_QWEN4_GDN=reference`): [`gdn_scan_reference`].
/// Same arguments, layouts and math.
pub(crate) fn gdn_scan(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    if q.device().is_metal() && !gdn_force_reference() {
        use crate::serving::kernels::metal_gdn::gdn_scan_metal;
        if state.dtype() != candle_core::DType::F32 || !state.is_contiguous() {
            *state = state.to_dtype(candle_core::DType::F32)?.contiguous()?;
        }
        let t = q.dims()[0];
        return gdn_scan_metal(&q.contiguous()?, &k.contiguous()?, &v.contiguous()?, &g.contiguous()?, &beta.contiguous()?, state, &[0, t]);
    }
    gdn_scan_reference(q, k, v, g, beta, state)
}

/// One GDN token mixer over one sequence chunk (qwen4exp.cpp
/// `build_layer_attn_linear`): `x` `[T, hidden]` -> `[T, hidden]`
/// (`linear_attn_out`). `conv_state` `[K - 1, conv_dim]`, `ssm_state`
/// `[v_heads, d_v, d_k]` (see [`gdn_scan_reference`]).
pub(crate) fn gdn_forward(
    w: &Qwen4Gdn,
    d: &GdnDims,
    x: &Tensor,
    conv_state: &mut Tensor,
    ssm_state: &mut Tensor,
    il: usize,
    cap: &mut Option<NodeCapture>,
) -> Result<Tensor> {
    let t = x.dims()[0];
    let (kd, vd, hd) = (d.key_dim(), d.value_dim(), d.head_dim);
    // build_qkvz: [qkv | z] (split at load)
    let qkv = w.qkv.forward(x)?; // [T, conv_dim]
    let z = w.z.forward(x)?; // [T, value_dim]
    // beta / alpha (split at load); gate = softplus(alpha + dt_bias) * ssm_a
    let beta = candle_nn::ops::sigmoid(&x.matmul(&w.beta.t()?)?)?; // [T, vh]
    let alpha = x.matmul(&w.alpha.t()?)?;
    let g = softplus(&alpha.broadcast_add(&w.dt_bias)?)?.broadcast_mul(&w.a)?; // [T, vh], ssm_a = -exp(A_log)
    rec(cap, || format!("gate-{il}"), &g)?;
    rec(cap, || format!("beta_sigmoid-{il}"), &beta)?;
    // build_conv_state_at + ggml_ssm_conv + silu
    let conv = candle_nn::ops::silu(&causal_conv(&qkv, conv_state, &w.conv1d, 1)?)?;
    rec(cap, || format!("conv_output_silu-{il}"), &conv)?;
    let q = conv.narrow(1, 0, kd)?.reshape((t, d.k_heads, hd))?;
    let k = conv.narrow(1, kd, kd)?.reshape((t, d.k_heads, hd))?;
    let v = conv.narrow(1, 2 * kd, vd)?.reshape((t, d.v_heads, hd))?;
    // build_gdn_l2_norm / HF `l2norm`: x / sqrt(sum x^2 + eps), i.e.
    // rms_norm with eps / d, times 1/sqrt(d). (rms_norm(x, eps) / sqrt(d)
    // would be x / sqrt(sum x^2 + d * eps): off by ~1e-4 relative on the
    // fixture, caught by qwen4_fixture_nodes_match_llamacpp.)
    let l2 = |x: &Tensor| -> Result<Tensor> { rms_unit(x, d.eps / hd as f32)? / (hd as f64).sqrt() };
    let (q, k) = (l2(&q)?, l2(&k)?);
    rec(cap, || format!("q_conv_predelta-{il}"), &q)?;
    rec(cap, || format!("k_conv_predelta-{il}"), &k)?;
    rec(cap, || format!("v_conv_predelta-{il}"), &v)?;
    let o = gdn_scan(&q, &k, &v.contiguous()?, &g, &beta, ssm_state)?; // [T, vh, hd]
    rec(cap, || format!("attn_output-{il}"), &o)?;
    // build_norm_gated: rmsnorm(o) * ssm_norm * sigmoid(z)  (sigmoid, not silu)
    rec(cap, || format!("z-{il}"), &z)?;
    let z = z.reshape((t, d.v_heads, hd))?;
    let o = rms_gamma(&o, &w.norm, d.eps)?.mul(&candle_nn::ops::sigmoid(&z)?)?;
    let o = o.reshape((t, vd))?;
    rec(cap, || format!("final_output-{il}"), &o)?;
    let out = w.out.forward(&o)?;
    rec(cap, || format!("linear_attn_out-{il}"), &out)?;
    Ok(out)
}

// ─── Full attention ───────────────────────────────────────────────────────

/// One full-attention token mixer (qwen4exp.cpp `build_layer_attn`):
/// gated q (per head interleaved `[q | gate]`), per-head q/k RMSNorm, NeoX
/// RoPE on the first `rope.dimension_count` dims, GQA, `out * sigmoid(gate)`,
/// `o_proj`. Dense contexts use the paged attention path; past the QSA
/// bound [`qwen4_qsa::select_and_attend`] takes over per sequence.
pub(crate) struct Qwen4Attention {
    pub w: Qwen4Attn,
    pub paged: PagedAttentionLayer,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub eps: f32,
    pub cos: Tensor,
    pub sin: Tensor,
    /// Interleaved M-RoPE axis per frequency pair (`qwen4_qsa::mrope_axes`).
    pub mrope_axes: Option<Vec<u8>>,
}

impl Qwen4Attention {
    pub(crate) fn new(w: Qwen4Attn, c: &Qwen4Config, cos: Tensor, sin: Tensor) -> Self {
        let paged = PagedAttentionLayer::with_rope(c.heads, c.kv_heads, c.head_dim, cos.clone(), sin.clone(), RopeStyle::Neox);
        Self {
            w,
            paged,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            rope_dim: c.rope_dim,
            eps: c.rms_eps,
            mrope_axes: qwen4_qsa::mrope_axes(&c.rope_sections, c.rope_dim / 2),
            cos,
            sin,
        }
    }

    /// RoPE of `[N, heads, d]` rows. Text (`Linear`) positions: 1-D NeoX
    /// RoPE through `ctx.positions` (interleaved M-RoPE with t = h = w).
    /// `ThreeD` (a batch with image tokens): the per-row M-RoPE tables
    /// `tables` (`qwen4_qsa::mrope_tables`, built once for q and k) through
    /// the same backend op at rows `0..N`, so a text row gets the 1-D values
    /// bit for bit.
    fn rope(&self, x: &Tensor, heads: usize, tables: Option<&(Tensor, Tensor)>, ctx: &ForwardContext) -> Result<Tensor> {
        let x = x.contiguous()?;
        match tables {
            None => ctx.backend.fused_rope(&x, ctx.positions, &self.cos, &self.sin, heads, self.head_dim, self.rope_dim, RopeStyle::Neox),
            Some((c, s)) => {
                let rows = Tensor::arange(0u32, x.dims()[0] as u32, x.device())?;
                ctx.backend.fused_rope(&x, &rows, c, s, heads, self.head_dim, self.rope_dim, RopeStyle::Neox)
            }
        }
    }

    /// The whole batch `x` `[N, hidden]` (the layer's mixed input). `positions`
    /// are the batch rows' RoPE positions; `idx_states[i]` is sequence `i`'s
    /// indexer state of this layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        ctx: &ForwardContext,
        positions: RopePositions<'_>,
        kv_index: usize,
        qsa: &QsaConfig,
        idx_states: &mut [&mut IndexerLayerState],
        il: usize,
        cap: &mut Option<NodeCapture>,
    ) -> Result<Tensor> {
        let n = x.dims()[0];
        let (nh, nkv, hd) = (self.heads, self.kv_heads, self.head_dim);
        let qsl = ctx.query_start_loc;
        let n_seqs = qsl.len() - 1;
        if idx_states.len() != n_seqs || positions.len() != n {
            candle_core::bail!("qwen4 attention: {} states / {} positions for {n_seqs} sequences / {n} rows", idx_states.len(), positions.len());
        }
        // QSA: append this chunk's raw / pooled indexer keys (dense or not).
        let mut k_raw = Vec::with_capacity(n_seqs);
        for (i, st) in idx_states.iter_mut().enumerate() {
            let (a, b) = (qsl[i], qsl[i + 1]);
            if b == a {
                continue;
            }
            k_raw.push(qwen4_qsa::append_indexer_keys(qsa, &self.w.indexer, &x.narrow(0, a, b - a)?, positions.slice(a, b), st)?);
        }
        if cap.is_some() && !k_raw.is_empty() {
            rec(cap, || format!("indexer_k_raw-{il}"), &Tensor::cat(&k_raw, 0)?)?;
        }

        // Qcur_full -> per head [q | gate]
        let qg = self.w.q_gate.forward(x)?.reshape((n, nh, 2 * hd))?;
        let q = qg.narrow(2, 0, hd)?;
        let gate = qg.narrow(2, hd, hd)?.contiguous()?.reshape((n, nh * hd))?;
        let q = rms_gamma(&q, &self.w.q_norm, self.eps)?; // Qcur_normed
        let k = rms_gamma(&self.w.k.forward(x)?.reshape((n, nkv, hd))?, &self.w.k_norm, self.eps)?;
        let v = self.w.v.forward(x)?.reshape((n, nkv, hd))?.contiguous()?;
        let tables = match positions {
            RopePositions::Linear(_) => None,
            RopePositions::ThreeD { thw, .. } => {
                let axes = self.mrope_axes.as_deref().ok_or_else(|| {
                    candle_core::Error::Msg("qwen4 attention: rope.dimension_sections is not an interleaved M-RoPE layout".into())
                })?;
                Some(qwen4_qsa::mrope_tables(&self.cos, &self.sin, thw, axes)?)
            }
        };
        let q = self.rope(&q, nh, tables.as_ref(), ctx)?;
        let k = self.rope(&k, nkv, tables.as_ref(), ctx)?;

        // Dense (exact while every sequence is within the QSA bound): the
        // paged path writes K/V and attends causally over the whole context.
        // When every sequence is past the bound, select_and_attend replaces
        // every row, so only the K/V write is needed (23-10b: skips a
        // discarded full-context attention per layer).
        let dense: Vec<bool> = ctx.seq_lens.iter().map(|&l| qwen4_qsa::dense_ok(l, qsa)).collect();
        let mut attn = if dense.iter().all(|d| !d) && ctx.kv_quant.is_none() {
            let (kc, vc) = ctx
                .kv_caches
                .get(kv_index)
                .ok_or_else(|| candle_core::Error::Msg(format!("qwen4 attention: no KV cache {kv_index}")))?;
            let cd = kc.dtype();
            ctx.backend.reshape_and_cache(&k.to_dtype(cd)?, &v.to_dtype(cd)?, kc, vc, ctx.slot_mapping)?;
            Tensor::zeros((0, nh * hd), q.dtype(), q.device())? // never read: every row is replaced
        } else {
            self.paged.forward_roped(&q, &k, &v, ctx, kv_index)? // [N, nh * hd]
        };
        if dense.iter().any(|d| !d) {
            let mut parts = Vec::with_capacity(n_seqs);
            for i in 0..n_seqs {
                let (a, b) = (qsl[i], qsl[i + 1]);
                if b == a {
                    continue;
                }
                parts.push(if dense[i] {
                    attn.narrow(0, a, b - a)?
                } else {
                    qwen4_qsa::select_and_attend(
                        qsa,
                        &self.w.indexer,
                        &x.narrow(0, a, b - a)?,
                        &q.narrow(0, a, b - a)?,
                        positions.slice(a, b),
                        idx_states[i],
                        ctx,
                        i,
                        kv_index,
                    )?
                    .reshape((b - a, nh * hd))?
                });
            }
            attn = Tensor::cat(&parts, 0)?;
        }
        let out = self.w.o.forward(&(attn * candle_nn::ops::sigmoid(&gate)?)?)?;
        rec(cap, || format!("attn_output-{il}"), &out)?;
        Ok(out)
    }
}

// ─── PLE (n-gram per-layer embeddings) ────────────────────────────────────

/// PLE dims.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PleDims {
    pub conv_kernel: usize,
    /// Conv dilation = n-gram size.
    pub dilation: usize,
    pub eps: f32,
}

impl PleDims {
    pub(crate) fn new(c: &Qwen4Config) -> Self {
        Self { conv_kernel: c.ple.conv_kernel, dilation: c.ple.ngram_size, eps: c.rms_eps }
    }
    /// Rows of the conv history: `(K - 1) * dilation` (9 on the real file).
    pub(crate) fn history_rows(&self) -> usize {
        (self.conv_kernel - 1) * self.dilation
    }
}

/// The PLE block on the residual streams of one sequence chunk, applied
/// before that layer's HC mix (qwen4exp.cpp `build_ple`, called from the
/// layer loop before `build_hc_mix`):
/// `key = norm_key(W_key . emb)`, `q = norm_query(res)` (grouped per
/// stream), `gate_s = sigmoid(signed_sqrt(sum(key_s * q_s) / sqrt(H)))`,
/// `gv = gate_s * (W_value . emb)`, `out = gv + silu(dilated_conv(
/// norm_conv(gv); K, dilation = n-gram size))`, `res += out`.
///
/// `res` `[T, hc, H]`, `emb` `[T, H]` (host-gathered `ple_embd`),
/// `conv_state` `[(K - 1) * dilation, hc * H]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ple_forward(
    w: &Qwen4Ple,
    d: &PleDims,
    res: &Tensor,
    emb: &Tensor,
    conv_state: &mut Tensor,
    il: usize,
    cap: &mut Option<NodeCapture>,
) -> Result<Tensor> {
    let (t, hc, h) = res.dims3()?;
    let grouped = |x: &Tensor, g: &Tensor| -> Result<Tensor> {
        rms_unit(&x.reshape((t, hc, h))?, d.eps)?.broadcast_mul(&g.reshape((1, hc, h))?)
    };
    let key = grouped(&w.key.forward(emb)?, &w.norm_key)?;
    let query = grouped(res, &w.norm_query)?;
    let s = ((key * query)?.sum_keepdim(2)? / (h as f64).sqrt())?; // [T, hc, 1]
    let mag = s.abs()?.maximum(1e-6f64)?.sqrt()?;
    let gate = candle_nn::ops::sigmoid(&(s.sign()? * mag)?)?;
    rec(cap, || format!("ple_gate-{il}"), &gate)?;
    let value = w.value.forward(emb)?; // [T, H]
    let gated = value.unsqueeze(1)?.broadcast_mul(&gate)?; // [T, hc, H]
    rec(cap, || format!("ple_gated_value-{il}"), &gated)?;
    let normalized = grouped(&gated, &w.norm_conv)?.reshape((t, hc * h))?;
    let conv = causal_conv(&normalized, conv_state, &w.conv1d, d.dilation)?;
    let conv_out = candle_nn::ops::silu(&conv)?.reshape((t, hc, h))?;
    rec(cap, || format!("ple_conv_out-{il}"), &conv_out)?;
    res + (gated + conv_out)?
}

// ─── MoE + shared expert ──────────────────────────────────────────────────

/// The routed + shared expert block of one layer as a [`MoeBlock`]
/// (qwen4exp.cpp `build_layer_ffn`): softmax router, top-k renormalised
/// (`RouterConfig::softmax_greedy(E, k, true)`), routed experts through the
/// existing executors (IndexedGguf on Metal, Grouped on CPU per moe.rs
/// `select_executor`), plus the SwiGLU shared expert gated by
/// `sigmoid(ffn_gate_inp_shexp . x)` (one value per token) — the same form
/// as moe.rs [`SharedExpert`] with a `[1, hidden]` gate.
pub(crate) fn build_moe_block(
    il: usize,
    moe: Qwen4Moe,
    cfg: &Qwen4Config,
    stats: std::sync::Arc<MoeStats>,
    choice: ExecutorChoice,
    device: &Device,
) -> Result<MoeBlock> {
    let Qwen4Moe { router, experts, shexp_gate, shexp_up, shexp_down, shexp_gate_inp } = moe;
    let router = MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(router));
    let gate_inp = shexp_gate_inp.reshape((1, cfg.hidden))?;
    let shared = SharedExpert {
        mlp: SwiGluMlp::new(shexp_gate.lin, shexp_down.lin, shexp_up.lin),
        gate: Some(MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(gate_inp))),
    };
    let rc = RouterConfig::softmax_greedy(cfg.experts, cfg.top_k, true);
    MoeBlock::new(il, router, None, rc, experts, Some(shared), stats, choice, device)
}

#[cfg(test)]
#[path = "qwen4_layers_tests.rs"]
mod tests;
