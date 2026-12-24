//! Static per-channel K smoothing for int8-per-token K caches (13-06b).
//!
//! Some checkpoints (Qwen2/2.5) have a few `k_proj.bias` channels that are
//! 50-150x the median channel. Those channels survive RoPE (they sit in the
//! slowly rotating dims) and dominate the per-(token, head) absmax, so one
//! int8 scale crushes every ordinary channel of the head.
//!
//! The fix is a fixed factor `s[l][h][c] >= 1` per KV layer, head and
//! channel: K channel `c` is quantized as `k[c] / s[c]` and every read
//! multiplies it back (`kv_quant_ref` documents the exact arithmetic). The
//! factor cancels, so the only change is where the quantization error lands.
//!
//! The factors come from a per-channel magnitude `m[h, c]` at model load:
//!
//! ```text
//! s[h, c] = clamp(max(1, m[h, c] / median_c m[h, .]) ^ alpha, 1, S_MAX)
//! ```
//!
//! Two sources for `m` ([`KSmoothSource`]):
//! - `Bias`: `m = |k_proj.bias|`, no data at all.
//! - `Calib`: `m` = max |post-RoPE K| over a short fixed warmup prompt
//!   ([`CALIB_TEXT`], independent of any evaluation corpus), recorded by
//!   one float-KV prefill at startup ([`calibrate_k_absmax`]).
//!
//! Either way, only layers that have a K bias (`ModelRunner::k_proj_bias`)
//! get a plane, so bias-free models (SmolLM2, Llama, ...) run the exact
//! pre-13-06b kernels. Any mode whose K is int8 per token (Int8, K8V4)
//! uses the same planes.

use std::cell::RefCell;

use candle_core::{DType, Device, Result, Tensor};

use super::models::{ForwardContext, ModelRunner};
use super::quantization::KvQuantMode;

/// Default exponent of the `Bias` source, from the 13-06b sweep on
/// Qwen2.5-0.5B at N=8192 (int8 vs fp16 KV; top-1 agreement 0.9757 /
/// 0.9788 / 0.9761 at alpha 0.35 / 0.5 / 0.65, 0.9563 at 1.0, 0.9460
/// without smoothing). The bias overstates how far the outlier channels sit
/// above the ordinary ones (whose magnitude is mostly `x W_k`), so alpha 1
/// over-divides them and quantizes their own variation away.
pub const DEFAULT_ALPHA: f32 = 0.5;

/// Environment override for the exponent (`0` disables smoothing). Meant for
/// sweeps and A/B runs; production uses [`DEFAULT_ALPHA`].
pub const ALPHA_ENV: &str = "CRABINFER_KV_K_SMOOTH_ALPHA";

/// Upper bound of a factor. Keeps `k / s` well inside f32/int8 resolution
/// even for a pathological bias.
pub const S_MAX: f32 = 1024.0;

/// Heads whose median |bias| is below this get no smoothing (an all-zero or
/// near-zero bias carries no outlier information).
const MEDIAN_EPS: f32 = 1e-6;

/// Environment override for the magnitude source: `bias`, `calib` or `off`.
pub const SOURCE_ENV: &str = "CRABINFER_KV_K_SMOOTH";

/// Where the per-channel magnitudes come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KSmoothSource {
    /// No smoothing.
    Off,
    /// `|k_proj.bias|` (data-free).
    Bias,
    /// Max |post-RoPE K| over [`CALIB_TEXT`] (one warmup prefill).
    Calib,
}

/// Default source. On Qwen2.5-0.5B at N=8192 the bias heuristic peaks at
/// top-1 0.9788 (alpha 0.5, below the 0.98 int8 gate), the warmup
/// calibration reaches 0.9845 (alpha 0.75); see the 13-06b SUMMARY.
pub const DEFAULT_SOURCE: KSmoothSource = KSmoothSource::Calib;

/// Smoothing configuration: source and exponent (`None` = the source's
/// default, [`DEFAULT_ALPHA`] or [`DEFAULT_CALIB_ALPHA`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KSmoothConfig {
    pub source: KSmoothSource,
    pub alpha: Option<f32>,
}

impl Default for KSmoothConfig {
    fn default() -> Self {
        Self { source: DEFAULT_SOURCE, alpha: None }
    }
}

impl KSmoothConfig {
    /// The bias heuristic with its default exponent (data-free).
    pub fn bias() -> Self {
        Self { source: KSmoothSource::Bias, alpha: None }
    }

    /// Exponent in effect for `source`.
    pub fn alpha_for(&self, source: KSmoothSource) -> f32 {
        self.alpha.unwrap_or(match source {
            KSmoothSource::Calib => DEFAULT_CALIB_ALPHA,
            _ => DEFAULT_ALPHA,
        })
    }

    /// Defaults overridden by [`SOURCE_ENV`] / [`ALPHA_ENV`].
    pub fn from_env() -> Self {
        let source = match std::env::var(SOURCE_ENV).ok().as_deref().map(str::trim) {
            None => DEFAULT_SOURCE,
            Some("bias") => KSmoothSource::Bias,
            Some("calib") => KSmoothSource::Calib,
            Some("off") | Some("0") | Some("none") => KSmoothSource::Off,
            Some(v) => {
                tracing::warn!("{SOURCE_ENV}={v:?} is not bias|calib|off; using {DEFAULT_SOURCE:?}");
                DEFAULT_SOURCE
            }
        };
        Self { source, alpha: alpha_from_env() }
    }

    /// Whether this config needs [`calibrate_k_absmax`] tokens.
    pub fn needs_calibration(&self, mode: KvQuantMode) -> bool {
        mode != KvQuantMode::None
            && self.source == KSmoothSource::Calib
            && self.alpha_for(KSmoothSource::Calib) > 0.0
    }
}

/// Default exponent of the `Calib` source, from the 13-06b sweep on
/// Qwen2.5-0.5B at N=8192: top-1 0.9795 / 0.9845 / 0.9848 and PPL delta
/// 0.0032 / -0.0004 / 0.0022 at alpha 0.5 / 0.75 / 1.0. 0.75 has the best
/// PPL with the same agreement as 1.0 and smaller factors.
pub const DEFAULT_CALIB_ALPHA: f32 = 0.75;

/// [`ALPHA_ENV`] if set and valid (None = per-source default).
pub fn alpha_from_env() -> Option<f32> {
    let v = std::env::var(ALPHA_ENV).ok()?;
    match v.trim().parse::<f32>() {
        Ok(a) if a.is_finite() && a >= 0.0 => Some(a),
        _ => {
            tracing::warn!("{ALPHA_ENV}={v:?} is not a non-negative number; using the default");
            None
        }
    }
}

/// Median of `v` (mean of the two middle values for an even length).
fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Smoothing factors `[num_kv_heads * head_size]` (row-major `[H, D]`) from a
/// K bias in the same order. Returns `None` when every factor would be 1
/// (`alpha == 0`, no outliers, or a zero bias), so callers skip the plane.
pub fn factors_from_bias(bias: &[f32], num_kv_heads: usize, head_size: usize, alpha: f32) -> Option<Vec<f32>> {
    factors_from_magnitude(bias, num_kv_heads, head_size, alpha)
}

/// [`factors_from_bias`] for any per-channel magnitude (sign ignored).
pub fn factors_from_magnitude(bias: &[f32], num_kv_heads: usize, head_size: usize, alpha: f32) -> Option<Vec<f32>> {
    if alpha <= 0.0 || bias.len() != num_kv_heads * head_size || head_size == 0 {
        return None;
    }
    let mut out = vec![1f32; bias.len()];
    let mut any = false;
    for h in 0..num_kv_heads {
        let row = &bias[h * head_size..(h + 1) * head_size];
        let abs: Vec<f32> = row.iter().map(|b| if b.is_finite() { b.abs() } else { 0.0 }).collect();
        let med = median(abs.clone());
        if !(med > MEDIAN_EPS) {
            continue;
        }
        for (c, a) in abs.iter().enumerate() {
            let r = (a / med).max(1.0);
            let s = r.powf(alpha).clamp(1.0, S_MAX);
            if s > 1.0 {
                any = true;
            }
            out[h * head_size + c] = s;
        }
    }
    any.then_some(out)
}

/// Summary of the planes built for one model (logged at startup, recorded
/// by the quality harness).
#[derive(Debug, Clone, serde::Serialize)]
pub struct KSmoothStats {
    pub source: KSmoothSource,
    pub alpha: f32,
    /// Warmup tokens used (`Calib` only).
    pub calib_tokens: usize,
    /// Layers with a plane.
    pub layers: usize,
    pub num_kv_layers: usize,
    /// Largest factor over all planes (1 when none).
    pub max_factor: f32,
}

/// Build the per-KV-layer smoothing planes, F32 `[num_kv_heads, head_size]`
/// on `device`, for a quantized cache in `mode`. Uploaded once; the tensors
/// live as long as the KV cache, so their device pointers are fixed (CUDA
/// graphs capture them like the scale planes).
///
/// Returns an empty vector (no smoothing anywhere) for float KV, for
/// `alpha == 0` / `Off` and for models without a usable K bias.
///
/// `calib_tokens` feeds the `Calib` source (token ids of [`CALIB_TEXT`]);
/// without them `Calib` falls back to `Bias` with a warning.
pub fn build_k_smooth(
    model: &dyn ModelRunner,
    mode: KvQuantMode,
    num_kv_layers: usize,
    device: &Device,
    cfg: &KSmoothConfig,
    calib_tokens: Option<&[u32]>,
) -> Result<(Vec<Option<Tensor>>, KSmoothStats)> {
    let mut source = cfg.source;
    let mut alpha = cfg.alpha_for(source);
    let mut stats =
        KSmoothStats { source, alpha, calib_tokens: 0, layers: 0, num_kv_layers, max_factor: 1.0 };
    if mode == KvQuantMode::None || alpha <= 0.0 || source == KSmoothSource::Off {
        return Ok((Vec::new(), stats));
    }
    let (h, d) = (model.num_kv_heads(), model.head_size());
    let biased: Vec<bool> = (0..num_kv_layers).map(|l| model.k_proj_bias(l).is_some()).collect();
    if !biased.iter().any(|&b| b) {
        return Ok((Vec::new(), stats));
    }
    let calib = match (source, calib_tokens) {
        (KSmoothSource::Calib, Some(t)) if !t.is_empty() => {
            stats.calib_tokens = t.len();
            Some(calibrate_k_absmax(model, device, t, num_kv_layers)?)
        }
        (KSmoothSource::Calib, _) => {
            tracing::warn!("kv_smooth: calib source without warmup tokens; using the k bias");
            source = KSmoothSource::Bias;
            alpha = cfg.alpha_for(source);
            stats.source = source;
            stats.alpha = alpha;
            None
        }
        _ => None,
    };
    let mut planes = Vec::with_capacity(num_kv_layers);
    for l in 0..num_kv_layers {
        if !biased[l] {
            planes.push(None);
            continue;
        }
        let m: Vec<f32> = match &calib {
            Some(c) => match c.get(l).and_then(|x| x.clone()) {
                Some(m) => m,
                None => {
                    planes.push(None);
                    continue;
                }
            },
            None => model
                .k_proj_bias(l)
                .expect("checked above")
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()?,
        };
        if m.len() != h * d {
            tracing::warn!("kv_smooth: layer {l} magnitudes have {} elements, expected {}; no smoothing", m.len(), h * d);
            planes.push(None);
            continue;
        }
        match factors_from_magnitude(&m, h, d, alpha) {
            Some(f) => {
                stats.max_factor = f.iter().copied().fold(stats.max_factor, f32::max);
                stats.layers += 1;
                planes.push(Some(Tensor::from_vec(f, (h, d), device)?));
            }
            None => planes.push(None),
        }
    }
    if stats.layers == 0 {
        planes.clear();
    }
    Ok((planes, stats))
}

// ─── Warmup calibration (Calib source) ──────────────────────────────────

/// Fixed warmup text for the `Calib` source: generic prose plus a little
/// code, written for this purpose (not drawn from any evaluation corpus).
pub const CALIB_TEXT: &str = "The old lighthouse keeper climbed the spiral stairs every evening, counting the steps out \
of habit. Two hundred and twelve, the same as the night before. From the top he could see \
the harbor, the fishing boats tied in neat rows, and the road that wound up the hill \
toward the village. Weather reports said a storm would arrive after midnight, so he \
checked the lamp, wiped the glass and wrote a short note in the logbook: wind from the \
southwest, visibility good, three ships expected before dawn.\n\nIn the morning the market \
opened early. Vendors argued about the price of apples, a child chased a dog between the \
stalls, and someone played a violin badly but with great enthusiasm. A teacher explained \
to her students why the tides follow the moon, drawing circles on a small \
chalkboard.\n\nfn mean(xs: &[f64]) -> Option<f64> {\n    if xs.is_empty() {\n        \
return None;\n    }\n    Some(xs.iter().sum::<f64>() / xs.len() as f64)\n}\n\ndef \
count_words(path):\n    counts = {}\n    with open(path) as f:\n        for line in f:\n   \
for w in line.split():\n                counts[w] = counts.get(w, 0) + 1\n    return \
counts\n\nQuestion: What is the capital of Japan? Answer: Tokyo. Question: How many legs \
does a spider have? Answer: Eight. The meeting was moved to Thursday at 3 pm because the \
projector in room 4B was broken again.";

/// Maximum warmup tokens (one prefill; bounded activation memory).
pub const CALIB_MAX_TOKENS: usize = 256;
/// Warmup prefill chunk (bounds logits memory: chunk x vocab x 4 B).
const CALIB_CHUNK: usize = 128;

thread_local! {
    /// Per-layer running max |K| `[H * D]` while a calibration prefill runs
    /// on this thread (None otherwise).
    static CALIB: RefCell<Option<Vec<Option<Vec<f32>>>>> = const { RefCell::new(None) };
}

/// True while [`calibrate_k_absmax`] runs on this thread. Cheap; checked by
/// `PagedAttentionLayer` after RoPE.
pub fn calibrating() -> bool {
    CALIB.with(|c| c.borrow().is_some())
}

/// Record post-RoPE K `[T, H, D]` of `layer` (no-op unless calibrating).
pub fn record_k(layer: usize, k: &Tensor) -> Result<()> {
    if !calibrating() {
        return Ok(());
    }
    let m: Vec<f32> = k.to_dtype(DType::F32)?.abs()?.max(0)?.flatten_all()?.to_vec1()?;
    CALIB.with(|c| {
        if let Some(v) = c.borrow_mut().as_mut() {
            if v.len() <= layer {
                v.resize(layer + 1, None);
            }
            let slot = &mut v[layer];
            match slot {
                Some(acc) if acc.len() == m.len() => {
                    for (a, x) in acc.iter_mut().zip(&m) {
                        if x.is_finite() {
                            *a = a.max(*x);
                        }
                    }
                }
                _ => *slot = Some(m.iter().map(|x| if x.is_finite() { *x } else { 0.0 }).collect()),
            }
        }
    });
    Ok(())
}

/// Clears the thread-local collector on drop (also on error/panic).
struct CalibGuard;
impl Drop for CalibGuard {
    fn drop(&mut self) {
        CALIB.with(|c| *c.borrow_mut() = None);
    }
}

/// Per-layer max |post-RoPE K| `[H * D]` over `tokens` (at most
/// [`CALIB_MAX_TOKENS`]), from a chunked prefill into a temporary F32 KV
/// cache. Layers the forward never reaches (e.g. MTP) are None.
pub fn calibrate_k_absmax(
    model: &dyn ModelRunner,
    device: &Device,
    tokens: &[u32],
    num_kv_layers: usize,
) -> Result<Vec<Option<Vec<f32>>>> {
    use super::kernels::{detect_backend, BLOCK_SIZE};
    let tokens = &tokens[..tokens.len().min(CALIB_MAX_TOKENS).min(model.config().max_seq_len.max(1))];
    let n = tokens.len();
    let backend = detect_backend(Some(device));
    let (h, d) = (model.num_kv_heads(), model.head_size());
    let num_blocks = n.div_ceil(BLOCK_SIZE).max(1);
    let caches = backend.allocate_kv_caches(num_kv_layers, num_blocks, h, d, DType::F32, device)?;
    let kv: Vec<(Tensor, Tensor)> = caches.0.into_iter().zip(caches.1).collect();
    let blocks: Vec<i32> = (0..num_blocks as i32).collect();
    let block_table = Tensor::new(blocks.as_slice(), device)?.reshape((1, num_blocks))?;

    CALIB.with(|c| *c.borrow_mut() = Some(vec![None; num_kv_layers]));
    let _guard = CalibGuard;
    let mut start = 0;
    while start < n {
        let len = CALIB_CHUNK.min(n - start);
        let ids: Vec<i64> = tokens[start..start + len].iter().map(|&t| t as i64).collect();
        let pos: Vec<i64> = (start..start + len).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start..start + len).map(|p| p as i32).collect();
        let ids = Tensor::new(ids.as_slice(), device)?;
        let positions = Tensor::new(pos.as_slice(), device)?;
        let slot_mapping = Tensor::new(slots.as_slice(), device)?;
        let context_lens = Tensor::new(&[(start + len) as i32], device)?;
        let qsl = [0, len];
        let seq_lens = [start + len];
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: &kv,
            max_context_len: start + len,
            is_all_decode: false,
            backend: backend.as_ref(),
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        let _ = model.forward(&ids, &ctx)?;
        start += len;
    }
    let out = CALIB.with(|c| c.borrow_mut().take()).unwrap_or_default();
    let mut out = out;
    out.resize(num_kv_layers, None);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::kernels::kv_quant_ref::{dequantize_int8, quantize_int8, smooth_k};

    #[test]
    fn config_defaults() {
        let c = KSmoothConfig::default();
        assert_eq!(c.source, KSmoothSource::Calib);
        assert_eq!(c.alpha_for(KSmoothSource::Calib), DEFAULT_CALIB_ALPHA);
        assert_eq!(c.alpha_for(KSmoothSource::Bias), DEFAULT_ALPHA);
        assert!(c.needs_calibration(KvQuantMode::Int8));
        assert!(c.needs_calibration(KvQuantMode::K8V4));
        assert!(!c.needs_calibration(KvQuantMode::None));
        assert!(!KSmoothConfig::bias().needs_calibration(KvQuantMode::Int8));
        let pinned = KSmoothConfig { source: KSmoothSource::Calib, alpha: Some(0.0) };
        assert!(!pinned.needs_calibration(KvQuantMode::Int8));
    }

    #[test]
    fn factors_basic() {
        // One head, D = 8: median |b| = 1, one outlier at 100.
        let b = [1.0, -1.0, 0.5, 2.0, 1.0, -1.0, 100.0, 0.25];
        let f = factors_from_bias(&b, 1, 8, 1.0).unwrap();
        assert_eq!(f[6], 100.0);
        assert_eq!(f[3], 2.0);
        assert!(f.iter().all(|&s| s >= 1.0));
        assert_eq!(f[2], 1.0, "below-median channels are never scaled");
        let f5 = factors_from_bias(&b, 1, 8, 0.5).unwrap();
        assert!((f5[6] - 10.0).abs() < 1e-5);
        // alpha 0, zero bias and a flat bias produce no plane.
        assert!(factors_from_bias(&b, 1, 8, 0.0).is_none());
        assert!(factors_from_bias(&[0.0; 8], 1, 8, 1.0).is_none());
        assert!(factors_from_bias(&[3.0; 16], 2, 8, 1.0).is_none());
        // Factors are capped.
        let mut big = [1.0f32; 8];
        big[0] = 1e9;
        assert_eq!(factors_from_bias(&big, 1, 8, 1.0).unwrap()[0], S_MAX);
        // Non-finite bias entries are ignored.
        let mut nf = b;
        nf[1] = f32::NAN;
        assert!(factors_from_bias(&nf, 1, 8, 1.0).unwrap().iter().all(|s| s.is_finite()));
    }

    /// The motivating case: a K vector whose outlier channel (about 110x the
    /// median, as in Qwen2.5 layer 1) dominates the per-token scale. With
    /// smoothing derived from the bias the ordinary channels are
    /// reconstructed with a far smaller error.
    #[test]
    fn outlier_channel_reconstruction() {
        let d = 64usize;
        let mut bias = crate::serving::kernels::kv_quant_ref::tests::pseudo_random(d, 5);
        bias.iter_mut().for_each(|b| *b *= 2.7); // median |b| about 1.35
        bias[63] = 147.0;
        bias[62] = -120.0;
        let s = factors_from_bias(&bias, 1, d, 1.0).unwrap();
        let mut err_plain = 0f64;
        let mut err_smooth = 0f64;
        let mut n = 0usize;
        for t in 0..64u64 {
            let noise = crate::serving::kernels::kv_quant_ref::tests::pseudo_random(d, 100 + t);
            let k: Vec<f32> = bias.iter().zip(&noise).map(|(b, x)| b + 1.5 * x).collect();
            let (q, sc) = quantize_int8(&k);
            let plain = dequantize_int8(&q, sc);
            let (q2, sc2) = quantize_int8(&smooth_k(&k, &s));
            let smooth: Vec<f32> = dequantize_int8(&q2, sc2).iter().zip(&s).map(|(a, f)| a * f).collect();
            for c in 0..62 {
                err_plain += ((k[c] - plain[c]) as f64).powi(2);
                err_smooth += ((k[c] - smooth[c]) as f64).powi(2);
                n += 1;
            }
        }
        let (rp, rs) = ((err_plain / n as f64).sqrt(), (err_smooth / n as f64).sqrt());
        eprintln!("kv_smooth outlier test: ordinary-channel RMS error plain {rp:.4} vs smoothed {rs:.4}");
        assert!(rs * 10.0 < rp, "smoothing must cut the ordinary-channel error >= 10x ({rp} vs {rs})");
    }
}
