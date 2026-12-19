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
//! The factors come from the bias at model load, with no calibration data:
//!
//! ```text
//! s[h, c] = clamp(max(1, |b[h, c]| / median_c |b[h, .]|) ^ alpha, 1, S_MAX)
//! ```
//!
//! Layers without a bias (or with a K norm, see `ModelRunner::k_proj_bias`)
//! get no plane at all, so bias-free models (SmolLM2, Llama, ...) run the
//! exact pre-13-06b kernels. Any mode whose K is int8 per token (Int8,
//! K8V4) uses the same planes.

use candle_core::{DType, Device, Result, Tensor};

use super::models::ModelRunner;
use super::quantization::KvQuantMode;

/// Default exponent, chosen by the 13-06b sweep on Qwen2.5-0.5B at N=8192
/// (int8 vs fp16 KV; top-1 agreement 0.9757 / 0.9788 / 0.9761 at alpha
/// 0.35 / 0.5 / 0.65, 0.9563 at 1.0, 0.9460 without smoothing). alpha 1
/// equalizes the bias exactly but then quantizes the outlier channels' own
/// variation away; 0.5 splits the error between the two.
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

/// Exponent in effect: [`ALPHA_ENV`] if set and valid, else [`DEFAULT_ALPHA`].
pub fn alpha_from_env() -> f32 {
    match std::env::var(ALPHA_ENV) {
        Ok(v) => match v.trim().parse::<f32>() {
            Ok(a) if a.is_finite() && a >= 0.0 => a,
            _ => {
                tracing::warn!("{ALPHA_ENV}={v:?} is not a non-negative number; using {DEFAULT_ALPHA}");
                DEFAULT_ALPHA
            }
        },
        Err(_) => DEFAULT_ALPHA,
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
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct KSmoothStats {
    pub alpha: f32,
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
/// `alpha == 0` and for models without a usable K bias.
pub fn build_k_smooth(
    model: &dyn ModelRunner,
    mode: KvQuantMode,
    num_kv_layers: usize,
    device: &Device,
    alpha: f32,
) -> Result<(Vec<Option<Tensor>>, KSmoothStats)> {
    let mut stats = KSmoothStats { alpha, num_kv_layers, max_factor: 1.0, ..Default::default() };
    if mode == KvQuantMode::None || alpha <= 0.0 {
        return Ok((Vec::new(), stats));
    }
    let (h, d) = (model.num_kv_heads(), model.head_size());
    let mut planes = Vec::with_capacity(num_kv_layers);
    for l in 0..num_kv_layers {
        let Some(bias) = model.k_proj_bias(l) else {
            planes.push(None);
            continue;
        };
        let b: Vec<f32> = bias.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        if b.len() != h * d {
            tracing::warn!("kv_smooth: layer {l} k bias has {} elements, expected {}; no smoothing", b.len(), h * d);
            planes.push(None);
            continue;
        }
        match factors_from_bias(&b, h, d, alpha) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::kernels::kv_quant_ref::{dequantize_int8, quantize_int8, smooth_k};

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
