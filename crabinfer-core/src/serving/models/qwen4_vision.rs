//! Qwen4-35B-A3B (`qwen4exp`) vision encoder: image preprocessing (23-11
//! Task 1) and the Qwen3-VL ViT + `qwen3vl_merger` loaded from the mmproj
//! GGUF (23-11 Task 2). Language-model integration (placeholder expansion,
//! M-RoPE positions, PLE image token) is 23-12.
//!
//! # Preprocessing
//!
//! Mirrors transformers `Qwen2VLImageProcessor(Fast)` with the Qwen4
//! `preprocessor_config` values (patch 16, merge 2, temporal patch 2,
//! mean = std = 0.5):
//!
//! 1. [`smart_resize`] to multiples of 32 within `[65,536, max_pixels]`,
//!    aspect ratio kept (Python `round` = round half to even);
//! 2. bicubic resize ([`resize_bicubic`]: Pillow-compatible, `a = -0.5`,
//!    antialiased when downscaling, 8-bit fixed point; a port of llama.cpp
//!    b12977 `tools/mtmd/mtmd-image.cpp` `resize_pillow`, the
//!    `RESIZE_ALGO_BICUBIC` path its qwen3vl preprocessor uses);
//! 3. rescale 1/255, normalize `(x - 0.5) / 0.5`;
//! 4. the frame duplicated for `temporal_patch_size = 2`, patchified in the
//!    processor's `patchify` order: patches in 2x2 merge-block order
//!    (`[gh/2, gw/2, 2, 2]`), each patch flattened as `[c, t, py, px]`
//!    (`3 * 2 * 16 * 16 = 1536` values);
//! 5. `grid_thw = (1, h/16, w/16)`, image tokens `= t * h * w / 4`.

use candle_core::{Device, Result, Tensor};

/// Default cap on the resized image area, in pixels (4 MP, about 4,096 image
/// tokens). Owner/orchestrator decision 2026-12-23: 4 MP by default,
/// configurable through the server flag added in 23-13. The reference
/// processor allows up to 16,777,216 px (16.7 MP); llama.cpp's qwen3vl
/// default limit is also 4,096 tokens (`set_limit_image_tokens(8, 4096)`).
/// A larger image is downscaled (never cropped).
pub const DEFAULT_MAX_IMAGE_PIXELS: u64 = 4_194_304;

/// Minimum resized area (`size.shortest_edge` of the Qwen4 processor). Smaller
/// images are upscaled to at least this. llama.cpp's default minimum is lower
/// (8 tokens = 8,192 px); crabinfer follows the HF processor.
pub const MIN_IMAGE_PIXELS: u64 = 65_536;

/// ViT patch size.
pub const PATCH_SIZE: usize = 16;
/// Spatial merge (2x2 patches -> one image token).
pub const SPATIAL_MERGE: usize = 2;
/// Frames per temporal patch; a still image is duplicated.
pub const TEMPORAL_PATCH: usize = 2;
/// Resize factor: `PATCH_SIZE * SPATIAL_MERGE`.
pub const RESIZE_FACTOR: usize = PATCH_SIZE * SPATIAL_MERGE;
/// RGB.
pub const IN_CHANNELS: usize = 3;
/// Values per flattened patch: `3 * 2 * 16 * 16`.
pub const PATCH_DIM: usize = IN_CHANNELS * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE;
/// `image_mean` / `image_std` (all three channels).
pub const IMAGE_MEAN: f32 = 0.5;
pub const IMAGE_STD: f32 = 0.5;

fn err(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("qwen4 vision: {msg}"))
}

/// transformers `smart_resize(height, width, factor, min_pixels, max_pixels)`
/// (`qwen2_vl/image_processing_qwen2_vl.py`), returning `(h', w')`:
///
/// - error when `max(h, w) / min(h, w) > 200`;
/// - `h' = round(h / factor) * factor` (Python `round`: half to even), same for w;
/// - if `h' * w' > max_pixels`: `beta = sqrt(h * w / max_pixels)`,
///   `h' = max(factor, floor(h / beta / factor) * factor)`;
/// - else if `h' * w' < min_pixels`: `beta = sqrt(min_pixels / (h * w))`,
///   `h' = ceil(h * beta / factor) * factor`.
///
/// Computed in f64, as Python does.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(err(format!("empty image ({width}x{height})")));
    }
    if factor == 0 {
        return Err(err("resize factor must be > 0"));
    }
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        return Err(err(format!("absolute aspect ratio must be smaller than 200, got {ratio} ({width}x{height})")));
    }
    let mut h_bar = (h / f).round_ties_even() as u64 * factor as u64;
    let mut w_bar = (w / f).round_ties_even() as u64 * factor as u64;
    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = (factor as u64).max((h / beta / f).floor() as u64 * factor as u64);
        w_bar = (factor as u64).max((w / beta / f).floor() as u64 * factor as u64);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as u64 * factor as u64;
        w_bar = (w * beta / f).ceil() as u64 * factor as u64;
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// Image tokens for a `grid_thw` (`t * h * w / merge^2`).
pub fn n_image_tokens(grid_thw: [usize; 3]) -> usize {
    grid_thw[0] * grid_thw[1] * grid_thw[2] / (SPATIAL_MERGE * SPATIAL_MERGE)
}

/// The resized size and grid an image of `width x height` gets under
/// `max_pixels` (no pixel work): `((h', w'), grid_thw)`.
pub fn target_size(height: usize, width: usize, max_pixels: u64) -> Result<((usize, usize), [usize; 3])> {
    let (h, w) = smart_resize(height, width, RESIZE_FACTOR, MIN_IMAGE_PIXELS, max_pixels)?;
    Ok(((h, w), [1, h / PATCH_SIZE, w / PATCH_SIZE]))
}

// ─── Pillow-compatible bicubic resize ────────────────────────────────────

/// Fixed-point fraction bits (llama.cpp / Pillow `PRECISION_BITS = 32 - 8 - 2`).
const PRECISION_BITS: u32 = 32 - 8 - 2;
/// Bicubic support radius.
const BICUBIC_SUPPORT: f64 = 2.0;

/// Bicubic kernel, `a = -0.5` (Pillow; also torchvision with antialias).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Per-output-pixel `(xmin, xcnt)` and fixed-point weights (`ksize` each),
/// llama.cpp `precompute_weights` (Pillow `precompute_coeffs`).
fn precompute_weights(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = BICUBIC_SUPPORT * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C++ `static_cast<int>` truncates toward zero; clamped at 0 right after.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let xcnt = xmax - xmin;
        let mut ww = 0.0;
        for x in 0..xcnt {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            pre[xx * ksize + x] = w;
            ww += w;
        }
        if ww != 0.0 {
            for x in 0..xcnt {
                pre[xx * ksize + x] /= ww;
            }
        }
        bounds.push((xmin, xcnt));
    }
    let fxp = (1u64 << PRECISION_BITS) as f64;
    let weights = pre
        .iter()
        .map(|&w| {
            // Pillow adds +/- 0.5 then truncates toward zero.
            let r = w * fxp + if w < 0.0 { -0.5 } else { 0.5 };
            r as i32
        })
        .collect();
    (ksize, bounds, weights)
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Bicubic resize of packed RGB8 (`[h][w][3]`), Pillow-compatible:
/// horizontal pass then vertical pass, each skipped when that size is
/// unchanged, 8-bit intermediate. Port of llama.cpp b12977
/// `tools/mtmd/mtmd-image.cpp` `img_tool::resize_pillow` (MIT) without the
/// torchvision int16-weight flag (the qwen3vl preprocessor does not set it).
pub fn resize_bicubic(src: &[u8], width: usize, height: usize, out_w: usize, out_h: usize) -> Result<Vec<u8>> {
    if src.len() != width * height * 3 {
        return Err(err(format!("RGB buffer is {} bytes, expected {}", src.len(), width * height * 3)));
    }
    if out_w == 0 || out_h == 0 || out_w > 65_536 || out_h > 65_536 {
        return Err(err(format!("resize target {out_w}x{out_h} is out of range (max 65536)")));
    }
    let round = 1i32 << (PRECISION_BITS - 1);
    let horizontal = |src: &[u8], in_w: usize, in_h: usize| -> Vec<u8> {
        let (ksize, bounds, k) = precompute_weights(in_w, out_w);
        let mut out = vec![0u8; out_w * in_h * 3];
        for yy in 0..in_h {
            let row = &src[yy * in_w * 3..(yy + 1) * in_w * 3];
            for (xx, &(xmin, xcnt)) in bounds.iter().enumerate() {
                let kk = &k[xx * ksize..xx * ksize + xcnt];
                let (mut s0, mut s1, mut s2) = (round, round, round);
                for (x, &w) in kk.iter().enumerate() {
                    let p = &row[(xmin + x) * 3..(xmin + x) * 3 + 3];
                    s0 += p[0] as i32 * w;
                    s1 += p[1] as i32 * w;
                    s2 += p[2] as i32 * w;
                }
                let o = (yy * out_w + xx) * 3;
                out[o] = clip8(s0 >> PRECISION_BITS);
                out[o + 1] = clip8(s1 >> PRECISION_BITS);
                out[o + 2] = clip8(s2 >> PRECISION_BITS);
            }
        }
        out
    };
    let vertical = |src: &[u8], in_w: usize, in_h: usize| -> Vec<u8> {
        let (ksize, bounds, k) = precompute_weights(in_h, out_h);
        let row_elems = in_w * 3;
        let mut out = vec![0u8; row_elems * out_h];
        let mut acc = vec![0i32; row_elems];
        for (yy, &(ymin, ycnt)) in bounds.iter().enumerate() {
            acc.fill(round);
            for y in 0..ycnt {
                let w = k[yy * ksize + y];
                let row = &src[(ymin + y) * row_elems..(ymin + y + 1) * row_elems];
                for (a, &p) in acc.iter_mut().zip(row) {
                    *a += p as i32 * w;
                }
            }
            for (o, &a) in out[yy * row_elems..(yy + 1) * row_elems].iter_mut().zip(&acc) {
                *o = clip8(a >> PRECISION_BITS);
            }
        }
        out
    };
    let need_h = out_w != width;
    let need_v = out_h != height;
    Ok(match (need_h, need_v) {
        (true, true) => vertical(&horizontal(src, width, height), out_w, height),
        (true, false) => horizontal(src, width, height),
        (false, true) => vertical(src, width, height),
        (false, false) => src.to_vec(),
    })
}

// ─── Normalize + patchify ────────────────────────────────────────────────

/// Patchify a resized RGB8 image (`[h][w][3]`, `h` and `w` multiples of 32)
/// into the processor's flat layout, normalizing on the way: returns
/// `[gh * gw, 1536]` row-major f32 with rows in 2x2 merge-block order and
/// each row `[c][t][py][px]` (the two temporal frames identical).
pub fn patchify_rgb8(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    if width % RESIZE_FACTOR != 0 || height % RESIZE_FACTOR != 0 {
        return Err(err(format!("patchify needs multiples of {RESIZE_FACTOR}, got {width}x{height}")));
    }
    if rgb.len() != width * height * 3 {
        return Err(err(format!("RGB buffer is {} bytes, expected {}", rgb.len(), width * height * 3)));
    }
    let (gh, gw) = (height / PATCH_SIZE, width / PATCH_SIZE);
    let (p, m) = (PATCH_SIZE, SPATIAL_MERGE);
    // (v / 255 - mean) / std, computed like the processor (rescale, then normalize).
    let norm = |v: u8| ((v as f32 / 255.0) - IMAGE_MEAN) / IMAGE_STD;
    let mut out = Vec::with_capacity(gh * gw * PATCH_DIM);
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for mh in 0..m {
                for mw in 0..m {
                    let (r, c) = (bh * m + mh, bw * m + mw);
                    for ch in 0..IN_CHANNELS {
                        for _t in 0..TEMPORAL_PATCH {
                            for py in 0..p {
                                let y = r * p + py;
                                let base = (y * width + c * p) * 3 + ch;
                                for px in 0..p {
                                    out.push(norm(rgb[base + px * 3]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The resized RGB8 pixels (`[h'][w'][3]`), `(h', w')` and `grid_thw` for an image.
pub fn resize_for_vision(img: &image::DynamicImage, max_pixels: u64) -> Result<(Vec<u8>, (usize, usize), [usize; 3])> {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let ((th, tw), grid) = target_size(h, w, max_pixels)?;
    let resized = resize_bicubic(rgb.as_raw(), w, h, tw, th)?;
    Ok((resized, (th, tw), grid))
}

/// Preprocess one image for [`Qwen4Vision::encode`]: returns the patches
/// `[gh * gw, 1536]` (f32, on `device`) and `grid_thw = [1, gh, gw]`.
/// `max_pixels` caps the resized area ([`DEFAULT_MAX_IMAGE_PIXELS`] by
/// default); larger images are downscaled, never cropped, and images under
/// [`MIN_IMAGE_PIXELS`] are upscaled.
pub fn preprocess(img: &image::DynamicImage, max_pixels: u64, device: &Device) -> Result<(Tensor, [usize; 3])> {
    let (rgb, (h, w), grid) = resize_for_vision(img, max_pixels)?;
    let patches = patchify_rgb8(&rgb, w, h)?;
    let n = grid[1] * grid[2];
    Ok((Tensor::from_vec(patches, (n, PATCH_DIM), device)?, grid))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX4: u64 = DEFAULT_MAX_IMAGE_PIXELS;

    fn sr(h: usize, w: usize, max: u64) -> (usize, usize) {
        smart_resize(h, w, 32, MIN_IMAGE_PIXELS, max).unwrap()
    }

    fn shapes_png() -> image::DynamicImage {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/validation/assets/qwen4/shapes.png");
        image::open(p).expect("docs/validation/assets/qwen4/shapes.png")
    }

    /// Values from transformers `smart_resize(h, w, 32, 65536, max)` (Python 3, run on the copied function).
    #[test]
    fn qwen4_vision_preprocess_smart_resize_matches_python() {
        let cases: &[(usize, usize, u64, (usize, usize))] = &[
            (384, 512, MAX4, (384, 512)),
            (3000, 4000, MAX4, (1760, 2336)),
            (3000, 4000, 1_048_576, (864, 1152)),
            (100, 100, MAX4, (256, 256)),
            (64, 96, MAX4, (224, 320)),
            (393, 401, MAX4, (384, 416)),
            (48, 80, MAX4, (224, 352)),
            (1080, 1920, MAX4, (1088, 1920)),
            (4032, 3024, MAX4, (2336, 1760)),
            (2160, 3840, MAX4, (1536, 2720)),
            (16, 3000, MAX4, (32, 3520)),
            (400, 48, MAX4, (768, 96)),
            (4096, 4096, 16_777_216, (4096, 4096)),
            (5000, 5000, MAX4, (2048, 2048)),
            (208, 336, MAX4, (224, 352)),
            (1, 150, MAX4, (32, 3136)),
            // Python round() is half to even: 8.5 -> 8, 12.5 -> 12, 10.5 -> 10, 14.5 -> 14, 7.5 -> 8, 11.5 -> 12.
            (272, 400, MAX4, (256, 384)),
            (336, 464, MAX4, (320, 448)),
            (240, 368, MAX4, (256, 384)),
        ];
        for &(h, w, max, want) in cases {
            assert_eq!(sr(h, w, max), want, "smart_resize({h}, {w}, max {max})");
        }
    }

    #[test]
    fn qwen4_vision_preprocess_shapes_png_192_tokens() {
        let img = shapes_png();
        assert_eq!((img.width(), img.height()), (512, 384));
        let (patches, grid) = preprocess(&img, MAX4, &Device::Cpu).unwrap();
        assert_eq!(sr(384, 512, MAX4), (384, 512));
        assert_eq!(grid, [1, 24, 32]);
        assert_eq!(n_image_tokens(grid), 192);
        assert_eq!(patches.dims(), &[24 * 32, PATCH_DIM]);
        let v: Vec<f32> = patches.flatten_all().unwrap().to_vec1().unwrap();
        assert!(v.iter().all(|x| x.is_finite() && (-1.0..=1.0).contains(x)));
        // No resize at 512x384: patch 0 starts with pixel (0,0) red channel, both frames equal.
        let rgb = img.to_rgb8();
        let p00 = rgb.get_pixel(0, 0).0;
        let want = (p00[0] as f32 / 255.0 - 0.5) / 0.5;
        assert!((v[0] - want).abs() < 1e-6);
        assert_eq!(v[0..256], v[256..512], "temporal frames duplicated");
    }

    #[test]
    fn qwen4_vision_preprocess_4mp_downscale() {
        for &(h, w) in &[(3000usize, 4000usize), (4000, 3000), (2160, 3840), (5000, 5000), (4032, 3024)] {
            let (th, tw) = sr(h, w, MAX4);
            assert!((th * tw) as u64 <= MAX4, "{h}x{w} -> {th}x{tw}");
            assert_eq!((th % 32, tw % 32), (0, 0));
            // Aspect ratio within one factor step (floor on each side).
            let scale = (MAX4 as f64 / (h * w) as f64).sqrt();
            assert!((h as f64 * scale - th as f64).abs() <= 32.0, "{h}x{w} -> {th}x{tw}");
            assert!((w as f64 * scale - tw as f64).abs() <= 32.0, "{h}x{w} -> {th}x{tw}");
        }
        // The grid/token count of a 4000x3000 photo at 4 MP.
        let ((th, tw), grid) = target_size(3000, 4000, MAX4).unwrap();
        assert_eq!((th, tw), (1760, 2336));
        assert_eq!(grid, [1, 110, 146]);
        assert_eq!(n_image_tokens(grid), 4015);
        // A real downscale through `preprocess` (a smaller over-cap image keeps the test fast).
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(1200, 900, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }));
        let (p, grid) = preprocess(&img, 262_144, &Device::Cpu).unwrap();
        let (h, w) = (grid[1] * 16, grid[2] * 16);
        assert!((h * w) as u64 <= 262_144 && h % 32 == 0 && w % 32 == 0, "{h}x{w}");
        assert_eq!(p.dims(), &[grid[1] * grid[2], PATCH_DIM]);
    }

    #[test]
    fn qwen4_vision_preprocess_1mp_variant() {
        let (th, tw) = sr(3000, 4000, 1_048_576);
        assert_eq!((th, tw), (864, 1152));
        assert!((th * tw) as u64 <= 1_048_576);
        let ((_, _), grid) = target_size(3000, 4000, 1_048_576).unwrap();
        assert_eq!(n_image_tokens(grid), 54 * 72 / 4);
        // Under the cap nothing changes.
        assert_eq!(sr(384, 512, 1_048_576), (384, 512));
    }

    #[test]
    fn qwen4_vision_preprocess_tiny_upscaled() {
        let (th, tw) = sr(100, 100, MAX4);
        assert!((th * tw) as u64 >= MIN_IMAGE_PIXELS);
        assert_eq!((th, tw), (256, 256));
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(100, 100, image::Rgb([10, 200, 30])));
        let (p, grid) = preprocess(&img, MAX4, &Device::Cpu).unwrap();
        assert_eq!(grid, [1, 16, 16]);
        assert_eq!(n_image_tokens(grid), 64);
        // A flat colour stays flat through the resize (weights sum to 1).
        let v: Vec<f32> = p.flatten_all().unwrap().to_vec1().unwrap();
        let r = (10.0 / 255.0 - 0.5) / 0.5;
        assert!((v[0] - r).abs() < 1e-6, "{}", v[0]);
    }

    #[test]
    fn qwen4_vision_preprocess_aspect_ratio_error() {
        let e = smart_resize(10, 3000, 32, MIN_IMAGE_PIXELS, MAX4).unwrap_err().to_string();
        assert!(e.contains("aspect ratio"), "{e}");
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::new(3000, 10));
        assert!(preprocess(&img, MAX4, &Device::Cpu).is_err());
        assert!(smart_resize(0, 10, 32, MIN_IMAGE_PIXELS, MAX4).is_err());
    }

    #[test]
    fn qwen4_vision_preprocess_pixel_range_and_layout() {
        // A 64x64 gradient image (upscaled to 256x256): values in [-1, 1], and
        // the patch layout equals a direct [c][t][py][px] gather of the resized image.
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(64, 64, |x, y| {
            image::Rgb([(x * 4) as u8, (y * 4) as u8, 255 - (x * 2) as u8])
        }));
        let (rgb, (h, w), grid) = resize_for_vision(&img, MAX4).unwrap();
        assert_eq!((h, w), (256, 256));
        let v = patchify_rgb8(&rgb, w, h).unwrap();
        assert!(v.iter().all(|x| (-1.0..=1.0).contains(x)));
        assert!(v.iter().any(|&x| x < -0.5) && v.iter().any(|&x| x > 0.5));
        // Token 5 = merge block (0, 1), sub-patch (0, 1) -> patch row 0, col 3.
        let (row, col, tok) = (0usize, 3usize, 5usize);
        for ch in 0..3 {
            for t in 0..2 {
                for py in [0usize, 7, 15] {
                    for px in [0usize, 9, 15] {
                        let got = v[tok * PATCH_DIM + ((ch * 2 + t) * 16 + py) * 16 + px];
                        let pix = rgb[((row * 16 + py) * w + col * 16 + px) * 3 + ch];
                        assert_eq!(got, (pix as f32 / 255.0 - 0.5) / 0.5);
                    }
                }
            }
        }
        assert_eq!(grid, [1, 16, 16]);
    }

    #[test]
    fn qwen4_vision_preprocess_bicubic_identity_and_constant() {
        let src: Vec<u8> = (0..32 * 32 * 3).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(resize_bicubic(&src, 32, 32, 32, 32).unwrap(), src);
        let flat = vec![77u8; 50 * 30 * 3];
        let out = resize_bicubic(&flat, 50, 30, 96, 64).unwrap();
        assert!(out.iter().all(|&v| v == 77));
        let out = resize_bicubic(&flat, 50, 30, 32, 32).unwrap();
        assert!(out.iter().all(|&v| v == 77));
    }
}
