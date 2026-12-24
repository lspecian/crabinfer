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
    if !width.is_multiple_of(RESIZE_FACTOR) || !height.is_multiple_of(RESIZE_FACTOR) {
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

/// An image after [`smart_resize`] + [`resize_bicubic`].
#[derive(Debug, Clone)]
pub struct ResizedImage {
    /// Packed RGB8, `[height][width][3]`.
    pub rgb: Vec<u8>,
    pub height: usize,
    pub width: usize,
    /// `[1, height / 16, width / 16]`.
    pub grid_thw: [usize; 3],
}

/// Resize an image for the vision tower (RGB, smart-resized under `max_pixels`).
pub fn resize_for_vision(img: &image::DynamicImage, max_pixels: u64) -> Result<ResizedImage> {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let ((th, tw), grid_thw) = target_size(h, w, max_pixels)?;
    let resized = resize_bicubic(rgb.as_raw(), w, h, tw, th)?;
    Ok(ResizedImage { rgb: resized, height: th, width: tw, grid_thw })
}

/// Preprocess one image for [`Qwen4Vision::encode`]: returns the patches
/// `[gh * gw, 1536]` (f32, on `device`) and `grid_thw = [1, gh, gw]`.
/// `max_pixels` caps the resized area ([`DEFAULT_MAX_IMAGE_PIXELS`] by
/// default); larger images are downscaled, never cropped, and images under
/// [`MIN_IMAGE_PIXELS`] are upscaled.
pub fn preprocess(img: &image::DynamicImage, max_pixels: u64, device: &Device) -> Result<(Tensor, [usize; 3])> {
    let ResizedImage { rgb, height: h, width: w, grid_thw: grid } = resize_for_vision(img, max_pixels)?;
    let patches = patchify_rgb8(&rgb, w, h)?;
    let n = grid[1] * grid[2];
    Ok((Tensor::from_vec(patches, (n, PATCH_DIM), device)?, grid))
}

// ─── Request images (23-13): decoding, preparation, pad expansion ─────────
//
// The server and the CLI never name `image::` types: they hand a data URL
// or a file path to these functions and get [`PreparedImage`]s back, then
// [`expand_image_pads`] builds the engine's [`MultimodalInput`].

/// Media types a `data:` image URL may carry.
pub const DATA_URL_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/jpg", "image/webp"];

/// Decode a `data:image/(png|jpeg|webp);base64,...` URL. Errors name the
/// problem: not a data URL, unsupported media type, not base64, bad base64,
/// undecodable image.
pub fn decode_data_url(url: &str) -> Result<image::DynamicImage> {
    use base64::Engine;
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| err(format!("not a data URL (expected data:image/png|jpeg|webp;base64,...; got {:?})", head(url))))?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| err("malformed data URL: no ',' between the media type and the data"))?;
    let mut fields = meta.split(';');
    let media = fields.next().unwrap_or("").trim().to_ascii_lowercase();
    if !DATA_URL_MEDIA_TYPES.contains(&media.as_str()) {
        return Err(err(format!(
            "unsupported image media type {media:?} in data URL (supported: image/png, image/jpeg, image/webp)"
        )));
    }
    if !fields.any(|f| f.trim().eq_ignore_ascii_case("base64")) {
        return Err(err("data URL is not base64-encoded (expected ';base64,')"));
    }
    let compact: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .map_err(|e| err(format!("bad base64 in data URL: {e}")))?;
    image::load_from_memory(&bytes).map_err(|e| err(format!("undecodable {media} image: {e}")))
}

fn head(s: &str) -> String {
    let mut h: String = s.chars().take(32).collect();
    if s.chars().count() > 32 {
        h.push_str("...");
    }
    h
}

/// Read an image file (png, jpeg or webp).
pub fn load_image_file(path: &std::path::Path) -> Result<image::DynamicImage> {
    let bytes = std::fs::read(path).map_err(|e| err(format!("cannot read image {}: {e}", path.display())))?;
    image::load_from_memory(&bytes).map_err(|e| err(format!("undecodable image {}: {e}", path.display())))
}

/// One image ready for the engine: [`ImageInput`] without its prompt offset.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedImage {
    /// `[gh * gw, PATCH_DIM]` row-major f32 patches.
    pub patches: Vec<f32>,
    /// `[1, gh, gw]`.
    pub grid_thw: [usize; 3],
    /// `<|image_pad|>` tokens this image expands to.
    pub n_tokens: usize,
    /// Decoded size `(width, height)`.
    pub source_size: (usize, usize),
    /// Resized size `(width, height)` (multiples of 32).
    pub resized_size: (usize, usize),
}

impl PreparedImage {
    /// The engine's [`ImageInput`] for pads starting at `token_offset`.
    pub fn into_input(self, token_offset: usize) -> crate::serving::models::ImageInput {
        crate::serving::models::ImageInput { patches: self.patches, grid_thw: self.grid_thw, token_offset, n_tokens: self.n_tokens }
    }
}

/// Resize (under `max_pixels`, aspect kept) and patchify one image.
pub fn prepare_image(img: &image::DynamicImage, max_pixels: u64) -> Result<PreparedImage> {
    let (sw, sh) = (img.width() as usize, img.height() as usize);
    let ResizedImage { rgb, height, width, grid_thw } = resize_for_vision(img, max_pixels)?;
    let patches = patchify_rgb8(&rgb, width, height)?;
    Ok(PreparedImage { patches, grid_thw, n_tokens: n_image_tokens(grid_thw), source_size: (sw, sh), resized_size: (width, height) })
}

/// Expand each single `pad_id` in `tokens` (one per image, in prompt
/// order, as the qwen4 template emits `<|vision_start|><|image_pad|><|vision_end|>`)
/// to the image's `n_tokens` pads. Returns the expanded prompt and the
/// engine input, with each image's `token_offset` at its first pad. Errors
/// when the pad count differs from the image count.
pub fn expand_image_pads(
    tokens: &[u32],
    pad_id: u32,
    images: Vec<PreparedImage>,
) -> std::result::Result<(Vec<u32>, crate::serving::models::MultimodalInput), String> {
    let pads = tokens.iter().filter(|&&t| t == pad_id).count();
    if pads != images.len() {
        return Err(format!("the prompt has {pads} image placeholder(s) for {} image(s)", images.len()));
    }
    let extra: usize = images.iter().map(|i| i.n_tokens.saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(tokens.len() + extra);
    let mut images = images.into_iter();
    let mut inputs = Vec::new();
    for &t in tokens {
        if t == pad_id {
            let im = images.next().expect("pad count checked");
            let n = im.n_tokens;
            inputs.push(im.into_input(out.len()));
            out.extend(std::iter::repeat(pad_id).take(n));
        } else {
            out.push(t);
        }
    }
    let mm = crate::serving::models::MultimodalInput::new(inputs);
    mm.check_spans(out.len())?;
    Ok((out, mm))
}

// ─── Vision model (Qwen3-VL ViT + qwen3vl_merger, no deepstack) ──────────
//
// Adapted from candle-transformers `models/qwen3_vl/vision.rs` (+
// `conv3d_temporal_2.rs`) at pin cc239bac (Apache-2.0 / MIT). candle keeps
// `qwen3_vl::vision` private (`mod vision;` with no re-export), so the needed
// parts are copied here with these changes:
// - the temporal Conv3d (two Conv2d, one per frame) is a single Linear over
//   the flattened `[c, t, py, px]` patch (the kernel covers the whole patch
//   at stride 16, so the convolution is exactly a matmul);
// - attention is chunked over queries so a 4 MP image (16,384 patches) never
//   materializes a full `[heads, N, N]` score matrix; no per-chunk
//   `synchronize`;
// - one image per call (`cu_seqlens` = [0, N]), no deepstack mergers;
// - position-embedding interpolation and the 2-D rotary tables are built on
//   the host directly in merge-block order (same math as candle's
//   `fast_pos_embed_interpolate` / `rot_pos_emb`);
// - activations follow the model definition (transformers
//   `Qwen3VLVisionMLP` with `hidden_act = gelu_pytorch_tanh`, and
//   `Qwen3VLVisionPatchMerger` with `nn.GELU()` = erf). llama.cpp b12977
//   (`tools/mtmd/models/qwen3vl.cpp`) uses `ggml_gelu` (tanh) for both
//   (`clip.use_gelu = true` -> FFN_GELU; the merger passes FFN_GELU).
//
// GGUF -> HF (candle VarBuilder) names, checked against
// `tools/mtmd/mtmd-model.cpp` + `models/qwen3vl.cpp`:
//   v.patch_embd.weight, v.patch_embd.weight.1 -> patch_embed.proj.weight
//       (stacked on dim 2: `[hidden, 3, 2, 16, 16]`, frame 0 then frame 1)
//   v.patch_embd.bias     -> patch_embed.proj.bias
//   v.position_embd.weight -> pos_embed.weight `[num_pos, hidden]`
//   v.blk.N.ln1 / ln2     -> blocks.N.norm1 / norm2 (weight + bias)
//   v.blk.N.attn_qkv      -> blocks.N.attn.qkv (Q | K | V rows)
//   v.blk.N.attn_out      -> blocks.N.attn.proj
//   v.blk.N.ffn_up / ffn_down -> blocks.N.mlp.linear_fc1 / linear_fc2
//   v.post_ln             -> merger.norm (qwen3vl.cpp: post-layernorm on the
//                            1152-wide hidden states before the 4x reshape,
//                            = `Qwen3VLVisionPatchMerger.norm` with
//                            use_postshuffle_norm = false)
//   mm.0 / mm.2           -> merger.linear_fc1 / linear_fc2
// candle's GGUF shapes are the ggml `ne` reversed, which is already the
// torch `[out, in]` layout, so no transpose is needed.

use candle_core::quantized::{gguf_file, GgmlDType};
use candle_core::{DType, D};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder};

/// The vision tower's shape, from the mmproj `clip.vision.*` keys.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    /// Merger output (= the language model's hidden size).
    pub out_hidden_size: usize,
    /// `clip.vision.image_size`; the learned position grid is `image_size / patch_size` per side.
    pub image_size: usize,
    /// `(image_size / patch_size)^2`.
    pub num_position_embeddings: usize,
    pub eps: f64,
}

impl Qwen4VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
    pub fn num_grid_per_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Validate an mmproj header (`clip`, `qwen3vl_merger`, GELU, no deepstack,
    /// mean/std 0.5, the patch/merge sizes the preprocessing assumes) and read
    /// the config.
    pub fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let md = &ct.metadata;
        let get = |k: &str| md.get(k).ok_or_else(|| err(format!("mmproj is missing `{k}`")));
        let u = |k: &str| -> Result<usize> { Ok(get(k)?.to_u32()? as usize) };
        let arch = get("general.architecture")?.to_string()?;
        if arch != "clip" {
            return Err(err(format!("mmproj general.architecture is `{arch}`, expected `clip`")));
        }
        let proj = get("clip.projector_type")?.to_string()?;
        if proj != "qwen3vl_merger" {
            return Err(err(format!("mmproj clip.projector_type is `{proj}`, expected `qwen3vl_merger`")));
        }
        if let Some(v) = md.get("clip.has_vision_encoder") {
            if !v.to_bool()? {
                return Err(err("mmproj has no vision encoder (clip.has_vision_encoder = false)"));
            }
        }
        let use_gelu = md.get("clip.use_gelu").map(|v| v.to_bool()).transpose()?.unwrap_or(false);
        let use_silu = md.get("clip.use_silu").map(|v| v.to_bool()).transpose()?.unwrap_or(false);
        if !use_gelu || use_silu {
            return Err(err("mmproj FFN activation is not GELU (clip.use_gelu must be true); only GELU is implemented"));
        }
        if let Some(v) = md.get("clip.vision.is_deepstack_layers") {
            let flags = v.to_vec()?;
            if let Some(i) = flags.iter().position(|f| f.to_bool().unwrap_or(true)) {
                return Err(err(format!(
                    "mmproj has deepstack layers (clip.vision.is_deepstack_layers[{i}] = true); deepstack is not supported"
                )));
            }
        }
        for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
            if let Some(v) = md.get(key) {
                let vals = v.to_vec()?.iter().map(|x| x.to_f32()).collect::<Result<Vec<_>>>()?;
                if vals.iter().any(|&x| (x - 0.5).abs() > 1e-6) {
                    return Err(err(format!("mmproj {key} = {vals:?}; the preprocessing assumes 0.5")));
                }
            }
        }
        let merge = md.get("clip.vision.spatial_merge_size").map(|v| v.to_u32()).transpose()?.unwrap_or(2) as usize;
        let patch = u("clip.vision.patch_size")?;
        if patch != PATCH_SIZE || merge != SPATIAL_MERGE {
            return Err(err(format!(
                "mmproj patch {patch} / spatial merge {merge}; the preprocessing assumes {PATCH_SIZE} / {SPATIAL_MERGE}"
            )));
        }
        let eps = md.get("clip.vision.attention.layer_norm_epsilon").map(|v| v.to_f32()).transpose()?.unwrap_or(1e-6);
        let image_size = u("clip.vision.image_size")?;
        let side = image_size / patch;
        let cfg = Self {
            depth: u("clip.vision.block_count")?,
            hidden_size: u("clip.vision.embedding_length")?,
            intermediate_size: u("clip.vision.feed_forward_length")?,
            num_heads: u("clip.vision.attention.head_count")?,
            patch_size: patch,
            temporal_patch_size: TEMPORAL_PATCH,
            spatial_merge_size: merge,
            out_hidden_size: u("clip.vision.projection_dim")?,
            image_size,
            num_position_embeddings: side * side,
            eps: eps as f64,
        };
        if cfg.num_heads == 0 || !cfg.hidden_size.is_multiple_of(cfg.num_heads) || !cfg.head_dim().is_multiple_of(4) {
            return Err(err(format!("hidden {} / heads {}: head_dim must be a multiple of 4", cfg.hidden_size, cfg.num_heads)));
        }
        if side < 2 || side * patch != image_size {
            return Err(err(format!("image_size {image_size} is not a multiple of patch {patch}")));
        }
        Ok(cfg)
    }
}

struct VisionBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// Qwen4's vision encoder: Qwen3-VL ViT (27 blocks) + `qwen3vl_merger`,
/// loaded from the mmproj GGUF. [`encode`](Self::encode) maps preprocessed
/// patches to `[n_image_tokens, out_hidden_size]` embeddings.
pub struct Qwen4Vision {
    cfg: Qwen4VisionConfig,
    patch_embed: Linear,
    /// `[num_pos, hidden]`, F32 (interpolated on use, then cast).
    pos_embed: Tensor,
    blocks: Vec<VisionBlock>,
    merger_norm: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    /// Rotary inverse frequencies (`head_dim / 4` of them, theta 10,000).
    inv_freq: Vec<f32>,
    device: Device,
    dtype: DType,
}

/// Attention score budget per query chunk, in f32 elements (256 MiB).
const ATTN_CHUNK_ELEMS: usize = 64 << 20;
/// Vision rotary theta.
const VISION_ROPE_THETA: f32 = 10_000.0;
/// mmproj tensor types this loader dequantizes.
const ALLOWED_TYPES: [GgmlDType; 4] = [GgmlDType::F32, GgmlDType::F16, GgmlDType::BF16, GgmlDType::Q8_0];

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last = xs.dim(D::Minus1)?;
    let x1 = xs.narrow(D::Minus1, 0, last / 2)?;
    let x2 = xs.narrow(D::Minus1, last / 2, last - last / 2)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

impl Qwen4Vision {
    /// Load the mmproj GGUF at `path` onto `device`; weights are dequantized
    /// (F16/BF16/F32/Q8_0) and kept in `dtype` (F32 or F16), except the
    /// position table, which stays F32.
    pub fn from_mmproj(path: impl AsRef<std::path::Path>, device: &Device, dtype: DType) -> Result<Self> {
        let path = path.as_ref();
        let mut f = std::fs::File::open(path).map_err(|e| err(format!("open {}: {e}", path.display())))?;
        let ct = gguf_file::Content::read(&mut f).map_err(|e| err(format!("read {}: {e}", path.display())))?;
        let cfg = Qwen4VisionConfig::from_gguf(&ct)?;
        let tensors = Self::hf_tensors(&ct, &mut f, &cfg)?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        Self::new(cfg, vb, device, dtype)
    }

    /// Every mmproj tensor dequantized to F32 on the CPU under its HF name;
    /// errors on a missing tensor, an unexpected one (pre-layernorm, deepstack,
    /// gated FFN...) or an unsupported type.
    fn hf_tensors(
        ct: &gguf_file::Content,
        f: &mut std::fs::File,
        cfg: &Qwen4VisionConfig,
    ) -> Result<std::collections::HashMap<String, Tensor>> {
        let mut map = std::collections::HashMap::new();
        let mut used = std::collections::HashSet::new();
        let mut load = |name: &str, used: &mut std::collections::HashSet<String>| -> Result<Tensor> {
            let info = ct.tensor_infos.get(name).ok_or_else(|| err(format!("mmproj is missing tensor `{name}`")))?;
            if !ALLOWED_TYPES.contains(&info.ggml_dtype) {
                return Err(err(format!("mmproj tensor `{name}` is {:?}; supported: F32, F16, BF16, Q8_0", info.ggml_dtype)));
            }
            used.insert(name.to_string());
            ct.tensor(f, name, &Device::Cpu)?.dequantize(&Device::Cpu)?.to_dtype(DType::F32)
        };
        let w0 = load("v.patch_embd.weight", &mut used)?;
        let w1 = load("v.patch_embd.weight.1", &mut used)?;
        map.insert("patch_embed.proj.weight".to_string(), Tensor::stack(&[&w0, &w1], 2)?);
        map.insert("patch_embed.proj.bias".to_string(), load("v.patch_embd.bias", &mut used)?);
        map.insert("pos_embed.weight".to_string(), load("v.position_embd.weight", &mut used)?);
        for i in 0..cfg.depth {
            for (g, h) in [
                ("ln1", "norm1"),
                ("ln2", "norm2"),
                ("attn_qkv", "attn.qkv"),
                ("attn_out", "attn.proj"),
                ("ffn_up", "mlp.linear_fc1"),
                ("ffn_down", "mlp.linear_fc2"),
            ] {
                for wb in ["weight", "bias"] {
                    map.insert(format!("blocks.{i}.{h}.{wb}"), load(&format!("v.blk.{i}.{g}.{wb}"), &mut used)?);
                }
            }
        }
        for (g, h) in [("v.post_ln", "merger.norm"), ("mm.0", "merger.linear_fc1"), ("mm.2", "merger.linear_fc2")] {
            for wb in ["weight", "bias"] {
                map.insert(format!("{h}.{wb}"), load(&format!("{g}.{wb}"), &mut used)?);
            }
        }
        let mut extra: Vec<&String> = ct.tensor_infos.keys().filter(|k| !used.contains(*k)).collect();
        extra.sort();
        if !extra.is_empty() {
            return Err(err(format!("mmproj has unsupported tensors (not a plain Qwen3-VL ViT + merger): {extra:?}")));
        }
        Ok(map)
    }

    /// Build from a VarBuilder with candle `qwen3_vl` vision names
    /// (`patch_embed.proj`, `pos_embed`, `blocks.N.*`, `merger.*`).
    pub fn new(cfg: Qwen4VisionConfig, vb: VarBuilder, device: &Device, dtype: DType) -> Result<Self> {
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(err(format!("unsupported vision dtype {dtype:?}")));
        }
        let (h, ff, out) = (cfg.hidden_size, cfg.intermediate_size, cfg.out_hidden_size);
        let merged = h * cfg.spatial_merge_size * cfg.spatial_merge_size;
        let get = |shape: &[usize], name: &str| -> Result<Tensor> {
            vb.get(shape, name)?.to_dtype(dtype)?.to_device(device)
        };
        let linear = |i: usize, o: usize, p: &str| -> Result<Linear> {
            Ok(Linear::new(get(&[o, i], &format!("{p}.weight"))?, Some(get(&[o], &format!("{p}.bias"))?)))
        };
        let norm = |n: usize, p: &str| -> Result<LayerNorm> {
            Ok(LayerNorm::new(get(&[n], &format!("{p}.weight"))?, get(&[n], &format!("{p}.bias"))?, cfg.eps))
        };
        let (p, t) = (cfg.patch_size, cfg.temporal_patch_size);
        let pw = vb.get(&[h, IN_CHANNELS, t, p, p][..], "patch_embed.proj.weight")?;
        let patch_embed = Linear::new(
            pw.reshape((h, IN_CHANNELS * t * p * p))?.to_dtype(dtype)?.to_device(device)?,
            Some(get(&[h], "patch_embed.proj.bias")?),
        );
        let pos_embed =
            vb.get(&[cfg.num_position_embeddings, h][..], "pos_embed.weight")?.to_dtype(DType::F32)?.to_device(device)?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let b = format!("blocks.{i}");
            blocks.push(VisionBlock {
                norm1: norm(h, &format!("{b}.norm1"))?,
                norm2: norm(h, &format!("{b}.norm2"))?,
                qkv: linear(h, 3 * h, &format!("{b}.attn.qkv"))?,
                proj: linear(h, h, &format!("{b}.attn.proj"))?,
                fc1: linear(h, ff, &format!("{b}.mlp.linear_fc1"))?,
                fc2: linear(ff, h, &format!("{b}.mlp.linear_fc2"))?,
            });
        }
        let rot_dim = cfg.head_dim() / 2;
        let inv_freq =
            (0..rot_dim).step_by(2).map(|i| 1f32 / VISION_ROPE_THETA.powf(i as f32 / rot_dim as f32)).collect();
        Ok(Self {
            merger_norm: norm(h, "merger.norm")?,
            merger_fc1: linear(merged, merged, "merger.linear_fc1")?,
            merger_fc2: linear(merged, out, "merger.linear_fc2")?,
            cfg,
            patch_embed,
            pos_embed,
            blocks,
            inv_freq,
            device: device.clone(),
            dtype,
        })
    }

    pub fn config(&self) -> &Qwen4VisionConfig {
        &self.cfg
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// `(row, col)` of every patch in merge-block order.
    fn merge_order(&self, gh: usize, gw: usize) -> Vec<(usize, usize)> {
        let m = self.cfg.spatial_merge_size;
        let mut v = Vec::with_capacity(gh * gw);
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for ih in 0..m {
                    for iw in 0..m {
                        v.push((bh * m + ih, bw * m + iw));
                    }
                }
            }
        }
        v
    }

    /// Bilinear (align_corners) interpolation of the learned position grid to
    /// `gh x gw`, in merge-block order: `[gh * gw, hidden]` F32.
    fn pos_embeds(&self, coords: &[(usize, usize)], gh: usize, gw: usize) -> Result<Tensor> {
        let side = self.cfg.num_grid_per_side();
        let lin = |steps: usize| -> Vec<f32> {
            if steps == 1 {
                return vec![0.0];
            }
            let step = (side - 1) as f32 / (steps - 1) as f32;
            (0..steps).map(|i| i as f32 * step).collect()
        };
        let (hv, wv) = (lin(gh), lin(gw));
        let n = coords.len();
        let mut idx = vec![0u32; 4 * n];
        let mut wts = vec![0f32; 4 * n];
        for (j, &(r, c)) in coords.iter().enumerate() {
            let (y, x) = (hv[r], wv[c]);
            let (yf, xf) = (y.floor() as usize, x.floor() as usize);
            let (yc, xc) = ((y.ceil() as usize).min(side - 1), (x.ceil() as usize).min(side - 1));
            let (dy, dx) = (y - yf as f32, x - xf as f32);
            let cells = [(yf, xf), (yf, xc), (yc, xf), (yc, xc)];
            let ws = [(1.0 - dy) * (1.0 - dx), (1.0 - dy) * dx, dy * (1.0 - dx), dy * dx];
            for k in 0..4 {
                idx[k * n + j] = (cells[k].0 * side + cells[k].1) as u32;
                wts[k * n + j] = ws[k];
            }
        }
        let idx = Tensor::from_vec(idx, 4 * n, &self.device)?;
        let wts = Tensor::from_vec(wts, (4, n, 1), &self.device)?;
        let rows = self.pos_embed.index_select(&idx, 0)?.reshape((4, n, self.cfg.hidden_size))?;
        rows.broadcast_mul(&wts)?.sum(0)
    }

    /// 2-D rotary `(cos, sin)`, each `[n, head_dim]` F32: per patch
    /// `[row * inv_freq, col * inv_freq]` repeated twice.
    fn rotary(&self, coords: &[(usize, usize)]) -> Result<(Tensor, Tensor)> {
        let hd = self.cfg.head_dim();
        let nf = self.inv_freq.len();
        debug_assert_eq!(4 * nf, hd);
        let n = coords.len();
        let mut cos = Vec::with_capacity(n * hd);
        let mut sin = Vec::with_capacity(n * hd);
        let mut emb = vec![0f32; 2 * nf];
        for &(r, c) in coords {
            for (k, &f) in self.inv_freq.iter().enumerate() {
                emb[k] = r as f32 * f;
                emb[nf + k] = c as f32 * f;
            }
            for _ in 0..2 {
                cos.extend(emb.iter().map(|v| v.cos()));
                sin.extend(emb.iter().map(|v| v.sin()));
            }
        }
        Ok((Tensor::from_vec(cos, (n, 1, hd), &self.device)?, Tensor::from_vec(sin, (n, 1, hd), &self.device)?))
    }

    /// Full (non-causal) attention over one image, chunked over queries.
    fn attention(&self, blk: &VisionBlock, xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let n = xs.dim(0)?;
        let (nh, hd) = (self.cfg.num_heads, self.cfg.head_dim());
        let qkv = blk.qkv.forward(xs)?.reshape((n, 3, nh, hd))?;
        let part = |i: usize| -> Result<Tensor> { qkv.narrow(1, i, 1)?.squeeze(1)?.to_dtype(DType::F32) };
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        let q = (q.broadcast_mul(cos)? + rotate_half(&q)?.broadcast_mul(sin)?)?;
        let k = (k.broadcast_mul(cos)? + rotate_half(&k)?.broadcast_mul(sin)?)?;
        let q = (q.transpose(0, 1)?.contiguous()? / (hd as f64).sqrt())?; // [nh, n, hd]
        let kt = k.transpose(0, 1)?.transpose(1, 2)?.contiguous()?; // [nh, hd, n]
        let v = v.transpose(0, 1)?.contiguous()?; // [nh, n, hd]
        let chunk = (ATTN_CHUNK_ELEMS / (nh * n)).clamp(1, n);
        let mut outs = Vec::with_capacity(n.div_ceil(chunk));
        let mut start = 0;
        while start < n {
            let len = chunk.min(n - start);
            let s = q.narrow(1, start, len)?.matmul(&kt)?;
            let p = candle_nn::ops::softmax_last_dim(&s)?;
            outs.push(p.matmul(&v)?);
            start += len;
        }
        let o = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 1)? };
        let o = o.transpose(0, 1)?.reshape((n, nh * hd))?.to_dtype(self.dtype)?;
        blk.proj.forward(&o)
    }

    /// Encode one image's patches (`[gh * gw, 1536]` from [`preprocess`],
    /// any float dtype/device) into `[n_image_tokens, out_hidden_size]`
    /// embeddings (the merger output) in the model dtype.
    pub fn encode(&self, patches: &Tensor, grid_thw: [usize; 3]) -> Result<Tensor> {
        let [t, gh, gw] = grid_thw;
        let m = self.cfg.spatial_merge_size;
        if t != 1 {
            return Err(err(format!("grid_thw t = {t}: only still images (t = 1) are supported")));
        }
        if gh == 0 || gw == 0 || !gh.is_multiple_of(m) || !gw.is_multiple_of(m) {
            return Err(err(format!("grid {gh}x{gw} must be non-empty multiples of {m}")));
        }
        let n = gh * gw;
        if patches.dims() != [n, PATCH_DIM] {
            return Err(err(format!("patches {:?}, expected [{n}, {PATCH_DIM}] for grid {grid_thw:?}", patches.dims())));
        }
        let coords = self.merge_order(gh, gw);
        let xs = patches.to_device(&self.device)?.to_dtype(self.dtype)?;
        let xs = self.patch_embed.forward(&xs)?;
        let pos = self.pos_embeds(&coords, gh, gw)?.to_dtype(self.dtype)?;
        let mut xs = (xs + pos)?;
        let (cos, sin) = self.rotary(&coords)?;
        for blk in &self.blocks {
            let attn = self.attention(blk, &blk.norm1.forward(&xs)?, &cos, &sin)?;
            let xa = (xs + attn)?;
            let mlp = blk.fc2.forward(&blk.fc1.forward(&blk.norm2.forward(&xa)?)?.gelu()?)?;
            xs = (xa + mlp)?;
        }
        let merged = self.merger_norm.forward(&xs)?.reshape((n / (m * m), self.cfg.hidden_size * m * m))?;
        self.merger_fc2.forward(&self.merger_fc1.forward(&merged)?.gelu_erf()?)
    }

    /// [`preprocess`] + [`encode`](Self::encode): `(embeddings, grid_thw)`.
    pub fn encode_image(&self, img: &image::DynamicImage, max_pixels: u64) -> Result<(Tensor, [usize; 3])> {
        let (patches, grid) = preprocess(img, max_pixels, &self.device)?;
        Ok((self.encode(&patches, grid)?, grid))
    }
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
        let ResizedImage { rgb, height: h, width: w, grid_thw: grid } = resize_for_vision(&img, MAX4).unwrap();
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

    // ─── Encoder (tiny mmproj fixture) ───────────────────────────────────

    use crate::serving::testing::tiny_qwen4_mmproj::{write_tiny_qwen4_mmproj, TinyQwen4MmprojParams};

    /// 96x64 (w x h) synthetic image: gradients plus a red disc and a yellow box.
    fn fixture_image() -> image::DynamicImage {
        image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(96, 64, |x, y| {
            let (fx, fy) = (x as f32, y as f32);
            if (fx - 24.0).powi(2) + (fy - 32.0).powi(2) < 196.0 {
                image::Rgb([230, 20, 20])
            } else if (60..84).contains(&x) && (20..44).contains(&y) {
                image::Rgb([240, 220, 30])
            } else {
                image::Rgb([(x * 2) as u8, (y * 3) as u8, 160])
            }
        }))
    }

    fn fixture(p: &TinyQwen4MmprojParams) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny_qwen4_mmproj(dir.path(), p).unwrap();
        (dir, path)
    }

    fn to_vec(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn qwen4_vision_fixture_encode() {
        let p = TinyQwen4MmprojParams::default();
        let (_d, path) = fixture(&p);
        let vis = Qwen4Vision::from_mmproj(&path, &Device::Cpu, DType::F32).unwrap();
        assert_eq!(vis.config().num_position_embeddings, 16);
        assert_eq!(vis.config().head_dim(), 16);
        let img = fixture_image();
        let (emb, grid) = vis.encode_image(&img, MAX4).unwrap();
        // 64x96 -> smart_resize (224, 320) -> grid (1, 14, 20) -> 70 tokens.
        assert_eq!(grid, [1, 14, 20]);
        assert_eq!(n_image_tokens(grid), 70);
        assert_eq!(emb.dims(), &[70, p.projection]);
        let a = to_vec(&emb);
        assert!(a.iter().all(|x| x.is_finite()));
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        let std = (a.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / a.len() as f32).sqrt();
        assert!(std > 0.05, "degenerate embeddings: std {std}");
        // Tokens differ (the image is not flat).
        assert!(max_abs_diff(&a[0..p.projection], &a[p.projection..2 * p.projection]) > 1e-3);
        // Deterministic: a second load and encode gives the same bits.
        let vis2 = Qwen4Vision::from_mmproj(&path, &Device::Cpu, DType::F32).unwrap();
        let (emb2, _) = vis2.encode_image(&img, MAX4).unwrap();
        assert_eq!(a, to_vec(&emb2));
    }

    /// The Linear patch embedding over the flattened `[c, t, py, px]` patch
    /// equals the reference two-frame stride-16 Conv2d (llama.cpp
    /// `build_inp_temporal_merge`: conv(w0) + conv(w1) over the same frame)
    /// reordered to merge-block order.
    #[test]
    fn qwen4_vision_fixture_patch_embed_matches_conv() {
        let p = TinyQwen4MmprojParams::default();
        let (_d, path) = fixture(&p);
        let vis = Qwen4Vision::from_mmproj(&path, &Device::Cpu, DType::F32).unwrap();
        let ResizedImage { rgb, height: h, width: w, grid_thw: grid } = resize_for_vision(&fixture_image(), MAX4).unwrap();
        let patches = Tensor::from_vec(patchify_rgb8(&rgb, w, h).unwrap(), (grid[1] * grid[2], PATCH_DIM), &Device::Cpu)
            .unwrap();
        let ours = vis.patch_embed.forward(&patches).unwrap();

        let mut chw = vec![0f32; 3 * h * w];
        for c in 0..3 {
            for i in 0..h * w {
                chw[c * h * w + i] = (rgb[i * 3 + c] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
        let x = Tensor::from_vec(chw, (1, 3, h, w), &Device::Cpu).unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        let mut wt = |n: &str| ct.tensor(&mut f, n, &Device::Cpu).unwrap().dequantize(&Device::Cpu).unwrap();
        let (w0, w1, b) = (wt("v.patch_embd.weight"), wt("v.patch_embd.weight.1"), wt("v.patch_embd.bias"));
        let conv = (x.conv2d(&w0, 0, 16, 1, 1).unwrap() + x.conv2d(&w1, 0, 16, 1, 1).unwrap()).unwrap();
        let conv = conv.squeeze(0).unwrap().permute((1, 2, 0)).unwrap(); // [gh, gw, hidden]
        let conv = conv.broadcast_add(&b).unwrap();
        let rows: Vec<Tensor> =
            vis.merge_order(grid[1], grid[2]).iter().map(|&(r, c)| conv.get(r).unwrap().get(c).unwrap()).collect();
        let reference = Tensor::stack(&rows, 0).unwrap();
        let d = max_abs_diff(&to_vec(&ours), &to_vec(&reference));
        assert!(d < 1e-4, "patch embed vs conv2d: max abs diff {d}");
    }

    /// At the native grid (4x4 = the learned table) the interpolation is the
    /// identity: token (r, c) gets row r * 4 + c.
    #[test]
    fn qwen4_vision_fixture_pos_embed_native_grid_identity() {
        let (_d, path) = fixture(&TinyQwen4MmprojParams::default());
        let vis = Qwen4Vision::from_mmproj(&path, &Device::Cpu, DType::F32).unwrap();
        let coords = vis.merge_order(4, 4);
        let got = vis.pos_embeds(&coords, 4, 4).unwrap();
        let idx: Vec<u32> = coords.iter().map(|&(r, c)| (r * 4 + c) as u32).collect();
        let want = vis.pos_embed.index_select(&Tensor::new(idx.as_slice(), &Device::Cpu).unwrap(), 0).unwrap();
        assert!(max_abs_diff(&to_vec(&got), &to_vec(&want)) < 1e-6);
        // Corners of an 8x6 grid hit the table corners exactly (align_corners).
        let coords = vis.merge_order(8, 6);
        let got = vis.pos_embeds(&coords, 8, 6).unwrap();
        let last = coords.iter().position(|&rc| rc == (7, 5)).unwrap();
        let corner = vis.pos_embed.get(15).unwrap();
        assert!(max_abs_diff(&to_vec(&got.get(last).unwrap()), &to_vec(&corner)) < 1e-6);
    }

    #[test]
    fn qwen4_vision_fixture_rejects_unsupported() {
        let dsp = TinyQwen4MmprojParams { deepstack_layer: Some(1), ..Default::default() };
        let (_d1, p1) = fixture(&dsp);
        let e = Qwen4Vision::from_mmproj(&p1, &Device::Cpu, DType::F32).err().unwrap().to_string();
        assert!(e.contains("deepstack"), "{e}");
        let other = TinyQwen4MmprojParams { projector_type: "qwen2vl_merger".into(), ..Default::default() };
        let (_d2, p2) = fixture(&other);
        let e = Qwen4Vision::from_mmproj(&p2, &Device::Cpu, DType::F32).err().unwrap().to_string();
        assert!(e.contains("qwen3vl_merger"), "{e}");
        let (_d3, p3) = fixture(&TinyQwen4MmprojParams::default());
        let vis = Qwen4Vision::from_mmproj(&p3, &Device::Cpu, DType::F32).unwrap();
        let x = Tensor::zeros((12, PATCH_DIM), DType::F32, &Device::Cpu).unwrap();
        assert!(vis.encode(&x, [1, 3, 4]).is_err(), "odd grid");
        assert!(vis.encode(&x, [2, 2, 3]).is_err(), "t > 1");
        assert!(vis.encode(&x, [1, 2, 4]).is_err(), "patch count mismatch");
    }

    /// Q8_0 weights (as in the Q8_0 mmproj variant) load and stay close to the F16 file.
    #[test]
    fn qwen4_vision_fixture_q8_0_weights() {
        let (_d1, pf) = fixture(&TinyQwen4MmprojParams::default());
        let q8 = TinyQwen4MmprojParams { weight_type: GgmlDType::Q8_0, ..Default::default() };
        let (_d2, pq) = fixture(&q8);
        let img = fixture_image();
        let a = to_vec(&Qwen4Vision::from_mmproj(&pf, &Device::Cpu, DType::F32).unwrap().encode_image(&img, MAX4).unwrap().0);
        let b = to_vec(&Qwen4Vision::from_mmproj(&pq, &Device::Cpu, DType::F32).unwrap().encode_image(&img, MAX4).unwrap().0);
        let peak = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = max_abs_diff(&a, &b);
        assert!(b.iter().all(|x| x.is_finite()));
        assert!(d < 0.05 * peak, "Q8_0 vs F16 fixture: max abs diff {d} (peak {peak})");
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_qwen4_vision_fixture_matches_cpu() {
        let Some(dev) = crate::serving::testing::metal_test_device() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let (_d, path) = fixture(&TinyQwen4MmprojParams::default());
        let img = fixture_image();
        let cpu = Qwen4Vision::from_mmproj(&path, &Device::Cpu, DType::F32).unwrap();
        let gpu = Qwen4Vision::from_mmproj(&path, &dev, DType::F32).unwrap();
        let (a, ga) = cpu.encode_image(&img, MAX4).unwrap();
        let (b, gb) = gpu.encode_image(&img, MAX4).unwrap();
        assert_eq!(ga, gb);
        assert!(b.device().is_metal());
        let (a, b) = (to_vec(&a), to_vec(&b));
        assert!(b.iter().all(|x| x.is_finite()));
        let d = max_abs_diff(&a, &b);
        eprintln!("metal vs cpu (tiny mmproj, f32): max abs diff {d:.3e} over {} values", a.len());
        assert!(d < 1e-3, "metal vs cpu max abs diff {d}");
    }

    /// `CRABINFER_TEST_MMPROJ`, else the default model dir's f16 mmproj;
    /// `None` (skip) when the default is absent.
    #[cfg(feature = "metal")]
    fn real_mmproj_path() -> Option<std::path::PathBuf> {
        let path = match std::env::var("CRABINFER_TEST_MMPROJ") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let home = std::env::var("HOME").unwrap_or_default();
                std::path::PathBuf::from(home).join(
                    "Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/mmproj-Qwen4-35B-A3B-f16.gguf",
                )
            }
        };
        if !path.exists() {
            assert!(std::env::var("CRABINFER_TEST_MMPROJ").is_err(), "CRABINFER_TEST_MMPROJ={} does not exist", path.display());
            eprintln!("{} not found; skipping", path.display());
            return None;
        }
        Some(path)
    }

    /// Real mmproj at the 4 MP cap: a synthetic 4000x3000 image -> 1760x2336
    /// -> 4,015 tokens (16,060 patches). Records the encode time (F16) and
    /// checks the output is finite; exercises the chunked attention.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "real mmproj: CRABINFER_TEST_MMPROJ (mmproj-Qwen4-35B-A3B-f16.gguf), Metal, 4 MP"]
    fn real_qwen4_mmproj_encode_4mp() {
        use std::time::Instant;
        let Some(path) = real_mmproj_path() else { return };
        let dev = Device::new_metal(0).expect("Metal device");
        let vis = Qwen4Vision::from_mmproj(&path, &dev, DType::F16).unwrap();
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(4000, 3000, |x, y| {
            image::Rgb([(x / 16 % 256) as u8, (y / 12 % 256) as u8, ((x + y) / 32 % 256) as u8])
        }));
        let t0 = Instant::now();
        let (patches, grid) = preprocess(&img, MAX4, &dev).unwrap();
        let t_pre = t0.elapsed();
        let e = vis.encode(&patches, grid).unwrap();
        let v = to_vec(&e);
        let t_all = t0.elapsed();
        assert_eq!(grid, [1, 110, 146]);
        assert_eq!(e.dims(), &[4015, 2048]);
        assert!(v.iter().all(|x| x.is_finite()));
        eprintln!(
            "real_qwen4_mmproj_encode_4mp F16: 4000x3000 -> 1760x2336, 4015 tokens; preprocess {:.0}ms, total {:.2}s",
            t_pre.as_secs_f64() * 1e3,
            t_all.as_secs_f64()
        );
    }

    /// Real mmproj (`CRABINFER_TEST_MMPROJ`, default the model dir's f16
    /// file) on Metal: shapes.png -> [192, 2048], finite. Prints load/encode
    /// times and embedding statistics; also encodes in F16 and reports the
    /// F16-vs-F32 gap.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "real mmproj: CRABINFER_TEST_MMPROJ (mmproj-Qwen4-35B-A3B-f16.gguf), Metal"]
    fn real_qwen4_mmproj_encode() {
        use std::time::Instant;
        let Some(path) = real_mmproj_path() else { return };
        let dev = Device::new_metal(0).expect("Metal device");
        let img = shapes_png();
        let mut f32_out = None;
        for dtype in [DType::F32, DType::F16] {
            let t0 = Instant::now();
            let vis = Qwen4Vision::from_mmproj(&path, &dev, dtype).unwrap();
            dev.synchronize().unwrap();
            let load = t0.elapsed();
            let cfg = vis.config().clone();
            assert_eq!(
                (cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.intermediate_size, cfg.out_hidden_size, cfg.num_position_embeddings),
                (27, 1152, 16, 4304, 2048, 2304)
            );
            let mut times = Vec::new();
            let mut emb = None;
            for _ in 0..3 {
                let t1 = Instant::now();
                let (e, grid) = vis.encode_image(&img, MAX4).unwrap();
                let v = to_vec(&e); // includes the device sync + readback
                times.push(t1.elapsed());
                assert_eq!(grid, [1, 24, 32]);
                assert_eq!(e.dims(), &[192, 2048]);
                emb = Some(v);
            }
            let v = emb.unwrap();
            assert!(v.iter().all(|x| x.is_finite()), "non-finite embedding ({dtype:?})");
            let n = v.len() as f64;
            let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
            let std = (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
            let (mn, mx) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            let norms: Vec<f64> =
                v.chunks(2048).map(|r| r.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt()).collect();
            let nmean = norms.iter().sum::<f64>() / norms.len() as f64;
            let (nmin, nmax) = norms.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            eprintln!(
                "real_qwen4_mmproj_encode {dtype:?}: load {:.2}s; encode (preprocess + ViT + readback) {:?}; \
                 shape [192, 2048]; mean {mean:.4} std {std:.4} min {mn:.3} max {mx:.3}; \
                 row L2 norm mean {nmean:.2} min {nmin:.2} max {nmax:.2}; token0[0..4] {:?}",
                load.as_secs_f64(),
                times.iter().map(|t| format!("{:.0}ms", t.as_secs_f64() * 1e3)).collect::<Vec<_>>(),
                &v[0..4]
            );
            match &f32_out {
                None => f32_out = Some(v),
                Some(r) => {
                    let d = max_abs_diff(r, &v);
                    let peak = r.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let cos = {
                        let dot: f64 = r.iter().zip(&v).map(|(a, b)| *a as f64 * *b as f64).sum();
                        let na: f64 = r.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
                        let nb: f64 = v.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
                        dot / (na * nb)
                    };
                    eprintln!("real_qwen4_mmproj_encode F16 vs F32: max abs diff {d:.4} (peak {peak:.3}), cosine {cos:.6}");
                }
            }
        }
    }
}

/// 23-13: data URL / file decoding, `prepare_image` and pad expansion (CPU).
#[cfg(test)]
mod decode_tests {
    use super::*;

    const SHAPES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/validation/assets/qwen4/shapes.png");

    fn b64(bytes: &[u8]) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    fn msg(r: Result<image::DynamicImage>) -> String {
        r.map(|_| ()).unwrap_err().to_string()
    }

    #[test]
    fn qwen4_vision_decode_shapes_png_round_trip() {
        let bytes = std::fs::read(SHAPES).unwrap();
        let url = format!("data:image/png;base64,{}", b64(&bytes));
        let a = decode_data_url(&url).unwrap();
        let b = load_image_file(std::path::Path::new(SHAPES)).unwrap();
        assert_eq!((a.width(), a.height()), (512, 384));
        assert_eq!(a.to_rgb8().as_raw(), b.to_rgb8().as_raw());
        // Media type case, extra parameters and line-wrapped base64 are accepted.
        let wrapped: String = b64(&bytes).as_bytes().chunks(76).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\n");
        let c = decode_data_url(&format!("data:IMAGE/PNG;name=s.png;base64,{wrapped}")).unwrap();
        assert_eq!(c.to_rgb8().as_raw(), b.to_rgb8().as_raw());
        // prepare_image = preprocess, without a device.
        let p = prepare_image(&a, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
        assert_eq!((p.grid_thw, p.n_tokens, p.source_size, p.resized_size), ([1, 24, 32], 192, (512, 384), (512, 384)));
        let (t, g) = preprocess(&a, DEFAULT_MAX_IMAGE_PIXELS, &Device::Cpu).unwrap();
        assert_eq!(g, p.grid_thw);
        assert_eq!(t.flatten_all().unwrap().to_vec1::<f32>().unwrap(), p.patches);
        // jpeg and webp decode through the same path.
        for fmt in [image::ImageFormat::Jpeg, image::ImageFormat::WebP] {
            let mut buf = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(b.to_rgb8()).write_to(&mut buf, fmt).unwrap();
            let mime = if fmt == image::ImageFormat::Jpeg { "jpeg" } else { "webp" };
            let d = decode_data_url(&format!("data:image/{mime};base64,{}", b64(buf.get_ref()))).unwrap();
            assert_eq!((d.width(), d.height()), (512, 384), "{mime}");
        }
    }

    #[test]
    fn qwen4_vision_decode_not_a_data_url() {
        for u in ["https://example.com/a.png", "http://x/y.jpg", "file:///etc/passwd", "iVBORw0KGgo="] {
            assert!(msg(decode_data_url(u)).contains("not a data URL"), "{u}");
        }
        assert!(msg(decode_data_url("data:image/png;base64")).contains("malformed data URL"));
    }

    #[test]
    fn qwen4_vision_decode_unsupported_media_type() {
        for m in ["image/gif", "text/plain", "application/octet-stream", ""] {
            let e = msg(decode_data_url(&format!("data:{m};base64,AAAA")));
            assert!(e.contains("unsupported image media type"), "{m}: {e}");
        }
        let e = msg(decode_data_url("data:image/png,rawbytes"));
        assert!(e.contains("not base64-encoded"), "{e}");
    }

    #[test]
    fn qwen4_vision_decode_bad_base64() {
        let e = msg(decode_data_url("data:image/png;base64,@@@not*base64!!"));
        assert!(e.contains("bad base64"), "{e}");
    }

    #[test]
    fn qwen4_vision_decode_undecodable_image() {
        let e = msg(decode_data_url(&format!("data:image/png;base64,{}", b64(b"this is not a png at all"))));
        assert!(e.contains("undecodable image/png image"), "{e}");
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("x.png");
        std::fs::write(&p, b"junk").unwrap();
        assert!(msg(load_image_file(&p)).contains("undecodable image"));
        assert!(msg(load_image_file(&d.path().join("missing.png"))).contains("cannot read image"));
    }

    #[test]
    fn qwen4_vision_decode_expand_pads() {
        const PAD: u32 = 9;
        let im = |n: usize| PreparedImage {
            patches: vec![0.0; n * 4 * PATCH_DIM],
            grid_thw: [1, 2 * n, 2],
            n_tokens: n,
            source_size: (1, 1),
            resized_size: (1, 1),
        };
        let (ids, mm) = expand_image_pads(&[1, 2, PAD, 3, 4, PAD, 5], PAD, vec![im(3), im(2)]).unwrap();
        assert_eq!(ids, vec![1, 2, PAD, PAD, PAD, 3, 4, PAD, PAD, 5]);
        let spans: Vec<_> = mm.images.iter().map(|i| i.span()).collect();
        assert_eq!(spans, vec![2..5, 7..9]);
        let e = expand_image_pads(&[1, PAD, 2], PAD, vec![im(1), im(1)]).map(|_| ()).unwrap_err();
        assert!(e.contains("1 image placeholder(s) for 2 image(s)"), "{e}");
        assert!(expand_image_pads(&[1, 2], PAD, vec![]).is_err(), "no images: no multimodal input");
    }
}
