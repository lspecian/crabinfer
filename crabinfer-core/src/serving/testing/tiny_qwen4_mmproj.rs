//! Tiny synthetic Qwen4 mmproj GGUF (`general.architecture = clip`,
//! `clip.projector_type = qwen3vl_merger`), written with `gguf_file::write`
//! from a seeded [`Xorshift`].
//!
//! Keys and tensor names are those of the bartowski
//! `mmproj-Qwen4-35B-A3B-f16.gguf` (llama.cpp mtmd names: `v.patch_embd.weight`
//! + `.weight.1`, `v.position_embd.weight`, `v.blk.N.{ln1,ln2,attn_qkv,attn_out,
//! ffn_up,ffn_down}`, `v.post_ln`, `mm.0`, `mm.2`), at toy size
//! ([`TinyQwen4MmprojParams::default`]): 2 blocks, hidden 64, 4 heads
//! (head_dim 16), FFN 128, patch 16, merge 2, projection 256 (the tiny qwen4
//! text fixture's hidden), image_size 64 (a 4x4 learned position grid).
//! Weight matrices are F16 like the real file (or Q8_0 with
//! [`TinyQwen4MmprojParams::weight_type`]); norms, biases and the position
//! table are F32.

use std::path::{Path, PathBuf};

use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Result, Tensor};

use super::tiny_moe::Xorshift;

#[derive(Debug, Clone, PartialEq)]
pub struct TinyQwen4MmprojParams {
    pub blocks: usize,
    pub hidden: usize,
    pub heads: usize,
    pub ffn: usize,
    pub patch: usize,
    pub merge: usize,
    pub projection: usize,
    pub image_size: usize,
    pub eps: f32,
    /// Type of the 2-D weight matrices (F16 as in the real file, or Q8_0/F32).
    pub weight_type: GgmlDType,
    /// Mark this block as a deepstack layer (the loader must refuse it).
    pub deepstack_layer: Option<usize>,
    /// `clip.projector_type` (the loader must refuse anything but `qwen3vl_merger`).
    pub projector_type: String,
    pub seed: u64,
}

impl Default for TinyQwen4MmprojParams {
    fn default() -> Self {
        Self {
            blocks: 2,
            hidden: 64,
            heads: 4,
            ffn: 128,
            patch: 16,
            merge: 2,
            projection: 256,
            image_size: 64,
            eps: 1e-6,
            weight_type: GgmlDType::F16,
            deepstack_layer: None,
            projector_type: "qwen3vl_merger".into(),
            seed: 0x51_77E4_0A11,
        }
    }
}

struct Gen(Xorshift);

impl Gen {
    fn rand(&mut self, shape: &[usize], scale: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        Tensor::from_vec(self.0.vec(n, scale), shape, &Device::Cpu)
    }
    /// A `[out, in]` matrix, uniform in `+-1.5 / sqrt(in)` (keeps activations O(1)).
    fn mat(&mut self, out: usize, inp: usize) -> Result<Tensor> {
        self.rand(&[out, inp], 1.5 / (inp as f32).sqrt())
    }
    /// LayerNorm gamma `1 + 0.2 U(-1, 1)`.
    fn gamma(&mut self, n: usize) -> Result<Tensor> {
        let v: Vec<f32> = self.0.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect();
        Tensor::from_vec(v, n, &Device::Cpu)
    }
}

/// Every tensor in mmproj names (candle shapes, i.e. ggml `ne` reversed).
fn build(p: &TinyQwen4MmprojParams) -> Result<Vec<(String, QTensor)>> {
    let (h, ff, pp) = (p.hidden, p.ffn, p.patch);
    let merged = h * p.merge * p.merge;
    let side = p.image_size / pp;
    let mut g = Gen(Xorshift(p.seed));
    let mut out = Vec::new();
    let mut push = |name: String, t: Tensor, dt: GgmlDType| -> Result<()> {
        out.push((name, QTensor::quantize(&t, dt)?));
        Ok(())
    };
    let (w, f32t) = (p.weight_type, GgmlDType::F32);
    // Two temporal kernels [hidden, 3, p, p]; fan-in of the whole patch is 2 * 3 * p * p.
    let pscale = 1.5 / ((2 * 3 * pp * pp) as f32).sqrt();
    push("v.patch_embd.weight".into(), g.rand(&[h, 3, pp, pp], pscale)?, GgmlDType::F16)?;
    push("v.patch_embd.weight.1".into(), g.rand(&[h, 3, pp, pp], pscale)?, GgmlDType::F16)?;
    push("v.patch_embd.bias".into(), g.rand(&[h], 0.05)?, f32t)?;
    push("v.position_embd.weight".into(), g.rand(&[side * side, h], 0.5)?, f32t)?;
    for i in 0..p.blocks {
        let b = format!("v.blk.{i}");
        push(format!("{b}.ln1.weight"), g.gamma(h)?, f32t)?;
        push(format!("{b}.ln1.bias"), g.rand(&[h], 0.05)?, f32t)?;
        push(format!("{b}.attn_qkv.weight"), g.mat(3 * h, h)?, w)?;
        push(format!("{b}.attn_qkv.bias"), g.rand(&[3 * h], 0.05)?, f32t)?;
        push(format!("{b}.attn_out.weight"), g.mat(h, h)?, w)?;
        push(format!("{b}.attn_out.bias"), g.rand(&[h], 0.05)?, f32t)?;
        push(format!("{b}.ln2.weight"), g.gamma(h)?, f32t)?;
        push(format!("{b}.ln2.bias"), g.rand(&[h], 0.05)?, f32t)?;
        push(format!("{b}.ffn_up.weight"), g.mat(ff, h)?, w)?;
        push(format!("{b}.ffn_up.bias"), g.rand(&[ff], 0.05)?, f32t)?;
        push(format!("{b}.ffn_down.weight"), g.mat(h, ff)?, w)?;
        push(format!("{b}.ffn_down.bias"), g.rand(&[h], 0.05)?, f32t)?;
    }
    push("v.post_ln.weight".into(), g.gamma(h)?, f32t)?;
    push("v.post_ln.bias".into(), g.rand(&[h], 0.05)?, f32t)?;
    push("mm.0.weight".into(), g.mat(merged, merged)?, w)?;
    push("mm.0.bias".into(), g.rand(&[merged], 0.05)?, f32t)?;
    push("mm.2.weight".into(), g.mat(p.projection, merged)?, w)?;
    push("mm.2.bias".into(), g.rand(&[p.projection], 0.05)?, f32t)?;
    Ok(out)
}

fn metadata(p: &TinyQwen4MmprojParams) -> Vec<(String, gguf_file::Value)> {
    use gguf_file::Value as V;
    let u = |v: usize| V::U32(v as u32);
    let f32s = |v: [f32; 3]| V::Array(v.into_iter().map(V::F32).collect());
    let deepstack = V::Array((0..p.blocks).map(|i| V::Bool(p.deepstack_layer == Some(i))).collect());
    vec![
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.name".into(), V::String("tiny-qwen4-mmproj".into())),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        ("clip.vision.projection_dim".into(), u(p.projection)),
        ("clip.vision.image_size".into(), u(p.image_size)),
        ("clip.vision.patch_size".into(), u(p.patch)),
        ("clip.vision.embedding_length".into(), u(p.hidden)),
        ("clip.vision.feed_forward_length".into(), u(p.ffn)),
        ("clip.vision.block_count".into(), u(p.blocks)),
        ("clip.vision.attention.head_count".into(), u(p.heads)),
        ("clip.vision.image_mean".into(), f32s([0.5; 3])),
        ("clip.vision.image_std".into(), f32s([0.5; 3])),
        ("clip.projector_type".into(), V::String(p.projector_type.clone())),
        ("clip.use_gelu".into(), V::Bool(true)),
        ("clip.vision.spatial_merge_size".into(), u(p.merge)),
        ("clip.vision.attention.layer_norm_epsilon".into(), V::F32(p.eps)),
        ("clip.vision.is_deepstack_layers".into(), deepstack),
        ("general.quantization_version".into(), V::U32(2)),
    ]
}

/// Write `dir/mmproj.gguf` (deterministic bytes for the same params) and return its path.
pub fn write_tiny_qwen4_mmproj(dir: &Path, p: &TinyQwen4MmprojParams) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let tensors = build(p)?;
    let md = metadata(p);
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let t_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut buf = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &md_refs, &t_refs)?;
    let path = dir.join("mmproj.gguf");
    std::fs::write(&path, buf.into_inner())?;
    Ok(path)
}

/// `data:image/png;base64,...` of a synthetic `width x height` RGB image
/// (a deterministic gradient), for request tests in crates without the
/// `image` / `base64` dependencies (23-13).
pub fn synthetic_png_data_url(width: u32, height: u32) -> String {
    let img = image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([(x * 255 / width.max(1)) as u8, (y * 255 / height.max(1)) as u8, ((x ^ y) & 0xff) as u8])
    });
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img).write_to(&mut buf, image::ImageFormat::Png).expect("png encode");
    bytes_data_url("image/png", buf.get_ref())
}

/// `data:<media>;base64,...` of a file's bytes.
pub fn file_data_url(path: &Path, media: &str) -> std::io::Result<String> {
    Ok(bytes_data_url(media, &std::fs::read(path)?))
}

fn bytes_data_url(media: &str, bytes: &[u8]) -> String {
    use base64::Engine;
    format!("data:{media};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_vision_mmproj_fixture_deterministic_and_named() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let p = TinyQwen4MmprojParams::default();
        let pa = write_tiny_qwen4_mmproj(a.path(), &p).unwrap();
        let pb = write_tiny_qwen4_mmproj(b.path(), &p).unwrap();
        assert_eq!(std::fs::read(&pa).unwrap(), std::fs::read(&pb).unwrap());
        let mut f = std::fs::File::open(&pa).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        assert_eq!(ct.tensor_infos.len(), 10 + 12 * p.blocks);
        let qkv = &ct.tensor_infos["v.blk.0.attn_qkv.weight"];
        assert_eq!(qkv.shape.dims(), &[3 * p.hidden, p.hidden]);
        assert_eq!(qkv.ggml_dtype, GgmlDType::F16);
        assert_eq!(ct.tensor_infos["v.patch_embd.weight.1"].shape.dims(), &[p.hidden, 3, 16, 16]);
        assert_eq!(ct.metadata["clip.projector_type"].to_string().unwrap(), "qwen3vl_merger");
    }
}
