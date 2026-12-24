//! Tiny synthetic `qwen4exp` GGUF fixture (Qwen4-35B-A3B layout at toy size),
//! written with `gguf_file::write` from a seeded [`Xorshift`].
//!
//! Tensor names and GGUF dims are exactly those of the bartowski
//! `Qwen4-35B-A3B-Q4_K_M.gguf` (research "Tensor layout"; candle shapes are the
//! GGUF dims reversed, `[out, in]`), so llama.cpp b12977 loads the fixture and
//! its goldens (`golden/qwen4/fixture_{dense,qsa}.json`, written by
//! `scripts/qwen4-fixture-golden.sh`) are a full per-node reference.
//!
//! Layout ([`TinyQwen4Params::default`]):
//! - 4 layers, `full_attention_interval = 4`: blk.0-2 Gated DeltaNet, blk.3
//!   full attention (+ QSA indexer, `compress_ratios = 4`); PLE on blk.1;
//!   no MTP block (`nextn_predict_layers = 0`).
//! - hidden 256, 4 hyper-connection streams, HC low rank 32.
//! - attention 4 heads / 2 KV heads x 64, partial NeoX/M-RoPE over the first
//!   16 dims (`rope.dimension_sections = [3, 3, 2, 0]`), theta 1e7.
//! - GDN 4 K heads / 8 V heads x 32 (V heads tiled: v-head j uses k-head
//!   j mod 4), conv kernel 4.
//! - indexer 2 heads x 32, `top_k` 2048 (dense) or 8 ([`TinyQwen4Params::qsa`]:
//!   2 selected blocks, so a 48-token prompt runs the selection path).
//! - MoE 8 experts top-2, width 64, shared expert width 64.
//! - PLE n-gram 3, 4 heads per order, 32 dims per head (2 * 4 * 32 = hidden),
//!   8 small primes as head vocab sizes (928 table rows), the real model's
//!   three u64 layer multipliers.
//!
//! Variants ([`Qwen4FixtureVariant`]):
//! - `AllF32` (default): every tensor F32 except `per_layer_token_embd`, which
//!   is Q5_0 as in the real file. Q5_0 rows dequantize exactly on both sides
//!   (llama.cpp `get_rows` and the host [`crate::serving::models::qwen4_ple_table`]).
//! - `QuantMix`: the real file's type mix where block alignment allows it:
//!   Q8_0 projections/embeddings/shared experts, `ffn_gate_exps` Q4_K,
//!   `ffn_up_exps` Q6_K, BF16 indexer projections and `output_hc_{down,up}`,
//!   F16 `ple_conv1d`, Q5_0 table, F32 norms/router/GDN small tensors.
//!   **`ffn_down_exps` is Q8_0** (the real file has Q6_K): its input dim is the
//!   expert width 64, which is not a multiple of the K-quant block (256).
//!
//! Tokenizer: a byte-level vocab of the 256 GPT-2 byte tokens (id = byte
//! value) plus 8 specials (ids 256..263, see [`SPECIALS`]), no merges, so any
//! text tokenizes to its UTF-8 bytes in both llama.cpp (`gpt2`/`qwen2`) and HF
//! `tokenizers` (the `tokenizer.json` written next to the GGUF).

use std::path::{Path, PathBuf};

use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Result, Tensor};

use super::tiny_moe::{Xorshift, PEAKED_LM_HEAD, WEIGHT_SCALE};

/// Special tokens after the 256 byte tokens (ids 256..263), Qwen4 names.
pub const SPECIALS: [&str; 8] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
];
/// `<|endoftext|>`: padding token and the PLE n-gram reset token.
pub const ENDOFTEXT_ID: u32 = 256;
/// `<|im_end|>`: `tokenizer.ggml.eos_token_id`.
pub const IM_END_ID: u32 = 258;
/// `<|image_pad|>`: `qwen4exp.ple.image_token_id`.
pub const IMAGE_PAD_ID: u32 = 263;
/// 256 byte tokens + 8 specials.
pub const QWEN4_FIXTURE_VOCAB: usize = 256 + SPECIALS.len();

/// The real model's `qwen4exp.ple.layer_multipliers` (all above 2^40).
pub const REAL_PLE_MULTIPLIERS: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];

/// Which tensors are quantized (see module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4FixtureVariant {
    #[default]
    AllF32,
    QuantMix,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TinyQwen4Params {
    /// `block_count` (no MTP block is written).
    pub layers: usize,
    pub full_attention_interval: usize,
    /// 0-based PLE layer (`qwen4exp.ple.layers = [ple_layer]`); must be a GDN layer.
    pub ple_layer: usize,
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_sections: [i32; 4],
    pub rope_theta: f32,
    /// `ssm.group_count`.
    pub gdn_k_heads: usize,
    /// `ssm.time_step_rank`.
    pub gdn_v_heads: usize,
    /// `ssm.state_size` (K and V head dim).
    pub gdn_head_dim: usize,
    pub conv_kernel: usize,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    /// `attention.compress_ratios` on attention layers (0 on GDN layers).
    pub compress_ratio: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    pub shared_ff: usize,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    /// `embedding_length_per_layer_input` (PLE head dim).
    pub ple_dim: usize,
    pub ple_conv_kernel: usize,
    /// `(ngram - 1) * heads_per_ngram` entries.
    pub ple_vocab_sizes: Vec<u64>,
    pub ple_multipliers: [u64; 3],
    pub context_length: usize,
    pub eps: f32,
    pub seed: u64,
    pub variant: Qwen4FixtureVariant,
}

impl Default for TinyQwen4Params {
    fn default() -> Self {
        Self {
            layers: 4,
            full_attention_interval: 4,
            ple_layer: 1,
            hidden: 256,
            hc_count: 4,
            hc_low_rank: 32,
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            rope_dim: 16,
            rope_sections: [3, 3, 2, 0],
            rope_theta: 1e7,
            gdn_k_heads: 4,
            gdn_v_heads: 8,
            gdn_head_dim: 32,
            conv_kernel: 4,
            indexer_heads: 2,
            indexer_head_dim: 32,
            indexer_top_k: 2048,
            compress_ratio: 4,
            experts: 8,
            top_k: 2,
            expert_ff: 64,
            shared_ff: 64,
            ple_ngram: 3,
            ple_heads_per_ngram: 4,
            ple_dim: 32,
            ple_conv_kernel: 4,
            ple_vocab_sizes: vec![101, 103, 107, 109, 113, 127, 131, 137],
            ple_multipliers: REAL_PLE_MULTIPLIERS,
            context_length: 4096,
            eps: 1e-6,
            seed: 0x0E4_0001,
            variant: Qwen4FixtureVariant::AllF32,
        }
    }
}

impl TinyQwen4Params {
    /// Dense F32 (the default).
    pub fn dense_f32() -> Self {
        Self::default()
    }
    /// Small QSA budget (`indexer.top_k = 8` = 2 blocks of 4), F32.
    pub fn qsa() -> Self {
        Self { indexer_top_k: 8, ..Self::default() }
    }
    /// Dense, real-model type mix.
    pub fn dense_quant() -> Self {
        Self { variant: Qwen4FixtureVariant::QuantMix, ..Self::default() }
    }

    pub fn n_ple_heads(&self) -> usize {
        (self.ple_ngram - 1) * self.ple_heads_per_ngram
    }
    /// Cumulative `qwen4exp.ple.head_offsets`.
    pub fn ple_head_offsets(&self) -> Vec<u64> {
        let mut acc = 0u64;
        self.ple_vocab_sizes
            .iter()
            .map(|v| {
                let o = acc;
                acc += v;
                o
            })
            .collect()
    }
    /// Rows of `per_layer_token_embd` (sum of the head vocab sizes, unpadded).
    pub fn ple_rows(&self) -> usize {
        self.ple_vocab_sizes.iter().sum::<u64>() as usize
    }
    /// `attention.recurrent_layers`: GDN everywhere except every
    /// `full_attention_interval`-th layer (llama.cpp's default rule).
    pub fn is_recurrent(&self, il: usize) -> bool {
        (il + 1) % self.full_attention_interval != 0
    }
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden
    }
    fn gdn_key_dim(&self) -> usize {
        self.gdn_k_heads * self.gdn_head_dim
    }
    fn gdn_value_dim(&self) -> usize {
        self.gdn_v_heads * self.gdn_head_dim
    }

    fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(candle_core::Error::Msg(format!("TinyQwen4Params: {m}: {self:?}")));
        if 2 * self.ple_heads_per_ngram * self.ple_dim != self.hidden || self.ple_ngram != 3 {
            return bad("PLE needs ngram 3 and 2 * heads_per_ngram * ple_dim == hidden");
        }
        if self.ple_vocab_sizes.len() != self.n_ple_heads() {
            return bad("ple_vocab_sizes must have (ngram - 1) * heads_per_ngram entries");
        }
        if self.ple_layer >= self.layers || !self.is_recurrent(self.ple_layer) {
            return bad("the PLE layer must be a GDN layer");
        }
        if self.heads % self.kv_heads != 0 || self.gdn_v_heads % self.gdn_k_heads != 0 || self.top_k > self.experts {
            return bad("head ratios / top_k");
        }
        if self.rope_sections.iter().sum::<i32>() as usize * 2 != self.rope_dim || self.rope_dim > self.indexer_head_dim {
            return bad("rope sections must sum to rope_dim / 2 (and rope_dim <= indexer head dim)");
        }
        if self.indexer_top_k % self.compress_ratio != 0 || self.compress_ratio < 2 {
            return bad("indexer top_k must be a multiple of compress_ratio >= 2");
        }
        if self.hidden % 256 != 0 || self.expert_ff % 32 != 0 || self.ple_dim % 32 != 0 || self.hc_low_rank % 32 != 0 {
            return bad("block alignment (hidden % 256, expert_ff/ple_dim/hc_low_rank % 32)");
        }
        Ok(())
    }
}

/// What was written.
#[derive(Debug, Clone)]
pub struct TinyQwen4GgufSpec {
    pub gguf_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub params: TinyQwen4Params,
    pub vocab_size: usize,
}

type Named = Vec<(String, QTensor)>;

struct Gen {
    rng: Xorshift,
}

impl Gen {
    fn rand(&mut self, shape: &[usize], scale: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        Tensor::from_vec(self.rng.vec(n, scale), shape, &Device::Cpu)
    }
    /// `1 + jit * U(-1, 1)`: an RMSNorm gamma already folded to `1 + w`.
    fn norm(&mut self, n: usize, jit: f32) -> Result<Tensor> {
        let v: Vec<f32> = self.rng.vec(n, jit).into_iter().map(|x| 1.0 + x).collect();
        Tensor::from_vec(v, n, &Device::Cpu)
    }
    /// `-exp(U(lo, hi))`: `ssm_a` as stored (`-exp(A_log)`).
    fn neg_exp(&mut self, n: usize, lo: f32, hi: f32) -> Result<Tensor> {
        let v: Vec<f32> =
            self.rng.vec(n, 1.0).into_iter().map(|u| -((lo + (u + 1.0) * 0.5 * (hi - lo)).exp())).collect();
        Tensor::from_vec(v, n, &Device::Cpu)
    }
}

/// Every tensor of the fixture in GGUF names (candle shapes `[out, in]`).
fn build(p: &TinyQwen4Params) -> Result<Named> {
    use GgmlDType as T;
    p.validate()?;
    let quant = p.variant == Qwen4FixtureVariant::QuantMix;
    let pick = |real: T| if quant { real } else { T::F32 };
    let (h, s, jit) = (p.hidden, WEIGHT_SCALE, 0.2);
    let (hc, lr, hcd) = (p.hc_count, p.hc_low_rank, p.hc_dim());
    let v = QWEN4_FIXTURE_VOCAB;
    let mut g = Gen { rng: Xorshift(p.seed) };
    let mut out: Named = Vec::new();
    let mut push = |name: String, t: Tensor, dt: T| -> Result<()> {
        out.push((name, QTensor::quantize(&t, dt)?));
        Ok(())
    };

    push("token_embd.weight".into(), g.rand(&[v, h], s * 10.0)?, pick(T::Q8_0))?;
    push("output.weight".into(), (g.rand(&[v, h], s)? * PEAKED_LM_HEAD as f64)?, pick(T::Q8_0))?;
    push("output_hc_norm.weight".into(), g.norm(hcd, jit)?, T::F32)?;
    push("output_hc_down.weight".into(), g.rand(&[lr, hcd], s)?, pick(T::BF16))?;
    push("output_hc_up.weight".into(), g.rand(&[hcd, lr], s * 4.0)?, pick(T::BF16))?;
    // GGUF [ple_dim, rows]; Q5_0 in both variants (dequantized on the host).
    push("per_layer_token_embd.weight".into(), g.rand(&[p.ple_rows(), p.ple_dim], 1.0)?, T::Q5_0)?;

    let (kd, vd) = (p.gdn_key_dim(), p.gdn_value_dim());
    let conv_dim = 2 * kd + vd;
    for il in 0..p.layers {
        let b = format!("blk.{il}");
        for m in ["attn", "ffn"] {
            push(format!("{b}.hc_{m}_norm.weight"), g.norm(hcd, jit)?, T::F32)?;
            // fused [down(lr) | inject(hc)] rows
            push(format!("{b}.hc_{m}_down_inject.weight"), g.rand(&[lr + hc, hcd], s)?, pick(T::Q8_0))?;
            push(format!("{b}.hc_{m}_up.weight"), g.rand(&[hcd, lr], s * 4.0)?, pick(T::Q8_0))?;
        }
        if p.is_recurrent(il) {
            // fused [qkv(2*kd + vd) | z(vd)] rows
            push(format!("{b}.attn_qkv_gate.weight"), g.rand(&[conv_dim + vd, h], s)?, pick(T::Q8_0))?;
            // fused [beta(v_heads) | alpha(v_heads)] rows
            push(format!("{b}.ssm_beta_alpha.weight"), g.rand(&[2 * p.gdn_v_heads, h], s * 4.0)?, T::F32)?;
            push(format!("{b}.ssm_conv1d.weight"), g.rand(&[conv_dim, p.conv_kernel], 0.5)?, T::F32)?;
            push(format!("{b}.ssm_a"), g.neg_exp(p.gdn_v_heads, -3.0, 1.0)?, T::F32)?;
            push(format!("{b}.ssm_dt.bias"), g.rand(&[p.gdn_v_heads], 1.0)?, T::F32)?;
            // plain gamma (not 1+w folded in the real file either), still near 1
            push(format!("{b}.ssm_norm.weight"), g.norm(p.gdn_head_dim, jit)?, T::F32)?;
            push(format!("{b}.ssm_out.weight"), g.rand(&[h, vd], s)?, pick(T::Q8_0))?;
        } else {
            let (nh, nkv, hd) = (p.heads, p.kv_heads, p.head_dim);
            // per head interleaved [q(hd) | gate(hd)]
            push(format!("{b}.attn_q.weight"), g.rand(&[2 * nh * hd, h], s)?, pick(T::Q8_0))?;
            push(format!("{b}.attn_k.weight"), g.rand(&[nkv * hd, h], s)?, pick(T::Q8_0))?;
            push(format!("{b}.attn_v.weight"), g.rand(&[nkv * hd, h], s)?, pick(T::Q8_0))?;
            push(format!("{b}.attn_q_norm.weight"), g.norm(hd, 0.3)?, T::F32)?;
            push(format!("{b}.attn_k_norm.weight"), g.norm(hd, 0.3)?, T::F32)?;
            push(format!("{b}.attn_output.weight"), g.rand(&[h, nh * hd], s)?, pick(T::Q8_0))?;
            let id = p.indexer_head_dim;
            push(format!("{b}.indexer.q_proj.weight"), g.rand(&[p.indexer_heads * id, h], s * 4.0)?, pick(T::BF16))?;
            push(format!("{b}.indexer.k_proj.weight"), g.rand(&[id, h], s * 4.0)?, pick(T::BF16))?;
            push(format!("{b}.indexer.q_norm.weight"), g.norm(id, 0.3)?, T::F32)?;
            push(format!("{b}.indexer.k_norm.weight"), g.norm(id, 0.3)?, T::F32)?;
        }
        if il == p.ple_layer {
            push(format!("{b}.ple_key.weight"), g.rand(&[hcd, h], s * 4.0)?, pick(T::Q8_0))?;
            push(format!("{b}.ple_value.weight"), g.rand(&[h, h], s * 4.0)?, pick(T::Q8_0))?;
            push(format!("{b}.ple_norm_key.weight"), g.norm(hcd, jit)?, T::F32)?;
            push(format!("{b}.ple_norm_query.weight"), g.norm(hcd, jit)?, T::F32)?;
            push(format!("{b}.ple_norm_conv.weight"), g.norm(hcd, jit)?, T::F32)?;
            push(format!("{b}.ple_conv1d.weight"), g.rand(&[hcd, p.ple_conv_kernel], 0.5)?, pick(T::F16))?;
        }
        let (e, ff, sff) = (p.experts, p.expert_ff, p.shared_ff);
        push(format!("{b}.ffn_gate_inp.weight"), g.rand(&[e, h], s * 4.0)?, T::F32)?;
        push(format!("{b}.ffn_gate_exps.weight"), g.rand(&[e, ff, h], s)?, pick(T::Q4K))?;
        push(format!("{b}.ffn_up_exps.weight"), g.rand(&[e, ff, h], s)?, pick(T::Q6K))?;
        // input dim = expert width (64): K-quants need 256, so Q8_0 (module docs)
        push(format!("{b}.ffn_down_exps.weight"), g.rand(&[e, h, ff], s)?, pick(T::Q8_0))?;
        push(format!("{b}.ffn_gate_inp_shexp.weight"), g.rand(&[h], s * 4.0)?, T::F32)?;
        push(format!("{b}.ffn_gate_shexp.weight"), g.rand(&[sff, h], s)?, pick(T::Q8_0))?;
        push(format!("{b}.ffn_up_shexp.weight"), g.rand(&[sff, h], s)?, pick(T::Q8_0))?;
        push(format!("{b}.ffn_down_shexp.weight"), g.rand(&[h, sff], s)?, pick(T::Q8_0))?;
    }
    Ok(out)
}

/// GPT-2 `bytes_to_unicode`: the printable stand-in of every byte.
pub fn gpt2_byte_char(b: u8) -> char {
    let printable = |x: u32| (0x21..=0x7E).contains(&x) || (0xA1..=0xAC).contains(&x) || (0xAE..=0xFF).contains(&x);
    let x = b as u32;
    if printable(x) {
        return char::from_u32(x).unwrap();
    }
    // non-printable bytes map to 256 + their rank among non-printable bytes
    let n = (0..x).filter(|&y| !printable(y)).count() as u32;
    char::from_u32(256 + n).unwrap()
}

/// Token texts: byte tokens (id = byte value), then [`SPECIALS`].
fn vocab_tokens() -> Vec<String> {
    let mut v: Vec<String> = (0..=255u8).map(|b| gpt2_byte_char(b).to_string()).collect();
    v.extend(SPECIALS.iter().map(|s| s.to_string()));
    v
}

fn metadata(p: &TinyQwen4Params) -> Vec<(String, gguf_file::Value)> {
    use gguf_file::Value as V;
    let u = |v: usize| V::U32(v as u32);
    let i32s = |v: Vec<i32>| V::Array(v.into_iter().map(V::I32).collect());
    let u64s = |v: Vec<u64>| V::Array(v.into_iter().map(V::U64).collect());
    let a = "qwen4exp";
    let n = p.layers;
    let compress: Vec<i32> =
        (0..n).map(|il| if p.is_recurrent(il) { 0 } else { p.compress_ratio as i32 }).collect();
    let tokens = vocab_tokens();
    let token_type: Vec<i32> = (0..tokens.len()).map(|i| if i < 256 { 1 } else { 3 }).collect();
    vec![
        ("general.architecture".into(), V::String(a.into())),
        ("general.type".into(), V::String("model".into())),
        ("general.name".into(), V::String(format!("tiny-qwen4exp-{:?}-topk{}", p.variant, p.indexer_top_k))),
        (format!("{a}.block_count"), u(n)),
        (format!("{a}.context_length"), u(p.context_length)),
        (format!("{a}.embedding_length"), u(p.hidden)),
        (format!("{a}.attention.head_count"), u(p.heads)),
        (format!("{a}.attention.head_count_kv"), u(p.kv_heads)),
        (format!("{a}.rope.dimension_sections"), i32s(p.rope_sections.to_vec())),
        (format!("{a}.rope.freq_base"), V::F32(p.rope_theta)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), V::F32(p.eps)),
        (format!("{a}.expert_count"), u(p.experts)),
        (format!("{a}.expert_used_count"), u(p.top_k)),
        (format!("{a}.attention.key_length"), u(p.head_dim)),
        (format!("{a}.attention.value_length"), u(p.head_dim)),
        (format!("{a}.expert_feed_forward_length"), u(p.expert_ff)),
        (format!("{a}.expert_shared_feed_forward_length"), u(p.shared_ff)),
        (format!("{a}.nextn_predict_layers"), u(0)),
        (format!("{a}.ssm.conv_kernel"), u(p.conv_kernel)),
        (format!("{a}.ssm.state_size"), u(p.gdn_head_dim)),
        (format!("{a}.ssm.group_count"), u(p.gdn_k_heads)),
        (format!("{a}.ssm.time_step_rank"), u(p.gdn_v_heads)),
        (format!("{a}.ssm.inner_size"), u(p.gdn_value_dim())),
        (format!("{a}.attention.recurrent_layers"), V::Array((0..n).map(|il| V::Bool(p.is_recurrent(il))).collect())),
        (format!("{a}.full_attention_interval"), u(p.full_attention_interval)),
        (format!("{a}.rope.dimension_count"), u(p.rope_dim)),
        (format!("{a}.hyper_connection.count"), u(p.hc_count)),
        (format!("{a}.hyper_connection.low_rank"), u(p.hc_low_rank)),
        (format!("{a}.attention.indexer.head_count"), u(p.indexer_heads)),
        (format!("{a}.attention.indexer.key_length"), u(p.indexer_head_dim)),
        (format!("{a}.attention.indexer.top_k"), u(p.indexer_top_k)),
        (format!("{a}.attention.compress_ratios"), i32s(compress)),
        (format!("{a}.ple.layers"), i32s(vec![p.ple_layer as i32])),
        (format!("{a}.ple.ngram_size"), u(p.ple_ngram)),
        (format!("{a}.ple.heads_per_ngram"), u(p.ple_heads_per_ngram)),
        (format!("{a}.ple.conv_kernel"), u(p.ple_conv_kernel)),
        (format!("{a}.ple.eos_token_id"), V::U32(ENDOFTEXT_ID)),
        (format!("{a}.ple.image_token_id"), V::U32(IMAGE_PAD_ID)),
        (format!("{a}.embedding_length_per_layer_input"), u(p.ple_dim)),
        (format!("{a}.ple.layer_multipliers"), u64s(p.ple_multipliers.to_vec())),
        (format!("{a}.ple.head_offsets"), u64s(p.ple_head_offsets())),
        (format!("{a}.ple.head_vocab_sizes"), u64s(p.ple_vocab_sizes.clone())),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), V::Array(tokens.into_iter().map(V::String).collect())),
        ("tokenizer.ggml.token_type".into(), i32s(token_type)),
        // empty: written as a STRING array by `patch_empty_merges`
        ("tokenizer.ggml.merges".into(), V::Array(vec![])),
        ("tokenizer.ggml.eos_token_id".into(), V::U32(IM_END_ID)),
        ("tokenizer.ggml.padding_token_id".into(), V::U32(ENDOFTEXT_ID)),
        ("tokenizer.ggml.add_bos_token".into(), V::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), V::Bool(false)),
    ]
}

/// candle writes an empty array with element type U32; llama.cpp requires
/// `tokenizer.ggml.merges` to be a STRING array even when empty
/// (llama-vocab.cpp `gguf_get_arr_type(...) != GGUF_TYPE_STRING`). Rewrite the
/// element type in place (same length).
fn patch_empty_merges(bytes: &mut [u8]) -> Result<()> {
    let key = b"tokenizer.ggml.merges";
    let mut pat = (key.len() as u64).to_le_bytes().to_vec();
    pat.extend_from_slice(key);
    pat.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    pat.extend_from_slice(&4u32.to_le_bytes()); // element U32 (candle's empty-array choice)
    pat.extend_from_slice(&0u64.to_le_bytes()); // length 0
    let hits: Vec<usize> = bytes.windows(pat.len()).enumerate().filter(|(_, w)| *w == pat.as_slice()).map(|(i, _)| i).collect();
    if hits.len() != 1 {
        return Err(candle_core::Error::Msg(format!("tiny qwen4: {} empty-merges headers found", hits.len())));
    }
    let at = hits[0] + 8 + key.len() + 4;
    bytes[at..at + 4].copy_from_slice(&8u32.to_le_bytes()); // STRING
    Ok(())
}

/// HF `tokenizers` twin of the GGUF vocab: BPE without merges
/// (`ignore_merges`), ByteLevel pre-tokenizer and decoder.
pub fn qwen4_fixture_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    for (i, t) in vocab_tokens().into_iter().enumerate() {
        vocab.insert(t, (i as u64).into());
    }
    let added: Vec<serde_json::Value> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({
                "id": 256 + i, "content": s, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
            "vocab": vocab, "merges": []
        }
    })
    .to_string()
}

/// Write `dir/model.gguf` and `dir/tokenizer.json`. Deterministic: the same
/// params always give the same bytes.
pub fn write_tiny_qwen4_gguf(dir: &Path, p: &TinyQwen4Params) -> Result<TinyQwen4GgufSpec> {
    std::fs::create_dir_all(dir)?;
    let tensors = build(p)?;
    let md = metadata(p);
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let t_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut buf = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &md_refs, &t_refs)?;
    let mut bytes = buf.into_inner();
    patch_empty_merges(&mut bytes)?;
    std::fs::write(dir.join("model.gguf"), &bytes)?;
    std::fs::write(dir.join("tokenizer.json"), qwen4_fixture_tokenizer_json())?;
    Ok(TinyQwen4GgufSpec {
        gguf_path: dir.join("model.gguf"),
        tokenizer_path: dir.join("tokenizer.json"),
        params: p.clone(),
        vocab_size: QWEN4_FIXTURE_VOCAB,
    })
}

/// The fixtures `scripts/qwen4-fixture-golden.sh` runs llama.cpp on, by dir name.
pub fn qwen4_fixtures() -> Vec<(&'static str, TinyQwen4Params)> {
    vec![
        ("dense_f32", TinyQwen4Params::dense_f32()),
        ("qsa_f32", TinyQwen4Params::qsa()),
        ("dense_quant", TinyQwen4Params::dense_quant()),
    ]
}

/// Golden file written by `scripts/qwen4-fixture-golden.sh` for one fixture.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen4FixtureGolden {
    pub fixture_sha256: String,
    #[serde(default)]
    pub llama_build: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    #[serde(default)]
    pub greedy_text: Option<String>,
    #[serde(default)]
    pub greedy_ids: Vec<u32>,
    #[serde(default)]
    pub nodes: Vec<serde_json::Value>,
    #[serde(default)]
    pub llama_refused: Option<String>,
}

/// `golden/qwen4/<file>` parsed (`fixture_dense.json` / `fixture_qsa.json`).
pub fn load_qwen4_fixture_golden(file: &str) -> Result<Qwen4FixtureGolden> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/serving/testing/golden/qwen4").join(file);
    let s = std::fs::read_to_string(&path).map_err(|e| candle_core::Error::Msg(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&s).map_err(|e| candle_core::Error::Msg(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes every fixture of [`qwen4_fixtures`] into
    /// `$CRABINFER_QWEN4_FIXTURE_OUT/<name>/` (run by
    /// `scripts/qwen4-fixture-golden.sh`).
    #[test]
    #[ignore]
    fn qwen4_dump_fixtures() {
        let out = std::env::var("CRABINFER_QWEN4_FIXTURE_OUT").expect("set CRABINFER_QWEN4_FIXTURE_OUT");
        for (name, p) in qwen4_fixtures() {
            let s = write_tiny_qwen4_gguf(&Path::new(&out).join(name), &p).unwrap();
            let sha = super::super::tiny_moe::sha256_file(&s.gguf_path).unwrap();
            println!("fixture {name} {} sha256={sha}", s.gguf_path.display());
        }
    }

    #[test]
    fn qwen4_fixture_writer_deterministic_and_tokenizer_bytes() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let p = TinyQwen4Params::qsa();
        let sa = write_tiny_qwen4_gguf(a.path(), &p).unwrap();
        let sb = write_tiny_qwen4_gguf(b.path(), &p).unwrap();
        assert_eq!(std::fs::read(&sa.gguf_path).unwrap(), std::fs::read(&sb.gguf_path).unwrap());
        let ct = gguf_file::Content::read(&mut std::fs::File::open(&sa.gguf_path).unwrap()).unwrap();
        match ct.metadata.get("tokenizer.ggml.merges") {
            Some(gguf_file::Value::Array(v)) => assert!(v.is_empty()),
            other => panic!("merges {other:?}"),
        }
        let tok = tokenizers::Tokenizer::from_file(&sa.tokenizer_path).unwrap();
        let text = "The lighthouse keeper, 42 años.";
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        let bytes: Vec<u32> = text.bytes().map(u32::from).collect();
        assert_eq!(ids, bytes);
        assert_eq!(tok.decode(&ids, false).unwrap(), text);
        assert_eq!(tok.token_to_id("<|endoftext|>"), Some(ENDOFTEXT_ID));
        assert_eq!(tok.token_to_id("<|im_end|>"), Some(IM_END_ID));
        assert_eq!(tok.token_to_id("<|image_pad|>"), Some(IMAGE_PAD_ID));
    }
}
