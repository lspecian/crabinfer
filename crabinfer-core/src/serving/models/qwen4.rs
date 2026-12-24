//! Qwen4-35B-A3B (`general.architecture = qwen4exp`): GGUF loader (text
//! weights) and the serving [`Qwen4Model`] (`ModelRunner`).
//!
//! [`Qwen4Config::from_gguf`] reads every `qwen4exp.*` key (research "GGUF
//! metadata"); [`Qwen4Weights::load`] loads the trunk `blk.0..n_layers-1`
//! (the MTP block `blk.{n_layers..}` and `nextn.*` are skipped), splits the
//! fused tensors, and opens the PLE table on the host ([`PleTable`]; the
//! `per_layer_token_embd` tensor is never read as a `QTensor`).
//! [`Qwen4Model`] (23-04) runs the layer loop of llama.cpp qwen4exp.cpp's
//! `graph` constructor with the layer math of `qwen4_layers`, the
//! per-sequence state of `qwen4_state` and the QSA dense path of `qwen4_qsa`.
//!
//! GGUF facts this loader relies on (llama.cpp `convert_hf_to_gguf` qwen4exp.py
//! and qwen4exp.cpp, b12977, copies in `~/.crabinfer/qwen4-ref/llamacpp/`):
//! - Every RMSNorm gamma except `ssm_norm` is already folded to `1 + w`
//!   (qwen4exp.py `modify_tensors`: "norm.weight ... data_torch + 1"); no `+1`
//!   is ever added here.
//! - `ssm_a` is stored as `-exp(A_log)` (qwen4exp.py: `A_log` -> `-torch.exp`).
//! - The GDN V heads are tiled (`_reorder_v_heads`): v-head j uses k-head
//!   `j mod group_count`.
//! - Fused tensors, split here along the output dim (rows; row slices of any
//!   GGML type are block-aligned because each row holds whole blocks):
//!   - `hc_{attn,ffn}_down_inject` = `[down (low_rank) | inject (hc_count)]`
//!     (qwen4exp.py merges `hc_*_down` and `hc_*_inject`; qwen4exp.cpp
//!     `build_hc_mix`: "the hc_down rows, then the hc_inject rows");
//!   - `attn_qkv_gate` = `[qkv (2 * key_dim + value_dim) | z (value_dim)]`
//!     (qwen4exp.cpp `create_merged(LLM_TENSOR_ATTN_QKV_GATE, ...)`);
//!   - `ssm_beta_alpha` = `[beta (v_heads) | alpha (v_heads)]`
//!     (qwen4exp.cpp `create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, ...)`).
//!   - `attn_q` stays fused: per head interleaved `[q (head_dim) | gate
//!     (head_dim)]`, split per head at forward time.
//! - IQ quant types (unsloth / ggml-org files) are not readable by candle:
//!   [`read_qwen4_gguf`] / [`check_tensor_types`] reject them by name.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek};
use std::sync::{Arc, Mutex};

use candle_core::quantized::{ggml_file::qtensor_from_ggml, gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor};

use super::attention::precompute_rope;
use super::moe::{ExecutorChoice, ExecutorKind, ExpertWeights, MoeBlock, MoeStats, MoeStepStats};
use super::qwen4_layers::{
    build_moe_block, final_mixer, gdn_forward, hc_combine, hc_mix, ple_forward, rec, GdnDims, NodeCapture, NodeStat,
    PleDims, Qwen4Attention,
};
use super::qwen4_ple_table::{PleHashConfig, PleTable, PLE_TABLE_TENSOR};
use super::qwen4_qsa::{IndexerLayerState, QsaConfig, RopePositions};
use super::qwen4_state::{state_slots_from_env, Qwen4StatePool, StateLayout};
use super::qwen4_vision::{n_image_tokens, Qwen4Vision, PATCH_DIM, SPATIAL_MERGE};
use super::{select_rows, ForwardContext, GraphCapture, ModelConfig, ModelRunner, MultimodalInput};
use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};

pub const ARCH: &str = "qwen4exp";

/// The GGML types CrabInfer reads for this model.
pub const SUPPORTED_TYPES: [GgmlDType; 10] = [
    GgmlDType::F32,
    GgmlDType::F16,
    GgmlDType::BF16,
    GgmlDType::Q4_0,
    GgmlDType::Q5_0,
    GgmlDType::Q8_0,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
    GgmlDType::Q8K,
];

fn fail(m: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("qwen4exp GGUF: {m}"))
}

/// The refusal for a tensor of an unsupported type (IQ quants and others).
pub fn unsupported_type_message(name: &str, ty: &str) -> String {
    format!(
        "tensor {name} has type {ty}; CrabInfer reads K-quants/Q8_0/Q5_0/Q4_0 only — use bartowski/Qwen4-35B-A3B-GGUF Q4_K_M"
    )
}

/// ggml type names by id (ggml.h `enum ggml_type`), for the refusal message.
fn ggml_type_name(id: u32) -> String {
    let n = match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        _ => return format!("ggml type {id}"),
    };
    n.to_string()
}

/// Reject any tensor whose type is outside [`SUPPORTED_TYPES`].
pub fn check_tensor_types(ct: &gguf_file::Content) -> Result<()> {
    let mut names: Vec<&String> = ct.tensor_infos.keys().collect();
    names.sort();
    for name in names {
        let dt = ct.tensor_infos[name].ggml_dtype;
        if !SUPPORTED_TYPES.contains(&dt) {
            return Err(fail(unsupported_type_message(name, &format!("{dt:?}"))));
        }
    }
    Ok(())
}

/// `gguf_file::Content::read` plus the type allowlist. candle cannot parse a
/// header that names an unknown ggml type (IQ quants); that error is mapped to
/// the same refusal, naming the first such tensor (found by a minimal header
/// scan).
pub fn read_qwen4_gguf<R: Read + Seek>(reader: &mut R) -> Result<gguf_file::Content> {
    let start = reader.stream_position()?;
    match gguf_file::Content::read(reader) {
        Ok(ct) => {
            check_tensor_types(&ct)?;
            Ok(ct)
        }
        Err(e) if e.to_string().contains("unknown dtype") => {
            reader.seek(std::io::SeekFrom::Start(start))?;
            match scan_tensor_types(reader) {
                Ok(list) => {
                    let bad = list.iter().find(|(_, id)| GgmlDType::from_u32_checked(*id).is_none());
                    match bad {
                        Some((name, id)) => Err(fail(unsupported_type_message(name, &ggml_type_name(*id)))),
                        None => Err(e),
                    }
                }
                Err(_) => Err(e),
            }
        }
        Err(e) => Err(e),
    }
}

/// Supported-by-candle check by ggml type id (mirror of candle's
/// `GgmlDType::from_u32`, which is crate-private).
trait FromU32Checked: Sized {
    fn from_u32_checked(id: u32) -> Option<Self>;
}
impl FromU32Checked for GgmlDType {
    fn from_u32_checked(id: u32) -> Option<Self> {
        Some(match id {
            0 => GgmlDType::F32,
            1 => GgmlDType::F16,
            2 => GgmlDType::Q4_0,
            3 => GgmlDType::Q4_1,
            6 => GgmlDType::Q5_0,
            7 => GgmlDType::Q5_1,
            8 => GgmlDType::Q8_0,
            9 => GgmlDType::Q8_1,
            10 => GgmlDType::Q2K,
            11 => GgmlDType::Q3K,
            12 => GgmlDType::Q4K,
            13 => GgmlDType::Q5K,
            14 => GgmlDType::Q6K,
            15 => GgmlDType::Q8K,
            30 => GgmlDType::BF16,
            _ => return None,
        })
    }
}

/// `(tensor name, ggml type id)` of every tensor in a GGUF v2/v3 header,
/// without interpreting the types. Only used to name the offending tensor.
fn scan_tensor_types<R: Read>(r: &mut R) -> Result<Vec<(String, u32)>> {
    fn u32_<R: Read>(r: &mut R) -> Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64_<R: Read>(r: &mut R) -> Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn skip<R: Read>(r: &mut R, n: u64) -> Result<()> {
        let got = std::io::copy(&mut r.take(n), &mut std::io::sink())?;
        if got != n {
            return Err(fail("truncated header"));
        }
        Ok(())
    }
    fn string<R: Read>(r: &mut R) -> Result<String> {
        let n = u64_(r)?;
        if n > 1 << 20 {
            return Err(fail("header string too long"));
        }
        let mut b = vec![0u8; n as usize];
        r.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn skip_value<R: Read>(r: &mut R, ty: u32, depth: u32) -> Result<()> {
        match ty {
            0 | 1 | 7 => skip(r, 1),
            2 | 3 => skip(r, 2),
            4..=6 => skip(r, 4),
            10..=12 => skip(r, 8),
            8 => {
                let n = u64_(r)?;
                skip(r, n)
            }
            9 if depth < 4 => {
                let et = u32_(r)?;
                let n = u64_(r)?;
                for _ in 0..n {
                    skip_value(r, et, depth + 1)?;
                }
                Ok(())
            }
            _ => Err(fail(format!("header value type {ty}"))),
        }
    }
    if u32_(r)? != 0x4655_4747 {
        return Err(fail("not a GGUF file"));
    }
    let version = u32_(r)?;
    if !(2..=3).contains(&version) {
        return Err(fail(format!("GGUF version {version}")));
    }
    let (n_tensors, n_kv) = (u64_(r)?, u64_(r)?);
    for _ in 0..n_kv {
        string(r)?;
        let ty = u32_(r)?;
        skip_value(r, ty, 0)?;
    }
    let mut out = Vec::new();
    for _ in 0..n_tensors {
        let name = string(r)?;
        let nd = u32_(r)?;
        if nd > 8 {
            return Err(fail("tensor rank"));
        }
        skip(r, 8 * nd as u64)?;
        let ty = u32_(r)?;
        u64_(r)?;
        out.push((name, ty));
    }
    Ok(out)
}

/// Token mixer of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    GatedDeltaNet,
    Attention,
}

/// `qwen4exp.ple.*` (+ `embedding_length_per_layer_input`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4PleConfig {
    /// 0-based trunk layer (`ple.layers = [layer]`).
    pub layer: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    /// The n-gram reset token (`<|endoftext|>`, not the chat stop token).
    pub eos_token_id: u32,
    /// Hashed at image positions (falls back to `eos_token_id` when absent, as llama.cpp).
    pub image_token_id: u32,
    /// Values per table row (`embedding_length_per_layer_input`).
    pub dim: usize,
    /// u64 exactly as stored (GGUF type 10; never through f32/f64).
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl Qwen4PleConfig {
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    pub fn hash(&self) -> PleHashConfig {
        PleHashConfig {
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            eos_token_id: self.eos_token_id,
            layer_multipliers: self.layer_multipliers.clone(),
            head_offsets: self.head_offsets.clone(),
            head_vocab_sizes: self.head_vocab_sizes.clone(),
        }
    }
}

/// Every `qwen4exp.*` key, plus derived layer maps.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    /// `block_count` (trunk + MTP).
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    /// Trunk layers loaded: `block_count - nextn_predict_layers`.
    pub n_layers: usize,
    pub hidden: usize,
    pub context_length: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// `attention.key_length` (head dim of q/k and of the gate).
    pub head_dim: usize,
    pub value_length: usize,
    /// `rope.dimension_count` (partial rotary dims of the head).
    pub rope_dim: usize,
    pub rope_sections: Vec<i64>,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    pub shared_expert_ff: usize,
    pub ssm_conv_kernel: usize,
    /// GDN K and V head dim.
    pub ssm_state_size: usize,
    /// GDN K heads.
    pub ssm_group_count: usize,
    /// GDN V heads.
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    /// `attention.recurrent_layers` (all `block_count` entries).
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    /// `attention.compress_ratios` (all `block_count` entries).
    pub compress_ratios: Vec<u32>,
    pub ple: Qwen4PleConfig,
    /// Per trunk layer.
    pub layer_kinds: Vec<Qwen4LayerKind>,
    /// Trunk attention layers, ascending.
    pub attn_layers: Vec<usize>,
    /// Per trunk layer: the paged-KV index of an attention layer (its rank
    /// among attention layers; `il / full_attention_interval` for the real
    /// layout), `None` for GDN layers.
    pub kv_index: Vec<Option<usize>>,
}

fn md_usize(v: &gguf_file::Value) -> Option<usize> {
    use gguf_file::Value as V;
    match *v {
        V::U8(x) => Some(x as usize),
        V::U16(x) => Some(x as usize),
        V::U32(x) => Some(x as usize),
        V::U64(x) => usize::try_from(x).ok(),
        V::I8(x) if x >= 0 => Some(x as usize),
        V::I16(x) if x >= 0 => Some(x as usize),
        V::I32(x) if x >= 0 => Some(x as usize),
        V::I64(x) if x >= 0 => usize::try_from(x).ok(),
        _ => None,
    }
}

fn md_i64(v: &gguf_file::Value) -> Option<i64> {
    use gguf_file::Value as V;
    match *v {
        V::I32(x) => Some(x as i64),
        V::I64(x) => Some(x),
        _ => md_usize(v).map(|x| x as i64),
    }
}

impl Qwen4Config {
    pub fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let md = &ct.metadata;
        let arch = md.get("general.architecture").and_then(|v| v.to_string().ok()).cloned().unwrap_or_default();
        if arch != ARCH {
            return Err(fail(format!("general.architecture is {arch:?}, expected \"{ARCH}\"")));
        }
        let key = |s: &str| format!("{ARCH}.{s}");
        let get = |s: &str| md.get(&key(s)).ok_or_else(|| fail(format!("missing key {}", key(s))));
        let get_ple = |s: &str| {
            md.get(&key(s)).ok_or_else(|| {
                fail(format!("missing key {}: the PLE n-gram metadata (qwen4exp.ple.*) is required", key(s)))
            })
        };
        let num = |v: &gguf_file::Value, s: &str| md_usize(v).ok_or_else(|| fail(format!("{}: not an unsigned integer: {v:?}", key(s))));
        let u = |s: &str| -> Result<usize> { num(get(s)?, s) };
        let u_ple = |s: &str| -> Result<usize> { num(get_ple(s)?, s) };
        let f = |s: &str| -> Result<f32> { get(s)?.to_f32().map_err(|e| fail(format!("{}: {e}", key(s)))) };
        let arr = |v: &gguf_file::Value, s: &str| -> Result<Vec<gguf_file::Value>> {
            v.to_vec().cloned().map_err(|e| fail(format!("{}: {e}", key(s))))
        };
        let usize_arr = |v: &gguf_file::Value, s: &str| -> Result<Vec<usize>> {
            arr(v, s)?.iter().map(|x| num(x, s)).collect()
        };
        // Exact u64: any other element type is an error (never via f32/f64).
        let u64_arr = |s: &str| -> Result<Vec<u64>> {
            arr(get_ple(s)?, s)?
                .iter()
                .map(|x| match x {
                    gguf_file::Value::U64(v) => Ok(*v),
                    other => Err(fail(format!("{}: element {other:?} is not a U64 (the hash constants must be exact)", key(s)))),
                })
                .collect()
        };

        let block_count = u("block_count")?;
        let nextn = md.get(&key("nextn_predict_layers")).map(|v| num(v, "nextn_predict_layers")).transpose()?.unwrap_or(0);
        if nextn >= block_count {
            return Err(fail(format!("nextn_predict_layers {nextn} >= block_count {block_count}")));
        }
        let n_layers = block_count - nextn;
        let hidden = u("embedding_length")?;
        let heads = u("attention.head_count")?;
        let kv_heads = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length")?;
        let value_length = u("attention.value_length")?;
        let rope_sections: Vec<i64> = arr(get("rope.dimension_sections")?, "rope.dimension_sections")?
            .iter()
            .map(|x| md_i64(x).ok_or_else(|| fail(format!("rope.dimension_sections: {x:?}"))))
            .collect::<Result<_>>()?;
        let full_attention_interval = u("full_attention_interval")?;
        if full_attention_interval == 0 {
            return Err(fail("full_attention_interval = 0"));
        }
        let recurrent_layers: Vec<bool> = match md.get(&key("attention.recurrent_layers")) {
            Some(v) => arr(v, "attention.recurrent_layers")?
                .iter()
                .map(|x| x.to_bool().map_err(|e| fail(format!("attention.recurrent_layers: {e}"))))
                .collect::<Result<_>>()?,
            // llama.cpp's fallback: every interval-th trunk layer is attention.
            None => (0..block_count).map(|i| i < n_layers && (i + 1) % full_attention_interval != 0).collect(),
        };
        if recurrent_layers.len() < n_layers {
            return Err(fail(format!("attention.recurrent_layers has {} entries for {n_layers} layers", recurrent_layers.len())));
        }
        let compress_ratios: Vec<u32> = match md.get(&key("attention.compress_ratios")) {
            Some(v) => usize_arr(v, "attention.compress_ratios")?.into_iter().map(|x| x as u32).collect(),
            None => vec![0; block_count],
        };

        let ple_layers = usize_arr(get_ple("ple.layers")?, "ple.layers")?;
        if ple_layers.len() != 1 {
            return Err(fail(format!("ple.layers lists {} layers; exactly one PLE layer is supported", ple_layers.len())));
        }
        let ple_eos = u_ple("ple.eos_token_id")? as u32;
        let ple = Qwen4PleConfig {
            layer: ple_layers[0],
            ngram_size: u_ple("ple.ngram_size")?,
            heads_per_ngram: u_ple("ple.heads_per_ngram")?,
            conv_kernel: u_ple("ple.conv_kernel")?,
            eos_token_id: ple_eos,
            image_token_id: md.get(&key("ple.image_token_id")).map(|v| num(v, "ple.image_token_id")).transpose()?.map(|x| x as u32).unwrap_or(ple_eos),
            dim: u_ple("embedding_length_per_layer_input")?,
            layer_multipliers: u64_arr("ple.layer_multipliers")?,
            head_offsets: u64_arr("ple.head_offsets")?,
            head_vocab_sizes: u64_arr("ple.head_vocab_sizes")?,
        };
        if ple.ngram_size != 3 {
            return Err(fail(format!("ple.ngram_size {} (only 3 is supported)", ple.ngram_size)));
        }
        let nph = ple.n_heads();
        if ple.layer_multipliers.len() < ple.ngram_size || ple.head_offsets.len() < nph || ple.head_vocab_sizes.len() < nph {
            return Err(fail(format!(
                "ple arrays too short: {} multipliers (need {}), {} offsets / {} vocab sizes (need {nph})",
                ple.layer_multipliers.len(),
                ple.ngram_size,
                ple.head_offsets.len(),
                ple.head_vocab_sizes.len()
            )));
        }
        if ple.head_vocab_sizes.contains(&0)
            || ple.head_offsets.iter().zip(&ple.head_vocab_sizes).any(|(o, v)| o + v > i32::MAX as u64)
        {
            return Err(fail("a PLE head range is empty or does not fit the int32 row index"));
        }
        if nph * ple.dim != hidden {
            return Err(fail(format!("PLE width {nph} heads x {} != embedding_length {hidden}", ple.dim)));
        }
        if ple.layer >= n_layers || !recurrent_layers[ple.layer] {
            return Err(fail(format!("PLE layer {} is not a trunk linear-attention layer", ple.layer)));
        }

        let layer_kinds: Vec<Qwen4LayerKind> = recurrent_layers[..n_layers]
            .iter()
            .map(|&r| if r { Qwen4LayerKind::GatedDeltaNet } else { Qwen4LayerKind::Attention })
            .collect();
        let attn_layers: Vec<usize> =
            (0..n_layers).filter(|&i| layer_kinds[i] == Qwen4LayerKind::Attention).collect();
        let mut kv_index = vec![None; n_layers];
        for (k, &il) in attn_layers.iter().enumerate() {
            kv_index[il] = Some(k);
        }

        let cfg = Self {
            block_count,
            nextn_predict_layers: nextn,
            n_layers,
            hidden,
            context_length: u("context_length")?,
            heads,
            kv_heads,
            head_dim,
            value_length,
            rope_dim: u("rope.dimension_count")?,
            rope_sections,
            rope_theta: f("rope.freq_base")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            experts: u("expert_count")?,
            top_k: u("expert_used_count")?,
            expert_ff: u("expert_feed_forward_length")?,
            shared_expert_ff: u("expert_shared_feed_forward_length")?,
            ssm_conv_kernel: u("ssm.conv_kernel")?,
            ssm_state_size: u("ssm.state_size")?,
            ssm_group_count: u("ssm.group_count")?,
            ssm_time_step_rank: u("ssm.time_step_rank")?,
            ssm_inner_size: u("ssm.inner_size")?,
            recurrent_layers,
            full_attention_interval,
            hc_count: u("hyper_connection.count")?,
            hc_low_rank: u("hyper_connection.low_rank")?,
            indexer_heads: u("attention.indexer.head_count")?,
            indexer_head_dim: u("attention.indexer.key_length")?,
            indexer_top_k: u("attention.indexer.top_k")?,
            compress_ratios,
            ple,
            layer_kinds,
            attn_layers,
            kv_index,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let c = self;
        if c.heads == 0 || c.kv_heads == 0 || !c.heads.is_multiple_of(c.kv_heads) {
            return Err(fail(format!("head_count {} / head_count_kv {} invalid", c.heads, c.kv_heads)));
        }
        if c.rope_dim > c.head_dim || !c.rope_dim.is_multiple_of(2) {
            return Err(fail(format!("rope.dimension_count {} vs key_length {}", c.rope_dim, c.head_dim)));
        }
        if c.hc_count <= 1 || c.hc_low_rank == 0 {
            return Err(fail(format!("hyper_connection.count {} / low_rank {}", c.hc_count, c.hc_low_rank)));
        }
        if c.ssm_group_count == 0 || !c.ssm_time_step_rank.is_multiple_of(c.ssm_group_count) {
            return Err(fail(format!("ssm.time_step_rank {} not a multiple of ssm.group_count {}", c.ssm_time_step_rank, c.ssm_group_count)));
        }
        if c.ssm_inner_size != c.ssm_state_size * c.ssm_time_step_rank {
            return Err(fail(format!(
                "ssm.inner_size {} != state_size {} x time_step_rank {}",
                c.ssm_inner_size, c.ssm_state_size, c.ssm_time_step_rank
            )));
        }
        if c.experts == 0 || c.top_k == 0 || c.top_k > c.experts {
            return Err(fail(format!("expert_count {} / expert_used_count {}", c.experts, c.top_k)));
        }
        if c.compress_ratios.len() < c.n_layers {
            return Err(fail("attention.compress_ratios shorter than the trunk"));
        }
        let pool: Vec<u32> = c.attn_layers.iter().map(|&il| c.compress_ratios[il]).filter(|&r| r != 0).collect();
        if pool.windows(2).any(|w| w[0] != w[1]) || pool.iter().any(|&r| r == 1 || !c.indexer_top_k.is_multiple_of(r as usize)) {
            return Err(fail(format!("QSA compress ratios {pool:?} must be one value > 1 dividing indexer.top_k {}", c.indexer_top_k)));
        }
        Ok(())
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden
    }
    /// GDN `key_dim` = K heads x head dim.
    pub fn gdn_key_dim(&self) -> usize {
        self.ssm_group_count * self.ssm_state_size
    }
    /// GDN `value_dim` = V heads x head dim.
    pub fn gdn_value_dim(&self) -> usize {
        self.ssm_time_step_rank * self.ssm_state_size
    }
    /// GDN conv channels (q | k | v).
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }
    /// The QSA pooled-key block size (`compress_ratios` on attention layers).
    pub fn qsa_block(&self) -> usize {
        self.attn_layers.iter().map(|&il| self.compress_ratios[il] as usize).find(|&r| r != 0).unwrap_or(0)
    }
}

/// A projection with its GGUF type and `[out, in]` dims.
pub struct Qwen4Linear {
    pub lin: MaybeQuantizedLinear,
    pub dtype: GgmlDType,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl Qwen4Linear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.lin.forward(x)
    }
}

/// One hyper-connection mixer (`hc_{attn,ffn}_*`), `down_inject` split.
pub struct Qwen4HcMix {
    /// Grouped RMSNorm gamma `[hc_count * hidden]` (already `1 + w`).
    pub norm: Tensor,
    /// `[low_rank, hc_dim]`.
    pub down: Qwen4Linear,
    /// `[hc_count, hc_dim]`.
    pub inject: Qwen4Linear,
    /// `[hc_dim, low_rank]`.
    pub up: Qwen4Linear,
}

/// The final mixer (`output_hc_*`, no inject), small BF16 -> F32.
pub struct Qwen4FinalMix {
    pub norm: Tensor,
    /// `[low_rank, hc_dim]` F32.
    pub down: Tensor,
    /// `[hc_dim, low_rank]` F32.
    pub up: Tensor,
}

/// Gated DeltaNet block (fused tensors split).
pub struct Qwen4Gdn {
    /// `[2 * key_dim + value_dim, hidden]` (q | k | v).
    pub qkv: Qwen4Linear,
    /// `[value_dim, hidden]` output gate.
    pub z: Qwen4Linear,
    /// `[v_heads, hidden]` F32.
    pub beta: Tensor,
    /// `[v_heads, hidden]` F32.
    pub alpha: Tensor,
    /// `[conv_dim, conv_kernel]` F32 depthwise causal conv.
    pub conv1d: Tensor,
    /// `[v_heads]`, stored as `-exp(A_log)`.
    pub a: Tensor,
    /// `[v_heads]`.
    pub dt_bias: Tensor,
    /// `[head_dim]` gated-RMSNorm gamma (plain, not `1 + w`).
    pub norm: Tensor,
    /// `[hidden, value_dim]`.
    pub out: Qwen4Linear,
}

/// QSA indexer (BF16 projections -> F32).
pub struct Qwen4Indexer {
    /// `[indexer_heads * indexer_head_dim, hidden]`.
    pub q_proj: Tensor,
    /// `[indexer_head_dim, hidden]`.
    pub k_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

/// Full-attention block.
pub struct Qwen4Attn {
    /// `[2 * heads * head_dim, hidden]`: per head interleaved `[q | gate]`.
    pub q_gate: Qwen4Linear,
    pub k: Qwen4Linear,
    pub v: Qwen4Linear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub o: Qwen4Linear,
    pub indexer: Qwen4Indexer,
}

pub enum Qwen4Mixer {
    Gdn(Qwen4Gdn),
    Attn(Qwen4Attn),
}

/// PLE block weights (the table itself is [`PleTable`]).
pub struct Qwen4Ple {
    /// `[hc_dim, hidden]`.
    pub key: Qwen4Linear,
    /// `[hidden, hidden]`.
    pub value: Qwen4Linear,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    /// `[hc_dim, conv_kernel]` F32 (F16 in the real file).
    pub conv1d: Tensor,
}

/// Routed + shared experts.
pub struct Qwen4Moe {
    /// `[experts, hidden]` F32 softmax router.
    pub router: Tensor,
    /// Stacked GGUF experts for the IndexedGguf / Grouped executors.
    pub experts: ExpertWeights,
    pub shexp_gate: Qwen4Linear,
    pub shexp_up: Qwen4Linear,
    pub shexp_down: Qwen4Linear,
    /// `[hidden]` sigmoid gate of the shared expert.
    pub shexp_gate_inp: Tensor,
}

pub struct Qwen4Layer {
    pub kind: Qwen4LayerKind,
    pub hc_attn: Qwen4HcMix,
    pub hc_ffn: Qwen4HcMix,
    pub mixer: Qwen4Mixer,
    pub ple: Option<Qwen4Ple>,
    pub moe: Qwen4Moe,
}

/// Text weights of the trunk.
pub struct Qwen4Weights {
    pub config: Qwen4Config,
    /// `[vocab, hidden]` as stored (Q8_0 in the real file: 2 GB as F32, so the
    /// row lookup strategy is the forward's choice).
    pub token_embd: Arc<QTensor>,
    pub vocab_size: usize,
    pub lm_head: Qwen4Linear,
    pub final_mix: Qwen4FinalMix,
    pub layers: Vec<Qwen4Layer>,
    pub ple_table: PleTable,
    /// GGUF type of every tensor read (by GGUF name).
    pub tensor_dtypes: BTreeMap<String, GgmlDType>,
}

struct Loader<'a, R> {
    ct: &'a gguf_file::Content,
    reader: &'a mut R,
    device: &'a Device,
    quantization: QuantizationMethod,
    dtypes: BTreeMap<String, GgmlDType>,
}

impl<R: Read + Seek> Loader<'_, R> {
    /// Read `name` on `dev` after checking its candle dims.
    fn raw(&mut self, name: &str, dims: &[usize], dev: &Device) -> Result<QTensor> {
        if name == PLE_TABLE_TENSOR {
            return Err(fail("per_layer_token_embd is read through PleTable only"));
        }
        let info = self.ct.tensor_infos.get(name).ok_or_else(|| fail(format!("missing tensor {name}")))?;
        if info.shape.dims() != dims {
            return Err(fail(format!("{name} is {:?} (candle [out, in] order), expected {dims:?}", info.shape.dims())));
        }
        self.dtypes.insert(name.to_string(), info.ggml_dtype);
        self.ct.tensor(self.reader, name, dev).map_err(|e| fail(format!("{name}: {e}")))
    }

    /// Small tensor dequantized to F32 on the device.
    fn f32(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        let dev = self.device.clone();
        self.raw(name, dims, &dev)?.dequantize(&dev)?.to_dtype(DType::F32)
    }

    fn linear_q(&self, q: QTensor) -> Result<Qwen4Linear> {
        let (out_dim, in_dim) = q.shape().dims2()?;
        let dtype = q.dtype();
        let lin = MaybeQuantizedLinear::from_qmatmul(QMatMul::from_qtensor(q)?, self.quantization, self.device)?;
        Ok(Qwen4Linear { lin, dtype, out_dim, in_dim })
    }

    fn linear(&mut self, name: &str, out: usize, inp: usize) -> Result<Qwen4Linear> {
        let dev = self.device.clone();
        let q = self.raw(name, &[out, inp], &dev)?;
        self.linear_q(q)
    }

    /// `[sum(parts), in]` tensor split along the output dim into `parts`
    /// (byte ranges of whole rows; any GGML type, since a row is whole blocks).
    fn split_rows(&mut self, name: &str, parts: &[usize], inp: usize) -> Result<Vec<QTensor>> {
        let total: usize = parts.iter().sum();
        let q = self.raw(name, &[total, inp], &Device::Cpu)?;
        let (bs, ts) = (q.dtype().block_size(), q.dtype().type_size());
        if !inp.is_multiple_of(bs) {
            return Err(fail(format!("{name}: row length {inp} not a multiple of the {:?} block {bs}", q.dtype())));
        }
        let row = inp / bs * ts;
        let data = q.data()?;
        if data.len() < total * row {
            return Err(fail(format!("{name}: {} bytes for {total} rows of {row}", data.len())));
        }
        let mut out = Vec::with_capacity(parts.len());
        let mut r0 = 0;
        for &n in parts {
            out.push(qtensor_from_ggml(q.dtype(), &data[r0 * row..(r0 + n) * row], vec![n, inp], self.device)?);
            r0 += n;
        }
        Ok(out)
    }

    fn hc_mix(&mut self, b: &str, m: &str, c: &Qwen4Config) -> Result<Qwen4HcMix> {
        let (hcd, lr, hc) = (c.hc_dim(), c.hc_low_rank, c.hc_count);
        let norm = self.f32(&format!("{b}.hc_{m}_norm.weight"), &[hcd])?;
        let mut di = self.split_rows(&format!("{b}.hc_{m}_down_inject.weight"), &[lr, hc], hcd)?.into_iter();
        let down = self.linear_q(di.next().unwrap())?;
        let inject = self.linear_q(di.next().unwrap())?;
        let up = self.linear(&format!("{b}.hc_{m}_up.weight"), hcd, lr)?;
        Ok(Qwen4HcMix { norm, down, inject, up })
    }
}

impl Qwen4Weights {
    /// Load the text trunk from `file` (the GGUF `ct` was read from; it is
    /// also memory-mapped for the PLE table).
    pub fn load(ct: &gguf_file::Content, file: &mut File, device: &Device, quantization: QuantizationMethod) -> Result<Self> {
        check_tensor_types(ct)?;
        let c = Qwen4Config::from_gguf(ct)?;
        let ple_table = PleTable::open(file, ct)?;
        if ple_table.dim() != c.ple.dim {
            return Err(fail(format!("{PLE_TABLE_TENSOR} rows have {} values, embedding_length_per_layer_input {}", ple_table.dim(), c.ple.dim)));
        }
        let need = c.ple.head_offsets.iter().zip(&c.ple.head_vocab_sizes).take(c.ple.n_heads()).map(|(o, v)| o + v).max().unwrap_or(0);
        if (ple_table.rows() as u64) < need {
            return Err(fail(format!("{PLE_TABLE_TENSOR} has {} rows, the head ranges need {need}", ple_table.rows())));
        }

        let mut l = Loader { ct, reader: file, device, quantization, dtypes: BTreeMap::new() };
        let h = c.hidden;
        let (hcd, lr) = (c.hc_dim(), c.hc_low_rank);

        let embd_info = ct.tensor_infos.get("token_embd.weight").ok_or_else(|| fail("missing tensor token_embd.weight"))?;
        let (vocab_size, eh) = embd_info.shape.dims2()?;
        if eh != h {
            return Err(fail(format!("token_embd is [{vocab_size}, {eh}], embedding_length {h}")));
        }
        let token_embd = Arc::new(l.raw("token_embd.weight", &[vocab_size, h], device)?);
        let lm_head = if ct.tensor_infos.contains_key("output.weight") {
            l.linear("output.weight", vocab_size, h)?
        } else {
            let tied = l.ct.tensor(l.reader, "token_embd.weight", device)?;
            l.linear_q(tied)?
        };
        let final_mix = Qwen4FinalMix {
            norm: l.f32("output_hc_norm.weight", &[hcd])?,
            down: l.f32("output_hc_down.weight", &[lr, hcd])?,
            up: l.f32("output_hc_up.weight", &[hcd, lr])?,
        };

        let (vd, conv_dim) = (c.gdn_value_dim(), c.gdn_conv_dim());
        let vh = c.ssm_time_step_rank;
        let mut layers = Vec::with_capacity(c.n_layers);
        // Trunk only: blk.{n_layers..} (MTP) and nextn.* are never read.
        for il in 0..c.n_layers {
            let b = format!("blk.{il}");
            let hc_attn = l.hc_mix(&b, "attn", &c)?;
            let hc_ffn = l.hc_mix(&b, "ffn", &c)?;
            let kind = c.layer_kinds[il];
            let mixer = match kind {
                Qwen4LayerKind::GatedDeltaNet => {
                    let mut qz = l.split_rows(&format!("{b}.attn_qkv_gate.weight"), &[conv_dim, vd], h)?.into_iter();
                    let qkv = l.linear_q(qz.next().unwrap())?;
                    let z = l.linear_q(qz.next().unwrap())?;
                    let ba = l.f32(&format!("{b}.ssm_beta_alpha.weight"), &[2 * vh, h])?;
                    let (beta, alpha) = (ba.narrow(0, 0, vh)?.contiguous()?, ba.narrow(0, vh, vh)?.contiguous()?);
                    Qwen4Mixer::Gdn(Qwen4Gdn {
                        qkv,
                        z,
                        beta,
                        alpha,
                        conv1d: l.f32(&format!("{b}.ssm_conv1d.weight"), &[conv_dim, c.ssm_conv_kernel])?,
                        a: l.f32(&format!("{b}.ssm_a"), &[vh])?,
                        dt_bias: l.f32(&format!("{b}.ssm_dt.bias"), &[vh])?,
                        norm: l.f32(&format!("{b}.ssm_norm.weight"), &[c.ssm_state_size])?,
                        out: l.linear(&format!("{b}.ssm_out.weight"), h, vd)?,
                    })
                }
                Qwen4LayerKind::Attention => {
                    let (nh, nkv, hd, vl) = (c.heads, c.kv_heads, c.head_dim, c.value_length);
                    let (ih, id) = (c.indexer_heads, c.indexer_head_dim);
                    Qwen4Mixer::Attn(Qwen4Attn {
                        q_gate: l.linear(&format!("{b}.attn_q.weight"), 2 * nh * hd, h)?,
                        k: l.linear(&format!("{b}.attn_k.weight"), nkv * hd, h)?,
                        v: l.linear(&format!("{b}.attn_v.weight"), nkv * vl, h)?,
                        q_norm: l.f32(&format!("{b}.attn_q_norm.weight"), &[hd])?,
                        k_norm: l.f32(&format!("{b}.attn_k_norm.weight"), &[hd])?,
                        o: l.linear(&format!("{b}.attn_output.weight"), h, nh * vl)?,
                        indexer: Qwen4Indexer {
                            q_proj: l.f32(&format!("{b}.indexer.q_proj.weight"), &[ih * id, h])?,
                            k_proj: l.f32(&format!("{b}.indexer.k_proj.weight"), &[id, h])?,
                            q_norm: l.f32(&format!("{b}.indexer.q_norm.weight"), &[id])?,
                            k_norm: l.f32(&format!("{b}.indexer.k_norm.weight"), &[id])?,
                        },
                    })
                }
            };
            let ple = if il == c.ple.layer {
                let conv_name = format!("{b}.ple_conv1d.weight");
                // [K, hc_dim] in GGUF; llama.cpp also accepts [K, 1, hc_dim]
                let conv_dims = ct.tensor_infos.get(&conv_name).map(|i| i.shape.dims().to_vec()).unwrap_or_default();
                let conv1d = if conv_dims.len() == 3 {
                    l.f32(&conv_name, &[hcd, 1, c.ple.conv_kernel])?.reshape((hcd, c.ple.conv_kernel))?
                } else {
                    l.f32(&conv_name, &[hcd, c.ple.conv_kernel])?
                };
                Some(Qwen4Ple {
                    key: l.linear(&format!("{b}.ple_key.weight"), hcd, h)?,
                    value: l.linear(&format!("{b}.ple_value.weight"), h, h)?,
                    norm_key: l.f32(&format!("{b}.ple_norm_key.weight"), &[hcd])?,
                    norm_query: l.f32(&format!("{b}.ple_norm_query.weight"), &[hcd])?,
                    norm_conv: l.f32(&format!("{b}.ple_norm_conv.weight"), &[hcd])?,
                    conv1d,
                })
            } else {
                None
            };
            let (e, ff, sff) = (c.experts, c.expert_ff, c.shared_expert_ff);
            let router = l.f32(&format!("{b}.ffn_gate_inp.weight"), &[e, h])?;
            let gate = Arc::new(l.raw(&format!("{b}.ffn_gate_exps.weight"), &[e, ff, h], device)?);
            let up = Arc::new(l.raw(&format!("{b}.ffn_up_exps.weight"), &[e, ff, h], device)?);
            let down = Arc::new(l.raw(&format!("{b}.ffn_down_exps.weight"), &[e, h, ff], device)?);
            let experts = ExpertWeights::gguf_stacked(gate, up, down).map_err(|er| fail(format!("{b}: {er}")))?;
            let moe = Qwen4Moe {
                router,
                experts,
                shexp_gate: l.linear(&format!("{b}.ffn_gate_shexp.weight"), sff, h)?,
                shexp_up: l.linear(&format!("{b}.ffn_up_shexp.weight"), sff, h)?,
                shexp_down: l.linear(&format!("{b}.ffn_down_shexp.weight"), h, sff)?,
                shexp_gate_inp: l.f32(&format!("{b}.ffn_gate_inp_shexp.weight"), &[h])?,
            };
            layers.push(Qwen4Layer { kind, hc_attn, hc_ffn, mixer, ple, moe });
        }
        let tensor_dtypes = l.dtypes;
        tracing::info!(
            "qwen4exp loaded: layers={} (gdn={} attn={}) hidden={h} experts={}x{} ple_table={:?} rows={} tensors={}",
            c.n_layers,
            c.n_layers - c.attn_layers.len(),
            c.attn_layers.len(),
            c.experts,
            c.top_k,
            ple_table.dtype(),
            ple_table.rows(),
            tensor_dtypes.len()
        );
        Ok(Self { config: c, token_embd, vocab_size, lm_head, final_mix, layers, ple_table, tensor_dtypes })
    }
}

// ─── Qwen4Model: the serving ModelRunner (23-04) ──────────────────────────

/// Rows of the RoPE tables built at load: `min(context_length, this)`
/// (the real file advertises 1M positions).
pub const QWEN4_MAX_ROPE_POSITIONS: usize = 262_144;

/// Token embedding lookup. `token_embd` is Q8_0 in the real file (2 GB as
/// F32), so host-readable types are gathered and dequantized on the host
/// from the mmap (exactly llama.cpp's `get_rows` dequant) and uploaded as
/// `[T, H]` F32; other types fall back to a dequantized device table.
enum Embedder {
    Host(PleTable),
    Device(Tensor),
}

impl Embedder {
    fn lookup(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        match self {
            Embedder::Host(t) => {
                let mut out = vec![0f32; ids.len() * t.dim()];
                t.gather(ids, &mut out)?;
                Tensor::from_vec(out, (ids.len(), t.dim()), device)
            }
            Embedder::Device(tab) => tab.index_select(&Tensor::new(ids, tab.device())?, 0),
        }
    }
}

enum RunMixer {
    Gdn(Qwen4Gdn),
    Attn(Qwen4Attention),
}

struct RunLayer {
    hc_attn: Qwen4HcMix,
    hc_ffn: Qwen4HcMix,
    mixer: RunMixer,
    ple: Option<Qwen4Ple>,
    kv_index: Option<usize>,
}

/// Everything a clone shares (weights, tables, config).
struct Qwen4Core {
    cfg: Qwen4Config,
    model_config: ModelConfig,
    embed: Embedder,
    ple_table: PleTable,
    ple_hash: PleHashConfig,
    layers: Vec<RunLayer>,
    final_mix: Qwen4FinalMix,
    lm_head: Qwen4Linear,
    qsa: QsaConfig,
    gdn: GdnDims,
    pled: PleDims,
    device: Device,
}

// ─── Images (23-12): M-RoPE layout + embeddings of one sequence ───────────

/// Qwen3-VL / Qwen3.5 3-D RoPE positions of a prompt with images
/// (transformers `get_rope_index` + `get_vision_position_ids`; llama.cpp
/// `mtmd_image_tokens_get_decoder_pos` (`MTMD_POS_TYPE_MROPE`) and
/// `mtmd_image_tokens_get_n_pos` agree):
/// - text tokens get `t = h = w = p`, `p` running;
/// - an image with merged grid `(T, H, W)` whose first pad is at running
///   position `s` gives its `k`-th token (row-major over `(T, H, W)`)
///   `(s + k / (H W), s + (k / W) % H, s + k % W)`;
/// - the next text token continues at the image's max + 1 =
///   `s + max(T, H, W)` (llama.cpp: `n_pos = max(nx, ny)` for still images).
///
/// Token index `i` (KV slot, causality) and RoPE position differ by a shift
/// that only changes at images, so decode tokens past the prompt need no
/// table: `rope = i + tail_shift` (transformers' `mrope_position_deltas`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropeLayout {
    /// `(first token index, tokens, merged grid (T, H, W), rope start s)`, in prompt order.
    spans: Vec<(usize, usize, [usize; 3], usize)>,
    /// `rope - index` after the last image (<= 0).
    tail_shift: i64,
}

impl MropeLayout {
    /// `images`: `(first token index, merged grid (T, H, W))` in prompt order
    /// (non-overlapping; the token count is `T * H * W`).
    pub fn new(images: &[(usize, [usize; 3])]) -> Self {
        let mut shift: i64 = 0;
        let mut spans = Vec::with_capacity(images.len());
        for &(start, g) in images {
            let n = g[0] * g[1] * g[2];
            let s = (start as i64 + shift) as usize;
            spans.push((start, n, g, s));
            let next = s + g[0].max(g[1]).max(g[2]);
            shift = next as i64 - (start + n) as i64;
        }
        Self { spans, tail_shift: shift }
    }

    /// `(image k, offset j)` when token index `idx` is an image token.
    pub fn image_at(&self, idx: usize) -> Option<(usize, usize)> {
        self.spans.iter().enumerate().find_map(|(k, &(start, n, _, _))| (idx >= start && idx < start + n).then(|| (k, idx - start)))
    }

    /// M-RoPE `(t, h, w)` of token index `idx` (prompt or generated).
    pub fn position(&self, idx: usize) -> [usize; 3] {
        let mut shift: i64 = 0;
        for &(start, n, g, s) in &self.spans {
            if idx < start {
                break;
            }
            if idx < start + n {
                let j = idx - start;
                return [s + j / (g[1] * g[2]), s + (j / g[2]) % g[1], s + j % g[2]];
            }
            shift = (s + g[0].max(g[1]).max(g[2])) as i64 - (start + n) as i64;
        }
        let p = (idx as i64 + shift) as usize;
        [p; 3]
    }

    pub fn tail_shift(&self) -> i64 {
        self.tail_shift
    }

    /// Token ranges of the images.
    pub fn spans(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.spans.iter().map(|&(start, n, _, _)| start..start + n)
    }
}

/// The images of one sequence as the forward consumes them: the M-RoPE
/// layout and each image's `[n_tokens, hidden]` F32 embeddings on the model
/// device (merger output, row k = the k-th `<|image_pad|>`).
pub struct Qwen4MmSeq {
    pub layout: MropeLayout,
    pub embeddings: Vec<Tensor>,
}

/// Image dtype of the vision tower: `CRABINFER_QWEN4_VISION_DTYPE=f16`, else F32.
fn vision_dtype_from_env() -> DType {
    match std::env::var("CRABINFER_QWEN4_VISION_DTYPE").ok().as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("f16") => DType::F16,
        _ => DType::F32,
    }
}

/// Qwen4-35B-A3B on the serving engine: paged KV for the attention layers,
/// model-owned recurrent state per sequence ([`Qwen4StatePool`]).
pub struct Qwen4Model {
    core: Arc<Qwen4Core>,
    /// The vision tower (`load_vision_tower`), shared by clones.
    vision: Option<Arc<Qwen4Vision>>,
    /// Per layer; outside `core` so a clone gets its own stats sink.
    moe: Vec<MoeBlock>,
    moe_stats: Arc<MoeStats>,
    pool: Qwen4StatePool,
    /// Node capture for per-layer comparison (test / debug only; `None` in production).
    capture: Mutex<Option<NodeCapture>>,
    /// Tests: run text-only batches through the 3-D (M-RoPE) path too.
    #[cfg(test)]
    force_mrope: std::sync::atomic::AtomicBool,
}

fn need_ids() -> candle_core::Error {
    candle_core::Error::Msg("qwen4exp needs engine sequence ids (ForwardContext.seq_ids / token_ids)".into())
}

/// `f(i, rows of sequence i)` for every non-empty segment of `qsl`, concatenated.
fn per_seq(qsl: &[usize], x: &Tensor, mut f: impl FnMut(usize, Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let n_seqs = qsl.len() - 1;
    if n_seqs == 1 {
        return f(0, x.clone());
    }
    let mut parts = Vec::with_capacity(n_seqs);
    for i in 0..n_seqs {
        let (a, b) = (qsl[i], qsl[i + 1]);
        if b > a {
            parts.push(f(i, x.narrow(0, a, b - a)?)?);
        }
    }
    Tensor::cat(&parts, 0)
}

impl Qwen4Model {
    /// Load with the executor from `CRABINFER_MOE_EXECUTOR` and the slot
    /// count from `CRABINFER_QWEN4_STATE_SLOTS` (default 16).
    pub fn from_gguf(ct: gguf_file::Content, file: &mut File, device: &Device, quantization: QuantizationMethod) -> Result<Self> {
        let choice = ExecutorChoice::from_env()?;
        Self::from_gguf_with(ct, file, device, quantization, choice, state_slots_from_env()?)
    }

    /// [`Self::from_gguf`] with an explicit MoE executor and state slot count.
    pub fn from_gguf_with(
        ct: gguf_file::Content,
        file: &mut File,
        device: &Device,
        quantization: QuantizationMethod,
        choice: ExecutorChoice,
        state_slots: usize,
    ) -> Result<Self> {
        check_tensor_types(&ct)?;
        let w = Qwen4Weights::load(&ct, file, device, quantization)?;
        let Qwen4Weights { config: c, token_embd, vocab_size, lm_head, final_mix, layers, ple_table, tensor_dtypes } = w;
        if c.value_length != c.head_dim {
            return Err(fail(format!("attention.value_length {} != key_length {}", c.value_length, c.head_dim)));
        }
        let embed = match tensor_dtypes.get("token_embd.weight") {
            Some(dt) if PleTable::host_readable(*dt) => Embedder::Host(PleTable::open_tensor(file, &ct, "token_embd.weight")?),
            _ => Embedder::Device(token_embd.dequantize(device)?.to_dtype(DType::F32)?),
        };
        drop(token_embd);
        let max_pos = c.context_length.clamp(1, QWEN4_MAX_ROPE_POSITIONS);
        let (cos, sin) = precompute_rope(c.rope_dim, c.rope_theta, max_pos, device)?;
        let moe_stats = MoeStats::new();
        let mut moe = Vec::with_capacity(layers.len());
        let mut run = Vec::with_capacity(layers.len());
        for (il, l) in layers.into_iter().enumerate() {
            let Qwen4Layer { kind: _, hc_attn, hc_ffn, mixer, ple, moe: m } = l;
            moe.push(build_moe_block(il, m, &c, Arc::clone(&moe_stats), choice, device)?);
            let mixer = match mixer {
                Qwen4Mixer::Gdn(g) => RunMixer::Gdn(g),
                Qwen4Mixer::Attn(a) => RunMixer::Attn(Qwen4Attention::new(a, &c, cos.clone(), sin.clone())),
            };
            run.push(RunLayer { hc_attn, hc_ffn, mixer, ple, kv_index: c.kv_index[il] });
        }
        let model_config = ModelConfig {
            hidden_size: c.hidden,
            intermediate_size: c.expert_ff,
            num_heads: c.heads,
            num_kv_heads: c.kv_heads,
            // KV-layer view: only the attention layers own paged KV.
            num_layers: c.attn_layers.len(),
            head_size: c.head_dim,
            vocab_size,
            rms_norm_eps: c.rms_eps as f64,
            rope_theta: c.rope_theta,
            rope_dim: c.rope_dim,
            max_seq_len: max_pos,
        };
        let pool = Qwen4StatePool::new(StateLayout::new(&c), device.clone(), state_slots);
        tracing::info!(
            "Qwen4Model ready: layers={} kv_layers={} state_slots={} bytes_per_slot(4096)={} embed={} moe={:?}",
            c.n_layers,
            c.attn_layers.len(),
            pool.capacity(),
            pool.bytes_per_slot(4096),
            if matches!(embed, Embedder::Host(_)) { "host" } else { "device" },
            moe.first().map(|b| b.executor_kind())
        );
        let core = Qwen4Core {
            qsa: QsaConfig::new(&c, cos, sin),
            gdn: GdnDims::new(&c),
            pled: PleDims::new(&c),
            ple_hash: c.ple.hash(),
            cfg: c,
            model_config,
            embed,
            ple_table,
            layers: run,
            final_mix,
            lm_head,
            device: device.clone(),
        };
        Ok(Self {
            core: Arc::new(core),
            vision: None,
            moe,
            moe_stats,
            pool,
            capture: Mutex::new(None),
            #[cfg(test)]
            force_mrope: Default::default(),
        })
    }

    pub fn qwen4_config(&self) -> &Qwen4Config {
        &self.core.cfg
    }

    pub fn state_pool(&self) -> &Qwen4StatePool {
        &self.pool
    }

    /// [`ModelRunner::load_vision_tower`] with an explicit vision dtype.
    pub fn load_vision_tower_as(&mut self, mmproj: &std::path::Path, dtype: DType) -> Result<()> {
        let c = &self.core.cfg;
        if self.core.qsa.mrope_axes.is_none() {
            return Err(fail(format!("rope.dimension_sections {:?} is not an interleaved M-RoPE layout; images unsupported", c.rope_sections)));
        }
        let v = Qwen4Vision::from_mmproj(mmproj, &self.core.device, dtype)?;
        if v.config().out_hidden_size != c.hidden {
            return Err(fail(format!(
                "mmproj {} projects to {} values per token, the language model's hidden size is {}",
                mmproj.display(),
                v.config().out_hidden_size,
                c.hidden
            )));
        }
        tracing::info!("qwen4exp vision tower loaded from {} ({dtype:?})", mmproj.display());
        self.vision = Some(Arc::new(v));
        Ok(())
    }

    /// Tests: route text-only batches through the 3-D rope path as well.
    #[cfg(test)]
    pub(crate) fn force_mrope(&self, on: bool) {
        self.force_mrope.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn has_vision_tower(&self) -> bool {
        self.vision.is_some()
    }

    /// The key [`MultimodalInput::cached`] stores this model's encoder output under.
    pub fn mm_cache_key(&self) -> usize {
        Arc::as_ptr(&self.core) as *const u8 as usize
    }

    /// Attach already-encoded image embeddings (one `[n_tokens, hidden]`
    /// tensor per image) at `images` `(first token index, merged grid)` to
    /// `seq_id` (what [`ModelRunner::attach_multimodal`] does after the
    /// encoder; also a test hook).
    pub fn attach_embeddings(&self, seq_id: crate::serving::sequence::SeqId, images: &[(usize, [usize; 3])], embeddings: Vec<Tensor>) -> Result<()> {
        let c = &self.core.cfg;
        if images.len() != embeddings.len() {
            return Err(fail(format!("{} image spans, {} embeddings", images.len(), embeddings.len())));
        }
        let layout = MropeLayout::new(images);
        let mut end = 0;
        let mut embs = Vec::with_capacity(embeddings.len());
        for (k, (sp, e)) in layout.spans().zip(embeddings).enumerate() {
            if sp.start < end || sp.is_empty() {
                return Err(fail(format!("image {k}: token span {sp:?} is empty or overlaps the previous image")));
            }
            end = sp.end;
            if e.dims() != [sp.len(), c.hidden] {
                return Err(fail(format!("image {k}: embeddings {:?}, expected [{}, {}]", e.dims(), sp.len(), c.hidden)));
            }
            embs.push(e.to_device(&self.core.device)?.to_dtype(DType::F32)?.contiguous()?);
        }
        self.pool.attach_mm(seq_id, Arc::new(Qwen4MmSeq { layout, embeddings: embs }))
    }

    /// Replace the embeddings of the image rows of a chunk (sequence `i`'s
    /// rows `qsl[i]..qsl[i + 1]` at token indices from `starts[i]`) with the
    /// attached image embeddings; a chunk may start or end inside a span.
    /// The rows must hold `<|image_pad|>` (`ple.image_token_id`, which the
    /// PLE n-gram hash then sees, as in transformers), and no pad may sit
    /// outside a span.
    fn merge_images(&self, emb: &Tensor, token_ids: &[u32], qsl: &[usize], starts: &[usize], mms: &[Option<Arc<Qwen4MmSeq>>]) -> Result<Tensor> {
        let pad = self.core.cfg.ple.image_token_id;
        let mut pieces = Vec::new();
        let mut text_from = 0usize;
        for (i, mm) in mms.iter().enumerate() {
            let Some(mm) = mm else { continue };
            let (a, b, s0) = (qsl[i], qsl[i + 1], starts[i]);
            for (r, &tok) in token_ids.iter().enumerate().take(b).skip(a) {
                let idx = s0 + r - a;
                let in_span = mm.layout.image_at(idx).is_some();
                if in_span != (tok == pad) {
                    return Err(fail(if in_span {
                        format!("position {idx} is inside an image span but holds token {tok} (expected <|image_pad|> {pad})")
                    } else {
                        format!("<|image_pad|> {pad} at position {idx} is outside every attached image span")
                    }));
                }
            }
            for (k, sp) in mm.layout.spans().enumerate() {
                let (lo, hi) = (sp.start.max(s0), sp.end.min(s0 + b - a));
                if lo >= hi {
                    continue;
                }
                let (r_lo, r_hi) = (a + lo - s0, a + hi - s0);
                if r_lo > text_from {
                    pieces.push(emb.narrow(0, text_from, r_lo - text_from)?);
                }
                pieces.push(mm.embeddings[k].narrow(0, lo - sp.start, hi - lo)?);
                text_from = r_hi;
            }
        }
        if pieces.is_empty() {
            return Ok(emb.clone());
        }
        let n = emb.dims()[0];
        if text_from < n {
            pieces.push(emb.narrow(0, text_from, n - text_from)?);
        }
        Tensor::cat(&pieces, 0)
    }

    /// Turn node capture on for `names` (llama.cpp node names, full like
    /// `hc_mixed-0` or base like `l_last`; an empty list = every node) or
    /// off (`None`). Test / debug only: capture copies tensors to the host.
    pub fn set_capture(&self, names: Option<Vec<String>>) {
        let mut c = self.capture.lock().unwrap_or_else(|p| p.into_inner());
        *c = names.map(|n| NodeCapture::new(if n.is_empty() { None } else { Some(n) }));
    }

    /// The nodes captured since the last call (empty when capture is off).
    pub fn take_capture(&self) -> Vec<NodeStat> {
        let mut c = self.capture.lock().unwrap_or_else(|p| p.into_inner());
        c.as_mut().map(|c| std::mem::take(&mut c.stats)).unwrap_or_default()
    }

    fn forward_impl(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: Option<&[usize]>) -> Result<Tensor> {
        let core = &*self.core;
        let c = &core.cfg;
        let seq_ids = ctx.seq_ids.ok_or_else(need_ids)?;
        let token_ids = ctx.token_ids.ok_or_else(need_ids)?;
        let qsl = ctx.query_start_loc;
        let n_seqs = qsl.len().saturating_sub(1);
        let n = token_ids.len();
        if n_seqs == 0 || qsl[n_seqs] != n || input_ids.dim(0)? != n || seq_ids.len() != n_seqs || ctx.seq_lens.len() != n_seqs {
            candle_core::bail!(
                "qwen4exp: inconsistent batch: {} ids, {n} host ids, query_start_loc {qsl:?}, {} seq ids, {} seq_lens",
                input_ids.dim(0)?,
                seq_ids.len(),
                ctx.seq_lens.len()
            );
        }
        let dev = input_ids.device();
        // Host positions: sequence i's chunk ends at its context length.
        let mut pos = Vec::with_capacity(n);
        let mut starts = Vec::with_capacity(n_seqs);
        for i in 0..n_seqs {
            let q_len = qsl[i + 1] - qsl[i];
            let start = ctx.seq_lens[i].checked_sub(q_len).ok_or_else(|| {
                candle_core::Error::Msg(format!("qwen4exp: sequence {i}: {q_len} new tokens but context length {}", ctx.seq_lens[i]))
            })?;
            starts.push(start);
            pos.extend(start..ctx.seq_lens[i]);
        }

        let mut cap_guard = self.capture.lock().unwrap_or_else(|p| p.into_inner());
        let cap = &mut *cap_guard;
        if let Some(cp) = cap.as_mut() {
            cp.begin_forward();
        }
        let mut pool = self.pool.lock();
        let slots: Vec<usize> = (0..n_seqs)
            .map(|i| pool.acquire(seq_ids[i], starts[i], self.pool.layout(), self.pool.device()))
            .collect::<Result<_>>()?;
        let mut states = pool.states_mut(&slots)?;

        // Images (23-12): attached per sequence; text-only batches skip all of it.
        let mms: Vec<Option<Arc<Qwen4MmSeq>>> = states.iter().map(|s| s.mm.clone()).collect();
        let has_mm = mms.iter().any(Option::is_some);

        // Embeddings and the host PLE rows (one upload each).
        let emb = core.embed.lookup(token_ids, dev)?;
        let emb = if has_mm { self.merge_images(&emb, token_ids, qsl, &starts, &mms)? } else { emb };
        rec(cap, || "model.input_embed".into(), &emb)?;
        // M-RoPE positions: every row of a batch with images (text rows
        // t = h = w = index); text-only batches keep the 1-D path.
        #[cfg(test)]
        let use_3d = has_mm || self.force_mrope.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let use_3d = has_mm;
        let thw: Option<Vec<[usize; 3]>> = use_3d.then(|| {
            (0..n_seqs)
                .flat_map(|i| {
                    let mm = mms[i].clone();
                    (starts[i]..ctx.seq_lens[i]).map(move |idx| match &mm {
                        Some(m) => m.layout.position(idx),
                        None => [idx; 3],
                    })
                })
                .collect()
        });
        let rope_pos = match &thw {
            Some(t) => RopePositions::ThreeD { index: &pos, thw: t },
            None => RopePositions::Linear(&pos),
        };
        let mut ple_host = Vec::with_capacity(n * c.hidden);
        for (i, st) in states.iter_mut().enumerate() {
            let toks = &token_ids[qsl[i]..qsl[i + 1]];
            ple_host.extend(core.ple_table.embed_tokens(&core.ple_hash, &st.ple.history, toks)?);
            let keep = c.ple.ngram_size - 1;
            st.ple.history.extend_from_slice(toks);
            let drop_n = st.ple.history.len().saturating_sub(keep);
            st.ple.history.drain(..drop_n);
        }
        let ple_emb = Tensor::from_vec(ple_host, (n, c.hidden), dev)?;
        rec(cap, || "ple_embd".into(), &ple_emb)?;

        let (hc, h, eps) = (c.hc_count, c.hidden, c.rms_eps);
        // hc_init: hc identical copies of the embedding
        let mut res = emb.unsqueeze(1)?.broadcast_as((n, hc, h))?.contiguous()?;
        let n_layers = core.layers.len();
        for (il, layer) in core.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                res = per_seq(qsl, &res, |i, r| {
                    let (a, b) = (qsl[i], qsl[i + 1]);
                    ple_forward(ple, &core.pled, &r, &ple_emb.narrow(0, a, b - a)?, &mut states[i].ple.conv, il, cap)
                })?;
            }
            let (mixed, inject) = hc_mix(&layer.hc_attn, &res, eps, il, cap)?;
            let mut cur = match &layer.mixer {
                RunMixer::Gdn(g) => per_seq(qsl, &mixed, |i, x| {
                    let st = states[i].gdn_mut(il)?;
                    gdn_forward(g, &core.gdn, &x, &mut st.conv, &mut st.ssm, il, cap)
                })?,
                RunMixer::Attn(a) => {
                    let kv = layer.kv_index.ok_or_else(|| fail(format!("layer {il}: attention without a KV index")))?;
                    let mut idx: Vec<&mut IndexerLayerState> =
                        states.iter_mut().map(|s| s.indexer_mut(il)).collect::<Result<_>>()?;
                    a.forward(&mixed, ctx, rope_pos, kv, &core.qsa, &mut idx, il, cap)?
                }
            };
            let mut inject = inject;
            if il + 1 == n_layers {
                // Everything below is per token: keep only the rows that
                // produce logits (qwen4exp.cpp `crop_before_nextn`).
                if let Some(rows) = logits_rows {
                    cur = select_rows(&cur, rows)?;
                    inject = select_rows(&inject, rows)?;
                    res = select_rows(&res, rows)?;
                }
            }
            res = hc_combine(&res, &cur, &inject)?;
            rec(cap, || format!("hc_combine-{il}"), &res)?;
            let (mixed, inject) = hc_mix(&layer.hc_ffn, &res, eps, il, cap)?;
            let ffn = self.moe[il].forward(&mixed, ctx)?;
            rec(cap, || format!("ffn_out-{il}"), &ffn)?;
            res = hc_combine(&res, &ffn, &inject)?;
            rec(cap, || format!("l_last-{il}"), &res)?;
        }
        let normed = final_mixer(&core.final_mix, &res, eps)?;
        rec(cap, || "result_norm".into(), &normed)?;
        let logits = core.lm_head.forward(&normed)?;
        rec(cap, || "result_output".into(), &logits)?;
        for (i, st) in states.iter_mut().enumerate() {
            st.next_pos = ctx.seq_lens[i];
        }
        Ok(logits)
    }
}

impl ModelRunner for Qwen4Model {
    fn graph_capture(&self) -> GraphCapture {
        GraphCapture::Unsupported("qwen4exp keeps per-sequence recurrent state and gathers PLE rows on the host")
    }

    fn is_hybrid_recurrent(&self) -> bool {
        true
    }

    fn release_sequence(&self, seq_id: crate::serving::sequence::SeqId) {
        self.pool.release(seq_id);
    }

    /// Loads the mmproj vision tower on the model device
    /// (`CRABINFER_QWEN4_VISION_DTYPE=f16` for F16, default F32).
    fn load_vision_tower(&mut self, mmproj: &std::path::Path) -> Result<()> {
        self.load_vision_tower_as(mmproj, vision_dtype_from_env())
    }

    /// Validates the images, encodes them (once per request: the output is
    /// cached in `input`, so a recompute restart reuses it) and stores the
    /// embeddings + M-RoPE layout in the sequence's state slot.
    fn attach_multimodal(&self, seq_id: crate::serving::sequence::SeqId, input: Arc<MultimodalInput>) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| {
            fail("image input needs the vision tower: this qwen4exp model was loaded without its mmproj (load_vision_tower / --mmproj)")
        })?;
        input.check_spans(usize::MAX).map_err(fail)?;
        let mut images = Vec::with_capacity(input.images.len());
        for (k, im) in input.images.iter().enumerate() {
            let [t, gh, gw] = im.grid_thw;
            if t != 1 || gh == 0 || gw == 0 || !gh.is_multiple_of(SPATIAL_MERGE) || !gw.is_multiple_of(SPATIAL_MERGE) {
                return Err(fail(format!("image {k}: grid_thw {:?} (still images: t = 1, h and w multiples of {SPATIAL_MERGE})", im.grid_thw)));
            }
            if im.n_tokens != n_image_tokens(im.grid_thw) {
                return Err(fail(format!("image {k}: {} <|image_pad|> tokens, grid {:?} needs {}", im.n_tokens, im.grid_thw, n_image_tokens(im.grid_thw))));
            }
            if im.patches.len() != gh * gw * PATCH_DIM {
                return Err(fail(format!("image {k}: {} patch values, grid {:?} needs {}", im.patches.len(), im.grid_thw, gh * gw * PATCH_DIM)));
            }
            images.push((im.token_offset, [t, gh / SPATIAL_MERGE, gw / SPATIAL_MERGE]));
        }
        let dev = self.core.device.clone();
        let embs = input.cached(self.mm_cache_key(), || {
            input
                .images
                .iter()
                .map(|im| {
                    let n = im.grid_thw[1] * im.grid_thw[2];
                    let p = Tensor::from_slice(&im.patches, (n, PATCH_DIM), &dev)?;
                    vis.encode(&p, im.grid_thw)?.to_dtype(DType::F32)
                })
                .collect::<Result<Vec<Tensor>>>()
        })?;
        self.attach_embeddings(seq_id, &images, (*embs).clone())
    }

    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        self.forward_impl(input_ids, ctx, None)
    }

    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: &[usize]) -> Result<Tensor> {
        self.forward_impl(input_ids, ctx, Some(logits_rows))
    }

    fn clone_model(&self) -> Box<dyn ModelRunner> {
        let moe_stats = MoeStats::new();
        Box::new(Self {
            core: Arc::clone(&self.core),
            vision: self.vision.clone(),
            moe: self.moe.iter().map(|b| b.with_stats(Arc::clone(&moe_stats))).collect(),
            moe_stats,
            // each worker engine has its own SeqId space
            pool: self.pool.fresh(),
            capture: Mutex::new(None),
            #[cfg(test)]
            force_mrope: Default::default(),
        })
    }

    fn num_layers(&self) -> usize {
        self.core.cfg.n_layers
    }
    fn num_kv_layers(&self) -> usize {
        self.core.cfg.attn_layers.len()
    }
    fn num_kv_heads(&self) -> usize {
        self.core.cfg.kv_heads
    }
    fn head_size(&self) -> usize {
        self.core.cfg.head_dim
    }
    fn num_heads(&self) -> usize {
        self.core.cfg.heads
    }
    fn config(&self) -> &ModelConfig {
        &self.core.model_config
    }

    fn supports_quantized_kv(&self) -> bool {
        false
    }

    fn take_moe_step_stats(&self) -> Option<MoeStepStats> {
        match self.moe_stats.take_step() {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("qwen4exp: reading MoE step stats failed: {e}");
                None
            }
        }
    }

    fn moe_executor_kinds(&self) -> Vec<ExecutorKind> {
        self.moe.iter().map(|b| b.executor_kind()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::testing::tiny_qwen4_gguf::{
        write_tiny_qwen4_gguf, TinyQwen4Params, ENDOFTEXT_ID, IMAGE_PAD_ID, QWEN4_FIXTURE_VOCAB,
    };

    fn open(p: &std::path::Path) -> (File, gguf_file::Content) {
        let mut f = File::open(p).unwrap();
        let ct = read_qwen4_gguf(&mut f).unwrap();
        (f, ct)
    }

    #[test]
    fn qwen4_gguf_metadata_and_layout() {
        let d = tempfile::tempdir().unwrap();
        let p = TinyQwen4Params::qsa();
        let s = write_tiny_qwen4_gguf(d.path(), &p).unwrap();
        let (mut f, ct) = open(&s.gguf_path);
        let c = Qwen4Config::from_gguf(&ct).unwrap();
        assert_eq!((c.block_count, c.nextn_predict_layers, c.n_layers), (p.layers, 0, p.layers));
        assert_eq!((c.hidden, c.heads, c.kv_heads, c.head_dim, c.value_length), (p.hidden, p.heads, p.kv_heads, p.head_dim, p.head_dim));
        assert_eq!((c.rope_dim, c.rope_theta, c.context_length), (p.rope_dim, p.rope_theta, p.context_length));
        assert_eq!(c.rope_sections, p.rope_sections.iter().map(|&x| x as i64).collect::<Vec<_>>());
        assert_eq!(c.rms_eps, p.eps);
        assert_eq!((c.experts, c.top_k, c.expert_ff, c.shared_expert_ff), (p.experts, p.top_k, p.expert_ff, p.shared_ff));
        assert_eq!(
            (c.ssm_conv_kernel, c.ssm_state_size, c.ssm_group_count, c.ssm_time_step_rank, c.ssm_inner_size),
            (p.conv_kernel, p.gdn_head_dim, p.gdn_k_heads, p.gdn_v_heads, p.gdn_v_heads * p.gdn_head_dim)
        );
        assert_eq!((c.hc_count, c.hc_low_rank, c.full_attention_interval), (p.hc_count, p.hc_low_rank, p.full_attention_interval));
        assert_eq!((c.indexer_heads, c.indexer_head_dim, c.indexer_top_k), (p.indexer_heads, p.indexer_head_dim, 8));
        assert_eq!(c.compress_ratios, vec![0, 0, 0, 4]);
        assert_eq!(c.qsa_block(), 4);
        use Qwen4LayerKind::*;
        assert_eq!(c.layer_kinds, vec![GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, Attention]);
        assert_eq!(c.attn_layers, vec![3]);
        assert_eq!(c.kv_index, vec![None, None, None, Some(0)]);
        assert_eq!(c.kv_index[3], Some(3 / c.full_attention_interval));
        // PLE: u64 arrays bit-exact (the multipliers are above 2^40, f32 would round them)
        assert_eq!(c.ple.layer_multipliers, p.ple_multipliers.to_vec());
        assert!(c.ple.layer_multipliers.iter().all(|&m| m > 1 << 40 && (m as f32) as u64 != m));
        assert_eq!(c.ple.head_vocab_sizes, p.ple_vocab_sizes);
        assert_eq!(c.ple.head_offsets, p.ple_head_offsets());
        assert_eq!((c.ple.layer, c.ple.ngram_size, c.ple.heads_per_ngram, c.ple.dim, c.ple.conv_kernel), (1, 3, 4, 32, 4));
        assert_eq!((c.ple.eos_token_id, c.ple.image_token_id), (ENDOFTEXT_ID, IMAGE_PAD_ID));

        let w = Qwen4Weights::load(&ct, &mut f, &Device::Cpu, QuantizationMethod::None).unwrap();
        assert_eq!(w.layers.len(), p.layers);
        assert_eq!(w.vocab_size, QWEN4_FIXTURE_VOCAB);
        assert_eq!((w.ple_table.rows(), w.ple_table.dim(), w.ple_table.dtype()), (p.ple_rows(), 32, GgmlDType::Q5_0));
        assert!(!w.tensor_dtypes.contains_key(PLE_TABLE_TENSOR), "the PLE table is never a QTensor");
        let hcd = p.hc_count * p.hidden;
        for (il, layer) in w.layers.iter().enumerate() {
            for m in [&layer.hc_attn, &layer.hc_ffn] {
                assert_eq!((m.down.out_dim, m.down.in_dim), (p.hc_low_rank, hcd));
                assert_eq!((m.inject.out_dim, m.inject.in_dim), (p.hc_count, hcd));
                assert_eq!((m.up.out_dim, m.up.in_dim), (hcd, p.hc_low_rank));
            }
            assert_eq!(layer.ple.is_some(), il == 1);
            match &layer.mixer {
                Qwen4Mixer::Gdn(g) => {
                    assert_eq!(g.qkv.out_dim, 2 * 4 * 32 + 8 * 32);
                    assert_eq!(g.z.out_dim, 8 * 32);
                    assert_eq!((g.beta.dims(), g.alpha.dims()), (&[8, 256][..], &[8, 256][..]));
                    let a: Vec<f32> = g.a.to_vec1().unwrap();
                    assert!(a.iter().all(|&x| x < 0.0), "ssm_a is -exp(A_log)");
                    assert_eq!(g.conv1d.dims(), &[512, 4]);
                }
                Qwen4Mixer::Attn(a) => {
                    assert_eq!(il, 3);
                    assert_eq!(a.q_gate.out_dim, 2 * 4 * 64);
                    assert_eq!(a.indexer.q_proj.dims(), &[2 * 32, 256]);
                }
            }
            assert_eq!(layer.moe.experts.num_experts(), 8);
        }
        // The fused split is a pure row split: down ++ inject == the fused weight.
        let fused = ct.tensor(&mut f, "blk.0.hc_attn_down_inject.weight", &Device::Cpu).unwrap().dequantize(&Device::Cpu).unwrap();
        let x = Tensor::from_vec((0..2 * hcd).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect::<Vec<_>>(), (2, hcd), &Device::Cpu).unwrap();
        let want = x.matmul(&fused.t().unwrap()).unwrap();
        let got = Tensor::cat(&[w.layers[0].hc_attn.down.forward(&x).unwrap(), w.layers[0].hc_attn.inject.forward(&x).unwrap()], 1).unwrap();
        let diff = (want - got).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-4, "split rows differ from the fused weight: {diff}");

        // QuantMix: the real type mix survives the load (and the splits).
        let dq = tempfile::tempdir().unwrap();
        let sq = write_tiny_qwen4_gguf(dq.path(), &TinyQwen4Params::dense_quant()).unwrap();
        let (mut fq, ctq) = open(&sq.gguf_path);
        let wq = Qwen4Weights::load(&ctq, &mut fq, &Device::Cpu, QuantizationMethod::None).unwrap();
        let t = &wq.tensor_dtypes;
        for (name, dt) in [
            ("token_embd.weight", GgmlDType::Q8_0),
            ("output.weight", GgmlDType::Q8_0),
            ("output_hc_down.weight", GgmlDType::BF16),
            ("output_hc_up.weight", GgmlDType::BF16),
            ("blk.0.attn_qkv_gate.weight", GgmlDType::Q8_0),
            ("blk.0.ssm_out.weight", GgmlDType::Q8_0),
            ("blk.0.ssm_beta_alpha.weight", GgmlDType::F32),
            ("blk.1.ple_conv1d.weight", GgmlDType::F16),
            ("blk.1.ple_key.weight", GgmlDType::Q8_0),
            ("blk.3.indexer.q_proj.weight", GgmlDType::BF16),
            ("blk.3.attn_q.weight", GgmlDType::Q8_0),
            ("blk.2.ffn_gate_exps.weight", GgmlDType::Q4K),
            ("blk.2.ffn_up_exps.weight", GgmlDType::Q6K),
            ("blk.2.ffn_down_exps.weight", GgmlDType::Q8_0),
            ("blk.2.hc_ffn_down_inject.weight", GgmlDType::Q8_0),
        ] {
            assert_eq!(t.get(name), Some(&dt), "{name}");
        }
        let l0 = &wq.layers[0];
        assert_eq!((l0.hc_attn.down.dtype, l0.hc_attn.inject.dtype), (GgmlDType::Q8_0, GgmlDType::Q8_0));
        match &l0.mixer {
            Qwen4Mixer::Gdn(g) => assert_eq!((g.qkv.dtype, g.z.dtype), (GgmlDType::Q8_0, GgmlDType::Q8_0)),
            _ => panic!("blk.0 is GDN"),
        }
        match &l0.moe.experts {
            ExpertWeights::GgufStacked { gate, up, down } => {
                assert_eq!((gate.dtype(), up.dtype(), down.dtype()), (GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0))
            }
            _ => panic!("experts are GgufStacked"),
        }
        assert_eq!(wq.ple_table.dtype(), GgmlDType::Q5_0);
    }

    /// Missing PLE metadata and non-U64 hash arrays are refused clearly.
    #[test]
    fn qwen4_gguf_metadata_refusals() {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen4_gguf(d.path(), &TinyQwen4Params::default()).unwrap();
        let (_, ct) = open(&s.gguf_path);
        let mut no_ple = gguf_file::Content { magic: ct.magic, metadata: ct.metadata.clone(), tensor_infos: Default::default(), tensor_data_offset: 0 };
        no_ple.metadata.remove("qwen4exp.ple.layers");
        let e = Qwen4Config::from_gguf(&no_ple).unwrap_err().to_string();
        assert!(e.contains("qwen4exp.ple.layers") && e.contains("PLE"), "{e}");
        let mut f32_mult = gguf_file::Content { magic: ct.magic, metadata: ct.metadata.clone(), tensor_infos: Default::default(), tensor_data_offset: 0 };
        f32_mult.metadata.insert(
            "qwen4exp.ple.layer_multipliers".into(),
            gguf_file::Value::Array(vec![gguf_file::Value::F64(2.37e13); 3]),
        );
        let e = Qwen4Config::from_gguf(&f32_mult).unwrap_err().to_string();
        assert!(e.contains("not a U64"), "{e}");
    }

    /// An IQ4_XS tensor (ggml type 23, unreadable by candle) and a Q4_1 one
    /// (readable but not allowed) both give the bartowski message.
    #[test]
    fn qwen4_unsupported_type_message() {
        let mut b: Vec<u8> = Vec::new();
        let s = |b: &mut Vec<u8>, x: &str| {
            b.extend_from_slice(&(x.len() as u64).to_le_bytes());
            b.extend_from_slice(x.as_bytes());
        };
        b.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&2u64.to_le_bytes()); // kv
        s(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        s(&mut b, ARCH);
        s(&mut b, "qwen4exp.attention.recurrent_layers");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&[1, 0]);
        s(&mut b, "blk.0.ffn_up_exps.weight");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&256u64.to_le_bytes());
        b.extend_from_slice(&23u32.to_le_bytes()); // IQ4_XS
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend_from_slice(&[0u8; 136]); // one IQ4_XS block
        let mut cur = std::io::Cursor::new(b);
        let e = read_qwen4_gguf(&mut cur).unwrap_err().to_string();
        assert!(e.contains("tensor blk.0.ffn_up_exps.weight has type IQ4_XS"), "{e}");
        assert!(e.contains("bartowski/Qwen4-35B-A3B-GGUF Q4_K_M"), "{e}");

        // readable by candle, but outside the allowlist
        let q = QTensor::quantize(&Tensor::zeros((2, 32), DType::F32, &Device::Cpu).unwrap(), GgmlDType::Q4_1).unwrap();
        let mut c2 = std::io::Cursor::new(Vec::new());
        let arch = gguf_file::Value::String(ARCH.into());
        gguf_file::write(&mut c2, &[("general.architecture", &arch)], &[("blk.0.attn_k.weight", &q)]).unwrap();
        c2.set_position(0);
        let e = read_qwen4_gguf(&mut c2).unwrap_err().to_string();
        assert!(e.contains("tensor blk.0.attn_k.weight has type Q4_1") && e.contains("bartowski"), "{e}");
    }

    /// The 37 GB gate file's header (no weights loaded): research values, and
    /// the first/last PLE table rows decode finite.
    /// `CRABINFER_TEST_MODEL=/path/Qwen4-35B-A3B-Q4_K_M.gguf cargo test ... real_qwen4_header -- --ignored`
    #[test]
    #[ignore]
    fn real_qwen4_header() {
        let path = std::env::var("CRABINFER_TEST_MODEL").expect("set CRABINFER_TEST_MODEL to the qwen4exp GGUF");
        let t0 = std::time::Instant::now();
        let (f, ct) = open(std::path::Path::new(&path));
        let c = Qwen4Config::from_gguf(&ct).unwrap();
        assert_eq!((c.block_count, c.nextn_predict_layers, c.n_layers), (41, 1, 40));
        assert_eq!(c.attn_layers.len(), 10);
        assert_eq!(c.layer_kinds.iter().filter(|k| **k == Qwen4LayerKind::GatedDeltaNet).count(), 30);
        assert_eq!(c.attn_layers, (0..10).map(|i| 4 * i + 3).collect::<Vec<_>>());
        assert!(c.attn_layers.iter().all(|&il| c.kv_index[il] == Some(il / 4)));
        assert_eq!((c.hidden, c.heads, c.kv_heads, c.head_dim, c.rope_dim), (2048, 16, 2, 256, 64));
        assert_eq!(c.rope_sections, vec![11, 11, 10, 0]);
        assert_eq!((c.experts, c.top_k, c.expert_ff, c.shared_expert_ff), (256, 8, 512, 512));
        assert_eq!((c.ssm_state_size, c.ssm_group_count, c.ssm_time_step_rank, c.ssm_inner_size), (128, 16, 32, 4096));
        assert_eq!((c.hc_count, c.hc_low_rank), (4, 256));
        assert_eq!((c.indexer_heads, c.indexer_head_dim, c.indexer_top_k, c.qsa_block()), (4, 128, 2048, 4));
        assert_eq!((c.ple.layer, c.ple.ngram_size, c.ple.heads_per_ngram, c.ple.dim), (1, 3, 8, 128));
        assert_eq!((c.ple.eos_token_id, c.ple.image_token_id), (248044, 248056));
        assert_eq!(c.ple.layer_multipliers, vec![23703573157769, 20109073645365, 8052911324071]);
        assert_eq!(c.ple.head_vocab_sizes.len(), 16);
        let is_prime = |n: u64| n > 1 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0);
        assert!(c.ple.head_vocab_sizes.iter().all(|&v| is_prime(v)), "{:?}", c.ple.head_vocab_sizes);
        let mut acc = 0;
        for (o, v) in c.ple.head_offsets.iter().zip(&c.ple.head_vocab_sizes) {
            assert_eq!(*o, acc);
            acc += v;
        }
        let t = PleTable::open(&f, &ct).unwrap();
        assert_eq!((t.rows(), t.dim(), t.dtype()), (160003584, 128, GgmlDType::Q5_0));
        assert!(t.rows() as u64 >= acc);
        let mut out = vec![0f32; 2 * 128];
        t.gather(&[0, 160003583], &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        assert!(out.iter().any(|&v| v != 0.0));
        eprintln!("real_qwen4_header: ok in {:?}; row0[..4] {:?}", t0.elapsed(), &out[..4]);
    }
}
