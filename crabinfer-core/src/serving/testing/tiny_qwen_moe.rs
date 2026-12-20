//! Synthetic tiny Qwen2-MoE / Qwen3-MoE / OLMoE checkpoints in HF layout.
//!
//! Every variant is HF-loadable (`AutoModelForCausalLM`, no trust_remote_code)
//! so `scripts/moe_golden.py` can produce golden logits for it. Per-expert keys
//! (`mlp.experts.{e}.{gate,up,down}_proj.weight`) and the router
//! (`mlp.gate.weight`) follow real checkpoints; transformers fuses them at load.
//!
//! The GPTQ variant is truly symmetric like Qwen3-30B-A3B-GPTQ-Int4: true zero
//! 8 for every group, stored v1 qzeros nibble 7, `sym: true`. Its golden comes
//! from `write_dense_twin` (same model with every quantized weight replaced by
//! its exact dequantized F32 matrix), so Python needs no GPTQ runtime.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use half::f16;

use super::tiny_moe::{tokenizer_json, TinyMoeSpec, WeightBuilder, MAX_POS, PEAKED_LM_HEAD, VOCAB, WEIGHT_SCALE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenMoeArch {
    Qwen2Moe,
    Qwen3Moe,
    Olmoe,
}

/// GPTQ packing of the quantized variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptqSpec {
    pub group_size: usize,
    /// Symmetric quantization (true zero 8). Only `true` is supported.
    pub sym: bool,
    /// Store qzeros in the v1 "zero - 1" convention (`checkpoint_format: gptq`).
    pub v1_zeros: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QwenMoeParams {
    pub arch: QwenMoeArch,
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    /// Qwen2-MoE shared expert width (0 = no shared expert).
    pub shared_inter: usize,
    /// Width of dense (mlp_only) layers.
    pub dense_inter: usize,
    pub mlp_only_layers: Vec<usize>,
    pub norm_topk_prob: bool,
    pub gptq: Option<GptqSpec>,
    /// Route >= 90% of slots to experts {0,1,2}; expert 15 is never chosen.
    pub skewed: bool,
    pub seed: u64,
}

/// Experts that receive most slots in the skewed variant.
pub const SKEW_HOT: [usize; 3] = [0, 1, 2];
/// Expert that the skewed variant never selects.
pub const SKEW_COLD: usize = 15;
/// Constant written into hidden dim 0 of every embedding row (skewed variant).
const SKEW_DIM0: f32 = 0.15;
/// Router weight on dim 0 for the hot experts (skewed variant).
const SKEW_HOT_W: f32 = 0.6;

fn base(arch: QwenMoeArch, seed: u64) -> QwenMoeParams {
    QwenMoeParams {
        arch,
        hidden: 128,
        num_layers: 3,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        num_experts: 16,
        top_k: 4,
        moe_inter: 128,
        shared_inter: 0,
        dense_inter: 256,
        mlp_only_layers: Vec::new(),
        norm_topk_prob: false,
        gptq: None,
        skewed: false,
        seed,
    }
}

/// Qwen1.5-MoE style: qkv bias, gated shared expert, layer 2 dense.
pub fn qwen2_moe_params() -> QwenMoeParams {
    QwenMoeParams { shared_inter: 256, mlp_only_layers: vec![2], ..base(QwenMoeArch::Qwen2Moe, 0x0E2_0001) }
}

/// Qwen3-MoE: per-head q/k norm, no bias, no shared expert, norm_topk_prob.
pub fn qwen3_moe_params() -> QwenMoeParams {
    QwenMoeParams { norm_topk_prob: true, ..base(QwenMoeArch::Qwen3Moe, 0x0E3_0001) }
}

/// OLMoE: full-width q/k norm, no bias, no shared expert, no renorm.
pub fn olmoe_params() -> QwenMoeParams {
    base(QwenMoeArch::Olmoe, 0x01E_0001)
}

/// Qwen3-MoE GPTQ (sym, g128, desc_act false, v1 zeros). moe_inter 256 so
/// down_proj has K=256 -> 2 groups. Attention q/k/v/o and every expert proj
/// are GPTQ; router, norms, embed and lm_head are dense F16.
pub fn qwen3_moe_gptq_params() -> QwenMoeParams {
    QwenMoeParams {
        moe_inter: 256,
        gptq: Some(GptqSpec { group_size: 128, sym: true, v1_zeros: true }),
        ..qwen3_moe_params()
    }
}

/// Qwen3-MoE with top_k 2 and a router skewed to experts {0,1,2}.
pub fn qwen3_moe_skewed_params() -> QwenMoeParams {
    QwenMoeParams { top_k: 2, skewed: true, seed: 0x0E3_5CE4, ..qwen3_moe_params() }
}

impl QwenMoeParams {
    pub fn is_moe_layer(&self, i: usize) -> bool {
        self.num_experts > 0 && !self.mlp_only_layers.contains(&i)
    }
    fn validate(&self) -> Result<()> {
        let bad = |m: &str| Err(candle_core::Error::Msg(format!("QwenMoeParams: {m}: {self:?}")));
        if self.num_heads % self.num_kv_heads != 0 || self.top_k > self.num_experts {
            return bad("heads/top_k");
        }
        if self.arch == QwenMoeArch::Olmoe && self.hidden != self.num_heads * self.head_dim {
            return bad("OLMoE derives head_dim from hidden / num_heads");
        }
        if self.arch == QwenMoeArch::Qwen2Moe && self.hidden != self.num_heads * self.head_dim {
            return bad("Qwen2-MoE derives head_dim from hidden / num_heads");
        }
        if self.shared_inter > 0 && self.arch != QwenMoeArch::Qwen2Moe {
            return bad("only Qwen2-MoE has a shared expert");
        }
        if self.skewed && self.num_experts <= SKEW_COLD {
            return bad("skewed needs 16 experts");
        }
        if let Some(g) = self.gptq {
            if !g.sym || !g.v1_zeros {
                return bad("only sym + v1 GPTQ fixtures are supported");
            }
        }
        Ok(())
    }
}

/// One generated model: dense F32 weights plus the names that are GPTQ'd.
struct Built {
    w: WeightBuilder,
    quantized: Vec<String>,
}

fn build(p: &QwenMoeParams) -> Result<Built> {
    p.validate()?;
    let (h, s) = (p.hidden, WEIGHT_SCALE);
    let jit = 0.2;
    let (nh, nkv, hd) = (p.num_heads, p.num_kv_heads, p.head_dim);
    let mut w = WeightBuilder::new(p.seed);
    let mut quantized = Vec::new();

    w.rand("model.embed_tokens.weight", &[VOCAB, h], s);
    w.norm("model.norm.weight", h, jit);
    w.rand("lm_head.weight", &[VOCAB, h], s);
    w.scale("lm_head.weight", PEAKED_LM_HEAD);

    for i in 0..p.num_layers {
        let l = format!("model.layers.{i}");
        w.norm(&format!("{l}.input_layernorm.weight"), h, jit);
        w.norm(&format!("{l}.post_attention_layernorm.weight"), h, jit);
        let a = format!("{l}.self_attn");
        for (proj, out, inp) in
            [("q_proj", nh * hd, h), ("k_proj", nkv * hd, h), ("v_proj", nkv * hd, h), ("o_proj", h, nh * hd)]
        {
            let name = format!("{a}.{proj}.weight");
            w.rand(&name, &[out, inp], s);
            quantized.push(name);
            if p.arch == QwenMoeArch::Qwen2Moe && proj != "o_proj" {
                w.rand(&format!("{a}.{proj}.bias"), &[out], 0.2);
            }
        }
        match p.arch {
            QwenMoeArch::Qwen2Moe => {}
            QwenMoeArch::Qwen3Moe => {
                w.norm(&format!("{a}.q_norm.weight"), hd, 0.3);
                w.norm(&format!("{a}.k_norm.weight"), hd, 0.3);
            }
            QwenMoeArch::Olmoe => {
                w.norm(&format!("{a}.q_norm.weight"), nh * hd, 0.3);
                w.norm(&format!("{a}.k_norm.weight"), nkv * hd, 0.3);
            }
        }

        let m = format!("{l}.mlp");
        if !p.is_moe_layer(i) {
            w.rand(&format!("{m}.gate_proj.weight"), &[p.dense_inter, h], s);
            w.rand(&format!("{m}.up_proj.weight"), &[p.dense_inter, h], s);
            w.rand(&format!("{m}.down_proj.weight"), &[h, p.dense_inter], s);
            continue;
        }
        w.rand(&format!("{m}.gate.weight"), &[p.num_experts, h], s);
        for e in 0..p.num_experts {
            let ep = format!("{m}.experts.{e}");
            for (proj, shape) in
                [("gate_proj", [p.moe_inter, h]), ("up_proj", [p.moe_inter, h]), ("down_proj", [h, p.moe_inter])]
            {
                let name = format!("{ep}.{proj}.weight");
                w.rand(&name, &shape, s);
                quantized.push(name);
            }
        }
        if p.shared_inter > 0 {
            let sp = format!("{m}.shared_expert");
            w.rand(&format!("{sp}.gate_proj.weight"), &[p.shared_inter, h], s);
            w.rand(&format!("{sp}.up_proj.weight"), &[p.shared_inter, h], s);
            w.rand(&format!("{sp}.down_proj.weight"), &[h, p.shared_inter], s);
            w.rand(&format!("{m}.shared_expert_gate.weight"), &[1, h], 0.2);
        }
    }

    if p.skewed {
        skew(&mut w, p);
    }
    if p.gptq.is_none() {
        quantized.clear();
    }
    Ok(Built { w, quantized })
}

/// Hidden dim 0 carries a constant on every token (embedding value
/// `SKEW_DIM0`; row 0 of every output projection is zeroed so it persists),
/// hot router rows read it with `+SKEW_HOT_W`, the cold row is
/// zeroed and reads it negatively, every other row ignores it.
fn skew(w: &mut WeightBuilder, p: &QwenMoeParams) {
    let h = p.hidden;
    {
        let emb = w.data_mut("model.embed_tokens.weight");
        for r in 0..VOCAB {
            emb[r * h] = SKEW_DIM0;
        }
    }
    for i in 0..p.num_layers {
        // Nothing but the embedding writes dim 0, so it stays constant through
        // the residual stream (otherwise attention output erodes the skew).
        let l = format!("model.layers.{i}");
        w.zero_row(&format!("{l}.self_attn.o_proj.weight"), 0);
        if !p.is_moe_layer(i) {
            w.zero_row(&format!("{l}.mlp.down_proj.weight"), 0);
            continue;
        }
        for e in 0..p.num_experts {
            w.zero_row(&format!("{l}.mlp.experts.{e}.down_proj.weight"), 0);
        }
        if p.shared_inter > 0 {
            w.zero_row(&format!("{l}.mlp.shared_expert.down_proj.weight"), 0);
        }
        let router = w.data_mut(&format!("{l}.mlp.gate.weight"));
        for e in 0..p.num_experts {
            let row = &mut router[e * h..(e + 1) * h];
            if e == SKEW_COLD {
                row.iter_mut().for_each(|x| *x = 0.0);
                row[0] = -1.0;
            } else if SKEW_HOT.contains(&e) {
                row[0] = SKEW_HOT_W;
            } else {
                row[0] = 0.0;
            }
        }
    }
}

/// Result of symmetric GPTQ quantization of one `[out, in]` weight.
pub(crate) struct SymGptq {
    /// `[in/8, out]` packed nibbles (bits[3:0] = row 8p, ...).
    pub qweight: Vec<u32>,
    /// `[in/g, out]` F16 scales.
    pub scales: Vec<f16>,
    /// `[in/g, out/8]` packed STORED zeros (v1: 7 for true zero 8).
    pub qzeros_v1: Vec<u32>,
    /// `[in]` sequential group index.
    pub g_idx: Vec<i32>,
    /// Exact dequantized `[out, in]` (true zero 8).
    pub dequant: Vec<f32>,
    /// Unpacked `[in, out]` nibbles (the AWQ variant repacks these).
    pub q: Vec<u8>,
}

/// Symmetric 4-bit GPTQ: per (group, out column) `scale = max|w| / 7`,
/// `q = clamp(round(w / scale) + 8, 0, 15)`, true zero 8.
pub(crate) fn quantize_sym(w: &[f32], out: usize, inp: usize, g: usize) -> Result<SymGptq> {
    if inp % g != 0 || inp % 8 != 0 || out % 8 != 0 {
        return Err(candle_core::Error::Msg(format!("quantize_sym: bad dims out={out} in={inp} g={g}")));
    }
    let ng = inp / g;
    let mut scales = vec![f16::ZERO; ng * out];
    let mut q = vec![0u8; inp * out]; // [in, out]
    let mut dequant = vec![0f32; out * inp];
    for o in 0..out {
        for gi in 0..ng {
            let cols = gi * g..(gi + 1) * g;
            let amax = w[o * inp + cols.start..o * inp + cols.end].iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc = f16::from_f32(if amax > 0.0 { amax / 7.0 } else { 1.0 });
            scales[gi * out + o] = sc;
            let scf = sc.to_f32();
            for c in cols {
                let qi = ((w[o * inp + c] / scf).round() + 8.0).clamp(0.0, 15.0) as u8;
                q[c * out + o] = qi;
                dequant[o * inp + c] = (qi as f32 - 8.0) * scf;
            }
        }
    }
    let mut qweight = vec![0u32; inp / 8 * out];
    for pr in 0..inp / 8 {
        for o in 0..out {
            let mut v = 0u32;
            for b in 0..8 {
                v |= ((q[(pr * 8 + b) * out + o] & 0xF) as u32) << (4 * b);
            }
            qweight[pr * out + o] = v;
        }
    }
    // Stored v1 zero = true zero - 1 = 7 in every nibble.
    let qzeros_v1 = vec![0x7777_7777u32; ng * (out / 8)];
    let g_idx = (0..inp).map(|i| (i / g) as i32).collect();
    Ok(SymGptq { qweight, scales, qzeros_v1, g_idx, dequant, q })
}

/// AutoAWQ GEMM packing, written independently of the loader and following
/// AutoAWQ's `WQLinear_GEMM.from_linear`: `qweight[:, c] |= q[:, 8c +
/// order_map[i]] << 4i`, same for zeros. `q` is `[rows, n]`; the result is
/// `[rows, n/8]` int32.
pub(crate) fn autoawq_pack(q: &[u8], rows: usize, n: usize) -> Vec<i32> {
    const ORDER_MAP: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut out = vec![0i32; rows * n / 8];
    for r in 0..rows {
        for c in 0..n / 8 {
            let mut v = 0u32;
            for (i, &o) in ORDER_MAP.iter().enumerate() {
                v |= (q[r * n + 8 * c + o] as u32 & 0xF) << (4 * i);
            }
            out[r * n / 8 + c] = v as i32;
        }
    }
    out
}

fn i32_tensor(v: &[u32], shape: &[usize]) -> Result<Tensor> {
    let v: Vec<i32> = v.iter().map(|&x| x as i32).collect();
    Tensor::from_vec(v, shape.to_vec(), &Device::Cpu)
}

fn config_json(p: &QwenMoeParams, quantized: bool) -> String {
    let mut c = serde_json::json!({
        "hidden_size": p.hidden,
        "num_attention_heads": p.num_heads,
        "num_key_value_heads": p.num_kv_heads,
        "num_hidden_layers": p.num_layers,
        "vocab_size": VOCAB,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": MAX_POS,
        "num_experts": p.num_experts,
        "num_experts_per_tok": p.top_k,
        "norm_topk_prob": p.norm_topk_prob,
        "tie_word_embeddings": false,
        "torch_dtype": if quantized { "float16" } else { "float32" },
        "bos_token_id": 2,
        "eos_token_id": 0
    });
    let m = c.as_object_mut().unwrap();
    let mut set = |k: &str, v: serde_json::Value| {
        m.insert(k.to_string(), v);
    };
    match p.arch {
        QwenMoeArch::Qwen2Moe | QwenMoeArch::Qwen3Moe => {
            let q2 = p.arch == QwenMoeArch::Qwen2Moe;
            set("architectures", serde_json::json!([if q2 { "Qwen2MoeForCausalLM" } else { "Qwen3MoeForCausalLM" }]));
            set("model_type", serde_json::json!(if q2 { "qwen2_moe" } else { "qwen3_moe" }));
            set("intermediate_size", p.dense_inter.into());
            set("moe_intermediate_size", p.moe_inter.into());
            set("decoder_sparse_step", 1.into());
            set("mlp_only_layers", serde_json::json!(p.mlp_only_layers));
            set("use_sliding_window", false.into());
            if q2 {
                set("shared_expert_intermediate_size", p.shared_inter.into());
            } else {
                set("head_dim", p.head_dim.into());
                set("attention_bias", false.into());
            }
        }
        QwenMoeArch::Olmoe => {
            set("architectures", serde_json::json!(["OlmoeForCausalLM"]));
            set("model_type", "olmoe".into());
            set("intermediate_size", p.moe_inter.into());
            set("attention_bias", false.into());
            set("clip_qkv", serde_json::Value::Null);
            set("pad_token_id", serde_json::Value::Null);
        }
    }
    if quantized {
        set("quantization_config", quantize_config(p));
    }
    c.to_string()
}

fn quantize_config(p: &QwenMoeParams) -> serde_json::Value {
    let g = p.gptq.expect("gptq params");
    serde_json::json!({
        "quant_method": "gptq",
        "bits": 4,
        "group_size": g.group_size,
        "desc_act": false,
        "sym": g.sym,
        "checkpoint_format": "gptq"
    })
}

fn spec(p: &QwenMoeParams) -> TinyMoeSpec {
    TinyMoeSpec {
        hidden: p.hidden,
        num_layers: p.num_layers,
        num_heads: p.num_heads,
        n_routed_experts: p.num_experts,
        num_experts_per_tok: p.top_k,
        vocab_size: VOCAB,
        max_position_embeddings: MAX_POS,
        eos_token_id: 0,
    }
}

/// Write the fixture. With `p.gptq` set this is the GPTQ checkpoint
/// (qweight/qzeros/g_idx I32, scales F16, everything else F16).
pub fn write_tiny_qwen_moe(dir: &Path, p: &QwenMoeParams) -> Result<TinyMoeSpec> {
    std::fs::create_dir_all(dir)?;
    let Built { w, quantized } = build(p)?;
    let tensors = match p.gptq {
        None => w.into_tensors()?,
        Some(g) => {
            let mut out = HashMap::new();
            for (name, (v, shape)) in w.tensors {
                if quantized.contains(&name) {
                    let prefix = name.strip_suffix(".weight").unwrap();
                    let (o, i) = (shape[0], shape[1]);
                    let qg = quantize_sym(&v, o, i, g.group_size)?;
                    let ng = i / g.group_size;
                    out.insert(format!("{prefix}.qweight"), i32_tensor(&qg.qweight, &[i / 8, o])?);
                    out.insert(format!("{prefix}.qzeros"), i32_tensor(&qg.qzeros_v1, &[ng, o / 8])?);
                    out.insert(format!("{prefix}.scales"), Tensor::from_vec(qg.scales, vec![ng, o], &Device::Cpu)?);
                    out.insert(format!("{prefix}.g_idx"), Tensor::from_vec(qg.g_idx, vec![i], &Device::Cpu)?);
                } else {
                    out.insert(name, Tensor::from_vec(v, shape, &Device::Cpu)?.to_dtype(DType::F16)?);
                }
            }
            std::fs::write(dir.join("quantize_config.json"), quantize_config(p).to_string())?;
            out
        }
    };
    candle_core::safetensors::save(&tensors, dir.join("model.safetensors"))?;
    std::fs::write(dir.join("config.json"), config_json(p, p.gptq.is_some()))?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;
    Ok(spec(p))
}

/// AutoAWQ (GEMM, zero_point) checkpoint of the GPTQ variant `p`: the SAME
/// symmetric 4-bit quantization (`quantize_sym`, true zero 8, F16 scales), but
/// stored the way AutoAWQ stores it: `qweight [in, out/8]` and `qzeros
/// [in/g, out/8]` packed along the output dim in AutoAWQ nibble order, true
/// zeros (no v1 offset), no `g_idx`, `quant_method: awq`. AWQ dequantizes
/// `(q - z) * s`, so the weights equal the GPTQ variant's exactly and the
/// golden is `qwen3_moe_gptq_dense_twin`.
pub fn write_tiny_qwen_moe_awq(dir: &Path, p: &QwenMoeParams) -> Result<TinyMoeSpec> {
    let g = p.gptq.ok_or_else(|| candle_core::Error::Msg("write_tiny_qwen_moe_awq needs a GPTQ variant".into()))?;
    std::fs::create_dir_all(dir)?;
    let Built { w, quantized } = build(p)?;
    let mut out = HashMap::new();
    for (name, (v, shape)) in w.tensors {
        if quantized.contains(&name) {
            let prefix = name.strip_suffix(".weight").unwrap();
            let (o, i) = (shape[0], shape[1]);
            let qg = quantize_sym(&v, o, i, g.group_size)?;
            let ng = i / g.group_size;
            let zeros = vec![8u8; ng * o];
            let qw = autoawq_pack(&qg.q, i, o);
            let qz = autoawq_pack(&zeros, ng, o);
            out.insert(format!("{prefix}.qweight"), Tensor::from_vec(qw, vec![i, o / 8], &Device::Cpu)?);
            out.insert(format!("{prefix}.qzeros"), Tensor::from_vec(qz, vec![ng, o / 8], &Device::Cpu)?);
            out.insert(format!("{prefix}.scales"), Tensor::from_vec(qg.scales, vec![ng, o], &Device::Cpu)?);
        } else {
            out.insert(name, Tensor::from_vec(v, shape, &Device::Cpu)?.to_dtype(DType::F16)?);
        }
    }
    let qcfg = awq_config(g.group_size);
    std::fs::write(dir.join("quantize_config.json"), qcfg.to_string())?;
    candle_core::safetensors::save(&out, dir.join("model.safetensors"))?;
    let mut cfg: serde_json::Value = serde_json::from_str(&config_json(p, true)).expect("config json");
    cfg["quantization_config"] = qcfg;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;
    Ok(spec(p))
}

fn awq_config(group_size: usize) -> serde_json::Value {
    serde_json::json!({
        "quant_method": "awq",
        "bits": 4,
        "group_size": group_size,
        "zero_point": true,
        "version": "gemm"
    })
}

/// GPTQ variant only: the same model with every quantized weight replaced by
/// its exact dequantized F32 matrix and every dense tensor rounded through F16
/// (what the GPTQ checkpoint stores), saved as F32 with no quantization_config.
/// This is the HF golden source for the GPTQ fixture.
pub fn write_dense_twin(dir: &Path, p: &QwenMoeParams) -> Result<()> {
    let g = p.gptq.ok_or_else(|| candle_core::Error::Msg("write_dense_twin needs a GPTQ variant".into()))?;
    std::fs::create_dir_all(dir)?;
    let Built { w, quantized } = build(p)?;
    let mut out = HashMap::new();
    for (name, (v, shape)) in w.tensors {
        let v = if quantized.contains(&name) {
            quantize_sym(&v, shape[0], shape[1], g.group_size)?.dequant
        } else {
            v.into_iter().map(|x| f16::from_f32(x).to_f32()).collect()
        };
        out.insert(name, Tensor::from_vec(v, shape, &Device::Cpu)?);
    }
    candle_core::safetensors::save(&out, dir.join("model.safetensors"))?;
    std::fs::write(dir.join("config.json"), config_json(p, false))?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::quantization::GptqLinear;
    use crate::serving::testing::tiny_moe::sha256_file;

    fn read_st(dir: &Path) -> HashMap<String, Tensor> {
        candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap()
    }

    fn all() -> Vec<(&'static str, QwenMoeParams)> {
        vec![
            ("qwen2_moe", qwen2_moe_params()),
            ("qwen3_moe", qwen3_moe_params()),
            ("olmoe", olmoe_params()),
            ("qwen3_moe_gptq", qwen3_moe_gptq_params()),
            ("qwen3_moe_skewed", qwen3_moe_skewed_params()),
        ]
    }

    #[test]
    fn qwen_variants_deterministic_with_expected_keys() {
        for (name, p) in all() {
            let a = tempfile::tempdir().unwrap();
            let b = tempfile::tempdir().unwrap();
            write_tiny_qwen_moe(a.path(), &p).unwrap();
            write_tiny_qwen_moe(b.path(), &p).unwrap();
            assert_eq!(
                sha256_file(&a.path().join("model.safetensors")).unwrap(),
                sha256_file(&b.path().join("model.safetensors")).unwrap(),
                "{name}"
            );
            let st = read_st(a.path());
            let q = p.gptq.is_some();
            let wsuf = if q { "qweight" } else { "weight" };
            let a0 = "model.layers.0.self_attn";
            let (nh, nkv, hd, h) = (p.num_heads, p.num_kv_heads, p.head_dim, p.hidden);
            if q {
                assert_eq!(st[&format!("{a0}.q_proj.qweight")].dims(), &[h / 8, nh * hd]);
                assert_eq!(st[&format!("{a0}.k_proj.qweight")].dtype(), DType::I32);
                assert_eq!(st[&format!("{a0}.k_proj.scales")].dtype(), DType::F16);
                assert_eq!(st["model.layers.0.mlp.gate.weight"].dtype(), DType::F16);
                assert_eq!(st["model.embed_tokens.weight"].dtype(), DType::F16);
                assert_eq!(st["model.layers.0.mlp.experts.3.down_proj.scales"].dims(), &[2, h]);
                assert!(!st.contains_key(&format!("{a0}.q_proj.weight")));
                assert!(a.path().join("quantize_config.json").exists());
            } else {
                assert_eq!(st[&format!("{a0}.q_proj.weight")].dims(), &[nh * hd, h]);
                assert_eq!(st[&format!("{a0}.k_proj.weight")].dims(), &[nkv * hd, h]);
                assert_eq!(st[&format!("{a0}.o_proj.weight")].dims(), &[h, nh * hd]);
                assert!(st.values().all(|t| t.dtype() == DType::F32), "{name}");
            }
            let has_bias = st.contains_key(&format!("{a0}.q_proj.bias"));
            assert_eq!(has_bias, p.arch == QwenMoeArch::Qwen2Moe, "{name}");
            match p.arch {
                QwenMoeArch::Qwen2Moe => assert!(!st.contains_key(&format!("{a0}.q_norm.weight"))),
                QwenMoeArch::Qwen3Moe => {
                    assert_eq!(st[&format!("{a0}.q_norm.weight")].dims(), &[hd]);
                    assert_eq!(st[&format!("{a0}.k_norm.weight")].dims(), &[hd]);
                }
                QwenMoeArch::Olmoe => {
                    assert_eq!(st[&format!("{a0}.q_norm.weight")].dims(), &[nh * hd]);
                    assert_eq!(st[&format!("{a0}.k_norm.weight")].dims(), &[nkv * hd]);
                }
            }
            for i in 0..p.num_layers {
                let m = format!("model.layers.{i}.mlp");
                if p.is_moe_layer(i) {
                    assert_eq!(st[&format!("{m}.gate.weight")].dims(), &[p.num_experts, h]);
                    let last = p.num_experts - 1;
                    assert!(st.contains_key(&format!("{m}.experts.{last}.up_proj.{wsuf}")), "{name} {m}");
                    assert_eq!(st.contains_key(&format!("{m}.shared_expert.gate_proj.weight")), p.shared_inter > 0);
                    if p.shared_inter > 0 {
                        assert_eq!(st[&format!("{m}.shared_expert_gate.weight")].dims(), &[1, h]);
                        assert_eq!(st[&format!("{m}.shared_expert.down_proj.weight")].dims(), &[h, p.shared_inter]);
                    }
                } else {
                    assert_eq!(st[&format!("{m}.gate_proj.weight")].dims(), &[p.dense_inter, h]);
                    assert!(!st.contains_key(&format!("{m}.gate.weight")));
                }
            }
            let cfg: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(a.path().join("config.json")).unwrap()).unwrap();
            assert_eq!(cfg["num_experts"], p.num_experts);
            assert_eq!(cfg["num_experts_per_tok"], p.top_k);
            assert_eq!(cfg.get("quantization_config").is_some(), q);
        }
    }

    #[test]
    fn qwen2_moe_has_dense_mlp_only_layer() {
        let p = qwen2_moe_params();
        assert!(p.is_moe_layer(0) && p.is_moe_layer(1) && !p.is_moe_layer(2));
    }

    #[test]
    fn dense_twin_deterministic_and_matches_gptq_dequant() {
        let p = qwen3_moe_gptq_params();
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        write_dense_twin(a.path(), &p).unwrap();
        write_dense_twin(b.path(), &p).unwrap();
        assert_eq!(
            sha256_file(&a.path().join("model.safetensors")).unwrap(),
            sha256_file(&b.path().join("model.safetensors")).unwrap()
        );
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(a.path().join("config.json")).unwrap()).unwrap();
        assert!(cfg.get("quantization_config").is_none());
        assert_eq!(cfg["torch_dtype"], "float32");
        assert!(write_dense_twin(a.path(), &qwen3_moe_params()).is_err());

        // The twin's weights equal GptqLinear's dequant of the GPTQ dir (after
        // the loader's v1 +1 zero fix) bit for bit.
        let q = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe(q.path(), &p).unwrap();
        let qs = read_st(q.path());
        let ts = read_st(a.path());
        use crate::serving::safetensors_loader::{gptq_zeros_add_one, packed_to_u32};
        for prefix in [
            "model.layers.0.self_attn.k_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.2.mlp.experts.7.down_proj",
            "model.layers.0.mlp.experts.0.gate_proj",
        ] {
            let qw = packed_to_u32(qs[&format!("{prefix}.qweight")].clone()).unwrap();
            let qz = packed_to_u32(gptq_zeros_add_one(&qs[&format!("{prefix}.qzeros")]).unwrap()).unwrap();
            let sc = qs[&format!("{prefix}.scales")].clone();
            let gl = GptqLinear::from_parts(qw, sc, qz, None, 128).unwrap();
            let deq: Vec<f32> = gl.dequantize(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let twin: Vec<f32> = ts[&format!("{prefix}.weight")].flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(deq, twin, "{prefix}");
        }
        // Dense tensors are the F16 values widened.
        let r16: Vec<f32> = qs["model.layers.1.mlp.gate.weight"].to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let r32: Vec<f32> = ts["model.layers.1.mlp.gate.weight"].flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(r16, r32);
    }

    /// The AutoAWQ fixture loads through the real AWQ loader path
    /// (`load_proj_auto` -> AutoAWQ GEMM detection -> `awq_to_gptq_layout`)
    /// and dequantizes to the GPTQ dense twin bit for bit, so the twin's HF
    /// golden is also the AWQ fixture's golden.
    #[test]
    fn awq_fixture_matches_dense_twin() {
        use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};
        use crate::serving::safetensors_loader::load_proj_auto;
        let p = qwen3_moe_gptq_params();
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe_awq(a.path(), &p).unwrap();
        write_tiny_qwen_moe_awq(b.path(), &p).unwrap();
        assert_eq!(
            sha256_file(&a.path().join("model.safetensors")).unwrap(),
            sha256_file(&b.path().join("model.safetensors")).unwrap()
        );
        assert!(write_tiny_qwen_moe_awq(a.path(), &qwen3_moe_params()).is_err());
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(a.path().join("config.json")).unwrap()).unwrap();
        assert_eq!(cfg["quantization_config"]["quant_method"], "awq");
        assert_eq!(cfg["quantization_config"]["version"], "gemm");
        let qs = read_st(a.path());
        let h = p.hidden;
        // AutoAWQ GEMM layout: [K, N/8] along the output dim, no g_idx.
        assert_eq!(qs["model.layers.0.self_attn.k_proj.qweight"].dims(), &[h, p.num_kv_heads * p.head_dim / 8]);
        assert_eq!(qs["model.layers.0.mlp.experts.3.down_proj.qweight"].dims(), &[p.moe_inter, h / 8]);
        assert_eq!(qs["model.layers.0.mlp.experts.3.down_proj.qzeros"].dims(), &[2, h / 8]);
        assert!(!qs.keys().any(|k| k.ends_with(".g_idx")));

        let t = tempfile::tempdir().unwrap();
        write_dense_twin(t.path(), &p).unwrap();
        let ts = read_st(t.path());
        for prefix in [
            "model.layers.0.self_attn.k_proj",
            "model.layers.1.self_attn.o_proj",
            "model.layers.2.mlp.experts.7.down_proj",
            "model.layers.0.mlp.experts.0.gate_proj",
        ] {
            let l = load_proj_auto(&qs, prefix, &Device::Cpu, QuantizationMethod::Awq, DType::F32).unwrap();
            let MaybeQuantizedLinear::Awq(awq) = &l else { panic!("{prefix}: AWQ expected") };
            let deq: Vec<f32> = awq.dequantize(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
            let twin: Vec<f32> = ts[&format!("{prefix}.weight")].flatten_all().unwrap().to_vec1().unwrap();
            assert_eq!(deq, twin, "{prefix}");
        }
    }

    #[test]
    fn gptq_fixture_is_symmetric() {
        let p = qwen3_moe_gptq_params();
        let d = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe(d.path(), &p).unwrap();
        let qc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.path().join("quantize_config.json")).unwrap()).unwrap();
        assert_eq!(qc["sym"], true);
        assert_eq!(qc["desc_act"], false);
        assert_eq!(qc["group_size"], 128);
        assert_eq!(qc["bits"], 4);
        assert_eq!(qc["checkpoint_format"], "gptq");
        let st = read_st(d.path());
        let mut nq = 0;
        for (k, t) in &st {
            if k.ends_with(".qzeros") {
                nq += 1;
                assert_eq!(t.dtype(), DType::I32);
                let v: Vec<i32> = t.flatten_all().unwrap().to_vec1().unwrap();
                for x in v {
                    for b in 0..8 {
                        assert_eq!(((x as u32) >> (4 * b)) & 0xF, 7, "{k}: stored v1 zero must be 7");
                    }
                }
            }
            if k.ends_with(".g_idx") {
                let v: Vec<i32> = t.flatten_all().unwrap().to_vec1().unwrap();
                assert!(v.iter().enumerate().all(|(i, &g)| g == (i / 128) as i32), "{k}");
            }
        }
        // 3 layers x (4 attn + 16 experts x 3).
        assert_eq!(nq, 3 * (4 + 16 * 3));

        // q = 8 dequantizes to exactly 0 (true zero 8) via GptqLinear.
        let (o, i) = (8, 128);
        let mut w: Vec<f32> = (0..o * i).map(|k| ((k * 37 % 11) as f32 - 5.0) * 0.01).collect();
        w[0] = 0.0;
        let qg = quantize_sym(&w, o, i, 128).unwrap();
        assert_eq!(qg.qweight[0] & 0xF, 8);
        let qw = Tensor::from_vec(qg.qweight.clone(), (i / 8, o), &Device::Cpu).unwrap();
        let true_z: Vec<u32> = qg.qzeros_v1.iter().map(|z| z + 0x1111_1111).collect();
        let qz = Tensor::from_vec(true_z, (1, o / 8), &Device::Cpu).unwrap();
        let sc = Tensor::from_vec(qg.scales.clone(), (1, o), &Device::Cpu).unwrap();
        let gl = GptqLinear::from_parts(qw, sc, qz, None, 128).unwrap();
        let deq: Vec<f32> = gl.dequantize(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(deq[0], 0.0);
        assert_eq!(deq, qg.dequant);
        // Symmetric: the max-magnitude weight in each group lands on 1 or 15.
        let max_err = w.iter().zip(&qg.dequant).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 0.05 / 7.0, "{max_err}");
    }

    #[test]
    fn skewed_router_concentrates_on_hot_set() {
        let p = qwen3_moe_skewed_params();
        let d = tempfile::tempdir().unwrap();
        write_tiny_qwen_moe(d.path(), &p).unwrap();
        let st = read_st(d.path());
        let h = p.hidden;
        let flat = |k: &str| -> Vec<f32> { st[k].flatten_all().unwrap().to_vec1().unwrap() };
        let emb = flat("model.embed_tokens.weight");
        let mut rng = super::super::tiny_moe::Xorshift(0xC0FFEE);
        let toks: Vec<usize> = (0..64).map(|_| 8 + (rng.next() % 64) as usize).collect();
        for layer in 0..p.num_layers {
            let ln = flat(&format!("model.layers.{layer}.post_attention_layernorm.weight"));
            let router = flat(&format!("model.layers.{layer}.mlp.gate.weight"));
            let mut counts = vec![0usize; p.num_experts];
            for &t in &toks {
                let x = &emb[t * h..(t + 1) * h];
                let ms = x.iter().map(|v| v * v).sum::<f32>() / h as f32;
                let r = 1.0 / (ms + 1e-6).sqrt();
                let xn: Vec<f32> = x.iter().zip(&ln).map(|(v, g)| v * r * g).collect();
                let lg: Vec<f32> = router.chunks(h).map(|row| row.iter().zip(&xn).map(|(a, b)| a * b).sum()).collect();
                let mut order: Vec<usize> = (0..p.num_experts).collect();
                order.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
                for &e in &order[..p.top_k] {
                    counts[e] += 1;
                }
            }
            let slots = toks.len() * p.top_k;
            let hot: usize = SKEW_HOT.iter().map(|&e| counts[e]).sum();
            let frac = hot as f64 / slots as f64;
            eprintln!("layer {layer}: hot fraction {frac:.3} counts {counts:?}");
            assert!(frac >= 0.90, "layer {layer}: hot fraction {frac} counts {counts:?}");
            assert_eq!(counts[SKEW_COLD], 0, "layer {layer}: cold expert selected");
        }
    }
}
