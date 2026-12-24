//! Tiny `qwen3moe` GGUF fixture (llama.cpp tensor names, candle
//! `quantized_qwen3_moe.rs` metadata keys) written with `gguf_file::write`,
//! plus an HF Qwen3-MoE safetensors twin holding the exact dequantized values
//! of the same QTensors.
//!
//! Variants:
//! - [`FixtureVariant::QuantMix`] (default): experts layer 0 `(Q4_K, Q4_K,
//!   Q6_K)`, layer 1 `(Q8_0, Q8_0, Q8_0)`; attention, `token_embd` and
//!   `output` Q8_0; router and norms F32 (norms jittered). Registry and Metal
//!   tests.
//! - [`FixtureVariant::AllF32`]: every tensor F32. Exact loader-vs-twin test
//!   and the cross-device arms of 21-03.
//! - [`FixtureVariant::DenseFfn`]: `expert_count = 0`, dense
//!   `blk.{i}.ffn_{gate,up,down}.weight` and `feed_forward_length`, no
//!   `_exps` / `ffn_gate_inp` tensors. candle's `GGUFQWenMoE` takes its
//!   `MoeOrMlp::Mlp` path for it (the only path that runs on CPU: candle's
//!   `moe_gemm_gguf` is CUDA-only), for the engine.rs CPU regression in 21-03.
//!   The serving MoE loader refuses it.

use std::path::{Path, PathBuf};

use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{DType, Device, Result, Tensor};

use super::tiny_moe::{tokenizer_json, Xorshift, MAX_POS, PEAKED_LM_HEAD, VOCAB, WEIGHT_SCALE};
use crate::serving::models::moe::ExecutorChoice;
use crate::serving::models::qwen_moe::SafetensorsQwenMoeModel;
use crate::serving::models::ModelRunner;
use crate::serving::quantization::QuantizationMethod;

/// Which tensors are quantized and whether layers are MoE (see module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FixtureVariant {
    #[default]
    QuantMix,
    AllF32,
    DenseFfn,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TinyQwen3MoeGgufParams {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub top_k: usize,
    /// Expert width (`expert_feed_forward_length`); also the dense width of
    /// the DenseFfn variant (`feed_forward_length`).
    pub expert_ff: usize,
    pub rope_theta: f32,
    /// Written as `qwen3moe.expert_shared_feed_forward_length` (Qwen3: 0).
    pub shared_expert_ff: usize,
    pub seed: u64,
    pub variant: FixtureVariant,
}

impl Default for TinyQwen3MoeGgufParams {
    fn default() -> Self {
        Self {
            layers: 2,
            hidden: 256,
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            experts: 8,
            top_k: 2,
            expert_ff: 256,
            rope_theta: 1e6,
            shared_expert_ff: 0,
            seed: 0x0E3_6601,
            variant: FixtureVariant::QuantMix,
        }
    }
}

impl TinyQwen3MoeGgufParams {
    pub fn with_variant(variant: FixtureVariant) -> Self {
        Self { variant, ..Self::default() }
    }

    fn expert_count(&self) -> usize {
        match self.variant {
            FixtureVariant::DenseFfn => 0,
            _ => self.experts,
        }
    }
}

/// What was written.
#[derive(Debug, Clone)]
pub struct TinyQwen3MoeGgufSpec {
    pub gguf_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub hidden: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    pub context_length: usize,
    pub rope_theta: f32,
}

/// GGUF name, quantized tensor.
type Named = Vec<(String, QTensor)>;

struct Gen {
    rng: Xorshift,
}

impl Gen {
    fn rand(&mut self, shape: &[usize], scale: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        Tensor::from_vec(self.rng.vec(n, scale), shape, &Device::Cpu)
    }
    /// `1 + jit * U(-1, 1)` (RMSNorm weights).
    fn norm(&mut self, n: usize, jit: f32) -> Result<Tensor> {
        let v: Vec<f32> = self.rng.vec(n, jit).into_iter().map(|x| 1.0 + x).collect();
        Tensor::from_vec(v, n, &Device::Cpu)
    }
}

fn q(t: &Tensor, dtype: GgmlDType) -> Result<QTensor> {
    QTensor::quantize(t, dtype)
}

/// Every tensor of the fixture, in GGUF names, quantized per variant.
fn build(p: &TinyQwen3MoeGgufParams) -> Result<Named> {
    let bad = |m: &str| Err(candle_core::Error::Msg(format!("TinyQwen3MoeGgufParams: {m}: {p:?}")));
    if p.heads % p.kv_heads != 0 || p.top_k > p.experts || p.hidden % 256 != 0 || p.expert_ff % 256 != 0 {
        return bad("heads/top_k/hidden/expert_ff (K-quants need multiples of 256)");
    }
    let (h, s, jit) = (p.hidden, WEIGHT_SCALE, 0.2);
    let (nh, nkv, hd, e, ff) = (p.heads, p.kv_heads, p.head_dim, p.experts, p.expert_ff);
    let f32_all = p.variant == FixtureVariant::AllF32;
    let dense = |d: GgmlDType| if f32_all { GgmlDType::F32 } else { d };
    let mut g = Gen { rng: Xorshift(p.seed) };
    let mut out: Named = Vec::new();

    out.push(("token_embd.weight".into(), q(&g.rand(&[VOCAB, h], s)?, dense(GgmlDType::Q8_0))?));
    out.push(("output_norm.weight".into(), q(&g.norm(h, jit)?, GgmlDType::F32)?));
    out.push(("output.weight".into(), q(&(g.rand(&[VOCAB, h], s)? * PEAKED_LM_HEAD as f64)?, dense(GgmlDType::Q8_0))?));

    for i in 0..p.layers {
        let b = format!("blk.{i}");
        out.push((format!("{b}.attn_norm.weight"), q(&g.norm(h, jit)?, GgmlDType::F32)?));
        out.push((format!("{b}.ffn_norm.weight"), q(&g.norm(h, jit)?, GgmlDType::F32)?));
        for (name, rows, cols) in [("attn_q", nh * hd, h), ("attn_k", nkv * hd, h), ("attn_v", nkv * hd, h), ("attn_output", h, nh * hd)]
        {
            out.push((format!("{b}.{name}.weight"), q(&g.rand(&[rows, cols], s)?, dense(GgmlDType::Q8_0))?));
        }
        out.push((format!("{b}.attn_q_norm.weight"), q(&g.norm(hd, 0.3)?, GgmlDType::F32)?));
        out.push((format!("{b}.attn_k_norm.weight"), q(&g.norm(hd, 0.3)?, GgmlDType::F32)?));

        if p.variant == FixtureVariant::DenseFfn {
            for (name, shape) in [("ffn_gate", [ff, h]), ("ffn_up", [ff, h]), ("ffn_down", [h, ff])] {
                out.push((format!("{b}.{name}.weight"), q(&g.rand(&shape, s)?, GgmlDType::Q8_0)?));
            }
            continue;
        }
        out.push((format!("{b}.ffn_gate_inp.weight"), q(&g.rand(&[e, h], s * 4.0)?, GgmlDType::F32)?));
        let (gt, ut, dt) = match (p.variant, i % 2) {
            (FixtureVariant::AllF32, _) => (GgmlDType::F32, GgmlDType::F32, GgmlDType::F32),
            (_, 0) => (GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q6K),
            _ => (GgmlDType::Q8_0, GgmlDType::Q8_0, GgmlDType::Q8_0),
        };
        out.push((format!("{b}.ffn_gate_exps.weight"), q(&g.rand(&[e, ff, h], s)?, gt)?));
        out.push((format!("{b}.ffn_up_exps.weight"), q(&g.rand(&[e, ff, h], s)?, ut)?));
        out.push((format!("{b}.ffn_down_exps.weight"), q(&g.rand(&[e, h, ff], s)?, dt)?));
    }
    Ok(out)
}

/// Every metadata key candle's `GGUFQWenMoE::from_gguf` reads (and the
/// serving loader's), so 21-03 can load the same file through engine.rs.
fn metadata(p: &TinyQwen3MoeGgufParams) -> Vec<(String, gguf_file::Value)> {
    use gguf_file::Value as V;
    let u = |v: usize| V::U32(v as u32);
    let a = "qwen3moe";
    let dense = p.variant == FixtureVariant::DenseFfn;
    let mut m = vec![
        ("general.architecture".to_string(), V::String(a.into())),
        ("general.name".to_string(), V::String(format!("tiny-qwen3moe-{:?}", p.variant))),
        (format!("{a}.block_count"), u(p.layers)),
        (format!("{a}.context_length"), u(MAX_POS)),
        (format!("{a}.embedding_length"), u(p.hidden)),
        (format!("{a}.attention.head_count"), u(p.heads)),
        (format!("{a}.attention.head_count_kv"), u(p.kv_heads)),
        (format!("{a}.attention.key_length"), u(p.head_dim)),
        (format!("{a}.attention.value_length"), u(p.head_dim)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), V::F32(1e-6)),
        (format!("{a}.rope.freq_base"), V::F32(p.rope_theta)),
        (format!("{a}.rope.dimension_count"), u(p.head_dim)),
        (format!("{a}.expert_count"), u(p.expert_count())),
        (format!("{a}.expert_used_count"), u(if dense { 0 } else { p.top_k })),
        (format!("{a}.expert_feed_forward_length"), u(if dense { 0 } else { p.expert_ff })),
        (format!("{a}.expert_shared_feed_forward_length"), u(p.shared_expert_ff)),
        ("tokenizer.ggml.bos_token_id".to_string(), V::U32(2)),
        ("tokenizer.ggml.eos_token_id".to_string(), V::U32(0)),
    ];
    if dense {
        m.push((format!("{a}.feed_forward_length"), u(p.expert_ff)));
    }
    m
}

fn spec(dir: &Path, p: &TinyQwen3MoeGgufParams) -> TinyQwen3MoeGgufSpec {
    TinyQwen3MoeGgufSpec {
        gguf_path: dir.join("model.gguf"),
        tokenizer_path: dir.join("tokenizer.json"),
        vocab_size: VOCAB,
        num_layers: p.layers,
        hidden: p.hidden,
        num_heads: p.heads,
        num_kv_heads: p.kv_heads,
        head_dim: p.head_dim,
        num_experts: p.expert_count(),
        top_k: p.top_k,
        expert_ff: p.expert_ff,
        context_length: MAX_POS,
        rope_theta: p.rope_theta,
    }
}

/// Write `dir/model.gguf` and `dir/tokenizer.json`.
pub fn write_tiny_qwen3moe_gguf(dir: &Path, p: &TinyQwen3MoeGgufParams) -> Result<TinyQwen3MoeGgufSpec> {
    std::fs::create_dir_all(dir)?;
    let tensors = build(p)?;
    let md = metadata(p);
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let t_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut f = std::fs::File::create(dir.join("model.gguf"))?;
    gguf_file::write(&mut f, &md_refs, &t_refs)?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;
    Ok(spec(dir, p))
}

/// HF name of a GGUF tensor (expert tensors are split by the caller).
fn hf_name(gguf: &str) -> String {
    match gguf {
        "token_embd.weight" => return "model.embed_tokens.weight".into(),
        "output_norm.weight" => return "model.norm.weight".into(),
        "output.weight" => return "lm_head.weight".into(),
        _ => {}
    }
    let rest = gguf.strip_prefix("blk.").expect("layer tensor");
    let (i, name) = rest.split_once('.').expect("blk.{i}.name");
    let l = format!("model.layers.{i}");
    let hf = match name {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        other => panic!("no HF name for {other}"),
    };
    format!("{l}.{hf}")
}

/// HF Qwen3-MoE checkpoint (`config.json`, `model.safetensors`,
/// `tokenizer.json`) holding the dequantized values of the SAME QTensors
/// [`write_tiny_qwen3moe_gguf`] writes for `p`.
pub fn write_safetensors_twin(dir: &Path, p: &TinyQwen3MoeGgufParams) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut out = std::collections::HashMap::new();
    for (name, qt) in build(p)? {
        let t = qt.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
        if let Some((prefix, proj)) = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
            .iter()
            .find_map(|x| name.strip_suffix(&format!(".{x}.weight")).map(|pre| (pre.to_string(), *x)))
        {
            let i = prefix.strip_prefix("blk.").unwrap();
            let hf = match proj {
                "ffn_gate_exps" => "gate_proj",
                "ffn_up_exps" => "up_proj",
                _ => "down_proj",
            };
            for e in 0..t.dim(0)? {
                out.insert(format!("model.layers.{i}.mlp.experts.{e}.{hf}.weight"), t.get(e)?.contiguous()?);
            }
        } else {
            out.insert(hf_name(&name), t);
        }
    }
    candle_core::safetensors::save(&out, dir.join("model.safetensors"))?;
    let cfg = serde_json::json!({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": p.hidden,
        "intermediate_size": p.expert_ff,
        "moe_intermediate_size": p.expert_ff,
        "num_attention_heads": p.heads,
        "num_key_value_heads": p.kv_heads,
        "head_dim": p.head_dim,
        "num_hidden_layers": p.layers,
        "vocab_size": VOCAB,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": p.rope_theta as f64,
        "max_position_embeddings": MAX_POS,
        "num_experts": p.expert_count(),
        "num_experts_per_tok": p.top_k,
        "norm_topk_prob": true,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "attention_bias": false,
        "use_sliding_window": false,
        "tie_word_embeddings": false,
        "torch_dtype": "float32",
        "bos_token_id": 2,
        "eos_token_id": 0
    });
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;
    Ok(())
}

/// Load the fixture GGUF through the serving qwen3moe loader with an
/// explicit executor choice (tests never set `CRABINFER_MOE_EXECUTOR`).
pub fn load_tiny_qwen3moe_gguf(path: &Path, device: &Device, choice: ExecutorChoice) -> Result<Box<dyn ModelRunner>> {
    Ok(Box::new(load_tiny_qwen3moe_gguf_model(path, device, choice)?))
}

/// [`load_tiny_qwen3moe_gguf`] returning the concrete model.
pub fn load_tiny_qwen3moe_gguf_model(path: &Path, device: &Device, choice: ExecutorChoice) -> Result<SafetensorsQwenMoeModel> {
    let mut f = std::fs::File::open(path)?;
    let ct = gguf_file::Content::read(&mut f)?;
    SafetensorsQwenMoeModel::from_gguf_with_choice(ct, &mut f, device, QuantizationMethod::None, choice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, RopeStyle, BLOCK_SIZE};
    use crate::serving::models::moe::ExecutorKind;
    use crate::serving::models::{load_model_from_gguf, ForwardContext};

    const NUM_BLOCKS: usize = 8;
    const PROMPT: [u32; 11] = [2, 14, 9, 21, 33, 17, 40, 8, 26, 12, 30];
    const DECODE_STEPS: usize = 4;

    fn grouped() -> ExecutorChoice {
        ExecutorChoice::Force(ExecutorKind::Grouped)
    }

    /// Prefill `PROMPT` (all rows), then `DECODE_STEPS` greedy steps through
    /// the paged cache. Returns (every logits row, greedy tokens).
    fn greedy(model: &dyn ModelRunner, dev: &Device) -> (Vec<Vec<f32>>, Vec<u32>) {
        let backend = detect_backend(Some(dev));
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(cfg.num_layers, NUM_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, dev)
            .unwrap();
        let blocks: Vec<i32> = (0..NUM_BLOCKS as i32).collect();
        let block_table = Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap();
        let run = |start: usize, ids: &[u32]| -> Vec<Vec<f32>> {
            let n = ids.len();
            let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
            let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
            let positions = Tensor::new(pos.as_slice(), dev).unwrap();
            let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
            let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
            let qsl = [0, n];
            let seq_lens = [start + n];
            let ctx = ForwardContext {
                positions: &positions,
                block_table: &block_table,
                slot_mapping: &slot_mapping,
                context_lens: &context_lens,
                query_start_loc: &qsl,
                seq_lens: &seq_lens,
                kv_caches: &kv,
                max_context_len: start + n,
                is_all_decode: n == 1 && start > 0,
                backend: backend.as_ref(),
                kv_quant: None,
                seq_ids: None,
                token_ids: None,
            };
            let ids_t = Tensor::new(ids, dev).unwrap();
            let logits = model.forward(&ids_t, &ctx).unwrap();
            logits.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec2().unwrap()
        };
        let argmax = |r: &[f32]| r.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0 as u32;
        let mut rows = run(0, &PROMPT);
        let mut tokens = vec![argmax(rows.last().unwrap())];
        for s in 0..DECODE_STEPS {
            let r = run(PROMPT.len() + s, &[*tokens.last().unwrap()]);
            tokens.push(argmax(&r[0]));
            rows.extend(r);
        }
        (rows, tokens)
    }

    fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0f32, f32::max)
    }

    fn argmaxes(rows: &[Vec<f32>]) -> Vec<usize> {
        rows.iter()
            .map(|r| r.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0)
            .collect()
    }

    fn twin(dir: &Path, p: &TinyQwen3MoeGgufParams) -> Box<dyn ModelRunner> {
        write_safetensors_twin(dir, p).unwrap();
        crate::serving::safetensors_loader::load_model_from_safetensors_with_moe_choice(
            dir,
            &Device::Cpu,
            QuantizationMethod::None,
            None,
            DType::F32,
            Some(grouped()),
        )
        .unwrap()
    }

    #[test]
    fn qwen3moe_gguf_registry_and_config() {
        let d = tempfile::tempdir().unwrap();
        let p = TinyQwen3MoeGgufParams::default();
        let s = write_tiny_qwen3moe_gguf(d.path(), &p).unwrap();
        assert!(s.tokenizer_path.exists());
        assert!(crate::serving::models::find_architecture("qwen3moe").is_some());
        let mut f = std::fs::File::open(&s.gguf_path).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        let m = load_model_from_gguf(ct, &mut f, &Device::Cpu, QuantizationMethod::None).unwrap();
        let c = m.config();
        assert_eq!(
            (c.hidden_size, c.num_heads, c.num_kv_heads, c.head_size, c.num_layers, c.vocab_size),
            (256, 4, 2, 64, 2, VOCAB)
        );
        assert_eq!((c.intermediate_size, c.max_seq_len, c.rope_dim), (256, MAX_POS, 64));
        assert_eq!(c.rope_theta, 1e6);
        assert!((c.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert_eq!(m.moe_executor_kinds(), vec![ExecutorKind::Grouped; 2], "Auto on CPU is Grouped");

        let concrete = load_tiny_qwen3moe_gguf_model(&s.gguf_path, &Device::Cpu, ExecutorChoice::Auto).unwrap();
        assert_eq!(concrete.rope_styles(), vec![RopeStyle::Neox; 2]);
        // One forward runs and stays finite.
        let (rows, _) = greedy(m.as_ref(), &Device::Cpu);
        assert!(rows.iter().flatten().all(|v| v.is_finite()));
        // Not drained between forwards: 2 MoE layers x (prefill + decode steps).
        let st = m.take_moe_step_stats().expect("MoE stats");
        assert_eq!(st.moe_layers as usize, 2 * (1 + DECODE_STEPS));
        assert!(st.nonfinite_tokens.is_empty());
    }

    /// AllF32: the GGUF loader (stacked experts sliced for Grouped) and the
    /// safetensors loader (per-expert dense) see the same numbers.
    #[test]
    fn qwen3moe_gguf_matches_safetensors_twin() {
        let p = TinyQwen3MoeGgufParams::with_variant(FixtureVariant::AllF32);
        let (dg, dt) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let s = write_tiny_qwen3moe_gguf(dg.path(), &p).unwrap();
        let gguf = load_tiny_qwen3moe_gguf(&s.gguf_path, &Device::Cpu, grouped()).unwrap();
        let tw = twin(dt.path(), &p);
        assert_eq!(gguf.moe_executor_kinds(), vec![ExecutorKind::Grouped; 2]);
        assert_eq!(tw.moe_executor_kinds(), vec![ExecutorKind::Grouped; 2]);
        let (rg, tg) = greedy(gguf.as_ref(), &Device::Cpu);
        let (rt, tt) = greedy(tw.as_ref(), &Device::Cpu);
        let d = max_diff(&rg, &rt);
        eprintln!("qwen3moe_gguf_matches_safetensors_twin: max_abs {d:e} over {} rows, tokens {tg:?}", rg.len());
        assert!(d <= 1e-5, "max_abs {d}");
        assert_eq!(argmaxes(&rg), argmaxes(&rt));
        assert_eq!(tg, tt);
    }

    /// Report-only: quantized activation paths differ from dense ones.
    #[test]
    fn qwen3moe_gguf_quantmix_close_to_twin() {
        let p = TinyQwen3MoeGgufParams::default();
        let (dg, dt) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let s = write_tiny_qwen3moe_gguf(dg.path(), &p).unwrap();
        let gguf = load_tiny_qwen3moe_gguf(&s.gguf_path, &Device::Cpu, grouped()).unwrap();
        let tw = twin(dt.path(), &p);
        let (rg, tg) = greedy(gguf.as_ref(), &Device::Cpu);
        let (rt, tt) = greedy(tw.as_ref(), &Device::Cpu);
        let (ag, at) = (argmaxes(&rg), argmaxes(&rt));
        let agree = ag.iter().zip(&at).filter(|(a, b)| a == b).count();
        eprintln!(
            "qwen3moe_gguf_quantmix_close_to_twin: max_abs {:e}, argmax agreement {agree}/{}, tokens {tg:?} vs {tt:?}",
            max_diff(&rg, &rt),
            ag.len()
        );
        assert!(rg.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn qwen3moe_gguf_refuses_shared_expert() {
        let d = tempfile::tempdir().unwrap();
        let p = TinyQwen3MoeGgufParams { shared_expert_ff: 512, ..Default::default() };
        let s = write_tiny_qwen3moe_gguf(d.path(), &p).unwrap();
        let e = load_tiny_qwen3moe_gguf(&s.gguf_path, &Device::Cpu, ExecutorChoice::Auto).err().unwrap().to_string();
        assert!(e.contains("expert_shared_feed_forward_length"), "{e}");
    }

    #[test]
    fn qwen3moe_gguf_refuses_dense_variant() {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen3moe_gguf(d.path(), &TinyQwen3MoeGgufParams::with_variant(FixtureVariant::DenseFfn)).unwrap();
        let e = load_tiny_qwen3moe_gguf(&s.gguf_path, &Device::Cpu, ExecutorChoice::Auto).err().unwrap().to_string();
        assert!(e.contains("expert_count = 0") && e.contains("not served by the MoE loader"), "{e}");
    }

    /// Not in GGUF: the loader must set it (Pitfall 5), and it matters.
    #[test]
    fn qwen3moe_gguf_norm_topk_prob_true() {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen3moe_gguf(d.path(), &TinyQwen3MoeGgufParams::default()).unwrap();
        let m = load_tiny_qwen3moe_gguf_model(&s.gguf_path, &Device::Cpu, grouped()).unwrap();
        let cfgs = m.moe_router_configs();
        assert_eq!(cfgs.len(), 2);
        for c in &cfgs {
            assert!(c.norm_topk_prob, "{c:?}");
            assert_eq!((c.num_experts, c.top_k), (8, 2));
        }
        let ct = gguf_file::Content::read(&mut std::fs::File::open(&s.gguf_path).unwrap()).unwrap();
        assert!(!ct.metadata.keys().any(|k| k.contains("norm_topk")), "GGUF carries no norm_topk_prob key");
    }

    /// candle's own qwen3moe loader (engine.rs path) accepts the DenseFfn
    /// variant (`expert_count = 0`, `MoeOrMlp::Mlp`) and runs it on CPU.
    #[test]
    fn qwen3moe_gguf_dense_variant_loads_in_candle() {
        use candle_transformers::models::quantized_qwen3_moe::GGUFQWenMoE;
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen3moe_gguf(d.path(), &TinyQwen3MoeGgufParams::with_variant(FixtureVariant::DenseFfn)).unwrap();
        let mut f = std::fs::File::open(&s.gguf_path).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        let mut m = GGUFQWenMoE::from_gguf(ct, &mut f, &Device::Cpu, DType::F32).unwrap();
        let x = Tensor::new(&PROMPT[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        let y = m.forward(&x, 0).unwrap();
        let v: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(v.len() % VOCAB, 0, "logits {:?}", y.dims());
        assert!(v.iter().all(|x| x.is_finite()));
    }
}
