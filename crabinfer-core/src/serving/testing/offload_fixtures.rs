//! Expert-offload fixtures (Phase 14): Phase 12's GPTQ Qwen3-MoE writer
//! (`tiny_qwen_moe`), checked to be strictly symmetric so 14-02's repack accepts
//! every routed expert, plus two variants:
//! - `Skewed`: the skewed router (`qwen3_moe_skewed_params`, top_k 2) made GPTQ,
//!   then relabelled `e -> E-1-e` (expert tensors renamed, router rows permuted
//!   identically), so the hot experts are the HIGH ids `{E-3, E-2, E-1}` and an
//!   ascending-id cache fill misses them. A pure relabel: logits are unchanged.
//! - `Large`: hidden 512, moe_inter 512, 16 experts, 4 layers (14-05 VRAM deltas).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{Device, Result, Tensor};

use super::tiny_qwen_moe::{qwen3_moe_gptq_params, qwen3_moe_skewed_params, write_tiny_qwen_moe, QwenMoeParams};
use crate::serving::expert_offload::loader::{parse_expert_tensor_name, GptqPart};
use crate::serving::expert_offload::ExpertShape;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadFixture {
    Default,
    Skewed,
    Large,
}

#[derive(Debug, Clone)]
pub struct OffloadFixtureInfo {
    /// Params the checkpoint was written with (read `top_k` from here).
    pub params: QwenMoeParams,
    pub expert_shape: ExpertShape,
    /// Experts that receive most assignments (`Skewed` only; empty otherwise).
    pub hot_experts: Vec<u32>,
}

fn msg(m: String) -> candle_core::Error {
    candle_core::Error::Msg(m)
}

/// The params behind each fixture (before any relabel).
pub fn offload_fixture_params(f: OffloadFixture) -> QwenMoeParams {
    match f {
        OffloadFixture::Default => qwen3_moe_gptq_params(),
        OffloadFixture::Skewed => QwenMoeParams {
            gptq: qwen3_moe_gptq_params().gptq,
            top_k: 2,
            ..qwen3_moe_skewed_params()
        },
        OffloadFixture::Large => QwenMoeParams {
            hidden: 512,
            moe_inter: 512,
            num_experts: 16,
            num_layers: 4,
            ..qwen3_moe_gptq_params()
        },
    }
}

/// Err unless every stored routed-expert qzeros nibble is 7 (v1 encoding of true zero 8).
pub fn assert_sym_experts(tensors: &HashMap<String, Tensor>) -> Result<usize> {
    let mut n = 0;
    for (name, t) in tensors {
        if let Some((_, _, _, GptqPart::QZeros)) = parse_expert_tensor_name(name) {
            let v: Vec<i32> = t.flatten_all()?.to_vec1()?;
            if let Some(bad) = v.iter().find(|&&z| z as u32 != 0x7777_7777) {
                return Err(msg(format!(
                    "offload fixture: {name} is not strictly symmetric (stored qzeros {:#010x}, want 0x77777777)",
                    *bad as u32
                )));
            }
            n += 1;
        }
    }
    if n == 0 {
        return Err(msg("offload fixture: no routed-expert qzeros found".into()));
    }
    Ok(n)
}

/// Relabel experts `e -> E-1-e`: expert tensor names and router rows.
fn relabel_high(tensors: HashMap<String, Tensor>, p: &QwenMoeParams) -> Result<HashMap<String, Tensor>> {
    let e_n = p.num_experts;
    let rev: Vec<u32> = (0..e_n as u32).rev().collect();
    let rev_t = Tensor::new(rev.as_slice(), &Device::Cpu)?;
    let mut out = HashMap::with_capacity(tensors.len());
    for (name, t) in tensors {
        if let Some((l, e, _, _)) = parse_expert_tensor_name(&name) {
            let from = format!("model.layers.{l}.mlp.experts.{e}.");
            let to = format!("model.layers.{l}.mlp.experts.{}.", e_n - 1 - e);
            out.insert(name.replacen(&from, &to, 1), t);
        } else if name.ends_with(".mlp.gate.weight") {
            out.insert(name, t.index_select(&rev_t, 0)?);
        } else {
            out.insert(name, t);
        }
    }
    Ok(out)
}

/// Write `f` into `dir` (config.json, quantize_config.json, model.safetensors,
/// tokenizer.json). The parity reference is Phase 12's GPTQ path on the same dir.
pub fn write_offload_fixture(dir: &Path, f: OffloadFixture) -> Result<OffloadFixtureInfo> {
    let params = offload_fixture_params(f);
    write_tiny_qwen_moe(dir, &params)?;
    let st = dir.join("model.safetensors");
    let tensors = candle_core::safetensors::load(&st, &Device::Cpu)?;
    assert_sym_experts(&tensors)?;
    let e_n = params.num_experts as u32;
    let hot_experts = if f == OffloadFixture::Skewed {
        let relabelled = relabel_high(tensors, &params)?;
        candle_core::safetensors::save(&relabelled, &st)?;
        vec![e_n - 3, e_n - 2, e_n - 1]
    } else {
        Vec::new()
    };
    Ok(OffloadFixtureInfo {
        expert_shape: ExpertShape { hidden: params.hidden, inter: params.moe_inter },
        params,
        hot_experts,
    })
}

/// Test helpers shared by the offload tests: one `ForwardContext` literal,
/// teacher-forced logits, greedy decode and the parity metrics.
#[cfg(test)]
pub(crate) mod run {
    use candle_core::{DType, Device, Tensor};

    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::{ForwardContext, ModelRunner};

    pub(crate) const NUM_BLOCKS: usize = 8;

    /// The one `ForwardContext` literal of the offload tests (Phase 13 may add fields).
    pub(crate) fn with_ctx<R>(
        dev: &Device,
        backend: &dyn KernelBackend,
        kv: &[(Tensor, Tensor)],
        start: usize,
        n: usize,
        f: impl FnOnce(&ForwardContext) -> R,
    ) -> R {
        let blocks: Vec<i32> = (0..NUM_BLOCKS as i32).collect();
        let block_table = Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap();
        let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
        let positions = Tensor::new(pos.as_slice(), dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
        let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
        let qsl = [0, n];
        let seq_lens = [start + n];
        let ctx = ForwardContext {
            kv_quant: None,
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: kv,
            max_context_len: start + n,
            is_all_decode: n == 1 && start > 0,
            backend,
            seq_ids: None,
            token_ids: None,
        };
        f(&ctx)
    }

    fn kv(model: &dyn ModelRunner, dev: &Device) -> Vec<(Tensor, Tensor)> {
        let c = model.config().clone();
        allocate_kv_caches(c.num_layers, NUM_BLOCKS, c.num_kv_heads, c.head_size, BLOCK_SIZE, DType::F32, dev).unwrap()
    }

    fn rows(t: Tensor) -> Vec<Vec<f32>> {
        t.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec2().unwrap()
    }

    /// One prefill over `ids`: a logits row per position (teacher forcing).
    pub(crate) fn teacher_forced(model: &dyn ModelRunner, dev: &Device, ids: &[u32]) -> Vec<Vec<f32>> {
        let backend = detect_backend(Some(dev));
        let kv = kv(model, dev);
        let t = Tensor::new(ids, dev).unwrap();
        rows(with_ctx(dev, backend.as_ref(), &kv, 0, ids.len(), |ctx| model.forward(&t, ctx)).unwrap())
    }

    /// Prefill `prompt`, then `n_new` greedy decode steps through the paged cache.
    pub(crate) fn greedy(model: &dyn ModelRunner, dev: &Device, prompt: &[u32], n_new: usize) -> Vec<u32> {
        greedy_with(model, dev, prompt, n_new, || {})
    }

    /// [`greedy`] calling `after_step` after every forward (the engine's
    /// end-of-step hook, e.g. `ExpertStore::end_step`).
    pub(crate) fn greedy_with(
        model: &dyn ModelRunner,
        dev: &Device,
        prompt: &[u32],
        n_new: usize,
        mut after_step: impl FnMut(),
    ) -> Vec<u32> {
        let backend = detect_backend(Some(dev));
        let kv = kv(model, dev);
        let t = Tensor::new(prompt, dev).unwrap();
        let r = rows(with_ctx(dev, backend.as_ref(), &kv, 0, prompt.len(), |ctx| model.forward(&t, ctx)).unwrap());
        after_step();
        let mut next = super::super::golden::top1(r.last().unwrap()) as u32;
        let mut out = vec![next];
        for j in 0..n_new.saturating_sub(1) {
            let t = Tensor::new(&[next], dev).unwrap();
            let start = prompt.len() + j;
            let r = rows(with_ctx(dev, backend.as_ref(), &kv, start, 1, |ctx| model.forward(&t, ctx)).unwrap());
            after_step();
            next = super::super::golden::top1(&r[0]) as u32;
            out.push(next);
        }
        out
    }

    /// Prefill `prompt`, then feed `forced` one token per decode step (same
    /// inputs for every arm), calling `after_step` after every forward (the
    /// engine's end-of-step hook); returns the decode steps' logits rows.
    pub(crate) fn decode_forced_with(
        model: &dyn ModelRunner,
        dev: &Device,
        prompt: &[u32],
        forced: &[u32],
        mut after_step: impl FnMut(),
    ) -> Vec<Vec<f32>> {
        let backend = detect_backend(Some(dev));
        let kv = kv(model, dev);
        let t = Tensor::new(prompt, dev).unwrap();
        with_ctx(dev, backend.as_ref(), &kv, 0, prompt.len(), |ctx| model.forward(&t, ctx)).unwrap();
        after_step();
        let mut out = Vec::with_capacity(forced.len());
        for (j, &tok) in forced.iter().enumerate() {
            let t = Tensor::new(&[tok], dev).unwrap();
            let r = rows(with_ctx(dev, backend.as_ref(), &kv, prompt.len() + j, 1, |ctx| model.forward(&t, ctx)).unwrap());
            after_step();
            out.push(r.into_iter().next().unwrap());
        }
        out
    }

    /// Deterministic token ids in `[0, vocab)`.
    pub(crate) fn random_ids(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % vocab as u64) as u32
            })
            .collect()
    }

    fn log_softmax(r: &[f32]) -> Vec<f64> {
        let m = r.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let lse = r.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        r.iter().map(|&x| x as f64 - lse).collect()
    }

    /// (top-1 agreement, mean KL(reference || got), max |logit diff|).
    pub(crate) fn parity(reference: &[Vec<f32>], got: &[Vec<f32>]) -> (f64, f64, f32) {
        assert_eq!(reference.len(), got.len());
        let mut agree = 0usize;
        let mut kl = 0f64;
        let mut max_abs = 0f32;
        for (a, b) in reference.iter().zip(got) {
            if super::super::golden::top1(a) == super::super::golden::top1(b) {
                agree += 1;
            }
            let (la, lb) = (log_softmax(a), log_softmax(b));
            kl += la.iter().zip(&lb).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
            max_abs = a.iter().zip(b).fold(max_abs, |m, (x, y)| m.max((x - y).abs()));
        }
        let n = reference.len() as f64;
        (agree as f64 / n, kl / n, max_abs)
    }
}

#[cfg(test)]
mod tests {
    use super::run::{parity, random_ids, teacher_forced};
    use super::*;
    use crate::serving::expert_offload::arena::{HostExpertArena, DEFAULT_CHUNK_BYTES};
    use crate::serving::expert_offload::loader::{stream_experts_into_arena, OffloadExpertSpec};
    use crate::serving::expert_offload::repack::{dequant_q4_0, ZeroConvention};
    use crate::serving::expert_offload::ExpertProj;
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors_with_moe_choice;
    use crate::serving::testing::tiny_moe::VOCAB;
    use crate::serving::testing::tiny_qwen_moe::write_dense_twin;
    use candle_core::DType;

    fn read(dir: &Path) -> HashMap<String, Tensor> {
        candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap()
    }

    #[test]
    fn fixture_default() {
        let d = tempfile::tempdir().unwrap();
        let info = write_offload_fixture(d.path(), OffloadFixture::Default).unwrap();
        let p = &info.params;
        assert_eq!((p.hidden, p.moe_inter, p.top_k, p.num_experts), (128, 256, 4, 16));
        assert_eq!(p, &qwen3_moe_gptq_params(), "Default is Phase 12's GPTQ fixture unchanged");
        assert_eq!(info.expert_shape, ExpertShape { hidden: 128, inter: 256 });
        assert!(info.hot_experts.is_empty());
        let qc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.path().join("quantize_config.json")).unwrap()).unwrap();
        assert_eq!(qc["sym"], true);
        assert_eq!(qc["desc_act"], false);
        let t = read(d.path());
        let n = t.keys().filter(|k| parse_expert_tensor_name(k).is_some()).count();
        assert_eq!(n, p.num_layers * p.num_experts * 3 * 4);
        assert_eq!(assert_sym_experts(&t).unwrap(), p.num_layers * p.num_experts * 3);
    }

    #[test]
    fn fixture_asym_rejected() {
        let d = tempfile::tempdir().unwrap();
        write_offload_fixture(d.path(), OffloadFixture::Default).unwrap();
        let mut t = read(d.path());
        let k = "model.layers.1.mlp.experts.5.up_proj.qzeros".to_string();
        let z = t[&k].clone();
        let bumped = (z.to_dtype(DType::I64).unwrap() + 1.0).unwrap().to_dtype(DType::I32).unwrap();
        t.insert(k, bumped);
        let e = assert_sym_experts(&t).unwrap_err().to_string();
        assert!(e.contains("experts.5.up_proj") && e.contains("symmetric"), "{e}");
    }

    /// Every repacked Q4_0 expert dequantizes to the dense twin's F32 weights
    /// (the exact GPTQ dequantization) within half a GPTQ step.
    #[test]
    fn fixture_sym_matches_twin() {
        let d = tempfile::tempdir().unwrap();
        let tw = tempfile::tempdir().unwrap();
        let info = write_offload_fixture(d.path(), OffloadFixture::Default).unwrap();
        write_dense_twin(tw.path(), &info.params).unwrap();
        let cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.path().join("config.json")).unwrap()).unwrap();
        let spec = OffloadExpertSpec::from_config(&cfg, 128, ZeroConvention::from_model_dir(d.path())).unwrap();
        assert_eq!(spec.zeros, ZeroConvention::V1Offset);
        let files = vec![d.path().join("model.safetensors")];
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(&files[0]).unwrap() };
        let mut arena = HostExpertArena::allocate(spec.arena_layout(DEFAULT_CHUNK_BYTES)).unwrap();
        stream_experts_into_arena(&st, &files, &spec, &mut arena).unwrap();
        let gptq = read(d.path());
        let twin = read(tw.path());
        let mut worst = 0f32;
        for (mi, &l) in spec.moe_layers.iter().enumerate() {
            for e in 0..spec.num_experts {
                let r = arena.expert(mi, e);
                for (p, name) in [(ExpertProj::Gate, "gate_proj"), (ExpertProj::Up, "up_proj"), (ExpertProj::Down, "down_proj")] {
                    let (n, k) = spec.shape.dims(p);
                    let pr = r.proj(&spec.shape, p);
                    let blob = unsafe { pr.as_slice() };
                    let got = dequant_q4_0(blob, n, k);
                    let pre = format!("model.layers.{l}.mlp.experts.{e}.{name}");
                    let want: Vec<f32> = twin[&format!("{pre}.weight")].flatten_all().unwrap().to_vec1().unwrap();
                    let smax = gptq[&format!("{pre}.scales")]
                        .to_dtype(DType::F32)
                        .unwrap()
                        .abs()
                        .unwrap()
                        .max_all()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap();
                    for (a, b) in got.iter().zip(&want) {
                        let diff = (a - b).abs();
                        worst = worst.max(diff);
                        assert!(diff <= smax / 2.0 + 1e-6, "{pre}: |{a} - {b}| > scale/2 ({smax})");
                    }
                }
            }
        }
        eprintln!("fixture_sym_matches_twin: max |repacked - twin| = {worst:e}");
    }

    #[test]
    fn fixture_skewed_relabelled() {
        let d = tempfile::tempdir().unwrap();
        let info = write_offload_fixture(d.path(), OffloadFixture::Skewed).unwrap();
        assert_eq!(info.params.top_k, 2);
        assert!(info.params.gptq.is_some() && info.params.skewed);
        assert_eq!(info.hot_experts, vec![13, 14, 15]);
        // Relabelled: the cold expert (15 before) is now 0, with its all-zero router row
        // except dim 0 = -1; the hot rows (0,1,2 before) read dim 0 with +0.6.
        let t = read(d.path());
        let router = t["model.layers.0.mlp.gate.weight"].to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(router[0][0], -1.0);
        assert!(router[0][1..].iter().all(|&x| x == 0.0));
        for e in [13, 14, 15] {
            assert!((router[e][0] - 0.6).abs() < 1e-3, "row {e} dim 0 = {}", router[e][0]);
        }
        assert!(t.contains_key("model.layers.2.mlp.experts.15.down_proj.qweight"));
    }

    /// The relabel is a pure permutation: Phase 12 CPU logits are identical.
    #[test]
    fn fixture_relabel_equivalence() {
        let d = tempfile::tempdir().unwrap();
        let plain = tempfile::tempdir().unwrap();
        let info = write_offload_fixture(d.path(), OffloadFixture::Skewed).unwrap();
        write_tiny_qwen_moe(plain.path(), &info.params).unwrap();
        let load = |dir: &Path| {
            load_model_from_safetensors_with_moe_choice(
                dir,
                &Device::Cpu,
                QuantizationMethod::None,
                None,
                DType::F32,
                Some(ExecutorChoice::Force(ExecutorKind::Grouped)),
            )
            .unwrap()
        };
        let ids = random_ids(0x5EED_0001, 32, VOCAB);
        let (ma, mb) = (load(d.path()), load(plain.path()));
        let a = teacher_forced(ma.as_ref(), &Device::Cpu, &ids);
        let b = teacher_forced(mb.as_ref(), &Device::Cpu, &ids);
        let (top1, kl, max_abs) = parity(&b, &a);
        eprintln!("fixture_relabel_equivalence: top-1 {top1}, KL {kl:e}, max_abs {max_abs:e}");
        assert!(max_abs <= 1e-5, "relabelled logits differ by {max_abs}");
        assert_eq!(top1, 1.0);
    }

    #[test]
    fn fixture_large() {
        let d = tempfile::tempdir().unwrap();
        let info = write_offload_fixture(d.path(), OffloadFixture::Large).unwrap();
        let p = &info.params;
        assert_eq!((p.hidden, p.moe_inter, p.num_experts, p.num_layers), (512, 512, 16, 4));
        assert!(p.gptq.is_some());
        let t = read(d.path());
        assert_eq!(t["model.layers.3.mlp.experts.15.down_proj.qweight"].dims(), &[512 / 8, 512]);
        assert_eq!(t["model.layers.0.mlp.experts.0.gate_proj.scales"].dims(), &[512 / 128, 512]);
    }
}
