//! 12-06 engine tests: MoE step stats, the MOE-06 poisoned-sequence gate
//! (MoE flag and host logits backstop) and the speculative verify path.
//! Driven through `build_engine` + `step_once` on CPU.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use tokenizers::Tokenizer;

use super::*;
use crate::serving::models::moe::{ExecutorKind, MoeStepStats};
use crate::serving::models::{ForwardContext, ModelConfig, ModelRunner};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::sequence::{FinishReason, SamplingParams};
use crate::serving::testing::tiny_moe::{
    char_token_id, ds_poisoned_params, write_tiny_moe, write_tiny_moe_with, TinyMoeSpec, N_ROUTED, TOP_K,
};

// ─── Helpers ─────────────────────────────────────────────────────────────

fn ids(text: &str) -> Vec<u32> {
    text.chars().map(|c| char_token_id(c).expect("fixture char")).collect()
}

/// 40 chars, no '#'.
const CLEAN: &str = "the quick brown fox jumps over a lazy do";
/// 40 chars, trigger first (12-02: `#` goes first in the poisoned prompt).
const POISONED: &str = "#he quick brown fox jumps over a lazy do";

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature: 0.0, top_p: 1.0, max_tokens, ..SamplingParams::default() }
}

fn cfg(budget: usize, prefix: bool) -> ServingEngineConfig {
    ServingEngineConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: budget,
        block_size: 16,
        num_kv_cache_blocks: Some(64),
        enable_prefix_cache: prefix,
        enforce_eager: true,
        watermark_low: 2.0,
        watermark_high: 2.0,
        ..ServingEngineConfig::default()
    }
}

struct MoeFx {
    _tmp: tempfile::TempDir,
    dir: std::path::PathBuf,
    spec: TinyMoeSpec,
}

fn moe_fixture(poisoned: bool) -> MoeFx {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("m");
    let spec = if poisoned {
        write_tiny_moe_with(&dir, &ds_poisoned_params()).unwrap()
    } else {
        write_tiny_moe(&dir).unwrap()
    };
    MoeFx { _tmp: tmp, dir, spec }
}

fn moe_engine(fx: &MoeFx, c: ServingEngineConfig) -> (ServingEngineInner, EngineHandle) {
    let model = load_model_from_safetensors(&fx.dir, &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    let tok = Tokenizer::from_file(fx.dir.join("tokenizer.json")).unwrap();
    EngineHandle::build_engine(model, tok, fx.spec.eos_token_id, Device::Cpu, c, None).unwrap()
}

/// Submit all prompts, step until every one finished. Returns per prompt
/// (tokens without the terminal one, final finish reason).
fn drive(
    eng: &mut ServingEngineInner,
    handle: &EngineHandle,
    prompts: &[Vec<u32>],
    params: &SamplingParams,
) -> Vec<(Vec<u32>, FinishReason)> {
    let mut rxs: Vec<_> = prompts.iter().map(|p| handle.submit(p.clone(), params.clone()).unwrap()).collect();
    let mut out: Vec<(Vec<u32>, Option<FinishReason>)> = vec![(Vec::new(), None); prompts.len()];
    for _ in 0..2000 {
        eng.step_once();
        for (i, rx) in rxs.iter_mut().enumerate() {
            while let Ok(t) = rx.try_recv() {
                if t.finish_reason == Some(FinishReason::Error) {
                    out[i].1 = Some(FinishReason::Error);
                    continue;
                }
                out[i].0.push(t.token_id);
                if let Some(r) = t.finish_reason {
                    out[i].1 = Some(r);
                }
            }
        }
        if out.iter().all(|o| o.1.is_some()) {
            for _ in 0..3 {
                eng.step_once(); // flush finished-sequence cleanup
            }
            return out.into_iter().map(|(t, r)| (t, r.unwrap())).collect();
        }
    }
    panic!("requests did not finish: {out:?}");
}

/// Minimal valid tokenizer JSON (mock-model tests).
const MINIMAL_TOKENIZER_JSON: &str = r#"{
    "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
    "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
    "model": { "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
               "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": {}, "merges": [] }
}"#;

const MOCK_VOCAB: usize = 100;
const MOCK_TOKEN: u32 = 42;

fn mock_config() -> ModelConfig {
    ModelConfig {
        hidden_size: 64,
        intermediate_size: 256,
        num_heads: 4,
        num_kv_heads: 4,
        num_layers: 2,
        head_size: 16,
        vocab_size: MOCK_VOCAB,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_dim: 16,
        max_seq_len: 256,
    }
}

/// Always predicts `MOCK_TOKEN`. Optional faults:
/// - `nan_trigger`: rows whose input token equals it get NaN logits, with
///   `take_moe_step_stats` staying `None` (exercises the host backstop);
/// - `flag_verify_row`: on multi-row all-decode forwards (speculative
///   verify of a single sequence) report that row as non-finite MoE output.
struct FaultyModel {
    config: ModelConfig,
    nan_trigger: Option<u32>,
    flag_verify_row: Option<u32>,
    pending: Mutex<Option<MoeStepStats>>,
    verify_forwards: Arc<AtomicUsize>,
}

impl FaultyModel {
    fn new() -> Self {
        Self {
            config: mock_config(),
            nan_trigger: None,
            flag_verify_row: None,
            pending: Mutex::new(None),
            verify_forwards: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl ModelRunner for FaultyModel {
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> CandleResult<Tensor> {
        let toks: Vec<i64> = input_ids.to_vec1()?;
        let n = toks.len();
        let mut logits = vec![0.0f32; n * MOCK_VOCAB];
        for (t, &tok) in toks.iter().enumerate() {
            let row = &mut logits[t * MOCK_VOCAB..(t + 1) * MOCK_VOCAB];
            if self.nan_trigger == Some(tok as u32) {
                row.iter_mut().for_each(|x| *x = f32::NAN);
            } else {
                row[MOCK_TOKEN as usize] = 10.0;
            }
        }
        if let Some(r) = self.flag_verify_row {
            if ctx.is_all_decode && n > 1 {
                self.verify_forwards.fetch_add(1, Ordering::SeqCst);
                *self.pending.lock().unwrap() = Some(MoeStepStats {
                    moe_layers: 1,
                    distinct_experts_sum: 1,
                    distinct_experts_max: 1,
                    nonfinite_tokens: vec![r],
                    executor_calls: vec![(ExecutorKind::Grouped, 1)],
                    host_syncs: 1,
                });
            }
        }
        Tensor::new(logits.as_slice(), input_ids.device())?.reshape((n, MOCK_VOCAB))
    }
    fn take_moe_step_stats(&self) -> Option<MoeStepStats> {
        self.pending.lock().unwrap().take()
    }
    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(FaultyModel {
            config: self.config.clone(),
            nan_trigger: self.nan_trigger,
            flag_verify_row: self.flag_verify_row,
            pending: Mutex::new(None),
            verify_forwards: self.verify_forwards.clone(),
        })
    }
    fn num_layers(&self) -> usize {
        self.config.num_layers
    }
    fn num_kv_heads(&self) -> usize {
        self.config.num_kv_heads
    }
    fn head_size(&self) -> usize {
        self.config.head_size
    }
    fn num_heads(&self) -> usize {
        self.config.num_heads
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

fn mock_engine(model: FaultyModel, spec: Option<SpecSetup>) -> (ServingEngineInner, EngineHandle) {
    let tok = Tokenizer::from_bytes(MINIMAL_TOKENIZER_JSON.as_bytes()).unwrap();
    EngineHandle::build_engine(Box::new(model), tok, 0, Device::Cpu, cfg(256, true), spec).unwrap()
}

// ─── Tests ───────────────────────────────────────────────────────────────

/// MOE-06 on the real poisoned DeepSeek fixture, unchunked and chunked
/// prefill: the '#' sequence errors and none of its blocks reach the prefix
/// cache; the clean sequence in the same batch completes and its blocks do.
#[test]
fn engine_poisoned_seq_errors_and_not_registered() {
    let fx = moe_fixture(true);
    let (poisoned, clean) = (ids(POISONED), ids(CLEAN));
    // 256: one prefill step for both; 24: chunked prefill (mid-prefill
    // registration path).
    for budget in [256usize, 24] {
        let (mut eng, h) = moe_engine(&fx, cfg(budget, true));
        let r = drive(&mut eng, &h, &[poisoned.clone(), clean.clone()], &greedy(3));
        assert_eq!(r[0].1, FinishReason::Error, "budget {budget}: poisoned {r:?}");
        assert!(r[0].0.is_empty(), "budget {budget}: poisoned emitted tokens {r:?}");
        assert!(
            matches!(r[1].1, FinishReason::MaxTokens | FinishReason::EndOfSequence),
            "budget {budget}: clean {r:?}"
        );
        assert_eq!(h.moe_nonfinite_total(), 1, "budget {budget}");

        // Replay the poisoned prompt: nothing of it was cached.
        let before = eng.scheduler.prefix_cache_hit_tokens();
        let r2 = drive(&mut eng, &h, &[poisoned.clone()], &greedy(3));
        assert_eq!(r2[0].1, FinishReason::Error);
        assert_eq!(eng.scheduler.prefix_cache_hit_tokens(), before, "budget {budget}: poisoned blocks were cached");
        assert_eq!(h.moe_nonfinite_total(), 2);

        // Replay the clean prompt: its full blocks (2 x 16) are reused.
        let r3 = drive(&mut eng, &h, &[clean.clone()], &greedy(3));
        assert_eq!(r3[0].0, r[1].0, "clean replay output differs");
        assert!(
            eng.scheduler.prefix_cache_hit_tokens() >= before + 32,
            "budget {budget}: clean replay did not hit the prefix cache"
        );
        h.shutdown();
    }
}

/// Host backstop: NaN logits with no MoE flag fail only that sequence.
#[test]
fn engine_logits_backstop() {
    let mut m = FaultyModel::new();
    m.nan_trigger = Some(7);
    let (mut eng, h) = mock_engine(m, None);
    let r = drive(&mut eng, &h, &[vec![1, 2, 7], vec![1, 2, 3]], &greedy(3));
    assert_eq!(r[0].1, FinishReason::Error, "{r:?}");
    assert!(r[0].0.is_empty());
    assert_eq!(r[1].1, FinishReason::MaxTokens, "{r:?}");
    assert_eq!(r[1].0, vec![MOCK_TOKEN; 3]);
    assert_eq!(h.moe_nonfinite_total(), 1);
    assert_eq!(h.moe_steps_total(), 0, "dense stub reports no MoE steps");
    h.shutdown();
}

/// MoE counters on the default tiny DeepSeek fixture (CPU -> Grouped).
#[test]
fn engine_moe_atomics() {
    let fx = moe_fixture(false);
    let (mut eng, h) = moe_engine(&fx, cfg(256, false));
    let prompt = ids(CLEAN);
    let t = prompt.len();
    let mut rx = h.submit(prompt, greedy(3)).unwrap();
    // First worked step is the prefill (T = 40 tokens).
    while !eng.step_once() {}
    let m = h.moe_metrics();
    assert_eq!(m.steps_total, 1);
    let per_step = m.distinct_experts_per_step();
    assert!(per_step >= 1.0 && per_step <= N_ROUTED.min(t * TOP_K) as f64, "prefill distinct {per_step}");
    assert!(per_step > TOP_K as f64, "40 tokens should spread over > k experts: {per_step}");
    assert!(m.distinct_experts_max as usize <= N_ROUTED && m.distinct_experts_max >= 1);
    while rx.try_recv().map_or(true, |t| t.finish_reason.is_none()) {
        eng.step_once();
    }
    let m = h.moe_metrics();
    assert_eq!(m.steps_total, 3, "prefill + 2 decodes");
    // Last step is a decode (T = 1): exactly k distinct experts per layer.
    assert_eq!(m.distinct_experts_milli, (TOP_K * 1000) as u64);
    assert_eq!(m.distinct_experts_max, TOP_K as u64);
    let grouped = m.executor_calls_for(ExecutorKind::Grouped);
    assert!(grouped > 0);
    assert_eq!(m.executor_calls_for(ExecutorKind::PerToken), 0);
    assert_eq!(m.host_syncs_total, grouped, "Grouped: one host sync per MoE layer call");
    assert_eq!(m.nonfinite_total, 0);
    h.shutdown();
}

/// MOE-06 under speculative decoding: a non-finite verify row poisons its
/// sequence (owner found by KV slot), the accepted drafts are never
/// committed, the sequence errors and registration is refused.
#[test]
fn engine_spec_poisoned_verify_not_committed() {
    use crate::serving::speculative::{SpeculativeConfig, SpeculativeState};

    let mut target = FaultyModel::new();
    target.flag_verify_row = Some(1);
    let verify_forwards = target.verify_forwards.clone();
    let k = 3;
    let draft = SpeculativeState::new(
        Box::new(FaultyModel::new()),
        &Device::Cpu,
        16,
        SpeculativeConfig {
            num_draft_tokens: k,
            adaptive: false,
            min_draft_tokens: 1,
            max_draft_tokens: 8,
            shared_kv_cache: false,
        },
        DType::F32,
    )
    .unwrap();
    let spec = SpecSetup {
        config: SpecConfig { mode: SpecMode::Fixed(DraftKind::Model), num_draft_tokens: k, ..SpecConfig::default() },
        draft: Some(draft),
    };
    let (mut eng, h) = mock_engine(target, Some(spec));
    let prompt: Vec<u32> = (1..=20).collect();
    let r = drive(&mut eng, &h, &[prompt], &greedy(8));
    assert!(verify_forwards.load(Ordering::SeqCst) >= 1, "no verify forward ran");
    assert_eq!(r[0].1, FinishReason::Error, "{r:?}");
    // Only the prefill token was emitted; none of the verify step's tokens.
    assert_eq!(r[0].0, vec![MOCK_TOKEN], "{r:?}");
    assert_eq!(h.moe_nonfinite_total(), 1);
    assert_eq!(h.moe_steps_total(), 1);
    h.shutdown();
}

/// The guard itself: a poisoned sequence is refused, others pass.
#[test]
fn register_guard_refuses_poisoned() {
    let (mut eng, h) = mock_engine(FaultyModel::new(), None);
    eng.poisoned.insert(7);
    assert!(!eng.register_completed_blocks_guarded(7));
    assert!(eng.register_completed_blocks_guarded(8));
    h.shutdown();
}
