//! Engine-level speculative drafting tests (tiny Llama on CPU, driven through
//! `step_once`, with `spec_invariants` checked after every step).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::model_draft::ModelDraft;
use super::*;
use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig, ServingEngineInner, SpecSetup};
use crate::serving::kernels::detect_backend;
use crate::serving::kv_cache::KVCacheConfig;
use crate::serving::models::{ForwardContext, GraphCapture, ModelConfig};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::scheduler::SchedulerConfig;
use crate::serving::sequence::{FinishReason, SamplingParams};
use crate::serving::speculative::{SpeculativeConfig, SpeculativeState};
use crate::serving::testing::tiny_llama::{self, write_tiny_llama, EOS_TOKEN_ID};

// ─── Test doubles and fixtures ───────────────────────────────────────────

#[derive(Clone, Default)]
struct Counts {
    total: Arc<AtomicUsize>,
    prefill: Arc<AtomicUsize>,
    /// `forward_with_hidden` calls (also counted in `total`).
    hidden: Arc<AtomicUsize>,
    /// `mtp_forward` calls (NOT target forwards).
    mtp: Arc<AtomicUsize>,
}

impl Counts {
    fn total(&self) -> usize {
        self.total.load(Ordering::SeqCst)
    }
    fn prefill(&self) -> usize {
        self.prefill.load(Ordering::SeqCst)
    }
}

/// Counts `forward` calls (and non-decode ones) of the wrapped model.
struct CountingModel {
    inner: Box<dyn ModelRunner>,
    c: Counts,
}

impl ModelRunner for CountingModel {
    fn graph_capture(&self) -> GraphCapture {
        self.inner.graph_capture()
    }
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        self.c.total.fetch_add(1, Ordering::SeqCst);
        if !ctx.is_all_decode {
            self.c.prefill.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.forward(input_ids, ctx)
    }
    fn forward_with_hidden(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<(Tensor, Option<Tensor>)> {
        self.c.total.fetch_add(1, Ordering::SeqCst);
        self.c.hidden.fetch_add(1, Ordering::SeqCst);
        if !ctx.is_all_decode {
            self.c.prefill.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.forward_with_hidden(input_ids, ctx)
    }
    fn num_mtp_layers(&self) -> usize {
        self.inner.num_mtp_layers()
    }
    fn num_kv_layers(&self) -> usize {
        self.inner.num_kv_layers()
    }
    fn mtp_forward(
        &self,
        hidden: &Tensor,
        next_ids: &Tensor,
        ctx: &ForwardContext,
        mtp_idx: usize,
        logits_rows: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.c.mtp.fetch_add(1, Ordering::SeqCst);
        self.inner.mtp_forward(hidden, next_ids, ctx, mtp_idx, logits_rows)
    }
    fn embedding_table(&self) -> Option<&Tensor> {
        self.inner.embedding_table()
    }
    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(CountingModel { inner: self.inner.clone_model(), c: self.c.clone() })
    }
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }
    fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads()
    }
    fn head_size(&self) -> usize {
        self.inner.head_size()
    }
    fn num_heads(&self) -> usize {
        self.inner.num_heads()
    }
    fn config(&self) -> &ModelConfig {
        self.inner.config()
    }
}

struct Fixture {
    _tmp: tempfile::TempDir,
    dir: std::path::PathBuf,
    perturbed: std::path::PathBuf,
}

fn fixture() -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("target");
    write_tiny_llama(&dir).unwrap();
    // A "different" draft: same architecture, perturbed weights.
    let perturbed = tmp.path().join("perturbed");
    std::fs::create_dir_all(&perturbed).unwrap();
    let mut w = candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap();
    for name in ["model.layers.1.mlp.down_proj.weight", "model.layers.0.self_attn.o_proj.weight"] {
        let t = w[name].clone();
        w.insert(name.to_string(), (t * 2.5).unwrap());
    }
    candle_core::safetensors::save(&w, perturbed.join("model.safetensors")).unwrap();
    for f in ["config.json", "tokenizer.json"] {
        std::fs::copy(dir.join(f), perturbed.join(f)).unwrap();
    }
    Fixture { _tmp: tmp, dir, perturbed }
}

/// Suite device/dtype (CPU F32 unless CRABINFER_TEST_DEVICE=cuda, 15-06).
fn dev() -> Device {
    crate::serving::testing::suite_device().0
}

fn load(dir: &Path) -> Box<dyn ModelRunner> {
    let (d, dt, _) = crate::serving::testing::suite_device();
    load_model_from_safetensors(dir, &d, QuantizationMethod::None, dt).unwrap()
}

fn counting(dir: &Path) -> (Box<dyn ModelRunner>, Counts) {
    let c = Counts::default();
    (Box::new(CountingModel { inner: load(dir), c: c.clone() }), c)
}

fn engine_cfg(blocks: usize, budget: usize) -> ServingEngineConfig {
    ServingEngineConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: budget,
        block_size: 16,
        // GPU graphs mode: +1 for the verify scratch block (15-06), so the
        // usable pool matches the CPU configuration.
        num_kv_cache_blocks: Some(blocks + crate::serving::testing::suite_device().2 as usize),
        enable_prefix_cache: false,
        enforce_eager: !crate::serving::testing::suite_device().2,
        serving_dtype: crate::serving::testing::suite_serving_dtype(),
        watermark_low: 2.0,
        watermark_high: 2.0,
        ..ServingEngineConfig::default()
    }
}

fn spec_state(draft: Box<dyn ModelRunner>, k: usize) -> SpeculativeState {
    let cfg = SpeculativeConfig {
        num_draft_tokens: k,
        adaptive: false,
        min_draft_tokens: 1,
        max_draft_tokens: 8,
        shared_kv_cache: false,
    };
    SpeculativeState::new(draft, &dev(), 64, cfg, crate::serving::testing::suite_device().1).unwrap()
}

fn model_setup(draft: Box<dyn ModelRunner>, k: usize, mode: SpecMode) -> SpecSetup {
    SpecSetup {
        config: SpecConfig { mode, num_draft_tokens: k, ..SpecConfig::default() },
        draft: Some(spec_state(draft, k)),
    }
}

fn build(
    fx: &Fixture,
    target: Box<dyn ModelRunner>,
    spec: Option<SpecSetup>,
    cfg: ServingEngineConfig,
) -> (ServingEngineInner, EngineHandle) {
    let tok = Tokenizer::from_file(fx.dir.join("tokenizer.json")).unwrap();
    EngineHandle::build_engine(target, tok, EOS_TOKEN_ID, dev(), cfg, spec).unwrap()
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature: 0.0, top_p: 1.0, max_tokens, ..SamplingParams::default() }
}

/// Submit all prompts, step until every request finished, checking the spec
/// invariants after every step. Returns (outputs, steps that did work).
fn drive(
    eng: &mut ServingEngineInner,
    handle: &EngineHandle,
    prompts: &[Vec<u32>],
    params: &SamplingParams,
    mut on_step: impl FnMut(&ServingEngineInner),
) -> (Vec<Vec<u32>>, usize) {
    let mut rxs: Vec<_> = prompts.iter().map(|p| handle.submit(p.clone(), params.clone()).unwrap()).collect();
    let mut outs = vec![Vec::new(); prompts.len()];
    let mut done = vec![false; prompts.len()];
    let mut steps = 0;
    for _ in 0..5000 {
        if eng.step_once() {
            steps += 1;
        }
        eng.spec_invariants().unwrap();
        on_step(eng);
        for (i, rx) in rxs.iter_mut().enumerate() {
            while let Ok(t) = rx.try_recv() {
                assert_ne!(t.finish_reason, Some(FinishReason::Error), "engine forward failed");
                outs[i].push(t.token_id);
                if t.finish_reason.is_some() {
                    done[i] = true;
                }
            }
        }
        if done.iter().all(|d| *d) {
            // Flush finished-sequence cleanup (on_remove).
            for _ in 0..3 {
                eng.step_once();
            }
            return (outs, steps);
        }
    }
    panic!("requests did not finish: {outs:?}");
}

fn prompts3(fx: &Fixture) -> Vec<Vec<u32>> {
    let tok = Tokenizer::from_file(fx.dir.join("tokenizer.json")).unwrap();
    ["hello world", "the quick brown fox", "1+1="]
        .iter()
        .map(|p| tok.encode(*p, false).unwrap().get_ids().to_vec())
        .collect()
}

fn reference(fx: &Fixture, prompts: &[Vec<u32>], params: &SamplingParams) -> Vec<Vec<u32>> {
    let (mut eng, h) = build(fx, load(&fx.dir), None, engine_cfg(64, 256));
    drive(&mut eng, &h, prompts, params, |_| {}).0
}

// ─── Tests ───────────────────────────────────────────────────────────────

/// HARD: one target forward per speculative step.
#[test]
fn spec_single_target_forward_per_step() {
    let fx = fixture();
    let (target, counts) = counting(&fx.dir);
    let spec = model_setup(load(&fx.dir), 3, SpecMode::Fixed(DraftKind::Model));
    let (mut eng, h) = build(&fx, target, Some(spec), engine_cfg(64, 256));
    let prompt = prompts3(&fx).remove(0);
    let (outs, steps) = drive(&mut eng, &h, &[prompt], &greedy(24), |_| {});
    let n_out = outs[0].len();
    let m = h.spec_metrics();
    let fwd = eng.target_forwards_for_test(counts.total());
    assert!(n_out >= 12, "output too short to exercise spec: {outs:?}");
    assert!(m.verify_steps > 0);
    // Tokens: 1 from the prefill step, `emitted` from verify steps, 1 per plain decode step.
    let plain = n_out - 1 - m.emitted(DraftKind::Model) as usize;
    assert_eq!(fwd, 1 + m.verify_steps as usize + plain, "target forwards");
    assert_eq!(fwd, steps, "exactly one target forward per engine step");
    assert!(fwd < n_out, "speculation must save target forwards ({fwd} >= {n_out})");
}

/// HARD: Fixed(Model) greedy == Off, for draft == target and a perturbed draft.
#[test]
fn spec_model_greedy_equals_off() {
    let fx = fixture();
    let prompts = prompts3(&fx);
    let params = greedy(20);
    let want = reference(&fx, &prompts, &params);
    assert!(want.iter().any(|o| o.len() > 4));

    for (draft_dir, same) in [(&fx.dir, true), (&fx.perturbed, false)] {
        let spec = model_setup(load(draft_dir), 3, SpecMode::Fixed(DraftKind::Model));
        let (mut eng, h) = build(&fx, load(&fx.dir), Some(spec), engine_cfg(64, 256));
        let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
        assert_eq!(got, want, "spec output differs (same draft: {same})");
        let m = h.spec_metrics();
        let (off, acc) = (m.offered(DraftKind::Model), m.accepted(DraftKind::Model));
        assert!(off > 0);
        if same {
            assert_eq!(acc, off, "draft == target must accept everything");
        } else {
            assert!(acc < off, "perturbed draft should reject some drafts ({acc}/{off})");
        }
    }
}

/// Two 15-token prompts in a 3-block pool: one lookahead fails (k=0, counted),
/// the other sequence is later preempted; output still equals spec-off.
fn tight_pool_run(fx: &Fixture, max_tokens: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, SpecMetricsSnapshot, usize) {
    let prompts: Vec<Vec<u32>> = vec![(10..25).collect(), (30..45).collect()];
    let params = greedy(max_tokens);
    let want = reference(fx, &prompts, &params);
    let spec = model_setup(load(&fx.dir), 3, SpecMode::Fixed(DraftKind::Model));
    let (mut eng, h) = build(fx, load(&fx.dir), Some(spec), engine_cfg(3, 256));
    // Swap in a ModelDraft whose on_remove calls we can count.
    let md = ModelDraft::new(spec_state(load(&fx.dir), 3));
    let removals = md.removal_counter();
    eng.spec_runtime.as_mut().unwrap().add_source(Box::new(md));
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
    (got, want, h.spec_metrics(), removals.load(Ordering::SeqCst))
}

#[test]
fn spec_lookahead_alloc_failure() {
    let fx = fixture();
    let (got, want, m, _) = tight_pool_run(&fx, 8);
    assert!(m.skipped(SkipReason::LookaheadAlloc) > 0, "{m:?}");
    assert_eq!(got, want);
}

#[test]
fn spec_preempt_resets_draft() {
    let fx = fixture();
    let (got, want, m, removals) = tight_pool_run(&fx, 30);
    // 2 finishes + at least one preemption.
    assert!(removals >= 3, "on_remove calls: {removals} {m:?} {got:?}");
    assert!(m.verify_steps > 0);
    assert_eq!(got, want, "preempted sequence must re-draft correctly after re-prefill");
}

/// Policy: k on the first decode step, k=0 for the next `gap` steps, then k.
struct ScriptPolicy {
    k: usize,
    gap: usize,
    calls: HashMap<SeqId, usize>,
}

impl SourcePolicy for ScriptPolicy {
    fn choose(&mut self, seq_id: SeqId, _available: &[DraftKind]) -> (DraftKind, usize) {
        let c = self.calls.entry(seq_id).or_insert(0);
        let k = if *c == 0 || *c > self.gap { self.k } else { 0 };
        *c += 1;
        (DraftKind::Model, k)
    }
    fn record(&mut self, _: SeqId, _: DraftKind, _: usize, _: usize) {}
}

/// Draft prefill forwards observed at each verify step.
fn catchup_run(fx: &Fixture, prompt: Vec<u32>, budget: usize) -> (Vec<usize>, Vec<u32>, Vec<u32>) {
    let params = greedy(16);
    let want = reference(fx, &[prompt.clone()], &params).remove(0);
    let (draft, dc) = counting(&fx.dir);
    let metrics = Arc::new(SpecMetrics::new());
    let (mut eng, h) = build(fx, load(&fx.dir), None, engine_cfg(64, budget));
    let cfg = SpecConfig {
        mode: SpecMode::Fixed(DraftKind::Model),
        num_draft_tokens: 3,
        max_num_batched_tokens: budget,
        ..SpecConfig::default()
    };
    let policy = Box::new(ScriptPolicy { k: 3, gap: 5, calls: HashMap::new() });
    eng.spec_runtime = Some(SpecRuntime::with_policy(
        cfg,
        vec![Box::new(ModelDraft::new(spec_state(draft, 3)))],
        policy,
        metrics.clone(),
    ));
    let mut seen = Vec::new();
    let mut last_verify = 0;
    let (outs, _) = drive(&mut eng, &h, &[prompt], &params, |_| {
        let v = metrics.snapshot().verify_steps;
        if v != last_verify {
            last_verify = v;
            seen.push(dc.prefill());
        }
    });
    (seen, outs[0].clone(), want)
}

#[test]
fn model_draft_chunked_catchup() {
    let fx = fixture();
    // Short prompt: 1 catch-up prefill at the first verify; after 5 k=0 steps
    // the 6-token gap is ONE more context-aware chunk (no full re-prefill).
    let (seen, got, want) = catchup_run(&fx, (10..30).collect(), 256);
    assert!(seen.len() >= 2, "{seen:?}");
    assert_eq!(&seen[..2], &[1, 2], "draft prefill forwards at verify 1 and 2");
    assert_eq!(got, want);

    // Prompt longer than the token budget: ceil(40/16) = 3 catch-up chunks.
    let (seen, got, want) = catchup_run(&fx, (10..50).collect(), 16);
    assert_eq!(seen[0], 3, "{seen:?}");
    assert_eq!(got, want);
}

#[test]
fn model_draft_truncates_after_reject() {
    let fx = fixture();
    let mut sched = Scheduler::new(SchedulerConfig {
        max_num_batched_tokens: 256,
        max_num_seqs: 8,
        kv_cache: KVCacheConfig {
            block_size: 16,
            num_blocks: 16,
            num_kv_heads: tiny_llama::NUM_KV_HEADS,
            head_size: tiny_llama::HEAD_SIZE,
            num_layers: tiny_llama::NUM_LAYERS,
            enable_prefix_cache: false,
            dtype_bytes: 4,
        },
        watermark_low: 2.0,
        watermark_high: 2.0,
    });
    let prompt: Vec<u32> = (10..30).collect();
    let id = sched.add_request(prompt.clone(), greedy(16));
    sched.schedule();
    sched.update_after_step(id, prompt.len());
    sched.get_sequence_mut(id).unwrap().append_token(5);

    let (draft, dc) = counting(&fx.dir);
    let mut md = ModelDraft::new(spec_state(draft, 3));
    let target = load(&fx.dir);
    let backend = detect_backend(Some(&dev()));
    let kv: Vec<(Tensor, Tensor)> = Vec::new();
    let p = {
        let mut cx = DraftCx {
            device: &dev(),
            backend: backend.as_ref(),
            target: target.as_ref(),
            kv_caches: &kv,
            kv_quant: None,
            scheduler: &sched,
            max_num_batched_tokens: 256,
        };
        md.propose(&mut cx, &[(id, 3)]).unwrap()
    };
    assert_eq!(p[0].tokens.len(), 3);
    assert!(p[0].probs.is_none(), "greedy proposals are deterministic");
    assert_eq!(md.draft_computed(id), Some(prompt.len() + 3));
    assert_eq!(dc.prefill(), 1);

    // Target rejects the first draft: commits 1 token.
    sched.update_after_step(id, 1);
    sched.get_sequence_mut(id).unwrap().append_token((p[0].tokens[0] + 1) % 100);
    let committed = [ObservedSeq { seq_id: id, first_pos: prompt.len(), row_range: 0..4, next_tokens: vec![] }];
    let meta = RowsMeta::default();
    let obs = StepObservation {
        is_verify: true,
        batch: &meta,
        committed: &committed,
        target_hidden: None,
        forward_nanos: 0,
        rows: 4,
    };
    let mut cx = DraftCx {
        device: &dev(),
        backend: backend.as_ref(),
        target: target.as_ref(),
        kv_caches: &kv,
        kv_quant: None,
        scheduler: &sched,
        max_num_batched_tokens: 256,
    };
    md.observe(&mut cx, &obs).unwrap();
    let target_c = sched.get_sequence(id).unwrap().num_computed_tokens();
    assert_eq!(md.draft_computed(id), Some(target_c), "draft truncated to committed length");

    // Next propose: no re-prefill, just k decode steps.
    let before = dc.total();
    let p = md.propose(&mut cx, &[(id, 2)]).unwrap();
    assert_eq!(p[0].tokens.len(), 2);
    assert_eq!(dc.prefill(), 1, "no re-prefill after a rejection");
    assert_eq!(dc.total() - before, 2);
    assert_eq!(md.draft_computed(id), Some(target_c + 2));

    md.on_remove(id);
    assert_eq!(md.draft_computed(id), None);
}

#[test]
fn step_once_and_invariants() {
    let fx = fixture();
    let prompts = prompts3(&fx);
    let spec = model_setup(load(&fx.perturbed), 2, SpecMode::Fixed(DraftKind::Model));
    let (mut eng, h) = build(&fx, load(&fx.dir), Some(spec), engine_cfg(64, 256));
    // drive() asserts spec_invariants() after every step_once().
    let (outs, steps) = drive(&mut eng, &h, &prompts, &greedy(10), |e| e.spec_invariants().unwrap());
    assert!(steps > 0);
    assert!(outs.iter().all(|o| !o.is_empty()));
    assert!(!eng.step_once(), "idle engine does no work");
}

/// SpecMode::Off never calls the runtime: the draft never runs, no counters.
#[test]
fn spec_off_unchanged() {
    let fx = fixture();
    let prompts = prompts3(&fx);
    let params = greedy(12);
    let want = reference(&fx, &prompts, &params);
    let (draft, dc) = counting(&fx.dir);
    let (target, tc) = counting(&fx.dir);
    let spec = model_setup(draft, 3, SpecMode::Off);
    let (mut eng, h) = build(&fx, target, Some(spec), engine_cfg(64, 256));
    let (got, steps) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want);
    assert_eq!(dc.total(), 0, "draft must never run with --spec off");
    assert_eq!(eng.target_forwards_for_test(tc.total()), steps);
    assert_eq!(h.spec_metrics(), SpecMetricsSnapshot::default());
}

// ─── N-gram source (15-03) ───────────────────────────────────────────────

use super::ngram::NgramDraft;
use crate::serving::sequence::Sequence;
use crate::serving::ngram_draft::NgramDraftConfig;

fn ngram_setup(k: usize) -> SpecSetup {
    SpecSetup {
        config: SpecConfig { mode: SpecMode::Fixed(DraftKind::Ngram), num_draft_tokens: k, ..SpecConfig::default() },
        draft: None,
    }
}

/// `period`-token pattern repeated to `len` tokens.
fn repeated(period: &[u32], len: usize) -> Vec<u32> {
    period.iter().copied().cycle().take(len).collect()
}

/// Wraps an `NgramDraft`, counting `on_remove` and recording, at every
/// `observe`, whether a sequence had to be re-initialised lazily.
struct ProbeNgram {
    inner: NgramDraft,
    removes: Arc<AtomicUsize>,
    lazy_rebuilds: Arc<AtomicUsize>,
    removed: std::collections::HashSet<SeqId>,
}

impl DraftSource for ProbeNgram {
    fn kind(&self) -> DraftKind {
        DraftKind::Ngram
    }
    fn max_k(&self) -> usize {
        self.inner.max_k()
    }
    fn on_admit(&mut self, seq: &Sequence) {
        self.inner.on_admit(seq)
    }
    fn on_remove(&mut self, seq_id: SeqId) {
        self.removes.fetch_add(1, Ordering::SeqCst);
        self.removed.insert(seq_id);
        self.inner.on_remove(seq_id)
    }
    fn debug_check(&self, seq: &Sequence) -> std::result::Result<(), String> {
        self.inner.debug_check(seq)
    }
    fn observe(&mut self, cx: &mut DraftCx, obs: &StepObservation) -> Result<()> {
        for o in obs.committed {
            if self.removed.remove(&o.seq_id) && self.inner.history_len(o.seq_id).is_none() {
                self.lazy_rebuilds.fetch_add(1, Ordering::SeqCst);
            }
        }
        self.inner.observe(cx, obs)?;
        for o in obs.committed {
            if let Some(seq) = cx.scheduler.get_sequence(o.seq_id) {
                if seq.is_running() {
                    assert_eq!(self.inner.history_len(o.seq_id), Some(seq.num_tokens()));
                }
            }
        }
        Ok(())
    }
    fn propose(&mut self, cx: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>> {
        self.inner.propose(cx, req)
    }
}

/// History == all_tokens after prefill chunks, plain decode and verify steps
/// with mixed accept counts (debug_check runs inside spec_invariants every step).
#[test]
fn ngram_history_tracks_all_tokens() {
    let fx = fixture();
    // 40-token repetitive prompt at budget 16: 3 prefill chunks.
    let prompts = vec![repeated(&[10, 11, 12, 13, 14, 15, 16], 40), repeated(&[20, 21, 22], 18)];
    let params = greedy(24);
    let (mut eng, h) = build(&fx, load(&fx.dir), Some(ngram_setup(4)), engine_cfg(64, 16));
    let (outs, _) = drive(&mut eng, &h, &prompts, &params, |e| e.spec_invariants().unwrap());
    let m = h.spec_metrics();
    assert!(m.offered(DraftKind::Ngram) > 0, "{m:?}");
    assert!(outs.iter().all(|o| !o.is_empty()));
}

/// Forced recompute preemption: on_remove drops the history; the requeued
/// sequence (no new admission) is rebuilt lazily from all_tokens.
#[test]
fn ngram_lazy_init_after_preempt() {
    let fx = fixture();
    let prompts = vec![repeated(&[10, 11, 12, 13, 14], 15), repeated(&[30, 31, 32], 15)];
    let params = greedy(30);
    let want = reference(&fx, &prompts, &params);
    let (mut eng, h) = build(&fx, load(&fx.dir), Some(ngram_setup(3)), engine_cfg(3, 256));
    let removes = Arc::new(AtomicUsize::new(0));
    let lazy = Arc::new(AtomicUsize::new(0));
    eng.spec_runtime.as_mut().unwrap().add_source(Box::new(ProbeNgram {
        inner: NgramDraft::new(NgramDraftConfig::default()),
        removes: removes.clone(),
        lazy_rebuilds: lazy.clone(),
        removed: Default::default(),
    }));
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert!(removes.load(Ordering::SeqCst) >= 3, "2 finishes + a preemption");
    assert!(lazy.load(Ordering::SeqCst) >= 1, "a preempted sequence must be rebuilt lazily");
    assert_eq!(got, want, "ngram output after preemption differs from spec off");
}

/// No repeated n-gram -> empty proposal; the engine treats the seq as k = 0.
#[test]
fn ngram_no_match_offers_zero() {
    let fx = fixture();
    let (mut eng, h) = build(&fx, load(&fx.dir), Some(ngram_setup(4)), engine_cfg(64, 256));
    let _rx = h.submit((10..40).collect(), greedy(8)).unwrap();
    assert!(eng.step_once()); // prefill
    let id: SeqId = 1; // first sequence id of a fresh scheduler
    assert!(SpecEngineCx::scheduler(&eng).get_sequence(id).is_some_and(|s| !s.is_prefill()));
    let mut rt = eng.spec_runtime.take().unwrap();
    let props = {
        let mut cx = SpecEngineCx::draft_cx(&eng, 256);
        rt.source_mut(DraftKind::Ngram).unwrap().propose(&mut cx, &[(id, 4)]).unwrap()
    };
    assert!(props[0].tokens.is_empty(), "{:?}", props[0].tokens);
    assert!(props[0].probs.is_none());
    eng.spec_runtime = Some(rt);
    // One more step: k = 0 -> plain decode, nothing offered.
    let before = h.spec_metrics();
    assert!(eng.step_once());
    let after = h.spec_metrics();
    assert_eq!(after.offered(DraftKind::Ngram), before.offered(DraftKind::Ngram));
    assert_eq!(after.verify_steps, before.verify_steps);
}

/// HARD: Fixed(Ngram) greedy == Off (tiny Llama, prompts with repeats).
#[test]
fn ngram_engine_greedy_equals_off() {
    ngram_engine_greedy_equals_off_body();
}

fn ngram_equality_prompts() -> Vec<Vec<u32>> {
    vec![
        repeated(&[10, 11, 12, 13], 24),
        repeated(&[40, 41, 42, 43, 44, 45], 30),
        [repeated(&[5, 6, 7], 12), (50..60).collect()].concat(),
    ]
}

/// Body of `ngram_engine_greedy_equals_off` on the suite device; returns
/// (prompts, spec-on output).
fn ngram_engine_greedy_equals_off_body() -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let fx = fixture();
    let prompts = ngram_equality_prompts();
    let params = greedy(32);
    let want = reference(&fx, &prompts, &params);
    let (target, counts) = counting(&fx.dir);
    let (mut eng, h) = build(&fx, target, Some(ngram_setup(5)), engine_cfg(64, 256));
    let (got, steps) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want);
    let m = h.spec_metrics();
    eprintln!("ngram: offered={} accepted={} verify={}", m.offered(DraftKind::Ngram), m.accepted(DraftKind::Ngram), m.verify_steps);
    assert!(m.offered(DraftKind::Ngram) > 0, "{m:?}");
    assert_eq!(eng.target_forwards_for_test(counts.total()), steps, "one target forward per engine step");
    (prompts, got)
}

// ─── MTP source (15-03) ──────────────────────────────────────────────────

use super::mtp::{MtpDraft, MtpProbe};
use crate::serving::testing::tiny_mimo::{self, write_tiny_mimo, TinyMimoVariant};

struct MimoFx {
    _tmp: tempfile::TempDir,
    dir: std::path::PathBuf,
}

fn mimo(variant: TinyMimoVariant) -> MimoFx {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("mimo");
    write_tiny_mimo(&dir, variant).unwrap();
    MimoFx { _tmp: tmp, dir }
}

fn build_dir(
    dir: &Path,
    target: Box<dyn ModelRunner>,
    spec: Option<SpecSetup>,
    cfg: ServingEngineConfig,
) -> (ServingEngineInner, EngineHandle) {
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    EngineHandle::build_engine(target, tok, tiny_mimo::EOS_TOKEN_ID, dev(), cfg, spec).unwrap()
}

fn spec_only(mode: SpecMode, k: usize, depth: usize) -> SpecSetup {
    SpecSetup {
        config: SpecConfig { mode, num_draft_tokens: k, mtp_depth: depth, ..SpecConfig::default() },
        draft: None,
    }
}

/// Swap in an MtpDraft whose state the test can read.
fn mtp_probe(eng: &mut ServingEngineInner, depth: usize) -> MtpProbe {
    let rt = eng.spec_runtime.as_mut().unwrap();
    let md = MtpDraft::new(depth, rt.metrics());
    let p = md.probe();
    rt.add_source(Box::new(md));
    p
}

fn mimo_reference(dir: &Path, prompts: &[Vec<u32>], params: &SamplingParams, cfg: ServingEngineConfig) -> Vec<Vec<u32>> {
    let (mut eng, h) = build_dir(dir, load(dir), None, cfg);
    drive(&mut eng, &h, prompts, params, |_| {}).0
}

/// Prompt tokens in 1..VOCAB (never EOS = 0).
fn mimo_prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1 + (i * 37 + seed * 11 + (i * i) % 13) % (tiny_mimo::VOCAB as u32 - 1)).collect()
}

/// Fresh prefill of the committed tokens (`all[..n-1]`, spec off, identity
/// slots) then MTP over every position: returns (argmax draft for the
/// frontier, kv caches) for comparison with the engine's pending draft.
fn fresh_mtp(dir: &Path, all: &[u32]) -> (u32, Vec<(Tensor, Tensor)>) {
    let m = load(dir);
    let dev = dev();
    let backend = detect_backend(Some(&dev));
    let kv = tiny_mimo::kv_caches(m.num_kv_layers(), DType::F32, &dev).unwrap();
    let n = all.len();
    assert!(n <= tiny_mimo::NUM_BLOCKS * 16, "fixture cache too small for {n} tokens");
    let b = tiny_mimo::rows_ctx(&all[..n - 1], 0, &dev).unwrap();
    let (_, hidden) = m.forward_with_hidden(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
    let mb = tiny_mimo::rows_ctx(&all[1..], 0, &dev).unwrap();
    let (logits, _) = m
        .mtp_forward(&hidden.unwrap(), &mb.input_ids, &mb.forward_context(&kv, backend.as_ref()), 0, &[n - 2])
        .unwrap();
    let d = logits.get(0).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
    (d, kv)
}

/// MTP K and V entries of cache layer `layer` at physical `slot`, flattened.
fn kv_entry(kv: &[(Tensor, Tensor)], layer: usize, slot: usize) -> Vec<f32> {
    let (k, v) = &kv[layer];
    let (b, o) = (slot / 16, slot % 16);
    let kk: Vec<f32> = k.get(b).unwrap().narrow(2, o, 1).unwrap().flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
    let vv: Vec<f32> = v.get(b).unwrap().narrow(2, o, 1).unwrap().flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
    [kk, vv].concat()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn mtp_kv_layer_allocated() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let (eng, _h) = build_dir(&fx.dir, load(&fx.dir), None, engine_cfg(16, 256));
    assert_eq!(eng.kv_caches_for_test().len(), tiny_mimo::NUM_LAYERS + 1);
    let lf = fixture();
    let (eng, _h) = build(&lf, load(&lf.dir), None, engine_cfg(16, 256));
    assert_eq!(eng.kv_caches_for_test().len(), tiny_llama::NUM_LAYERS);
}

/// BigramIdentity: the MTP layer predicts exactly the target's next token.
#[test]
fn mtp_identity_accepts() {
    mtp_identity_accepts_body();
}

fn mtp_identity_accepts_body() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let prompts = vec![mimo_prompt(1, 12), mimo_prompt(2, 20)];
    let params = greedy(32);
    let want = mimo_reference(&fx.dir, &prompts, &params, engine_cfg(32, 256));
    let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 1, 1)), engine_cfg(32, 256));
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want, "spec mtp output differs from spec off");
    let m = h.spec_metrics();
    let (off, acc) = (m.offered(DraftKind::Mtp), m.accepted(DraftKind::Mtp));
    eprintln!("mtp identity: offered={off} accepted={acc} verify={}", m.verify_steps);
    assert!(off > 0, "{m:?}");
    assert!(acc as f64 / off as f64 > 0.9, "acceptance {acc}/{off}");
    assert!(m.mtp_enabled);
}

/// HARD: one target forward per step with MTP active; mtp_forward separate.
#[test]
fn mtp_single_forward_per_step() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let (target, c) = counting(&fx.dir);
    let (mut eng, h) = build_dir(&fx.dir, target, Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 1, 1)), engine_cfg(32, 256));
    let (outs, steps) = drive(&mut eng, &h, &[mimo_prompt(3, 16)], &greedy(24), |_| {});
    let m = h.spec_metrics();
    assert!(m.verify_steps > 0);
    assert_eq!(eng.target_forwards_for_test(c.total()), steps, "exactly one target forward per engine step");
    assert_eq!(c.hidden.load(Ordering::SeqCst), steps, "every target forward carries the hidden (MTP model)");
    assert_eq!(c.mtp.load(Ordering::SeqCst), steps, "one MTP catch-up per target forward (depth 1)");
    assert!(eng.target_forwards_for_test(c.total()) < outs[0].len(), "MTP must save target forwards");
}

/// After spec steps with rollbacks, the pending MTP draft equals the one a
/// fresh prefill of the same committed tokens computes.
#[test]
fn mtp_pending_matches_fresh_prefill() {
    let fx = mimo(TinyMimoVariant::AttnNoisy);
    let prompt = mimo_prompt(4, 14);
    let params = greedy(40);
    let want = mimo_reference(&fx.dir, &[prompt.clone()], &params, engine_cfg(32, 256));
    let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 1, 1)), engine_cfg(32, 256));
    let probe = mtp_probe(&mut eng, 1);
    let mut snaps: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let (got, _) = drive(&mut eng, &h, &[prompt], &params, |e| {
        if let Some(seq) = SpecEngineCx::scheduler(e).get_sequence(1) {
            if seq.is_running() && !seq.is_prefill() {
                snaps.push((seq.all_tokens(), probe.pending(1).expect("pending draft")));
            }
        }
    });
    assert_eq!(got, want);
    let m = h.spec_metrics();
    eprintln!("mtp noisy: offered={} accepted={}", m.offered(DraftKind::Mtp), m.accepted(DraftKind::Mtp));
    assert!(m.offered(DraftKind::Mtp) > 0);
    assert!(snaps.len() >= 3);
    // Check the last snapshot plus a middle one (after mixed accept/reject).
    for (all, pending) in [&snaps[snaps.len() / 2], snaps.last().unwrap()] {
        let (d, _) = fresh_mtp(&fx.dir, all);
        assert_eq!(pending[0], d, "pending draft != fresh-prefill draft after {} tokens", all.len());
    }
}

/// Prefix-cache hit: B's catch-up starts at H from A's cached blocks.
///
/// Documented exception: the MTP KV entry at position H-1 encodes the
/// ORIGINATING sequence's x_H. When A and B share x_H (case 1) the pending
/// draft equals the fresh-prefill draft exactly. When they differ (case 2)
/// only draft quality may change: the MTP K/V at positions >= H (computed
/// row-locally from B's own hidden and tokens) still equal a fresh prefill,
/// and B's output equals spec off.
#[test]
fn mtp_prefix_hit_pending_matches_fresh() {
    let fx = mimo(TinyMimoVariant::AttnNoisy);
    let base = mimo_prompt(5, 60);
    let b_prompt: Vec<u32> = base[..50].to_vec();
    for (case, a_prompt) in [
        (1, [base[..50].to_vec(), vec![3, 4, 5]].concat()),
        (2, [base[..48].to_vec(), vec![(base[48] % 100) + 1, 9, 9]].concat()),
    ] {
        let params = greedy(6);
        let mut cfg = engine_cfg(32, 256);
        cfg.enable_prefix_cache = true;
        let want_b = mimo_reference(&fx.dir, &[b_prompt.clone()], &params, cfg.clone()).remove(0);
        let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 1, 1)), cfg);
        let probe = mtp_probe(&mut eng, 1);
        drive(&mut eng, &h, &[a_prompt], &params, |_| {});
        let hits_before = h.prefix_cache_hit_tokens();
        // B (seq id 2): capture its first pending draft and its MTP KV.
        let mut first: Option<(Vec<u32>, u32, Vec<Vec<f32>>)> = None;
        let (got, _) = drive(&mut eng, &h, &[b_prompt.clone()], &params, |e| {
            if first.is_some() {
                return;
            }
            let s = SpecEngineCx::scheduler(e);
            let Some(seq) = s.get_sequence(2) else { return };
            if seq.is_running() && !seq.is_prefill() {
                let kv = s.kv_cache();
                let entries = (48..seq.num_computed_tokens())
                    .map(|q| kv_entry(e.kv_caches_for_test(), tiny_mimo::NUM_LAYERS, kv.compute_slot(&seq.blocks, q).unwrap()))
                    .collect();
                first = Some((seq.all_tokens(), probe.pending(2).expect("pending")[0], entries));
            }
        });
        let hit = h.prefix_cache_hit_tokens() - hits_before;
        assert_eq!(hit, 48, "case {case}: B must hit the 3-block prefix");
        assert_eq!(got[0], want_b, "case {case}: output != spec off");
        let (all, pending, entries) = first.expect("B never decoded");
        let (d, fresh_kv) = fresh_mtp(&fx.dir, &all);
        for (i, e) in entries.iter().enumerate() {
            let q = 48 + i;
            let f = kv_entry(&fresh_kv, tiny_mimo::NUM_LAYERS, q);
            assert!(max_diff(e, &f) < 1e-4, "case {case}: MTP KV at position {q} differs");
        }
        if case == 1 {
            assert_eq!(pending, d, "case 1: pending draft != fresh-prefill draft");
        }
    }
}

/// --spec ngram on an MTP model: MTP catch-up still runs every step.
#[test]
fn mtp_catchup_runs_when_other_source_selected() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let (target, c) = counting(&fx.dir);
    let (mut eng, h) = build_dir(&fx.dir, target, Some(spec_only(SpecMode::Fixed(DraftKind::Ngram), 4, 1)), engine_cfg(32, 256));
    let probe = mtp_probe(&mut eng, 1);
    let prompt = repeated(&[10, 11, 12, 13, 14, 15], 24);
    let mut last_rows = 0u64;
    let mut last_computed = 0usize;
    let (_, steps) = drive(&mut eng, &h, &[prompt], &greedy(24), |e| {
        // spec_invariants (MtpDraft::debug_check: pending exists) ran already.
        let rows = probe.catchup_rows();
        if let Some(seq) = SpecEngineCx::scheduler(e).get_sequence(1) {
            let computed = seq.num_computed_tokens();
            if computed > last_computed && seq.is_running() {
                // Every committed position got its MTP catch-up row.
                assert_eq!(rows - last_rows, (computed - last_computed) as u64, "catch-up rows != committed positions");
            }
            last_computed = computed;
        }
        last_rows = rows;
    });
    let m = h.spec_metrics();
    assert!(m.offered(DraftKind::Ngram) > 0, "{m:?}");
    assert_eq!(m.offered(DraftKind::Mtp), 0);
    assert_eq!(c.mtp.load(Ordering::SeqCst), steps, "one catch-up per target forward");
}

/// Preemption drops the pending draft; re-prefill rebuilds it.
#[test]
fn mtp_preempt_clears_pending() {
    let fx = mimo(TinyMimoVariant::AttnNoisy);
    let prompts = vec![mimo_prompt(6, 15), mimo_prompt(7, 15)];
    let params = greedy(30);
    let want = mimo_reference(&fx.dir, &prompts, &params, engine_cfg(64, 256));
    let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 1, 1)), engine_cfg(3, 256));
    let probe = mtp_probe(&mut eng, 1);
    let mut saw_waiting = false;
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |e| {
        for id in [1, 2] {
            if let Some(seq) = SpecEngineCx::scheduler(e).get_sequence(id) {
                if !seq.is_running() && !seq.is_finished() && seq.num_tokens() > seq.prompt_tokens.len() {
                    saw_waiting = true;
                    assert!(probe.pending(id).is_none(), "preempted seq {id} kept its pending draft");
                }
            }
        }
    });
    assert!(saw_waiting, "no preemption happened");
    assert_eq!(got, want, "output after preemption differs from spec off");
}

/// --mtp-depth 2: chained drafts (up to 2 per step); output == spec off.
#[test]
fn mtp_depth_2_flag() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let prompts = vec![mimo_prompt(8, 13)];
    let params = greedy(30);
    let want = mimo_reference(&fx.dir, &prompts, &params, engine_cfg(32, 256));
    let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 2, 2)), engine_cfg(32, 256));
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want);
    let m = h.spec_metrics();
    eprintln!("mtp depth 2: offered={} accepted={} verify={}", m.offered(DraftKind::Mtp), m.accepted(DraftKind::Mtp), m.verify_steps);
    assert!(m.offered(DraftKind::Mtp) > m.verify_steps, "depth 2 must offer more than one token per step: {m:?}");
}

// ─── Auto mode (15-05 adaptive selector) ─────────────────────────────────

fn auto_setup(k: usize, dwell: usize) -> SpecSetup {
    let mut config = SpecConfig { mode: SpecMode::Auto, num_draft_tokens: k, ..SpecConfig::default() };
    config.selector.dwell = dwell;
    SpecSetup { config, draft: None }
}

/// Auto on tiny MiMo BigramIdentity: output equals spec off and MTP is
/// chosen (from its prior) at least once.
#[test]
fn auto_mode_runs_on_tiny_mimo() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let prompts = vec![mimo_prompt(1, 12)];
    let params = greedy(32);
    let want = mimo_reference(&fx.dir, &prompts, &params, engine_cfg(32, 256));
    let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(auto_setup(3, 8)), engine_cfg(32, 256));
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want, "spec auto output differs from spec off");
    let m = h.spec_metrics();
    eprintln!("auto tiny_mimo: {m:?}");
    assert!(m.offered(DraftKind::Mtp) > 0, "MTP never chosen: {m:?}");
}

/// Auto switches mid-request from MTP (first pick, no n-gram estimate) to
/// n-gram once the greedy output cycles and the free shadow sees it.
#[test]
fn auto_switches_to_ngram_on_cycle() {
    let fx = mimo(TinyMimoVariant::BigramIdentity);
    let prompts = vec![mimo_prompt(1, 12)];
    let params = greedy(96);
    let want = mimo_reference(&fx.dir, &prompts, &params, engine_cfg(32, 256));
    let (mut eng, h) = build_dir(&fx.dir, load(&fx.dir), Some(auto_setup(3, 2)), engine_cfg(32, 256));
    let (got, _) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want, "spec auto output differs from spec off");
    eprintln!("output: {:?}", got[0]);
    let m = h.spec_metrics();
    eprintln!("auto switch: {m:?}");
    assert!(m.offered(DraftKind::Mtp) > 0, "{m:?}");
    assert!(m.offered(DraftKind::Ngram) > 0, "{m:?}");
    assert!(m.switches_to(DraftKind::Ngram) > 0, "{m:?}");
}

// ─── CUDA: verify through padded decode graphs (15-06) ───────────────────

/// GPU-only engine tests (always CUDA, independent of the suite device).
/// They capture CUDA graphs, and a capture is context-wide: any CUDA work
/// from another test thread can invalidate it. So they run only in GPU
/// suite mode (`CRABINFER_TEST_DEVICE=cuda ... -- --test-threads=1`) and
/// skip with a message otherwise or when no CUDA device is present.
#[cfg(feature = "cuda")]
mod cuda_graph_tests {
    use super::*;
    use crate::serving::testing::{cuda_test_device, gpu_test_lock};

    fn cuda() -> Option<Device> {
        if !std::env::var("CRABINFER_TEST_DEVICE").is_ok_and(|v| v == "cuda") {
            eprintln!("skipping: graph-capture test; run with CRABINFER_TEST_DEVICE=cuda --test-threads=1");
            return None;
        }
        let d = cuda_test_device();
        if d.is_none() {
            eprintln!("skipping: no CUDA device");
        }
        d
    }

    fn load_on(dir: &Path, dev: &Device, dt: DType) -> Box<dyn ModelRunner> {
        load_model_from_safetensors(dir, dev, QuantizationMethod::None, dt).unwrap()
    }

    fn cfg_on(graphs: bool, max_graph_bs: usize) -> ServingEngineConfig {
        ServingEngineConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: 256,
            block_size: 16,
            num_kv_cache_blocks: Some(64),
            enable_prefix_cache: false,
            enforce_eager: !graphs,
            max_cuda_graph_batch_size: max_graph_bs,
            watermark_low: 2.0,
            watermark_high: 2.0,
            ..ServingEngineConfig::default()
        }
    }

    struct GpuRun {
        outs: Vec<Vec<u32>>,
        steps: usize,
        m: SpecMetricsSnapshot,
        verify_replays: u64,
        padded_replays: u64,
        replays: u64,
        captured_before: u64,
        captured_after: u64,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_on(
        dev: &Device,
        dir: &Path,
        eos: u32,
        target: Box<dyn ModelRunner>,
        spec: Option<SpecSetup>,
        cfg: ServingEngineConfig,
        prompts: &[Vec<u32>],
        params: &SamplingParams,
        after_warmup: impl FnOnce(&mut ServingEngineInner),
    ) -> GpuRun {
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let graphs = !cfg.enforce_eager;
        let (mut eng, h) = EngineHandle::build_engine(target, tok, eos, dev.clone(), cfg, spec).unwrap();
        if graphs {
            eng.warmup_graphs_for_test();
        }
        after_warmup(&mut eng);
        let captured_before = h.cuda_graphs_captured();
        let (outs, steps) = drive(&mut eng, &h, prompts, params, |_| {});
        GpuRun {
            outs,
            steps,
            m: h.spec_metrics(),
            verify_replays: eng.verify_graph_replays_for_test(),
            padded_replays: eng.verify_padded_replays_for_test(),
            replays: h.cuda_graph_replays(),
            captured_before,
            captured_after: h.cuda_graphs_captured(),
        }
    }

    fn ngram_prompts() -> Vec<Vec<u32>> {
        vec![
            repeated(&[10, 11, 12, 13], 24),
            repeated(&[40, 41, 42, 43, 44, 45], 30),
            [repeated(&[5, 6, 7], 12), (50..60).collect()].concat(),
        ]
    }

    /// N-gram verify replays decode graphs (padded rows -> scratch block) on
    /// CUDA, F32 and BF16, and greedy output equals spec-off eager on the
    /// same device.
    #[test]
    fn spec_verify_graph_replay() {
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let fx = fixture();
        let prompts = ngram_prompts();
        let params = greedy(32);
        for dt in [DType::F32, DType::BF16] {
            let off = run_on(&dev, &fx.dir, EOS_TOKEN_ID, load_on(&fx.dir, &dev, dt), None, cfg_on(false, 32), &prompts, &params, |_| {});
            let spec = run_on(
                &dev,
                &fx.dir,
                EOS_TOKEN_ID,
                load_on(&fx.dir, &dev, dt),
                Some(ngram_setup(5)),
                cfg_on(true, 32),
                &prompts,
                &params,
                |_| {},
            );
            eprintln!(
                "{dt:?}: verify_steps={} verify_replays={} replays={} offered={} accepted={}",
                spec.m.verify_steps,
                spec.verify_replays,
                spec.replays,
                spec.m.offered(DraftKind::Ngram),
                spec.m.accepted(DraftKind::Ngram)
            );
            assert_eq!(spec.outs, off.outs, "{dt:?}: graph-replayed spec output != spec-off eager");
            assert!(spec.m.verify_steps > 0, "{dt:?}: no verify step");
            assert!(spec.verify_replays > 0, "{dt:?}: verify never replayed a graph");
            assert!(spec.replays >= spec.verify_replays, "{dt:?}: replay counter not shared");
            // A verify runs eager only on the step that lazily captures its
            // exact size.
            let lazy = spec.captured_after - spec.captured_before;
            assert!(spec.m.verify_steps - spec.verify_replays <= lazy, "{dt:?}: eager verifies without a capture");
            assert_eq!(spec.padded_replays, 0, "{dt:?}: exact sizes were capturable");

            // Only power-of-two sizes capturable, one sequence at k = 2
            // (R = 3): verify pads up to 4 through the scratch block, output
            // unchanged.
            let one = vec![repeated(&[10, 11, 12, 13], 24)];
            let off1 = run_on(&dev, &fx.dir, EOS_TOKEN_ID, load_on(&fx.dir, &dev, dt), None, cfg_on(false, 32), &one, &params, |_| {});
            let pad = run_on(
                &dev,
                &fx.dir,
                EOS_TOKEN_ID,
                load_on(&fx.dir, &dev, dt),
                Some(ngram_setup(2)),
                cfg_on(true, 32),
                &one,
                &params,
                |e| e.block_graph_sizes_for_test(&(1..=32).filter(|n: &usize| !n.is_power_of_two()).collect::<Vec<_>>()),
            );
            eprintln!(
                "{dt:?} padded: verify_steps={} verify_replays={} padded={} accepted={}",
                pad.m.verify_steps, pad.verify_replays, pad.padded_replays, pad.m.accepted(DraftKind::Ngram)
            );
            assert_eq!(pad.outs, off1.outs, "{dt:?}: padded verify output != spec-off eager");
            assert!(pad.padded_replays > 0, "{dt:?}: no padded verify replay");
            assert_eq!(pad.verify_replays, pad.m.verify_steps, "{dt:?}: every verify replays (exact or padded)");
        }
    }

    /// HARD on CUDA: one target forward (eager forward OR graph replay) per
    /// engine step, with graphs on.
    #[test]
    fn spec_single_forward_cuda() {
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let fx = fixture();
        let c = Counts::default();
        let target: Box<dyn ModelRunner> = Box::new(CountingModel { inner: load_on(&fx.dir, &dev, DType::F32), c: c.clone() });
        let mut base = 0;
        let r = run_on(
            &dev,
            &fx.dir,
            EOS_TOKEN_ID,
            target,
            Some(ngram_setup(5)),
            cfg_on(true, 32),
            &ngram_prompts(),
            &greedy(32),
            |_| base = c.total(),
        );
        // A capture also calls forward once (recorded, not run): plain decode
        // lazily captures its exact batch size (3 here) during the run.
        let lazy = (r.captured_after - r.captured_before) as usize;
        let eager = c.total() - base - lazy;
        eprintln!("steps={} eager={eager} replays={} verify_replays={}", r.steps, r.replays, r.verify_replays);
        assert!(r.verify_replays > 0);
        assert_eq!(eager + r.replays as usize, r.steps, "one target forward or replay per step");
    }

    /// MTP verify stays eager on CUDA (graph output has no hidden state);
    /// output equals spec-off.
    #[test]
    fn spec_mtp_eager_cuda() {
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let fx = mimo(TinyMimoVariant::BigramIdentity);
        let prompts = vec![mimo_prompt(1, 12), mimo_prompt(2, 9)];
        let params = greedy(24);
        let off = run_on(&dev, &fx.dir, tiny_mimo::EOS_TOKEN_ID, load_on(&fx.dir, &dev, DType::F32), None, cfg_on(false, 32), &prompts, &params, |_| {});
        let spec = run_on(
            &dev,
            &fx.dir,
            tiny_mimo::EOS_TOKEN_ID,
            load_on(&fx.dir, &dev, DType::F32),
            Some(spec_only(SpecMode::Fixed(DraftKind::Mtp), 3, 1)),
            cfg_on(true, 32),
            &prompts,
            &params,
            |_| {},
        );
        eprintln!("mtp cuda: {:?} verify_replays={}", spec.m, spec.verify_replays);
        assert_eq!(spec.outs, off.outs);
        assert!(spec.m.accepted(DraftKind::Mtp) > 0, "{:?}", spec.m);
        assert_eq!(spec.verify_replays, 0, "MTP verify must run eager");
    }

    /// R = 4 seqs x (k+1) = 24 rows > largest capture size 16: that verify
    /// runs eager (explicit fallback), output equals spec-off, no panic.
    #[test]
    fn spec_verify_rows_exceed_graphs() {
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let fx = fixture();
        let prompts = vec![
            repeated(&[10, 11, 12, 13], 24),
            repeated(&[40, 41, 42], 30),
            repeated(&[20, 21, 22, 23, 24], 25),
            repeated(&[60, 61], 20),
        ];
        let params = greedy(24);
        let off = run_on(&dev, &fx.dir, EOS_TOKEN_ID, load_on(&fx.dir, &dev, DType::F32), None, cfg_on(false, 16), &prompts, &params, |_| {});
        let spec = run_on(
            &dev,
            &fx.dir,
            EOS_TOKEN_ID,
            load_on(&fx.dir, &dev, DType::F32),
            Some(ngram_setup(7)),
            cfg_on(true, 16),
            &prompts,
            &params,
            |_| {},
        );
        let eager_verifies = spec.m.verify_steps - spec.verify_replays;
        eprintln!("rows>graphs: verify_steps={} replays={} eager={eager_verifies}", spec.m.verify_steps, spec.verify_replays);
        assert_eq!(spec.outs, off.outs);
        assert!(eager_verifies > 0, "no verify exceeded the largest graph: {:?}", spec.m);
    }

    /// The scratch block is reserved once (graphs + spec on) and never
    /// handed to a sequence.
    #[test]
    fn spec_scratch_block_reserved() {
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let fx = fixture();
        let tok = Tokenizer::from_file(fx.dir.join("tokenizer.json")).unwrap();
        let (mut eng, h) = EngineHandle::build_engine(
            load_on(&fx.dir, &dev, DType::F32),
            tok.clone(),
            EOS_TOKEN_ID,
            dev.clone(),
            cfg_on(true, 32),
            Some(ngram_setup(5)),
        )
        .unwrap();
        let scratch = eng.graph_scratch_block_for_test().expect("scratch reserved") as usize;
        let mut seen = std::collections::HashSet::new();
        let prompts = ngram_prompts();
        let mut rxs: Vec<_> = prompts.iter().map(|p| h.submit(p.clone(), greedy(24)).unwrap()).collect();
        for _ in 0..400 {
            eng.step_once();
            for id in 0..64u64 {
                if let Some(s) = SpecEngineCx::scheduler(&eng).get_sequence(id) {
                    seen.extend(s.blocks.block_ids.iter().copied());
                }
            }
            for rx in rxs.iter_mut() {
                while rx.try_recv().is_ok() {}
            }
        }
        assert!(!seen.is_empty());
        assert!(!seen.contains(&scratch), "scratch block {scratch} handed to a sequence");
        // Spec off or eager: no scratch.
        let (eng2, _) = EngineHandle::build_engine(load_on(&fx.dir, &dev, DType::F32), tok, EOS_TOKEN_ID, dev.clone(), cfg_on(true, 32), None).unwrap();
        assert!(eng2.graph_scratch_block_for_test().is_none());
    }

    fn gpu_lock_or_skip() -> std::sync::MutexGuard<'static, ()> {
        gpu_test_lock()
    }

    /// Pitfall 6 on the GPU: logits of R expanded verify rows (one forward at
    /// GEMM M = R, and M = 8 with scratch padding rows as a graph replay
    /// runs) vs R sequential 1-row decodes of the same positions, tiny Llama
    /// on CUDA. F32 must agree to ~1e-4; BF16 (weights, activations, KV)
    /// drifts by rounding only. Also a decode row inside a mixed
    /// chunked-prefill batch vs alone. The measured BF16 drift bounds the
    /// equivalence harness's near-tie tolerance
    /// (`testing::BF16_NEAR_TIE_NATS` >= 2 x drift is asserted here).
    #[test]
    fn bf16_verify_vs_decode_logit_drift() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::BLOCK_SIZE;
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let fx = fixture();
        for dt in [DType::F32, DType::BF16] {
            let model = load_on(&fx.dir, &dev, dt);
            let backend = detect_backend(Some(&dev));
            let nblocks = 8;
            let kv = allocate_kv_caches(
                tiny_llama::NUM_LAYERS, nblocks, tiny_llama::NUM_KV_HEADS, tiny_llama::HEAD_SIZE, BLOCK_SIZE, dt, &dev,
            )
            .unwrap();
            // Sequence A: blocks 0..3; sequence B (mixed batch): 3..6;
            // scratch: block 7.
            let table: Vec<u32> = vec![0, 1, 2];
            let table_b: Vec<u32> = vec![3, 4, 5];
            let prompt: Vec<u32> = (10..31).collect();
            let mut pre = RowsMeta { query_start_loc: vec![0], ..Default::default() };
            let slots: Vec<u32> = (0..prompt.len() as u32).collect();
            pre.push_chunk(&prompt, 0, &slots, table.clone());
            let b = pre.upload(&dev).unwrap();
            model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            let p = prompt.len();
            let mut worst = 0f32;
            for r in [2usize, 4, 6, 8] {
                let mut meta = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
                for j in 0..r {
                    meta.push_decode_row(40 + j as u32, p + j, (p + j) as u32, table.clone());
                }
                let copy = |kv: &[(Tensor, Tensor)]| -> Vec<(Tensor, Tensor)> {
                    kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect()
                };
                let to_rows = |l: Tensor, n: usize| -> Vec<Vec<f32>> {
                    l.narrow(0, 0, n).unwrap().to_dtype(DType::F32).unwrap().to_vec2().unwrap()
                };
                // Sequential 1-row decodes (M = 1).
                let kv_seq = copy(&kv);
                let mut seq_rows = Vec::new();
                for j in 0..r {
                    let b = meta.subset(&[j]).upload(&dev).unwrap();
                    let l = model.forward(&b.input_ids, &b.forward_context(&kv_seq, backend.as_ref())).unwrap();
                    seq_rows.extend(to_rows(l, 1));
                }
                // Expanded (M = R) and padded (M = 8, scratch block nblocks-1).
                let kv_exp = copy(&kv);
                let b = meta.upload(&dev).unwrap();
                let exp = to_rows(model.forward(&b.input_ids, &b.forward_context(&kv_exp, backend.as_ref())).unwrap(), r);
                let kv_pad = copy(&kv);
                let padded = verify::pad_rows(&meta, 8, (nblocks - 1) as u32, BLOCK_SIZE);
                let b = padded.upload(&dev).unwrap();
                let pad = to_rows(model.forward(&b.input_ids, &b.forward_context(&kv_pad, backend.as_ref())).unwrap(), r);
                let d = |a: &[Vec<f32>], b: &[Vec<f32>]| {
                    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
                };
                let (de, dp) = (d(&exp, &seq_rows), d(&pad, &seq_rows));
                eprintln!("{dt:?} R={r}: max|logit(M=R) - logit(M=1)| = {de:.6}, padded M=8: {dp:.6}");
                worst = worst.max(de).max(dp);
            }
            // Mixed batch (what the spec-off reference runs while a later
            // request's chunked prefill is co-scheduled): A's decode row
            // next to a 24-token prefill chunk of B, through the prefill
            // attention path, vs A's decode alone.
            let mut mixed_worst = 0f32;
            for chunk in [8usize, 24] {
                let kv_m = kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect::<Vec<_>>();
                let mut m = RowsMeta { query_start_loc: vec![0], ..Default::default() };
                let toks_b: Vec<u32> = (60..60 + chunk as u32).collect();
                let slots_b: Vec<u32> = (48..48 + chunk as u32).collect();
                m.push_chunk(&toks_b, 0, &slots_b, table_b.clone());
                m.push_chunk(&[40], p, &[p as u32], table.clone());
                m.is_all_decode = false;
                let b = m.upload(&dev).unwrap();
                let l = model.forward(&b.input_ids, &b.forward_context(&kv_m, backend.as_ref())).unwrap();
                let got: Vec<f32> = l.get(chunk).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
                let kv_d = kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect::<Vec<_>>();
                let mut one = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
                one.push_decode_row(40, p, p as u32, table.clone());
                let b = one.upload(&dev).unwrap();
                let l = model.forward(&b.input_ids, &b.forward_context(&kv_d, backend.as_ref())).unwrap();
                let want: Vec<f32> = l.get(0).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
                let dm = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                eprintln!("{dt:?} mixed (prefill chunk {chunk} + 1 decode row): max|logit - logit(decode M=1)| = {dm:.6}");
                mixed_worst = mixed_worst.max(dm);
            }
            eprintln!("{dt:?}: worst verify drift {worst:.6}, worst mixed-batch drift {mixed_worst:.6}");
            if dt == DType::F32 {
                assert!(worst.max(mixed_worst) < 1e-3, "F32 drift {worst} / {mixed_worst}");
            } else {
                // Verify rows themselves stay at rounding noise.
                assert!(worst < 1e-3, "BF16 verify drift {worst}");
                let bound = crate::serving::testing::BF16_NEAR_TIE_NATS;
                assert!(2.0 * worst.max(mixed_worst) <= bound, "BF16 drift {mixed_worst} exceeds the near-tie bound {bound}");
            }
        }
    }

    /// Pitfall 6 on a REAL model (DRAFT-04 GPU investigation): logits of one
    /// verify forward over R expanded rows vs R sequential 1-row decodes of
    /// the same positions (deep-copied KV), after a 40-token prefill, for
    /// KV dtype F32 and BF16 (the server default on sm_86). Also the max
    /// K/V difference the verify wrote vs the decodes. Prints only.
    /// Model: CRABINFER_COST_MODEL (default SmolLM2-360M Q8_0 GGUF).
    #[test]
    #[ignore = "needs a real model on disk and a CUDA GPU; prints verify-vs-decode drift"]
    fn real_verify_vs_decode_drift() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::BLOCK_SIZE;
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let home = std::path::PathBuf::from(std::env::var("HOME").unwrap());
        let model_path = std::env::var("CRABINFER_COST_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            home.join(".crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf")
        });
        if !model_path.exists() {
            eprintln!("skipping: {} missing", model_path.display());
            return;
        }
        let model: Box<dyn ModelRunner> = if model_path.is_dir() {
            let dt = crate::serving::quantization::resolve_serving_dtype(Default::default(), &dev).unwrap();
            load_model_from_safetensors(&model_path, &dev, QuantizationMethod::None, dt).unwrap()
        } else {
            let mut f = std::fs::File::open(&model_path).unwrap();
            let ct = candle_core::quantized::gguf_file::Content::read(&mut f).unwrap();
            crate::serving::models::load_model_from_gguf(ct, &mut f, &dev, QuantizationMethod::None).unwrap()
        };
        let cfg = model.config().clone();
        let backend = detect_backend(Some(&dev));
        let nblocks = 8;
        let table: Vec<u32> = (0..nblocks as u32).collect();
        let prompt: Vec<u32> = (0..40u32).map(|i| 300 + (i * 97) % 4000).collect();
        let p = prompt.len();
        let to_rows = |l: Tensor| -> Vec<Vec<f32>> { l.to_dtype(DType::F32).unwrap().to_vec2().unwrap() };
        let kv_at = |kv: &[(Tensor, Tensor)], slot: usize| -> Vec<f32> {
            let mut out = Vec::new();
            for (k, v) in kv {
                for t in [k, v] {
                    let (b, o) = (slot / BLOCK_SIZE, slot % BLOCK_SIZE);
                    out.extend(t.get(b).unwrap().narrow(2, o, 1).unwrap().flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap());
                }
            }
            out
        };
        let maxd = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("real verify vs decode drift: model={}", model_path.display());
        for kv_dt in [DType::F32, DType::BF16] {
            let kv = allocate_kv_caches(cfg.num_layers, nblocks, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, kv_dt, &dev).unwrap();
            let mut pre = RowsMeta { query_start_loc: vec![0], ..Default::default() };
            let slots: Vec<u32> = (0..p as u32).collect();
            pre.push_chunk(&prompt, 0, &slots, table.clone());
            let b = pre.upload(&dev).unwrap();
            let pl = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            let t0 = pl.get(p - 1).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
            for r in [2usize, 4, 6, 8] {
                // Drafts = a plausible continuation (sequential greedy).
                let mut toks = vec![t0];
                let kv_seq: Vec<_> = kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect();
                let mut seq_rows = Vec::new();
                for j in 0..r {
                    let mut m = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
                    m.push_decode_row(toks[j], p + j, (p + j) as u32, table.clone());
                    let b = m.upload(&dev).unwrap();
                    let row = to_rows(model.forward(&b.input_ids, &b.forward_context(&kv_seq, backend.as_ref())).unwrap()).remove(0);
                    let next = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    seq_rows.push(row);
                    toks.push(next);
                }
                let kv_ver: Vec<_> = kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect();
                let mut m = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
                for j in 0..r {
                    m.push_decode_row(toks[j], p + j, (p + j) as u32, table.clone());
                }
                let b = m.upload(&dev).unwrap();
                let ver = to_rows(model.forward(&b.input_ids, &b.forward_context(&kv_ver, backend.as_ref())).unwrap());
                let dl = ver.iter().zip(&seq_rows).map(|(a, b)| maxd(a, b)).fold(0f32, f32::max);
                let dkv = (0..r).map(|j| maxd(&kv_at(&kv_ver, p + j), &kv_at(&kv_seq, p + j))).fold(0f32, f32::max);
                let argmax_eq = ver.iter().zip(&seq_rows).all(|(a, b)| {
                    let am = |v: &Vec<f32>| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
                    am(a) == am(b)
                });
                eprintln!(
                    "kv={kv_dt:?} R={r}: max|logit(verify M=R) - logit(decode M=1)| = {dl:.6}  max|KV diff| = {dkv:.6}  argmax equal: {argmax_eq}"
                );
            }
        }
    }

    /// Verify cost curve on a real model: wall time of ONE verify forward of
    /// R expanded rows (one sequence at context `p`), R = 1..8, graph replay
    /// (padded to the capture size) vs eager, synced like the runtime
    /// (on-device argmax + host copy). Prints a table; asserts nothing but
    /// finiteness. Model: CRABINFER_COST_MODEL (GGUF file or safetensors
    /// dir; default SmolLM2-360M Q8_0 GGUF), tokenizer from
    /// CRABINFER_COST_TOKENIZER (default the local SmolLM2 tokenizer.json).
    #[test]
    #[ignore = "needs a real model on disk and a CUDA GPU; prints the verify cost curve"]
    fn verify_cost_curve_real() {
        let _g = gpu_lock_or_skip();
        let Some(dev) = cuda() else { return };
        let home = std::path::PathBuf::from(std::env::var("HOME").unwrap());
        let model_path = std::env::var("CRABINFER_COST_MODEL").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            home.join(".crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf")
        });
        let tok_path = std::env::var("CRABINFER_COST_TOKENIZER").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            home.join(".crabinfer/models/smollm2-360m-instruct-st/tokenizer.json")
        });
        if !model_path.exists() || !tok_path.exists() {
            eprintln!("skipping: {} or {} missing", model_path.display(), tok_path.display());
            return;
        }
        let load_real = || -> Box<dyn ModelRunner> {
            if model_path.is_dir() {
                let dt = crate::serving::quantization::resolve_serving_dtype(Default::default(), &dev).unwrap();
                load_model_from_safetensors(&model_path, &dev, QuantizationMethod::None, dt).unwrap()
            } else {
                let mut f = std::fs::File::open(&model_path).unwrap();
                let ct = candle_core::quantized::gguf_file::Content::read(&mut f).unwrap();
                crate::serving::models::load_model_from_gguf(ct, &mut f, &dev, QuantizationMethod::None).unwrap()
            }
        };
        let iters: usize = std::env::var("CRABINFER_COST_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
        let ctxs: Vec<usize> = std::env::var("CRABINFER_COST_CTX")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![128, 512]);
        let cfg = |graphs: bool| ServingEngineConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: 512,
            block_size: 16,
            num_kv_cache_blocks: Some(80),
            enable_prefix_cache: false,
            enforce_eager: !graphs,
            max_cuda_graph_batch_size: 32,
            ..ServingEngineConfig::default()
        };
        let spec = || Some(SpecSetup { config: SpecConfig { mode: SpecMode::Fixed(DraftKind::Ngram), ..SpecConfig::default() }, draft: None });
        let mut engines = Vec::new();
        for graphs in [true, false] {
            let tok = Tokenizer::from_file(&tok_path).unwrap();
            let (mut eng, _h) = EngineHandle::build_engine(load_real(), tok, 2, dev.clone(), cfg(graphs), spec()).unwrap();
            if graphs {
                eng.warmup_graphs_for_test();
            }
            engines.push((graphs, eng, _h));
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        eprintln!("verify cost curve: model={} iters={iters}", model_path.display());
        eprintln!("ctx  R  graph_ms  graph/R1  eager_ms  eager/R1  graph_size");
        for &p in &ctxs {
            let mut base = [0f64; 2];
            for r in 1..=8usize {
                let mut meta = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
                let table: Vec<u32> = (0..((p + 8) / 16 + 1) as u32).collect();
                for j in 0..r {
                    meta.push_decode_row(100 + j as u32, p + j, (p + j) as u32, table.clone());
                }
                let mut ms = [0f64; 2];
                for (i, (_graphs, eng, _)) in engines.iter_mut().enumerate() {
                    let before = eng.verify_graph_replays_for_test();
                    let mut ts = Vec::with_capacity(iters);
                    for it in 0..iters + 3 {
                        let t0 = std::time::Instant::now();
                        let (logits, _) = SpecEngineCx::spec_target_forward(eng, &meta, false).unwrap();
                        let am: Vec<u32> = logits.argmax(candle_core::D::Minus1).unwrap().to_vec1().unwrap();
                        let dt = t0.elapsed().as_secs_f64() * 1e3;
                        assert_eq!(am.len(), r);
                        if it >= 3 {
                            ts.push(dt);
                        }
                    }
                    if i == 0 {
                        assert!(eng.verify_graph_replays_for_test() > before, "R={r}: graph engine did not replay");
                    }
                    ms[i] = median(ts);
                }
                if r == 1 {
                    base = ms;
                }
                let gs = engines[0].1.last_verify_graph_size_for_test();
                eprintln!(
                    "{p:<4} {r}  {:>8.3}  {:>8.3}  {:>8.3}  {:>8.3}  {gs}",
                    ms[0],
                    ms[0] / base[0],
                    ms[1],
                    ms[1] / base[1]
                );
            }
        }
    }
}

// ─── Metal (22-03) ───────────────────────────────────────────────────────

/// Named Metal tests for the speculative path (MSPEC-01). All are
/// `#[ignore]` (need an Apple GPU) and run from scripts/metal-local.sh.
#[cfg(feature = "metal")]
mod metal_spec_tests {
    use super::*;
    use crate::serving::testing::{metal_test_device, with_suite_device};

    /// Cross-device near-tie bound (logit gap, nats); same as 22-02.
    const GAP_TOL: f32 = 1e-3;

    /// CPU F32 top-2 logit gap of the next token after `tokens` (tiny
    /// Llama, one prefill forward).
    fn cpu_top2_gap(tokens: &[u32]) -> f32 {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::BLOCK_SIZE;
        let fx = fixture();
        let dev = Device::Cpu;
        let model = load_model_from_safetensors(&fx.dir, &dev, QuantizationMethod::None, DType::F32).unwrap();
        let backend = detect_backend(Some(&dev));
        let nblocks = tokens.len().div_ceil(BLOCK_SIZE).max(1);
        let kv = allocate_kv_caches(
            tiny_llama::NUM_LAYERS, nblocks, tiny_llama::NUM_KV_HEADS, tiny_llama::HEAD_SIZE, BLOCK_SIZE, DType::F32, &dev,
        )
        .unwrap();
        let mut m = RowsMeta { query_start_loc: vec![0], ..Default::default() };
        let slots: Vec<u32> = (0..tokens.len() as u32).collect();
        m.push_chunk(tokens, 0, &slots, (0..nblocks as u32).collect());
        let b = m.upload(&dev).unwrap();
        let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
        let mut v: Vec<f32> = l.get(l.dim(0).unwrap() - 1).unwrap().to_vec1().unwrap();
        v.sort_by(|a, b| b.total_cmp(a));
        v[0] - v[1]
    }

    /// Metal vs CPU token streams: a divergence is exempt only when the CPU
    /// top-2 gap there is < GAP_TOL (printed, counted, compared up to that
    /// position). Returns near_ties.
    fn cross_device(what: &str, prompts: &[Vec<u32>], metal: &[Vec<u32>], cpu: &[Vec<u32>]) -> usize {
        assert_eq!(metal.len(), cpu.len());
        let mut near = 0;
        for (i, (m, c)) in metal.iter().zip(cpu).enumerate() {
            let n = m.len().min(c.len());
            let first = (0..n).find(|&j| m[j] != c[j]).or((m.len() != c.len()).then_some(n));
            let Some(pos) = first else { continue };
            let gap = cpu_top2_gap(&[prompts[i].as_slice(), &c[..pos]].concat());
            eprintln!("{what}: prompt {i} diverges at {pos} (metal {:?} cpu {:?}); cpu top-2 gap {gap:.3e}", m.get(pos), c.get(pos));
            assert!(gap < GAP_TOL, "{what}: prompt {i} diverges at {pos} with cpu top-2 gap {gap} >= {GAP_TOL}");
            near += 1;
        }
        eprintln!("{what}: near_ties={near}");
        near
    }

    /// Fixed(Ngram) greedy == Off on Metal F32 (exact, same device, one
    /// target forward per step), and Metal spec-on vs the CPU spec-off
    /// reference under the near-tie rule.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_ngram_engine_greedy_equals_off() {
        let Some(metal) = metal_test_device() else { return };
        let (prompts, got) = with_suite_device(metal, DType::F32, || {
            assert!(dev().is_metal(), "override not active");
            ngram_engine_greedy_equals_off_body()
        });
        assert!(dev().is_cpu(), "override not restored");
        let fx = fixture();
        let cpu = reference(&fx, &prompts, &greedy(32));
        cross_device("metal_ngram_engine_greedy_equals_off", &prompts, &got, &cpu);
    }

    /// BigramIdentity MTP on Metal F32: spec == off, acceptance > 0.9.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_mtp_identity_accepts() {
        let Some(metal) = metal_test_device() else { return };
        with_suite_device(metal, DType::F32, || {
            assert!(dev().is_metal(), "override not active");
            mtp_identity_accepts_body()
        });
    }

    /// Verify-vs-decode drift for one device at F32 (tiny Llama, head 16).
    /// Returns (per-R max |logit(M=R) - logit(M=1)|, per-chunk max
    /// |logit(mixed) - logit(decode alone)|).
    fn f32_verify_vs_decode_drift(dev: &Device) -> (Vec<(usize, f32)>, Vec<(usize, f32)>) {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::BLOCK_SIZE;
        let fx = fixture();
        let dt = DType::F32;
        let model = load_model_from_safetensors(&fx.dir, dev, QuantizationMethod::None, dt).unwrap();
        let backend = detect_backend(Some(dev));
        let kv = allocate_kv_caches(
            tiny_llama::NUM_LAYERS, 8, tiny_llama::NUM_KV_HEADS, tiny_llama::HEAD_SIZE, BLOCK_SIZE, dt, dev,
        )
        .unwrap();
        let table: Vec<u32> = vec![0, 1, 2];
        let table_b: Vec<u32> = vec![3, 4, 5];
        let prompt: Vec<u32> = (10..31).collect();
        let mut pre = RowsMeta { query_start_loc: vec![0], ..Default::default() };
        let slots: Vec<u32> = (0..prompt.len() as u32).collect();
        pre.push_chunk(&prompt, 0, &slots, table.clone());
        let b = pre.upload(dev).unwrap();
        model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
        let p = prompt.len();
        // Deep copy. `Tensor::copy()` on Metal shares the buffer (candle's
        // MetalStorage::try_clone clones the Arc), so the in-place KV
        // writes of one forward would leak into every "copy"; round-trip
        // through the host instead.
        let copy = |kv: &[(Tensor, Tensor)]| -> Vec<(Tensor, Tensor)> {
            // (`to_device` to the same device is a no-op, so CPU uses copy().)
            let deep = |t: &Tensor| match dev {
                Device::Cpu => t.copy().unwrap(),
                _ => t.to_device(&Device::Cpu).unwrap().to_device(dev).unwrap(),
            };
            kv.iter().map(|(k, v)| (deep(k), deep(v))).collect()
        };
        let to_rows = |l: Tensor, n: usize| -> Vec<Vec<f32>> { l.narrow(0, 0, n).unwrap().to_vec2().unwrap() };
        let d = |a: &[Vec<f32>], b: &[Vec<f32>]| {
            a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
        };
        let mut verify = Vec::new();
        for r in [2usize, 4, 6, 8] {
            let mut meta = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
            for j in 0..r {
                meta.push_decode_row(40 + j as u32, p + j, (p + j) as u32, table.clone());
            }
            let snap = |kv: &[(Tensor, Tensor)]| -> Vec<f32> {
                kv.iter().flat_map(|(k, v)| [k.flatten_all().unwrap().to_vec1::<f32>().unwrap(), v.flatten_all().unwrap().to_vec1::<f32>().unwrap()]).flatten().collect()
            };
            let before = snap(&kv);
            let kv_seq = copy(&kv);
            let mut seq_rows = Vec::new();
            for j in 0..r {
                let b = meta.subset(&[j]).upload(dev).unwrap();
                let l = model.forward(&b.input_ids, &b.forward_context(&kv_seq, backend.as_ref())).unwrap();
                seq_rows.extend(to_rows(l, 1));
            }
            let (after, seqs) = (snap(&kv), snap(&kv_seq));
            assert_eq!(before, after, "{dev:?}: a forward on a KV copy changed the original");
            assert!(after != seqs, "{dev:?}: the sequential decodes wrote nothing into their KV copy");
            let kv_exp = copy(&kv);
            let b = meta.upload(dev).unwrap();
            let exp = to_rows(model.forward(&b.input_ids, &b.forward_context(&kv_exp, backend.as_ref())).unwrap(), r);
            verify.push((r, d(&exp, &seq_rows)));
            if r == 8 {
                // Localization: K/V each forward wrote for the R rows, per
                // layer. Layer 0's K/V depend only on embedding, RMSNorm,
                // the k/v projection matmuls and RoPE (all row-local except
                // the matmul's M), so a layer-0 difference implicates the
                // matmul; attention can only affect layers >= 1.
                for l in 0..tiny_llama::NUM_LAYERS {
                    let flat = |kv: &[(Tensor, Tensor)]| -> Vec<f32> {
                        let (k, v) = &kv[l];
                        [k.flatten_all().unwrap().to_vec1::<f32>().unwrap(), v.flatten_all().unwrap().to_vec1::<f32>().unwrap()]
                            .concat()
                    };
                    let (a, b, base) = (flat(&kv_exp), flat(&kv_seq), flat(&kv));
                    let x = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    // Sanity: the forwards wrote into their own copies.
                    let w = a.iter().zip(&base).filter(|(x, y)| x != y).count();
                    assert!(w > 0, "verify forward wrote nothing into its KV copy");
                    eprintln!("{dev:?} F32 R=8 layer {l}: max|K/V written by M=R - by M=1| = {x:e} ({w} values written)");
                }
            }
        }
        let mut mixed = Vec::new();
        for chunk in [8usize, 24] {
            let kv_m = copy(&kv);
            let mut m = RowsMeta { query_start_loc: vec![0], ..Default::default() };
            let toks_b: Vec<u32> = (60..60 + chunk as u32).collect();
            let slots_b: Vec<u32> = (48..48 + chunk as u32).collect();
            m.push_chunk(&toks_b, 0, &slots_b, table_b.clone());
            m.push_chunk(&[40], p, &[p as u32], table.clone());
            m.is_all_decode = false;
            let b = m.upload(dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv_m, backend.as_ref())).unwrap();
            let got: Vec<f32> = l.get(chunk).unwrap().to_vec1().unwrap();
            let kv_d = copy(&kv);
            let mut one = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
            one.push_decode_row(40, p, p as u32, table.clone());
            let b = one.upload(dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv_d, backend.as_ref())).unwrap();
            let want: Vec<f32> = l.get(0).unwrap().to_vec1().unwrap();
            mixed.push((chunk, got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)));
        }
        (verify, mixed)
    }

    /// Plain F32 matmul `x[R, in] @ w^T` (the unquantized Linear) vs the
    /// same rows one at a time (M = 1), shapes of tiny Llama's projections.
    fn f32_matmul_m_drift(dev: &Device) -> Vec<(usize, usize, usize, f32)> {
        let mut out = Vec::new();
        for (inp, outp) in [(64usize, 64usize), (64, 128), (128, 64), (64, tiny_llama::VOCAB)] {
            let w = Tensor::randn(0f32, 1.0, (outp, inp), &Device::Cpu).unwrap().to_device(dev).unwrap();
            for r in [2usize, 8] {
                let x = Tensor::randn(0f32, 1.0, (r, inp), &Device::Cpu).unwrap().to_device(dev).unwrap();
                let full: Vec<Vec<f32>> = x.matmul(&w.t().unwrap()).unwrap().to_vec2().unwrap();
                let mut worst = 0f32;
                for (i, row) in full.iter().enumerate() {
                    let one: Vec<f32> =
                        x.narrow(0, i, 1).unwrap().matmul(&w.t().unwrap()).unwrap().get(0).unwrap().to_vec1().unwrap();
                    worst = row.iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(worst, f32::max);
                }
                out.push((inp, outp, r, worst));
            }
        }
        out
    }

    /// Pitfall 6 on Metal, F32 (22-03 step 0): R expanded verify rows in
    /// one forward vs R sequential 1-row decodes, and a decode row inside a
    /// mixed chunked-prefill batch vs alone, plus per-layer K/V and plain
    /// matmul M-dependence for localization. CPU is the reference.
    #[test]
    #[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
    fn metal_f32_verify_vs_decode_logit_drift() {
        let Some(metal) = metal_test_device() else { return };
        for (name, dev) in [("cpu", Device::Cpu), ("metal", metal)] {
            let (verify, mixed) = f32_verify_vs_decode_drift(&dev);
            for (r, x) in &verify {
                eprintln!("{name} F32 R={r}: max|logit(M=R) - logit(M=1)| = {x:e}");
            }
            for (c, x) in &mixed {
                eprintln!("{name} F32 mixed (prefill chunk {c} + 1 decode row): max|logit - logit(decode M=1)| = {x:e}");
            }
            for (i, o, r, x) in f32_matmul_m_drift(&dev) {
                eprintln!("{name} F32 matmul [{r},{i}]x[{i},{o}]: max|row(M={r}) - row(M=1)| = {x:e}");
            }
            // Measured 2026-12-23 (M4 Max): Metal verify <= 3.8e-6, mixed
            // <= 2.6e-6; CPU verify <= 3.6e-6, mixed <= 1.9e-6. NOT exactly
            // zero on either device: the F32 matmul result depends on M
            // (layer-0 K/V already differ), so spec-on == spec-off is exact
            // only away from near-ties (gap > drift). Bound: 1e-4, the
            // CUDA F32 figure, 250x below GAP_TOL (1e-3 nats).
            let worst = verify.iter().chain(&mixed).map(|(_, x)| *x).fold(0f32, f32::max);
            eprintln!("{name} F32 worst drift {worst:e} exact={}", worst == 0.0);
            assert!(worst < 1e-4, "{name} F32 verify/mixed drift: verify {verify:?} mixed {mixed:?}");
        }
    }
}
