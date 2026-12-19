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

fn load(dir: &Path) -> Box<dyn ModelRunner> {
    load_model_from_safetensors(dir, &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap()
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
        num_kv_cache_blocks: Some(blocks),
        enable_prefix_cache: false,
        enforce_eager: true,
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
    SpeculativeState::new(draft, &Device::Cpu, 64, cfg, DType::F32).unwrap()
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
    EngineHandle::build_engine(target, tok, EOS_TOKEN_ID, Device::Cpu, cfg, spec).unwrap()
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
    let fwd = counts.total();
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
    let backend = detect_backend(Some(&Device::Cpu));
    let kv: Vec<(Tensor, Tensor)> = Vec::new();
    let p = {
        let mut cx = DraftCx {
            device: &Device::Cpu,
            backend: backend.as_ref(),
            target: target.as_ref(),
            kv_caches: &kv,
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
        device: &Device::Cpu,
        backend: backend.as_ref(),
        target: target.as_ref(),
        kv_caches: &kv,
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
    assert_eq!(tc.total(), steps);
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
    let fx = fixture();
    let prompts = vec![
        repeated(&[10, 11, 12, 13], 24),
        repeated(&[40, 41, 42, 43, 44, 45], 30),
        [repeated(&[5, 6, 7], 12), (50..60).collect()].concat(),
    ];
    let params = greedy(32);
    let want = reference(&fx, &prompts, &params);
    let (target, counts) = counting(&fx.dir);
    let (mut eng, h) = build(&fx, target, Some(ngram_setup(5)), engine_cfg(64, 256));
    let (got, steps) = drive(&mut eng, &h, &prompts, &params, |_| {});
    assert_eq!(got, want);
    let m = h.spec_metrics();
    eprintln!("ngram: offered={} accepted={} verify={}", m.offered(DraftKind::Ngram), m.accepted(DraftKind::Ngram), m.verify_steps);
    assert!(m.offered(DraftKind::Ngram) > 0, "{m:?}");
    assert_eq!(counts.total(), steps, "one target forward per engine step");
}
