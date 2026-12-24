//! DRAFT-04 equivalence: speculative greedy output == spec-off output, under
//! scripted (oracle-with-corruption) drafts, guided requests, staggered
//! arrivals with chunked prefill, stops inside accepted runs, and prefix
//! hits with preemption. Every run is driven with `step_once()`; after every
//! step `spec_invariants()` (num_computed, block coverage, each source's
//! `debug_check`) and the guided-FSM invariant (FSM == FSM advanced over
//! exactly the committed tokens) are checked.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::scripted::{ScriptMode, ScriptStats, ScriptedDraftSource};
use crate::serving::draft::{
    DraftKind, DraftSource, FixedPolicy, SkipReason, SpecConfig, SpecEngineCx, SpecMetricsSnapshot, SpecMode,
    SpecRuntime,
};
use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig, ServingEngineInner, SpecSetup};
use crate::serving::guided::GuidedConstraint;
use crate::serving::models::{ForwardContext, GraphCapture, ModelConfig, ModelRunner};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::sequence::{FinishReason, SamplingParams, SeqId};
use crate::serving::testing::tiny_llama::{self, write_tiny_llama};
use crate::serving::testing::tiny_mimo::{self, write_tiny_mimo, TinyMimoVariant};
use crate::serving::testing::tiny_moe::char_token_id;

// ─── Fixtures ────────────────────────────────────────────────────────────

/// Counts target forwards (`forward` + `forward_with_hidden`).
struct CountingModel {
    inner: Box<dyn ModelRunner>,
    total: Arc<AtomicUsize>,
}

impl ModelRunner for CountingModel {
    fn graph_capture(&self) -> GraphCapture {
        self.inner.graph_capture()
    }
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        self.total.fetch_add(1, Ordering::SeqCst);
        self.inner.forward(input_ids, ctx)
    }
    fn forward_with_hidden(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<(Tensor, Option<Tensor>)> {
        self.total.fetch_add(1, Ordering::SeqCst);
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
        self.inner.mtp_forward(hidden, next_ids, ctx, mtp_idx, logits_rows)
    }
    fn embedding_table(&self) -> Option<&Tensor> {
        self.inner.embedding_table()
    }
    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(CountingModel { inner: self.inner.clone_model(), total: self.total.clone() })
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

/// A fixture directory (tiny Llama or tiny MiMo) with its model loaded once.
struct Fx {
    _tmp: tempfile::TempDir,
    dir: PathBuf,
    model: Box<dyn ModelRunner>,
    eos: u32,
    vocab: usize,
}

impl Fx {
    fn llama() -> Fx {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("llama");
        write_tiny_llama(&dir).unwrap();
        let model = load(&dir);
        Fx { _tmp: tmp, dir, model, eos: tiny_llama::EOS_TOKEN_ID, vocab: tiny_llama::VOCAB }
    }

    fn mimo(variant: TinyMimoVariant) -> Fx {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("mimo");
        write_tiny_mimo(&dir, variant).unwrap();
        let model = load(&dir);
        Fx { _tmp: tmp, dir, model, eos: tiny_mimo::EOS_TOKEN_ID, vocab: tiny_mimo::VOCAB }
    }

    fn tokenizer(&self) -> Tokenizer {
        Tokenizer::from_file(self.dir.join("tokenizer.json")).unwrap()
    }

    fn encode(&self, s: &str) -> Vec<u32> {
        self.tokenizer().encode(s, false).unwrap().get_ids().to_vec()
    }

    fn build(&self, target: Box<dyn ModelRunner>, spec: Option<SpecSetup>, cfg: ServingEngineConfig) -> (ServingEngineInner, EngineHandle) {
        EngineHandle::build_engine(target, self.tokenizer(), self.eos, crate::serving::testing::suite_device().0, cfg, spec).unwrap()
    }

    fn off(&self, cfg: ServingEngineConfig) -> (ServingEngineInner, EngineHandle) {
        self.build(self.model.clone_model(), None, cfg)
    }

    /// Engine whose spec runtime holds exactly `sources` under
    /// `FixedPolicy(kind, k)`. Returns the target-forward counter too.
    fn spec(
        &self,
        cfg: ServingEngineConfig,
        sources: Vec<Box<dyn DraftSource>>,
        kind: DraftKind,
        k: usize,
    ) -> (ServingEngineInner, EngineHandle, Arc<AtomicUsize>) {
        let total = Arc::new(AtomicUsize::new(0));
        let target = Box::new(CountingModel { inner: self.model.clone_model(), total: total.clone() });
        let sc = spec_cfg(SpecMode::Fixed(kind), k, &cfg);
        let (mut eng, h) = self.build(target, Some(SpecSetup { config: sc.clone(), draft: None }), cfg);
        let metrics = eng.spec_runtime.as_ref().unwrap().metrics().clone();
        eng.spec_runtime = Some(SpecRuntime::with_policy(sc, sources, Box::new(FixedPolicy::new(kind, k)), metrics));
        (eng, h, total)
    }

    /// Engine with the sources `build_engine` registers for `mode` (real
    /// NgramDraft / MtpDraft).
    fn spec_real(&self, cfg: ServingEngineConfig, mode: SpecMode, k: usize, depth: usize) -> (ServingEngineInner, EngineHandle, Arc<AtomicUsize>) {
        let total = Arc::new(AtomicUsize::new(0));
        let target = Box::new(CountingModel { inner: self.model.clone_model(), total: total.clone() });
        let mut sc = spec_cfg(mode, k, &cfg);
        sc.mtp_depth = depth;
        let (eng, h) = self.build(target, Some(SpecSetup { config: sc, draft: None }), cfg);
        (eng, h, total)
    }

    fn scripted(&self, oracles: Vec<Vec<u32>>, seed: u64, mode: ScriptMode, k: usize) -> (ScriptedDraftSource, Arc<ScriptStats>) {
        let s = ScriptedDraftSource::new(oracles, seed, mode, DraftKind::Model, k, self.vocab);
        let st = s.stats();
        (s, st)
    }
}

fn load(dir: &Path) -> Box<dyn ModelRunner> {
    let (d, dt, _) = crate::serving::testing::suite_device();
    load_model_from_safetensors(dir, &d, QuantizationMethod::None, dt).unwrap()
}

fn spec_cfg(mode: SpecMode, k: usize, cfg: &ServingEngineConfig) -> SpecConfig {
    SpecConfig { mode, num_draft_tokens: k, max_num_batched_tokens: cfg.max_num_batched_tokens, ..SpecConfig::default() }
}

fn engine_cfg(blocks: usize, budget: usize) -> ServingEngineConfig {
    ServingEngineConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: budget,
        block_size: 16,
        // GPU graphs mode: +1 for the verify scratch block (15-06).
        num_kv_cache_blocks: Some(blocks + crate::serving::testing::suite_device().2 as usize),
        enable_prefix_cache: false,
        enforce_eager: !crate::serving::testing::suite_device().2,
        serving_dtype: crate::serving::testing::suite_serving_dtype(),
        watermark_low: 2.0,
        watermark_high: 2.0,
        ..ServingEngineConfig::default()
    }
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature: 0.0, top_p: 1.0, top_k: 0, max_tokens, ..SamplingParams::default() }
}

fn guided(max_tokens: usize, regex: &str) -> SamplingParams {
    SamplingParams { guided_constraint: Some(GuidedConstraint::Regex(regex.to_string())), ..greedy(max_tokens) }
}

fn tok(c: char) -> u32 {
    char_token_id(c).unwrap()
}

// ─── Schedule harness ────────────────────────────────────────────────────

/// One request of a schedule. `after = Some((r, n))`: submitted once request
/// `r` has emitted at least `n` tokens (or finished).
#[derive(Clone)]
struct Req {
    prompt: Vec<u32>,
    params: SamplingParams,
    after: Option<(usize, usize)>,
}

fn req(prompt: Vec<u32>, params: SamplingParams) -> Req {
    Req { prompt, params, after: None }
}

#[derive(Debug, Clone, PartialEq)]
struct Out {
    tokens: Vec<Vec<u32>>,
    finish: Vec<Option<FinishReason>>,
}

struct Run {
    out: Out,
    /// Per request, per token: the top logprobs (token, logprob) when the
    /// request asked for them (references do, see `reference`).
    top: Vec<Vec<Vec<(u32, f32)>>>,
    /// Engine steps that did work.
    steps: usize,
    /// Steps in which at least one sequence was mid-prefill while another
    /// was decoding (co-scheduled chunked prefill + decode).
    mixed_steps: usize,
}

/// Guided-FSM invariant: for every live guided sequence the engine's FSM
/// equals a fresh FSM on the same DFA advanced over exactly its committed
/// output tokens.
fn guided_invariant(eng: &ServingEngineInner) -> std::result::Result<(), String> {
    for id in 0..256 as SeqId {
        let Some(gs) = eng.guided_state_for_test(id) else { continue };
        let Some(seq) = SpecEngineCx::scheduler(eng).get_sequence(id) else { continue };
        let mut fresh = gs.restarted();
        for &t in &seq.output_tokens {
            fresh.advance(t);
        }
        if !fresh.same_position(gs) {
            return Err(format!("seq {id}: guided FSM != FSM over the {} committed tokens", seq.output_tokens.len()));
        }
    }
    Ok(())
}

/// Run a schedule to completion with `step_once`, checking every invariant
/// after every step.
fn run(eng: &mut ServingEngineInner, h: &EngineHandle, reqs: &[Req]) -> Run {
    let n = reqs.len();
    let mut rxs: Vec<Option<crate::serving::engine_loop::TokenReceiver>> = (0..n).map(|_| None).collect();
    let mut out = Out { tokens: vec![Vec::new(); n], finish: vec![None; n] };
    let mut top: Vec<Vec<Vec<(u32, f32)>>> = vec![Vec::new(); n];
    let (mut steps, mut mixed_steps) = (0, 0);
    for _ in 0..20_000 {
        for i in 0..n {
            if rxs[i].is_some() {
                continue;
            }
            let ready = match reqs[i].after {
                None => true,
                Some((r, m)) => out.tokens[r].len() >= m || out.finish[r].is_some(),
            };
            if ready {
                rxs[i] = Some(h.submit(reqs[i].prompt.clone(), reqs[i].params.clone()).unwrap());
            }
        }
        // Mixed composition: some live sequence mid-prefill (and already
        // admitted) while another decodes.
        {
            let s = SpecEngineCx::scheduler(&*eng);
            let live: Vec<_> = (0..256 as SeqId).filter_map(|id| s.get_sequence(id)).filter(|q| q.is_running()).collect();
            let pre = live.iter().any(|q| q.is_prefill() && q.num_computed_tokens() > 0);
            let dec = live.iter().any(|q| !q.is_prefill());
            if pre && dec {
                mixed_steps += 1;
            }
        }
        if eng.step_once() {
            steps += 1;
        }
        eng.spec_invariants().unwrap();
        guided_invariant(eng).unwrap();
        for i in 0..n {
            let Some(rx) = rxs[i].as_mut() else { continue };
            while let Ok(t) = rx.try_recv() {
                assert_ne!(t.finish_reason, Some(FinishReason::Error), "engine forward failed");
                assert!(out.finish[i].is_none(), "token after finish");
                out.tokens[i].push(t.token_id);
                out.finish[i] = t.finish_reason;
                top[i].push(t.top_logprobs.as_ref().map(|v| v.iter().map(|x| (x.token_id, x.logprob)).collect()).unwrap_or_default());
            }
        }
        if out.finish.iter().all(|f| f.is_some()) {
            for _ in 0..3 {
                eng.step_once();
                eng.spec_invariants().unwrap();
            }
            return Run { out, steps, mixed_steps, top };
        }
    }
    panic!("schedule did not finish: {:?}", out);
}

fn oracles(reqs: &[Req], out: &Out) -> Vec<Vec<u32>> {
    reqs.iter().zip(&out.tokens).map(|(r, o)| [r.prompt.clone(), o.clone()].concat()).collect()
}

/// Spec-off reference. Requests top-2 logprobs (logprob requests are
/// sampled exactly like plain greedy ones: argmax first), kept per thread
/// for `assert_equiv`'s near-tie check.
fn reference(fx: &Fx, reqs: &[Req], cfg: ServingEngineConfig) -> Out {
    let (mut eng, h) = fx.off(cfg);
    let lp: Vec<Req> = reqs
        .iter()
        .map(|r| Req { params: SamplingParams { logprobs: true, top_logprobs: 2, ..r.params.clone() }, ..r.clone() })
        .collect();
    let r = run(&mut eng, &h, &lp);
    REF_TOP.with(|m| m.borrow_mut().push((r.out.tokens.clone(), r.top)));
    r.out
}

thread_local! {
    /// (reference tokens, reference top logprobs) of this thread's references.
    static REF_TOP: std::cell::RefCell<Vec<(Vec<Vec<u32>>, Vec<Vec<Vec<(u32, f32)>>>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Near-tie bound for GPU BF16 runs (see `testing::BF16_NEAR_TIE_NATS`).
const BF16_NEAR_TIE: f32 = crate::serving::testing::BF16_NEAR_TIE_NATS;

/// DRAFT-04 equality with the GPU tolerance policy (15-06):
/// - CPU, or any F32 run: exact token equality (no tolerance).
/// - GPU BF16: every request that differs must diverge first at a token
///   where the spec-off reference's top-2 logprob gap < BF16_NEAR_TIE and the
///   speculative run picked exactly the reference's runner-up. Later tokens
///   (and other requests, whose batch shapes change once one request's
///   stream differs) are not compared past their own first divergence.
fn assert_equiv(got: &Out, want: &Out, label: &str) {
    if got == want {
        return;
    }
    let (dev, dt, _) = crate::serving::testing::suite_device();
    let exact = matches!(dev, Device::Cpu) || dt == DType::F32;
    if exact {
        assert_eq!(got, want, "{label}");
    }
    let top = REF_TOP
        .with(|m| m.borrow().iter().rev().find(|(t, _)| t == &want.tokens).map(|(_, top)| top.clone()))
        .expect("no reference logprobs for this `want`");
    for (i, (g, w)) in got.tokens.iter().zip(&want.tokens).enumerate() {
        if g == w {
            continue;
        }
        let j = g.iter().zip(w).take_while(|(a, b)| a == b).count();
        assert!(j < g.len() && j < w.len(), "{label}: request {i} differs only in length at {j}: {g:?} vs {w:?}");
        let t = &top[i][j];
        assert!(t.len() >= 2, "{label}: request {i} token {j}: no top-2 logprobs");
        let gap = t[0].1 - t[1].1;
        eprintln!(
            "NEAR-TIE check {label}: request {i} token {j}: ref {} (lp {:.5}) vs spec {} ; ref runner-up {} (lp {:.5}) gap {gap:.5}",
            w[j], t[0].1, g[j], t[1].0, t[1].1
        );
        assert!(
            g[j] == t[1].0 && gap < BF16_NEAR_TIE,
            "{label}: request {i} diverges at token {j} beyond the BF16 near-tie policy (gap {gap}, spec {}, runner-up {})",
            g[j],
            t[1].0
        );
    }
}

/// One scripted spec run; asserts one target forward per engine step.
fn scripted_run(fx: &Fx, reqs: &[Req], want: &Out, cfg: ServingEngineConfig, seed: u64, mode: ScriptMode, k: usize) -> (Run, SpecMetricsSnapshot, Arc<ScriptStats>) {
    let (src, st) = fx.scripted(oracles(reqs, want), seed, mode, k);
    let (mut eng, h, fwd) = fx.spec(cfg, vec![Box::new(src)], DraftKind::Model, k);
    let r = run(&mut eng, &h, reqs);
    assert_eq!(eng.target_forwards_for_test(fwd.load(Ordering::SeqCst)), r.steps, "one target forward per engine step (seed {seed}, k {k})");
    (r, h.spec_metrics(), st)
}

// ─── Task 1: guided verify walk (engine-level, tiny Llama) ───────────────

const RE: &str = "[a-c]{3}x[0-9]+";

fn guided_reqs(fx: &Fx, max_tokens: usize, regex: &str) -> Vec<Req> {
    vec![req(fx.encode("hello world"), guided(max_tokens, regex))]
}

/// Exact drafts on a guided request: every draft accepted, FSM advanced over
/// the committed tokens (checked every step), output == spec-off.
#[test]
fn guided_walk_all_accepted() {
    let fx = Fx::llama();
    let reqs = guided_reqs(&fx, 16, RE);
    let want = reference(&fx, &reqs, engine_cfg(64, 256));
    assert!(want.tokens[0].len() >= 8, "{want:?}");
    for k in [1, 3, 5] {
        let (r, m, st) = scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), 1, ScriptMode::Exact, k);
        assert_equiv(&r.out, &want, &format!("k {k}"));
        assert!(m.offered(DraftKind::Model) > 0);
        // Every oracle draft is accepted; only padding past the oracle's end is not.
        let padded = ScriptStats::get(&st.padded) as u64;
        assert_eq!(m.accepted(DraftKind::Model), m.offered(DraftKind::Model) - padded, "k {k}: {m:?}");
        assert_eq!(m.skipped(SkipReason::GuidedUnsupported), 0);
    }
}

/// draft[1] replaced by a token the grammar never allows at that point:
/// exactly one draft accepted per full-k step, final == masked argmax of row 1.
#[test]
fn guided_walk_disallowed_draft() {
    let fx = Fx::llama();
    let reqs = guided_reqs(&fx, 16, RE);
    let want = reference(&fx, &reqs, engine_cfg(64, 256));
    // '!' is never allowed by [a-c]{3}x[0-9]+.
    let bad = tok('!');
    let k = 3;
    let (r, m, _) = scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), 2, ScriptMode::ReplaceAt { i: 1, with: bad }, k);
    assert_equiv(&r.out, &want, "");
    let steps = m.verify_steps;
    assert!(steps > 0);
    // Every verify step accepts exactly d0 (or finishes on it).
    assert_eq!(m.accepted(DraftKind::Model), steps, "{m:?}");
    assert_eq!(m.offered(DraftKind::Model), steps * k as u64);
}

/// The raw (unmasked) argmax differs from the masked argmax at some guided
/// position (shown by a plain unguided 1-token decode of the same context),
/// yet exact drafts are all accepted: masking happens before the comparison.
#[test]
fn guided_walk_unmasked_argmax_differs() {
    let fx = Fx::llama();
    let prompt = fx.encode("hello world");
    let reqs = vec![req(prompt.clone(), guided(12, RE))];
    let want = reference(&fx, &reqs, engine_cfg(64, 256));
    let g = &want.tokens[0];
    let differs = (0..g.len().saturating_sub(1)).filter(|&j| {
        let ctx = [prompt.clone(), g[..j].to_vec()].concat();
        reference(&fx, &[req(ctx, greedy(1))], engine_cfg(64, 256)).tokens[0][0] != g[j]
    });
    assert!(differs.count() > 0, "fixture: raw argmax never disallowed along {g:?}");
    let (r, m, st) = scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), 3, ScriptMode::Exact, 4);
    assert_equiv(&r.out, &want, "");
    assert_eq!(m.accepted(DraftKind::Model), m.offered(DraftKind::Model) - ScriptStats::get(&st.padded) as u64, "{m:?}");
}

/// A stop token (not EOS) the grammar requires ('x') is in the accepted run:
/// guided_stop_suppressed keeps the sequence going exactly as the plain path
/// does; an unguided request with the same stop stops on it.
#[test]
fn guided_stop_suppression_matches_plain_path() {
    let fx = Fx::llama();
    let x = tok('x');
    let mut gp = guided(14, RE);
    gp.stop_token_ids = vec![x];
    let reqs = vec![req(fx.encode("hello world"), gp)];
    let want = reference(&fx, &reqs, engine_cfg(64, 256));
    assert!(want.tokens[0].contains(&x) && *want.tokens[0].last().unwrap() != x, "stop must be suppressed: {want:?}");
    for (mode, k) in [(ScriptMode::Exact, 5), (ScriptMode::Randomized, 4)] {
        let (r, m, _) = scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), 4, mode, k);
        assert_equiv(&r.out, &want, &format!("{mode:?}"));
        assert!(m.verify_steps > 0);
    }
    // The unguided twin: the plain path and spec stop on the same token.
    let mut up = greedy(20);
    let plain = reference(&fx, &[req(fx.encode("hello world"), greedy(20))], engine_cfg(64, 256));
    let stop_tok = plain.tokens[0][3];
    up.stop_token_ids = vec![stop_tok];
    let ureqs = vec![req(fx.encode("hello world"), up)];
    let uwant = reference(&fx, &ureqs, engine_cfg(64, 256));
    assert_eq!(uwant.finish[0], Some(FinishReason::Stop));
    let (r, _, _) = scripted_run(&fx, &ureqs, &uwant, engine_cfg(64, 256), 5, ScriptMode::Exact, 5);
    assert_eq!(r.out, uwant);
}

/// The grammar completes (one digit, no continuation) inside an accepted run
/// with drafts extending past it: the FSM is advanced only over committed
/// tokens (checked every step) and the finish matches spec-off.
#[test]
fn guided_fsm_truncated_at_stop() {
    let fx = Fx::llama();
    let reqs = guided_reqs(&fx, 20, "[a-c]{3}x[0-9]");
    let want = reference(&fx, &reqs, engine_cfg(64, 256));
    // After the digit the DFA is final: EOS (or a forced guided stop) ends it.
    assert!(want.finish[0].is_some_and(|f| f != FinishReason::MaxTokens), "{want:?}");
    assert!(want.tokens[0].len() <= 6, "{want:?}");
    for k in 1..=5 {
        let (r, m, st) = scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), 6 + k as u64, ScriptMode::Exact, k);
        assert_equiv(&r.out, &want, &format!("k {k}"));
        assert!(ScriptStats::get(&st.proposals) > 0 && m.verify_steps > 0);
    }
}

// ─── Task 2: randomized, staggered, stop-mid-accept, prefix/preempt ──────

/// Deterministic xorshift for prompt generation.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03 | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const TEXT: &[u8] = b"abcdefghijklmnopqrstuvwxyz ";

/// A random lowercase-text prompt of `lo..=hi` characters (char tokenizer:
/// one token per character).
fn text_prompt(fx: &Fx, rng: &mut Rng, lo: usize, hi: usize) -> Vec<u32> {
    let n = lo + rng.below((hi - lo + 1) as u64) as usize;
    let s: String = (0..n).map(|_| TEXT[rng.below(TEXT.len() as u64) as usize] as char).collect();
    let p = fx.encode(&s);
    assert!(!p.is_empty());
    p
}

/// `period` repeated to `len` tokens (n-gram friendly).
fn repeated(period: &[u32], len: usize) -> Vec<u32> {
    period.iter().copied().cycle().take(len).collect()
}

fn add(a: &mut SpecMetricsSnapshot, b: SpecMetricsSnapshot) {
    *a = a.clone() + b;
}

/// HARD (DRAFT-04): 50 seeds x k = 1..=5, batch of 3 (2 free text + 1
/// regex-guided), scripted drafts = oracle corrupted at a random index
/// (p 0.25 exact, p 0.1 all wrong): every token id == spec-off, invariants
/// every step, one target forward per engine step.
#[test]
fn equivalence_randomized() {
    let fx = Fx::llama();
    let mut total = SpecMetricsSnapshot::default();
    let (mut exact, mut all_wrong, mut one_wrong) = (0, 0, 0);
    for seed in 0..50u64 {
        let mut rng = Rng::new(seed);
        let reqs = vec![
            req(text_prompt(&fx, &mut rng, 3, 30), greedy(24)),
            req(text_prompt(&fx, &mut rng, 3, 30), greedy(24)),
            req(text_prompt(&fx, &mut rng, 3, 30), guided(24, RE)),
        ];
        let want = reference(&fx, &reqs, engine_cfg(64, 256));
        for k in 1..=5usize {
            let (r, m, st) =
                scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), seed * 31 + k as u64, ScriptMode::Randomized, k);
            assert_equiv(&r.out, &want, &format!("seed {seed} k {k}"));
            assert_eq!(ScriptStats::get(&st.unmatched), 0, "seed {seed} k {k}: spec left the oracle");
            assert!(m.verify_steps > 0, "seed {seed} k {k}");
            exact += ScriptStats::get(&st.exact);
            all_wrong += ScriptStats::get(&st.all_wrong);
            one_wrong += ScriptStats::get(&st.one_wrong);
            add(&mut total, m);
        }
    }
    let (off, acc) = (total.offered(DraftKind::Model), total.accepted(DraftKind::Model));
    assert!(exact > 0 && all_wrong > 0 && one_wrong > 0, "{exact} {all_wrong} {one_wrong}");
    assert!(acc > 0 && acc < off, "mixed accept/reject expected: {acc}/{off}");
    assert_eq!(total.skipped(SkipReason::GuidedUnsupported), 0);
}

/// HARD: staggered arrivals with chunked prefill (budget 32, prompts 40-90
/// tokens): request 2 arrives after request 1 decoded 5 tokens, request 3
/// after 10. Chunked prefill of later requests is co-scheduled with the
/// decode of earlier ones; output == spec-off with the same schedule.
#[test]
fn equivalence_staggered_arrivals() {
    let fx = Fx::llama();
    let budget = 32;
    for seed in 0..6u64 {
        let mut rng = Rng::new(100 + seed);
        let reqs = vec![
            req(text_prompt(&fx, &mut rng, 40, 90), greedy(30)),
            Req { after: Some((0, 5)), ..req(text_prompt(&fx, &mut rng, 40, 90), greedy(30)) },
            Req { after: Some((0, 10)), ..req(text_prompt(&fx, &mut rng, 40, 90), guided(30, RE)) },
        ];
        let want = reference(&fx, &reqs, engine_cfg(64, budget));
        for k in [1usize, 3, 5] {
            let (r, m, _) = scripted_run(&fx, &reqs, &want, engine_cfg(64, budget), seed * 7 + k as u64, ScriptMode::Randomized, k);
            assert_equiv(&r.out, &want, &format!("seed {seed} k {k}"));
            assert!(r.mixed_steps > 0, "seed {seed} k {k}: no chunked prefill co-scheduled with decode");
            assert!(m.verify_steps > 0 && m.accepted(DraftKind::Model) > 0, "seed {seed} k {k}: {m:?}");
        }
        // Real n-gram source on the same schedule.
        let (mut eng, h, fwd) = fx.spec_real(engine_cfg(64, budget), SpecMode::Fixed(DraftKind::Ngram), 4, 1);
        let r = run(&mut eng, &h, &reqs);
        assert_equiv(&r.out, &want, &format!("seed {seed} ngram"));
        assert_eq!(eng.target_forwards_for_test(fwd.load(Ordering::SeqCst)), r.steps);
    }
}

/// Real MtpDraft (depth 1..=3) and NgramDraft (k 1..=5) on tiny MiMo
/// AttnNoisy (attention depends on the KV): 10 seeds, == spec-off, MTP
/// pending invariant (MtpDraft::debug_check) every step.
#[test]
fn equivalence_randomized_mtp_noisy() {
    let fx = Fx::mimo(TinyMimoVariant::AttnNoisy);
    let mut mtp_steps = 0;
    let mut ngram_acc = 0;
    for seed in 0..10u64 {
        let mut rng = Rng::new(200 + seed);
        let rep = repeated(&text_prompt(&fx, &mut rng, 3, 6), 24);
        let reqs = vec![
            req(text_prompt(&fx, &mut rng, 5, 40), greedy(24)),
            req(rep, greedy(24)),
            req(text_prompt(&fx, &mut rng, 5, 40), guided(24, RE)),
        ];
        let want = reference(&fx, &reqs, engine_cfg(64, 256));
        let depth = 1 + (seed % 3) as usize;
        let (mut eng, h, fwd) = fx.spec_real(engine_cfg(64, 256), SpecMode::Fixed(DraftKind::Mtp), depth, depth);
        let r = run(&mut eng, &h, &reqs);
        assert_equiv(&r.out, &want, &format!("seed {seed} mtp depth {depth}"));
        assert_eq!(eng.target_forwards_for_test(fwd.load(Ordering::SeqCst)), r.steps, "seed {seed} mtp");
        let m = h.spec_metrics();
        assert!(m.mtp_enabled && m.verify_steps > 0, "seed {seed}: {m:?}");
        mtp_steps += m.verify_steps;

        let k = 1 + (seed % 5) as usize;
        let (mut eng, h, fwd) = fx.spec_real(engine_cfg(64, 256), SpecMode::Fixed(DraftKind::Ngram), k, 1);
        let r = run(&mut eng, &h, &reqs);
        assert_equiv(&r.out, &want, &format!("seed {seed} ngram k {k}"));
        assert_eq!(eng.target_forwards_for_test(fwd.load(Ordering::SeqCst)), r.steps, "seed {seed} ngram");
        ngram_acc += h.spec_metrics().accepted(DraftKind::Ngram);
    }
    assert!(mtp_steps > 0 && ngram_acc > 0, "{mtp_steps} {ngram_acc}");
}

/// A stop token inside an accepted run commits through the stop with the
/// same finish_reason and token count as spec-off; max_tokens reached inside
/// an accepted run truncates identically; EOS inside a run (guided, DFA final)
/// too.
#[test]
fn equivalence_stop_mid_accept() {
    let fx = Fx::llama();
    let prompt = fx.encode("the quick brown fox");
    let free = reference(&fx, &[req(prompt.clone(), greedy(24))], engine_cfg(64, 256)).tokens.remove(0);
    let i = (4..free.len()).find(|&i| !free[..i].contains(&free[i])).expect("a fresh token to stop on");
    let mut sp = greedy(24);
    sp.stop_token_ids = vec![free[i]];
    let cases: Vec<(&str, Vec<Req>)> = vec![
        ("stop", vec![req(prompt.clone(), sp)]),
        ("max_tokens", vec![req(prompt.clone(), greedy(7))]),
        ("eos", vec![req(prompt.clone(), guided(20, "[a-c]{2}x[0-9]"))]),
    ];
    for (name, reqs) in cases {
        let want = reference(&fx, &reqs, engine_cfg(64, 256));
        match name {
            "stop" => {
                assert_eq!(want.finish[0], Some(FinishReason::Stop));
                assert_eq!(want.tokens[0].len(), i + 1);
            }
            "max_tokens" => assert_eq!((want.finish[0], want.tokens[0].len()), (Some(FinishReason::MaxTokens), 7)),
            _ => assert!(want.finish[0].is_some_and(|f| f != FinishReason::MaxTokens), "{want:?}"),
        }
        for k in 1..=5usize {
            for mode in [ScriptMode::Exact, ScriptMode::Randomized] {
                let (r, m, _) = scripted_run(&fx, &reqs, &want, engine_cfg(64, 256), k as u64, mode, k);
                assert_equiv(&r.out, &want, &format!("{name} k {k} {mode:?}"));
                if mode == ScriptMode::Exact && k == 5 {
                    // The stop/max lands inside one fully-accepted run.
                    assert!(m.verify_steps > 0 && m.accepted(DraftKind::Model) > 0, "{name}: {m:?}");
                }
            }
        }
    }
}

/// Prefix hit + spec + recompute preemption: two requests share a 3-block
/// (48-token) prefix in a tiny pool. Output == spec-off, the second request
/// still gets prefix-hit tokens with spec on (Pitfall 10: registration runs
/// in the spec path), the scripted source sees the preemption (on_remove),
/// and real n-gram (lazy history rebuild) / MTP (pending cleared + rebuilt)
/// sources stay consistent (debug_check every step).
#[test]
fn equivalence_prefix_preempt() {
    let fx = Fx::llama();
    let mut rng = Rng::new(300);
    let shared: Vec<u32> = (0..48).map(|_| 3 + rng.below(30) as u32).collect();
    let a = [shared.clone(), vec![40, 41, 42, 43, 44]].concat();
    let b = [shared.clone(), vec![50, 51, 52, 53, 54]].concat();
    let reqs = vec![req(a, greedy(40)), Req { after: Some((0, 1)), ..req(b, greedy(40)) }];
    let mut cfg = engine_cfg(8, 256);
    cfg.enable_prefix_cache = true;
    let (mut eng, h) = fx.off(cfg.clone());
    let want = run(&mut eng, &h, &reqs).out;
    assert!(h.prefix_cache_hit_tokens() >= 48, "fixture: B must hit the shared prefix");

    for k in [2usize, 4] {
        let (src, st) = fx.scripted(oracles(&reqs, &want), 9 + k as u64, ScriptMode::Randomized, k);
        let (mut eng, h, fwd) = fx.spec(cfg.clone(), vec![Box::new(src)], DraftKind::Model, k);
        let r = run(&mut eng, &h, &reqs);
        assert_equiv(&r.out, &want, &format!("scripted k {k}"));
        assert_eq!(eng.target_forwards_for_test(fwd.load(Ordering::SeqCst)), r.steps);
        assert!(h.prefix_cache_hit_tokens() >= 48, "k {k}: spec path must keep prefix hits");
        assert!(ScriptStats::get(&st.removes) > reqs.len(), "k {k}: no preemption ({} removes)", ScriptStats::get(&st.removes));
        assert!(h.spec_metrics().verify_steps > 0);
    }
    let (mut eng, h, _) = fx.spec_real(cfg.clone(), SpecMode::Fixed(DraftKind::Ngram), 4, 1);
    let r = run(&mut eng, &h, &reqs);
    assert_equiv(&r.out, &want, &format!("ngram"));
    assert!(h.prefix_cache_hit_tokens() >= 48);

    // MTP on tiny MiMo AttnNoisy, same shape.
    let mx = Fx::mimo(TinyMimoVariant::AttnNoisy);
    let (mut eng, h) = mx.off(cfg.clone());
    let want = run(&mut eng, &h, &reqs).out;
    let (mut eng, h, _) = mx.spec_real(cfg.clone(), SpecMode::Fixed(DraftKind::Mtp), 1, 1);
    let r = run(&mut eng, &h, &reqs);
    assert_equiv(&r.out, &want, &format!("mtp"));
    assert!(h.prefix_cache_hit_tokens() >= 48);
    assert!(h.spec_metrics().verify_steps > 0);
}
