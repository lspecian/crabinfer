//! 23-08 engine tests (QWN4-04 / QWN4-05): per-sequence recurrent state of
//! the tiny qwen4exp fixture through the real serving engine
//! (`build_engine` + `step_once`), greedy, with the hybrid overrides the
//! server applies (prefix cache off, no speculation):
//! - concurrent requests (chunked prefill, mixed prefill + decode batches)
//!   give the same tokens as each request alone on a fresh engine;
//! - a recompute preemption gives the same tokens as no preemption;
//! - two requests sharing a 64-token prefix give the same tokens as fresh
//!   engines, with no prefix-cache hit (also when the caller asks for the
//!   prefix cache: the engine forces it off for hybrid models);
//! - more requests than state slots reuse released slots cleanly;
//! - int8 KV, speculation and the host KV tier are refused at engine build;
//! - (23-12) image requests: equal to the direct forward / llama.cpp golden,
//!   re-attached after recompute preemption, refused cleanly without a
//!   vision tower.
//!
//! The helpers are `pub(crate)` so `testing/metal_engine.rs` runs the same
//! engine on Metal (`metal_qwen4_fixture_engine`).

use std::sync::{Arc, Mutex};

use candle_core::{Device, Result as CandleResult, Tensor};
use tokenizers::Tokenizer;

use super::*;
use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
use crate::serving::models::qwen4::{read_qwen4_gguf, Qwen4Model};
use crate::serving::models::{ForwardContext, ModelConfig, ModelRunner, MultimodalInput};
use crate::serving::quantization::{QuantizationMethod, ServingDType};
use crate::serving::sequence::{FinishReason, SamplingParams, SeqId};
use crate::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};

pub(crate) const BLOCK: usize = 16;

/// Segment lengths (`query_start_loc` deltas) of every forward.
type BatchLog = Arc<Mutex<Vec<Vec<usize>>>>;
/// `attach_multimodal` calls per sequence.
type AttachLog = Arc<Mutex<std::collections::HashMap<SeqId, usize>>>;

/// Delegates to the wrapped runner and records each forward's segment
/// lengths and every `attach_multimodal` call.
struct Recording {
    inner: Box<dyn ModelRunner>,
    log: BatchLog,
    attaches: AttachLog,
}

impl Recording {
    fn record(&self, ctx: &ForwardContext) {
        let lens = ctx.query_start_loc.windows(2).map(|w| w[1] - w[0]).collect();
        self.log.lock().unwrap().push(lens);
    }
}

impl ModelRunner for Recording {
    fn graph_capture(&self) -> GraphCapture {
        self.inner.graph_capture()
    }
    fn is_hybrid_recurrent(&self) -> bool {
        self.inner.is_hybrid_recurrent()
    }
    fn release_sequence(&self, seq_id: SeqId) {
        self.inner.release_sequence(seq_id)
    }
    fn load_vision_tower(&mut self, mmproj: &std::path::Path) -> CandleResult<()> {
        self.inner.load_vision_tower(mmproj)
    }
    fn attach_multimodal(&self, seq_id: SeqId, input: Arc<MultimodalInput>) -> CandleResult<()> {
        *self.attaches.lock().unwrap().entry(seq_id).or_default() += 1;
        self.inner.attach_multimodal(seq_id, input)
    }
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> CandleResult<Tensor> {
        self.record(ctx);
        self.inner.forward(input_ids, ctx)
    }
    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, rows: &[usize]) -> CandleResult<Tensor> {
        self.record(ctx);
        self.inner.forward_rows(input_ids, ctx, rows)
    }
    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(Recording { inner: self.inner.clone_model(), log: self.log.clone(), attaches: self.attaches.clone() })
    }
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }
    fn num_kv_layers(&self) -> usize {
        self.inner.num_kv_layers()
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
    fn supports_quantized_kv(&self) -> bool {
        self.inner.supports_quantized_kv()
    }
    fn take_moe_step_stats(&self) -> Option<crate::serving::models::moe::MoeStepStats> {
        self.inner.take_moe_step_stats()
    }
    fn moe_executor_kinds(&self) -> Vec<ExecutorKind> {
        self.inner.moe_executor_kinds()
    }
}

/// Deterministic byte-token prompt (ids 1..=250, never a special token).
pub(crate) fn prompt(len: usize, mul: usize, add: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * mul + add) % 250 + 1) as u32).collect()
}

pub(crate) fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature: 0.0, max_tokens, ..SamplingParams::default() }
}

/// The server's effective engine config for qwen4exp (prefix cache off; no
/// speculation is passed to `build_engine`).
pub(crate) fn cfg(num_blocks: usize, budget: usize, max_num_seqs: usize) -> ServingEngineConfig {
    ServingEngineConfig {
        max_num_seqs,
        max_num_batched_tokens: budget,
        block_size: BLOCK,
        num_kv_cache_blocks: Some(num_blocks),
        enable_prefix_cache: false,
        enforce_eager: true,
        serving_dtype: ServingDType::F32,
        ..ServingEngineConfig::default()
    }
}

pub(crate) struct Fx {
    _tmp: tempfile::TempDir,
    pub eng: ServingEngineInner,
    pub handle: EngineHandle,
    log: BatchLog,
    attaches: AttachLog,
}

/// The fixture model (Grouped MoE executor, `slots` state slots) and its tokenizer.
pub(crate) fn load(dev: &Device, p: &TinyQwen4Params, slots: usize) -> (Box<dyn ModelRunner>, Tokenizer, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let s = write_tiny_qwen4_gguf(tmp.path(), p).unwrap();
    let mut f = std::fs::File::open(&s.gguf_path).unwrap();
    let ct = read_qwen4_gguf(&mut f).unwrap();
    let model = Qwen4Model::from_gguf_with(
        ct,
        &mut f,
        dev,
        QuantizationMethod::None,
        ExecutorChoice::Force(ExecutorKind::Grouped),
        slots,
    )
    .unwrap();
    let tok = Tokenizer::from_file(&s.tokenizer_path).unwrap();
    (Box::new(model), tok, tmp)
}

/// A fresh engine on `dev`. EOS is disabled (`u32::MAX`) so every request
/// runs to `max_tokens`.
pub(crate) fn engine_on(dev: &Device, p: &TinyQwen4Params, slots: usize, c: ServingEngineConfig) -> Fx {
    engine_vision_on(dev, p, slots, c, false)
}

/// [`engine_on`], with the tiny mmproj loaded as the vision tower when `vision`.
pub(crate) fn engine_vision_on(dev: &Device, p: &TinyQwen4Params, slots: usize, c: ServingEngineConfig, vision: bool) -> Fx {
    let (mut inner, tok, tmp) = load(dev, p, slots);
    if vision {
        inner.load_vision_tower(&crate::serving::models::qwen4_mm_tests::mmproj(tmp.path())).unwrap();
    }
    let log: BatchLog = Arc::new(Mutex::new(Vec::new()));
    let attaches: AttachLog = Arc::new(Mutex::new(Default::default()));
    let model: Box<dyn ModelRunner> = Box::new(Recording { inner, log: log.clone(), attaches: attaches.clone() });
    let (eng, handle) = EngineHandle::build_engine(model, tok, u32::MAX, dev.clone(), c, None).unwrap();
    Fx { _tmp: tmp, eng, handle, log, attaches }
}

fn engine(slots: usize, c: ServingEngineConfig) -> Fx {
    engine_on(&Device::Cpu, &TinyQwen4Params::dense_f32(), slots, c)
}

/// Submit every prompt at once and step until all finished; the generated
/// ids per prompt (all must end by max_tokens, none by error).
pub(crate) fn drive(fx: &mut Fx, prompts: &[Vec<u32>], params: &SamplingParams) -> Vec<Vec<u32>> {
    let mut rxs: Vec<_> = prompts.iter().map(|p| fx.handle.submit(p.clone(), params.clone()).unwrap()).collect();
    let mut out: Vec<(Vec<u32>, Option<FinishReason>)> = vec![(Vec::new(), None); prompts.len()];
    for _ in 0..20_000 {
        fx.eng.step_once();
        for (i, rx) in rxs.iter_mut().enumerate() {
            while let Ok(t) = rx.try_recv() {
                assert_ne!(t.finish_reason, Some(FinishReason::Error), "engine forward failed for prompt {i}");
                out[i].0.push(t.token_id);
                if let Some(r) = t.finish_reason {
                    out[i].1 = Some(r);
                }
            }
        }
        if out.iter().all(|o| o.1.is_some()) {
            for _ in 0..3 {
                fx.eng.step_once(); // finished-sequence cleanup (release_sequence)
            }
            for (i, (ids, r)) in out.iter().enumerate() {
                assert_eq!(*r, Some(FinishReason::MaxTokens), "prompt {i}");
                assert_eq!(ids.len(), params.max_tokens, "prompt {i}");
            }
            return out.into_iter().map(|o| o.0).collect();
        }
    }
    panic!("requests did not finish: {out:?}");
}

/// Each prompt alone on its own fresh engine (large pool, no preemption).
pub(crate) fn solo_on(dev: &Device, p: &TinyQwen4Params, prompts: &[Vec<u32>], params: &SamplingParams) -> Vec<Vec<u32>> {
    prompts
        .iter()
        .map(|pr| {
            let mut fx = engine_on(dev, p, 4, cfg(64, 256, 4));
            let out = drive(&mut fx, std::slice::from_ref(pr), params).remove(0);
            assert_eq!(fx.handle.preemptions_total(), 0);
            out
        })
        .collect()
}

fn solo(prompts: &[Vec<u32>], params: &SamplingParams) -> Vec<Vec<u32>> {
    solo_on(&Device::Cpu, &TinyQwen4Params::dense_f32(), prompts, params)
}

impl Fx {
    /// Whether a forward mixed a prefill chunk with a decode row, and the
    /// largest number of sequences in one forward.
    pub(crate) fn batch_shape(&self) -> (bool, usize) {
        let log = self.log.lock().unwrap();
        let mixed = log.iter().any(|l| l.iter().any(|&n| n == 1) && l.iter().any(|&n| n > 1));
        (mixed, log.iter().map(Vec::len).max().unwrap_or(0))
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────

/// Three prompts at once under a 24-token budget (every prompt but the
/// first is split across steps; decode rows ride along with prefill chunks)
/// give the same greedy tokens as each prompt alone.
#[test]
fn engine_qwen4_concurrent_equals_sequential() {
    let prompts = vec![prompt(9, 7, 3), prompt(30, 11, 5), prompt(45, 13, 9)];
    let params = greedy(12);
    let mut fx = engine(4, cfg(64, 24, 4));
    let together = drive(&mut fx, &prompts, &params);
    let (mixed, widest) = fx.batch_shape();
    assert!(mixed, "fixture: no forward mixed a prefill chunk with a decode row");
    assert!(widest >= 3, "fixture: never ran all three sequences in one forward ({widest})");
    assert_eq!(together, solo(&prompts, &params), "concurrent != sequential");
}

/// A KV pool too small for every sequence forces recompute preemption; the
/// restarted sequences (state reset at position 0 after release_sequence)
/// produce exactly the unpreempted tokens.
#[test]
fn engine_qwen4_preemption_recomputes_identically() {
    const MAX_TOKENS: usize = 40;
    let prompts = vec![prompt(24, 7, 3), prompt(28, 11, 5), prompt(32, 13, 9), prompt(26, 17, 1), prompt(30, 19, 4)];
    let blocks_for = |len: usize| (len + MAX_TOKENS).div_ceil(BLOCK);
    let max_one = prompts.iter().map(|p| blocks_for(p.len())).max().unwrap();
    let all: usize = prompts.iter().map(|p| blocks_for(p.len())).sum();
    // Same sizing as engine_loop_state_tests / metal_engine small_pool (20-03).
    let pool = max_one + 3;
    assert!(pool * 2 < all);
    let params = greedy(MAX_TOKENS);
    let mut fx = engine(8, cfg(pool, 256, 8));
    let preempted = drive(&mut fx, &prompts, &params);
    assert!(fx.handle.preemptions_total() > 0, "a {pool}-block pool must preempt");
    assert_eq!(preempted, solo(&prompts, &params), "preempted run != unpreempted");
}

/// Two requests with an identical 64-token (4-block) prefix and different
/// suffixes, one after the other on one engine, equal each request on a
/// fresh engine, with zero prefix-cache hits. Repeated with
/// `enable_prefix_cache = true` requested: the engine forces it off for the
/// hybrid model (a hit would have restarted the second request past
/// position 0 without its recurrent state).
#[test]
fn engine_qwen4_shared_prefix_matches_fresh() {
    let prefix = prompt(64, 7, 3);
    let mk = |suffix: Vec<u32>| [prefix.clone(), suffix].concat();
    let a = mk(prompt(10, 11, 5));
    let b = mk(prompt(13, 13, 9));
    let params = greedy(10);
    let fresh = solo(&[a.clone(), b.clone()], &params);
    for ask_prefix_cache in [false, true] {
        let mut c = cfg(64, 256, 4);
        c.enable_prefix_cache = ask_prefix_cache;
        let mut fx = engine(4, c);
        let ga = drive(&mut fx, std::slice::from_ref(&a), &params).remove(0);
        let gb = drive(&mut fx, std::slice::from_ref(&b), &params).remove(0);
        assert_eq!(fx.handle.prefix_cache_hits(), 0, "prefix cache hit (asked {ask_prefix_cache})");
        assert_eq!(fx.handle.prefix_cache_hit_tokens(), 0);
        assert_eq!(vec![ga, gb], fresh, "shared prefix leaked state (asked {ask_prefix_cache})");
    }
}

/// Ten short requests through a 3-slot state pool (max_num_seqs 3, which is
/// also the engine's in-flight cap): a new request is submitted as soon as
/// one finishes, so released slots are reset and reused while the other
/// sequences are mid-flight. Every output equals a fresh run.
#[test]
fn engine_qwen4_seq_id_reuse_is_clean() {
    const SLOTS: usize = 3;
    let prompts: Vec<Vec<u32>> = (0..10).map(|i| prompt(5 + i, 7 + 2 * i, 3 * i + 1)).collect();
    let params = greedy(6);
    let mut fx = engine(SLOTS, cfg(64, 256, SLOTS));
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    let mut live: Vec<(usize, TokenReceiver)> = Vec::new();
    let mut next = 0usize;
    let mut done = 0usize;
    for _ in 0..20_000 {
        while live.len() < SLOTS && next < prompts.len() {
            live.push((next, fx.handle.submit(prompts[next].clone(), params.clone()).unwrap()));
            next += 1;
        }
        fx.eng.step_once();
        live.retain_mut(|(i, rx)| {
            while let Ok(t) = rx.try_recv() {
                assert_ne!(t.finish_reason, Some(FinishReason::Error), "request {i} failed");
                out[*i].push(t.token_id);
                if t.finish_reason.is_some() {
                    done += 1;
                    return false;
                }
            }
            true
        });
        if done == prompts.len() {
            break;
        }
    }
    assert_eq!(done, prompts.len(), "requests did not finish");
    for _ in 0..3 {
        fx.eng.step_once();
    }
    let (_, widest) = fx.batch_shape();
    assert!(widest <= SLOTS, "more sequences than state slots in one forward ({widest})");
    assert_eq!(out, solo(&prompts, &params));
    // The same engine keeps working after the pool was cycled several times.
    let again = drive(&mut fx, &prompts[..SLOTS], &params);
    assert_eq!(again, out[..SLOTS].to_vec());
}

fn build_err(c: ServingEngineConfig, spec: Option<SpecSetup>) -> String {
    let (model, tok, _tmp) = load(&Device::Cpu, &TinyQwen4Params::dense_f32(), 4);
    match EngineHandle::build_engine(model, tok, u32::MAX, Device::Cpu, c, spec) {
        Ok(_) => panic!("engine build accepted a refused setting"),
        Err(e) => e.to_string(),
    }
}

/// Engine construction refuses int8/k8v4 KV (hybrid message), speculation
/// and the host KV tier for the hybrid model; `spec off` is accepted.
#[test]
fn engine_qwen4_refuses_int8() {
    use crate::serving::draft::{DraftKind, SpecConfig, SpecMode};
    use crate::serving::quantization::KVCacheDType;
    for kv in [KVCacheDType::Int8, KVCacheDType::K8V4] {
        let e = build_err(ServingEngineConfig { kv_cache_dtype: kv, ..cfg(64, 256, 4) }, None);
        assert!(e.contains("hybrid recurrent model") && e.contains("qwen4exp") && e.contains("--kv auto"), "{kv:?}: {e}");
    }
    for mode in [SpecMode::Auto, SpecMode::Fixed(DraftKind::Ngram)] {
        let spec = SpecSetup { config: SpecConfig { mode, ..SpecConfig::default() }, draft: None };
        let e = build_err(cfg(64, 256, 4), Some(spec));
        assert!(e.contains("QWN4-09"), "{mode:?}: {e}");
    }
    let acct = crate::serving::host_ram::HostRamAccountant::shared(0, None);
    let c = ServingEngineConfig { host_kv: Some(HostKvEngineConfig::new(8 << 20, acct)), ..cfg(64, 256, 4) };
    assert!(build_err(c, None).contains("host KV tier"));

    // The server's setup (spec mode off, no draft) builds.
    let (model, tok, _tmp) = load(&Device::Cpu, &TinyQwen4Params::dense_f32(), 4);
    let off = SpecSetup { config: SpecConfig { mode: SpecMode::Off, ..SpecConfig::default() }, draft: None };
    assert!(EngineHandle::build_engine(model, tok, u32::MAX, Device::Cpu, cfg(64, 256, 4), Some(off)).is_ok());
}

// ─── Images (23-12) ──────────────────────────────────────────────────────

/// One request's result.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Outcome {
    pub ids: Vec<u32>,
    pub finish: Option<FinishReason>,
    pub error: Option<String>,
}

/// Submit every request at once (text or image) and step until all finished.
pub(crate) fn drive_mm(fx: &mut Fx, reqs: &[(Vec<u32>, Option<Arc<MultimodalInput>>)], params: &SamplingParams) -> Vec<Outcome> {
    let mut rxs: Vec<_> = reqs
        .iter()
        .map(|(p, mm)| fx.handle.submit_with_multimodal(p.clone(), params.clone(), mm.clone()).unwrap())
        .collect();
    let mut out = vec![Outcome { ids: Vec::new(), finish: None, error: None }; reqs.len()];
    for _ in 0..20_000 {
        fx.eng.step_once();
        for (i, rx) in rxs.iter_mut().enumerate() {
            while let Ok(t) = rx.try_recv() {
                if t.finish_reason != Some(FinishReason::Error) {
                    out[i].ids.push(t.token_id);
                }
                if let Some(r) = t.finish_reason {
                    out[i].finish = Some(r);
                    out[i].error = t.error.clone();
                }
            }
        }
        if out.iter().all(|o| o.finish.is_some()) {
            for _ in 0..3 {
                fx.eng.step_once();
            }
            return out;
        }
    }
    panic!("requests did not finish: {out:?}");
}

pub(crate) fn mm_one(im: &crate::serving::models::ImageInput) -> Option<Arc<MultimodalInput>> {
    Some(Arc::new(MultimodalInput::new(vec![im.clone()])))
}

pub(crate) fn ok_ids(o: &[Outcome]) -> Vec<Vec<u32>> {
    o.iter()
        .enumerate()
        .map(|(i, o)| {
            assert_eq!((o.finish, &o.error), (Some(FinishReason::MaxTokens), &None), "request {i}");
            o.ids.clone()
        })
        .collect()
}

/// The fixture image prompt through the engine gives the direct forward's
/// greedy tokens (Task 1 asserts they are llama-mtmd-cli's): one-shot, and
/// under a 24-token budget that splits the 64-token image span across
/// chunks while a text request rides along; the text request equals its
/// solo run. One attach per image sequence.
#[test]
fn engine_qwen4_mm_matches_direct_forward() {
    use crate::serving::models::qwen4_mm_tests::{golden_mm_prompt, LLAMACPP_MM_GREEDY};
    let (ids, im) = golden_mm_prompt();
    let params = greedy(LLAMACPP_MM_GREEDY.len());
    let p = TinyQwen4Params::dense_f32();
    let mut fx = engine_vision_on(&Device::Cpu, &p, 4, cfg(64, 256, 4), true);
    let one = ok_ids(&drive_mm(&mut fx, &[(ids.clone(), mm_one(&im))], &params));
    assert_eq!(one[0], LLAMACPP_MM_GREEDY, "engine one-shot vs the direct forward");

    let txt = prompt(30, 11, 5);
    let mut fx = engine_vision_on(&Device::Cpu, &p, 4, cfg(64, 24, 4), true);
    let both = ok_ids(&drive_mm(&mut fx, &[(txt.clone(), None), (ids.clone(), mm_one(&im))], &params));
    assert_eq!(both[1], LLAMACPP_MM_GREEDY, "engine chunked image vs the direct forward");
    assert_eq!(both[0], solo(std::slice::from_ref(&txt), &params)[0], "text request next to an image request");
    let log = fx.log.lock().unwrap().clone();
    assert!(log.iter().filter(|l| l.iter().any(|&n| n > 1)).count() >= 4, "the image prompt was not chunked: {log:?}");
    let att = fx.attaches.lock().unwrap().clone();
    assert_eq!(att.values().copied().collect::<Vec<_>>(), vec![1], "{att:?}");
    assert_eq!(fx.handle.preemptions_total(), 0);
}

/// Recompute preemption of image requests: every request (3 image, 2 text)
/// gives the unpreempted tokens, and a preempted image sequence was
/// attached again at its restart.
#[test]
fn engine_qwen4_mm_preemption_reattaches() {
    use crate::serving::models::qwen4_mm_tests::{image_prompt, text};
    const MAX_TOKENS: usize = 40;
    let mk = |a: usize, gh: usize, gw: usize, b: usize, seed: u64| {
        let (ids, im) = image_prompt(&text(a, 7 + seed as usize, 3), gh, gw, &text(b, 5, seed as usize), seed);
        (ids, mm_one(&im))
    };
    let reqs: Vec<(Vec<u32>, Option<Arc<MultimodalInput>>)> =
        vec![(prompt(24, 7, 3), None), mk(5, 8, 8, 6, 1), mk(3, 4, 6, 9, 2), (prompt(26, 17, 1), None), mk(4, 8, 4, 12, 3)];
    let blocks_for = |len: usize| (len + MAX_TOKENS).div_ceil(BLOCK);
    let max_one = reqs.iter().map(|r| blocks_for(r.0.len())).max().unwrap();
    let all: usize = reqs.iter().map(|r| blocks_for(r.0.len())).sum();
    let pool = max_one + 3;
    assert!(pool * 2 < all);
    let params = greedy(MAX_TOKENS);
    let p = TinyQwen4Params::dense_f32();
    let reference: Vec<Vec<u32>> = reqs
        .iter()
        .map(|r| {
            let mut fx = engine_vision_on(&Device::Cpu, &p, 4, cfg(64, 256, 4), true);
            let o = ok_ids(&drive_mm(&mut fx, std::slice::from_ref(r), &params));
            assert_eq!(fx.handle.preemptions_total(), 0);
            o[0].clone()
        })
        .collect();
    let mut fx = engine_vision_on(&Device::Cpu, &p, 8, cfg(pool, 256, 8), true);
    let got = ok_ids(&drive_mm(&mut fx, &reqs, &params));
    assert!(fx.handle.preemptions_total() > 0, "a {pool}-block pool must preempt");
    assert_eq!(got, reference, "preempted image run != unpreempted");
    let att = fx.attaches.lock().unwrap().clone();
    assert_eq!(att.len(), 3, "one attach entry per image request: {att:?}");
    assert!(att.values().any(|&c| c >= 2), "no image sequence was re-attached after preemption: {att:?}");
    // The encoder ran once per request: the restart reused the request's cached output.
    assert!(reqs.iter().filter_map(|r| r.1.as_ref()).all(|m| m.is_encoded()));
    eprintln!("engine_qwen4_mm_preemption_reattaches: {} preemptions, attaches {att:?}", fx.handle.preemptions_total());
}

/// Without a vision tower an image request finishes with `Error` and the
/// model's message, the text request next to it is unaffected; spans
/// outside the prompt are refused at submit.
#[test]
fn engine_qwen4_mm_rejected_without_tower() {
    use crate::serving::models::qwen4_mm_tests::image_prompt;
    let (ids, im) = image_prompt(&prompt(5, 7, 3), 8, 8, &prompt(6, 5, 1), 4);
    let txt = prompt(30, 11, 5);
    let params = greedy(10);
    let mut fx = engine_vision_on(&Device::Cpu, &TinyQwen4Params::dense_f32(), 4, cfg(64, 256, 4), false);
    let out = drive_mm(&mut fx, &[(ids.clone(), mm_one(&im)), (txt.clone(), None)], &params);
    assert_eq!(out[0].finish, Some(FinishReason::Error));
    assert!(out[0].ids.is_empty(), "{:?}", out[0]);
    let e = out[0].error.clone().unwrap_or_default();
    assert!(e.contains("vision tower") && e.contains("mmproj"), "{e}");
    assert_eq!(ok_ids(&out[1..]), solo(std::slice::from_ref(&txt), &params));
    assert_eq!(fx.handle.in_flight_count(), 0);
    // The engine keeps serving after the refusal.
    assert_eq!(drive(&mut fx, std::slice::from_ref(&txt), &params), solo(std::slice::from_ref(&txt), &params));

    let mut bad = im.clone();
    bad.token_offset = ids.len() - 3;
    match fx.handle.submit_with_multimodal(ids.clone(), params.clone(), mm_one(&bad)) {
        Err(EngineError::InvalidRequest(m)) => assert!(m.contains("outside"), "{m}"),
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}
