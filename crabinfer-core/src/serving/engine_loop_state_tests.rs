//! 23-02 engine tests: per-batch `ForwardContext::seq_ids` / `token_ids`
//! and the `ModelRunner::release_sequence` lifecycle hook (finish, abort,
//! recompute preemption). Driven through `build_engine` + `step_once` on CPU
//! with a recording wrapper around the tiny_llama fixture.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use tokenizers::Tokenizer;

use super::*;
use crate::serving::models::{ForwardContext, ModelConfig, ModelRunner};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::sequence::{FinishReason, SamplingParams, SeqId};
use crate::serving::testing::tiny_llama::{write_tiny_llama, EOS_TOKEN_ID};

// ─── Recording runner ────────────────────────────────────────────────────

/// One recorded forward: the context's sequence/token metadata plus the
/// host positions (for the readmission check).
#[derive(Clone, Debug)]
struct ForwardRec {
    seq_ids: Option<Vec<SeqId>>,
    token_ids: Option<Vec<u32>>,
    query_start_loc: Vec<usize>,
    positions: Vec<i64>,
}

#[derive(Clone, Debug)]
enum Event {
    Forward(ForwardRec),
    Release(SeqId),
}

type Log = Arc<Mutex<Vec<Event>>>;

/// Delegates every method to the wrapped runner and records each forward's
/// `seq_ids` / `token_ids` and every `release_sequence` call in a log shared
/// across `clone_model`.
struct RecordingRunner {
    inner: Box<dyn ModelRunner>,
    log: Log,
}

impl RecordingRunner {
    fn record(&self, ctx: &ForwardContext) {
        let positions: Vec<i64> = ctx
            .positions
            .to_device(&Device::Cpu)
            .and_then(|t| t.to_dtype(DType::I64))
            .and_then(|t| t.to_vec1())
            .expect("positions to host");
        self.log.lock().unwrap().push(Event::Forward(ForwardRec {
            seq_ids: ctx.seq_ids.map(|s| s.to_vec()),
            token_ids: ctx.token_ids.map(|t| t.to_vec()),
            query_start_loc: ctx.query_start_loc.to_vec(),
            positions,
        }));
    }
}

impl ModelRunner for RecordingRunner {
    fn graph_capture(&self) -> GraphCapture {
        self.inner.graph_capture()
    }
    fn is_hybrid_recurrent(&self) -> bool {
        self.inner.is_hybrid_recurrent()
    }
    fn release_sequence(&self, seq_id: SeqId) {
        self.log.lock().unwrap().push(Event::Release(seq_id));
        self.inner.release_sequence(seq_id);
    }
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> CandleResult<Tensor> {
        self.record(ctx);
        self.inner.forward(input_ids, ctx)
    }
    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, rows: &[usize]) -> CandleResult<Tensor> {
        self.record(ctx);
        self.inner.forward_rows(input_ids, ctx, rows)
    }
    fn forward_with_hidden(&self, input_ids: &Tensor, ctx: &ForwardContext) -> CandleResult<(Tensor, Option<Tensor>)> {
        self.record(ctx);
        self.inner.forward_with_hidden(input_ids, ctx)
    }
    fn forward_with_hidden_rows(
        &self,
        input_ids: &Tensor,
        ctx: &ForwardContext,
        rows: &[usize],
    ) -> CandleResult<(Tensor, Option<Tensor>)> {
        self.record(ctx);
        self.inner.forward_with_hidden_rows(input_ids, ctx, rows)
    }
    fn embed(&self, input_ids: &Tensor) -> CandleResult<Tensor> {
        self.inner.embed(input_ids)
    }
    fn embedding_table(&self) -> Option<&Tensor> {
        self.inner.embedding_table()
    }
    fn clone_model(&self) -> Box<dyn ModelRunner> {
        Box::new(RecordingRunner { inner: self.inner.clone_model(), log: self.log.clone() })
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
    fn take_moe_step_stats(&self) -> Option<crate::serving::models::moe::MoeStepStats> {
        self.inner.take_moe_step_stats()
    }
    fn moe_executor_kinds(&self) -> Vec<crate::serving::models::moe::ExecutorKind> {
        self.inner.moe_executor_kinds()
    }
    fn expert_store(&self) -> Option<Arc<crate::serving::expert_offload::ExpertStore>> {
        self.inner.expert_store()
    }
    fn num_mtp_layers(&self) -> usize {
        self.inner.num_mtp_layers()
    }
    fn num_kv_layers(&self) -> usize {
        self.inner.num_kv_layers()
    }
    fn supports_quantized_kv(&self) -> bool {
        self.inner.supports_quantized_kv()
    }
    fn k_proj_bias(&self, kv_layer: usize) -> Option<Tensor> {
        self.inner.k_proj_bias(kv_layer)
    }
    fn mtp_forward(
        &self,
        hidden: &Tensor,
        next_ids: &Tensor,
        ctx: &ForwardContext,
        mtp_idx: usize,
        logits_rows: &[usize],
    ) -> CandleResult<(Tensor, Tensor)> {
        self.inner.mtp_forward(hidden, next_ids, ctx, mtp_idx, logits_rows)
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────

const BLOCK: usize = 16;

/// Deterministic prompt over the tiny vocab (1..=120, never EOS 0).
fn prompt(len: usize, mul: usize, add: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * mul + add) % 120 + 1) as u32).collect()
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams { temperature: 0.0, max_tokens, ..SamplingParams::default() }
}

fn cfg(num_blocks: usize, budget: usize) -> ServingEngineConfig {
    ServingEngineConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: budget,
        block_size: BLOCK,
        num_kv_cache_blocks: Some(num_blocks),
        enable_prefix_cache: false,
        enforce_eager: true,
        ..ServingEngineConfig::default()
    }
}

struct Fx {
    _tmp: tempfile::TempDir,
    eng: ServingEngineInner,
    handle: EngineHandle,
    log: Log,
}

fn engine(c: ServingEngineConfig) -> Fx {
    let tmp = tempfile::tempdir().unwrap();
    write_tiny_llama(tmp.path()).unwrap();
    let inner = load_model_from_safetensors(tmp.path(), &Device::Cpu, QuantizationMethod::None, DType::F32).unwrap();
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let model: Box<dyn ModelRunner> = Box::new(RecordingRunner { inner, log: log.clone() });
    let tok = Tokenizer::from_file(tmp.path().join("tokenizer.json")).unwrap();
    let (eng, handle) = EngineHandle::build_engine(model, tok, EOS_TOKEN_ID, Device::Cpu, c, None).unwrap();
    Fx { _tmp: tmp, eng, handle, log }
}

/// Submit all prompts, step until every one finished. Returns every token
/// each stream received (incl. the terminal one) and its finish reason.
fn drive(fx: &mut Fx, prompts: &[Vec<u32>], params: &SamplingParams) -> Vec<(Vec<u32>, FinishReason)> {
    let mut rxs: Vec<_> = prompts.iter().map(|p| fx.handle.submit(p.clone(), params.clone()).unwrap()).collect();
    let mut out: Vec<(Vec<u32>, Option<FinishReason>)> = vec![(Vec::new(), None); prompts.len()];
    for _ in 0..5000 {
        fx.eng.step_once();
        for (i, rx) in rxs.iter_mut().enumerate() {
            while let Ok(t) = rx.try_recv() {
                assert_ne!(t.finish_reason, Some(FinishReason::Error), "engine forward failed");
                out[i].0.push(t.token_id);
                if let Some(r) = t.finish_reason {
                    out[i].1 = Some(r);
                }
            }
        }
        if out.iter().all(|o| o.1.is_some()) {
            for _ in 0..3 {
                fx.eng.step_once(); // flush finished-sequence cleanup
            }
            return out.into_iter().map(|(t, r)| (t, r.unwrap())).collect();
        }
    }
    panic!("requests did not finish: {out:?}");
}

fn forwards(log: &Log) -> Vec<ForwardRec> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|e| match e {
            Event::Forward(f) => Some(f.clone()),
            Event::Release(_) => None,
        })
        .collect()
}

fn release_counts(log: &Log) -> HashMap<SeqId, usize> {
    let mut m = HashMap::new();
    for e in log.lock().unwrap().iter() {
        if let Event::Release(id) = e {
            *m.entry(*id).or_insert(0) += 1;
        }
    }
    m
}

/// Tokens fed for each sequence across all forwards, in order.
fn fed_tokens(fwds: &[ForwardRec]) -> HashMap<SeqId, Vec<u32>> {
    let mut fed: HashMap<SeqId, Vec<u32>> = HashMap::new();
    for f in fwds {
        let (Some(ids), Some(toks)) = (&f.seq_ids, &f.token_ids) else { continue };
        for (i, id) in ids.iter().enumerate() {
            let r = f.query_start_loc[i]..f.query_start_loc[i + 1];
            fed.entry(*id).or_default().extend_from_slice(&toks[r]);
        }
    }
    fed
}

// ─── Tests ───────────────────────────────────────────────────────────────

/// Mixed prefill + decode batches (chunked prefill under a small token
/// budget): every engine forward carries one SeqId per segment and the host
/// token ids of every row, and per sequence those ids are its prompt followed
/// by its sampled tokens.
#[test]
fn engine_state_seq_ids_match_batch() {
    let mut fx = engine(cfg(64, 24));
    let prompts = vec![prompt(9, 7, 3), prompt(30, 11, 5), prompt(45, 13, 9)];
    let outs = drive(&mut fx, &prompts, &greedy(12));

    let fwds = forwards(&fx.log);
    assert!(!fwds.is_empty());
    let mut mixed = false;
    for f in &fwds {
        let ids = f.seq_ids.as_ref().expect("engine forward without seq_ids");
        let toks = f.token_ids.as_ref().expect("engine forward without token_ids");
        assert_eq!(ids.len(), f.query_start_loc.len() - 1, "one SeqId per segment");
        assert_eq!(toks.len(), *f.query_start_loc.last().unwrap(), "one token id per row");
        assert_eq!(toks.len(), f.positions.len());
        let lens: Vec<usize> = f.query_start_loc.windows(2).map(|w| w[1] - w[0]).collect();
        if lens.iter().any(|&l| l == 1) && lens.iter().any(|&l| l > 1) {
            mixed = true;
        }
    }
    assert!(mixed, "fixture: no forward mixed a prefill chunk with a decode row");

    let fed = fed_tokens(&fwds);
    assert_eq!(fed.len(), prompts.len());
    for (p, (gen, reason)) in prompts.iter().zip(&outs) {
        assert!(matches!(reason, FinishReason::MaxTokens | FinishReason::EndOfSequence));
        let (_, got) = fed
            .iter()
            .find(|(_, t)| t.len() >= p.len() && &t[..p.len()] == p.as_slice())
            .expect("no sequence was fed this prompt");
        // The terminal token is sampled but never fed back.
        let mut want = p.clone();
        want.extend_from_slice(&gen[..gen.len() - 1]);
        assert_eq!(got, &want, "fed tokens != prompt + sampled tokens");
    }
}

/// A request finishing by max_tokens is released exactly once; a request
/// aborted mid-decode (client drops its stream) is released at least once.
#[test]
fn engine_state_release_on_finish_and_abort() {
    let mut fx = engine(cfg(64, 256));
    let short = prompt(10, 7, 3);
    let long = prompt(12, 11, 5);
    let mut rx_short = fx.handle.submit(short.clone(), greedy(4)).unwrap();
    let mut rx_long = Some(fx.handle.submit(long.clone(), greedy(200)).unwrap());

    let mut short_done = false;
    let mut long_tokens = 0usize;
    for _ in 0..500 {
        fx.eng.step_once();
        while let Ok(t) = rx_short.try_recv() {
            if t.finish_reason.is_some() {
                assert_eq!(t.finish_reason, Some(FinishReason::MaxTokens));
                short_done = true;
            }
        }
        if let Some(rx) = rx_long.as_mut() {
            while let Ok(t) = rx.try_recv() {
                assert!(t.finish_reason.is_none(), "long request finished before the abort: {t:?}");
                long_tokens += 1;
            }
            if long_tokens >= 6 {
                rx_long = None; // abort mid-decode
            }
        }
        if short_done && rx_long.is_none() && long_tokens >= 6 {
            break;
        }
    }
    assert!(short_done && rx_long.is_none());
    for _ in 0..5 {
        fx.eng.step_once();
    }

    let fed = fed_tokens(&forwards(&fx.log));
    let id_of = |p: &[u32]| {
        *fed.iter().find(|(_, t)| t.starts_with(p)).map(|(id, _)| id).expect("sequence not seen")
    };
    let (short_id, long_id) = (id_of(&short), id_of(&long));
    let rel = release_counts(&fx.log);
    assert_eq!(rel.get(&short_id), Some(&1), "finished sequence released exactly once: {rel:?}");
    assert!(rel.get(&long_id).copied().unwrap_or(0) >= 1, "aborted sequence never released: {rel:?}");

    // No forward for the aborted sequence after its first release.
    let log = fx.log.lock().unwrap();
    let first_rel = log
        .iter()
        .position(|e| matches!(e, Event::Release(id) if *id == long_id))
        .unwrap();
    for e in &log[first_rel..] {
        if let Event::Forward(f) = e {
            assert!(!f.seq_ids.as_ref().is_some_and(|ids| ids.contains(&long_id)), "forward after abort release");
        }
    }
}

/// A KV pool too small for every sequence forces recompute preemption: each
/// preempted sequence is released before its re-prefill, and its first
/// forward after readmission starts at position 0.
#[test]
fn engine_state_release_on_preemption() {
    const MAX_TOKENS: usize = 40;
    let prompts = vec![
        prompt(24, 7, 3),
        prompt(28, 11, 5),
        prompt(32, 13, 9),
        prompt(26, 17, 1),
        prompt(30, 19, 4),
    ];
    // Same sizing as testing/metal_engine.rs `small_pool` (20-03).
    let blocks_for = |len: usize| (len + MAX_TOKENS).div_ceil(BLOCK);
    let max_one = prompts.iter().map(|p| blocks_for(p.len())).max().unwrap();
    let all: usize = prompts.iter().map(|p| blocks_for(p.len())).sum();
    let pool = max_one + 3;
    assert!(pool * 2 < all);

    let mut fx = engine(cfg(pool, 256));
    let outs = drive(&mut fx, &prompts, &greedy(MAX_TOKENS));
    for (gen, reason) in &outs {
        assert!(matches!(reason, FinishReason::MaxTokens | FinishReason::EndOfSequence));
        assert!(gen.len() >= 20, "fixture: sequence stopped early ({} tokens)", gen.len());
    }
    assert!(fx.handle.preemptions_total() > 0, "a {pool}-block pool must preempt");

    let log = fx.log.lock().unwrap().clone();
    // Per sequence: (first position of each forward segment, releases since
    // the previous segment).
    let mut released_since: HashMap<SeqId, usize> = HashMap::new();
    let mut seen: HashMap<SeqId, usize> = HashMap::new();
    let mut readmissions = 0usize;
    for e in &log {
        match e {
            Event::Release(id) => *released_since.entry(*id).or_insert(0) += 1,
            Event::Forward(f) => {
                let ids = f.seq_ids.as_ref().expect("engine forward without seq_ids");
                for (i, id) in ids.iter().enumerate() {
                    let first_pos = f.positions[f.query_start_loc[i]];
                    let released = released_since.insert(*id, 0).unwrap_or(0);
                    let n = seen.entry(*id).or_insert(0);
                    if *n > 0 && released > 0 {
                        // Readmitted after a preemption release.
                        assert_eq!(first_pos, 0, "seq {id}: first forward after release not at position 0");
                        readmissions += 1;
                    }
                    if *n > 0 && first_pos == 0 {
                        assert!(released > 0, "seq {id}: re-prefilled from 0 without release_sequence");
                    }
                    assert!(
                        *n == 0 || released <= 1,
                        "seq {id}: released {released} times for one preemption"
                    );
                    *n += 1;
                }
            }
        }
    }
    assert!(readmissions > 0, "no preempted sequence was readmitted");
    // Every sequence ends with exactly one finish release.
    for (id, extra) in &released_since {
        assert_eq!(*extra, 1, "seq {id}: {extra} releases after its last forward");
    }
}
