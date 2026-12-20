//! Expanded-row verify: ONE target forward checks every sequence's drafts.
//!
//! For a sequence at `num_computed = p` with continuation `t0` and drafts
//! `d0..d(k-1)`, row j (0..=k) is a decode row:
//!
//! | row j | input | position | slot | context_len | block table |
//! |---|---|---|---|---|---|
//! | j | j==0 ? t0 : d(j-1) | p+j | slot(p+j) | p+j+1 | the sequence's |
//!
//! `attention.rs` writes all rows' K/V (`reshape_and_cache`) before the
//! paged decode kernel runs, and that kernel treats rows independently, so
//! row j sees exactly the context a sequential decode at `p+j` would.

use std::ops::Range;

use candle_core::{DType, Result, Tensor};

use crate::serving::scheduler::Scheduler;
use crate::serving::sequence::SeqId;
use crate::serving::speculative;

use super::{DraftKind, DraftProposal, ObservedSeq, RowsMeta, SourcePolicy, SpecEngineCx, SpecMetrics};

/// Greedy acceptance: accept while `drafts[j] == argmax_rows[j]`; the final
/// token is the target argmax after the last accepted draft.
/// `argmax_rows.len()` must be `drafts.len() + 1`.
pub fn accept_greedy(argmax_rows: &[u32], drafts: &[u32]) -> (usize, u32) {
    let n = drafts.iter().zip(argmax_rows).take_while(|(d, t)| d == t).count();
    (n, argmax_rows[n])
}

/// Build the expanded decode rows for `(seq_id, t0, drafts)` triples.
/// Lookahead slots for `drafts.len() + 1` tokens must already be allocated.
/// Returns the row metadata and each sequence's row range.
pub fn build_expanded_rows(
    seqs: &[(SeqId, u32, Vec<u32>)],
    scheduler: &Scheduler,
) -> Result<(RowsMeta, Vec<Range<usize>>)> {
    let kv = scheduler.kv_cache();
    let mut meta = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
    let mut ranges = Vec::with_capacity(seqs.len());
    for (seq_id, t0, drafts) in seqs {
        let seq = scheduler
            .get_sequence(*seq_id)
            .ok_or_else(|| candle_core::Error::Msg(format!("verify: sequence {seq_id} vanished")))?;
        let p = seq.num_computed_tokens();
        let table = kv.block_table(&seq.blocks);
        let start = meta.num_rows();
        for (j, tok) in std::iter::once(*t0).chain(drafts.iter().copied()).enumerate() {
            let slot = kv.compute_slot(&seq.blocks, p + j).ok_or_else(|| {
                candle_core::Error::Msg(format!("verify: no KV slot for seq {seq_id} pos {}", p + j))
            })?;
            meta.push_decode_row(tok, p + j, slot as u32, table.clone());
        }
        ranges.push(start..meta.num_rows());
    }
    Ok((meta, ranges))
}

/// The verify forward: exactly ONE target forward over all expanded rows
/// (`is_all_decode: true`, R = sum(k_i + 1)), through the engine's single
/// `spec_target_forward` call site (the engine routes it through 12-06's
/// `forward_target`: MoE stats + poisoned rows).
/// With `want_hidden` the same single forward is `forward_with_hidden`
/// (MTP catch-up consumes the hidden rows; still ONE target forward).
pub(crate) fn run_verify(eng: &mut dyn SpecEngineCx, meta: &RowsMeta, want_hidden: bool) -> Result<(Tensor, Option<Tensor>)> {
    debug_assert!(meta.is_all_decode);
    eng.spec_target_forward(meta, want_hidden)
}

/// Per-step verify inputs, indexed by scheduled sequence.
pub(crate) struct VerifyBatch<'a> {
    pub ids: &'a [SeqId],
    pub plan: &'a [(DraftKind, usize)],
    pub proposals: &'a [DraftProposal],
    pub ranges: &'a [Range<usize>],
}

/// Sampled acceptance for the draft-model path (temperature-only target
/// distribution, Leviathan accept/reject). Deterministic proposals (no
/// probs) use a one-hot draft distribution, which is exact.
fn sampled_accept(
    logits: &Tensor,
    range: Range<usize>,
    temperature: f32,
    prop: &DraftProposal,
) -> Result<(usize, u32)> {
    let k = prop.tokens.len();
    let rows: Vec<Vec<f32>> = logits.narrow(0, range.start, k + 1)?.to_dtype(DType::F32)?.to_vec2()?;
    let tp: Vec<Vec<f32>> = rows
        .iter()
        .map(|r| speculative::softmax_probs(&r.iter().map(|&l| l / temperature).collect::<Vec<_>>()))
        .collect();
    let dp: Vec<Vec<f32>> = match &prop.probs {
        Some(p) => p.clone(),
        None => prop
            .tokens
            .iter()
            .map(|&t| {
                let mut v = vec![0.0f32; tp[0].len()];
                if let Some(x) = v.get_mut(t as usize) {
                    *x = 1.0;
                }
                v
            })
            .collect(),
    };
    let r = speculative::accept_reject(&tp[..k], &dp, &prop.tokens, Some(&tp[k]));
    Ok((r.num_accepted, r.final_token))
}

/// Guided greedy verify walk over one sequence's `k + 1` rows.
///
/// Row j is sampled through the engine's `sample_row` (host copy, poisoned /
/// non-finite gate, guided mask from the sequence's FSM, greedy argmax: the
/// exact code a plain decode step uses) and the result is committed at once
/// through `commit_token`, which advances the FSM and applies the shared
/// `guided_stop_suppressed` / EOS / guided-complete / max_tokens rules. So
/// row j + 1 is masked with the FSM advanced over exactly the committed
/// tokens `t_0..t_j`, which equal the drafts `d_0..d_j` it was computed
/// from. The walk stops at the first row whose masked argmax differs from the
/// draft (that token is the final, already committed), at row k, or when a
/// commit finishes the sequence. Equivalent to cloning the FSM, walking the
/// clone and committing it over the committed tokens, without a second copy
/// of the masking/stop rules.
///
/// Returns the accepted-draft count, or `None` when the sequence vanished or
/// was failed (poisoned / non-finite row): the caller then skips it like a
/// failed k = 0 row.
fn guided_verify_walk(
    eng: &mut dyn SpecEngineCx,
    id: SeqId,
    logits: &Tensor,
    range: Range<usize>,
    drafts: &[u32],
    committed: &mut Vec<u32>,
) -> Result<Option<usize>> {
    let k = drafts.len();
    debug_assert_eq!(range.len(), k + 1);
    let mut n_acc = 0;
    for j in 0..=k {
        let row = logits.get(range.start + j)?;
        let Some(s) = eng.sample_row(id, &row)? else {
            return Ok(None);
        };
        committed.push(s.token);
        let finished = eng.commit_token(id, s.token, s.logprob, s.top_logprobs);
        let accepted = j < k && drafts[j] == s.token;
        if accepted {
            n_acc += 1;
        }
        if finished || !accepted {
            break;
        }
    }
    Ok(Some(n_acc))
}

/// The single commit/rollback point of a speculative step (Pattern 6).
///
/// Per sequence: k = 0 rows are sampled with full semantics; guided greedy
/// rows go through [`guided_verify_walk`]; otherwise the
/// accepted drafts plus the final token are committed through the engine's
/// `commit_token`, stopping at the first stop/EOS/max_tokens. Then
/// `num_computed` advances by exactly the committed count (nothing advanced
/// before the verify forward succeeded) and completed blocks are registered
/// through the single `spec_register_blocks` call site.
pub(crate) fn apply_verify(
    eng: &mut dyn SpecEngineCx,
    policy: &mut dyn SourcePolicy,
    metrics: &SpecMetrics,
    batch: &VerifyBatch,
    logits: &Tensor,
    argmax: &[u32],
) -> Result<Vec<ObservedSeq>> {
    let mut out = Vec::with_capacity(batch.ids.len());
    for (i, &id) in batch.ids.iter().enumerate() {
        let (kind, k) = batch.plan[i];
        let range = batch.ranges[i].clone();
        let Some(seq) = eng.scheduler().get_sequence(id) else { continue };
        let first_pos = seq.num_computed_tokens();
        let temperature = seq.sampling_params.temperature;
        let mut committed: Vec<u32> = Vec::new();
        if k == 0 {
            let row = logits.get(range.start)?;
            let Some(s) = eng.sample_row(id, &row)? else { continue };
            eng.scheduler_mut().update_after_step(id, 1);
            eng.spec_register_blocks(id);
            eng.commit_token(id, s.token, s.logprob, s.top_logprobs);
            committed.push(s.token);
        } else if temperature < 1e-7 && eng.is_guided(id) {
            // Guided greedy verify walk (see `guided_verify_walk`).
            let prop = &batch.proposals[i];
            let Some(n_acc) = guided_verify_walk(eng, id, logits, range.clone(), &prop.tokens, &mut committed)? else {
                continue;
            };
            eng.scheduler_mut().update_after_step(id, committed.len());
            eng.spec_register_blocks(id);
            policy.record(id, kind, k, n_acc);
            if policy.last_switch(id).is_some() {
                metrics.record_switch(kind);
            }
            metrics.record_step(kind, k as u64, n_acc as u64, committed.len() as u64, 0);
        } else {
            let prop = &batch.proposals[i];
            let (n_acc, fin) = if temperature < 1e-7 {
                accept_greedy(&argmax[range.clone()], &prop.tokens)
            } else {
                sampled_accept(logits, range.clone(), temperature, prop)?
            };
            for t in prop.tokens[..n_acc].iter().copied().chain(std::iter::once(fin)) {
                committed.push(t);
                if eng.commit_token(id, t, None, None) {
                    break;
                }
            }
            eng.scheduler_mut().update_after_step(id, committed.len());
            eng.spec_register_blocks(id);
            policy.record(id, kind, k, n_acc);
            if policy.last_switch(id).is_some() {
                metrics.record_switch(kind);
            }
            metrics.record_step(kind, k as u64, n_acc as u64, committed.len() as u64, 0);
        }
        out.push(ObservedSeq { seq_id: id, first_pos, row_range: range, next_tokens: committed });
    }
    Ok(out)
}

// ─── Verify through decode CUDA graphs (15-06) ───────────────────────────

/// The decode graph a verify of `rows` expanded rows replays: the smallest
/// size in `sizes` (the configured capture sizes) that holds every row.
/// `None` when `rows` exceeds the largest size: that verify runs eager.
pub fn graph_size_for_rows(rows: usize, sizes: &[usize]) -> Option<usize> {
    sizes.iter().copied().filter(|&s| s >= rows && rows > 0).min()
}

/// Pad verify rows up to a captured decode graph size `to`.
///
/// Each padding row is its own 1-token decode "sequence": token 0 at
/// position 0, writing and reading only the reserved scratch KV block
/// (slot `scratch_block * block_size`, context_len 1, block table
/// `[scratch_block]`). `reshape_and_cache` has no slot < 0 skip, so the
/// padding rows need a real slot that no sequence owns. Real rows are
/// unchanged and stay rows `[0..meta.num_rows())` of the logits.
pub fn pad_rows(meta: &RowsMeta, to: usize, scratch_block: u32, block_size: usize) -> RowsMeta {
    let mut out = meta.clone();
    let scratch_slot = scratch_block * block_size as u32;
    while out.num_rows() < to {
        out.push_decode_row(0, 0, scratch_slot, vec![scratch_block]);
    }
    out
}

#[cfg(any(test, feature = "test-fixtures"))]
#[path = "scripted.rs"]
pub mod scripted;

#[cfg(test)]
#[path = "equivalence_tests.rs"]
mod equivalence_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::kv_cache::KVCacheConfig;
    use crate::serving::scheduler::SchedulerConfig;
    use crate::serving::sequence::SamplingParams;

    #[test]
    fn accept_greedy_cases() {
        assert_eq!(accept_greedy(&[5, 6, 7, 9], &[5, 6, 7]), (3, 9));
        assert_eq!(accept_greedy(&[2, 3], &[1]), (0, 2));
        assert_eq!(accept_greedy(&[5, 6, 7, 9], &[5, 8, 7]), (1, 6));
        assert_eq!(accept_greedy(&[4], &[]), (0, 4));
    }

    #[test]
    fn pad_rows_to_graph_size() {
        let sizes = [1, 2, 4, 8];
        assert_eq!(graph_size_for_rows(5, &sizes), Some(8));
        assert_eq!(graph_size_for_rows(4, &sizes), Some(4));
        assert_eq!(graph_size_for_rows(1, &sizes), Some(1));
        assert_eq!(graph_size_for_rows(9, &sizes), None);
        assert_eq!(graph_size_for_rows(0, &sizes), None);
        assert_eq!(graph_size_for_rows(3, &[8, 2]), Some(8));

        // Two sequences: k=2 (3 rows) and k=1 (2 rows) -> R = 5.
        let mut m = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
        for j in 0..3 {
            m.push_decode_row(100 + j, 20 + j as usize, 3 * 16 + 4 + j, vec![2, 3]);
        }
        for j in 0..2 {
            m.push_decode_row(200 + j, 7 + j as usize, 5 * 16 + 7 + j, vec![5]);
        }
        let scratch = 9u32;
        let to = graph_size_for_rows(m.num_rows(), &sizes).unwrap();
        let p = pad_rows(&m, to, scratch, 16);
        assert_eq!(p.num_rows(), 8);
        assert!(p.is_all_decode);
        // Real rows unchanged.
        assert_eq!(&p.input_ids[..5], &m.input_ids[..]);
        assert_eq!(&p.positions[..5], &m.positions[..]);
        assert_eq!(&p.slots[..5], &m.slots[..]);
        assert_eq!(&p.context_lens[..5], &m.context_lens[..]);
        assert_eq!(&p.block_tables[..5], &m.block_tables[..]);
        assert_eq!(&p.query_start_loc[..6], &m.query_start_loc[..]);
        // Padding rows: token 0, position 0, scratch slot, context 1, [scratch].
        for r in 5..8 {
            assert_eq!(p.input_ids[r], 0);
            assert_eq!(p.positions[r], 0);
            assert_eq!(p.slots[r], scratch * 16);
            assert_eq!(p.context_lens[r], 1);
            assert_eq!(p.seq_lens[r], 1);
            assert_eq!(p.block_tables[r], vec![scratch]);
        }
        assert_eq!(p.query_start_loc, (0..=8).collect::<Vec<_>>());
        // Uploads as one consistent decode batch of 8 one-row sequences.
        let b = p.upload(&candle_core::Device::Cpu).unwrap();
        assert_eq!(b.input_ids.dims(), &[8]);
        // Exact size: no padding.
        assert_eq!(pad_rows(&m, 5, scratch, 16), m);
    }

    pub(crate) fn scheduler(num_blocks: usize, layers: usize, kv_heads: usize, head: usize) -> Scheduler {
        Scheduler::new(SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: KVCacheConfig {
                block_size: 16,
                num_blocks,
                num_kv_heads: kv_heads,
                head_size: head,
                num_layers: layers,
                enable_prefix_cache: false,
                dtype_bytes: 4,
            },
            watermark_low: 2.0,
            watermark_high: 2.0,
        })
    }

    /// Admit + "prefill" a prompt in scheduler bookkeeping, then append t0.
    fn admitted(s: &mut Scheduler, prompt: Vec<u32>, t0: u32) -> SeqId {
        let id = s.add_request(prompt.clone(), SamplingParams { temperature: 0.0, ..Default::default() });
        let out = s.schedule();
        assert!(out.scheduled.iter().any(|x| x.seq_id == id));
        s.update_after_step(id, prompt.len());
        s.get_sequence_mut(id).unwrap().append_token(t0);
        id
    }

    #[test]
    fn build_expanded_rows_layout() {
        let mut s = scheduler(16, 1, 1, 16);
        let a = admitted(&mut s, (1..=15).collect(), 100);
        let b = admitted(&mut s, vec![1, 2, 3], 50);
        assert!(s.allocate_kv_slots(a, 3).is_some());
        assert!(s.allocate_kv_slots(b, 1).is_some());
        let (meta, ranges) = build_expanded_rows(&[(a, 100, vec![101, 102]), (b, 50, vec![])], &s).unwrap();
        assert_eq!(meta.num_rows(), 4);
        assert_eq!(ranges, vec![0..3, 3..4]);
        assert_eq!(meta.input_ids, vec![100, 101, 102, 50]);
        assert_eq!(meta.positions, vec![15, 16, 17, 3]);
        assert_eq!(meta.context_lens, vec![16, 17, 18, 4]);
        assert_eq!(meta.query_start_loc, vec![0, 1, 2, 3, 4]);
        let kv = s.kv_cache();
        let sa = s.get_sequence(a).unwrap();
        for j in 0..3 {
            assert_eq!(meta.slots[j] as usize, kv.compute_slot(&sa.blocks, 15 + j).unwrap());
            assert_eq!(meta.block_tables[j], kv.block_table(&sa.blocks));
        }
        assert!(meta.is_all_decode);
        // Missing lookahead slot is an error, not a panic.
        assert!(build_expanded_rows(&[(b, 50, vec![1; 20])], &s).is_err());
    }

    /// One forward over k+1 expanded rows == k+1 sequential 1-row decode
    /// forwards (tiny Llama, CPU F32).
    #[test]
    fn expanded_matches_sequential() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
        use crate::serving::quantization::QuantizationMethod;
        use crate::serving::safetensors_loader::load_model_from_safetensors;
        use crate::serving::testing::tiny_llama::{self, write_tiny_llama};
        use candle_core::{DType, Device};

        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let backend = detect_backend(Some(&dev));
        let nblocks = 8;
        let kv = allocate_kv_caches(
            tiny_llama::NUM_LAYERS,
            nblocks,
            tiny_llama::NUM_KV_HEADS,
            tiny_llama::HEAD_SIZE,
            BLOCK_SIZE,
            DType::F32,
            &dev,
        )
        .unwrap();
        let mut s = scheduler(nblocks, tiny_llama::NUM_LAYERS, tiny_llama::NUM_KV_HEADS, tiny_llama::HEAD_SIZE);
        let prompt: Vec<u32> = (10..31).collect(); // 21 tokens: crosses a block
        let id = s.add_request(prompt.clone(), SamplingParams { temperature: 0.0, ..Default::default() });
        s.schedule();
        // Prefill through RowsMeta.
        let (pre_meta, pre_logits) = {
            let seq = s.get_sequence(id).unwrap();
            let kvm = s.kv_cache();
            let slots: Vec<u32> =
                kvm.compute_slot_mapping(&seq.blocks, 0, prompt.len()).iter().map(|&x| x as u32).collect();
            let mut m = RowsMeta::default();
            m.push_chunk(&prompt, 0, &slots, kvm.block_table(&seq.blocks));
            let b = m.upload(&dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            (m, l)
        };
        assert_eq!(pre_meta.num_rows(), prompt.len());
        let t0 = pre_logits.get(prompt.len() - 1).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
        s.update_after_step(id, prompt.len());
        s.get_sequence_mut(id).unwrap().append_token(t0);

        let drafts = vec![3u32, 77, 12];
        assert!(s.allocate_kv_slots(id, drafts.len() + 1).is_some());
        let (meta, ranges) = build_expanded_rows(&[(id, t0, drafts.clone())], &s).unwrap();
        assert_eq!(ranges, vec![0..4]);

        // (b) sequential oracle on a deep copy of the cache.
        let kv_copy: Vec<_> = kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect();
        let mut seq_rows: Vec<Vec<f32>> = Vec::new();
        for j in 0..4 {
            let b = meta.subset(&[j]).upload(&dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv_copy, backend.as_ref())).unwrap();
            seq_rows.push(l.get(0).unwrap().to_vec1().unwrap());
        }
        // (a) one expanded forward.
        let b = meta.upload(&dev).unwrap();
        let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
        assert_eq!(l.dims(), &[4, tiny_llama::VOCAB]);
        for j in 0..4 {
            let row: Vec<f32> = l.get(j).unwrap().to_vec1().unwrap();
            let diff = row.iter().zip(&seq_rows[j]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "row {j}: max|diff|={diff}");
            let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(am(&row), am(&seq_rows[j]), "row {j} argmax");
        }
    }
}
