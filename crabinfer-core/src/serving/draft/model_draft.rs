//! The separate draft model as a [`DraftSource`] (DRAFT-01).
//!
//! The draft keeps its own paged KV cache (`SpeculativeState`) and its own
//! computed length per sequence, `draft_c`. At propose time it catches up
//! `[draft_c, target_c)` from `seq.all_tokens()`:
//! - a gap of 0 or 1 is folded into the first draft decode step (the gap
//!   token and `t0` are two decode rows of the same forward);
//! - a larger gap is a context-aware prefill (positions start at `draft_c`,
//!   attention reads the cached draft KV) in chunks of at most
//!   `max_num_batched_tokens`. A fresh or preempted sequence is `draft_c = 0`.
//!
//! After a verify the draft is truncated: `draft_c = min(draft_c, target_c)`.
//! Stale draft KV past that point is overwritten by later writes, never
//! re-prefilled.
//!
//! Sampled requests: draft tokens are sampled from the temperature-only
//! softmax and those distributions are returned for the Leviathan
//! accept/reject (top_p/top_k/penalties ignored, as before Phase 15).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_core::{DType, Result, D};

use crate::serving::kv_cache::SequenceBlocks;
use crate::serving::sequence::{Sequence, SeqId};
use crate::serving::speculative::{self, SpeculativeState};

use super::{DraftCx, DraftKind, DraftProposal, DraftSource, RowsMeta, StepObservation};

pub struct ModelDraft {
    state: SpeculativeState,
    removals: Arc<AtomicUsize>,
}

/// One sequence being drafted this call.
struct Active {
    idx: usize,
    seq_id: SeqId,
    k: usize,
    /// Tokens `[draft_c ..= target_c]` still to feed at step 0 (gap + t0).
    step0: Vec<u32>,
    step0_pos: usize,
    temperature: Option<f32>,
}

impl ModelDraft {
    pub fn new(state: SpeculativeState) -> Self {
        Self { state, removals: Arc::new(AtomicUsize::new(0)) }
    }

    /// Number of `on_remove` calls (tests: preemption resets the draft).
    pub fn removal_counter(&self) -> Arc<AtomicUsize> {
        self.removals.clone()
    }

    /// The draft's computed length for a sequence, if tracked.
    pub fn draft_computed(&self, seq_id: SeqId) -> Option<usize> {
        self.state.draft_blocks.get(&seq_id).map(|b| b.num_computed_tokens)
    }

    pub fn state(&self) -> &SpeculativeState {
        &self.state
    }

    /// Context-aware chunked prefill of `toks[from..to]` into the draft KV.
    fn catch_up_prefill(
        &mut self,
        cx: &DraftCx,
        seq_id: SeqId,
        toks: &[u32],
        from: usize,
        to: usize,
    ) -> Result<()> {
        let chunk = cx.max_num_batched_tokens.max(1);
        let mut pos = from;
        while pos < to {
            let n = chunk.min(to - pos);
            let blocks = self.state.draft_blocks.get(&seq_id).expect("draft blocks registered");
            let kvm = &self.state.draft_kv_manager;
            let slots: Vec<u32> = (pos..pos + n)
                .map(|p| {
                    kvm.compute_slot(blocks, p).map(|s| s as u32).ok_or_else(|| {
                        candle_core::Error::Msg(format!("draft KV slot missing for seq {seq_id} pos {p}"))
                    })
                })
                .collect::<Result<_>>()?;
            let mut meta = RowsMeta::default();
            meta.push_chunk(&toks[pos..pos + n], pos, &slots, kvm.block_table(blocks));
            meta.is_all_decode = false;
            let batch = meta.upload(cx.device)?;
            let ctx = batch.forward_context(&self.state.draft_kv_caches, cx.backend);
            let _ = self.state.draft_model.forward(&batch.input_ids, &ctx)?;
            pos += n;
            if let Some(b) = self.state.draft_blocks.get_mut(&seq_id) {
                b.num_computed_tokens = pos;
            }
        }
        Ok(())
    }
}

impl DraftSource for ModelDraft {
    fn kind(&self) -> DraftKind {
        DraftKind::Model
    }

    fn max_k(&self) -> usize {
        self.state.config.max_draft_tokens.max(self.state.config.num_draft_tokens)
    }

    fn on_admit(&mut self, seq: &Sequence) {
        self.state.add_sequence(seq.id);
    }

    fn on_remove(&mut self, seq_id: SeqId) {
        self.removals.fetch_add(1, Ordering::Relaxed);
        self.state.remove_sequence(seq_id);
    }

    fn debug_check(&self, seq: &Sequence) -> std::result::Result<(), String> {
        if let Some(dc) = self.draft_computed(seq.id) {
            // observe() truncates after every verify, so between steps the
            // draft never runs ahead of the target (all-accepted leaves
            // draft_c == target_c - 1; a rejection leaves draft_c == target_c).
            if dc > seq.num_computed_tokens() {
                return Err(format!(
                    "model draft seq {}: draft_c {dc} > target_c {}",
                    seq.id,
                    seq.num_computed_tokens()
                ));
            }
        }
        Ok(())
    }

    fn observe(&mut self, cx: &mut DraftCx, obs: &StepObservation) -> Result<()> {
        for o in obs.committed {
            let Some(b) = self.state.draft_blocks.get_mut(&o.seq_id) else { continue };
            if let Some(seq) = cx.scheduler.get_sequence(o.seq_id) {
                b.num_computed_tokens = b.num_computed_tokens.min(seq.num_computed_tokens());
            }
        }
        Ok(())
    }

    fn propose(&mut self, cx: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>> {
        let mut out = vec![DraftProposal::default(); req.len()];
        let mut active: Vec<Active> = Vec::new();

        for (idx, &(seq_id, k)) in req.iter().enumerate() {
            if k == 0 {
                continue;
            }
            let Some(seq) = cx.scheduler.get_sequence(seq_id) else { continue };
            let target_c = seq.num_computed_tokens();
            let toks = seq.all_tokens();
            if toks.len() != target_c + 1 {
                continue; // not a plain decode position
            }
            let temperature =
                (seq.sampling_params.temperature >= 1e-7).then_some(seq.sampling_params.temperature);
            // Lazy registration (preempted sequences re-enter without admission).
            self.state.add_sequence(seq_id);
            let blocks: &mut SequenceBlocks = self.state.draft_blocks.get_mut(&seq_id).unwrap();
            if blocks.num_computed_tokens > target_c {
                blocks.num_computed_tokens = target_c;
            }
            let draft_c = blocks.num_computed_tokens;
            // Slots for the catch-up plus the k drafted positions
            // (t0 .. d(k-2) are written at target_c .. target_c+k-1).
            if self
                .state
                .draft_kv_manager
                .allocate_slots(blocks, (target_c - draft_c) + k, None)
                .is_none()
            {
                tracing::debug!("draft KV allocation failed for seq {seq_id}; k=0 this step");
                continue;
            }
            let mut start = draft_c;
            if target_c - draft_c >= 2 {
                self.catch_up_prefill(cx, seq_id, &toks, draft_c, target_c)?;
                start = target_c;
            }
            active.push(Active {
                idx,
                seq_id,
                k,
                step0: toks[start..=target_c].to_vec(),
                step0_pos: start,
                temperature,
            });
        }

        let kmax = active.iter().map(|a| a.k).max().unwrap_or(0);
        for step in 0..kmax {
            let mut meta = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
            let mut last_rows: Vec<(usize, usize)> = Vec::new(); // (active idx, row)
            for (ai, a) in active.iter().enumerate() {
                if a.k <= step {
                    continue;
                }
                let blocks = &self.state.draft_blocks[&a.seq_id];
                let kvm = &self.state.draft_kv_manager;
                let table = kvm.block_table(blocks);
                let rows: Vec<(u32, usize)> = if step == 0 {
                    a.step0.iter().enumerate().map(|(j, &t)| (t, a.step0_pos + j)).collect()
                } else {
                    let prev = *out[a.idx].tokens.last().unwrap();
                    vec![(prev, blocks.num_computed_tokens)]
                };
                for (t, p) in rows {
                    let slot = kvm.compute_slot(blocks, p).ok_or_else(|| {
                        candle_core::Error::Msg(format!("draft KV slot missing for seq {} pos {p}", a.seq_id))
                    })?;
                    meta.push_decode_row(t, p, slot as u32, table.clone());
                }
                last_rows.push((ai, meta.num_rows() - 1));
            }
            if last_rows.is_empty() {
                break;
            }
            let batch = meta.upload(cx.device)?;
            let ctx = batch.forward_context(&self.state.draft_kv_caches, cx.backend);
            let logits = self.state.draft_model.forward(&batch.input_ids, &ctx)?;
            let idx: Vec<u32> = last_rows.iter().map(|&(_, r)| r as u32).collect();
            let idx_t = candle_core::Tensor::new(idx.as_slice(), logits.device())?;
            let picked = logits.index_select(&idx_t, 0)?;
            let any_sampled = last_rows.iter().any(|&(ai, _)| active[ai].temperature.is_some());
            let greedy: Vec<u32> = picked.argmax(D::Minus1)?.to_vec1()?;
            let host: Option<Vec<Vec<f32>>> =
                if any_sampled { Some(picked.to_dtype(DType::F32)?.to_vec2()?) } else { None };
            for (n, &(ai, _)) in last_rows.iter().enumerate() {
                let a = &active[ai];
                let rows_fed = if step == 0 { a.step0.len() } else { 1 };
                if let Some(b) = self.state.draft_blocks.get_mut(&a.seq_id) {
                    b.num_computed_tokens += rows_fed;
                }
                let prop = &mut out[a.idx];
                match a.temperature {
                    None => prop.tokens.push(greedy[n]),
                    Some(t) => {
                        let row = &host.as_ref().unwrap()[n];
                        let scaled: Vec<f32> = row.iter().map(|&l| l / t).collect();
                        let probs = speculative::softmax_probs(&scaled);
                        let tok = speculative::sample_from_distribution(&probs) as u32;
                        prop.tokens.push(tok);
                        prop.probs.get_or_insert_with(Vec::new).push(probs);
                    }
                }
            }
        }
        Ok(out)
    }
}
