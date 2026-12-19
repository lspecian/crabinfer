//! MTP draft source (DRAFT-03): drafts from the target model's own
//! multi-token-prediction layer (MiMo `model.mtp_layers.{i}`).
//!
//! **KV:** the MTP layer's KV lives in the TARGET paged cache as layer
//! `num_layers + mtp_idx` (the engine allocates `model.num_kv_layers()`
//! layers), so blocks, slots, prefix sharing and preemption are the target's.
//!
//! **Catch-up rule (always on):** after EVERY target forward (prefill chunks,
//! plain decode, verify), whatever source the policy selected, `observe` runs
//! one `mtp_forward` over every target-computed position whose following token
//! is known:
//! - plain / prefill step: the target's exact rows and grouping (same
//!   `RowsMeta` chunks, `is_all_decode` as the target), `next_ids[row]` = the
//!   token after that position (the next prompt token, or the sampled token
//!   for the final row);
//! - verify step: decode-mode subset of the committed rows (`row_range.start ..
//!   + next_tokens.len()`), `next_ids[j] = next_tokens[j]`; rejected rows are
//!   skipped (the target recomputes those positions later).
//!
//! MTP row `q` consumes `(h_q, emb(x_{q+1}))` at position `q`/slot(q) and its
//! logits predict `x_{q+2}`. The row at the frontier (`q = num_computed - 1`)
//! becomes the sequence's pending draft `d1` (it follows the pending token
//! `x_{q+1}`). A prefix-cache hit starts catch-up at the hit length `H`;
//! cached blocks carry the MTP KV written by whoever computed them. The only
//! inexactness is the MTP entry at `H - 1`, which encodes the ORIGINATING
//! sequence's `x_H`: it affects draft quality only, never output.
//!
//! **Depth > 1 (experimental):** chains `mtp_forward(out_hidden[frontier],
//! emb(d_prev))` at position `q + step` with `mtp_idx` 0 reused, writing the
//! slot of the not-yet-computed position (rewritten by the next catch-up).
//! Chaining stops for a sequence whose block table does not cover the slot.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use candle_core::{Device, Result, Tensor, D};

use crate::serving::sequence::{SeqId, Sequence};

use super::{DraftCx, DraftKind, DraftProposal, DraftSource, RowsMeta, SpecMetrics, StepObservation};

/// Shared view of an `MtpDraft`'s state (tests, diagnostics).
#[derive(Clone, Default)]
pub struct MtpProbe {
    pub pending: Arc<Mutex<HashMap<SeqId, Vec<u32>>>>,
    /// Total MTP catch-up rows (target-computed positions) processed.
    pub catchup_rows: Arc<AtomicU64>,
    /// Number of catch-up `mtp_forward` calls (depth-1 stage).
    pub catchup_calls: Arc<AtomicU64>,
}

impl MtpProbe {
    pub fn pending(&self, seq_id: SeqId) -> Option<Vec<u32>> {
        self.pending.lock().unwrap().get(&seq_id).cloned()
    }
    pub fn catchup_rows(&self) -> u64 {
        self.catchup_rows.load(Ordering::Relaxed)
    }
}

/// MTP draft source.
pub struct MtpDraft {
    depth: usize,
    probe: MtpProbe,
}

fn token_at(seq: &Sequence, i: usize) -> u32 {
    let p = seq.prompt_tokens.len();
    if i < p {
        seq.prompt_tokens[i]
    } else {
        seq.output_tokens[i - p]
    }
}

fn ids_tensor(ids: &[u32], device: &Device) -> Result<Tensor> {
    let v: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
    Tensor::new(v.as_slice(), &Device::Cpu)?.to_device(device)
}

/// Frontier row of one sequence in the catch-up batch.
struct Frontier {
    seq_id: SeqId,
    row: usize,
    pos: usize,
}

impl MtpDraft {
    /// `depth` draft tokens per step (>= 1). Marks MTP enabled in `metrics`.
    pub fn new(depth: usize, metrics: &SpecMetrics) -> Self {
        metrics.set_mtp_enabled(true);
        Self { depth: depth.max(1), probe: MtpProbe::default() }
    }

    pub fn probe(&self) -> MtpProbe {
        self.probe.clone()
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    fn drop_pending(&self, seq_id: SeqId) {
        self.probe.pending.lock().unwrap().remove(&seq_id);
    }
}

impl DraftSource for MtpDraft {
    fn kind(&self) -> DraftKind {
        DraftKind::Mtp
    }

    fn needs_hidden(&self) -> bool {
        true
    }

    fn max_k(&self) -> usize {
        self.depth
    }

    fn on_remove(&mut self, seq_id: SeqId) {
        self.drop_pending(seq_id);
    }

    fn debug_check(&self, seq: &Sequence) -> std::result::Result<(), String> {
        if seq.is_running() && !seq.is_prefill() && seq.num_computed_tokens() > 0 && self.probe.pending(seq.id).is_none()
        {
            return Err(format!("mtp seq {}: no pending draft after catch-up", seq.id));
        }
        Ok(())
    }

    fn observe(&mut self, cx: &mut DraftCx, obs: &StepObservation) -> Result<()> {
        let Some(hidden) = obs.target_hidden else {
            // No hidden state (should not happen with needs_hidden): drafts
            // for these sequences are stale.
            for o in obs.committed {
                self.drop_pending(o.seq_id);
            }
            return Ok(());
        };
        let sched = cx.scheduler;
        let mut meta = RowsMeta {
            query_start_loc: vec![0],
            is_all_decode: obs.is_verify || obs.batch.is_all_decode,
            ..Default::default()
        };
        let mut src_rows: Vec<u32> = Vec::new();
        let mut next_ids: Vec<u32> = Vec::new();
        let mut frontier: Vec<Frontier> = Vec::new();

        for o in obs.committed {
            // Finished sequences keep their blocks until cleanup: still write
            // their MTP KV (completed blocks may be prefix-cached).
            let Some(seq) = sched.get_sequence(o.seq_id) else {
                self.drop_pending(o.seq_id);
                continue;
            };
            let total = seq.num_tokens();
            let last_pos = if obs.is_verify {
                let m = o.next_tokens.len().min(o.row_range.len());
                if m == 0 {
                    self.drop_pending(o.seq_id);
                    continue;
                }
                for j in 0..m {
                    let r = o.row_range.start + j;
                    meta.push_decode_row(
                        obs.batch.input_ids[r],
                        obs.batch.positions[r] as usize,
                        obs.batch.slots[r],
                        obs.batch.block_tables[r].clone(),
                    );
                    src_rows.push(r as u32);
                    next_ids.push(o.next_tokens[j]);
                }
                o.first_pos + m - 1
            } else {
                let r0 = o.row_range.start;
                // Rows whose following token is known.
                let avail = total.saturating_sub(o.first_pos + 1).min(o.row_range.len());
                let Some(si) = obs.batch.query_start_loc.iter().position(|&q| q == r0) else {
                    self.drop_pending(o.seq_id);
                    continue;
                };
                if avail == 0 || si >= obs.batch.block_tables.len() {
                    self.drop_pending(o.seq_id);
                    continue;
                }
                meta.push_chunk(
                    &obs.batch.input_ids[r0..r0 + avail],
                    o.first_pos,
                    &obs.batch.slots[r0..r0 + avail],
                    obs.batch.block_tables[si].clone(),
                );
                for j in 0..avail {
                    src_rows.push((r0 + j) as u32);
                    next_ids.push(token_at(seq, o.first_pos + j + 1));
                }
                o.first_pos + avail - 1
            };
            // Frontier: the row's next token is the pending (uncomputed) one.
            if seq.is_running() && last_pos + 2 == total {
                frontier.push(Frontier { seq_id: o.seq_id, row: meta.num_rows() - 1, pos: last_pos });
            } else {
                self.drop_pending(o.seq_id);
            }
        }
        if meta.num_rows() == 0 {
            return Ok(());
        }
        self.probe.catchup_rows.fetch_add(meta.num_rows() as u64, Ordering::Relaxed);
        self.probe.catchup_calls.fetch_add(1, Ordering::Relaxed);

        let dev = cx.device;
        let batch = meta.upload(dev)?;
        let ctx = batch.forward_context(cx.kv_caches, cx.backend).with_kv_quant(cx.kv_quant);
        let idx = Tensor::new(src_rows.as_slice(), hidden.device())?;
        let h = hidden.index_select(&idx, 0)?;
        let next = ids_tensor(&next_ids, dev)?;
        let logits_rows: Vec<usize> = frontier.iter().map(|f| f.row).collect();
        let (logits, out_hidden) = cx.target.mtp_forward(&h, &next, &ctx, 0, &logits_rows)?;
        if frontier.is_empty() {
            return Ok(());
        }
        let d1: Vec<u32> = logits.argmax(D::Minus1)?.to_vec1()?;
        let mut drafts: Vec<Vec<u32>> = d1.iter().map(|&t| vec![t]).collect();

        // Depth > 1: chain at the next position(s).
        if self.depth > 1 {
            let kv = sched.kv_cache();
            let rows_idx = Tensor::new(logits_rows.iter().map(|&r| r as u32).collect::<Vec<_>>().as_slice(), dev)?;
            let mut prev_hidden = out_hidden.index_select(&rows_idx, 0)?;
            // Active entries: index into `frontier`.
            let mut active: Vec<usize> = (0..frontier.len()).collect();
            for step in 1..self.depth {
                let mut m2 = RowsMeta { query_start_loc: vec![0], is_all_decode: true, ..Default::default() };
                let mut keep: Vec<usize> = Vec::new(); // positions in `active`
                for (ai, &fi) in active.iter().enumerate() {
                    let f = &frontier[fi];
                    let Some(seq) = sched.get_sequence(f.seq_id) else { continue };
                    let pos = f.pos + step;
                    let Some(slot) = kv.compute_slot(&seq.blocks, pos) else { continue };
                    let tok = *drafts[fi].last().unwrap();
                    m2.push_decode_row(tok, pos, slot as u32, kv.block_table(&seq.blocks));
                    keep.push(ai);
                }
                if keep.is_empty() {
                    break;
                }
                let sel = Tensor::new(keep.iter().map(|&k| k as u32).collect::<Vec<_>>().as_slice(), dev)?;
                let h2 = prev_hidden.index_select(&sel, 0)?;
                let toks: Vec<u32> = m2.input_ids.clone();
                let b2 = m2.upload(dev)?;
                let ctx2 = b2.forward_context(cx.kv_caches, cx.backend).with_kv_quant(cx.kv_quant);
                let all: Vec<usize> = (0..keep.len()).collect();
                let (l2, o2) = cx.target.mtp_forward(&h2, &ids_tensor(&toks, dev)?, &ctx2, 0, &all)?;
                let d: Vec<u32> = l2.argmax(D::Minus1)?.to_vec1()?;
                let new_active: Vec<usize> = keep.iter().map(|&ai| active[ai]).collect();
                for (j, &fi) in new_active.iter().enumerate() {
                    drafts[fi].push(d[j]);
                }
                active = new_active;
                prev_hidden = o2;
            }
        }

        let mut pending = self.probe.pending.lock().unwrap();
        for (f, d) in frontier.iter().zip(drafts) {
            pending.insert(f.seq_id, d);
        }
        Ok(())
    }

    fn propose(&mut self, _cx: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>> {
        let pending = self.probe.pending.lock().unwrap();
        Ok(req
            .iter()
            .map(|&(id, k)| {
                // No pending draft yet (lazy): offer 0 tokens until catch-up runs.
                let mut tokens = pending.get(&id).cloned().unwrap_or_default();
                tokens.truncate(k);
                DraftProposal { tokens, probs: None }
            })
            .collect())
    }
}
