//! N-gram draft source (DRAFT-02): an adapter over
//! [`NgramDrafter`](crate::serving::ngram_draft::NgramDrafter).
//!
//! Proposals are deterministic (`probs: None`), so verification is the
//! one-hot greedy `accept_greedy` path; the gate only routes plain greedy
//! requests here.
//!
//! History rule (lazy, shared by `observe`, `propose` and `on_admit`): an
//! unknown sequence is registered with ALL its tokens; a known one only gets
//! the tokens beyond its recorded history length. Prefill observations and
//! scheduler-requeued (preempted) sequences therefore never duplicate or lose
//! tokens, and rejected drafts are never appended (only committed tokens are
//! in `all_tokens`).

use std::collections::HashMap;

use candle_core::Result;

use crate::serving::ngram_draft::{NgramDraftConfig, NgramDrafter};
use crate::serving::sequence::{SeqId, Sequence};

use super::{DraftCx, DraftKind, DraftProposal, DraftSource, StepObservation};

/// N-gram draft source.
pub struct NgramDraft {
    drafter: NgramDrafter,
    hist_len: HashMap<SeqId, usize>,
    max_k: usize,
}

fn token_at(seq: &Sequence, i: usize) -> u32 {
    let p = seq.prompt_tokens.len();
    if i < p {
        seq.prompt_tokens[i]
    } else {
        seq.output_tokens[i - p]
    }
}

impl NgramDraft {
    pub fn new(config: NgramDraftConfig) -> Self {
        let max_k = config.max_draft_tokens.max(1);
        Self { drafter: NgramDrafter::new(config), hist_len: HashMap::new(), max_k }
    }

    /// Recorded history length of a sequence (`None` = not initialised yet).
    pub fn history_len(&self, seq_id: SeqId) -> Option<usize> {
        self.hist_len.get(&seq_id).copied()
    }

    /// Bring the history of `seq` up to `seq.all_tokens()`.
    fn sync(&mut self, seq: &Sequence) {
        let total = seq.num_tokens();
        match self.hist_len.get(&seq.id).copied() {
            Some(n) if n <= total => {
                for i in n..total {
                    self.drafter.append_token(seq.id, token_at(seq, i));
                }
            }
            // Unknown, or (defensively) longer than the sequence: rebuild.
            _ => self.drafter.add_sequence(seq.id, &seq.all_tokens()),
        }
        self.hist_len.insert(seq.id, total);
    }
}

impl DraftSource for NgramDraft {
    fn kind(&self) -> DraftKind {
        DraftKind::Ngram
    }

    fn max_k(&self) -> usize {
        self.max_k
    }

    fn on_admit(&mut self, seq: &Sequence) {
        self.sync(seq);
    }

    fn on_remove(&mut self, seq_id: SeqId) {
        self.drafter.remove_sequence(seq_id);
        self.hist_len.remove(&seq_id);
    }

    fn debug_check(&self, seq: &Sequence) -> std::result::Result<(), String> {
        let Some(n) = self.hist_len.get(&seq.id) else { return Ok(()) };
        let h = self.drafter.history(seq.id).unwrap_or(&[]);
        if *n != h.len() || h != seq.all_tokens().as_slice() {
            return Err(format!(
                "ngram seq {}: history ({} tokens, recorded {n}) != all_tokens ({} tokens)",
                seq.id,
                h.len(),
                seq.num_tokens()
            ));
        }
        Ok(())
    }

    fn observe(&mut self, cx: &mut DraftCx, obs: &StepObservation) -> Result<()> {
        for o in obs.committed {
            if let Some(seq) = cx.scheduler.get_sequence(o.seq_id) {
                if seq.is_running() {
                    self.sync(seq);
                }
            }
        }
        Ok(())
    }

    fn propose(&mut self, cx: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>> {
        let mut out = Vec::with_capacity(req.len());
        for &(id, k) in req {
            let tokens = match cx.scheduler.get_sequence(id) {
                Some(seq) => {
                    self.sync(seq);
                    let mut t = self.drafter.draft(id);
                    t.truncate(k);
                    t
                }
                None => Vec::new(),
            };
            out.push(DraftProposal { tokens, probs: None });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::sequence::SamplingParams;

    fn seq(id: SeqId, prompt: Vec<u32>) -> Sequence {
        Sequence::new(id, prompt, SamplingParams::default(), 0)
    }

    #[test]
    fn ngram_sync_is_exact_and_lazy() {
        let mut d = NgramDraft::new(NgramDraftConfig::default());
        let mut s = seq(1, (0..12).map(|i| i % 4).collect());
        d.sync(&s);
        d.sync(&s); // idempotent: no duplicated prompt tokens
        assert_eq!(d.history_len(1), Some(12));
        d.debug_check(&s).unwrap();
        s.append_token(0);
        s.append_token(1);
        d.sync(&s);
        d.debug_check(&s).unwrap();
        assert_eq!(d.drafter.history(1).unwrap(), s.all_tokens().as_slice());
        d.on_remove(1);
        assert_eq!(d.history_len(1), None);
        d.debug_check(&s).unwrap(); // unknown = lazily rebuilt later
        d.sync(&s);
        assert_eq!(d.drafter.history(1).unwrap(), s.all_tokens().as_slice());
    }
}
