//! `ScriptedDraftSource`: a test double that proposes a KNOWN continuation
//! (the spec-off "oracle" output) with controlled corruption.
//!
//! Verify hides draft bugs (a bad draft only lowers acceptance) but not
//! rollback bugs: a draft that is wrong at a controlled position forces a
//! partial accept, and with a target whose attention depends on the KV cache
//! any stale KV / block-table / FSM state after the rollback changes the
//! output. The randomized equivalence tests drive this source.
//!
//! Proposals: for a sequence whose tokens are `all` (prompt + committed
//! output), the oracle continuation is `oracle[all.len()..all.len() + k]`,
//! padded with random tokens past the oracle's end (so max_tokens / stop can
//! land inside an accepted run). Corruption per proposal ([`ScriptMode`]).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_core::Result;

use crate::serving::draft::{DraftCx, DraftKind, DraftProposal, DraftSource, StepObservation};
use crate::serving::sequence::SeqId;

/// How a proposal is derived from the oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptMode {
    /// Exactly the oracle continuation.
    Exact,
    /// Per proposal: p = 0.25 exact, p = 0.1 every token wrong, otherwise one
    /// token replaced at a uniformly random index.
    Randomized,
    /// Every token wrong.
    AllWrong,
    /// Token at index `i` (if `i < k`) replaced by `with`; the rest exact.
    ReplaceAt { i: usize, with: u32 },
}

/// Counters shared with the test.
#[derive(Default, Debug)]
pub struct ScriptStats {
    pub proposals: AtomicUsize,
    pub exact: AtomicUsize,
    pub all_wrong: AtomicUsize,
    pub one_wrong: AtomicUsize,
    /// Proposals for a sequence that matched no oracle prefix (spec diverged
    /// from the oracle: the equality assertion will fail too).
    pub unmatched: AtomicUsize,
    /// Draft tokens past the oracle's end (random padding, before corruption).
    pub padded: AtomicUsize,
    /// `on_remove` calls (finish, cancel, error AND preempt).
    pub removes: AtomicUsize,
}

impl ScriptStats {
    pub fn get(c: &AtomicUsize) -> usize {
        c.load(Ordering::SeqCst)
    }
}

pub struct ScriptedDraftSource {
    /// Full oracle sequences: prompt ++ spec-off output.
    oracles: Vec<Vec<u32>>,
    rng: u64,
    mode: ScriptMode,
    kind: DraftKind,
    max_k: usize,
    vocab: u32,
    stats: Arc<ScriptStats>,
}

impl ScriptedDraftSource {
    /// `oracles[i] = prompt_i ++ output_i`. `kind` should be `Model` for the
    /// generic greedy path (any kind works for greedy requests).
    pub fn new(oracles: Vec<Vec<u32>>, seed: u64, mode: ScriptMode, kind: DraftKind, max_k: usize, vocab: usize) -> Self {
        Self {
            oracles,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            mode,
            kind,
            max_k,
            vocab: vocab as u32,
            stats: Arc::new(ScriptStats::default()),
        }
    }

    pub fn stats(&self) -> Arc<ScriptStats> {
        self.stats.clone()
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }

    /// A token different from `t`.
    fn wrong(&mut self, t: u32) -> u32 {
        (t + 1 + self.below(self.vocab as u64 - 1) as u32) % self.vocab
    }

    /// The oracle whose prefix is `all` (longest match).
    fn oracle_for(&self, all: &[u32]) -> Option<usize> {
        self.oracles
            .iter()
            .enumerate()
            .filter(|(_, o)| o.len() >= all.len() && o[..all.len()] == *all)
            .max_by_key(|(_, o)| o.len())
            .map(|(i, _)| i)
    }

    fn proposal(&mut self, all: &[u32], k: usize) -> Vec<u32> {
        let mut toks: Vec<u32> = match self.oracle_for(all) {
            Some(i) => self.oracles[i].iter().skip(all.len()).take(k).copied().collect(),
            None => {
                self.stats.unmatched.fetch_add(1, Ordering::SeqCst);
                Vec::new()
            }
        };
        while toks.len() < k {
            self.stats.padded.fetch_add(1, Ordering::SeqCst);
            let t = self.below(self.vocab as u64) as u32;
            toks.push(t);
        }
        self.stats.proposals.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            ScriptMode::Exact => {
                self.stats.exact.fetch_add(1, Ordering::SeqCst);
            }
            ScriptMode::AllWrong => {
                for t in toks.iter_mut() {
                    *t = self.wrong(*t);
                }
                self.stats.all_wrong.fetch_add(1, Ordering::SeqCst);
            }
            ScriptMode::ReplaceAt { i, with } => {
                if i < toks.len() {
                    toks[i] = with;
                }
            }
            ScriptMode::Randomized => {
                let r = self.below(100);
                if r < 25 {
                    self.stats.exact.fetch_add(1, Ordering::SeqCst);
                } else if r < 35 {
                    for t in toks.iter_mut() {
                        *t = self.wrong(*t);
                    }
                    self.stats.all_wrong.fetch_add(1, Ordering::SeqCst);
                } else {
                    let i = self.below(k as u64) as usize;
                    toks[i] = self.wrong(toks[i]);
                    self.stats.one_wrong.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        toks
    }
}

impl DraftSource for ScriptedDraftSource {
    fn kind(&self) -> DraftKind {
        self.kind
    }
    fn max_k(&self) -> usize {
        self.max_k
    }
    fn on_remove(&mut self, _seq_id: SeqId) {
        self.stats.removes.fetch_add(1, Ordering::SeqCst);
    }
    fn observe(&mut self, _cx: &mut DraftCx, _obs: &StepObservation) -> Result<()> {
        Ok(())
    }
    fn propose(&mut self, cx: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>> {
        let mut out = Vec::with_capacity(req.len());
        for &(id, k) in req {
            let all = cx.scheduler.get_sequence(id).map(|s| s.all_tokens()).unwrap_or_default();
            let tokens = if k == 0 { Vec::new() } else { self.proposal(&all, k) };
            out.push(DraftProposal { tokens, probs: None });
        }
        Ok(out)
    }
}
