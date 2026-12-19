//! Per-sequence speculation eligibility.
//!
//! v1.1 MTP and n-gram speculation is greedy-only: the verify step accepts a
//! draft token when it equals the target argmax, which is exact only for
//! greedy decoding without logit processors. Requests that sample
//! (`temperature > 0`), use nucleus/top-k filtering or a repetition penalty
//! therefore decode with k = 0 for those sources (counted as
//! `skipped{reason="sampling"}`).
//!
//! The draft-model source (`DraftKind::Model`) keeps its pre-Phase-15
//! semantics so DRAFT-01 does not regress: greedy requests use greedy
//! acceptance; sampled requests use the Leviathan accept/reject with
//! **temperature-only** target and draft distributions. `top_p`, `top_k` and
//! `repetition_penalty` are ignored by the Model path, exactly as before.
//!
//! Logprob requests are never speculated (the verify path does not compute
//! per-token logprobs yet). Guided requests are not speculated in 15-01
//! (15-04 relaxes this for greedy).

use crate::serving::sequence::SamplingParams;

use super::DraftKind;

/// Why a sequence decoded without a draft this step.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SkipReason {
    GuidedUnsupported = 0,
    Sampling = 1,
    Logprobs = 2,
    LookaheadAlloc = 3,
    BatchCap = 4,
}

impl SkipReason {
    /// All reasons, in index order.
    pub const ALL: [SkipReason; 5] = [
        SkipReason::GuidedUnsupported,
        SkipReason::Sampling,
        SkipReason::Logprobs,
        SkipReason::LookaheadAlloc,
        SkipReason::BatchCap,
    ];

    /// Prometheus label value.
    pub fn label(self) -> &'static str {
        match self {
            SkipReason::GuidedUnsupported => "guided_unsupported",
            SkipReason::Sampling => "sampling",
            SkipReason::Logprobs => "logprobs",
            SkipReason::LookaheadAlloc => "lookahead_alloc",
            SkipReason::BatchCap => "batch_cap",
        }
    }
}

/// True when the request decodes greedily with no logit processors.
pub fn is_plain_greedy(params: &SamplingParams) -> bool {
    params.temperature < 1e-7
        && params.top_p >= 1.0
        && params.top_k == 0
        && (params.repetition_penalty - 1.0).abs() < 1e-6
}

/// `None` when `kind` may draft for a request with these parameters,
/// otherwise the reason it may not.
pub fn eligibility(kind: DraftKind, params: &SamplingParams, is_guided: bool) -> Option<SkipReason> {
    if kind == DraftKind::None {
        return None;
    }
    if params.logprobs {
        return Some(SkipReason::Logprobs);
    }
    if is_guided {
        return Some(SkipReason::GuidedUnsupported);
    }
    match kind {
        // Temperature-only semantics (see module docs).
        DraftKind::Model => None,
        DraftKind::Ngram | DraftKind::Mtp => {
            if is_plain_greedy(params) {
                None
            } else {
                Some(SkipReason::Sampling)
            }
        }
        DraftKind::None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greedy() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn greedy_is_eligible_for_every_kind() {
        for k in [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model] {
            assert_eq!(eligibility(k, &greedy(), false), None, "{k:?}");
        }
    }

    #[test]
    fn logprobs_and_guided_skip() {
        let p = SamplingParams { logprobs: true, ..greedy() };
        for k in [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model] {
            assert_eq!(eligibility(k, &p, false), Some(SkipReason::Logprobs));
            assert_eq!(eligibility(k, &greedy(), true), Some(SkipReason::GuidedUnsupported));
        }
    }

    #[test]
    fn sampling_skips_ngram_mtp_but_not_model() {
        let variants = [
            SamplingParams { temperature: 0.8, ..greedy() },
            SamplingParams { top_p: 0.9, ..greedy() },
            SamplingParams { top_k: 5, ..greedy() },
            SamplingParams { repetition_penalty: 1.1, ..greedy() },
        ];
        for p in &variants {
            assert_eq!(eligibility(DraftKind::Ngram, p, false), Some(SkipReason::Sampling));
            assert_eq!(eligibility(DraftKind::Mtp, p, false), Some(SkipReason::Sampling));
        }
        assert_eq!(eligibility(DraftKind::Model, &variants[0], false), None);
    }
}
