//! Per-sequence speculation eligibility.
//!
//! v1.1 MTP and n-gram speculation is greedy-only: the verify step accepts a
//! draft token when it equals the target argmax, which is exact only for
//! greedy decoding without logit processors. Requests that sample
//! (`temperature > 0`, with or without nucleus/top-k filtering) or use a
//! repetition penalty therefore decode with k = 0 for those sources (counted as
//! `skipped{reason="sampling"}`).
//!
//! The draft-model source (`DraftKind::Model`) keeps its pre-Phase-15
//! semantics so DRAFT-01 does not regress: greedy requests use greedy
//! acceptance; sampled requests use the Leviathan accept/reject with
//! **temperature-only** target and draft distributions. `top_p`, `top_k` and
//! `repetition_penalty` are ignored by the Model path, exactly as before.
//!
//! Logprob requests are never speculated (the verify path does not compute
//! per-token logprobs yet).
//!
//! Guided requests are speculated when they decode greedily (temperature 0)
//! by every source: verify walks the rows with the sequence's FSM (mask ->
//! argmax -> compare -> commit, see `verify::guided_verify_walk`). Sampled
//! guided requests stay `GuidedUnsupported` (accept/reject over a masked,
//! state-dependent distribution is not implemented).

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
///
/// `top_p` / `top_k` do not matter at temperature 0: the engine's
/// `sample_token` returns the argmax before any filtering, so a temperature-0
/// request with the OpenAI chat default `top_p = 0.9` is plain greedy too
/// (15-04: otherwise every chat request was skipped as `sampling`). A
/// repetition penalty would change the argmax, so it still disqualifies.
pub fn is_plain_greedy(params: &SamplingParams) -> bool {
    params.temperature < 1e-7 && (params.repetition_penalty - 1.0).abs() < 1e-6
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
    if is_guided && params.temperature >= 1e-7 {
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
    fn logprobs_skip() {
        let p = SamplingParams { logprobs: true, ..greedy() };
        for k in [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model] {
            assert_eq!(eligibility(k, &p, false), Some(SkipReason::Logprobs));
            assert_eq!(eligibility(k, &p, true), Some(SkipReason::Logprobs));
        }
    }

    /// 15-04: guided greedy is eligible for every source; guided sampled is not.
    #[test]
    fn guided_greedy_eligible_guided_sampled_not() {
        for k in [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model] {
            assert_eq!(eligibility(k, &greedy(), true), None, "{k:?}");
        }
        let sampled = SamplingParams { temperature: 0.7, ..greedy() };
        for k in [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model] {
            assert_eq!(eligibility(k, &sampled, true), Some(SkipReason::GuidedUnsupported), "{k:?}");
        }
        // Greedy guided with a logit processor: the plain-greedy rule still applies.
        let penalised = SamplingParams { repetition_penalty: 1.2, ..greedy() };
        assert_eq!(eligibility(DraftKind::Ngram, &penalised, true), Some(SkipReason::Sampling));
        assert_eq!(eligibility(DraftKind::Model, &penalised, true), None);
    }

    #[test]
    fn sampling_skips_ngram_mtp_but_not_model() {
        let variants = [
            SamplingParams { temperature: 0.8, ..greedy() },
            SamplingParams { temperature: 0.8, top_p: 0.9, ..greedy() },
            SamplingParams { temperature: 0.8, top_k: 5, ..greedy() },
            SamplingParams { repetition_penalty: 1.1, ..greedy() },
        ];
        for p in &variants {
            assert_eq!(eligibility(DraftKind::Ngram, p, false), Some(SkipReason::Sampling));
            assert_eq!(eligibility(DraftKind::Mtp, p, false), Some(SkipReason::Sampling));
        }
        assert_eq!(eligibility(DraftKind::Model, &variants[0], false), None);
    }

    /// Temperature 0 ignores top_p / top_k (argmax first): still eligible.
    #[test]
    fn greedy_with_top_p_or_top_k_is_eligible() {
        for p in [SamplingParams { top_p: 0.9, ..greedy() }, SamplingParams { top_k: 5, ..greedy() }] {
            for k in [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model] {
                assert_eq!(eligibility(k, &p, false), None, "{k:?}");
                assert_eq!(eligibility(k, &p, true), None, "{k:?} guided");
            }
        }
    }
}
