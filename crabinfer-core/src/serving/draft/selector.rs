//! Adaptive per-request draft source selector (DRAFT-05).
//!
//! Every step the selector chooses one arm per request, from
//! `none | ngram | mtp | model`, together with a per-request depth k:
//!
//! - **Acceptance.** Each request keeps a per-arm EWMA of per-token
//!   acceptance `a` (alpha [`SelectorConfig::accept_alpha`]). It is updated
//!   only on steps where the arm offered at least one token. MTP and the draft
//!   model start from priors. N-gram starts unknown and is estimated by a free
//!   shadow: the runtime asks the n-gram drafter what it WOULD propose, scores
//!   that against the tokens that get committed, and never verifies it
//!   ([`SourcePolicy::record_shadow`]).
//! - **Cost.** Global wall-time EWMAs (alpha [`SelectorConfig::cost_alpha`]),
//!   keyed by row bucket {1,2,4,8,16,32}: plain decode `t_decode(B)`, verify
//!   `t_verify(R)` and per-source draft time `t_draft(kind)`. They are
//!   measured, so any extra cost inside a forward is included automatically,
//!   such as an expert-offload miss.
//! - **Score.** `E(a,k) = (1 - a^(k+1)) / (1 - a)` expected tokens per step,
//!   and `S_arm = E / (t_verify(B+k) + t_draft) * t_decode(B)`, with
//!   `S_none = 1`. Here k is the arm's depth, capped by an EWMA of the tokens
//!   the arm actually offered: n-gram may offer fewer than k.
//! - **Hysteresis.** The current arm is kept unless the best arm scores more
//!   than `margin` (3%) above it AND the current arm has run for at least
//!   `dwell` steps. The first choice of a request is never a switch.
//! - **Probing.** An arm other than n-gram, with no samples for
//!   `probe_interval` steps, is tried for `probe_steps` steps, but only if its
//!   score at `a = probe_acceptance` would beat the current arm. A probe is
//!   not a switch.
//! - **Depth.** Each arm of each request starts at the configured k. After a
//!   sample, k goes up by 1 when `a > depth_up` and down by 1 when
//!   `a < depth_down`, clamped to `[1, max_k]`. There is no global depth.
//! - **N-gram no-match.** When n-gram offers 0 tokens, the step falls through
//!   to the next-best arm ([`SourcePolicy::fallback`]). The current arm is
//!   unchanged.

use std::collections::HashMap;

use super::{CostSample, DraftKind, SourcePolicy};
use crate::serving::sequence::SeqId;

/// Row buckets for the cost EWMAs.
pub const ROW_BUCKETS: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// Selector constants. The defaults are the RESEARCH Pattern 7 values.
#[derive(Clone, Debug)]
pub struct SelectorConfig {
    /// EWMA alpha for wall-time costs.
    pub cost_alpha: f64,
    /// EWMA alpha for per-request acceptance.
    pub accept_alpha: f64,
    /// A switch needs `S_best > S_cur * margin`.
    pub margin: f64,
    /// Minimum steps on the current arm before a switch.
    pub dwell: usize,
    /// Steps without a sample before an arm may be probed.
    pub probe_interval: u64,
    /// Steps a probe lasts.
    pub probe_steps: usize,
    /// Acceptance assumed when deciding whether a probe could win.
    pub probe_acceptance: f64,
    /// Starting acceptance for MTP.
    pub prior_mtp: f64,
    /// Starting acceptance for the draft model.
    pub prior_model: f64,
    /// Prior verify cost: `t_verify(R) = t_decode(B) * (1 + c * (R - B))`.
    pub verify_row_cost: f64,
    /// Prior MTP draft cost as a fraction of `t_decode`.
    pub mtp_cost_frac: f64,
    /// Prior draft-model step cost as a fraction of `t_decode`.
    pub model_cost_frac: f64,
    /// Depth +1 above this acceptance.
    pub depth_up: f64,
    /// Depth -1 below this acceptance.
    pub depth_down: f64,
}

impl Default for SelectorConfig {
    fn default() -> Self {
        Self {
            cost_alpha: 0.1,
            accept_alpha: 0.2,
            margin: 1.03,
            dwell: 8,
            probe_interval: 64,
            probe_steps: 2,
            probe_acceptance: 0.8,
            prior_mtp: 0.7,
            prior_model: 0.6,
            verify_row_cost: 0.05,
            mtp_cost_frac: 0.35,
            model_cost_frac: 0.3,
            depth_up: 0.8,
            depth_down: 0.5,
        }
    }
}

/// Expected committed tokens per step at per-token acceptance `a` and depth
/// `k`: `(1 - a^(k+1)) / (1 - a)`, which is `k + 1` at `a = 1`.
pub fn expected_tokens(a: f64, k: usize) -> f64 {
    expected_tokens_f(a, k as f64)
}

/// [`expected_tokens`] for a fractional (mean offered) depth.
pub fn expected_tokens_f(a: f64, k: f64) -> f64 {
    let a = a.clamp(0.0, 1.0);
    let k = k.max(0.0);
    if 1.0 - a < 1e-9 {
        return k + 1.0;
    }
    (1.0 - a.powf(k + 1.0)) / (1.0 - a)
}

fn bucket(rows: usize) -> usize {
    ROW_BUCKETS.iter().position(|&b| rows <= b).unwrap_or(ROW_BUCKETS.len() - 1)
}

fn kidx(k: DraftKind) -> usize {
    k as usize
}

#[derive(Clone, Copy, Debug, Default)]
struct Ewma(Option<f64>);

impl Ewma {
    fn update(&mut self, x: f64, alpha: f64) {
        self.0 = Some(match self.0 {
            None => x,
            Some(v) => v + alpha * (x - v),
        });
    }
}

/// Nearest measured bucket to `b`, preferring the lower one on a tie.
fn nearest(v: &[Ewma; 6], b: usize) -> Option<(usize, f64)> {
    (0..6)
        .filter_map(|i| v[i].0.map(|x| (i, x)))
        .min_by_key(|(i, _)| (i.abs_diff(b), *i))
}

/// Global wall-time cost model.
#[derive(Clone, Debug, Default)]
struct CostModel {
    decode: [Ewma; 6],
    verify: [Ewma; 6],
    /// Mean row count of the verify samples in each bucket.
    verify_rows: [Ewma; 6],
    draft: [[Ewma; 6]; 4],
}

impl CostModel {
    fn t_decode(&self, cfg: &SelectorConfig, b: usize) -> f64 {
        let bi = bucket(b);
        if let Some(x) = self.decode[bi].0 {
            return x;
        }
        // No plain decode measured at this size (spec may run every step):
        // derive it from the nearest verify sample by inverting the prior.
        if let Some((vi, t)) = nearest(&self.verify, bi) {
            let r = self.verify_rows[vi].0.unwrap_or(ROW_BUCKETS[vi] as f64);
            let f = (1.0 + cfg.verify_row_cost * (r - b as f64)).max(0.5);
            return t / f;
        }
        if let Some((_, x)) = nearest(&self.decode, bi) {
            return x;
        }
        1.0
    }

    fn t_verify(&self, cfg: &SelectorConfig, r: usize, b: usize) -> f64 {
        if let Some(x) = self.verify[bucket(r)].0 {
            return x;
        }
        self.t_decode(cfg, b) * (1.0 + cfg.verify_row_cost * (r as f64 - b as f64)).max(0.5)
    }

    fn t_draft(&self, cfg: &SelectorConfig, kind: DraftKind, b: usize) -> f64 {
        if let Some((_, x)) = nearest(&self.draft[kidx(kind)], bucket(b)) {
            return x;
        }
        let frac = match kind {
            DraftKind::Mtp => cfg.mtp_cost_frac,
            DraftKind::Model => cfg.model_cost_frac,
            DraftKind::Ngram | DraftKind::None => 0.0,
        };
        frac * self.t_decode(cfg, b)
    }
}

#[derive(Clone, Copy, Debug)]
struct Arm {
    /// Per-token acceptance EWMA (`None` = no estimate yet).
    a: Option<f64>,
    /// Per-request depth.
    k: usize,
    /// EWMA of tokens actually offered per offer (a source may offer fewer
    /// than k, e.g. n-gram with a short continuation).
    len: Option<f64>,
    /// Request step of the last sample (or probe attempt).
    last_sample: u64,
}

#[derive(Clone, Debug)]
struct Req {
    /// `None` until the first choice.
    cur: Option<DraftKind>,
    steps_on_cur: usize,
    step: u64,
    arms: [Arm; 4],
    /// Active probe: (arm, steps left after this one).
    probe: Option<(DraftKind, usize)>,
    /// Previous arm of a switch made this step, taken by `last_switch`.
    pending_switch: Option<DraftKind>,
    /// Score of the arm returned by the last `choose`.
    last_score: f64,
}

/// Adaptive per-request source and depth policy (`SpecMode::Auto`).
pub struct DraftSelector {
    cfg: SelectorConfig,
    initial_k: usize,
    max_k: [usize; 4],
    costs: CostModel,
    reqs: HashMap<SeqId, Req>,
    batch_rows: usize,
    switches: u64,
}

impl DraftSelector {
    /// `initial_k` is the configured `--num-draft-tokens` (each arm clamps it
    /// to its source's `max_k`).
    pub fn new(cfg: SelectorConfig, initial_k: usize) -> Self {
        Self {
            cfg,
            initial_k: initial_k.max(1),
            max_k: [0; 4],
            costs: CostModel::default(),
            reqs: HashMap::new(),
            batch_rows: 1,
            switches: 0,
        }
    }

    pub fn config(&self) -> &SelectorConfig {
        &self.cfg
    }

    /// Total switches made so far (all requests).
    pub fn switches(&self) -> u64 {
        self.switches
    }

    /// Requests with live state.
    pub fn tracked(&self) -> usize {
        self.reqs.len()
    }

    /// Current arm of a request.
    pub fn current(&self, seq_id: SeqId) -> Option<DraftKind> {
        self.reqs.get(&seq_id).and_then(|r| r.cur)
    }

    /// Per-request depth of an arm.
    pub fn depth(&self, seq_id: SeqId, kind: DraftKind) -> Option<usize> {
        self.reqs.get(&seq_id).map(|r| r.arms[kidx(kind)].k)
    }

    /// Per-request acceptance estimate of an arm.
    pub fn acceptance(&self, seq_id: SeqId, kind: DraftKind) -> Option<f64> {
        self.reqs.get(&seq_id).and_then(|r| r.arms[kidx(kind)].a)
    }

    fn new_req(&self) -> Req {
        let arm = |kind: DraftKind, a: Option<f64>| Arm {
            a,
            k: self.initial_k.min(self.max_k[kidx(kind)]).max(1),
            len: None,
            last_sample: 0,
        };
        Req {
            cur: None,
            steps_on_cur: 0,
            step: 0,
            arms: [
                arm(DraftKind::None, None),
                arm(DraftKind::Ngram, None),
                arm(DraftKind::Mtp, Some(self.cfg.prior_mtp)),
                arm(DraftKind::Model, Some(self.cfg.prior_model)),
            ],
            probe: None,
            pending_switch: None,
            last_score: 1.0,
        }
    }

    /// `S_arm` at the request's depth; `a` overrides the estimate.
    fn score(&self, req: &Req, kind: DraftKind, a: Option<f64>) -> f64 {
        if kind == DraftKind::None {
            return 1.0;
        }
        let arm = &req.arms[kidx(kind)];
        let Some(a) = a.or(arm.a) else { return 0.0 };
        if arm.k == 0 || self.max_k[kidx(kind)] == 0 {
            return 0.0;
        }
        // Expected offered depth: k, or fewer if the source offers less.
        let k = arm.len.map_or(arm.k as f64, |l| l.min(arm.k as f64)).max(1.0);
        let b = self.batch_rows.max(1);
        let c = &self.costs;
        let denom = c.t_verify(&self.cfg, b + k.ceil() as usize, b) + c.t_draft(&self.cfg, kind, b);
        if denom <= 0.0 {
            return 0.0;
        }
        expected_tokens_f(a, k) / denom * c.t_decode(&self.cfg, b)
    }

    /// Best of `none` + `cands` (ties keep the earlier one; `none` first).
    fn best(&self, req: &Req, cands: &[DraftKind]) -> (DraftKind, f64) {
        let mut best = (DraftKind::None, 1.0);
        for &k in cands {
            let s = self.score(req, k, None);
            if s > best.1 {
                best = (k, s);
            }
        }
        best
    }

    fn ret(req: &Req, kind: DraftKind) -> (DraftKind, usize) {
        if kind == DraftKind::None {
            (DraftKind::None, 0)
        } else {
            (kind, req.arms[kidx(kind)].k)
        }
    }

    fn update_arm(&mut self, seq_id: SeqId, kind: DraftKind, offered: usize, accepted: usize) {
        if offered == 0 || kind == DraftKind::None {
            return;
        }
        let max_k = self.max_k[kidx(kind)].max(1);
        let (alpha, up, down) = (self.cfg.accept_alpha, self.cfg.depth_up, self.cfg.depth_down);
        let Some(req) = self.reqs.get_mut(&seq_id) else { return };
        let step = req.step;
        let arm = &mut req.arms[kidx(kind)];
        let x = accepted.min(offered) as f64 / offered as f64;
        let a = match arm.a {
            None => x,
            Some(v) => v + alpha * (x - v),
        };
        arm.a = Some(a);
        let o = offered as f64;
        arm.len = Some(arm.len.map_or(o, |l| l + alpha * (o - l)));
        arm.last_sample = step;
        if a > up {
            arm.k += 1;
        } else if a < down {
            arm.k = arm.k.saturating_sub(1);
        }
        arm.k = arm.k.clamp(1, max_k);
    }
}

impl SourcePolicy for DraftSelector {
    fn choose(&mut self, seq_id: SeqId, available: &[DraftKind]) -> (DraftKind, usize) {
        let avail: Vec<DraftKind> = available
            .iter()
            .copied()
            .filter(|&k| k != DraftKind::None && self.max_k[kidx(k)] > 0)
            .collect();
        let mut req = self.reqs.remove(&seq_id).unwrap_or_else(|| self.new_req());
        req.step += 1;
        let (best, best_s) = self.best(&req, &avail);
        let mut switched = false;
        match req.cur {
            None => {
                req.cur = Some(best);
                req.steps_on_cur = 0;
            }
            Some(cur) => {
                let gone = cur != DraftKind::None && !avail.contains(&cur);
                let cur_s = if gone { 0.0 } else { self.score(&req, cur, None) };
                let wins = best_s > cur_s * self.cfg.margin && req.steps_on_cur >= self.cfg.dwell;
                if best != cur && (gone || wins) {
                    tracing::debug!(seq_id, from = ?cur, to = ?best, cur_s, best_s, "spec selector switch");
                    req.pending_switch = Some(cur);
                    req.cur = Some(best);
                    req.steps_on_cur = 0;
                    req.probe = None;
                    self.switches += 1;
                    switched = true;
                }
            }
        }
        let cur = req.cur.unwrap_or(DraftKind::None);
        let cur_s = self.score(&req, cur, None);

        // Probes (never on a switch step, so a switch's target is what is returned).
        if !switched {
            if let Some((arm, left)) = req.probe.take() {
                if left > 0 && avail.contains(&arm) {
                    if left > 1 {
                        req.probe = Some((arm, left - 1));
                    }
                    req.last_score = self.score(&req, arm, None);
                    let r = Self::ret(&req, arm);
                    self.reqs.insert(seq_id, req);
                    return r;
                }
            }
            for &arm in &avail {
                if arm == cur || arm == DraftKind::Ngram {
                    continue;
                }
                if req.step.saturating_sub(req.arms[kidx(arm)].last_sample) < self.cfg.probe_interval {
                    continue;
                }
                // Throttle: re-check this arm only after another interval.
                req.arms[kidx(arm)].last_sample = req.step;
                if self.score(&req, arm, Some(self.cfg.probe_acceptance)) > cur_s {
                    if self.cfg.probe_steps > 1 {
                        req.probe = Some((arm, self.cfg.probe_steps - 1));
                    }
                    req.last_score = self.score(&req, arm, None);
                    let r = Self::ret(&req, arm);
                    self.reqs.insert(seq_id, req);
                    return r;
                }
            }
        }

        req.steps_on_cur += 1;
        req.last_score = cur_s;
        let r = Self::ret(&req, cur);
        self.reqs.insert(seq_id, req);
        r
    }

    fn record(&mut self, seq_id: SeqId, kind: DraftKind, offered: usize, accepted: usize) {
        self.update_arm(seq_id, kind, offered, accepted);
    }

    fn record_shadow(&mut self, seq_id: SeqId, offered: usize, accepted: usize) {
        self.update_arm(seq_id, DraftKind::Ngram, offered, accepted);
    }

    fn shadow_k(&self, seq_id: SeqId) -> Option<usize> {
        if self.max_k[kidx(DraftKind::Ngram)] == 0 {
            return None;
        }
        Some(self.reqs.get(&seq_id).map_or(self.initial_k, |r| r.arms[kidx(DraftKind::Ngram)].k))
    }

    fn record_cost(&mut self, s: CostSample) {
        let alpha = self.cfg.cost_alpha;
        let bi = bucket(s.rows.max(1));
        if s.kind == DraftKind::None {
            if s.forward_nanos == 0 {
                return;
            }
            let t = s.forward_nanos as f64;
            if s.is_verify {
                self.costs.verify[bi].update(t, alpha);
                self.costs.verify_rows[bi].update(s.rows as f64, alpha);
            } else {
                self.costs.decode[bi].update(t, alpha);
            }
        } else {
            self.costs.draft[kidx(s.kind)][bi].update(s.draft_nanos as f64, alpha);
        }
    }

    fn on_remove(&mut self, seq_id: SeqId) {
        self.reqs.remove(&seq_id);
    }

    fn last_switch(&mut self, seq_id: SeqId) -> Option<DraftKind> {
        self.reqs.get_mut(&seq_id).and_then(|r| r.pending_switch.take())
    }

    fn begin_step(&mut self, batch_rows: usize) {
        self.batch_rows = batch_rows.max(1);
    }

    fn fallback(&mut self, seq_id: SeqId, failed: DraftKind, available: &[DraftKind]) -> (DraftKind, usize) {
        let Some(req) = self.reqs.get(&seq_id) else { return (DraftKind::None, 0) };
        let cands: Vec<DraftKind> = available
            .iter()
            .copied()
            .filter(|&k| k != failed && k != DraftKind::None && self.max_k[kidx(k)] > 0)
            .collect();
        let (best, _) = self.best(req, &cands);
        Self::ret(req, best)
    }

    fn cap_priority(&self, seq_id: SeqId) -> Option<f64> {
        self.reqs.get(&seq_id).map(|r| r.last_score)
    }

    fn set_source_max_k(&mut self, kind: DraftKind, max_k: usize) {
        self.max_k[kidx(kind)] = max_k;
    }

    fn filters_eligible(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: u64 = 1_000_000;

    /// Selector with the given sources and flat costs: t_decode = t_verify = T
    /// for every size and draft cost `draft_frac * T`, so `S = E / (1 + frac)`.
    fn selector(cfg: SelectorConfig, k: usize, srcs: &[(DraftKind, usize, f64)]) -> DraftSelector {
        let mut s = DraftSelector::new(cfg, k);
        for &rows in &ROW_BUCKETS {
            s.record_cost(CostSample { kind: DraftKind::None, rows, draft_nanos: 0, forward_nanos: T, is_verify: false });
            s.record_cost(CostSample { kind: DraftKind::None, rows, draft_nanos: 0, forward_nanos: T, is_verify: true });
        }
        for &(kind, max_k, frac) in srcs {
            s.set_source_max_k(kind, max_k);
            s.record_cost(CostSample {
                kind,
                rows: 1,
                draft_nanos: (frac * T as f64) as u64,
                forward_nanos: 0,
                is_verify: true,
            });
        }
        s
    }

    fn kinds(srcs: &[(DraftKind, usize, f64)]) -> Vec<DraftKind> {
        srcs.iter().map(|x| x.0).collect()
    }

    #[test]
    fn expected_tokens_formula() {
        for k in 0..6 {
            assert!((expected_tokens(0.0, k) - 1.0).abs() < 1e-12);
            assert!((expected_tokens(1.0, k) - (k + 1) as f64).abs() < 1e-12);
        }
        assert!((expected_tokens(0.8, 1) - 1.8).abs() < 1e-12);
        assert!((expected_tokens(0.8, 3) - 2.952).abs() < 1e-12);
        assert!(expected_tokens(1.0 - 1e-12, 4).is_finite());
    }

    #[test]
    fn picks_none_when_spec_slower() {
        // Verify costs 3x a decode step and drafting costs another decode
        // step: even a = 1 at k = 1 gives 2 / 4 < 1.
        let mut s = DraftSelector::new(SelectorConfig::default(), 1);
        for &rows in &ROW_BUCKETS {
            s.record_cost(CostSample { kind: DraftKind::None, rows, draft_nanos: 0, forward_nanos: T, is_verify: false });
            s.record_cost(CostSample { kind: DraftKind::None, rows, draft_nanos: 0, forward_nanos: 3 * T, is_verify: true });
        }
        for kind in [DraftKind::Mtp, DraftKind::Model, DraftKind::Ngram] {
            s.set_source_max_k(kind, 1);
            s.record_cost(CostSample { kind, rows: 1, draft_nanos: T, forward_nanos: 0, is_verify: true });
        }
        let avail = [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model];
        s.begin_step(1);
        assert_eq!(s.choose(1, &avail), (DraftKind::None, 0));
        s.record_shadow(1, 1, 1);
        for _ in 0..20 {
            assert_eq!(s.choose(1, &avail), (DraftKind::None, 0));
        }
        assert_eq!(s.switches(), 0);
        assert_eq!(s.last_switch(1), None);
    }

    #[test]
    fn switches_after_dwell_with_margin() {
        let srcs = [(DraftKind::Ngram, 5, 0.0), (DraftKind::Mtp, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 3, &srcs);
        s.begin_step(1);

        // A request that never changes arm produces 0 switches (the initial
        // pick is not a switch): no n-gram estimate, so MTP from its prior.
        for _ in 0..40 {
            let (k, n) = s.choose(9, &avail);
            assert_eq!(k, DraftKind::Mtp);
            assert_eq!(s.last_switch(9), None);
            s.record(9, k, n, 1);
        }
        assert_eq!(s.switches(), 0);

        // Request 2: the n-gram shadow says a = 0.9 before the first pick.
        s.reqs.insert(2, s.new_req());
        s.record_shadow(2, 10, 9);
        let mut first = None;
        let mut switches = Vec::new();
        let mut ngram_steps_before_switch = 0;
        for step in 1..=120 {
            let (kind, _) = s.choose(2, &avail);
            first.get_or_insert(kind);
            if let Some(prev) = s.last_switch(2) {
                switches.push((step, prev, kind));
            }
            if switches.is_empty() && kind == DraftKind::Ngram {
                ngram_steps_before_switch += 1;
            }
            // N-gram a = 0.9 for 30 steps, then 0.05; MTP steady 0.7.
            let (ng_off, ng_acc) = if step <= 30 { (10, 9) } else { (20, 1) };
            match kind {
                DraftKind::Ngram => s.record(2, kind, ng_off, ng_acc),
                DraftKind::Mtp => {
                    s.record(2, kind, 10, 7);
                    s.record_shadow(2, ng_off, ng_acc);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(first, Some(DraftKind::Ngram));
        assert_eq!(switches.len(), 1, "{switches:?}");
        let (at, from, to) = switches[0];
        assert_eq!((from, to), (DraftKind::Ngram, DraftKind::Mtp));
        assert!(at > 31, "switched at {at}, before n-gram degraded");
        assert!(ngram_steps_before_switch >= 8);
        assert_eq!(s.switches(), 1);
        assert_eq!(s.current(2), Some(DraftKind::Mtp));
    }

    #[test]
    fn dwell_blocks_early_switch() {
        // Best arm overtakes after 3 steps; with dwell 8 the switch waits.
        let srcs = [(DraftKind::Mtp, 1, 0.0), (DraftKind::Model, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 1, &srcs);
        s.begin_step(1);
        let mut at = None;
        for step in 1..=20 {
            let (kind, _) = s.choose(1, &avail);
            if step == 1 {
                assert_eq!(kind, DraftKind::Mtp); // 0.7 > 0.6 prior
            }
            if s.last_switch(1).is_some() {
                at = Some(step);
                assert_eq!(kind, DraftKind::Model);
            }
            if step >= 1 {
                s.record(1, DraftKind::Mtp, 10, 3);
                s.record(1, DraftKind::Model, 10, 9);
            }
        }
        assert_eq!(at, Some(9), "first switch must wait for 8 steps on the current arm");
    }

    #[test]
    fn no_switch_on_noise() {
        let srcs = [(DraftKind::Mtp, 1, 0.0), (DraftKind::Model, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 1, &srcs);
        s.begin_step(1);
        for step in 0..200u32 {
            let (kind, _) = s.choose(1, &avail);
            assert_ne!(kind, DraftKind::None);
            assert_eq!(s.last_switch(1), None, "switch at step {step}");
            // Scores alternate within +/-2%: E = 1 + a with a in {0.68, 0.72}.
            let (m, d) = if step % 2 == 0 { (68, 72) } else { (72, 68) };
            s.record(1, DraftKind::Mtp, 100, m);
            s.record(1, DraftKind::Model, 100, d);
            if step >= 20 {
                let r = s.score(&s.reqs[&1], DraftKind::Mtp, None) / s.score(&s.reqs[&1], DraftKind::Model, None);
                assert!((0.98..=1.02).contains(&r), "ratio {r}");
            }
        }
        assert_eq!(s.switches(), 0);
    }

    #[test]
    fn ngram_shadow_updates_without_verify() {
        let srcs = [(DraftKind::Ngram, 5, 0.0), (DraftKind::Mtp, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 3, &srcs);
        s.begin_step(1);
        assert_eq!(s.choose(1, &avail).0, DraftKind::Mtp);
        assert_eq!(s.acceptance(1, DraftKind::Ngram), None);
        assert_eq!(s.shadow_k(1), Some(3));
        s.record_shadow(1, 3, 1);
        let a1 = s.acceptance(1, DraftKind::Ngram).unwrap();
        assert!((a1 - 1.0 / 3.0).abs() < 1e-9);
        s.record_shadow(1, 3, 3);
        let a2 = s.acceptance(1, DraftKind::Ngram).unwrap();
        assert!(a2 > a1);
        // Still on MTP (dwell), and the shadow did not count as an n-gram offer.
        assert_eq!(s.current(1), Some(DraftKind::Mtp));
        // Offering 0 never moves the estimate.
        s.record_shadow(1, 0, 0);
        assert_eq!(s.acceptance(1, DraftKind::Ngram), Some(a2));
    }

    #[test]
    fn probe_unsampled_arm() {
        // Current: n-gram (a = 0.6, k = 3 -> E = 2.176). Model never sampled
        // and cheap: at a = 0.8 it scores 2.952 / 1.1 > 2.176 -> probed.
        let srcs = [(DraftKind::Ngram, 3, 0.0), (DraftKind::Model, 3, 0.1)];
        let avail = kinds(&srcs);
        let mut cfg = SelectorConfig::default();
        cfg.prior_model = 0.2; // the prior alone never wins
        let mut s = selector(cfg.clone(), 3, &srcs);
        s.begin_step(1);
        s.reqs.insert(1, s.new_req());
        s.record_shadow(1, 10, 6);
        let mut probes = Vec::new();
        for step in 1..=140u64 {
            let (kind, k) = s.choose(1, &avail);
            assert_eq!(s.last_switch(1), None);
            match kind {
                DraftKind::Ngram => s.record(1, kind, 10, 6),
                DraftKind::Model => {
                    probes.push(step);
                    // The probe finds a poor model: never switched to.
                    s.record(1, kind, k, 0);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        // One 2-step probe after 64 unsampled steps. The probe found a = 0 and
        // cut the model depth to 1, where even a = 0.8 cannot win (1.8 / 1.1
        // < 2.176), so the next check (step 129) does not probe again.
        assert_eq!(probes, vec![64, 65]);
        assert_eq!(s.depth(1, DraftKind::Model), Some(1));

        // Strong current arm: n-gram a = 0.95 at k = 3 (E = 3.71) beats the
        // model even at a = 0.8, so it is never probed.
        let mut s = selector(cfg, 3, &srcs);
        s.begin_step(1);
        s.reqs.insert(1, s.new_req());
        s.record_shadow(1, 20, 19);
        for _ in 0..200 {
            let (kind, k) = s.choose(1, &avail);
            assert_eq!(kind, DraftKind::Ngram);
            s.record(1, kind, k, k);
        }
    }

    #[test]
    fn depth_adapts_per_request() {
        let srcs = [(DraftKind::Model, 6, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 3, &srcs);
        s.begin_step(2);
        for _ in 0..20 {
            let (_, k1) = s.choose(1, &avail);
            s.record(1, DraftKind::Model, k1, k1); // a -> 1
            let (_, k2) = s.choose(2, &avail);
            s.record(2, DraftKind::Model, k2, 0); // a -> 0
        }
        assert_eq!(s.depth(1, DraftKind::Model), Some(6), "clamped to max_k");
        assert_eq!(s.depth(2, DraftKind::Model), Some(1), "clamped to 1");
        // Mid-range acceptance holds depth.
        let mut s = selector(SelectorConfig::default(), 3, &srcs);
        s.begin_step(1);
        s.choose(3, &avail);
        for _ in 0..30 {
            s.record(3, DraftKind::Model, 10, 6);
        }
        assert_eq!(s.depth(3, DraftKind::Model), Some(3));
    }

    #[test]
    fn fallback_and_cap_priority() {
        let srcs = [(DraftKind::Ngram, 5, 0.0), (DraftKind::Mtp, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 3, &srcs);
        s.begin_step(1);
        s.reqs.insert(1, s.new_req());
        s.record_shadow(1, 10, 10);
        assert_eq!(s.choose(1, &avail).0, DraftKind::Ngram);
        // No n-gram match this step: next best is MTP; current arm unchanged.
        assert_eq!(s.fallback(1, DraftKind::Ngram, &avail), (DraftKind::Mtp, 1));
        assert_eq!(s.current(1), Some(DraftKind::Ngram));
        assert!(s.cap_priority(1).unwrap() > 1.0);
        assert_eq!(s.cap_priority(42), None);
    }

    #[test]
    fn short_offers_lower_the_score() {
        // N-gram at a = 1 but offering 1 token per draft scores like MTP at
        // depth 1 (E = 2), not like depth 5: no switch.
        let srcs = [(DraftKind::Ngram, 5, 0.0), (DraftKind::Mtp, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut cfg = SelectorConfig::default();
        cfg.dwell = 1;
        cfg.prior_mtp = 1.0;
        let mut s = selector(cfg, 5, &srcs);
        s.begin_step(1);
        for _ in 0..30 {
            let (kind, k) = s.choose(1, &avail);
            assert_eq!(kind, DraftKind::Mtp);
            s.record(1, kind, k, k);
            s.record_shadow(1, 1, 1);
        }
        assert_eq!(s.switches(), 0);
        // Once the shadow offers 5 tokens, n-gram wins.
        for _ in 0..30 {
            s.choose(1, &avail);
            s.record_shadow(1, 5, 5);
        }
        assert_eq!(s.current(1), Some(DraftKind::Ngram));
    }

    #[test]
    fn on_remove_drops_state() {
        let srcs = [(DraftKind::Mtp, 1, 0.0)];
        let avail = kinds(&srcs);
        let mut s = selector(SelectorConfig::default(), 1, &srcs);
        for id in 0..100 {
            s.choose(id, &avail);
        }
        assert_eq!(s.tracked(), 100);
        for id in 0..100 {
            s.on_remove(id);
        }
        assert_eq!(s.tracked(), 0);
    }
}
