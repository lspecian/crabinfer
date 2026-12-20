//! Adaptive expert swaps between engine steps (plan 14-08, OFFL-06; default off).
//!
//! At batch 1 routing has strong temporal locality, so a short-horizon decayed
//! count per (MoE layer, expert) tracks the "current" hot set much better than
//! the long-horizon [`super::profile::ExpertProfile`] (decay 0.999 per step).
//! After every engine step [`super::ExpertStore::end_step`] asks [`plan_swaps`]
//! which non-resident experts should replace which residents, within a layer
//! only, and installs them through the slot cache's event protocol:
//! - `install` makes the copy stream wait on the layer's last-use event, so a
//!   slot is never overwritten while a queued kernel still reads it;
//! - `publish_writes` makes the next forward's serving stream wait on the copies.
//!
//! Policy (mirrored by `scripts/replay_cache_policy.py::plan_swaps`, 14-10):
//! - per layer, candidates (count > 0, not resident) sorted by count descending,
//!   evictable residents (installed at least `min_dwell_steps` decode steps ago;
//!   the initial fill is always evictable) sorted by count ascending; pairs are
//!   taken greedily while `cand > hysteresis * resident`;
//! - all layers' pairs are then ranked globally by gain (`cand - resident`),
//!   ties broken by (layer, admit, evict), and at most `budget` are applied.
//!
//! Only pinned arena experts are admitted on CUDA (a pageable source would
//! block the host on a bounce copy); the host backend copies with memcpy.

/// Where the slot cache lives (decides the swap budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotBackendKind {
    /// Host slot blobs (CPU device): installs are memcpy, no PCIe.
    Host,
    /// VRAM slots: installs are async H2D copies over PCIe.
    Cuda,
}

/// Swap policy knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptPolicy {
    /// Half-life of the short-horizon counts, in decode steps.
    pub half_life_steps: f32,
    /// A candidate must exceed `hysteresis x` the evicted resident's count.
    pub hysteresis: f32,
    /// An expert installed by a swap fewer than this many decode steps ago is
    /// never evicted (prevents thrash).
    pub min_dwell_steps: u32,
    /// Cap on swaps per engine step (the Host budget; caps the CUDA budget).
    pub max_swaps_per_step: usize,
    /// Fraction of the estimated step time the swap copies may use on PCIe.
    pub pcie_frac: f64,
}

impl Default for AdaptPolicy {
    fn default() -> Self {
        Self { half_life_steps: 32.0, hysteresis: 1.25, min_dwell_steps: 8, max_swaps_per_step: 8, pcie_frac: 0.1 }
    }
}

impl AdaptPolicy {
    /// Per-decode-step decay factor `0.5^(1 / half_life)`.
    pub fn decay_factor(&self) -> f32 {
        if self.half_life_steps <= 0.0 {
            return 0.0;
        }
        0.5f32.powf(1.0 / self.half_life_steps)
    }
}

/// Never installed by a swap (the initial fill): always evictable.
pub const NEVER: u64 = u64::MAX;

/// Short-horizon routing counts and swap install times.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptState {
    /// Decayed decode assignments per `[layer][expert]`.
    pub counts: Vec<Vec<f32>>,
    /// Decode step at which a swap installed `[layer][expert]` ([`NEVER`] if not).
    pub installed_at: Vec<Vec<u64>>,
    /// Decode steps seen.
    pub step: u64,
    decay: f32,
}

impl AdaptState {
    pub fn new(num_layers: usize, num_experts: usize, policy: &AdaptPolicy) -> Self {
        Self {
            counts: vec![vec![0.0; num_experts]; num_layers],
            installed_at: vec![vec![NEVER; num_experts]; num_layers],
            step: 0,
            decay: policy.decay_factor(),
        }
    }

    /// Decay every count once (one decode step) and advance the step.
    pub fn decay(&mut self) {
        let f = self.decay;
        for row in &mut self.counts {
            for c in row.iter_mut() {
                *c *= f;
            }
        }
        self.step += 1;
    }

    /// Count one layer call's decode assignments (1.0 each).
    pub fn observe_decode(&mut self, layer: usize, ids: &[u32]) {
        let Some(row) = self.counts.get_mut(layer) else { return };
        for &e in ids {
            if let Some(c) = row.get_mut(e as usize) {
                *c += 1.0;
            }
        }
    }

    /// One offloaded layer call: decays first at MoE layer 0 when the call has
    /// decode rows (once per decode step), then counts the decode rows. Prefill
    /// rows never touch the short-horizon counts (a long prompt would otherwise
    /// flush the decode hot set).
    pub fn observe_layer_call(&mut self, layer: usize, decode_ids: &[u32], _prefill_ids: &[u32]) {
        if decode_ids.is_empty() {
            return;
        }
        if layer == 0 {
            self.decay();
        }
        self.observe_decode(layer, decode_ids);
    }

    /// Record applied swaps (their admitted experts start their dwell now).
    pub fn record_swaps(&mut self, swaps: &[Swap]) {
        for s in swaps {
            if let Some(v) = self.installed_at.get_mut(s.layer).and_then(|r| r.get_mut(s.admit as usize)) {
                *v = self.step;
            }
        }
    }
}

/// One planned swap: `admit` replaces `evict` (None = an empty slot) in `slot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    pub layer: usize,
    pub slot: u32,
    pub evict: Option<u32>,
    pub admit: u32,
}

/// Plan at most `budget` swaps. `residents[l]` is layer `l`'s slot -> expert
/// map (`None` = empty slot; an empty `Vec` = an uncached layer, skipped).
/// `arena_pinned(l, e)` gates candidates (pass `|_, _| true` on the host backend).
pub fn plan_swaps(
    state: &AdaptState,
    residents: &[Vec<Option<u32>>],
    arena_pinned: impl Fn(usize, u32) -> bool,
    policy: &AdaptPolicy,
    budget: usize,
) -> Vec<Swap> {
    if budget == 0 {
        return Vec::new();
    }
    // (gain, layer, admit, evict-or-MAX, slot)
    let mut pairs: Vec<(f32, usize, u32, u32, u32)> = Vec::new();
    for (l, slots) in residents.iter().enumerate() {
        if slots.is_empty() {
            continue;
        }
        let Some(c) = state.counts.get(l) else { continue };
        let inst = &state.installed_at[l];
        let count = |e: u32| c.get(e as usize).copied().unwrap_or(0.0);
        let mut resident = vec![false; c.len()];
        // Evictable slots: (count, expert or MAX for empty, slot).
        let mut res: Vec<(f32, u32, u32)> = Vec::new();
        for (s, r) in slots.iter().enumerate() {
            match r {
                Some(e) => {
                    if let Some(f) = resident.get_mut(*e as usize) {
                        *f = true;
                    }
                    let at = inst.get(*e as usize).copied().unwrap_or(NEVER);
                    let dwelt = at == NEVER || state.step.saturating_sub(at) >= policy.min_dwell_steps as u64;
                    if dwelt {
                        res.push((count(*e), *e, s as u32));
                    }
                }
                None => res.push((0.0, u32::MAX, s as u32)),
            }
        }
        // Empty slots first (count 0, id MAX sorts them after equal-count residents,
        // so put them explicitly first).
        res.sort_by(|a, b| {
            let ea = a.1 == u32::MAX;
            let eb = b.1 == u32::MAX;
            eb.cmp(&ea).then(a.0.total_cmp(&b.0)).then(a.1.cmp(&b.1))
        });
        let mut cand: Vec<(f32, u32)> = (0..c.len() as u32)
            .filter(|&e| c[e as usize] > 0.0 && !resident[e as usize] && arena_pinned(l, e))
            .map(|e| (c[e as usize], e))
            .collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (&(cn, e_new), &(co, e_old, slot)) in cand.iter().zip(&res) {
            if cn > policy.hysteresis * co {
                pairs.push((cn - co, l, e_new, e_old, slot));
            } else {
                break;
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
    pairs
        .into_iter()
        .take(budget)
        .map(|(_, layer, admit, evict, slot)| Swap {
            layer,
            slot,
            evict: (evict != u32::MAX).then_some(evict),
            admit,
        })
        .collect()
}

/// Swaps allowed per step.
/// - Host: `max_swaps_per_step` (memcpy; no PCIe to budget).
/// - CUDA with a measured `h2d_gbps`: `floor(frac * step_ms * h2d / expert_bytes)`
///   capped at `max_swaps_per_step`.
/// - CUDA without a probe (`None` or 0): 0 (the caller warns once).
pub fn swap_budget(
    backend: SlotBackendKind,
    h2d_gbps: Option<f64>,
    expert_bytes: f64,
    step_ms_est: f64,
    frac: f64,
    max_swaps_per_step: usize,
) -> usize {
    match backend {
        SlotBackendKind::Host => max_swaps_per_step,
        SlotBackendKind::Cuda => match h2d_gbps {
            Some(bw) if bw > 0.0 && expert_bytes > 0.0 => {
                let n = (frac * step_ms_est * 1e-3 * bw * 1e9 / expert_bytes).floor();
                (n.max(0.0) as usize).min(max_swaps_per_step)
            }
            _ => 0,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(counts: &[(u32, f32)], e: usize) -> AdaptState {
        let mut s = AdaptState::new(1, e, &AdaptPolicy::default());
        for &(id, c) in counts {
            s.counts[0][id as usize] = c;
        }
        s
    }

    #[test]
    fn plan_swaps_hysteresis() {
        // a=0, b=1 resident; c=2, d=3 candidates.
        let s = state(&[(0, 1.0), (1, 0.2), (2, 0.24), (3, 0.9)], 4);
        let res = vec![vec![Some(0), Some(1)]];
        let sw = plan_swaps(&s, &res, |_, _| true, &AdaptPolicy::default(), 4);
        assert_eq!(sw, vec![Swap { layer: 0, slot: 1, evict: Some(1), admit: 3 }]);
    }

    #[test]
    fn plan_swaps_budget() {
        // Five eligible swaps over two layers; budget 2 takes the largest gains.
        let mut s = AdaptState::new(2, 8, &AdaptPolicy::default());
        // layer 0: residents 0,1,2 at 0.1; candidates 5 (3.0), 6 (2.0), 7 (1.0)
        // layer 1: residents 0,1 at 0.0; candidates 4 (3.0), 5 (2.5)
        for (e, c) in [(0, 0.1), (1, 0.1), (2, 0.1), (5, 3.0), (6, 2.0), (7, 1.0)] {
            s.counts[0][e] = c;
        }
        for (e, c) in [(4, 3.0), (5, 2.5)] {
            s.counts[1][e] = c;
        }
        let res = vec![vec![Some(0), Some(1), Some(2)], vec![Some(0), Some(1)]];
        let all = plan_swaps(&s, &res, |_, _| true, &AdaptPolicy::default(), 99);
        assert_eq!(all.len(), 5, "{all:?}");
        let sw = plan_swaps(&s, &res, |_, _| true, &AdaptPolicy::default(), 2);
        // Gains: L1 4 (3.0), L0 5 (2.9), L1 5 (2.5), L0 6 (1.9), L0 7 (0.9).
        assert_eq!(
            sw,
            vec![
                Swap { layer: 1, slot: 0, evict: Some(0), admit: 4 },
                Swap { layer: 0, slot: 0, evict: Some(0), admit: 5 },
            ]
        );
        // Deterministic tie-break: equal gains go by (layer, admit, evict).
        let mut t = AdaptState::new(2, 4, &AdaptPolicy::default());
        t.counts[0][3] = 1.0;
        t.counts[1][2] = 1.0;
        let res = vec![vec![Some(0)], vec![Some(0)]];
        let sw = plan_swaps(&t, &res, |_, _| true, &AdaptPolicy::default(), 1);
        assert_eq!(sw, vec![Swap { layer: 0, slot: 0, evict: Some(0), admit: 3 }]);
        assert_eq!(plan_swaps(&t, &res, |_, _| true, &AdaptPolicy::default(), 1), sw, "repeatable");
        assert!(plan_swaps(&t, &res, |_, _| true, &AdaptPolicy::default(), 0).is_empty());
    }

    #[test]
    fn plan_swaps_pinned_only() {
        let s = state(&[(0, 0.1), (2, 5.0), (3, 4.0)], 4);
        let res = vec![vec![Some(0)]];
        // Expert 2's arena chunk is pageable: skipped, 3 admitted instead.
        let sw = plan_swaps(&s, &res, |_, e| e != 2, &AdaptPolicy::default(), 4);
        assert_eq!(sw, vec![Swap { layer: 0, slot: 0, evict: Some(0), admit: 3 }]);
        assert!(plan_swaps(&s, &res, |_, _| false, &AdaptPolicy::default(), 4).is_empty());
    }

    #[test]
    fn plan_swaps_min_dwell() {
        let p = AdaptPolicy::default();
        let mut s = state(&[(1, 0.5), (2, 9.0)], 4);
        let res = vec![vec![Some(1)]];
        // Expert 1 was swapped in at step 95; at step 100 it dwelt 5 < 8 steps.
        s.installed_at[0][1] = 95;
        s.step = 100;
        assert!(plan_swaps(&s, &res, |_, _| true, &p, 4).is_empty());
        s.step = 103;
        assert_eq!(plan_swaps(&s, &res, |_, _| true, &p, 4).len(), 1, "8 steps later it is evictable");
        // The initial fill (never swapped in) is evictable right away.
        s.installed_at[0][1] = NEVER;
        s.step = 0;
        assert_eq!(plan_swaps(&s, &res, |_, _| true, &p, 4).len(), 1);
        // record_swaps starts the dwell of the admitted expert.
        let sw = plan_swaps(&s, &res, |_, _| true, &p, 4);
        s.record_swaps(&sw);
        assert_eq!(s.installed_at[0][2], 0);
    }

    #[test]
    fn plan_swaps_empty_slot() {
        let s = state(&[(0, 2.0), (3, 0.5)], 4);
        let res = vec![vec![Some(0), None], vec![]];
        let sw = plan_swaps(&s, &res, |_, _| true, &AdaptPolicy::default(), 4);
        assert_eq!(sw, vec![Swap { layer: 0, slot: 1, evict: None, admit: 3 }]);
    }

    #[test]
    fn decay_short_horizon() {
        let p = AdaptPolicy { half_life_steps: 32.0, ..Default::default() };
        let mut s = AdaptState::new(1, 2, &p);
        s.counts[0][0] = 1.0;
        for _ in 0..32 {
            s.decay();
        }
        assert!((s.counts[0][0] - 0.5).abs() < 1e-6, "{}", s.counts[0][0]);
        assert_eq!(s.step, 32);
    }

    #[test]
    fn budget_from_bw() {
        let eb = 2.654e6;
        assert_eq!(swap_budget(SlotBackendKind::Cuda, Some(5.5), eb, 60.0, 0.1, 100), 12);
        assert_eq!((0.1f64 * 60e-3 * 5.5e9 / 2.654e6).floor() as usize, 12);
        let max = AdaptPolicy::default().max_swaps_per_step;
        assert_eq!(max, 8);
        assert_eq!(swap_budget(SlotBackendKind::Cuda, Some(5.5), eb, 60.0, 0.1, max), 8, "capped at the config max");
    }

    #[test]
    fn budget_backends() {
        assert_eq!(swap_budget(SlotBackendKind::Host, None, 1.0, 0.0, 0.1, 8), 8, "host: memcpy, configured max");
        assert_eq!(swap_budget(SlotBackendKind::Host, Some(0.0), 1.0, 0.0, 0.1, 3), 3);
        assert_eq!(swap_budget(SlotBackendKind::Cuda, None, 2.654e6, 60.0, 0.1, 8), 0, "no probe on CUDA");
        assert_eq!(swap_budget(SlotBackendKind::Cuda, Some(0.0), 2.654e6, 60.0, 0.1, 8), 0);
    }

    #[test]
    fn prefill_no_update() {
        let mut s = AdaptState::new(2, 4, &AdaptPolicy::default());
        s.observe_layer_call(0, &[], &[1, 2, 3, 1]);
        s.observe_layer_call(1, &[], &[0, 0]);
        assert!(s.counts.iter().flatten().all(|&c| c == 0.0));
        assert_eq!(s.step, 0, "prefill does not advance the decode step");
        s.observe_layer_call(0, &[2, 3], &[1, 1]);
        assert_eq!(s.counts[0], vec![0.0, 0.0, 1.0, 1.0]);
        assert_eq!(s.step, 1);
    }
}
