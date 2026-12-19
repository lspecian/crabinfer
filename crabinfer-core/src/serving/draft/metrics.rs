//! Speculative decoding counters (DRAFT-06).
//!
//! One `SpecMetrics` per engine, shared via `Arc` with its `EngineHandle`.
//! `WorkerPool` sums the per-worker snapshots. Arrays are indexed by
//! `DraftKind as usize - 1` (Ngram=0, Mtp=1, Model=2), by `SkipReason as
//! usize`, and switches by target kind (None=0..Model=3). Relaxed atomics:
//! these are monotonic counters read for /metrics only.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::gate::SkipReason;
use super::DraftKind;

const NSRC: usize = 3;
const NKIND: usize = 4;
const NSKIP: usize = 5;

fn src_idx(kind: DraftKind) -> Option<usize> {
    match kind {
        DraftKind::None => None,
        k => Some(k as usize - 1),
    }
}

#[derive(Default)]
pub struct SpecMetrics {
    drafts: [AtomicU64; NSRC],
    offered: [AtomicU64; NSRC],
    accepted: [AtomicU64; NSRC],
    emitted: [AtomicU64; NSRC],
    draft_nanos: [AtomicU64; NSRC],
    switches_to: [AtomicU64; NKIND],
    skipped: [AtomicU64; NSKIP],
    verify_steps: AtomicU64,
    verify_nanos: AtomicU64,
    mtp_enabled: AtomicBool,
}

/// Plain copy of [`SpecMetrics`]. `Add` sums element-wise (OR for the gauge).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecMetricsSnapshot {
    pub drafts: [u64; NSRC],
    pub offered: [u64; NSRC],
    pub accepted: [u64; NSRC],
    pub emitted: [u64; NSRC],
    pub draft_nanos: [u64; NSRC],
    pub switches_to: [u64; NKIND],
    pub skipped: [u64; NSKIP],
    pub verify_steps: u64,
    pub verify_nanos: u64,
    pub mtp_enabled: bool,
}

impl SpecMetricsSnapshot {
    pub fn drafts(&self, k: DraftKind) -> u64 {
        src_idx(k).map_or(0, |i| self.drafts[i])
    }
    pub fn offered(&self, k: DraftKind) -> u64 {
        src_idx(k).map_or(0, |i| self.offered[i])
    }
    pub fn accepted(&self, k: DraftKind) -> u64 {
        src_idx(k).map_or(0, |i| self.accepted[i])
    }
    pub fn emitted(&self, k: DraftKind) -> u64 {
        src_idx(k).map_or(0, |i| self.emitted[i])
    }
    pub fn draft_nanos(&self, k: DraftKind) -> u64 {
        src_idx(k).map_or(0, |i| self.draft_nanos[i])
    }
    pub fn switches_to(&self, k: DraftKind) -> u64 {
        self.switches_to[k as usize]
    }
    pub fn skipped(&self, r: SkipReason) -> u64 {
        self.skipped[r as usize]
    }
}

fn add_arr<const N: usize>(a: [u64; N], b: [u64; N]) -> [u64; N] {
    let mut out = a;
    for i in 0..N {
        out[i] += b[i];
    }
    out
}

impl std::ops::Add for SpecMetricsSnapshot {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            drafts: add_arr(self.drafts, o.drafts),
            offered: add_arr(self.offered, o.offered),
            accepted: add_arr(self.accepted, o.accepted),
            emitted: add_arr(self.emitted, o.emitted),
            draft_nanos: add_arr(self.draft_nanos, o.draft_nanos),
            switches_to: add_arr(self.switches_to, o.switches_to),
            skipped: add_arr(self.skipped, o.skipped),
            verify_steps: self.verify_steps + o.verify_steps,
            verify_nanos: self.verify_nanos + o.verify_nanos,
            mtp_enabled: self.mtp_enabled || o.mtp_enabled,
        }
    }
}

impl std::iter::Sum for SpecMetricsSnapshot {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| a + b)
    }
}

fn snap<const N: usize>(a: &[AtomicU64; N]) -> [u64; N] {
    std::array::from_fn(|i| a[i].load(Ordering::Relaxed))
}

impl SpecMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// One source's share of a verify step: `offered` draft tokens verified,
    /// `accepted` of them kept, `emitted` tokens committed (accepted + final,
    /// after stop truncation), `draft_nanos` spent proposing.
    pub fn record_step(&self, kind: DraftKind, offered: u64, accepted: u64, emitted: u64, draft_nanos: u64) {
        let Some(i) = src_idx(kind) else { return };
        if offered > 0 {
            self.drafts[i].fetch_add(1, Ordering::Relaxed);
        }
        self.offered[i].fetch_add(offered, Ordering::Relaxed);
        self.accepted[i].fetch_add(accepted, Ordering::Relaxed);
        self.emitted[i].fetch_add(emitted, Ordering::Relaxed);
        self.draft_nanos[i].fetch_add(draft_nanos, Ordering::Relaxed);
    }

    /// Time spent drafting that is not attributed to a verify step.
    pub fn record_draft_nanos(&self, kind: DraftKind, nanos: u64) {
        if let Some(i) = src_idx(kind) {
            self.draft_nanos[i].fetch_add(nanos, Ordering::Relaxed);
        }
    }

    pub fn record_verify(&self, nanos: u64) {
        self.verify_steps.fetch_add(1, Ordering::Relaxed);
        self.verify_nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    pub fn record_skip(&self, reason: SkipReason) {
        self.skipped[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_switch(&self, to: DraftKind) {
        self.switches_to[to as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_mtp_enabled(&self, on: bool) {
        self.mtp_enabled.store(on, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> SpecMetricsSnapshot {
        SpecMetricsSnapshot {
            drafts: snap(&self.drafts),
            offered: snap(&self.offered),
            accepted: snap(&self.accepted),
            emitted: snap(&self.emitted),
            draft_nanos: snap(&self.draft_nanos),
            switches_to: snap(&self.switches_to),
            skipped: snap(&self.skipped),
            verify_steps: self.verify_steps.load(Ordering::Relaxed),
            verify_nanos: self.verify_nanos.load(Ordering::Relaxed),
            mtp_enabled: self.mtp_enabled.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_snapshot_and_add() {
        let m = SpecMetrics::new();
        m.record_step(DraftKind::Model, 3, 2, 3, 100);
        m.record_step(DraftKind::Model, 0, 0, 1, 5);
        m.record_step(DraftKind::Ngram, 4, 4, 5, 7);
        m.record_skip(SkipReason::BatchCap);
        m.record_verify(1000);
        m.record_switch(DraftKind::Mtp);
        m.set_mtp_enabled(true);
        let s = m.snapshot();
        assert_eq!(s.drafts(DraftKind::Model), 1);
        assert_eq!(s.offered(DraftKind::Model), 3);
        assert_eq!(s.accepted(DraftKind::Model), 2);
        assert_eq!(s.emitted(DraftKind::Model), 4);
        assert_eq!(s.draft_nanos(DraftKind::Model), 105);
        assert_eq!(s.offered(DraftKind::Ngram), 4);
        assert_eq!(s.offered(DraftKind::Mtp), 0);
        assert_eq!(s.skipped(SkipReason::BatchCap), 1);
        assert_eq!(s.switches_to(DraftKind::Mtp), 1);
        assert_eq!((s.verify_steps, s.verify_nanos), (1, 1000));
        assert!(s.mtp_enabled);

        let m2 = SpecMetrics::new();
        m2.record_step(DraftKind::Model, 2, 1, 2, 10);
        m2.record_verify(50);
        let sum = s + m2.snapshot();
        assert_eq!(sum.offered(DraftKind::Model), 5);
        assert_eq!(sum.accepted(DraftKind::Model), 3);
        assert_eq!(sum.drafts(DraftKind::Model), 2);
        assert_eq!(sum.verify_steps, 2);
        assert_eq!(sum.verify_nanos, 1050);
        assert!(sum.mtp_enabled);
        let total: SpecMetricsSnapshot = vec![s, m2.snapshot()].into_iter().sum();
        assert_eq!(total, sum);
    }
}
