//! The single host-RAM accountant (HKV-03), shared by the expert arena (Phase 14)
//! and the host KV tier (Phase 16).
//!
//! There is exactly ONE accountant type in crabinfer-core. It was introduced by
//! 14-02 in `expert_offload::budget` and moved here (16-01); `budget` re-exports it,
//! so all Phase 14 code keeps compiling unchanged.
//!
//! # Instances
//! - Each `AppState` gets its own `Arc<HostRamAccountant>` (16-05), built with
//!   [`HostRamAccountant::shared`]. Tests use [`HostRamAccountant::shared_with_probe`]
//!   or [`HostRamAccountant::shared_simulated`] so parallel cargo tests never race on
//!   one floor.
//! - [`HostRamAccountant::global()`] is only the default instance for callers that are
//!   not handed an accountant (Phase 14 code before 16-10 rewires it).
//!
//! # Grant rule
//! A reservation of `bytes` is granted iff
//! - `pending + bytes <= ram_budget(info, floor)` (14-02's rule: live MemAvailable /
//!   cgroup headroom minus the free-RAM floor, minus reservations whose pages are not
//!   resident yet), AND
//! - when a cap (`--host-ram-limit-mib`) is set, `reserved + bytes <= cap`.
//!
//! `commit()` once the pages are faulted in: MemAvailable then reflects them, so they
//! stop counting as pending (no double count). Drop releases the reservation.
//!
//! # Priority between consumers
//! - The expert arena reserves once at startup and never shrinks.
//! - The host KV tier reserves per chunk and is the first to shrink (16-04 pressure
//!   tick calls `shrink_to` while [`HostRamAccountant::under_floor`] is `Some`). A
//!   refused chunk is a skipped demotion, never a failure.
//!
//! `swap::PinnedAccountant` stays a separate gauge of page-locked bytes only. The two
//! are orthogonal: RAM reserved vs RAM pinned.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub use super::expert_offload::budget::{ram_budget, read_host_ram_info, HostRamInfo};
use super::expert_offload::budget::{DEFAULT_HEADROOM, GIB};

/// The one free-RAM floor default (4 GiB), shared with 14-02's `DEFAULT_HEADROOM`.
pub const DEFAULT_HOST_RAM_FLOOR: u64 = DEFAULT_HEADROOM;

const NO_CAP: u64 = u64::MAX;
const NONE_SIM: u64 = u64::MAX;
const N_CONSUMERS: usize = 3;
const REASON_FLOOR: usize = 0;
const REASON_CAP: usize = 1;

fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / GIB as f64)
}

/// Who holds a reservation (metrics label `consumer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostRamConsumer {
    ExpertArena,
    HostKv,
    Other,
}

impl HostRamConsumer {
    pub const ALL: [HostRamConsumer; N_CONSUMERS] =
        [HostRamConsumer::ExpertArena, HostRamConsumer::HostKv, HostRamConsumer::Other];

    /// Metrics label: `"expert_arena" | "host_kv" | "other"`.
    pub fn label(self) -> &'static str {
        match self {
            HostRamConsumer::ExpertArena => "expert_arena",
            HostRamConsumer::HostKv => "host_kv",
            HostRamConsumer::Other => "other",
        }
    }

    /// Map a legacy 14-02 reservation label: `expert-arena`/`expert_arena`,
    /// `host-kv`/`host_kv`, anything else is `Other`.
    pub fn from_label(l: &str) -> Self {
        match l {
            "expert-arena" | "expert_arena" => HostRamConsumer::ExpertArena,
            "host-kv" | "host_kv" => HostRamConsumer::HostKv,
            _ => HostRamConsumer::Other,
        }
    }

    fn idx(self) -> usize {
        match self {
            HostRamConsumer::ExpertArena => 0,
            HostRamConsumer::HostKv => 1,
            HostRamConsumer::Other => 2,
        }
    }
}

/// Why a reservation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RamRefusal {
    /// `pending + requested > budget`, where `budget = ram_budget(info, floor)`.
    Floor { budget: u64, pending: u64, floor: u64, requested: u64 },
    /// `reserved + requested > cap` (`--host-ram-limit-mib`).
    Cap { cap: u64, reserved: u64, requested: u64 },
}

impl RamRefusal {
    /// Metrics label `reason`: `"floor" | "cap"`.
    pub fn reason_label(&self) -> &'static str {
        match self {
            RamRefusal::Floor { .. } => "floor",
            RamRefusal::Cap { .. } => "cap",
        }
    }

    pub fn requested(&self) -> u64 {
        match self {
            RamRefusal::Floor { requested, .. } | RamRefusal::Cap { requested, .. } => *requested,
        }
    }

    /// The reason text after "refused: " (shared by Display and the legacy String error).
    pub fn detail(&self) -> String {
        match self {
            RamRefusal::Floor { budget, pending, floor, .. } => format!(
                "budget {} (available RAM minus free-RAM floor {}), {} already pending",
                gib(*budget),
                gib(*floor),
                gib(*pending),
            ),
            RamRefusal::Cap { cap, reserved, .. } => format!(
                "host RAM limit {} reached ({} already reserved)",
                gib(*cap),
                gib(*reserved),
            ),
        }
    }

    fn reason_idx(&self) -> usize {
        match self {
            RamRefusal::Floor { .. } => REASON_FLOOR,
            RamRefusal::Cap { .. } => REASON_CAP,
        }
    }
}

impl std::fmt::Display for RamRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "host RAM reservation of {} refused: {}", gib(self.requested()), self.detail())
    }
}

impl std::error::Error for RamRefusal {}

/// Injectable RAM probe (tests, per-AppState). Default: [`read_host_ram_info`].
pub type RamProbe = Arc<dyn Fn() -> HostRamInfo + Send + Sync>;

/// Host-RAM reservations with a free-RAM floor and an optional cap. See the module docs.
pub struct HostRamAccountant {
    /// Reserved, not yet resident (MemAvailable does not show them yet).
    pending: AtomicU64,
    /// Reserved and resident (already reflected in MemAvailable).
    committed: AtomicU64,
    /// pending + committed, as one atomic for a strict cap check (commit never moves it).
    total: AtomicU64,
    floor: AtomicU64,
    /// `NO_CAP` = none.
    cap: AtomicU64,
    by_consumer: [AtomicU64; N_CONSUMERS],
    /// `[consumer][floor, cap]`.
    refusals: [[AtomicU64; 2]; N_CONSUMERS],
    probe: Option<RamProbe>,
    /// `shared_simulated`: fixed available bytes (`NONE_SIM` = not simulated).
    simulated: u64,
}

static GLOBAL_HOST_RAM: HostRamAccountant = HostRamAccountant::new();

impl Default for HostRamAccountant {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for HostRamAccountant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never prints the probe.
        f.debug_struct("HostRamAccountant")
            .field("pending", &self.pending.load(Ordering::Relaxed))
            .field("committed", &self.committed.load(Ordering::Relaxed))
            .field("floor", &self.free_floor())
            .field("cap", &self.cap())
            .field("expert_arena", &self.reserved(HostRamConsumer::ExpertArena))
            .field("host_kv", &self.reserved(HostRamConsumer::HostKv))
            .field("other", &self.reserved(HostRamConsumer::Other))
            .finish()
    }
}

fn sat_sub(a: &AtomicU64, n: u64) {
    let mut cur = a.load(Ordering::Acquire);
    while let Err(v) =
        a.compare_exchange_weak(cur, cur.saturating_sub(n), Ordering::AcqRel, Ordering::Acquire)
    {
        cur = v;
    }
}

impl HostRamAccountant {
    /// Probe = `/proc` (via `read_host_ram_info`), floor `DEFAULT_HEADROOM`, no cap.
    /// `const` so it can back a `static`.
    pub const fn new() -> Self {
        Self {
            pending: AtomicU64::new(0),
            committed: AtomicU64::new(0),
            total: AtomicU64::new(0),
            floor: AtomicU64::new(DEFAULT_HEADROOM),
            cap: AtomicU64::new(NO_CAP),
            by_consumer: [const { AtomicU64::new(0) }; N_CONSUMERS],
            refusals: [const { [const { AtomicU64::new(0) }; 2] }; N_CONSUMERS],
            probe: None,
            simulated: NONE_SIM,
        }
    }

    /// Default instance, ONLY for callers that are not handed an accountant.
    pub fn global() -> &'static HostRamAccountant {
        &GLOBAL_HOST_RAM
    }

    /// A per-AppState instance reading `/proc`.
    pub fn shared(floor: u64, cap: Option<u64>) -> Arc<Self> {
        let a = Self::new();
        a.set_free_floor(floor);
        a.set_cap(cap);
        Arc::new(a)
    }

    /// An instance with an injected RAM probe (tests, embedders).
    pub fn shared_with_probe(floor: u64, cap: Option<u64>, probe: RamProbe) -> Arc<Self> {
        let mut a = Self::new();
        a.probe = Some(probe);
        a.set_free_floor(floor);
        a.set_cap(cap);
        Arc::new(a)
    }

    /// Deterministic RAM for HTTP tests: `info().mem_available = available - committed`
    /// bytes of THIS accountant (models resident pages).
    #[doc(hidden)]
    pub fn shared_simulated(floor: u64, cap: Option<u64>, available: u64) -> Arc<Self> {
        let mut a = Self::new();
        a.simulated = available.min(NONE_SIM - 1);
        a.set_free_floor(floor);
        a.set_cap(cap);
        Arc::new(a)
    }

    /// Free-RAM floor that reservations must leave (default 4 GiB).
    pub fn set_free_floor(&self, bytes: u64) {
        self.floor.store(bytes, Ordering::Relaxed);
    }

    pub fn free_floor(&self) -> u64 {
        self.floor.load(Ordering::Relaxed)
    }

    /// Total host-RAM limit for all consumers (None = no cap).
    pub fn set_cap(&self, cap: Option<u64>) {
        self.cap.store(cap.unwrap_or(NO_CAP).min(NO_CAP), Ordering::Relaxed);
    }

    pub fn cap(&self) -> Option<u64> {
        match self.cap.load(Ordering::Relaxed) {
            NO_CAP => None,
            c => Some(c),
        }
    }

    /// All live reservations (pending + committed).
    pub fn reserved_bytes(&self) -> u64 {
        self.pending.load(Ordering::Relaxed) + self.committed.load(Ordering::Relaxed)
    }

    pub fn pending_bytes(&self) -> u64 {
        self.pending.load(Ordering::Relaxed)
    }

    /// Live reservations held by one consumer.
    pub fn reserved(&self, who: HostRamConsumer) -> u64 {
        self.by_consumer[who.idx()].load(Ordering::Relaxed)
    }

    /// Refusals for one consumer; `reason` is `"floor"` or `"cap"` (anything else: 0).
    pub fn refusals(&self, who: HostRamConsumer, reason: &str) -> u64 {
        let r = match reason {
            "floor" => REASON_FLOOR,
            "cap" => REASON_CAP,
            _ => return 0,
        };
        self.refusals[who.idx()][r].load(Ordering::Relaxed)
    }

    /// Bytes a new reservation could take now under the floor rule:
    /// `ram_budget(info, floor) - pending` (the cap is not applied, as in 14-02).
    pub fn reservable(&self, info: &HostRamInfo) -> u64 {
        ram_budget(info, self.free_floor()).saturating_sub(self.pending_bytes())
    }

    /// Fresh RAM facts: the injected probe, the simulation, or `read_host_ram_info()`.
    pub fn info(&self) -> HostRamInfo {
        if self.simulated != NONE_SIM {
            let avail = self.simulated.saturating_sub(self.committed.load(Ordering::Relaxed));
            return HostRamInfo {
                mem_total: self.simulated,
                mem_available: avail,
                ..Default::default()
            };
        }
        match &self.probe {
            Some(p) => p(),
            None => read_host_ram_info(),
        }
    }

    /// `min(MemAvailable, cgroup max - current)` from a fresh [`info`](Self::info).
    pub fn available(&self) -> u64 {
        available_of(&self.info())
    }

    /// `Some(floor - available)` while available RAM is below the floor.
    pub fn under_floor(&self) -> Option<u64> {
        let avail = self.available();
        let floor = self.free_floor();
        (avail < floor).then(|| floor - avail)
    }

    /// Core grant: cap first (strict, one CAS on `total`), then the floor rule (CAS on
    /// `pending`). A floor refusal returns the cap bytes it briefly held; that window can
    /// only cause a spurious (conservative) cap refusal elsewhere, never an over-grant.
    fn grant(&self, who: HostRamConsumer, bytes: u64, info: &HostRamInfo) -> Result<(), RamRefusal> {
        let refuse = |r: RamRefusal| {
            self.refusals[who.idx()][r.reason_idx()].fetch_add(1, Ordering::Relaxed);
            Err(r)
        };
        // Cap.
        let cap = self.cap.load(Ordering::Relaxed);
        let mut tot = self.total.load(Ordering::Acquire);
        loop {
            if !tot.checked_add(bytes).is_some_and(|n| n <= cap) {
                return refuse(RamRefusal::Cap { cap, reserved: tot, requested: bytes });
            }
            match self.total.compare_exchange_weak(tot, tot + bytes, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(v) => tot = v,
            }
        }
        // Floor (14-02 rule).
        let floor = self.free_floor();
        let budget = ram_budget(info, floor);
        let mut cur = self.pending.load(Ordering::Acquire);
        loop {
            if !cur.checked_add(bytes).is_some_and(|n| n <= budget) {
                sat_sub(&self.total, bytes);
                return refuse(RamRefusal::Floor { budget, pending: cur, floor, requested: bytes });
            }
            match self.pending.compare_exchange_weak(cur, cur + bytes, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
        self.by_consumer[who.idx()].fetch_add(bytes, Ordering::AcqRel);
        Ok(())
    }

    /// 14-02 API: reserve on a `'static` accountant against a fresh `info` snapshot.
    /// The label maps to a consumer via [`HostRamConsumer::from_label`].
    pub fn try_reserve(
        &'static self,
        label: &'static str,
        bytes: u64,
        info: &HostRamInfo,
    ) -> Result<HostRamReservation, String> {
        let who = HostRamConsumer::from_label(label);
        match self.grant(who, bytes, info) {
            Ok(()) => Ok(HostRamReservation {
                acct: AcctRef::Static(self),
                who,
                label,
                bytes,
                committed: false,
            }),
            Err(r) => Err(format!(
                "host RAM reservation '{label}' of {} refused: {}",
                gib(bytes),
                r.detail()
            )),
        }
    }

    /// Reserve against a fresh [`info`](Self::info).
    pub fn try_reserve_shared(
        self: &Arc<Self>,
        who: HostRamConsumer,
        bytes: u64,
    ) -> Result<HostRamReservation, RamRefusal> {
        let info = self.info();
        self.try_reserve_with(who, bytes, &info)
    }

    /// Reserve against a caller-provided `info` snapshot.
    pub fn try_reserve_with(
        self: &Arc<Self>,
        who: HostRamConsumer,
        bytes: u64,
        info: &HostRamInfo,
    ) -> Result<HostRamReservation, RamRefusal> {
        self.grant(who, bytes, info)?;
        Ok(HostRamReservation {
            acct: AcctRef::Shared(Arc::clone(self)),
            who,
            label: who.label(),
            bytes,
            committed: false,
        })
    }

    /// Point-in-time values for `/metrics` (reads `info()` once).
    pub fn snapshot(&self) -> HostRamSnapshot {
        let sum = |r: usize| -> u64 {
            self.refusals.iter().map(|c| c[r].load(Ordering::Relaxed)).sum()
        };
        HostRamSnapshot {
            available: self.available(),
            floor: self.free_floor(),
            cap: self.cap(),
            reserved_host_kv: self.reserved(HostRamConsumer::HostKv),
            reserved_expert_arena: self.reserved(HostRamConsumer::ExpertArena),
            reserved_other: self.reserved(HostRamConsumer::Other),
            pending: self.pending_bytes(),
            refusals_floor: sum(REASON_FLOOR),
            refusals_cap: sum(REASON_CAP),
        }
    }
}

fn available_of(i: &HostRamInfo) -> u64 {
    let mut a = i.mem_available;
    if let Some(max) = i.cgroup_max {
        a = a.min(max.saturating_sub(i.cgroup_current.unwrap_or(0)));
    }
    a
}

#[derive(Debug)]
enum AcctRef {
    Static(&'static HostRamAccountant),
    Shared(Arc<HostRamAccountant>),
}

impl AcctRef {
    fn get(&self) -> &HostRamAccountant {
        match self {
            AcctRef::Static(a) => a,
            AcctRef::Shared(a) => a,
        }
    }
}

/// A host-RAM reservation; releases on drop.
#[derive(Debug)]
pub struct HostRamReservation {
    acct: AcctRef,
    who: HostRamConsumer,
    label: &'static str,
    bytes: u64,
    committed: bool,
}

impl HostRamReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn consumer(&self) -> HostRamConsumer {
        self.who
    }

    pub fn is_committed(&self) -> bool {
        self.committed
    }

    /// The reserved memory is now resident (MemAvailable reflects it). Idempotent.
    pub fn commit(&mut self) {
        if !self.committed {
            self.committed = true;
            let a = self.acct.get();
            a.committed.fetch_add(self.bytes, Ordering::AcqRel);
            sat_sub(&a.pending, self.bytes);
        }
    }
}

impl Drop for HostRamReservation {
    fn drop(&mut self) {
        let a = self.acct.get();
        if self.committed {
            sat_sub(&a.committed, self.bytes);
        } else {
            sat_sub(&a.pending, self.bytes);
        }
        sat_sub(&a.total, self.bytes);
        sat_sub(&a.by_consumer[self.who.idx()], self.bytes);
    }
}

/// Values rendered by [`HostRamSnapshot::prometheus_text`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostRamSnapshot {
    pub available: u64,
    pub floor: u64,
    pub cap: Option<u64>,
    pub reserved_host_kv: u64,
    pub reserved_expert_arena: u64,
    pub reserved_other: u64,
    pub pending: u64,
    pub refusals_floor: u64,
    pub refusals_cap: u64,
}

impl HostRamSnapshot {
    /// Prometheus text (HKV-03 series). 16-05 appends it to `/metrics` unchanged.
    pub fn prometheus_text(&self) -> String {
        let mut s = String::with_capacity(1024);
        s.push_str(
            "# HELP crabinfer_host_ram_reserved_bytes Host RAM reserved through the shared accountant, by consumer.\n\
             # TYPE crabinfer_host_ram_reserved_bytes gauge\n",
        );
        for (c, v) in [
            ("host_kv", self.reserved_host_kv),
            ("expert_arena", self.reserved_expert_arena),
            ("other", self.reserved_other),
        ] {
            s.push_str(&format!("crabinfer_host_ram_reserved_bytes{{consumer=\"{c}\"}} {v}\n"));
        }
        s.push_str(&format!(
            "# HELP crabinfer_host_ram_pending_bytes Host RAM reserved but not yet resident.\n\
             # TYPE crabinfer_host_ram_pending_bytes gauge\n\
             crabinfer_host_ram_pending_bytes {}\n\
             # HELP crabinfer_host_ram_floor_bytes Free-RAM floor that host reservations must leave.\n\
             # TYPE crabinfer_host_ram_floor_bytes gauge\n\
             crabinfer_host_ram_floor_bytes {}\n\
             # HELP crabinfer_host_ram_available_bytes Available host RAM (min of MemAvailable and cgroup headroom).\n\
             # TYPE crabinfer_host_ram_available_bytes gauge\n\
             crabinfer_host_ram_available_bytes {}\n",
            self.pending, self.floor, self.available
        ));
        if let Some(cap) = self.cap {
            s.push_str(&format!(
                "# HELP crabinfer_host_ram_limit_bytes Configured host RAM limit for all accountant consumers.\n\
                 # TYPE crabinfer_host_ram_limit_bytes gauge\n\
                 crabinfer_host_ram_limit_bytes {cap}\n"
            ));
        }
        s.push_str(&format!(
            "# HELP crabinfer_host_ram_refusals_total Host RAM reservations refused, by reason.\n\
             # TYPE crabinfer_host_ram_refusals_total counter\n\
             crabinfer_host_ram_refusals_total{{reason=\"floor\"}} {}\n\
             crabinfer_host_ram_refusals_total{{reason=\"cap\"}} {}\n",
            self.refusals_floor, self.refusals_cap
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const MIB: u64 = 1 << 20;

    fn avail(gib_: u64) -> HostRamInfo {
        HostRamInfo { mem_total: 64 * GIB, mem_available: gib_ * GIB, ..Default::default() }
    }

    /// A probe whose MemAvailable can be changed by the test.
    fn probe(start: u64) -> (RamProbe, Arc<Mutex<HostRamInfo>>) {
        let cell = Arc::new(Mutex::new(HostRamInfo {
            mem_total: 64 * GIB,
            mem_available: start,
            ..Default::default()
        }));
        let c = cell.clone();
        (Arc::new(move || c.lock().unwrap().clone()), cell)
    }

    #[test]
    fn host_ram_shared_grant_above_floor() {
        let (p, _) = probe(10 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, None, p);
        let mut r = a.try_reserve_shared(HostRamConsumer::HostKv, 5 * GIB).unwrap();
        assert_eq!(a.reserved(HostRamConsumer::HostKv), 5 * GIB);
        assert_eq!(a.pending_bytes(), 5 * GIB);
        assert_eq!(r.consumer(), HostRamConsumer::HostKv);
        assert_eq!(r.label(), "host_kv");
        r.commit();
        assert_eq!(a.pending_bytes(), 0);
        assert_eq!(a.reserved(HostRamConsumer::HostKv), 5 * GIB);
    }

    #[test]
    fn host_ram_shared_refuse_below_floor() {
        let (p, _) = probe(10 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, None, p);
        let e = a.try_reserve_shared(HostRamConsumer::HostKv, 7 * GIB).unwrap_err();
        assert!(matches!(e, RamRefusal::Floor { .. }), "{e:?}");
        assert_eq!(e.reason_label(), "floor");
        let s = e.to_string();
        assert!(s.contains("free-RAM floor"), "{s}");
        assert!(s.contains("host RAM reservation") && s.contains("refused"), "{s}");
        assert_eq!(a.refusals(HostRamConsumer::HostKv, "floor"), 1);
        assert_eq!(a.refusals(HostRamConsumer::HostKv, "cap"), 0);
        assert_eq!(a.reserved_bytes(), 0);
    }

    #[test]
    fn host_ram_pending_counts_until_committed() {
        let (p, cell) = probe(10 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, None, p);
        let mut r1 = a.try_reserve_shared(HostRamConsumer::HostKv, 4 * GIB).unwrap();
        assert!(a.try_reserve_shared(HostRamConsumer::HostKv, 3 * GIB).is_err());
        r1.commit();
        cell.lock().unwrap().mem_available = 6 * GIB; // pages are now resident
        assert!(a.try_reserve_shared(HostRamConsumer::HostKv, 3 * GIB).is_err());
        let r2 = a.try_reserve_shared(HostRamConsumer::HostKv, 2 * GIB).unwrap();
        assert_eq!(a.reserved(HostRamConsumer::HostKv), 6 * GIB);
        drop((r1, r2));
    }

    #[test]
    fn host_ram_cgroup_min() {
        let p: RamProbe = Arc::new(|| HostRamInfo {
            mem_total: 64 * GIB,
            mem_available: 20 * GIB,
            cgroup_max: Some(8 * GIB),
            cgroup_current: Some(2 * GIB),
            memlock_soft: None,
        });
        let a = HostRamAccountant::shared_with_probe(0, None, p);
        assert_eq!(a.available(), 6 * GIB);
    }

    #[test]
    fn host_ram_cap_enforced() {
        let (p, _) = probe(64 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, Some(GIB), p);
        let _r = a.try_reserve_shared(HostRamConsumer::HostKv, 768 * MIB).unwrap();
        let e = a.try_reserve_shared(HostRamConsumer::HostKv, 512 * MIB).unwrap_err();
        assert!(matches!(e, RamRefusal::Cap { .. }), "{e:?}");
        assert_eq!(e.reason_label(), "cap");
        assert!(e.to_string().contains("host RAM limit"), "{e}");
        assert_eq!(a.refusals(HostRamConsumer::HostKv, "cap"), 1);
        assert_eq!(a.refusals(HostRamConsumer::HostKv, "floor"), 0);
        assert_eq!(a.cap(), Some(GIB));
        a.set_cap(None);
        assert_eq!(a.cap(), None);
        assert!(a.try_reserve_shared(HostRamConsumer::HostKv, 512 * MIB).is_ok());
    }

    #[test]
    fn host_ram_raii_release() {
        let (p, _) = probe(64 * GIB);
        let a = HostRamAccountant::shared_with_probe(0, None, p);
        let base = (a.reserved(HostRamConsumer::HostKv), a.reserved_bytes(), a.pending_bytes());
        let mut c = a.try_reserve_shared(HostRamConsumer::HostKv, 3 * GIB).unwrap();
        c.commit();
        let u = a.try_reserve_shared(HostRamConsumer::HostKv, 2 * GIB).unwrap();
        assert_eq!(a.reserved_bytes(), 5 * GIB);
        assert_eq!(a.pending_bytes(), 2 * GIB);
        drop(c);
        drop(u);
        assert_eq!(
            (a.reserved(HostRamConsumer::HostKv), a.reserved_bytes(), a.pending_bytes()),
            base
        );
    }

    #[test]
    fn host_ram_consumers_independent() {
        let (p, _) = probe(64 * GIB);
        let a = HostRamAccountant::shared_with_probe(0, None, p);
        let _e = a.try_reserve_shared(HostRamConsumer::ExpertArena, 2 * GIB).unwrap();
        let _h = a.try_reserve_shared(HostRamConsumer::HostKv, GIB).unwrap();
        assert_eq!(a.reserved(HostRamConsumer::ExpertArena), 2 * GIB);
        assert_eq!(a.reserved(HostRamConsumer::HostKv), GIB);
        assert_eq!(a.reserved(HostRamConsumer::Other), 0);
        assert_eq!(a.reserved_bytes(), 3 * GIB);
    }

    #[test]
    fn host_ram_global_label_mapping() {
        static A: HostRamAccountant = HostRamAccountant::new();
        let i = avail(64);
        let r1 = A.try_reserve("expert-arena", GIB, &i).unwrap();
        let r2 = A.try_reserve("host-kv", 2 * GIB, &i).unwrap();
        let r3 = A.try_reserve("something", 3 * GIB, &i).unwrap();
        assert_eq!(A.reserved(HostRamConsumer::ExpertArena), GIB);
        assert_eq!(A.reserved(HostRamConsumer::HostKv), 2 * GIB);
        assert_eq!(A.reserved(HostRamConsumer::Other), 3 * GIB);
        assert_eq!(r1.consumer(), HostRamConsumer::ExpertArena);
        assert_eq!(r2.label(), "host-kv");
        drop((r1, r2, r3));
        assert_eq!(A.reserved_bytes(), 0);
        assert_eq!(HostRamConsumer::from_label("expert_arena"), HostRamConsumer::ExpertArena);
        assert_eq!(HostRamConsumer::from_label("host_kv"), HostRamConsumer::HostKv);
    }

    #[test]
    fn host_ram_instances_isolated() {
        let _g = crate::serving::testing::gpu_test_lock(); // offload loads reserve on global() (16-10)
        let before = HostRamAccountant::global().reserved_bytes();
        let (p, _) = probe(64 * GIB);
        let a = HostRamAccountant::shared_with_probe(0, None, p);
        let _r = a.try_reserve_shared(HostRamConsumer::HostKv, 7 * GIB).unwrap();
        assert_eq!(HostRamAccountant::global().reserved_bytes(), before);
        let b = HostRamAccountant::shared(DEFAULT_HOST_RAM_FLOOR, None);
        assert_eq!(b.reserved_bytes(), 0);
    }

    #[test]
    fn host_ram_simulated_ram() {
        let a = HostRamAccountant::shared_simulated(0, None, 8 * GIB);
        assert_eq!(a.available(), 8 * GIB);
        let mut r = a.try_reserve_shared(HostRamConsumer::HostKv, 2 * GIB).unwrap();
        assert_eq!(a.available(), 8 * GIB); // pending: not resident yet
        r.commit();
        assert_eq!(a.available(), 6 * GIB);
        drop(r);
        assert_eq!(a.available(), 8 * GIB);
    }

    #[test]
    fn host_ram_under_floor() {
        let (p, cell) = probe(3 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, None, p);
        assert_eq!(a.under_floor(), Some(GIB));
        cell.lock().unwrap().mem_available = 5 * GIB;
        assert_eq!(a.under_floor(), None);
    }

    #[test]
    fn host_ram_floor_constant() {
        assert_eq!(DEFAULT_HOST_RAM_FLOOR, DEFAULT_HEADROOM);
        assert_eq!(HostRamAccountant::shared(DEFAULT_HOST_RAM_FLOOR, None).free_floor(), 4 * GIB);
        assert_eq!(HostRamAccountant::new().free_floor(), 4 * GIB);
        assert_eq!(HostRamAccountant::new().cap(), None);
    }

    #[test]
    fn host_ram_concurrent_cap() {
        let (p, _) = probe(1 << 50);
        let a = HostRamAccountant::shared_with_probe(0, Some(512 * MIB), p);
        let held: Vec<Vec<HostRamReservation>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..8)
                .map(|_| {
                    let a = a.clone();
                    s.spawn(move || {
                        let mut mine = Vec::new();
                        for _ in 0..100 {
                            if let Ok(r) = a.try_reserve_shared(HostRamConsumer::HostKv, 16 * MIB) {
                                mine.push(r);
                            }
                            assert!(a.reserved_bytes() <= 512 * MIB);
                            assert!(a.reserved(HostRamConsumer::HostKv) <= 512 * MIB);
                        }
                        mine
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let n: usize = held.iter().map(|v| v.len()).sum();
        assert_eq!(n, 32);
        assert_eq!(a.reserved_bytes(), 512 * MIB);
        assert_eq!(a.refusals(HostRamConsumer::HostKv, "cap"), 800 - 32);
        drop(held);
        assert_eq!(a.reserved_bytes(), 0);
    }

    #[test]
    fn host_ram_legacy_error_format() {
        static A: HostRamAccountant = HostRamAccountant::new();
        let i = avail(10); // budget 6 GiB at the default floor
        let e = A.try_reserve("host-kv", 7 * GIB, &i).unwrap_err();
        assert!(e.starts_with("host RAM reservation 'host-kv' of "), "{e}");
        assert!(e.contains("refused: ") && e.contains("free-RAM floor"), "{e}");
        A.set_cap(Some(GIB));
        let e = A.try_reserve("host-kv", 2 * GIB, &i).unwrap_err();
        assert!(e.starts_with("host RAM reservation 'host-kv' of "), "{e}");
        assert!(e.contains("refused: ") && e.contains("host RAM limit"), "{e}");
        assert_eq!(A.refusals(HostRamConsumer::HostKv, "floor"), 1);
        assert_eq!(A.refusals(HostRamConsumer::HostKv, "cap"), 1);
    }

    #[test]
    fn host_ram_debug_hides_probe() {
        let (p, _) = probe(GIB);
        let a = HostRamAccountant::shared_with_probe(0, Some(GIB), p);
        let d = format!("{a:?}");
        assert!(d.contains("HostRamAccountant") && d.contains("floor") && !d.contains("probe"), "{d}");
    }

    #[test]
    fn host_ram_snapshot_values() {
        let (p, _) = probe(10 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, Some(20 * GIB), p);
        let _h = a.try_reserve_shared(HostRamConsumer::HostKv, GIB).unwrap();
        let _e = a.try_reserve_shared(HostRamConsumer::ExpertArena, 2 * GIB).unwrap();
        assert!(a.try_reserve_shared(HostRamConsumer::HostKv, 6 * GIB).is_err());
        let s = a.snapshot();
        assert_eq!(s.reserved_host_kv, GIB);
        assert_eq!(s.reserved_expert_arena, 2 * GIB);
        assert_eq!(s.reserved_other, 0);
        assert_eq!(s.refusals_floor, 1);
        assert_eq!(s.refusals_cap, 0);
        assert_eq!(s.floor, 4 * GIB);
        assert_eq!(s.cap, Some(20 * GIB));
        assert_eq!(s.available, 10 * GIB);
        assert_eq!(s.pending, 3 * GIB);
    }

    #[test]
    fn host_ram_prometheus_text_series() {
        let (p, _) = probe(10 * GIB);
        let a = HostRamAccountant::shared_with_probe(4 * GIB, None, p);
        let _h = a.try_reserve_shared(HostRamConsumer::HostKv, GIB).unwrap();
        let _e = a.try_reserve_shared(HostRamConsumer::ExpertArena, 2 * GIB).unwrap();
        assert!(a.try_reserve_shared(HostRamConsumer::HostKv, 6 * GIB).is_err());
        let t = a.snapshot().prometheus_text();
        for want in [
            "# TYPE crabinfer_host_ram_reserved_bytes gauge",
            "crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"} 1073741824\n",
            "crabinfer_host_ram_reserved_bytes{consumer=\"expert_arena\"} 2147483648\n",
            "crabinfer_host_ram_reserved_bytes{consumer=\"other\"} 0\n",
            "crabinfer_host_ram_floor_bytes 4294967296\n",
            "crabinfer_host_ram_available_bytes 10737418240\n",
            "# TYPE crabinfer_host_ram_refusals_total counter",
            "crabinfer_host_ram_refusals_total{reason=\"floor\"} 1\n",
            "crabinfer_host_ram_refusals_total{reason=\"cap\"} 0\n",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        assert!(!t.contains("crabinfer_host_ram_limit_bytes"), "{t}");
        // Every sample line is `name[{labels}] <integer>`.
        for l in t.lines().filter(|l| !l.starts_with('#')) {
            let v = l.rsplit(' ').next().unwrap();
            assert!(v.parse::<u64>().is_ok(), "{l}");
        }
        a.set_cap(Some(8 * GIB));
        let t = a.snapshot().prometheus_text();
        assert!(t.contains("# TYPE crabinfer_host_ram_limit_bytes gauge"), "{t}");
        assert!(t.contains("crabinfer_host_ram_limit_bytes 8589934592\n"), "{t}");
    }
}
