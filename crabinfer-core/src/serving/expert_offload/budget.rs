//! Host RAM budget for the expert arena (OFFL-01) and a small process-wide
//! host-RAM accountant shared with later host tiers (Phase 16 host KV, HKV-03).
//!
//! Budget = `min(MemAvailable - floor, cgroup v2 (memory.max - memory.current) - floor)`.
//! `--expert-pin-gib` only caps how much of the arena is pinned; the rest stays
//! pageable. RLIMIT_MEMLOCK is read and logged only: the NVIDIA 580 driver pins
//! with `pin_user_pages(FOLL_LONGTERM)` and does not check it (Pitfall 3).
//!
//! # Accountant
//! [`HostRamAccountant::global()`] tracks large host allocations that are reserved
//! but whose pages may not be resident yet (so MemAvailable does not show them).
//! - `try_reserve(label, bytes, &info)` succeeds when `bytes + pending <= budget(info)`
//!   and returns a [`HostRamReservation`] that releases on drop.
//! - `reservation.commit()` once the bytes are faulted in: MemAvailable now
//!   reflects them, so they stop counting as pending (no double count).
//! - `set_free_floor(bytes)` sets the free-RAM floor (default 4 GiB) used by
//!   `try_reserve`; `plan_arena` callers should pass `free_floor()` as headroom.

use std::sync::atomic::{AtomicU64, Ordering};

pub const GIB: u64 = 1 << 30;
/// Free-RAM floor kept for the OS and the rest of the process (Strata Linux default).
pub const DEFAULT_HEADROOM: u64 = 4 * GIB;

/// Host memory facts. Bytes throughout.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostRamInfo {
    pub mem_total: u64,
    pub mem_available: u64,
    /// cgroup v2 `memory.max` (None = "max" / no cgroup v2).
    pub cgroup_max: Option<u64>,
    pub cgroup_current: Option<u64>,
    /// RLIMIT_MEMLOCK soft limit (None = unlimited). Logged only.
    pub memlock_soft: Option<u64>,
}

/// Parse `/proc/meminfo` into `(MemTotal, MemAvailable)` bytes.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let field = |key: &str| -> Option<u64> {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(key)?.strip_prefix(':')?;
            let mut it = rest.split_whitespace();
            let v: u64 = it.next()?.parse().ok()?;
            let mult = match it.next() {
                Some("kB") | Some("KB") => 1024,
                None => 1,
                Some(_) => return None,
            };
            Some(v * mult)
        })
    };
    Some((field("MemTotal")?, field("MemAvailable")?))
}

/// The cgroup v2 path from `/proc/self/cgroup` (the `0::PATH` line).
pub fn parse_cgroup_v2_path(text: &str) -> Option<String> {
    text.lines().find_map(|l| l.strip_prefix("0::").map(|p| p.trim().to_string()))
}

/// `memory.max` / `memory.current` value; "max" means unlimited (None).
pub fn parse_cgroup_value(text: &str) -> Option<u64> {
    let t = text.trim();
    if t == "max" {
        return None;
    }
    t.parse().ok()
}

/// RLIMIT_MEMLOCK soft limit in bytes (None = unlimited or unknown).
pub fn read_memlock_soft() -> Option<u64> {
    #[cfg(unix)]
    unsafe {
        let mut r: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r) != 0 || r.rlim_cur == libc::RLIM_INFINITY {
            return None;
        }
        Some(r.rlim_cur as u64)
    }
    #[cfg(not(unix))]
    None
}

/// Read MemTotal/MemAvailable, the cgroup v2 limits and RLIMIT_MEMLOCK.
/// Non-Linux: memory fields are 0 (unknown), so `plan_arena` refuses.
pub fn read_host_ram_info() -> HostRamInfo {
    let mut info = HostRamInfo { memlock_soft: read_memlock_soft(), ..Default::default() };
    if let Some((t, a)) =
        std::fs::read_to_string("/proc/meminfo").ok().as_deref().and_then(parse_meminfo)
    {
        info.mem_total = t;
        info.mem_available = a;
    }
    if let Some(path) =
        std::fs::read_to_string("/proc/self/cgroup").ok().as_deref().and_then(parse_cgroup_v2_path)
    {
        let dir = format!("/sys/fs/cgroup{path}");
        let rd = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).ok();
        info.cgroup_max = rd("memory.max").as_deref().and_then(parse_cgroup_value);
        if info.cgroup_max.is_some() {
            info.cgroup_current = rd("memory.current").as_deref().and_then(parse_cgroup_value);
        }
    }
    info
}

/// Bytes that may still be committed: `min(available - floor, cgroup headroom - floor)`.
pub fn ram_budget(info: &HostRamInfo, floor: u64) -> u64 {
    let mut b = info.mem_available.saturating_sub(floor);
    if let Some(max) = info.cgroup_max {
        let cur = info.cgroup_current.unwrap_or(0);
        b = b.min(max.saturating_sub(cur).saturating_sub(floor));
    }
    b
}

/// The arena plan from [`plan_arena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaBudget {
    pub arena_bytes: u64,
    /// RAM the arena may use (it must fit entirely; there is no SSD tier).
    pub ram_budget: u64,
    /// Bytes to pin: `min(arena, ram_budget, pin_cap)`; the rest stays pageable.
    pub pin_bytes: u64,
    pub headroom: u64,
}

fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / GIB as f64)
}

/// Plan the arena against the host. Err (with both numbers) when the arena does not
/// fit the RAM budget.
pub fn plan_arena(
    arena_bytes: u64,
    info: &HostRamInfo,
    pin_cap: Option<u64>,
    headroom: u64,
) -> Result<ArenaBudget, String> {
    let ram = ram_budget(info, headroom);
    if arena_bytes > ram {
        let cg = match info.cgroup_max {
            Some(m) => format!(
                ", cgroup memory.max {} with {} in use",
                gib(m),
                gib(info.cgroup_current.unwrap_or(0))
            ),
            None => String::new(),
        };
        return Err(format!(
            "expert arena of {} exceeds host RAM budget of {} (MemAvailable {} minus {} headroom{cg}); \
             v1.1 has no SSD expert tier, so every expert must fit in RAM: free memory, lower the \
             headroom, or use a smaller model",
            gib(arena_bytes),
            gib(ram),
            gib(info.mem_available),
            gib(headroom),
        ));
    }
    let mut pin = arena_bytes.min(ram);
    if let Some(cap) = pin_cap {
        pin = pin.min(cap);
    }
    Ok(ArenaBudget { arena_bytes, ram_budget: ram, pin_bytes: pin, headroom })
}

/// One INFO line describing the plan.
pub fn log_budget(b: &ArenaBudget, info: &HostRamInfo) {
    let cg = match info.cgroup_max {
        Some(m) => format!("{} (current {})", gib(m), gib(info.cgroup_current.unwrap_or(0))),
        None => "none".to_string(),
    };
    let memlock = match info.memlock_soft {
        Some(m) => gib(m),
        None => "unlimited".to_string(),
    };
    tracing::info!(
        "expert arena budget: arena {}, RAM budget {}, pin {} (pageable {}); MemTotal {}, MemAvailable {}, \
         headroom {}, cgroup {cg}; RLIMIT_MEMLOCK {memlock} (logged only: NVIDIA 580 driver does not enforce \
         RLIMIT_MEMLOCK for cuMemHostRegister (pin_user_pages FOLL_LONGTERM))",
        gib(b.arena_bytes),
        gib(b.ram_budget),
        gib(b.pin_bytes),
        gib(b.arena_bytes - b.pin_bytes),
        gib(info.mem_total),
        gib(info.mem_available),
        gib(b.headroom),
    );
}

// ─── Host RAM accountant (shared with Phase 16) ──────────────────────────

/// Process-wide host-RAM reservations. See the module docs.
pub struct HostRamAccountant {
    /// Reserved, not yet resident (MemAvailable does not show them yet).
    pending: AtomicU64,
    /// Reserved and resident (already reflected in MemAvailable).
    committed: AtomicU64,
    floor: AtomicU64,
}

static GLOBAL_HOST_RAM: HostRamAccountant = HostRamAccountant::new();

impl Default for HostRamAccountant {
    fn default() -> Self {
        Self::new()
    }
}

impl HostRamAccountant {
    pub const fn new() -> Self {
        Self {
            pending: AtomicU64::new(0),
            committed: AtomicU64::new(0),
            floor: AtomicU64::new(DEFAULT_HEADROOM),
        }
    }

    pub fn global() -> &'static HostRamAccountant {
        &GLOBAL_HOST_RAM
    }

    /// Free-RAM floor that reservations must leave (default 4 GiB).
    pub fn set_free_floor(&self, bytes: u64) {
        self.floor.store(bytes, Ordering::Relaxed);
    }

    pub fn free_floor(&self) -> u64 {
        self.floor.load(Ordering::Relaxed)
    }

    /// All live reservations (pending + committed).
    pub fn reserved_bytes(&self) -> u64 {
        self.pending.load(Ordering::Relaxed) + self.committed.load(Ordering::Relaxed)
    }

    pub fn pending_bytes(&self) -> u64 {
        self.pending.load(Ordering::Relaxed)
    }

    /// Bytes a new reservation could take now: `ram_budget(info, floor) - pending`.
    pub fn reservable(&self, info: &HostRamInfo) -> u64 {
        ram_budget(info, self.free_floor()).saturating_sub(self.pending_bytes())
    }

    /// Reserve `bytes` against a fresh `info` snapshot (`read_host_ram_info()`).
    pub fn try_reserve(
        &'static self,
        label: &'static str,
        bytes: u64,
        info: &HostRamInfo,
    ) -> Result<HostRamReservation, String> {
        let budget = ram_budget(info, self.free_floor());
        let mut cur = self.pending.load(Ordering::Acquire);
        loop {
            let fits = cur.checked_add(bytes).is_some_and(|n| n <= budget);
            if !fits {
                break;
            }
            match self.pending.compare_exchange_weak(
                cur,
                cur + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(HostRamReservation { acct: self, label, bytes, committed: false }),
                Err(v) => cur = v,
            }
        }
        Err(cur).map_err(|p: u64| {
                format!(
                    "host RAM reservation '{label}' of {} refused: budget {} (MemAvailable {} minus floor {}), {} already pending",
                    gib(bytes),
                    gib(budget),
                    gib(info.mem_available),
                    gib(self.free_floor()),
                    gib(p),
                )
            })
    }
}

/// A host-RAM reservation; releases on drop.
#[derive(Debug)]
pub struct HostRamReservation {
    acct: &'static HostRamAccountant,
    label: &'static str,
    bytes: u64,
    committed: bool,
}

impl std::fmt::Debug for HostRamAccountant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostRamAccountant")
            .field("pending", &self.pending.load(Ordering::Relaxed))
            .field("committed", &self.committed.load(Ordering::Relaxed))
            .field("floor", &self.free_floor())
            .finish()
    }
}

impl HostRamReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn is_committed(&self) -> bool {
        self.committed
    }

    /// The reserved memory is now resident (MemAvailable reflects it). Idempotent.
    pub fn commit(&mut self) {
        if !self.committed {
            self.committed = true;
            self.acct.committed.fetch_add(self.bytes, Ordering::AcqRel);
            sat_sub(&self.acct.pending, self.bytes);
        }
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

impl Drop for HostRamReservation {
    fn drop(&mut self) {
        if self.committed {
            sat_sub(&self.acct.committed, self.bytes);
        } else {
            sat_sub(&self.acct.pending, self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str = "MemTotal:       32212254 kB\nMemFree:         5000000 kB\nMemAvailable:   27262976 kB\nBuffers:          123 kB\n";

    fn info(avail_gib: u64) -> HostRamInfo {
        HostRamInfo {
            mem_total: 30 * GIB,
            mem_available: avail_gib * GIB,
            cgroup_max: None,
            cgroup_current: None,
            memlock_soft: Some(4_032_464 * 1024),
        }
    }

    #[test]
    fn parse_meminfo_sample() {
        let (t, a) = parse_meminfo(MEMINFO).unwrap();
        assert_eq!(t, 32_212_254 * 1024);
        assert_eq!(a, 27_262_976 * 1024);
        assert!(parse_meminfo("MemTotal: 1 kB\n").is_none());
    }

    #[test]
    fn parse_cgroup() {
        assert_eq!(
            parse_cgroup_v2_path("0::/user.slice/x.scope\n").as_deref(),
            Some("/user.slice/x.scope")
        );
        assert_eq!(
            parse_cgroup_v2_path("12:memory:/foo\n0::/bar\n").as_deref(),
            Some("/bar")
        );
        assert_eq!(parse_cgroup_v2_path("12:memory:/foo\n"), None);
        assert_eq!(parse_cgroup_value("max\n"), None);
        assert_eq!(parse_cgroup_value("21474836480\n"), Some(20 * GIB));
    }

    #[test]
    fn plan_arena_fits() {
        let arena = (15.19 * GIB as f64) as u64;
        let b = plan_arena(arena, &info(26), None, DEFAULT_HEADROOM).unwrap();
        assert_eq!(b.ram_budget, 22 * GIB);
        assert_eq!(b.pin_bytes, arena);
        log_budget(&b, &info(26));
    }

    #[test]
    fn plan_arena_cap() {
        let arena = (15.19 * GIB as f64) as u64;
        let b = plan_arena(arena, &info(26), Some(4 * GIB), DEFAULT_HEADROOM).unwrap();
        assert_eq!(b.pin_bytes, 4 * GIB);
        assert_eq!(b.arena_bytes - b.pin_bytes, arena - 4 * GIB);
        let z = plan_arena(arena, &info(26), Some(0), DEFAULT_HEADROOM).unwrap();
        assert_eq!(z.pin_bytes, 0);
    }

    #[test]
    fn plan_arena_refuse() {
        let e = plan_arena(30 * GIB, &info(26), None, DEFAULT_HEADROOM).unwrap_err();
        assert!(e.contains("exceeds host RAM budget"), "{e}");
        assert!(e.contains("30.00 GiB") && e.contains("22.00 GiB"), "{e}");
        assert!(e.contains("no SSD"), "{e}");
    }

    #[test]
    fn plan_arena_cgroup() {
        let mut i = info(26);
        i.cgroup_max = Some(20 * GIB);
        i.cgroup_current = Some(2 * GIB);
        let b = plan_arena(10 * GIB, &i, None, DEFAULT_HEADROOM).unwrap();
        assert_eq!(b.ram_budget, 14 * GIB);
        assert!(plan_arena(15 * GIB, &i, None, DEFAULT_HEADROOM).is_err());
    }

    #[test]
    fn real_host_info_reads() {
        let i = read_host_ram_info();
        #[cfg(target_os = "linux")]
        {
            assert!(i.mem_total > 0 && i.mem_available > 0 && i.mem_available <= i.mem_total);
        }
        let _ = i;
    }

    #[test]
    fn accountant_reserve_commit_drop() {
        static A: HostRamAccountant = HostRamAccountant::new();
        let i = info(26); // budget 22 GiB at the default floor
        let mut r1 = A.try_reserve("arena", 15 * GIB, &i).unwrap();
        assert_eq!(A.pending_bytes(), 15 * GIB);
        assert_eq!(A.reservable(&i), 7 * GIB);
        // A second pending reservation that would overcommit is refused.
        let e = A.try_reserve("host-kv", 8 * GIB, &i).unwrap_err();
        assert!(e.contains("host-kv") && e.contains("refused"), "{e}");
        // After commit, MemAvailable (simulated) drops and pending clears.
        r1.commit();
        r1.commit();
        assert_eq!(A.pending_bytes(), 0);
        assert_eq!(A.reserved_bytes(), 15 * GIB);
        let after = info(11);
        let r2 = A.try_reserve("host-kv", 6 * GIB, &after).unwrap();
        assert_eq!(A.reserved_bytes(), 21 * GIB);
        drop(r2);
        drop(r1);
        assert_eq!(A.reserved_bytes(), 0);
    }

    #[test]
    fn accountant_floor() {
        static A: HostRamAccountant = HostRamAccountant::new();
        assert_eq!(A.free_floor(), DEFAULT_HEADROOM);
        A.set_free_floor(10 * GIB);
        assert!(A.try_reserve("x", 17 * GIB, &info(26)).is_err());
        let r = A.try_reserve("x", 16 * GIB, &info(26)).unwrap();
        assert_eq!(r.bytes(), 16 * GIB);
        assert_eq!(r.label(), "x");
    }
}
