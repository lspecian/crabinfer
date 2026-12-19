//! Host RAM budget for the expert arena (OFFL-01).
//!
//! Budget = `min(MemAvailable - floor, cgroup v2 (memory.max - memory.current) - floor)`.
//! `--expert-pin-gib` only caps how much of the arena is pinned; the rest stays
//! pageable. RLIMIT_MEMLOCK is read and logged only: the NVIDIA 580 driver pins
//! with `pin_user_pages(FOLL_LONGTERM)` and does not check it (Pitfall 3).
//!
//! # Accountant
//! The host-RAM accountant ([`HostRamAccountant`], [`HostRamReservation`]) moved to
//! [`crate::serving::host_ram`] (16-01), which is the single accountant shared with the
//! host KV tier (HKV-03). It is re-exported here unchanged; `plan_arena` callers should
//! pass the accountant's `free_floor()` as headroom so both use one floor.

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

// ─── Host RAM accountant ─────────────────────────────────────────────────

/// The single host-RAM accountant lives in `serving::host_ram` (16-01, HKV-03);
/// re-exported here so all Phase 14 call sites and tests compile unchanged.
pub use crate::serving::host_ram::{HostRamAccountant, HostRamReservation};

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
