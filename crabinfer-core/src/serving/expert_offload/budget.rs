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

/// macOS: total RAM from `hw.memsize`, available RAM from Mach VM statistics
/// (free + inactive + speculative + purgeable pages, i.e. what the kernel can
/// hand out without swapping). Returns None if either call fails.
#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc's Mach bindings point at the mach2 crate; they still work.
fn read_macos_meminfo() -> Option<(u64, u64)> {
    unsafe {
        let mut total: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        if libc::sysctlbyname(
            name.as_ptr() as *const libc::c_char,
            &mut total as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        ) != 0
            || total == 0
        {
            return None;
        }
        let mut stats: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        if libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            &mut stats as *mut libc::vm_statistics64 as libc::host_info64_t,
            &mut count,
        ) != libc::KERN_SUCCESS
        {
            return None;
        }
        let page = libc::sysconf(libc::_SC_PAGESIZE);
        let page = if page > 0 { page as u64 } else { 16384 };
        let pages = stats.free_count as u64
            + stats.inactive_count as u64
            + stats.speculative_count as u64
            + stats.purgeable_count as u64;
        Some((total, (pages * page).min(total)))
    }
}

/// Read MemTotal/MemAvailable, the cgroup v2 limits and RLIMIT_MEMLOCK.
/// Linux reads /proc/meminfo; macOS uses sysctl + Mach VM statistics.
/// Elsewhere the memory fields are 0 (unknown), so `plan_arena` refuses.
pub fn read_host_ram_info() -> HostRamInfo {
    let mut info = HostRamInfo { memlock_soft: read_memlock_soft(), ..Default::default() };
    if let Some((t, a)) =
        std::fs::read_to_string("/proc/meminfo").ok().as_deref().and_then(parse_meminfo)
    {
        info.mem_total = t;
        info.mem_available = a;
    }
    #[cfg(target_os = "macos")]
    if info.mem_total == 0 {
        if let Some((t, a)) = read_macos_meminfo() {
            info.mem_total = t;
            info.mem_available = a;
        }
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

/// [`plan_arena`] against an accountant (16-10, HKV-03): its `info()` and its
/// `free_floor()` as headroom, so the arena and the host KV tier honor one floor.
/// On refusal the message also names the floor.
pub fn plan_arena_shared(arena_bytes: u64, acct: &HostRamAccountant, pin_cap: Option<u64>) -> Result<ArenaBudget, String> {
    let floor = acct.free_floor();
    plan_arena(arena_bytes, &acct.info(), pin_cap, floor)
        .map_err(|e| format!("{e} (free-RAM floor {} MiB; see --host-ram-floor-mib)", floor >> 20))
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

// ─── VRAM expert cache: sized last (OFFL-03, 14-07) ──────────────────────

pub const MIB: u64 = 1 << 20;
/// Free VRAM kept after the expert cache is filled (Pitfall 10); `--vram-reserve-mib` adds to it.
pub const DEFAULT_VRAM_FLOOR: u64 = 256 * MIB;
/// Slack for allocator granularity and small late allocations.
pub const MARGIN: u64 = 64 * MIB;

/// Result of [`plan_vram_cache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramCachePlanned {
    /// Slots the budget allows (before the per-layer cap of E).
    pub slots: usize,
    /// Bytes available to the cache before the per-layer cap
    /// (`crabinfer_expert_cache_budget_bytes`).
    pub budget_bytes: u64,
    pub warnings: Vec<String>,
}

/// The final cache plan: slots per MoE layer in fill order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramCachePlan {
    pub cache_bytes: u64,
    pub slots_total: usize,
    /// Experts per MoE layer, hottest first (`len()` = that layer's slots).
    pub per_layer: Vec<Vec<u32>>,
    /// Free-VRAM floor (`DEFAULT_VRAM_FLOOR` + `--vram-reserve-mib`).
    pub floor: u64,
    pub budget_bytes: u64,
    pub warnings: Vec<String>,
}

impl VramCachePlan {
    pub fn slots_per_layer(&self) -> Vec<usize> {
        self.per_layer.iter().map(Vec::len).collect()
    }
}

/// Size the VRAM expert cache from the free VRAM measured AFTER weights, KV
/// and the ring are allocated:
/// `budget = free - floor - reserve - activation_reserve - margin` (saturating),
/// `slots = budget / per_slot`.
///
/// - `free = None` (CPU / unknown device): `auto` gives 0 slots; an explicit
///   `explicit_mib` is taken as is (the host backend has no VRAM to protect).
/// - `explicit_mib = Some(n)` caps the budget at `n` MiB and never exceeds the
///   `auto` budget (clamped, with a warning).
pub fn plan_vram_cache(
    free: Option<u64>,
    floor: u64,
    reserve: u64,
    activation_reserve: u64,
    margin: u64,
    per_slot: u64,
    explicit_mib: Option<u64>,
) -> VramCachePlanned {
    let per_slot = per_slot.max(1);
    let mut warnings = Vec::new();
    let auto = free.map(|f| {
        f.saturating_sub(floor)
            .saturating_sub(reserve)
            .saturating_sub(activation_reserve)
            .saturating_sub(margin)
    });
    let budget_bytes = match (explicit_mib, auto) {
        (Some(n), Some(a)) => {
            let want = n.saturating_mul(MIB);
            if want > a {
                warnings.push(format!(
                    "--expert-cache-mib {n} exceeds the {:.1} MiB left after the VRAM floor; clamped",
                    a as f64 / MIB as f64
                ));
                a
            } else {
                want
            }
        }
        (Some(n), None) => n.saturating_mul(MIB),
        (None, Some(a)) => a,
        (None, None) => {
            warnings.push("expert cache auto sizing needs device memory info (CUDA); 0 slots".to_string());
            0
        }
    };
    if let (Some(f), None) = (free, explicit_mib) {
        if budget_bytes == 0 {
            warnings.push(format!(
                "free VRAM {:.1} MiB is below floor + reserve + activations + margin ({:.1} MiB); expert cache gets 0 slots",
                f as f64 / MIB as f64,
                (floor + reserve + activation_reserve + margin) as f64 / MIB as f64
            ));
        }
    }
    VramCachePlanned { slots: (budget_bytes / per_slot) as usize, budget_bytes, warnings }
}

/// Prefill activation estimate under offload for `t` batched tokens:
/// `t*k*(2*inter + h)*4` (per-token gate/up/down expert intermediates, f32)
/// plus `t*h*16` (residual / norm / attention-out scratch).
pub fn prefill_activation_estimate(t: usize, k: usize, inter: usize, h: usize) -> u64 {
    let (t, k, inter, h) = (t as u64, k as u64, inter as u64, h as u64);
    t * k * (2 * inter + h) * 4 + t * h * 16
}

/// Activation reserve used for cache sizing: the larger of the KV budget's
/// reserve and the prefill estimate (a warning when the estimate wins).
pub fn offload_activation_reserve(budget_reserve: u64, estimate: u64) -> (u64, Option<String>) {
    if estimate > budget_reserve {
        (
            estimate,
            Some(format!(
                "offload prefill activation estimate {:.1} MiB exceeds the KV budget's reserve {:.1} MiB; reserving the estimate",
                estimate as f64 / MIB as f64,
                budget_reserve as f64 / MIB as f64
            )),
        )
    } else {
        (budget_reserve, None)
    }
}

// ─── Shared by the server's cache sizing and the planner (17-07, OPS-06) ──
//
// `crabinfer-server`'s `size_expert_cache` and `planner::offload` call these,
// so the planner's offload rows cannot drift from what the server allocates.

/// Free VRAM the server keeps after the cache fill: [`DEFAULT_VRAM_FLOOR`] +
/// `--vram-reserve-mib`.
pub fn vram_floor(reserve: u64) -> u64 {
    DEFAULT_VRAM_FLOOR + reserve
}

/// Inputs of [`offload_activations`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffloadActivationInputs {
    /// The KV budget's activation reserve (`MemoryBudget.activation_reserve`).
    pub budget_reserve: u64,
    /// Batched tokens per forward under offload (`--max-num-batched-tokens`, clamped).
    pub batched_tokens: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub inter: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_size: usize,
    pub max_model_len: usize,
}

/// The activation reserve the cache sizing keeps free: the MoE prefill
/// estimate or a prefill chunk's SDPA peak at the full context (live at
/// different times, so the larger), against the KV budget's reserve
/// ([`offload_activation_reserve`]). 14-09: 2K-4K prompts OOMed on 6 GB
/// without the SDPA term.
pub fn offload_activations(i: &OffloadActivationInputs) -> (u64, Option<String>) {
    let estimate = prefill_activation_estimate(i.batched_tokens, i.top_k, i.inter, i.hidden);
    let sdpa = crate::serving::models::attention::sdpa_prefill_peak_bytes(i.num_heads, i.num_kv_heads, i.head_size, i.max_model_len)
        as u64;
    offload_activation_reserve(i.budget_reserve, estimate.max(sdpa))
}

/// The cache plan from the free VRAM measured after weights, KV and the ring:
/// [`plan_vram_cache`] with [`DEFAULT_VRAM_FLOOR`] and [`MARGIN`].
pub fn plan_offload_cache(free: Option<u64>, reserve: u64, activations: u64, per_slot: u64, explicit_mib: Option<u64>) -> VramCachePlanned {
    plan_vram_cache(free, DEFAULT_VRAM_FLOOR, reserve, activations, MARGIN, per_slot, explicit_mib)
}

/// VRAM headroom an offload start keeps free after the fill (not resident
/// memory): activations + floor + margin. The cache budget is free VRAM minus
/// exactly this ([`plan_vram_cache`]).
pub fn offload_kept_free(reserve: u64, activations: u64) -> u64 {
    vram_floor(reserve) + activations + MARGIN
}

/// Non-expert weight bytes an offload start keeps committed on the device
/// (the 14-07 VRAM diet, `VramDiet`), from the stored bytes:
/// - the embedding table stays on the host unless the lm_head is tied to it
///   (then the lm_head needs its own device copy of the same size);
/// - on CUDA the raw GPTQ qweights stay counted: `release_raw_gptq` drops
///   them after the Marlin repack, but the bytes go back to the CUDA memory
///   pool, not to the device (the loader's measured "Marlin VRAM delta" is 0
///   on the RTX 3060). Later allocations reuse part of that pool memory, so
///   the process can end up below this figure (an upper bound, never above).
pub fn offload_resident_non_expert(
    non_expert_bytes: u64,
    embed_bytes: u64,
    host_embed: bool,
    tied_embeddings: bool,
    raw_gptq_qweight: u64,
    cuda: bool,
) -> u64 {
    let mut b = non_expert_bytes;
    if host_embed && !tied_embeddings {
        b = b.saturating_sub(embed_bytes);
    }
    if cuda {
        b += raw_gptq_qweight;
    }
    b
}

/// VRAM of the transient prefill ring (CUDA) the store allocates while a cached
/// layer is not fully resident: [`super::ring::ring_parts`] x the slot size.
pub fn offload_ring_bytes(per_slot: u64, num_experts: usize, ring_slots: usize, prefetch: bool) -> u64 {
    let pf = if prefetch { super::prefetch::MAX_PREFETCH_CUDA } else { 0 };
    super::ring::ring_parts(ring_slots, num_experts, pf, true).total_slots() as u64 * per_slot
}

/// Default ranking without a profile: expert ids ascending, round-robin over
/// layers (`(0,0), (1,0), .., (0,1), (1,1), ..`), so slots spread evenly.
pub fn default_ranking(num_layers: usize, num_experts: usize) -> Vec<(usize, u32)> {
    (0..num_experts as u32).flat_map(|e| (0..num_layers).map(move |l| (l, e))).collect()
}

/// Assign `slots` cache slots by the global `(moe_layer, expert)` ranking,
/// at most `caps[l]` per layer (0 for CPU-only layers). Returns the per-layer
/// expert lists in fill order (hottest first). Duplicates and out-of-range
/// layers are skipped.
pub fn assign_slots_by_rank(ranking: &[(usize, u32)], slots: usize, caps: &[usize]) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); caps.len()];
    let mut seen = std::collections::HashSet::new();
    let mut n = 0usize;
    for &(l, e) in ranking {
        if n >= slots {
            break;
        }
        if l >= caps.len() || out[l].len() >= caps[l] || !seen.insert((l, e)) {
            continue;
        }
        out[l].push(e);
        n += 1;
    }
    out
}

/// Slots left after giving back at least `deficit_bytes` (lowest-ranked first:
/// [`assign_slots_by_rank`] with fewer slots drops the tail of the ranking).
pub fn shrink_plan(slots: usize, per_slot: u64, deficit_bytes: u64) -> usize {
    let drop = deficit_bytes.div_ceil(per_slot.max(1)) as usize;
    slots.saturating_sub(drop)
}

/// Upper bound of the page-locked staging an offloaded CUDA layer call grows
/// to (14-06): D2H `8*m + 4*t*h` plus H2D `12*m*(1 + ring batches) + 4*t*h`
/// with `m = t*k`, doubled because the buffers grow by doubling.
pub fn staging_max_bytes(t: usize, k: usize, hidden: usize, num_experts: usize, ring_slots: usize) -> u64 {
    let (t, m, h) = (t.max(1) as u64, (t.max(1) * k.max(1)) as u64, hidden as u64);
    let batch = (ring_slots / 2).max(1) as u64;
    let batches = if ring_slots == 0 { 0 } else { (num_experts as u64).div_ceil(batch) };
    let d2h = 8 * m + 4 * t * h;
    let h2d = 12 * m * (1 + batches) + 4 * t * h;
    2 * (d2h + h2d)
}

/// Inputs of the startup budget table.
#[derive(Debug, Clone, Default)]
pub struct BudgetTable {
    pub total_vram: u64,
    pub max_model_len: usize,
    pub max_batch: usize,
    /// Non-expert weights (measured VRAM delta of the load, ring excluded).
    pub non_expert_weights: u64,
    /// Attention projections (GPTQ, Marlin layout) on the device.
    pub attention: u64,
    /// Embedding table bytes kept on the host (0 = on the device).
    pub embed_host: u64,
    pub lm_head: u64,
    pub kv_blocks: usize,
    pub bytes_per_block: usize,
    pub activations: u64,
    pub ring: u64,
    pub floor: u64,
    pub reserve: u64,
    pub margin: u64,
    pub budget_bytes: u64,
    pub cache_slots: usize,
    pub cache_bytes: u64,
    pub free_after: Option<u64>,
}

/// The startup budget table (one row per item; MiB).
pub fn format_budget_table(b: &BudgetTable) -> String {
    let mib = |x: u64| format!("{:>10.1} MiB", x as f64 / MIB as f64);
    let kv = b.kv_blocks as u64 * b.bytes_per_block as u64;
    let mut out = String::from("expert offload VRAM budget:\n");
    let mut row = |name: &str, val: String, note: String| {
        out.push_str(&format!("  {name:<28} {val}  {note}\n"));
    };
    row("total VRAM", mib(b.total_vram), String::new());
    row("context", format!("{:>14}", b.max_model_len), format!("tokens x max_batch {}", b.max_batch));
    row("non-expert weights", mib(b.non_expert_weights), String::new());
    row("attention (GPTQ, Marlin)", mib(b.attention), "(included above)".into());
    row("lm_head", mib(b.lm_head), "(included above)".into());
    row("embed_tokens (host)", mib(b.embed_host), "host RAM, not VRAM".into());
    row("KV", mib(kv), format!("{} blocks x {} bytes_per_block", b.kv_blocks, b.bytes_per_block));
    row("activations", mib(b.activations), "reserved".into());
    row("ring", mib(b.ring), "prefill transient ring".into());
    row("floor", mib(b.floor), format!("256 MiB + reserve {:.0} MiB", b.reserve as f64 / MIB as f64));
    row("margin", mib(b.margin), String::new());
    row("expert cache budget", mib(b.budget_bytes), String::new());
    row("expert cache", mib(b.cache_bytes), format!("{} slots", b.cache_slots));
    row(
        "free after fill",
        b.free_after.map_or_else(|| format!("{:>14}", "n/a"), mib),
        String::new(),
    );
    out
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

    fn shared_acct(floor: u64, avail: u64) -> std::sync::Arc<HostRamAccountant> {
        let probe: crate::serving::host_ram::RamProbe = std::sync::Arc::new(move || HostRamInfo {
            mem_total: 64 * GIB,
            mem_available: avail,
            ..Default::default()
        });
        HostRamAccountant::shared_with_probe(floor, None, probe)
    }

    #[test]
    fn plan_arena_shared_uses_floor() {
        let a = shared_acct(6 * GIB, 20 * GIB);
        let b = plan_arena_shared(10 * GIB, &a, None).unwrap();
        assert_eq!(b.headroom, 6 * GIB);
        assert_eq!(b.ram_budget, 14 * GIB);
        assert_eq!(b.pin_bytes, 10 * GIB);
        assert_eq!(plan_arena_shared(10 * GIB, &a, Some(GIB)).unwrap().pin_bytes, GIB);
    }

    #[test]
    fn plan_arena_shared_refuses() {
        let a = shared_acct(6 * GIB, 20 * GIB);
        let e = plan_arena_shared(15 * GIB, &a, None).unwrap_err();
        assert!(e.contains("free-RAM floor 6144 MiB"), "{e}");
        assert!(e.contains("exceeds host RAM budget"), "{e}");
        assert_eq!(a.reserved_bytes(), 0, "planning reserves nothing");
    }

    // ─── 14-07: VRAM cache planning ───

    const PER_SLOT_30B: u64 = 2_654_208;

    #[test]
    fn plan_cache_pure() {
        let free = 3 * GIB + GIB / 2;
        let p = plan_vram_cache(Some(free), DEFAULT_VRAM_FLOOR, 0, 0, MARGIN, PER_SLOT_30B, None);
        assert_eq!(p.slots as u64, (free - 320 * MIB) / PER_SLOT_30B);
        assert_eq!(p.budget_bytes, free - 320 * MIB);
        assert!(p.warnings.is_empty());
        // Below floor + margin: 0 slots (and a warning).
        let p = plan_vram_cache(Some(300 * MIB), DEFAULT_VRAM_FLOOR, 0, 0, MARGIN, PER_SLOT_30B, None);
        assert_eq!((p.slots, p.budget_bytes), (0, 0));
        assert!(!p.warnings.is_empty());
        // The reserve flag moves the budget by exactly its bytes.
        let r = plan_vram_cache(Some(free), DEFAULT_VRAM_FLOOR, 100 * MIB, 0, MARGIN, PER_SLOT_30B, None);
        assert_eq!(r.budget_bytes, free - 420 * MIB);
        // CPU / unknown device: auto gives 0.
        let c = plan_vram_cache(None, DEFAULT_VRAM_FLOOR, 0, 0, MARGIN, PER_SLOT_30B, None);
        assert_eq!(c.slots, 0);
    }

    #[test]
    fn plan_cache_activation_reserve() {
        let free = 3 * GIB + GIB / 2;
        let p = plan_vram_cache(Some(free), DEFAULT_VRAM_FLOOR, 0, 300 * MIB, MARGIN, PER_SLOT_30B, None);
        assert_eq!(p.slots as u64, (free - 320 * MIB - 300 * MIB) / PER_SLOT_30B);
    }

    #[test]
    fn prefill_activation_estimate_pure() {
        let e = prefill_activation_estimate(512, 8, 768, 2048);
        assert_eq!(e, 512 * 8 * (2 * 768 + 2048) * 4 + 512 * 2048 * 16);
        let (r, w) = offload_activation_reserve(10 * MIB, e);
        assert_eq!(r, e);
        assert!(w.is_some());
        let (r, w) = offload_activation_reserve(e + 1, e);
        assert_eq!(r, e + 1);
        assert!(w.is_none());
    }

    #[test]
    fn explicit_mib() {
        let p = plan_vram_cache(Some(4 * GIB), DEFAULT_VRAM_FLOOR, 0, 0, MARGIN, 27_648, Some(100));
        assert_eq!(p.slots as u64, 100 * MIB / 27_648);
        assert!(p.warnings.is_empty());
        // Never above auto's available bytes: clamped with a warning.
        let p = plan_vram_cache(Some(400 * MIB), DEFAULT_VRAM_FLOOR, 0, 0, MARGIN, 27_648, Some(100));
        assert_eq!(p.budget_bytes, 80 * MIB);
        assert_eq!(p.slots as u64, 80 * MIB / 27_648);
        assert!(p.warnings.iter().any(|w| w.contains("clamped")));
        // CPU: explicit is taken as is.
        let p = plan_vram_cache(None, DEFAULT_VRAM_FLOOR, 0, 0, MARGIN, 27_648, Some(1));
        assert_eq!(p.slots as u64, MIB / 27_648);
    }

    #[test]
    fn assign_by_rank() {
        let e = 16;
        let ranking = [(1, 3), (0, 5), (1, 7), (0, 9), (1, 1)];
        let a = assign_slots_by_rank(&ranking, 3, &[e, e]);
        assert_eq!(a, vec![vec![5], vec![3, 7]]);
        // CPU-only layer (cap 0) is skipped; the next ranked entries fill in.
        let a = assign_slots_by_rank(&ranking, 3, &[0, e]);
        assert_eq!(a, vec![vec![], vec![3, 7, 1]]);
        // Per-layer cap holds.
        let a = assign_slots_by_rank(&ranking, 5, &[1, 1]);
        assert_eq!(a, vec![vec![5], vec![3]]);
        // Duplicates and out-of-range layers are ignored.
        let a = assign_slots_by_rank(&[(0, 1), (0, 1), (7, 2), (0, 2)], 2, &[e]);
        assert_eq!(a, vec![vec![1, 2]]);
        // Default ranking spreads round-robin.
        let d = default_ranking(2, 3);
        assert_eq!(d, vec![(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]);
        assert_eq!(assign_slots_by_rank(&d, 3, &[3, 3]), vec![vec![0, 1], vec![0]]);
    }

    #[test]
    fn shrink_loop() {
        let ranking = [(1, 3), (0, 5), (1, 7), (0, 9), (1, 1)];
        let caps = [16, 16];
        let per_slot = 1000;
        let full = assign_slots_by_rank(&ranking, 5, &caps);
        // A deficit of 1.5 slots drops the two lowest-ranked.
        let s = shrink_plan(5, per_slot, 1500);
        assert_eq!(s, 3);
        let shrunk = assign_slots_by_rank(&ranking, s, &caps);
        assert_eq!(shrunk, vec![vec![5], vec![3, 7]]);
        for (a, b) in shrunk.iter().zip(&full) {
            assert!(b.starts_with(a), "shrinking keeps the hottest slots");
        }
        assert_eq!(shrink_plan(2, per_slot, 1 << 40), 0);
        assert_eq!(shrink_plan(4, per_slot, 0), 4);
    }

    #[test]
    fn staging_bound() {
        // Qwen3-30B: 2048 tokens, k 8, H 2048, E 128, ring 32.
        let b = staging_max_bytes(2048, 8, 2048, 128, 32);
        assert!(b > 32 * MIB && b < 160 * MIB, "{b}");
        assert!(staging_max_bytes(2048, 8, 2048, 128, 0) < b);
    }

    #[test]
    fn budget_table_log() {
        let t = BudgetTable {
            total_vram: 6 * GIB,
            max_model_len: 8192,
            max_batch: 4,
            non_expert_weights: 900 * MIB,
            attention: 400 * MIB,
            embed_host: 594 * MIB,
            lm_head: 594 * MIB,
            kv_blocks: 2048,
            bytes_per_block: 98_304,
            activations: 300 * MIB,
            ring: 81 * MIB,
            floor: 256 * MIB,
            reserve: 0,
            margin: MARGIN,
            budget_bytes: 3 * GIB,
            cache_slots: 1200,
            cache_bytes: 1200 * PER_SLOT_30B,
            free_after: Some(400 * MIB),
        };
        let s = format_budget_table(&t);
        for row in [
            "context",
            "non-expert weights",
            "attention (GPTQ, Marlin)",
            "KV",
            "2048 blocks x 98304 bytes_per_block",
            "activations",
            "ring",
            "floor",
            "expert cache",
            "1200 slots",
            "free after fill",
        ] {
            assert!(s.contains(row), "missing {row:?} in\n{s}");
        }
    }
}
