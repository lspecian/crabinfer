//! Dedicated, core-pinned CPU pool for cache-missed experts (Phase 14, plan 14-01).
//!
//! The decode CPU kernel is bandwidth-bound. SMT siblings share a core's load
//! ports and L1/L2, and the host thread that feeds the GPU must not be
//! preempted. So the default is one worker per physical core, excluding the
//! core the constructing (host) thread runs on, each pinned with
//! `sched_setaffinity` (14-RESEARCH Pitfall 12). This is a private rayon pool,
//! never candle's global pool.
//!
//! [`ExpertCpuPool::run_misses`] is deterministic: every output element is
//! produced by exactly one task, and expert outputs are combined on the
//! calling thread in ascending expert-id order, so results are bitwise
//! independent of the thread count.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;

use super::cpu_kernel::{
    expert_down_rows, expert_gate_up_rows, q8_0_row_bytes, quantize_row_q8_0, selected_dot,
    KernelKind, MAX_ROWS,
};
use super::{ExpertShape, HostExpertRef};

/// Output channels per pool task.
pub const ROW_CHUNK: usize = 64;

/// One physical core and its logical CPUs (SMT siblings), ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuCore {
    pub core_id: usize,
    pub package: usize,
    pub cpus: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// Physical cores ordered by their first logical CPU.
    pub cores: Vec<CpuCore>,
    /// Logical CPU count.
    pub logical: usize,
}

impl CpuTopology {
    pub fn physical(&self) -> usize {
        self.cores.len()
    }

    /// One-line summary, e.g. `8 physical cores / 16 logical CPUs; siblings [0,1 2,3 ...]`.
    pub fn summary(&self) -> String {
        let cores: Vec<String> = self
            .cores
            .iter()
            .map(|c| c.cpus.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
            .collect();
        format!(
            "{} physical cores / {} logical CPUs; siblings [{}]",
            self.physical(),
            self.logical,
            cores.join(" ")
        )
    }

    fn core_of(&self, cpu: usize) -> Option<usize> {
        self.cores.iter().position(|c| c.cpus.contains(&cpu))
    }
}

/// Parse a sysfs CPU list (`"0,8"`, `"1-2"`, `"0-1,8-9"`).
pub fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                out.extend(a..=b);
            }
        } else if let Ok(v) = part.parse::<usize>() {
            out.push(v);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Pure topology builder from `(cpu, core_id, package, thread_siblings_list)` rows.
pub fn parse_topology(entries: &[(usize, usize, usize, &str)]) -> CpuTopology {
    let mut by_core: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let present: Vec<usize> = entries.iter().map(|e| e.0).collect();
    for &(cpu, core_id, package, siblings) in entries {
        let cpus = by_core.entry((package, core_id)).or_default();
        cpus.push(cpu);
        // Siblings that are listed but absent from `entries` (offline or outside
        // our affinity mask) are ignored.
        cpus.extend(parse_cpu_list(siblings).into_iter().filter(|c| present.contains(c)));
    }
    let mut cores: Vec<CpuCore> = by_core
        .into_iter()
        .map(|((package, core_id), mut cpus)| {
            cpus.sort_unstable();
            cpus.dedup();
            CpuCore { core_id, package, cpus }
        })
        .collect();
    cores.sort_by_key(|c| c.cpus[0]);
    CpuTopology { cores, logical: entries.len() }
}

#[cfg(target_os = "linux")]
fn allowed_cpus() -> Option<Vec<usize>> {
    // SAFETY: plain libc calls on a zeroed, correctly sized cpu_set_t.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return None;
        }
        Some((0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect())
    }
}

/// Read the CPU topology from `/sys/devices/system/cpu`, restricted to the CPUs
/// in the calling thread's affinity mask. Falls back to
/// `available_parallelism` with one CPU per core.
pub fn read_topology() -> CpuTopology {
    #[cfg(target_os = "linux")]
    {
        let allowed = allowed_cpus();
        let mut rows: Vec<(usize, usize, usize, String)> = Vec::new();
        if let Ok(rd) = std::fs::read_dir("/sys/devices/system/cpu") {
            for ent in rd.flatten() {
                let name = ent.file_name();
                let name = name.to_string_lossy();
                let Some(num) = name.strip_prefix("cpu") else { continue };
                let Ok(cpu) = num.parse::<usize>() else { continue };
                if let Some(a) = &allowed {
                    if !a.contains(&cpu) {
                        continue;
                    }
                }
                let topo = ent.path().join("topology");
                let rd = |f: &str| std::fs::read_to_string(topo.join(f)).ok();
                let (Some(core), Some(pkg), Some(sib)) =
                    (rd("core_id"), rd("physical_package_id"), rd("thread_siblings_list"))
                else {
                    continue;
                };
                let (Ok(core), Ok(pkg)) = (core.trim().parse(), pkg.trim().parse()) else {
                    continue;
                };
                rows.push((cpu, core, pkg, sib.trim().to_string()));
            }
        }
        if !rows.is_empty() {
            rows.sort_by_key(|r| r.0);
            let refs: Vec<(usize, usize, usize, &str)> =
                rows.iter().map(|r| (r.0, r.1, r.2, r.3.as_str())).collect();
            return parse_topology(&refs);
        }
    }
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    CpuTopology {
        cores: (0..n).map(|c| CpuCore { core_id: c, package: 0, cpus: vec![c] }).collect(),
        logical: n,
    }
}

/// The CPU the calling thread currently runs on, if known.
pub fn current_cpu() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: no arguments, returns -1 on error.
        let c = unsafe { libc::sched_getcpu() };
        if c >= 0 {
            return Some(c as usize);
        }
    }
    None
}

/// One CPU (the first sibling) per physical core, excluding the core of
/// `host_cpu`. With `host_cpu = None` the last core is left free instead.
/// Never empty.
pub fn default_worker_cpus(t: &CpuTopology, host_cpu: Option<usize>) -> Vec<usize> {
    if t.cores.is_empty() {
        return vec![0];
    }
    let host_core = host_cpu.and_then(|c| t.core_of(c)).or(Some(t.cores.len() - 1));
    let v: Vec<usize> = t
        .cores
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != host_core)
        .map(|(_, c)| c.cpus[0])
        .collect();
    if v.is_empty() {
        vec![t.cores[0].cpus[0]]
    } else {
        v
    }
}

/// CPU assignment for `threads` workers, in preference order:
/// first siblings of non-host cores, then the other SMT siblings of non-host
/// cores, then the host core's CPUs (host CPU last). Beyond the logical CPU
/// count the list wraps around. Returns a warning when `threads` uses the host
/// core or SMT siblings, or oversubscribes.
pub fn worker_cpus_for(
    t: &CpuTopology,
    host_cpu: Option<usize>,
    threads: usize,
) -> (Vec<usize>, Option<String>) {
    let host_core = host_cpu.and_then(|c| t.core_of(c));
    let mut order: Vec<usize> = Vec::new();
    for (i, c) in t.cores.iter().enumerate() {
        if Some(i) != host_core {
            order.push(c.cpus[0]);
        }
    }
    for (i, c) in t.cores.iter().enumerate() {
        if Some(i) != host_core {
            order.extend(c.cpus.iter().skip(1));
        }
    }
    if let Some(h) = host_core {
        let mut hc: Vec<usize> = t.cores[h].cpus.clone();
        if let Some(hcpu) = host_cpu {
            hc.retain(|&c| c != hcpu);
            hc.push(hcpu);
        }
        order.extend(hc);
    }
    if order.is_empty() {
        order.push(0);
    }
    let non_host = t.cores.len() - usize::from(host_core.is_some());
    let warning = if threads > order.len() {
        Some(format!(
            "expert CPU pool: {threads} threads > {} logical CPUs; workers share CPUs",
            order.len()
        ))
    } else if threads > t.cores.len() {
        Some(format!(
            "expert CPU pool: {threads} threads > {} physical cores; SMT siblings and the host \
             core are used, which usually lowers bandwidth-bound expert throughput",
            t.cores.len()
        ))
    } else if threads > non_host {
        Some(format!(
            "expert CPU pool: {threads} threads includes the host thread's core; GPU feeding \
             may stall (default is {non_host})"
        ))
    } else {
        None
    };
    let cpus = (0..threads).map(|i| order[i % order.len()]).collect();
    (cpus, warning)
}

#[cfg(target_os = "linux")]
fn pin_current_thread(cpu: usize) -> Result<(), String> {
    // SAFETY: plain libc calls on a zeroed, correctly sized cpu_set_t.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread(_cpu: usize) -> Result<(), String> {
    Ok(())
}

/// The affinity mask of the calling thread (Linux), for tests and the probe.
#[cfg(target_os = "linux")]
pub fn current_affinity() -> Vec<usize> {
    allowed_cpus().unwrap_or_default()
}

/// One cache-missed expert and the token rows routed to it.
#[derive(Debug, Clone)]
pub struct MissJob {
    pub expert_id: u32,
    pub blob: HostExpertRef,
    /// `(row in x, routing weight)`.
    pub tokens: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MissStats {
    /// Jobs with at least one token.
    pub experts: usize,
    /// Total (expert, token) evaluations.
    pub token_rows: usize,
    /// Expert weight bytes streamed (blob bytes x row groups of 8).
    pub bytes_read: u64,
    pub elapsed_us: u64,
}

#[derive(Default)]
struct PoolScratch {
    /// x row -> index into `xq` (u32::MAX = unused).
    row_slot: Vec<u32>,
    xq_rows: Vec<u32>,
    xq: Vec<u8>,
    /// Per (job, token) intermediate `[rows x inter]`.
    h: Vec<f32>,
    hq: Vec<u8>,
    /// Per (job, token) unweighted down output `[rows x hidden]`.
    partial: Vec<f32>,
    job_off: Vec<usize>,
    tasks: Vec<(u32, u32, u32)>,
    order: Vec<usize>,
}

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
// SAFETY: only used to hand disjoint sub-slices of one buffer to pool tasks.
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

/// Dedicated, core-pinned rayon pool for CPU expert compute.
pub struct ExpertCpuPool {
    pool: rayon::ThreadPool,
    cpus: Vec<usize>,
    kind: KernelKind,
    warning: Option<String>,
    scratch: Mutex<PoolScratch>,
}

impl std::fmt::Debug for ExpertCpuPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCpuPool")
            .field("cpus", &self.cpus)
            .field("kind", &self.kind)
            .field("warning", &self.warning)
            .finish()
    }
}

impl ExpertCpuPool {
    /// Build the pool. `None` = one worker per physical core minus the host
    /// core (7 on an 8-core host). `Some(n)` may exceed the physical cores;
    /// that logs (and records) a warning.
    pub fn new(threads: Option<usize>) -> Result<Self, String> {
        let topo = read_topology();
        let host = current_cpu();
        let (cpus, warning) = match threads {
            Some(0) => return Err("expert CPU pool: threads must be >= 1".into()),
            Some(n) => worker_cpus_for(&topo, host, n),
            None => (default_worker_cpus(&topo, host), None),
        };
        if let Some(w) = &warning {
            tracing::warn!("{w}");
        }
        let (_, kind) = selected_dot();
        let pin_cpus = cpus.clone();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cpus.len())
            .thread_name(|i| format!("crabinfer-expert-{i}"))
            .start_handler(move |i| {
                if let Some(&cpu) = pin_cpus.get(i) {
                    if let Err(e) = pin_current_thread(cpu) {
                        tracing::warn!(
                            "expert CPU pool: pinning worker {i} to cpu{cpu} failed: {e}"
                        );
                    }
                }
            })
            .build()
            .map_err(|e| format!("expert CPU pool: {e}"))?;
        tracing::info!(
            "expert CPU pool: {} workers on cpus {:?} (host cpu {:?}), kernel {}",
            cpus.len(),
            cpus,
            host,
            kind.as_str()
        );
        Ok(Self { pool, cpus, kind, warning, scratch: Mutex::new(PoolScratch::default()) })
    }

    pub fn threads(&self) -> usize {
        self.cpus.len()
    }

    /// Logical CPU of each worker, by worker index.
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    pub fn kernel_kind(&self) -> KernelKind {
        self.kind
    }

    /// The construction warning (threads beyond physical cores, host core use).
    pub fn warning(&self) -> Option<&str> {
        self.warning.as_deref()
    }

    /// Run `f` inside the pool.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }

    /// Run `f` once on every worker; results by worker index.
    pub fn broadcast<R: Send>(&self, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
        self.pool.broadcast(|ctx| f(ctx.index()))
    }

    /// Compute every miss job: `out[t] += w * expert(x[t])` for each
    /// `(t, w)` of each job.
    ///
    /// x: `[t_rows, hidden]` f32 row-major; out: `[t_rows, hidden]` f32,
    /// ACCUMULATED into (+=). Blocking; call it AFTER enqueueing GPU work so
    /// both run concurrently.
    pub fn run_misses(
        &self,
        shape: &ExpertShape,
        jobs: &[MissJob],
        x: &[f32],
        out: &mut [f32],
    ) -> MissStats {
        let t0 = Instant::now();
        let hidden = shape.hidden;
        let inter = shape.inter;
        assert!(shape.validate().is_ok(), "run_misses: invalid shape {shape:?}");
        assert_eq!(x.len() % hidden, 0, "run_misses: x is not [T, hidden]");
        assert_eq!(out.len(), x.len(), "run_misses: out and x shapes differ");
        let t_rows = x.len() / hidden;
        let eb = shape.expert_bytes();

        let mut stats = MissStats::default();
        for j in jobs {
            if j.tokens.is_empty() {
                continue;
            }
            assert!(j.blob.len >= eb, "run_misses: expert {} blob too small", j.expert_id);
            stats.experts += 1;
            stats.token_rows += j.tokens.len();
            stats.bytes_read += (j.tokens.len().div_ceil(MAX_ROWS) * eb) as u64;
            for &(t, _) in &j.tokens {
                assert!((t as usize) < t_rows, "run_misses: token row {t} >= {t_rows}");
            }
        }
        if stats.token_rows == 0 {
            return MissStats::default();
        }

        let mut guard = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
        let s = &mut *guard;
        let xrow = q8_0_row_bytes(hidden);
        let hrow = q8_0_row_bytes(inter);

        // 1. Quantize each referenced token row of x to Q8_0 once.
        s.row_slot.clear();
        s.row_slot.resize(t_rows, u32::MAX);
        s.xq_rows.clear();
        for j in jobs {
            for &(t, _) in &j.tokens {
                if s.row_slot[t as usize] == u32::MAX {
                    s.row_slot[t as usize] = s.xq_rows.len() as u32;
                    s.xq_rows.push(t);
                }
            }
        }
        let nq = s.xq_rows.len();
        if s.xq.len() < nq * xrow {
            s.xq.resize(nq * xrow, 0);
        }
        {
            let xq_rows = &s.xq_rows;
            let xq = &mut s.xq[..nq * xrow];
            self.pool.install(|| {
                xq.par_chunks_mut(xrow).enumerate().for_each(|(i, dst)| {
                    let t = xq_rows[i] as usize;
                    quantize_row_q8_0(&x[t * hidden..(t + 1) * hidden], dst);
                });
            });
        }

        // Per-job row offsets into h / hq / partial.
        s.job_off.clear();
        let mut rows_total = 0usize;
        for j in jobs {
            s.job_off.push(rows_total);
            rows_total += j.tokens.len();
        }
        if s.h.len() < rows_total * inter {
            s.h.resize(rows_total * inter, 0.0);
        }
        if s.hq.len() < rows_total * hrow {
            s.hq.resize(rows_total * hrow, 0);
        }
        if s.partial.len() < rows_total * hidden {
            s.partial.resize(rows_total * hidden, 0.0);
        }

        // 2. Phase A: gate/up row chunks per (job, group of <= 8 tokens).
        build_tasks(&mut s.tasks, jobs, inter);
        {
            let h_ptr = SyncPtr(s.h.as_mut_ptr());
            let tasks = &s.tasks;
            let job_off = &s.job_off;
            let row_slot = &s.row_slot;
            let xq = &s.xq;
            self.pool.install(|| {
                tasks.par_iter().for_each(|&(ji, g, c)| {
                    let job = &jobs[ji as usize];
                    let (g, c) = (g as usize, c as usize);
                    let toks =
                        &job.tokens[g * MAX_ROWS..((g + 1) * MAX_ROWS).min(job.tokens.len())];
                    let end = (c + ROW_CHUNK).min(inter);
                    let mut xq_refs: [&[u8]; MAX_ROWS] = [&[]; MAX_ROWS];
                    for (r, &(t, _)) in toks.iter().enumerate() {
                        let slot = row_slot[t as usize] as usize;
                        xq_refs[r] = &xq[slot * xrow..(slot + 1) * xrow];
                    }
                    let base = job_off[ji as usize] + g * MAX_ROWS;
                    let hp = h_ptr;
                    // SAFETY: each (job, group, chunk) task writes the disjoint
                    // region rows [base, base + toks) x cols [c, end) of h,
                    // which was sized to rows_total * inter above.
                    let mut h_rows: Vec<&mut [f32]> = (0..toks.len())
                        .map(|r| unsafe {
                            std::slice::from_raw_parts_mut(
                                hp.0.add((base + r) * inter + c),
                                end - c,
                            )
                        })
                        .collect();
                    // SAFETY: blob validity is the caller's contract (HostExpertRef).
                    let blob = unsafe { job.blob.as_slice() };
                    expert_gate_up_rows(shape, blob, &xq_refs[..toks.len()], c..end, &mut h_rows);
                });
            });
        }

        // 3. Quantize the intermediates per (job, token).
        {
            let h = &s.h[..rows_total * inter];
            let hq = &mut s.hq[..rows_total * hrow];
            self.pool.install(|| {
                hq.par_chunks_mut(hrow).zip(h.par_chunks(inter)).for_each(|(dst, src)| {
                    quantize_row_q8_0(src, dst);
                });
            });
        }

        // 4. Phase B: down row chunks per (job, group).
        build_tasks(&mut s.tasks, jobs, hidden);
        {
            let p_ptr = SyncPtr(s.partial.as_mut_ptr());
            let tasks = &s.tasks;
            let job_off = &s.job_off;
            let hq = &s.hq;
            self.pool.install(|| {
                tasks.par_iter().for_each(|&(ji, g, c)| {
                    let job = &jobs[ji as usize];
                    let (g, c) = (g as usize, c as usize);
                    let n = (job.tokens.len() - g * MAX_ROWS).min(MAX_ROWS);
                    let end = (c + ROW_CHUNK).min(hidden);
                    let base = job_off[ji as usize] + g * MAX_ROWS;
                    let mut hq_refs: [&[u8]; MAX_ROWS] = [&[]; MAX_ROWS];
                    for (r, slot) in hq_refs.iter_mut().enumerate().take(n) {
                        *slot = &hq[(base + r) * hrow..(base + r + 1) * hrow];
                    }
                    let pp = p_ptr;
                    // SAFETY: disjoint region rows [base, base + n) x cols [c, end)
                    // of partial, sized to rows_total * hidden above.
                    let mut d_rows: Vec<&mut [f32]> = (0..n)
                        .map(|r| unsafe {
                            std::slice::from_raw_parts_mut(
                                pp.0.add((base + r) * hidden + c),
                                end - c,
                            )
                        })
                        .collect();
                    // SAFETY: blob validity is the caller's contract (HostExpertRef).
                    let blob = unsafe { job.blob.as_slice() };
                    expert_down_rows(shape, blob, &hq_refs[..n], c..end, &mut d_rows);
                });
            });
        }

        // 5. Combine on the calling thread in ascending expert-id order.
        s.order.clear();
        s.order.extend(0..jobs.len());
        s.order.sort_by_key(|&i| (jobs[i].expert_id, i));
        for &ji in &s.order {
            let job = &jobs[ji];
            let base = s.job_off[ji];
            for (r, &(t, w)) in job.tokens.iter().enumerate() {
                let t = t as usize;
                let src = &s.partial[(base + r) * hidden..(base + r + 1) * hidden];
                for (o, &v) in out[t * hidden..(t + 1) * hidden].iter_mut().zip(src) {
                    *o += w * v;
                }
            }
        }

        stats.elapsed_us = t0.elapsed().as_micros() as u64;
        stats
    }
}

fn build_tasks(tasks: &mut Vec<(u32, u32, u32)>, jobs: &[MissJob], n_out: usize) {
    tasks.clear();
    for (ji, j) in jobs.iter().enumerate() {
        let groups = j.tokens.len().div_ceil(MAX_ROWS);
        for g in 0..groups {
            for c in (0..n_out).step_by(ROW_CHUNK) {
                tasks.push((ji as u32, g as u32, c as u32));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::cpu_kernel::test_util::{random_expert, Rng};
    use super::super::cpu_kernel::{expert_forward, ExpertScratch};
    use super::*;

    /// 8 cores / 16 threads, siblings `c,c+8` (Intel-style numbering).
    fn table_comma() -> Vec<(usize, usize, usize, String)> {
        (0..16).map(|cpu| (cpu, cpu % 8, 0, format!("{},{}", cpu % 8, cpu % 8 + 8))).collect()
    }

    /// 8 cores / 16 threads, siblings `2c-2c+1` (this Zen3 host's numbering).
    fn table_range() -> Vec<(usize, usize, usize, String)> {
        (0..16).map(|cpu| (cpu, cpu / 2, 0, format!("{}-{}", cpu & !1, (cpu & !1) + 1))).collect()
    }

    fn topo(t: &[(usize, usize, usize, String)]) -> CpuTopology {
        let refs: Vec<(usize, usize, usize, &str)> =
            t.iter().map(|r| (r.0, r.1, r.2, r.3.as_str())).collect();
        parse_topology(&refs)
    }

    #[test]
    fn topology_parse() {
        let a = topo(&table_comma());
        assert_eq!(a.physical(), 8);
        assert_eq!(a.logical, 16);
        for (i, c) in a.cores.iter().enumerate() {
            assert_eq!(c.cpus, vec![i, i + 8]);
        }
        let b = topo(&table_range());
        assert_eq!(b.physical(), 8);
        let first: Vec<usize> = b.cores.iter().map(|c| c.cpus[0]).collect();
        assert_eq!(first, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(parse_cpu_list("0-1,8-9"), vec![0, 1, 8, 9]);
        assert_eq!(parse_cpu_list("3\n"), vec![3]);
    }

    #[test]
    fn default_workers() {
        let a = topo(&table_comma());
        let w = default_worker_cpus(&a, Some(0));
        assert_eq!(w.len(), 7);
        assert!(!w.contains(&0) && !w.contains(&8));
        assert_eq!(w, vec![1, 2, 3, 4, 5, 6, 7]);
        // Host on an SMT sibling excludes the same core.
        assert_eq!(default_worker_cpus(&a, Some(8)), vec![1, 2, 3, 4, 5, 6, 7]);
        let b = topo(&table_range());
        assert_eq!(default_worker_cpus(&b, Some(5)), vec![0, 2, 6, 8, 10, 12, 14]);
        assert_eq!(default_worker_cpus(&b, None).len(), 7);
    }

    #[test]
    fn threads_over_physical_warns() {
        let a = topo(&table_comma());
        let (cpus, warn) = worker_cpus_for(&a, Some(0), 15);
        assert_eq!(cpus.len(), 15);
        assert!(warn.as_deref().unwrap().contains("physical"), "{warn:?}");
        // First the 7 non-host primaries, then SMT siblings, host core last.
        assert_eq!(&cpus[..7], &[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&cpus[7..14], &[9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(cpus[14], 8);
        let mut uniq = cpus.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 15);
        let (c7, w7) = worker_cpus_for(&a, Some(0), 7);
        assert_eq!(c7, vec![1, 2, 3, 4, 5, 6, 7]);
        assert!(w7.is_none());
        let (_, w8) = worker_cpus_for(&a, Some(0), 8);
        assert!(w8.unwrap().contains("host"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pool_threads_pinned() {
        let pool = ExpertCpuPool::new(Some(3)).unwrap();
        let masks = pool.broadcast(|_| current_affinity());
        assert_eq!(masks.len(), 3);
        for (i, m) in masks.iter().enumerate() {
            assert_eq!(m, &vec![pool.cpus()[i]], "worker {i} mask {m:?}");
        }
        let names = pool.broadcast(|_| std::thread::current().name().map(str::to_string));
        assert_eq!(names[0].as_deref(), Some("crabinfer-expert-0"));
    }

    struct Fixture {
        shape: ExpertShape,
        blobs: Vec<Vec<u8>>,
        x: Vec<f32>,
        t_rows: usize,
    }

    fn fixture() -> Fixture {
        let shape = ExpertShape { hidden: 256, inter: 160 };
        let mut rng = Rng::new(42);
        let blobs = (0..5).map(|_| random_expert(&shape, &mut rng).0).collect();
        let t_rows = 6;
        let x = rng.vec(t_rows * shape.hidden, 1.0);
        Fixture { shape, blobs, x, t_rows }
    }

    fn jobs_for(f: &Fixture) -> Vec<MissJob> {
        // 5 experts with 1-4 tokens each; unsorted ids to exercise ordering.
        let toks: [(u32, &[(u32, f32)]); 5] = [
            (7, &[(0, 0.5), (3, 0.25)]),
            (2, &[(1, 0.3)]),
            (9, &[(0, 0.2), (2, 0.4), (4, 0.1), (5, 0.6)]),
            (4, &[(5, 0.15), (1, 0.35), (3, 0.45)]),
            (1, &[(2, 0.05), (4, 0.9)]),
        ];
        toks.iter()
            .zip(&f.blobs)
            .map(|((id, t), b)| MissJob {
                expert_id: *id,
                blob: HostExpertRef { ptr: b.as_ptr(), len: b.len(), pinned: false },
                tokens: t.to_vec(),
            })
            .collect()
    }

    fn serial_reference(f: &Fixture, jobs: &[MissJob]) -> Vec<f32> {
        let h = f.shape.hidden;
        let mut out = vec![0f32; f.x.len()];
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| jobs[i].expert_id);
        let mut scratch = ExpertScratch::new();
        for ji in order {
            let job = &jobs[ji];
            let blob = unsafe { job.blob.as_slice() };
            for group in job.tokens.chunks(MAX_ROWS) {
                let xq: Vec<Vec<u8>> = group
                    .iter()
                    .map(|&(t, _)| {
                        let mut q = vec![0u8; q8_0_row_bytes(h)];
                        quantize_row_q8_0(&f.x[t as usize * h..(t as usize + 1) * h], &mut q);
                        q
                    })
                    .collect();
                let xq_refs: Vec<&[u8]> = xq.iter().map(|v| v.as_slice()).collect();
                let ws: Vec<f32> = group.iter().map(|g| g.1).collect();
                // Rows of `out` for this group (distinct tokens within a job).
                let mut rows: Vec<Vec<f32>> = group
                    .iter()
                    .map(|&(t, _)| out[t as usize * h..(t as usize + 1) * h].to_vec())
                    .collect();
                {
                    let mut refs: Vec<&mut [f32]> =
                        rows.iter_mut().map(|v| v.as_mut_slice()).collect();
                    expert_forward(&f.shape, blob, &xq_refs, &ws, &mut refs, &mut scratch);
                }
                for (&(t, _), r) in group.iter().zip(rows) {
                    out[t as usize * h..(t as usize + 1) * h].copy_from_slice(&r);
                }
            }
        }
        out
    }

    #[test]
    fn run_misses_matches_serial() {
        let f = fixture();
        let jobs = jobs_for(&f);
        let pool = ExpertCpuPool::new(Some(4)).unwrap();
        let mut out = vec![0f32; f.x.len()];
        let st = pool.run_misses(&f.shape, &jobs, &f.x, &mut out);
        assert_eq!(st.experts, 5);
        assert_eq!(st.token_rows, 12);
        assert_eq!(st.bytes_read, 5 * f.shape.expert_bytes() as u64);
        let refo = serial_reference(&f, &jobs);
        let maxdiff = out.iter().zip(&refo).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert_eq!(maxdiff, 0.0, "pool output differs from serial reference");
        assert!(out.iter().any(|v| *v != 0.0));
        assert_eq!(f.t_rows * f.shape.hidden, out.len());
    }

    #[test]
    fn run_misses_thread_invariant() {
        let f = fixture();
        let jobs = jobs_for(&f);
        let p1 = ExpertCpuPool::new(Some(1)).unwrap();
        let p7 = ExpertCpuPool::new(Some(7)).unwrap();
        let mut a: Vec<f32> = (0..f.x.len()).map(|i| i as f32 * 1e-3).collect();
        let mut b = a.clone();
        p1.run_misses(&f.shape, &jobs, &f.x, &mut a);
        p7.run_misses(&f.shape, &jobs, &f.x, &mut b);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
        // Repeated calls reuse scratch and stay bitwise stable.
        let mut c: Vec<f32> = (0..f.x.len()).map(|i| i as f32 * 1e-3).collect();
        p7.run_misses(&f.shape, &jobs, &f.x, &mut c);
        assert!(b.iter().zip(&c).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn run_misses_many_tokens_per_expert() {
        // > 8 tokens per expert exercises row groups.
        let f = fixture();
        let b = &f.blobs[0];
        let jobs = vec![MissJob {
            expert_id: 3,
            blob: HostExpertRef { ptr: b.as_ptr(), len: b.len(), pinned: false },
            tokens: (0..f.t_rows as u32)
                .chain(0..5)
                .map(|t| (t, 0.1 + t as f32 * 0.01))
                .collect(),
        }];
        let pool = ExpertCpuPool::new(Some(3)).unwrap();
        let mut out = vec![0f32; f.x.len()];
        let st = pool.run_misses(&f.shape, &jobs, &f.x, &mut out);
        assert_eq!(st.token_rows, 11);
        assert_eq!(st.bytes_read, 2 * f.shape.expert_bytes() as u64);
        // Reference: one expert_forward per token, in token order.
        let h = f.shape.hidden;
        let mut refo = vec![0f32; f.x.len()];
        let mut scratch = ExpertScratch::new();
        for &(t, w) in &jobs[0].tokens {
            let t = t as usize;
            let mut q = vec![0u8; q8_0_row_bytes(h)];
            quantize_row_q8_0(&f.x[t * h..(t + 1) * h], &mut q);
            expert_forward(
                &f.shape,
                b,
                &[&q],
                &[w],
                &mut [&mut refo[t * h..(t + 1) * h]],
                &mut scratch,
            );
        }
        assert!(out.iter().zip(&refo).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn run_misses_empty() {
        let f = fixture();
        let pool = ExpertCpuPool::new(Some(2)).unwrap();
        let mut out: Vec<f32> = (0..f.x.len()).map(|i| i as f32).collect();
        let before = out.clone();
        let st = pool.run_misses(&f.shape, &[], &f.x, &mut out);
        assert_eq!(st, MissStats::default());
        assert_eq!(out, before);
        let b = &f.blobs[0];
        let empty_tokens = [MissJob {
            expert_id: 0,
            blob: HostExpertRef { ptr: b.as_ptr(), len: b.len(), pinned: false },
            tokens: vec![],
        }];
        let st = pool.run_misses(&f.shape, &empty_tokens, &f.x, &mut out);
        assert_eq!(st, MissStats::default());
        assert_eq!(out, before);
    }

    #[test]
    fn real_topology_default_pool() {
        let t = read_topology();
        assert!(t.physical() >= 1);
        let pool = ExpertCpuPool::new(None).unwrap();
        assert!(pool.threads() >= 1);
        if t.physical() > 1 {
            assert_eq!(pool.threads(), t.physical() - 1);
        }
        assert!(pool.warning().is_none());
    }
}
