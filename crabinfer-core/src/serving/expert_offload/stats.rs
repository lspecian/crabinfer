//! Offload step statistics, per-request hit-rate histogram, routing dump and the
//! startup PCIe/CPU micro-probe (plan 14-06, OFFL-02/OFFL-08).
//!
//! - [`StepBuffer`]: per-token (hits, total) of the last forward, filled by the
//!   executor per MoE layer call and drained once per engine step
//!   ([`super::ExpertStore::take_step`]) into an [`OffloadStepStats`].
//! - [`OffloadStepStats::attribute`]: per-sequence sums via `query_start_loc`.
//! - [`OffloadHistogram`]: per-request hit rate, buckets 0.1 .. 1.0 (+Inf).
//! - [`RoutingDump`]: `--dump-routing` JSONL (one record per (step, MoE layer,
//!   phase), the contract of `scripts/replay_cache_policy.py`).
//! - [`compute_tau`] / [`split_prefill`]: prefill streaming decision.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Prefill token threshold: stream an expert H2D (instead of computing it on the
/// CPU) when it has at least `tau` tokens in the chunk.
///
/// `tau = ceil(h2d_us / cpu_us_per_row)` with `h2d_us = expert_bytes / pcie`.
/// A zero (or non-finite) bandwidth or a zero CPU cost gives `usize::MAX`
/// (never stream).
pub fn compute_tau(pcie_gbps: f64, expert_bytes: usize, cpu_us_per_row: f64) -> usize {
    if !(pcie_gbps.is_finite() && pcie_gbps > 0.0) || !(cpu_us_per_row.is_finite() && cpu_us_per_row > 0.0) {
        return usize::MAX;
    }
    let h2d_us = expert_bytes as f64 / (pcie_gbps * 1e3);
    let tau = (h2d_us / cpu_us_per_row).ceil();
    if tau < 1.0 {
        1
    } else if tau >= usize::MAX as f64 {
        usize::MAX
    } else {
        tau as usize
    }
}

/// Prefill split of one layer's non-resident experts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefillSplit {
    /// Streamed H2D into the transient ring and computed on the GPU (ascending id).
    pub ring: Vec<u32>,
    /// Computed on the CPU pool (ascending id).
    pub cpu: Vec<u32>,
}

/// `ring` = non-resident & pinned & `count >= tau`; `cpu` = the other
/// non-resident experts with at least one token. Resident experts are hits and
/// appear in neither list.
pub fn split_prefill(tokens_per_expert: &[u32], resident: &[bool], pinned: &[bool], tau: usize) -> PrefillSplit {
    let mut s = PrefillSplit::default();
    for (e, &n) in tokens_per_expert.iter().enumerate() {
        if n == 0 || resident.get(e).copied().unwrap_or(false) {
            continue;
        }
        if pinned.get(e).copied().unwrap_or(false) && n as usize >= tau {
            s.ring.push(e as u32);
        } else {
            s.cpu.push(e as u32);
        }
    }
    s
}

/// The last forward's per-token offload counts (summed over MoE layers).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OffloadStepStats {
    /// Per flattened token row: assignments served by the GPU (cache or ring) or
    /// the host slot cache, summed over MoE layers.
    pub per_token_hits: Vec<u16>,
    /// Per flattened token row: routed assignments (k x MoE layers).
    pub per_token_total: Vec<u16>,
}

impl OffloadStepStats {
    /// Per-sequence `(hits, total)` for the CSR `query_start_loc` (len seqs + 1).
    /// Rows past the end of the per-token arrays count as 0.
    pub fn attribute(per_token_hits: &[u16], per_token_total: &[u16], query_start_loc: &[usize]) -> Vec<(u64, u64)> {
        query_start_loc
            .windows(2)
            .map(|w| {
                let sum = |v: &[u16]| -> u64 {
                    let a = w[0].min(v.len());
                    let b = w[1].min(v.len());
                    v[a..b].iter().map(|&x| x as u64).sum()
                };
                (sum(per_token_hits), sum(per_token_total))
            })
            .collect()
    }

    pub fn per_seq(&self, query_start_loc: &[usize]) -> Vec<(u64, u64)> {
        Self::attribute(&self.per_token_hits, &self.per_token_total, query_start_loc)
    }

    pub fn hits(&self) -> u64 {
        self.per_token_hits.iter().map(|&x| x as u64).sum()
    }

    pub fn total(&self) -> u64 {
        self.per_token_total.iter().map(|&x| x as u64).sum()
    }
}

/// Executor-side accumulator of one forward (one engine step).
///
/// A forward starts when MoE layer 0 is called after any other layer (all
/// chunks of one layer arrive back to back from `MoeBlock::forward`), so a
/// forward that the engine never drains (warm-up, captured graph) is discarded
/// at the next forward rather than leaking into it.
#[derive(Debug, Default)]
pub struct StepBuffer {
    /// Forward counter (the `step` of `--dump-routing`).
    pub forward: u64,
    last_layer: Option<usize>,
    /// Token rows already recorded per MoE layer in this forward.
    cursor: Vec<usize>,
    hits: Vec<u16>,
    total: Vec<u16>,
}

impl StepBuffer {
    pub fn new(num_moe_layers: usize) -> Self {
        Self { cursor: vec![0; num_moe_layers], ..Default::default() }
    }

    /// Start of a layer call of `t` tokens. Returns the row offset of this call
    /// inside the forward's flattened batch.
    pub fn begin(&mut self, moe_layer: usize, t: usize) -> usize {
        if moe_layer == 0 && self.last_layer != Some(0) {
            if self.last_layer.is_some() {
                self.forward += 1;
            }
            self.cursor.iter_mut().for_each(|c| *c = 0);
            self.hits.clear();
            self.total.clear();
        }
        self.last_layer = Some(moe_layer);
        if self.cursor.len() <= moe_layer {
            self.cursor.resize(moe_layer + 1, 0);
        }
        let off = self.cursor[moe_layer];
        self.cursor[moe_layer] += t;
        off
    }

    /// Add per-token counts of one layer call starting at row `off`.
    pub fn add(&mut self, off: usize, hits: &[u16], total: u16) {
        let end = off + hits.len();
        if self.hits.len() < end {
            self.hits.resize(end, 0);
            self.total.resize(end, 0);
        }
        for (i, &h) in hits.iter().enumerate() {
            self.hits[off + i] = self.hits[off + i].saturating_add(h);
            self.total[off + i] = self.total[off + i].saturating_add(total);
        }
    }

    /// Drain the forward's counts. `None` if no MoE layer ran since the last take.
    pub fn take(&mut self) -> Option<OffloadStepStats> {
        if self.last_layer.is_none() && self.hits.is_empty() {
            return None;
        }
        let out = OffloadStepStats {
            per_token_hits: std::mem::take(&mut self.hits),
            per_token_total: std::mem::take(&mut self.total),
        };
        self.cursor.iter_mut().for_each(|c| *c = 0);
        if self.last_layer.take().is_some() {
            self.forward += 1;
        }
        Some(out)
    }
}

/// Upper bounds of the per-request hit-rate histogram (+Inf is implicit).
pub const HIT_RATE_BUCKETS: [f64; 10] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

/// Per-request expert hit-rate histogram (lock-free; one bucket per observe).
#[derive(Debug, Default)]
pub struct OffloadHistogram {
    /// Non-cumulative counts: `buckets[i]` counts values in `(le[i-1], le[i]]`,
    /// the last entry counts values above 1.0 (never, for a rate).
    buckets: [AtomicU64; HIT_RATE_BUCKETS.len() + 1],
    count: AtomicU64,
    /// Sum in millionths.
    sum_micros: AtomicU64,
}

/// Plain copy of an [`OffloadHistogram`] (cumulative buckets, Prometheus style).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HistogramSnapshot {
    /// `(le, cumulative count)`; the last entry is `(+Inf, count)`.
    pub buckets: Vec<(f64, u64)>,
    pub sum: f64,
    pub count: u64,
}

impl OffloadHistogram {
    pub fn observe(&self, v: f64) {
        let v = if v.is_finite() { v.max(0.0) } else { 0.0 };
        let i = HIT_RATE_BUCKETS.iter().position(|&le| v <= le + 1e-12).unwrap_or(HIT_RATE_BUCKETS.len());
        self.buckets[i].fetch_add(1, Relaxed);
        self.sum_micros.fetch_add((v * 1e6).round() as u64, Relaxed);
        self.count.fetch_add(1, Relaxed);
    }

    pub fn snapshot(&self) -> HistogramSnapshot {
        let mut cum = 0u64;
        let mut buckets = Vec::with_capacity(HIT_RATE_BUCKETS.len() + 1);
        for (i, &le) in HIT_RATE_BUCKETS.iter().enumerate() {
            cum += self.buckets[i].load(Relaxed);
            buckets.push((le, cum));
        }
        cum += self.buckets[HIT_RATE_BUCKETS.len()].load(Relaxed);
        buckets.push((f64::INFINITY, cum));
        HistogramSnapshot { buckets, sum: self.sum_micros.load(Relaxed) as f64 / 1e6, count: self.count.load(Relaxed) }
    }

    /// Sum of several snapshots (worker pools).
    pub fn merge(snaps: &[HistogramSnapshot]) -> HistogramSnapshot {
        let mut out = HistogramSnapshot::default();
        for s in snaps {
            if out.buckets.is_empty() {
                out.buckets = s.buckets.clone();
            } else {
                for (o, b) in out.buckets.iter_mut().zip(&s.buckets) {
                    o.1 += b.1;
                }
            }
            out.sum += s.sum;
            out.count += s.count;
        }
        out
    }
}

/// Per-request (hits, total) accumulators keyed by engine sequence id.
#[derive(Debug, Default)]
pub struct RequestStats {
    acc: std::sync::Mutex<std::collections::HashMap<u64, (u64, u64)>>,
    pub hist: OffloadHistogram,
}

impl RequestStats {
    pub fn add(&self, seq: u64, hits: u64, total: u64) {
        if total == 0 {
            return;
        }
        let mut m = self.acc.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry(seq).or_insert((0, 0));
        e.0 += hits;
        e.1 += total;
    }

    /// Remove the request's accumulator; with `observe`, record its hit rate
    /// (skipped when it routed nothing). Returns the observed rate.
    pub fn finish(&self, seq: u64, observe: bool) -> Option<f64> {
        let v = self.acc.lock().unwrap_or_else(|e| e.into_inner()).remove(&seq)?;
        if !observe || v.1 == 0 {
            return None;
        }
        let r = v.0 as f64 / v.1 as f64;
        self.hist.observe(r);
        Some(r)
    }

    pub fn live(&self) -> usize {
        self.acc.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// `--dump-routing` writer: one JSONL record per (step, MoE layer, phase).
pub struct RoutingDump {
    w: std::sync::Mutex<(std::io::BufWriter<std::fs::File>, u64)>,
    path: std::path::PathBuf,
}

impl std::fmt::Debug for RoutingDump {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RoutingDump").field("path", &self.path).finish()
    }
}

/// Flush the dump every this many lines (and on drop).
pub const DUMP_FLUSH_LINES: u64 = 64;

impl RoutingDump {
    pub fn create(path: &std::path::Path) -> std::io::Result<Self> {
        let f = std::fs::File::create(path)?;
        tracing::info!("expert offload: writing routing trace to {}", path.display());
        Ok(Self { w: std::sync::Mutex::new((std::io::BufWriter::new(f), 0)), path: path.to_path_buf() })
    }

    /// `ids`: `[T*k]` routed expert ids of the rows to write, row-major.
    pub fn write(&self, step: u64, layer: usize, prefill: bool, ids: &[u32], k: usize) {
        if ids.is_empty() || k == 0 {
            return;
        }
        let line = routing_line(step, layer, prefill, ids, k);
        let mut g = self.w.lock().unwrap_or_else(|e| e.into_inner());
        let (w, n) = &mut *g;
        if let Err(e) = w.write_all(line.as_bytes()) {
            tracing::warn!("--dump-routing write failed: {e}");
            return;
        }
        *n += 1;
        if *n % DUMP_FLUSH_LINES == 0 {
            let _ = w.flush();
        }
    }

    pub fn flush(&self) {
        let _ = self.w.lock().unwrap_or_else(|e| e.into_inner()).0.flush();
    }
}

impl Drop for RoutingDump {
    fn drop(&mut self) {
        self.flush();
    }
}

/// One JSONL record (with the trailing newline).
pub fn routing_line(step: u64, layer: usize, prefill: bool, ids: &[u32], k: usize) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(48 + ids.len() * 4);
    let _ = write!(s, "{{\"step\":{step},\"layer\":{layer},\"phase\":\"{}\",\"ids\":[", if prefill { "prefill" } else { "decode" });
    for (r, row) in ids.chunks(k).enumerate() {
        if r > 0 {
            s.push(',');
        }
        s.push('[');
        for (j, e) in row.iter().enumerate() {
            if j > 0 {
                s.push(',');
            }
            let _ = write!(s, "{e}");
        }
        s.push(']');
    }
    s.push_str("]}\n");
    s
}

/// Startup micro-probe results (logged; 14-08 budgets read them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffloadProbe {
    /// Pinned arena -> ring H2D GB/s on the copy stream (0 = not measured).
    pub h2d_gbps: f64,
    /// Microseconds of one expert H2D at `h2d_gbps`.
    pub expert_h2d_us: f64,
    /// CPU cost of one (expert, token) row at m = 1 and m = 8 (per row).
    pub cpu_us_m1: f64,
    pub cpu_us_per_row_m8: f64,
    /// `compute_tau(h2d_gbps, expert_bytes, cpu_us_per_row_m8)`.
    pub tau: usize,
}

impl Default for OffloadProbe {
    fn default() -> Self {
        Self { h2d_gbps: 0.0, expert_h2d_us: 0.0, cpu_us_m1: 0.0, cpu_us_per_row_m8: 0.0, tau: usize::MAX }
    }
}

/// Time one CPU expert forward at `m` tokens (best of `reps`), in microseconds.
pub fn probe_cpu_expert_us(
    pool: &super::cpu_pool::ExpertCpuPool,
    shape: &super::ExpertShape,
    blob: super::HostExpertRef,
    m: usize,
    reps: usize,
) -> f64 {
    let x: Vec<f32> = (0..m * shape.hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    let mut out = vec![0f32; m * shape.hidden];
    let job = super::cpu_pool::MissJob { expert_id: 0, blob, tokens: (0..m as u32).map(|t| (t, 1.0)).collect() };
    let jobs = [job];
    let _ = pool.run_misses(shape, &jobs, &x, &mut out); // warm
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t0 = std::time::Instant::now();
        let _ = pool.run_misses(shape, &jobs, &x, &mut out);
        best = best.min(t0.elapsed().as_secs_f64() * 1e6);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tau_from_probe() {
        assert_eq!(compute_tau(5.5, 2_654_208, 60.0), 9);
        // 14-01: 6.70 GB/s, 396 us/expert, 48 us/row -> 9 (8.25 rounded up).
        assert_eq!(compute_tau(6.70, 2_654_208, 48.0), 9);
        assert_eq!(compute_tau(0.0, 2_654_208, 60.0), usize::MAX, "CPU device: never stream");
        assert_eq!(compute_tau(f64::NAN, 2_654_208, 60.0), usize::MAX);
        assert_eq!(compute_tau(5.5, 2_654_208, 0.0), usize::MAX);
        assert_eq!(compute_tau(1000.0, 10, 60.0), 1, "never below 1");
    }

    #[test]
    fn prefill_split() {
        let counts = [0, 12, 3, 9, 20, 9, 1, 0];
        let resident = [true, true, false, false, false, false, false, false];
        let pinned = [true, true, true, true, false, true, true, true];
        let s = split_prefill(&counts, &resident, &pinned, 9);
        assert_eq!(s.ring, vec![3, 5], "non-resident, pinned, count >= tau");
        assert_eq!(s.cpu, vec![2, 4, 6], "the rest of the non-resident (4 is pageable)");
        let s = split_prefill(&counts, &resident, &pinned, usize::MAX);
        assert!(s.ring.is_empty());
        assert_eq!(s.cpu, vec![2, 3, 4, 5, 6]);
        let s = split_prefill(&counts, &resident, &pinned, 1);
        assert_eq!(s.ring, vec![2, 3, 5, 6]);
        assert_eq!(s.cpu, vec![4]);
    }

    #[test]
    fn attribution_pure() {
        // 2 seqs: rows 0..3 and 3..4.
        let hits = [2, 1, 0, 3];
        let total = [4, 4, 4, 4];
        let v = OffloadStepStats::attribute(&hits, &total, &[0, 3, 4]);
        assert_eq!(v, vec![(3, 12), (3, 4)]);
        let s = OffloadStepStats { per_token_hits: hits.to_vec(), per_token_total: total.to_vec() };
        assert_eq!(s.per_seq(&[0, 3, 4]), v);
        assert_eq!((s.hits(), s.total()), (6, 16));
        // Rows past the arrays count as 0.
        assert_eq!(OffloadStepStats::attribute(&hits, &total, &[0, 4, 6]), vec![(6, 16), (0, 0)]);
    }

    #[test]
    fn histogram_buckets() {
        let h = OffloadHistogram::default();
        for v in [0.05, 0.1, 0.15, 0.95, 1.0, 0.5] {
            let before: u64 = h.buckets.iter().map(|b| b.load(Relaxed)).sum();
            h.observe(v);
            let after: u64 = h.buckets.iter().map(|b| b.load(Relaxed)).sum();
            assert_eq!(after, before + 1, "exactly one bucket per observe");
        }
        let s = h.snapshot();
        assert_eq!(s.count, 6);
        assert!((s.sum - 2.75).abs() < 1e-9, "{}", s.sum);
        let le = |x: f64| s.buckets.iter().find(|b| (b.0 - x).abs() < 1e-9).unwrap().1;
        assert_eq!(le(0.1), 2);
        assert_eq!(le(0.2), 3);
        assert_eq!(le(0.5), 4);
        assert_eq!(le(0.9), 4);
        assert_eq!(le(1.0), 6);
        assert_eq!(s.buckets.last().unwrap(), &(f64::INFINITY, 6));
        let m = OffloadHistogram::merge(&[s.clone(), s.clone()]);
        assert_eq!(m.count, 12);
        assert_eq!(m.buckets.last().unwrap().1, 12);
    }

    #[test]
    fn request_stats_finish() {
        let r = RequestStats::default();
        r.add(7, 3, 4);
        r.add(7, 1, 4);
        r.add(9, 0, 0);
        assert_eq!(r.live(), 1, "total 0 is not tracked");
        assert_eq!(r.finish(7, true), Some(0.5));
        assert_eq!(r.finish(7, true), None, "removed");
        r.add(8, 1, 1);
        assert_eq!(r.finish(8, false), None, "cancel: removed, not observed");
        assert_eq!(r.live(), 0);
        assert_eq!(r.hist.snapshot().count, 1);
    }

    #[test]
    fn step_buffer_forwards() {
        let mut b = StepBuffer::new(2);
        // Forward 0: layer 0 in two chunks, then layer 1.
        assert_eq!(b.begin(0, 2), 0);
        b.add(0, &[1, 2], 2);
        assert_eq!(b.begin(0, 1), 2);
        b.add(2, &[0], 2);
        assert_eq!(b.begin(1, 3), 0);
        b.add(0, &[2, 2, 2], 2);
        assert_eq!(b.forward, 0);
        let s = b.take().unwrap();
        assert_eq!(s.per_token_hits, vec![3, 4, 2]);
        assert_eq!(s.per_token_total, vec![4, 4, 4]);
        assert!(b.take().is_none());
        assert_eq!(b.forward, 1);
        // Undrained forward is discarded at the next one.
        b.begin(0, 1);
        b.add(0, &[1], 2);
        b.begin(1, 1);
        b.add(0, &[1], 2);
        b.begin(0, 1);
        assert_eq!(b.forward, 2);
        b.add(0, &[0], 2);
        assert_eq!(b.take().unwrap().per_token_hits, vec![0]);
    }

    #[test]
    fn routing_line_shape() {
        let l = routing_line(3, 1, false, &[1, 2, 3, 4], 2);
        assert_eq!(l, "{\"step\":3,\"layer\":1,\"phase\":\"decode\",\"ids\":[[1,2],[3,4]]}\n");
        let v: serde_json::Value = serde_json::from_str(l.trim()).unwrap();
        assert_eq!(v["ids"][1][0], 3);
        assert!(routing_line(0, 0, true, &[5], 1).contains("\"prefill\""));
    }
}
