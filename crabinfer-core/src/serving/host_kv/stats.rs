//! Host KV tier statistics (HKV-05): lock-free counters and gauges, a snapshot that
//! merges across workers, and the Prometheus text for `/metrics`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::SkipReason;

/// Counters (`*_total`) and gauges updated by the tier, the runtime and the scheduler.
#[derive(Default, Debug)]
pub struct HostKvStats {
    pub demoted_blocks: AtomicU64,
    pub deduped_blocks: AtomicU64,
    pub restored_blocks: AtomicU64,
    pub restored_tokens: AtomicU64,
    /// Admissions that consulted the tier (counted by the scheduler, 16-09).
    pub lookups: AtomicU64,
    /// Admissions that restored at least one block (counted by the scheduler, 16-09).
    pub hits: AtomicU64,
    pub evictions: AtomicU64,
    /// Indexed by [`SkipReason::index`].
    pub skipped: [AtomicU64; SkipReason::COUNT],
    pub bytes_used: AtomicU64,
    pub capacity_bytes: AtomicU64,
    pub entries: AtomicU64,
    pub restore_nanos: AtomicU64,
    pub copy_bytes_d2h: AtomicU64,
    pub copy_bytes_h2d: AtomicU64,
    /// HKV-04 (16-11).
    pub pinned_tokens: AtomicU64,
    /// HKV-04 (16-11).
    pub pin_events: AtomicU64,
    pub budget_bytes: AtomicU64,
}

/// Plain-value copy of [`HostKvStats`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostKvStatsSnapshot {
    pub demoted_blocks: u64,
    pub deduped_blocks: u64,
    pub restored_blocks: u64,
    pub restored_tokens: u64,
    pub lookups: u64,
    pub hits: u64,
    pub evictions: u64,
    /// `(reason label, count)` in [`SkipReason::ALL`] order.
    pub skipped: [(&'static str, u64); SkipReason::COUNT],
    pub bytes_used: u64,
    pub capacity_bytes: u64,
    pub entries: u64,
    pub restore_nanos: u64,
    pub copy_bytes_d2h: u64,
    pub copy_bytes_h2d: u64,
    pub pinned_tokens: u64,
    pub pin_events: u64,
    pub budget_bytes: u64,
}

impl HostKvStats {
    pub fn record_skip(&self, r: SkipReason) {
        self.skipped[r.index()].fetch_add(1, Relaxed);
    }

    pub fn skipped(&self, r: SkipReason) -> u64 {
        self.skipped[r.index()].load(Relaxed)
    }

    /// One admission consulted the tier; `hit` if it restored at least one block.
    pub fn record_lookup(&self, hit: bool) {
        self.lookups.fetch_add(1, Relaxed);
        if hit {
            self.hits.fetch_add(1, Relaxed);
        }
    }

    pub fn snapshot(&self) -> HostKvStatsSnapshot {
        let mut skipped = [("", 0u64); SkipReason::COUNT];
        for (i, r) in SkipReason::ALL.iter().enumerate() {
            skipped[i] = (r.label(), self.skipped[i].load(Relaxed));
        }
        HostKvStatsSnapshot {
            demoted_blocks: self.demoted_blocks.load(Relaxed),
            deduped_blocks: self.deduped_blocks.load(Relaxed),
            restored_blocks: self.restored_blocks.load(Relaxed),
            restored_tokens: self.restored_tokens.load(Relaxed),
            lookups: self.lookups.load(Relaxed),
            hits: self.hits.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
            skipped,
            bytes_used: self.bytes_used.load(Relaxed),
            capacity_bytes: self.capacity_bytes.load(Relaxed),
            entries: self.entries.load(Relaxed),
            restore_nanos: self.restore_nanos.load(Relaxed),
            copy_bytes_d2h: self.copy_bytes_d2h.load(Relaxed),
            copy_bytes_h2d: self.copy_bytes_h2d.load(Relaxed),
            pinned_tokens: self.pinned_tokens.load(Relaxed),
            pin_events: self.pin_events.load(Relaxed),
            budget_bytes: self.budget_bytes.load(Relaxed),
        }
    }
}

impl HostKvStatsSnapshot {
    /// `hits / lookups` (0 when there were no lookups).
    pub fn hit_rate(&self) -> f64 {
        if self.lookups == 0 {
            0.0
        } else {
            self.hits as f64 / self.lookups as f64
        }
    }

    pub fn skipped(&self, r: SkipReason) -> u64 {
        self.skipped[r.index()].1
    }

    /// Sum another snapshot into this one (WorkerPool: one tier per worker).
    pub fn merge(&mut self, o: &Self) {
        self.demoted_blocks += o.demoted_blocks;
        self.deduped_blocks += o.deduped_blocks;
        self.restored_blocks += o.restored_blocks;
        self.restored_tokens += o.restored_tokens;
        self.lookups += o.lookups;
        self.hits += o.hits;
        self.evictions += o.evictions;
        for (i, r) in SkipReason::ALL.iter().enumerate() {
            self.skipped[i] = (r.label(), self.skipped[i].1 + o.skipped[i].1);
        }
        self.bytes_used += o.bytes_used;
        self.capacity_bytes += o.capacity_bytes;
        self.entries += o.entries;
        self.restore_nanos += o.restore_nanos;
        self.copy_bytes_d2h += o.copy_bytes_d2h;
        self.copy_bytes_h2d += o.copy_bytes_h2d;
        self.pinned_tokens += o.pinned_tokens;
        self.pin_events += o.pin_events;
        self.budget_bytes += o.budget_bytes;
    }

    /// Every host_kv and prefix_pin series of the HKV-05 metrics table.
    pub fn prometheus_text(&self) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(4096);
        let mut one = |name: &str, kind: &str, help: &str, v: &dyn std::fmt::Display| {
            let _ = write!(s, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n");
        };
        one(
            "crabinfer_host_kv_restored_tokens_total",
            "counter",
            "Tokens restored from the host KV tier to the GPU at admission.",
            &self.restored_tokens,
        );
        one(
            "crabinfer_host_kv_restored_blocks_total",
            "counter",
            "Blocks restored from the host KV tier to the GPU at admission.",
            &self.restored_blocks,
        );
        one(
            "crabinfer_host_kv_demoted_blocks_total",
            "counter",
            "Evicted GPU prefix blocks copied to the host KV tier.",
            &self.demoted_blocks,
        );
        one(
            "crabinfer_host_kv_deduped_blocks_total",
            "counter",
            "Demotions skipped because the block was already resident in the host tier.",
            &self.deduped_blocks,
        );
        one(
            "crabinfer_host_kv_evictions_total",
            "counter",
            "Host KV tier LRU evictions.",
            &self.evictions,
        );
        one(
            "crabinfer_host_kv_lookups_total",
            "counter",
            "Admissions that consulted the host KV tier.",
            &self.lookups,
        );
        one(
            "crabinfer_host_kv_hits_total",
            "counter",
            "Admissions that restored at least one block from the host KV tier.",
            &self.hits,
        );
        one(
            "crabinfer_host_kv_hit_rate",
            "gauge",
            "Host KV tier hits / lookups.",
            &format!("{:.6}", self.hit_rate()),
        );
        let _ = write!(
            s,
            "# HELP crabinfer_host_kv_skipped_total Host KV demotions or restores skipped, by reason.\n\
             # TYPE crabinfer_host_kv_skipped_total counter\n"
        );
        // Labels come from SkipReason::ALL so a Default snapshot renders correctly too.
        for (i, r) in SkipReason::ALL.iter().enumerate() {
            let _ = writeln!(
                s,
                "crabinfer_host_kv_skipped_total{{reason=\"{}\"}} {}",
                r.label(),
                self.skipped[i].1
            );
        }
        let mut one = |name: &str, kind: &str, help: &str, v: &dyn std::fmt::Display| {
            let _ = write!(s, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n");
        };
        one("crabinfer_host_kv_bytes", "gauge", "Host KV tier bytes in use (entries x slot bytes).", &self.bytes_used);
        one(
            "crabinfer_host_kv_capacity_bytes",
            "gauge",
            "Host KV tier bytes allocated (reserved through the host RAM accountant).",
            &self.capacity_bytes,
        );
        one("crabinfer_host_kv_budget_bytes", "gauge", "Host KV tier configured budget.", &self.budget_bytes);
        one("crabinfer_host_kv_blocks", "gauge", "Blocks resident in the host KV tier.", &self.entries);
        one(
            "crabinfer_host_kv_restore_seconds_total",
            "counter",
            "Time spent enqueueing host KV restores.",
            &format!("{:.6}", self.restore_nanos as f64 / 1e9),
        );
        let _ = write!(
            s,
            "# HELP crabinfer_host_kv_copy_bytes_total Bytes copied between GPU and the host KV tier, by direction.\n\
             # TYPE crabinfer_host_kv_copy_bytes_total counter\n\
             crabinfer_host_kv_copy_bytes_total{{dir=\"d2h\"}} {}\n\
             crabinfer_host_kv_copy_bytes_total{{dir=\"h2d\"}} {}\n",
            self.copy_bytes_d2h, self.copy_bytes_h2d
        );
        let mut one = |name: &str, kind: &str, help: &str, v: &dyn std::fmt::Display| {
            let _ = write!(s, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}\n");
        };
        one(
            "crabinfer_prefix_pinned_tokens",
            "gauge",
            "Tokens of auto-pinned system prefixes.",
            &self.pinned_tokens,
        );
        one(
            "crabinfer_prefix_pin_events_total",
            "counter",
            "System-prefix pin events.",
            &self.pin_events,
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_kv_prometheus_text() {
        let st = HostKvStats::default();
        st.restored_tokens.store(32, Relaxed);
        st.record_skip(SkipReason::Floor);
        st.record_lookup(true);
        st.record_lookup(false);
        let t = st.snapshot().prometheus_text();
        for want in [
            "# TYPE crabinfer_host_kv_restored_tokens_total counter",
            "crabinfer_host_kv_restored_tokens_total 32\n",
            "crabinfer_host_kv_restored_blocks_total",
            "crabinfer_host_kv_demoted_blocks_total",
            "crabinfer_host_kv_deduped_blocks_total",
            "crabinfer_host_kv_evictions_total",
            "crabinfer_host_kv_lookups_total 2\n",
            "crabinfer_host_kv_hits_total 1\n",
            "# TYPE crabinfer_host_kv_hit_rate gauge",
            "crabinfer_host_kv_hit_rate 0.500000\n",
            "crabinfer_host_kv_skipped_total{reason=\"floor\"} 1\n",
            "crabinfer_host_kv_bytes ",
            "crabinfer_host_kv_capacity_bytes ",
            "crabinfer_host_kv_budget_bytes ",
            "crabinfer_host_kv_blocks ",
            "crabinfer_host_kv_restore_seconds_total",
            "crabinfer_host_kv_copy_bytes_total{dir=\"d2h\"}",
            "crabinfer_host_kv_copy_bytes_total{dir=\"h2d\"}",
            "# TYPE crabinfer_prefix_pinned_tokens gauge",
            "crabinfer_prefix_pin_events_total",
        ] {
            assert!(t.contains(want), "missing {want:?} in\n{t}");
        }
        for r in SkipReason::ALL {
            assert!(
                t.contains(&format!("crabinfer_host_kv_skipped_total{{reason=\"{}\"}}", r.label())),
                "{r:?}"
            );
        }
        // Each series has exactly one TYPE line.
        let types = t.lines().filter(|l| l.starts_with("# TYPE")).count();
        assert_eq!(types, 17, "{t}");
    }

    #[test]
    fn host_kv_merge_snapshots() {
        let a = HostKvStats::default();
        let b = HostKvStats::default();
        a.record_lookup(true);
        a.record_lookup(true);
        a.demoted_blocks.store(3, Relaxed);
        a.record_skip(SkipReason::Cap);
        b.record_lookup(false);
        b.record_lookup(false);
        b.demoted_blocks.store(4, Relaxed);
        b.record_skip(SkipReason::Cap);
        b.entries.store(5, Relaxed);
        let mut m = a.snapshot();
        assert_eq!(m.hit_rate(), 1.0);
        m.merge(&b.snapshot());
        assert_eq!(m.lookups, 4);
        assert_eq!(m.hits, 2);
        assert_eq!(m.hit_rate(), 0.5);
        assert_eq!(m.demoted_blocks, 7);
        assert_eq!(m.entries, 5);
        assert_eq!(m.skipped(SkipReason::Cap), 2);
        assert_eq!(m.skipped[SkipReason::Cap.index()].0, "cap");
        assert_eq!(HostKvStatsSnapshot::default().hit_rate(), 0.0);
    }
}
