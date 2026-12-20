//! Expert offload (Phase 14): routed MoE experts live in host RAM (pinned when
//! possible) as GGUF Q4_0 blocks; a VRAM slot cache holds hot experts; misses run
//! on a dedicated CPU pool. W1 owners: cpu_kernel/cpu_pool (14-01),
//! arena/budget/repack/loader (14-02), cache (14-03). 14-04 wires them together:
//! [`ExpertStore`] (arena + slot cache + CPU pool + counters) and
//! [`offloaded::OffloadedExperts`], the `ExpertExecutor` for offloaded MoE layers.
pub mod adapt;
pub mod arena;
pub mod budget;
pub mod cache;
pub mod cpu_kernel;
pub mod cpu_pool;
pub mod loader;
pub mod offloaded;
pub mod prefetch;
pub mod profile;
pub mod repack;
pub mod ring;
pub mod stats;

/// Weights per Q4_0 / Q8_0 block (ggml QK4_0 == QK8_0 == 32).
pub const QK: usize = 32;
/// ggml block_q4_0 = { d: f16 (LE), qs: [u8; 16] }; value = d * (q - 8);
/// qs[j] = q[j] | (q[j + 16] << 4) for j in 0..16.
pub const BLOCK_Q4_0_BYTES: usize = 18;
/// ggml block_q8_0 = { d: f16 (LE), qs: [i8; 32] }; value = d * q.
pub const BLOCK_Q8_0_BYTES: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

/// One routed SwiGLU expert. Matrices are [N, K] with rows = output channels and
/// Q4_0 blocks running along K: gate/up = [inter, hidden], down = [hidden, inter].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertShape {
    pub hidden: usize,
    pub inter: usize,
}

impl ExpertShape {
    /// Err unless hidden % QK == 0 && inter % QK == 0 && both > 0.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.inter == 0 {
            return Err(format!(
                "expert shape must be non-zero (hidden {}, inter {})",
                self.hidden, self.inter
            ));
        }
        if self.hidden % QK != 0 || self.inter % QK != 0 {
            return Err(format!(
                "expert shape must be a multiple of {QK} for Q4_0 (hidden {}, inter {})",
                self.hidden, self.inter
            ));
        }
        Ok(())
    }

    /// (n, k) of a projection.
    pub fn dims(&self, p: ExpertProj) -> (usize, usize) {
        match p {
            ExpertProj::Gate | ExpertProj::Up => (self.inter, self.hidden),
            ExpertProj::Down => (self.hidden, self.inter),
        }
    }

    /// n * (k / QK) * BLOCK_Q4_0_BYTES.
    pub fn proj_bytes(&self, p: ExpertProj) -> usize {
        let (n, k) = self.dims(p);
        n * (k / QK) * BLOCK_Q4_0_BYTES
    }

    /// Blob layout [gate][up][down]: Gate -> 0, Up -> gate bytes, Down -> gate + up bytes.
    pub fn proj_offset(&self, p: ExpertProj) -> usize {
        match p {
            ExpertProj::Gate => 0,
            ExpertProj::Up => self.proj_bytes(ExpertProj::Gate),
            ExpertProj::Down => {
                self.proj_bytes(ExpertProj::Gate) + self.proj_bytes(ExpertProj::Up)
            }
        }
    }

    /// Sum of the three projections (Qwen3-30B-A3B: hidden 2048, inter 768 -> 2_654_208).
    pub fn expert_bytes(&self) -> usize {
        self.proj_bytes(ExpertProj::Gate)
            + self.proj_bytes(ExpertProj::Up)
            + self.proj_bytes(ExpertProj::Down)
    }
}

/// Read-only view of one expert's Q4_0 blob in host memory. Valid while the owning
/// arena (or test buffer) lives; never written after pinning.
#[derive(Debug, Clone, Copy)]
pub struct HostExpertRef {
    pub ptr: *const u8,
    pub len: usize,
    pub pinned: bool,
}

// SAFETY: the view is read-only and the owner guarantees the memory outlives it.
unsafe impl Send for HostExpertRef {}
unsafe impl Sync for HostExpertRef {}

impl HostExpertRef {
    /// # Safety: the backing memory must outlive the returned slice.
    pub unsafe fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        std::slice::from_raw_parts(self.ptr, self.len)
    }

    /// Sub-view of one projection.
    pub fn proj(&self, shape: &ExpertShape, p: ExpertProj) -> HostExpertRef {
        let off = shape.proj_offset(p);
        let len = shape.proj_bytes(p);
        assert!(
            off + len <= self.len,
            "HostExpertRef::proj: {p:?} [{off}, {}) exceeds blob of {} bytes",
            off + len,
            self.len
        );
        HostExpertRef { ptr: self.ptr.wrapping_add(off), len, pinned: self.pinned }
    }
}

// ─── 14-04: offload config, placement, store ─────────────────────────────

/// Offload knobs (server flags in 14-05).
#[derive(Debug, Clone)]
pub struct OffloadConfig {
    /// The first `n_cpu_moe` MoE layers get no cache slots (every assignment there
    /// runs on the CPU). Clamped to the MoE layer count.
    pub n_cpu_moe: usize,
    /// Slots per cached layer (capped at the expert count). `None` = 0 slots until
    /// 14-07 sizes the cache from free VRAM.
    pub cache_slots_per_layer: Option<usize>,
    /// Max concurrently decoding sequences under offload (14-05/14-07).
    pub max_batch: usize,
    /// CPU pool workers (`None` = physical cores minus the host core).
    pub cpu_threads: Option<usize>,
    /// Cap on pinned arena bytes in GiB (`None` = pin as much as the RAM budget allows).
    pub pin_gib: Option<f64>,
    /// Arena chunk size (pin granularity).
    pub max_chunk_bytes: usize,
    /// Host-RAM accountant for the arena reservation. `None` = `HostRamAccountant::global()`.
    /// Phase 16 (16-10) injects the AppState accountant here.
    pub host_ram: Option<std::sync::Arc<crate::serving::host_ram::HostRamAccountant>>,
    /// Transient prefill ring slots (CUDA; 0 disables prefill streaming).
    pub ring_slots: usize,
    /// Test / diagnostic only (no CLI flag): replace the probed prefill tau.
    pub prefill_tau_override: Option<usize>,
    /// `--dump-routing PATH`: JSONL routing trace (one record per step and MoE layer).
    pub dump_routing: Option<std::path::PathBuf>,
    /// Keep `embed_tokens` on the host and gather there (14-07 VRAM diet):
    /// only the `[T, H]` activations go to the device.
    pub host_embed: bool,
    /// Max tokens per forward (`--max-num-batched-tokens`), used to bound the
    /// pinned staging charged to the host-RAM accountant.
    pub staging_tokens: usize,
    /// Arena chunks in pin order (hottest first). `None` = derived from
    /// `profile_seed` when present, else ascending chunk order.
    pub pin_chunk_order: Option<Vec<usize>>,
    /// Expert profile loaded at startup (OFFL-05): orders the cache fill and
    /// the arena pin order, and its counts keep accumulating.
    pub profile_seed: Option<profile::ExpertProfile>,
    /// (fingerprint, model id) for a fresh profile when there is no seed.
    pub profile_identity: Option<(String, String)>,
    /// `--expert-adapt on` (14-08, OFFL-06): re-rank the slot cache between
    /// steps from short-horizon routing counts. Default off.
    pub adapt: bool,
    /// Swap policy for `adapt`.
    pub adapt_policy: adapt::AdaptPolicy,
    /// `--expert-prefetch on` (14-08, OFFL-07): predict layer l+1's experts at
    /// layer l and stage them into the ring. Default off.
    pub prefetch: bool,
    /// Experts prefetched per layer on the host backend (CUDA derives P from
    /// the probe, capped at [`prefetch::MAX_PREFETCH_CUDA`]).
    pub prefetch_per_layer: usize,
}

impl Default for OffloadConfig {
    fn default() -> Self {
        Self {
            n_cpu_moe: 0,
            cache_slots_per_layer: None,
            max_batch: 4,
            cpu_threads: None,
            pin_gib: None,
            max_chunk_bytes: arena::DEFAULT_CHUNK_BYTES,
            host_ram: None,
            ring_slots: ring::DEFAULT_RING_SLOTS,
            prefill_tau_override: None,
            dump_routing: None,
            host_embed: true,
            staging_tokens: 2048,
            pin_chunk_order: None,
            profile_seed: None,
            profile_identity: None,
            adapt: false,
            adapt_policy: adapt::AdaptPolicy::default(),
            prefetch: false,
            prefetch_per_layer: prefetch::DEFAULT_PREFETCH_PER_LAYER,
        }
    }
}

impl OffloadConfig {
    /// `pin_gib` in bytes.
    pub fn pin_cap_bytes(&self) -> Option<u64> {
        self.pin_gib.map(|g| (g.max(0.0) * (1u64 << 30) as f64) as u64)
    }
}

/// Where a MoE layer's experts compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerPlacement {
    /// Resident experts run from the slot cache, the rest on the CPU pool.
    Cached,
    /// No slots: every assignment runs on the CPU pool (`n_cpu_moe`).
    CpuOnly,
}

/// The first `cfg.n_cpu_moe` MoE layers are `CpuOnly`, the rest `Cached`.
pub fn placements(cfg: &OffloadConfig, num_moe_layers: usize) -> Vec<LayerPlacement> {
    let n = if cfg.n_cpu_moe > num_moe_layers {
        tracing::warn!(
            "expert offload: n_cpu_moe {} exceeds the {num_moe_layers} MoE layers; every MoE layer is CPU-only",
            cfg.n_cpu_moe
        );
        num_moe_layers
    } else {
        cfg.n_cpu_moe
    };
    (0..num_moe_layers)
        .map(|l| if l < n { LayerPlacement::CpuOnly } else { LayerPlacement::Cached })
        .collect()
}

/// Static slot plan: cached layers get `min(cache_slots_per_layer, E)`, CPU-only 0.
pub fn slots_plan(cfg: &OffloadConfig, placement: &[LayerPlacement], num_experts: usize) -> Vec<usize> {
    let s = cfg.cache_slots_per_layer.unwrap_or(0).min(num_experts);
    placement
        .iter()
        .map(|p| match p {
            LayerPlacement::Cached => s,
            LayerPlacement::CpuOnly => 0,
        })
        .collect()
}

/// One layer call's counts for [`OffloadStats::record_layer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerRecord {
    /// Assignments served from the slot cache.
    pub hits: u64,
    /// Assignments computed on the CPU pool.
    pub misses: u64,
    /// Distinct (layer, expert) CPU evaluations.
    pub cpu_experts: u64,
    /// (expert, token) rows computed on the CPU.
    pub cpu_token_rows: u64,
    /// Expert bytes moved host -> device for this layer.
    pub pcie_bytes: u64,
}

/// Offload counters (process lifetime; read by /metrics in 14-05).
#[derive(Debug, Default)]
pub struct OffloadStats {
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    cpu_experts: std::sync::atomic::AtomicU64,
    cpu_token_rows: std::sync::atomic::AtomicU64,
    pcie_bytes: std::sync::atomic::AtomicU64,
    steps: std::sync::atomic::AtomicU64,
    layers_overlapped: std::sync::atomic::AtomicU64,
    tokens: std::sync::atomic::AtomicU64,
    swaps: std::sync::atomic::AtomicU64,
    prefetch_issued: std::sync::atomic::AtomicU64,
    prefetch_used: std::sync::atomic::AtomicU64,
    /// Per MoE layer (hits, misses).
    layer_hits: Vec<std::sync::atomic::AtomicU64>,
    layer_misses: Vec<std::sync::atomic::AtomicU64>,
    /// Per (MoE layer, expert) routed assignments, `[L * E]`.
    assignments: Vec<std::sync::atomic::AtomicU64>,
    num_experts: usize,
}

/// Plain copy of [`OffloadStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffloadStatsSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub cpu_experts: u64,
    pub cpu_token_rows: u64,
    pub pcie_bytes: u64,
    pub steps: u64,
    pub layers_overlapped: u64,
    /// Token rows forwarded through the first MoE layer (computed tokens).
    pub tokens: u64,
    /// Adaptive swaps applied between steps (OFFL-06).
    pub swaps: u64,
    /// Experts staged by next-layer prefetch (OFFL-07).
    pub prefetch_issued: u64,
    /// Prefetched experts that served at least one assignment.
    pub prefetch_used: u64,
}

impl OffloadStats {
    pub fn new(num_moe_layers: usize, num_experts: usize) -> Self {
        let z = |n: usize| (0..n).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        Self {
            layer_hits: z(num_moe_layers),
            layer_misses: z(num_moe_layers),
            assignments: z(num_moe_layers * num_experts),
            num_experts,
            ..Default::default()
        }
    }

    /// Accumulate one layer call (`moe_layer` out of range only updates the totals).
    pub fn record_layer(&self, moe_layer: usize, r: LayerRecord) {
        use std::sync::atomic::Ordering::Relaxed;
        self.hits.fetch_add(r.hits, Relaxed);
        self.misses.fetch_add(r.misses, Relaxed);
        self.cpu_experts.fetch_add(r.cpu_experts, Relaxed);
        self.cpu_token_rows.fetch_add(r.cpu_token_rows, Relaxed);
        self.pcie_bytes.fetch_add(r.pcie_bytes, Relaxed);
        if let Some(h) = self.layer_hits.get(moe_layer) {
            h.fetch_add(r.hits, Relaxed);
        }
        if let Some(m) = self.layer_misses.get(moe_layer) {
            m.fetch_add(r.misses, Relaxed);
        }
    }

    /// Count one routed assignment per id in `topk_ids` for `moe_layer`.
    pub fn record_assignments(&self, moe_layer: usize, topk_ids: &[u32]) {
        use std::sync::atomic::Ordering::Relaxed;
        let base = moe_layer * self.num_experts;
        for &e in topk_ids {
            if (e as usize) < self.num_experts {
                if let Some(c) = self.assignments.get(base + e as usize) {
                    c.fetch_add(1, Relaxed);
                }
            }
        }
    }

    pub fn add_pcie_bytes(&self, b: u64) {
        self.pcie_bytes.fetch_add(b, std::sync::atomic::Ordering::Relaxed);
    }

    /// Engine step hook (14-06).
    pub fn record_step(&self) {
        self.steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Token rows forwarded (counted at MoE layer 0).
    pub fn record_tokens(&self, n: u64) {
        self.tokens.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Adaptive swaps applied (14-08).
    pub fn record_swaps(&self, n: u64) {
        self.swaps.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Next-layer prefetch: `issued` experts staged, `used` of them hit.
    pub fn record_prefetch(&self, issued: u64, used: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.prefetch_issued.fetch_add(issued, Relaxed);
        self.prefetch_used.fetch_add(used, Relaxed);
    }

    /// A layer whose GPU hits overlapped its CPU misses (14-06).
    pub fn record_overlap(&self) {
        self.layers_overlapped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> OffloadStatsSnapshot {
        use std::sync::atomic::Ordering::Relaxed;
        OffloadStatsSnapshot {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            cpu_experts: self.cpu_experts.load(Relaxed),
            cpu_token_rows: self.cpu_token_rows.load(Relaxed),
            pcie_bytes: self.pcie_bytes.load(Relaxed),
            steps: self.steps.load(Relaxed),
            layers_overlapped: self.layers_overlapped.load(Relaxed),
            tokens: self.tokens.load(Relaxed),
            swaps: self.swaps.load(Relaxed),
            prefetch_issued: self.prefetch_issued.load(Relaxed),
            prefetch_used: self.prefetch_used.load(Relaxed),
        }
    }

    /// (hits, misses) of one MoE layer.
    pub fn layer(&self, moe_layer: usize) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.layer_hits.get(moe_layer).map_or(0, |h| h.load(Relaxed)),
            self.layer_misses.get(moe_layer).map_or(0, |m| m.load(Relaxed)),
        )
    }

    /// Routed assignments of every MoE layer (`[L][E]`).
    pub fn clone_counts(&self) -> Vec<Vec<u64>> {
        (0..self.layer_hits.len()).map(|l| self.assignments(l)).collect()
    }

    /// Routed assignments per expert of one MoE layer (`[E]`).
    pub fn assignments(&self, moe_layer: usize) -> Vec<u64> {
        use std::sync::atomic::Ordering::Relaxed;
        let base = moe_layer * self.num_experts;
        (0..self.num_experts)
            .map(|e| self.assignments.get(base + e).map_or(0, |c| c.load(Relaxed)))
            .collect()
    }
}

/// Result of [`ExpertStore::configure_cache`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheReport {
    /// Slots per MoE layer (after capping at E).
    pub slots: Vec<usize>,
    /// Slot bytes (device on CUDA, host on the host backend).
    pub bytes: usize,
    /// Bytes copied host -> device by the fill (0 on the host backend).
    pub pcie_bytes: u64,
}

/// Snapshot of the store for logs and /metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct OffloadReport {
    pub arena_bytes: u64,
    pub pinned_bytes: u64,
    pub cache_bytes: u64,
    pub cache_slots: Vec<usize>,
    pub placement: Vec<LayerPlacement>,
}

/// Everything an offloaded MoE model shares across its layers and clones:
/// the host arena, the slot cache, the CPU pool and the counters.
///
/// Field order matters: the cache (whose in-flight H2D copies read the arena)
/// drops before the arena.
pub struct ExpertStore {
    pub spec: loader::OffloadExpertSpec,
    /// `OffloadConfig::host_embed`.
    host_embed: bool,
    /// What the loader's VRAM diet saved (set once at load).
    diet: std::sync::OnceLock<VramDiet>,
    /// Host-RAM reservation for the pinned staging bound (CUDA).
    /// Host-RAM reservations beyond the arena: pinned staging, the CPU prefetch ring (16-10).
    host_reservations: std::sync::Mutex<Vec<crate::serving::host_ram::HostRamReservation>>,
    /// Decayed routing counts (OFFL-05), observed once per layer call.
    profile: std::sync::Mutex<profile::ExpertProfile>,
    /// True when `profile` started from a loaded file.
    profile_seeded: bool,
    cache: std::sync::RwLock<cache::VramExpertCache>,
    /// CUDA: pinned staging, events and the transient ring (reads the arena, so
    /// it drops before it). Lock order: `cache` before `gpu`.
    #[cfg(feature = "cuda")]
    gpu: std::sync::Mutex<Option<offloaded::GpuState>>,
    pool: cpu_pool::ExpertCpuPool,
    placement: Vec<LayerPlacement>,
    stats: OffloadStats,
    /// Per-token counts of the current forward (drained once per engine step).
    step: std::sync::Mutex<stats::StepBuffer>,
    /// Per-request accumulators + hit-rate histogram.
    requests: stats::RequestStats,
    dump: Option<stats::RoutingDump>,
    /// Startup probe (run once, when the first ring is allocated).
    probe: std::sync::RwLock<stats::OffloadProbe>,
    /// `OffloadConfig::{ring_slots, prefill_tau_override}`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    ring_slots: usize,
    tau_override: Option<usize>,
    /// Adaptive swaps (OFFL-06): policy + short-horizon state when on.
    adapt: Option<(adapt::AdaptPolicy, std::sync::Mutex<adapt::AdaptState>)>,
    /// Wall clock of the last `end_step` and the EMA step time (ms).
    step_clock: std::sync::Mutex<(Option<std::time::Instant>, f64)>,
    adapt_warned: std::sync::atomic::AtomicBool,
    /// Next-layer prefetch (OFFL-07).
    prefetch: bool,
    prefetch_per_layer: usize,
    /// Dense router weight `[E, H]` per MoE layer (shared at load; only used
    /// by prefetch; unset = quantized router, no prefetch into that layer).
    routers: Vec<std::sync::OnceLock<candle_core::Tensor>>,
    /// Host-backend prefetch ring (CPU device; CUDA keeps its ring in `gpu`).
    host_ring: std::sync::Mutex<Option<ring::TransientRing>>,
    /// EMA of the decode CPU-miss phase per layer call (ns; CUDA prefetch budget).
    cpu_phase_ema_ns: std::sync::atomic::AtomicU64,
    /// Host waits on the GPU inside the offloaded layers (test counter).
    debug_syncs: std::sync::atomic::AtomicU64,
    /// Host-side nanoseconds per phase: [sync wait, GPU enqueue, CPU misses].
    timings: [std::sync::atomic::AtomicU64; 3],
    pin: arena::PinReport,
    device: candle_core::Device,
    arena: arena::HostExpertArena,
}

impl std::fmt::Debug for ExpertStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertStore")
            .field("spec", &self.spec)
            .field("placement", &self.placement)
            .field("pin", &self.pin)
            .field("device", &self.device)
            .finish()
    }
}

/// What the 14-07 VRAM diet kept off the device (bytes).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VramDiet {
    /// Embedding table kept on the host (0 = on the device).
    pub embed_host_bytes: u64,
    /// lm_head device bytes and dtype.
    pub lm_head_bytes: u64,
    pub lm_head_dtype: String,
    /// lm_head bytes an F32 lm_head would have taken.
    pub lm_head_f32_bytes: u64,
    /// GPTQ attention projections on the device (Marlin layout, after the release).
    pub attention_bytes: u64,
    /// Raw GPTQ qweight bytes released after the Marlin reformat.
    pub raw_qweight_released: u64,
    /// Measured device free-memory change across Marlin activation + release
    /// (positive = freed; CUDA only).
    pub marlin_vram_delta: Option<i64>,
    /// Pinned staging bound charged to the host-RAM accountant.
    pub staging_reserved: u64,
}

/// Default fill order: expert ids ascending.
pub fn ascending_fill_order(num_experts: usize) -> impl Fn(usize) -> Vec<u32> {
    move |_layer| (0..num_experts as u32).collect()
}

impl ExpertStore {
    /// A store with an empty (0-slot) cache; call [`Self::configure_cache`] next.
    /// The arena must be fully streamed (and pinned, if at all) already.
    pub fn new(
        spec: loader::OffloadExpertSpec,
        arena: arena::HostExpertArena,
        pin: arena::PinReport,
        device: &candle_core::Device,
        cfg: &OffloadConfig,
    ) -> candle_core::Result<Self> {
        let n = spec.moe_layers.len();
        let al = arena.layout();
        if al.num_layers != n || al.num_experts != spec.num_experts || al.shape != spec.shape {
            return Err(candle_core::Error::Msg(format!(
                "ExpertStore: arena layout {al:?} does not match spec {spec:?}"
            )));
        }
        let placement = placements(cfg, n);
        let cache = cache::VramExpertCache::new(device, spec.shape, spec.num_experts, &vec![0; n])?;
        let pool = cpu_pool::ExpertCpuPool::new(cfg.cpu_threads).map_err(candle_core::Error::Msg)?;
        let dump = match &cfg.dump_routing {
            Some(p) => Some(stats::RoutingDump::create(p).map_err(|e| {
                candle_core::Error::Msg(format!("--dump-routing {}: {e}", p.display()))
            })?),
            None => None,
        };
        // The ring and the probe come with the first `configure_cache` that
        // leaves a cached layer partly resident (`update_ring`).
        #[cfg(feature = "cuda")]
        let gpu = std::sync::Mutex::new(offloaded::GpuState::new(device, spec.shape, spec.num_experts, 0)?);
        let (fp, model_id) = cfg.profile_identity.clone().unwrap_or_default();
        let seed = cfg.profile_seed.clone().filter(|p| p.matches_shape(n, spec.num_experts));
        if cfg.profile_seed.is_some() && seed.is_none() {
            tracing::warn!("expert profile: seed shape does not match the model ({n} MoE layers x {} experts); starting empty", spec.num_experts);
        }
        let profile_seeded = seed.is_some();
        let prof = seed.unwrap_or_else(|| profile::ExpertProfile::new(fp, model_id, n, spec.num_experts, spec.top_k));
        let adapt = cfg
            .adapt
            .then(|| (cfg.adapt_policy, std::sync::Mutex::new(adapt::AdaptState::new(n, spec.num_experts, &cfg.adapt_policy))));
        // Host backend + prefetch: a prefetch-only ring, always (memcpy slots).
        let host_ring = if cfg.prefetch && !device.is_cuda() {
            ring::TransientRing::with_prefetch(device, spec.shape, spec.num_experts, 0, cfg.prefetch_per_layer.max(1))?
        } else {
            None
        };
        Ok(Self {
            adapt,
            step_clock: std::sync::Mutex::new((None, 0.0)),
            adapt_warned: std::sync::atomic::AtomicBool::new(false),
            prefetch: cfg.prefetch,
            prefetch_per_layer: cfg.prefetch_per_layer.max(1),
            routers: (0..n).map(|_| std::sync::OnceLock::new()).collect(),
            host_ring: std::sync::Mutex::new(host_ring),
            cpu_phase_ema_ns: std::sync::atomic::AtomicU64::new(0),
            profile: std::sync::Mutex::new(prof),
            profile_seeded,
            host_embed: cfg.host_embed,
            diet: std::sync::OnceLock::new(),
            host_reservations: std::sync::Mutex::new(Vec::new()),
            stats: OffloadStats::new(n, spec.num_experts),
            step: std::sync::Mutex::new(stats::StepBuffer::new(n)),
            requests: stats::RequestStats::default(),
            dump,
            probe: std::sync::RwLock::new(stats::OffloadProbe::default()),
            ring_slots: cfg.ring_slots,
            tau_override: cfg.prefill_tau_override,
            debug_syncs: std::sync::atomic::AtomicU64::new(0),
            timings: Default::default(),
            spec,
            cache: std::sync::RwLock::new(cache),
            #[cfg(feature = "cuda")]
            gpu,
            pool,
            placement,
            pin,
            device: device.clone(),
            arena,
        })
    }

    /// A copy of the live expert profile.
    pub fn profile_snapshot(&self) -> profile::ExpertProfile {
        self.profile.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// True when the profile started from a loaded file.
    pub fn profile_seeded(&self) -> bool {
        self.profile_seeded
    }

    /// Save the live profile atomically to `path`.
    pub fn save_profile(&self, path: &std::path::Path) -> std::io::Result<()> {
        self.profile_snapshot().save_atomic(path)
    }

    /// Record one layer call's routing: decode rows weight 1.0, prefill rows
    /// [`profile::PREFILL_WEIGHT`]. At MoE layer 0 a step with decode rows
    /// first decays every count (once per decode step).
    pub(crate) fn observe_profile(&self, moe_layer: usize, decode_ids: &[u32], prefill_ids: &[u32]) {
        let mut p = self.profile.lock().unwrap_or_else(|e| e.into_inner());
        if moe_layer == 0 && !decode_ids.is_empty() {
            p.decay_step();
            p.decode_tokens_seen += (decode_ids.len() / p.top_k.max(1)) as u64;
        }
        p.observe(moe_layer, decode_ids, 1.0);
        p.observe(moe_layer, prefill_ids, profile::PREFILL_WEIGHT);
    }

    /// Feed the adaptive-swap counts (decode rows only; no-op when adapt is off).
    pub(crate) fn observe_adapt(&self, moe_layer: usize, decode_ids: &[u32], prefill_ids: &[u32]) {
        if let Some((_, st)) = &self.adapt {
            st.lock().unwrap_or_else(|e| e.into_inner()).observe_layer_call(moe_layer, decode_ids, prefill_ids);
        }
    }

    /// `--expert-adapt on`.
    pub fn adapt_enabled(&self) -> bool {
        self.adapt.is_some()
    }

    /// A copy of the adaptive-swap state (None when adapt is off).
    pub fn adapt_snapshot(&self) -> Option<adapt::AdaptState> {
        self.adapt.as_ref().map(|(_, s)| s.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Engine hook, once at the end of every step (after sampling). With adapt
    /// on: plan swaps from the short-horizon counts and install them under the
    /// cache write lock (each install waits on the layer's last-use event on
    /// the copy stream), then `publish_writes` so the next forward waits for
    /// the copies. Off: one branch.
    pub fn end_step(&self) {
        let Some((policy, state)) = &self.adapt else { return };
        let step_ms = {
            let mut c = self.step_clock.lock().unwrap_or_else(|e| e.into_inner());
            let now = std::time::Instant::now();
            if let Some(t) = c.0 {
                let ms = now.duration_since(t).as_secs_f64() * 1e3;
                // Idle gaps between requests are not step time.
                if ms < 1000.0 {
                    c.1 = if c.1 == 0.0 { ms } else { 0.8 * c.1 + 0.2 * ms };
                }
            }
            c.0 = Some(now);
            if c.1 > 0.0 { c.1 } else { 60.0 }
        };
        if let Err(e) = self.apply_swaps(policy, state, step_ms) {
            tracing::warn!("expert adapt: swap failed: {e}");
        }
    }

    fn apply_swaps(
        &self,
        policy: &adapt::AdaptPolicy,
        state: &std::sync::Mutex<adapt::AdaptState>,
        step_ms: f64,
    ) -> candle_core::Result<()> {
        let mut cache = self.cache.write().unwrap_or_else(|e| e.into_inner());
        let gpu = cache.is_gpu();
        let backend = if gpu { adapt::SlotBackendKind::Cuda } else { adapt::SlotBackendKind::Host };
        let bw = self.probe().h2d_gbps;
        let eb = self.spec.shape.expert_bytes();
        let budget = adapt::swap_budget(
            backend,
            (bw > 0.0).then_some(bw),
            eb as f64,
            step_ms,
            policy.pcie_frac,
            policy.max_swaps_per_step,
        );
        if budget == 0 {
            if gpu && !self.adapt_warned.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("expert adapt: no swaps (the startup PCIe probe did not run: no ring / pageable arena)");
            }
            return Ok(());
        }
        let residents: Vec<Vec<Option<u32>>> = (0..cache.num_layers())
            .map(|l| if self.placement(l) == LayerPlacement::Cached { cache.residents(l) } else { Vec::new() })
            .collect();
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        let swaps = adapt::plan_swaps(&st, &residents, |l, e| !gpu || self.arena.expert(l, e as usize).pinned, policy, budget);
        if swaps.is_empty() {
            return Ok(());
        }
        let mut copied = 0u64;
        for sw in &swaps {
            copied += cache.install(sw.layer, sw.slot, sw.admit, self.arena.expert(sw.layer, sw.admit as usize))?;
        }
        cache.publish_writes()?;
        st.record_swaps(&swaps);
        self.stats.record_swaps(swaps.len() as u64);
        if gpu {
            self.stats.add_pcie_bytes(copied);
        }
        Ok(())
    }

    /// `--expert-prefetch on` (the flag; see [`Self::prefetch_enabled`]).
    pub fn prefetch_on(&self) -> bool {
        self.prefetch
    }

    /// Prefetch can run: the flag is on and some MoE layer past the first has
    /// a dense router (the predictor targets layers 1..L).
    pub fn prefetch_enabled(&self) -> bool {
        self.prefetch && self.routers.iter().skip(1).any(|r| r.get().is_some())
    }

    pub(crate) fn prefetch_per_layer(&self) -> usize {
        self.prefetch_per_layer
    }

    /// Share MoE layer `moe_layer`'s dense router weight `[E, H]` (at load).
    pub fn set_router(&self, moe_layer: usize, w: candle_core::Tensor) {
        if let Some(r) = self.routers.get(moe_layer) {
            let _ = r.set(w);
        }
    }

    /// The shared dense router of `moe_layer`, if any.
    pub fn router(&self, moe_layer: usize) -> Option<candle_core::Tensor> {
        self.routers.get(moe_layer)?.get().cloned()
    }

    pub(crate) fn host_ring(&self) -> &std::sync::Mutex<Option<ring::TransientRing>> {
        &self.host_ring
    }

    /// EMA of the decode CPU-miss phase per layer call, in ms (0 = not measured).
    pub fn cpu_phase_ms_est(&self) -> f64 {
        self.cpu_phase_ema_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn observe_cpu_phase(&self, d: std::time::Duration) {
        use std::sync::atomic::Ordering::Relaxed;
        let ns = d.as_nanos() as u64;
        let old = self.cpu_phase_ema_ns.load(Relaxed);
        let new = if old == 0 { ns } else { (old * 4 + ns) / 5 };
        self.cpu_phase_ema_ns.store(new, Relaxed);
    }

    /// `OffloadConfig::host_embed` (the model keeps `embed_tokens` on the host).
    pub fn host_embed(&self) -> bool {
        self.host_embed
    }

    /// The loader's VRAM diet report (None before the model is built).
    pub fn diet(&self) -> Option<&VramDiet> {
        self.diet.get()
    }

    pub(crate) fn set_diet(&self, d: VramDiet) {
        let _ = self.diet.set(d);
    }

    /// Keep a host-RAM reservation alive for the store's lifetime (released on drop).
    pub(crate) fn hold_host_reservation(&self, r: crate::serving::host_ram::HostRamReservation) {
        self.host_reservations.lock().unwrap_or_else(|e| e.into_inner()).push(r);
    }

    /// Bytes of the CPU host prefetch ring (0 when there is none).
    pub(crate) fn host_ring_bytes(&self) -> u64 {
        self.host_ring.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |r| r.bytes() as u64)
    }

    /// Free the CPU host prefetch ring (its reservation was refused); prefetch becomes a no-op.
    pub(crate) fn drop_host_ring(&self) {
        *self.host_ring.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Drain the last forward's per-token counts (once per engine step; counts
    /// the step). `None` if no offloaded layer ran since the last take.
    pub fn take_step(&self) -> Option<stats::OffloadStepStats> {
        let s = self.step.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        self.stats.record_step();
        Some(s)
    }

    /// Flush the `--dump-routing` writer (it also flushes every 64 lines and on drop).
    pub fn flush_routing_dump(&self) {
        if let Some(d) = &self.dump {
            d.flush();
        }
    }

    /// Add one request's share of a step.
    pub fn record_request(&self, seq: u64, hits: u64, total: u64) {
        self.requests.add(seq, hits, total);
    }

    /// A request finished (`observe`: record its hit rate) or was cancelled.
    pub fn finish_request(&self, seq: u64, observe: bool) -> Option<f64> {
        self.requests.finish(seq, observe)
    }

    /// Per-request expert hit-rate histogram.
    pub fn request_hit_rate(&self) -> stats::HistogramSnapshot {
        self.requests.hist.snapshot()
    }

    /// Startup probe results (default / tau MAX until a ring exists).
    pub fn probe(&self) -> stats::OffloadProbe {
        *self.probe.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Effective prefill streaming threshold (`usize::MAX` = never stream).
    pub fn prefill_tau(&self) -> usize {
        self.tau_override.unwrap_or_else(|| self.probe().tau)
    }

    /// Allocate the transient ring (and run the startup probe once) when prefill
    /// streaming can happen: CUDA, `ring_slots > 0`, pinned arena experts and a
    /// cached layer that is not fully resident. Otherwise drop it (no VRAM).
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn update_ring(&self, slots: &[usize]) -> candle_core::Result<()> {
        #[cfg(feature = "cuda")]
        {
            let partial = slots
                .iter()
                .zip(&self.placement)
                .any(|(&s, p)| *p == LayerPlacement::Cached && s < self.spec.num_experts);
            let pf_slots = if self.prefetch { prefetch::MAX_PREFETCH_CUDA } else { 0 };
            let needed = partial && (self.ring_slots > 0 || pf_slots > 0) && self.arena.pinned_bytes() > 0;
            let mut g = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            let Some(g) = g.as_mut() else { return Ok(()) };
            if !needed {
                g.ring = None;
                return Ok(());
            }
            if g.ring.is_none() {
                g.ring = ring::TransientRing::with_prefetch(
                    &self.device,
                    self.spec.shape,
                    self.spec.num_experts,
                    self.ring_slots,
                    pf_slots,
                )?;
            }
            let mut probe = self.probe.write().unwrap_or_else(|e| e.into_inner());
            if probe.h2d_gbps == 0.0 && g.ring.is_some() {
                *probe = offloaded::run_probe(g, &self.spec, &self.arena, &self.pool);
                let tau = self.tau_override.unwrap_or(probe.tau);
                tracing::info!(
                    "offload probe: h2d={:.2}GB/s expert_h2d={:.0}us cpu_row={:.1}us (m=1 {:.1}us) tau={}{}; ring {} slots ({:.1} MiB)",
                    probe.h2d_gbps,
                    probe.expert_h2d_us,
                    probe.cpu_us_per_row_m8,
                    probe.cpu_us_m1,
                    if probe.tau == usize::MAX { "inf".to_string() } else { probe.tau.to_string() },
                    if self.tau_override.is_some() { format!(" (override {tau})") } else { String::new() },
                    g.ring.as_ref().map_or(0, |r| r.total_slots()),
                    g.ring.as_ref().map_or(0, |r| r.bytes()) as f64 / (1u64 << 20) as f64,
                );
            }
        }
        Ok(())
    }

    /// Host waits on the GPU taken inside offloaded layers (one per layer call).
    pub fn debug_syncs(&self) -> u64 {
        self.debug_syncs.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn step_buffer(&self) -> &std::sync::Mutex<stats::StepBuffer> {
        &self.step
    }

    pub(crate) fn routing_dump(&self) -> Option<&stats::RoutingDump> {
        self.dump.as_ref()
    }

    /// Accumulated host time (ns) of [sync wait, GPU enqueue, CPU misses] over
    /// all offloaded layer calls (CUDA path).
    pub fn layer_timings_ns(&self) -> [u64; 3] {
        let r = |i: usize| self.timings[i].load(std::sync::atomic::Ordering::Relaxed);
        [r(0), r(1), r(2)]
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn add_timing(&self, phase: usize, d: std::time::Duration) {
        self.timings[phase].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn count_sync(&self) {
        self.debug_syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn gpu_state(&self) -> &std::sync::Mutex<Option<offloaded::GpuState>> {
        &self.gpu
    }

    /// Transient ring slots, bytes and staged experts (0 when there is no ring;
    /// on CPU only the prefetch ring exists).
    pub fn ring_report(&self) -> (usize, usize, u64) {
        if let Some(r) = self.host_ring.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return (r.total_slots(), r.bytes(), r.staged());
        }
        #[cfg(feature = "cuda")]
        {
            let g = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(r) = g.as_ref().and_then(|g| g.ring.as_ref()) {
                return (r.total_slots(), r.bytes(), r.staged());
            }
        }
        (0, 0, 0)
    }

    /// (Re)allocate the slot cache with `slots_per_layer` and fill layer `l`'s slots
    /// with the first `S_l` experts of `fill_order(l)`, then publish the writes.
    /// CPU-only layers always get 0 slots, whatever is asked.
    pub fn configure_cache(
        &self,
        slots_per_layer: &[usize],
        fill_order: &dyn Fn(usize) -> Vec<u32>,
    ) -> candle_core::Result<CacheReport> {
        let n = self.spec.moe_layers.len();
        if slots_per_layer.len() != n {
            return Err(candle_core::Error::Msg(format!(
                "configure_cache: {} slot counts for {n} MoE layers",
                slots_per_layer.len()
            )));
        }
        let slots: Vec<usize> = slots_per_layer
            .iter()
            .zip(&self.placement)
            .map(|(&s, p)| if *p == LayerPlacement::CpuOnly { 0 } else { s.min(self.spec.num_experts) })
            .collect();
        let mut guard = self.cache.write().unwrap_or_else(|e| e.into_inner());
        // Drop the old cache first (it syncs its copy stream) so both never coexist.
        *guard = cache::VramExpertCache::new(&self.device, self.spec.shape, self.spec.num_experts, &vec![0; n])?;
        let mut c = cache::VramExpertCache::new(&self.device, self.spec.shape, self.spec.num_experts, &slots)?;
        let mut copied = 0u64;
        for (l, &s) in slots.iter().enumerate() {
            if s == 0 {
                continue;
            }
            let order = fill_order(l);
            let mut seen = vec![false; self.spec.num_experts];
            let mut slot = 0u32;
            for e in order {
                if slot as usize >= s {
                    break;
                }
                if (e as usize) >= self.spec.num_experts || seen[e as usize] {
                    continue;
                }
                seen[e as usize] = true;
                copied += c.install(l, slot, e, self.arena.expert(l, e as usize))?;
                slot += 1;
            }
        }
        c.publish_writes()?;
        let pcie = if c.is_gpu() { copied } else { 0 };
        self.stats.add_pcie_bytes(pcie);
        let report = CacheReport { slots: slots.clone(), bytes: c.total_bytes(), pcie_bytes: pcie };
        *guard = c;
        drop(guard);
        self.update_ring(&slots)?;
        let guard = self.cache.read().unwrap_or_else(|e| e.into_inner());
        tracing::info!(
            "expert offload: cache {} slots over {n} MoE layers ({:.1} MiB, {} backend), {:.1} MiB filled",
            slots.iter().sum::<usize>(),
            report.bytes as f64 / (1u64 << 20) as f64,
            if guard.is_gpu() { "GPU" } else { "host" },
            copied as f64 / (1u64 << 20) as f64,
        );
        Ok(report)
    }

    pub fn stats(&self) -> OffloadStatsSnapshot {
        self.stats.snapshot()
    }

    /// The live counters (per-layer and per-expert views).
    pub fn counters(&self) -> &OffloadStats {
        &self.stats
    }

    pub fn report(&self) -> OffloadReport {
        let c = self.cache.read().unwrap_or_else(|e| e.into_inner());
        OffloadReport {
            // Layout bytes (experts + chunk alignment): what the RAM reservation holds.
            arena_bytes: self.arena.layout().total_bytes() as u64,
            pinned_bytes: self.arena.pinned_bytes(),
            cache_bytes: c.total_bytes() as u64,
            cache_slots: (0..c.num_layers()).map(|l| c.capacity(l)).collect(),
            placement: self.placement.clone(),
        }
    }

    pub fn placement(&self, moe_layer: usize) -> LayerPlacement {
        self.placement.get(moe_layer).copied().unwrap_or(LayerPlacement::CpuOnly)
    }

    pub fn pin_report(&self) -> &arena::PinReport {
        &self.pin
    }

    pub fn device(&self) -> &candle_core::Device {
        &self.device
    }

    pub fn arena(&self) -> &arena::HostExpertArena {
        &self.arena
    }

    pub fn pool(&self) -> &cpu_pool::ExpertCpuPool {
        &self.pool
    }

    /// The slot cache (read for routing; write for installs / last-use events).
    pub fn cache(&self) -> &std::sync::RwLock<cache::VramExpertCache> {
        &self.cache
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement() {
        let cfg = OffloadConfig { n_cpu_moe: 2, ..Default::default() };
        assert_eq!(
            placements(&cfg, 3),
            vec![LayerPlacement::CpuOnly, LayerPlacement::CpuOnly, LayerPlacement::Cached]
        );
        let cfg = OffloadConfig { n_cpu_moe: 9, ..Default::default() };
        assert_eq!(placements(&cfg, 3), vec![LayerPlacement::CpuOnly; 3]);
        assert_eq!(placements(&OffloadConfig::default(), 2), vec![LayerPlacement::Cached; 2]);
        assert!(OffloadConfig::default().host_ram.is_none());
        assert_eq!(OffloadConfig::default().max_batch, 4);
        assert_eq!(OffloadConfig { pin_gib: Some(1.5), ..Default::default() }.pin_cap_bytes(), Some(3 << 29));
    }

    #[test]
    fn slots_plan_caps() {
        let cfg = OffloadConfig { n_cpu_moe: 1, cache_slots_per_layer: Some(6), ..Default::default() };
        let p = placements(&cfg, 3);
        assert_eq!(slots_plan(&cfg, &p, 16), vec![0, 6, 6]);
        let cfg = OffloadConfig { cache_slots_per_layer: Some(40), ..Default::default() };
        assert_eq!(slots_plan(&cfg, &placements(&cfg, 2), 16), vec![16, 16]);
        let cfg = OffloadConfig::default();
        assert_eq!(slots_plan(&cfg, &placements(&cfg, 2), 16), vec![0, 0]);
    }

    #[test]
    fn store_stats() {
        let s = OffloadStats::new(2, 4);
        assert_eq!(s.snapshot(), OffloadStatsSnapshot::default());
        let r = LayerRecord { hits: 3, misses: 5, cpu_experts: 2, cpu_token_rows: 5, pcie_bytes: 10 };
        s.record_layer(1, r);
        s.record_layer(1, r);
        let snap = s.snapshot();
        assert_eq!((snap.hits, snap.misses, snap.cpu_experts, snap.cpu_token_rows, snap.pcie_bytes), (6, 10, 4, 10, 20));
        assert_eq!(s.layer(1), (6, 10));
        assert_eq!(s.layer(0), (0, 0));
        s.record_assignments(0, &[3, 3, 1, 9]);
        assert_eq!(s.assignments(0), vec![0, 1, 0, 2]);
        s.record_step();
        assert_eq!(s.snapshot().steps, 1);
    }

    #[test]
    fn store_configure_cache_host() {
        use arena::{ArenaLayout, HostExpertArena};
        let shape = ExpertShape { hidden: 64, inter: 32 };
        let spec = loader::OffloadExpertSpec {
            num_layers: 3,
            moe_layers: vec![0, 1, 2],
            num_experts: 8,
            top_k: 2,
            shape,
            group_size: 32,
            zeros: repack::ZeroConvention::True,
        };
        let mut arena = HostExpertArena::allocate(ArenaLayout::new(3, 8, shape, 1 << 20)).unwrap();
        for l in 0..3 {
            for e in 0..8 {
                arena.expert_mut(l, e).fill((l * 8 + e) as u8);
            }
        }
        let cfg = OffloadConfig { n_cpu_moe: 1, cpu_threads: Some(1), ..Default::default() };
        let store = ExpertStore::new(spec, arena, arena::PinReport::default(), &candle_core::Device::Cpu, &cfg).unwrap();
        assert_eq!(store.report().cache_bytes, 0);
        let rep = store.configure_cache(&[4, 4, 20], &|_l| vec![7, 7, 2, 5, 1, 0, 3, 4, 6]).unwrap();
        assert_eq!(rep.slots, vec![0, 4, 8]);
        assert_eq!(rep.bytes, 12 * shape.expert_bytes());
        assert_eq!(rep.pcie_bytes, 0);
        let c = store.cache().read().unwrap();
        assert_eq!(c.slot_of(1, 7), Some(0));
        assert_eq!(c.slot_of(1, 2), Some(1));
        assert_eq!(c.slot_of(1, 0), None);
        let blob = c.host_slot(1, 1).unwrap();
        assert!(unsafe { blob.as_slice() }.iter().all(|&b| b == 8 + 2));
        drop(c);
        assert_eq!(store.report().cache_slots, vec![0, 4, 8]);
        assert!(store.configure_cache(&[1, 1], &ascending_fill_order(8)).is_err());
    }

    /// 14-08: both features default off; a prefetch store whose layers have no
    /// dense router (quantized routers share nothing) reports prefetch disabled.
    #[test]
    fn adapt_prefetch_defaults_and_router_not_dense() {
        use arena::{ArenaLayout, HostExpertArena};
        let d = OffloadConfig::default();
        assert!(!d.adapt && !d.prefetch);
        assert_eq!(d.prefetch_per_layer, 2);
        assert_eq!(d.adapt_policy, adapt::AdaptPolicy::default());
        let shape = ExpertShape { hidden: 64, inter: 32 };
        let spec = loader::OffloadExpertSpec {
            num_layers: 3,
            moe_layers: vec![0, 1, 2],
            num_experts: 8,
            top_k: 2,
            shape,
            group_size: 32,
            zeros: repack::ZeroConvention::True,
        };
        let mk = |cfg: &OffloadConfig| {
            let arena = HostExpertArena::allocate(ArenaLayout::new(3, 8, shape, 1 << 20)).unwrap();
            ExpertStore::new(spec.clone(), arena, arena::PinReport::default(), &candle_core::Device::Cpu, cfg).unwrap()
        };
        let off = mk(&OffloadConfig { cpu_threads: Some(1), ..Default::default() });
        assert!(!off.adapt_enabled() && !off.prefetch_on() && !off.prefetch_enabled());
        assert_eq!(off.ring_report(), (0, 0, 0));
        off.end_step(); // one branch, nothing to do
        assert_eq!(off.stats().swaps, 0);
        let on = mk(&OffloadConfig { cpu_threads: Some(1), prefetch: true, adapt: true, ..Default::default() });
        assert!(on.prefetch_on() && on.adapt_enabled());
        assert!(!on.prefetch_enabled(), "no dense router shared: prefetch disabled");
        assert_eq!(on.ring_report().0, 4, "host prefetch ring is allocated anyway");
        // Layer 0's router alone cannot be used (the predictor targets l + 1).
        on.set_router(0, candle_core::Tensor::zeros((8, 64), candle_core::DType::F32, &candle_core::Device::Cpu).unwrap());
        assert!(!on.prefetch_enabled());
        on.set_router(2, candle_core::Tensor::zeros((8, 64), candle_core::DType::F32, &candle_core::Device::Cpu).unwrap());
        assert!(on.prefetch_enabled());
        assert!(on.router(1).is_none() && on.router(2).is_some());
    }

    #[test]
    fn expert_bytes_qwen3_30b() {
        let s = ExpertShape { hidden: 2048, inter: 768 };
        s.validate().unwrap();
        assert_eq!(s.expert_bytes(), 2_654_208);
        assert_eq!(s.proj_bytes(ExpertProj::Gate), 884_736);
        assert_eq!(s.proj_bytes(ExpertProj::Up), 884_736);
        assert_eq!(s.proj_bytes(ExpertProj::Down), 884_736);
        assert_eq!(s.dims(ExpertProj::Down), (2048, 768));
    }

    #[test]
    fn proj_offsets() {
        let s = ExpertShape { hidden: 2048, inter: 768 };
        assert_eq!(s.proj_offset(ExpertProj::Gate), 0);
        assert_eq!(s.proj_offset(ExpertProj::Up), 884_736);
        assert_eq!(s.proj_offset(ExpertProj::Down), 2 * 884_736);
        let buf = vec![0u8; s.expert_bytes()];
        let r = HostExpertRef { ptr: buf.as_ptr(), len: buf.len(), pinned: false };
        let d = r.proj(&s, ExpertProj::Down);
        assert_eq!(d.len, 884_736);
        assert_eq!(d.ptr as usize - buf.as_ptr() as usize, 2 * 884_736);
    }

    #[test]
    fn validate_rejects_non_multiple() {
        assert!(ExpertShape { hidden: 48, inter: 64 }.validate().is_err());
        assert!(ExpertShape { hidden: 64, inter: 0 }.validate().is_err());
        assert!(ExpertShape { hidden: 64, inter: 32 }.validate().is_ok());
    }
}
