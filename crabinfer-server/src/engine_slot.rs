//! The engine slot (17-04): one owner of the serving engine, with RAII leases,
//! single-flight loads, drain with 409/wait, idempotent load/unload, and a
//! teardown that frees VRAM and pinned RAM in a verified order.
//!
//! States: `Unloaded -> Loading -> Ready -> Draining -> Unloading -> Unloaded`.
//! A failed load goes back to `Unloaded` with `last_error` set, and the next
//! `acquire()` (auto-load) or `load()` retries.
//!
//! Teardown order (17-RESEARCH Pattern 2, measured in 17-01):
//! wait for the last holder, save persisted state (expert profile), fold the
//! engine counters into [`RetiredCounters`], `WorkerPool::shutdown_and_join`,
//! `lifecycle::teardown_on_device(device, rest)` with `LoadedEngine.device`
//! moved in BY VALUE, then the release gate in force (`lifecycle::RELEASE_GATE`):
//! Gate A (`context_inactive`) runs `release_primary_context(0)` and checks the
//! primary context is inactive (else trims and logs an ERROR); Gate B
//! (`fallback`) always trims. `malloc_trim_host()` last.
//!
//! # Rules after 17-04 (for every plan that lands later)
//!
//! - state.serving\_engine no longer exists. Tests use `state.slot.as_ref().unwrap().current_for_test().expect("loaded")` (an `EngineLease`, deref to `LoadedEngine`, `.pool` is the WorkerPool); routes use `slot.acquire().await?`.
//! - Per-engine state that holds VRAM, pinned or host-tier memory, a HostRamReservation, or any `Arc` reaching a Device/Tensor goes into `LoadedEngine`, never `AppState`. Process-level state (HostRamAccountant instance, metrics, config) stays in AppState.
//! - New engine counters exposed in /metrics are added to `RetiredCounters` so they stay monotonic across reloads.
//! - New ServerConfig fields go below the owner anchor convention (add your own anchor if none exists) and must be read outside config/main (17-09 reports orphans).
//! - The orchestrator applies these rules when merging such plans after 17-04.
//!
//! Also: streaming handlers move the lease into the SSE body ([`LeasedStream`]);
//! a producer task owns only the per-request receiver and a tokenizer `Arc`,
//! never an `Arc<LoadedEngine>`. A new `LoadedEngine` field must also be added
//! to the destructuring in `teardown()` (the compiler enforces it).

use crate::autofit::AutofitReport;
use crate::error::ServerError;
use crate::state::{HostKvReport, KvBudgetReport, OffloadState, StaticModelMeta};
use crate::ServerConfig;
use crabinfer_core::serving::lifecycle::{self, LiveToken, ReleaseGate};
use crabinfer_core::serving::tokenizer_cache::CachedTokenizer;
use crabinfer_core::serving::worker_pool::WorkerPool;
use crabinfer_core::ModelInfo;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{watch, Notify};

/// How long teardown waits for the last outside holder of the engine.
const HOLDER_WAIT: Duration = Duration::from_secs(30);
/// Join budget for the engine threads.
const JOIN_TIMEOUT: Duration = Duration::from_secs(30);
/// `Retry-After` on a load that exceeded `load_timeout`.
const LOAD_RETRY_AFTER_SECS: u64 = 5;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ─── LoadedEngine ─────────────────────────────────────────────────────────

/// Everything one load created. Dropping it (in `teardown`) frees the engine.
pub struct LoadedEngine {
    pub pool: WorkerPool,
    /// The server's own Device clone; moved by value into teardown.
    pub device: candle_core::Device,
    pub model_info: ModelInfo,
    pub model_id: String,
    /// Host-only tokenizer copy (shared with `AppState.static_meta`).
    pub tokenizer: Arc<CachedTokenizer>,
    pub kv_budget: Option<KvBudgetReport>,
    /// Effective context window of the engine.
    pub max_model_len: usize,
    pub load_secs: f64,
    /// The config this engine was loaded with (after offload clamps and autofit).
    pub effective_config: ServerConfig,
    pub autofit: Option<AutofitReport>,
    /// Expert offload (Phase 14): the store holds the arena (pinned RAM) and the VRAM cache.
    pub offload: Option<OffloadState>,
    /// Host KV tier sizing (Phase 16); the tier itself lives in the workers.
    pub host_kv: Option<HostKvReport>,
    /// Capability flags of the effective engine config (23-08, /metrics).
    pub features: crate::state::ModelFeatures,
}

impl LoadedEngine {
    /// Save the expert profile (OFFL-05). `Ok(None)` without offload or without a profile path.
    pub fn save_expert_profile(&self) -> std::io::Result<Option<std::path::PathBuf>> {
        let Some(o) = self.offload.as_ref() else { return Ok(None) };
        let Some(p) = o.profile_path.as_ref() else { return Ok(None) };
        o.store.save_profile(p)?;
        Ok(Some(p.clone()))
    }

    /// The facts that stay valid across unloads.
    pub fn static_meta(&self) -> StaticModelMeta {
        StaticModelMeta {
            model_id: self.model_id.clone(),
            tokenizer: Some(self.tokenizer.clone()),
            chat_template_arch: self.model_info.architecture.clone(),
            max_model_len: self.max_model_len,
            features: self.features,
        }
    }
}

/// Builds a [`LoadedEngine`]. Blocking: called only via `spawn_blocking` or from sync `build_state`.
pub trait EngineLoader: Send + Sync + 'static {
    fn load(&self, cfg: &ServerConfig) -> Result<LoadedEngine, String>;
}

// ─── Phase, options, outcomes ─────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotPhase {
    Unloaded,
    Loading,
    Ready,
    Draining,
    Unloading,
}

impl SlotPhase {
    pub const ALL: [SlotPhase; 5] =
        [SlotPhase::Unloaded, SlotPhase::Loading, SlotPhase::Ready, SlotPhase::Draining, SlotPhase::Unloading];

    pub fn name(&self) -> &'static str {
        match self {
            SlotPhase::Unloaded => "unloaded",
            SlotPhase::Loading => "loading",
            SlotPhase::Ready => "ready",
            SlotPhase::Draining => "draining",
            SlotPhase::Unloading => "unloading",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SlotOptions {
    /// Requests against an unloaded slot trigger a load (default true).
    pub auto_load: bool,
    /// Start without loading (default false; 17-10).
    pub lazy: bool,
    /// Bound on a request's wait for a load (default 300 s); then 503 + Retry-After.
    pub load_timeout: Duration,
    /// Unload after this long without requests (default None; 17-10).
    pub idle_unload: Option<Duration>,
}

impl Default for SlotOptions {
    fn default() -> Self {
        Self { auto_load: true, lazy: false, load_timeout: Duration::from_secs(300), idle_unload: None }
    }
}

impl SlotOptions {
    pub fn from_config(cfg: &ServerConfig) -> SlotOptions {
        let _ = cfg;
        // [17-10 lifecycle]
        SlotOptions {
            auto_load: cfg.auto_load,
            lazy: cfg.lazy,
            load_timeout: Duration::from_secs(cfg.load_timeout_secs.max(1)),
            idle_unload: cfg.idle_unload_secs.filter(|&s| s > 0).map(Duration::from_secs),
        }
    }
}

// ─── Lifecycle flags (17-10) ──────────────────────────────────────────────

/// Default `--load-timeout` in seconds.
pub const DEFAULT_LOAD_TIMEOUT_SECS: u64 = 300;

/// `--lazy`, `--idle-unload`, `--load-timeout` and `--no-auto-load` (shared
/// by `crabinfer-server` and `crabinfer serve`; flattened into both CLIs).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct LifecycleArgs {
    /// Start without loading the model (no GPU use at startup); the first
    /// request or POST /load loads it. Requires --serving
    #[arg(long)]
    pub lazy: bool,

    /// Unload the model after SECS without requests (frees VRAM and pinned
    /// RAM; the next request reloads it). 0 = off. Requires --serving
    #[arg(long, value_name = "SECS")]
    pub idle_unload: Option<u64>,

    /// Longest a request waits for a model load before 503 + Retry-After (default 300)
    #[arg(long, value_name = "SECS")]
    pub load_timeout: Option<u64>,

    /// Do not load the model on request: requests against an unloaded model
    /// get 503 until POST /load. Requires --serving
    #[arg(long)]
    pub no_auto_load: bool,
}

impl LifecycleArgs {
    /// `CliOverrides.lazy` (None when the flag is absent).
    pub fn lazy_override(&self) -> Option<bool> {
        self.lazy.then_some(true)
    }

    /// `CliOverrides.auto_load` (Some(false) when `--no-auto-load` is passed).
    pub fn auto_load_override(&self) -> Option<bool> {
        self.no_auto_load.then_some(false)
    }
}

fn env_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Env overrides: `CRABINFER_LAZY`, `CRABINFER_IDLE_UNLOAD`,
/// `CRABINFER_LOAD_TIMEOUT`, `CRABINFER_AUTO_LOAD` (`get` reads a variable).
pub fn apply_lifecycle_env(cfg: &mut ServerConfig, get: impl Fn(&str) -> Option<String>) {
    if let Some(v) = get("CRABINFER_LAZY") {
        match env_bool(&v) {
            Some(b) => cfg.lazy = b,
            None => tracing::warn!("ignoring invalid CRABINFER_LAZY={v:?} (expected true/false)"),
        }
    }
    if let Some(v) = get("CRABINFER_IDLE_UNLOAD") {
        match v.trim().parse::<u64>() {
            Ok(n) => cfg.idle_unload_secs = (n > 0).then_some(n),
            Err(_) => tracing::warn!("ignoring invalid CRABINFER_IDLE_UNLOAD={v:?} (expected seconds)"),
        }
    }
    if let Some(v) = get("CRABINFER_LOAD_TIMEOUT") {
        match v.trim().parse::<u64>() {
            Ok(n) => cfg.load_timeout_secs = n,
            Err(_) => tracing::warn!("ignoring invalid CRABINFER_LOAD_TIMEOUT={v:?} (expected seconds)"),
        }
    }
    if let Some(v) = get("CRABINFER_AUTO_LOAD") {
        match env_bool(&v) {
            Some(b) => cfg.auto_load = b,
            None => tracing::warn!("ignoring invalid CRABINFER_AUTO_LOAD={v:?} (expected true/false)"),
        }
    }
}

/// The lifecycle flags act on the serving engine slot only.
pub fn validate_lifecycle_flags(cfg: &ServerConfig) -> Result<(), String> {
    if cfg.serving {
        return Ok(());
    }
    if cfg.lazy {
        return Err("--lazy requires --serving".into());
    }
    if cfg.idle_unload_secs.is_some_and(|s| s > 0) {
        return Err("--idle-unload requires --serving".into());
    }
    if !cfg.auto_load {
        return Err("--no-auto-load requires --serving".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnloadReason {
    Api,
    Idle,
    Shutdown,
}

impl UnloadReason {
    pub fn label(&self) -> &'static str {
        match self {
            UnloadReason::Api => "api",
            UnloadReason::Idle => "idle",
            UnloadReason::Shutdown => "shutdown",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadOutcome {
    pub already_loaded: bool,
    pub load_secs: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnloadOutcome {
    pub already_unloaded: bool,
    pub teardown_secs: f64,
    pub engines_live_after: usize,
    pub cuda_context_active: Option<bool>,
    pub pinned_host_bytes: u64,
    /// `RELEASE_GATE.name()`: "context_inactive" | "fallback".
    pub gate: &'static str,
    pub gate_ok: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SlotCounters {
    pub loads_total: u64,
    pub unloads_api: u64,
    pub unloads_idle: u64,
    pub unloads_shutdown: u64,
    pub last_load_secs: f64,
    pub last_teardown_secs: f64,
    /// Gate verdict of the last unload (None before the first unload).
    pub last_gate_ok: Option<bool>,
}

// ─── Retired counters ─────────────────────────────────────────────────────

/// Every engine counter exposed in /metrics (17-04). Gauges inside the
/// snapshots are zeroed when folded into [`RetiredCounters`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineCounterSnapshot {
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub prefix_hit_tokens: u64,
    pub graph_replays: u64,
    pub prompt_tokens_computed: u64,
    /// Sequences preempted (blocks freed, recomputed on readmission; 20-03).
    pub preemptions: u64,
    pub guided_hits: u64,
    pub guided_misses: u64,
    pub guided_evictions: u64,
    pub spec: crabinfer_core::serving::draft::SpecMetricsSnapshot,
    pub moe: crabinfer_core::serving::engine_loop::MoeMetricsSnapshot,
    pub host_kv: crabinfer_core::serving::host_kv::HostKvStatsSnapshot,
    /// Expert offload store counters (17-11; zeros without offload).
    pub offload: crabinfer_core::serving::expert_offload::OffloadStatsSnapshot,
}

impl EngineCounterSnapshot {
    /// Pool counters plus the expert offload store counters.
    pub fn of_loaded(e: &LoadedEngine) -> Self {
        let mut s = Self::of(&e.pool);
        if let Some(o) = e.offload.as_ref() {
            s.offload = o.store.stats();
        }
        s
    }

    pub fn of(pool: &WorkerPool) -> Self {
        let gc = pool.guided_cache_stats();
        Self {
            prefix_hits: pool.prefix_cache_hits(),
            prefix_misses: pool.prefix_cache_misses(),
            prefix_hit_tokens: pool.prefix_cache_hit_tokens(),
            graph_replays: pool.cuda_graph_replays(),
            prompt_tokens_computed: pool.prompt_tokens_computed(),
            preemptions: pool.preemptions_total(),
            guided_hits: gc.hits,
            guided_misses: gc.misses,
            guided_evictions: gc.evictions,
            spec: pool.spec_metrics(),
            moe: pool.moe_metrics(),
            host_kv: pool.host_kv_stats().unwrap_or_default(),
            offload: Default::default(),
        }
    }

    /// Counters only: the gauge fields of the nested snapshots are zeroed.
    pub fn counters_only(mut self) -> Self {
        self.spec.mtp_enabled = false;
        self.moe.distinct_experts_milli = 0;
        self.moe.distinct_experts_max = 0;
        let h = &mut self.host_kv;
        h.bytes_used = 0;
        h.capacity_bytes = 0;
        h.entries = 0;
        h.pinned_tokens = 0;
        h.budget_bytes = 0;
        self
    }

    /// `self + o` (counters add; MoE gauges take the max, host-tier gauges add).
    pub fn plus(&self, o: &Self) -> Self {
        let mut host_kv = self.host_kv.clone();
        host_kv.merge(&o.host_kv);
        Self {
            prefix_hits: self.prefix_hits + o.prefix_hits,
            prefix_misses: self.prefix_misses + o.prefix_misses,
            prefix_hit_tokens: self.prefix_hit_tokens + o.prefix_hit_tokens,
            graph_replays: self.graph_replays + o.graph_replays,
            prompt_tokens_computed: self.prompt_tokens_computed + o.prompt_tokens_computed,
            preemptions: self.preemptions + o.preemptions,
            guided_hits: self.guided_hits + o.guided_hits,
            guided_misses: self.guided_misses + o.guided_misses,
            guided_evictions: self.guided_evictions + o.guided_evictions,
            spec: self.spec + o.spec,
            moe: self.moe.merge(o.moe),
            host_kv,
            offload: {
                let (a, b) = (&self.offload, &o.offload);
                crabinfer_core::serving::expert_offload::OffloadStatsSnapshot {
                    hits: a.hits + b.hits,
                    misses: a.misses + b.misses,
                    cpu_experts: a.cpu_experts + b.cpu_experts,
                    cpu_token_rows: a.cpu_token_rows + b.cpu_token_rows,
                    pcie_bytes: a.pcie_bytes + b.pcie_bytes,
                    steps: a.steps + b.steps,
                    layers_overlapped: a.layers_overlapped + b.layers_overlapped,
                    tokens: a.tokens + b.tokens,
                    swaps: a.swaps + b.swaps,
                    prefetch_issued: a.prefetch_issued + b.prefetch_issued,
                    prefetch_used: a.prefetch_used + b.prefetch_used,
                }
            },
        }
    }
}

/// Engine counters of unloaded engines, so /metrics reports `retired + live`
/// and stays monotonic across reloads (Pitfall 4).
#[derive(Default)]
pub struct RetiredCounters {
    inner: Mutex<EngineCounterSnapshot>,
}

impl RetiredCounters {
    pub fn snapshot(&self) -> EngineCounterSnapshot {
        lock(&self.inner).clone()
    }

    /// Fold an engine's final counters in (gauges dropped).
    pub fn fold(&self, live: &EngineCounterSnapshot) {
        let mut g = lock(&self.inner);
        *g = g.plus(&live.clone().counters_only());
    }

    /// `retired + live` (live None = unloaded).
    pub fn total_with(&self, live: Option<&EngineCounterSnapshot>) -> EngineCounterSnapshot {
        let r = self.snapshot();
        match live {
            Some(l) => r.plus(l),
            None => r,
        }
    }
}

// ─── Leases ───────────────────────────────────────────────────────────────

struct Activity {
    active: AtomicUsize,
    drained: Notify,
    last_done: Mutex<Instant>,
}

/// An admitted request's hold on the engine. Dropping it ends the request
/// for drain purposes and sets `last_done`.
pub struct EngineLease {
    engine: Arc<LoadedEngine>,
    activity: Arc<Activity>,
}

impl std::ops::Deref for EngineLease {
    type Target = LoadedEngine;
    fn deref(&self) -> &LoadedEngine {
        &self.engine
    }
}

impl Drop for EngineLease {
    fn drop(&mut self) {
        *lock(&self.activity.last_done) = Instant::now();
        if self.activity.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.activity.drained.notify_waiters();
        }
    }
}

/// An SSE body stream that owns the request's lease, so the lease drops
/// exactly when the body drops (stream end or client disconnect).
pub struct LeasedStream<S> {
    inner: S,
    _lease: Option<EngineLease>,
}

impl<S> LeasedStream<S> {
    pub fn new(inner: S, lease: Option<EngineLease>) -> Self {
        Self { inner, _lease: lease }
    }
}

impl<S: tokio_stream::Stream + Unpin> tokio_stream::Stream for LeasedStream<S> {
    type Item = S::Item;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<S::Item>> {
        std::pin::Pin::new(&mut self.inner).poll_next(cx)
    }
}

/// What a streaming producer task keeps after submit: the host tokenizer
/// (never the engine). `decode` matches `WorkerPool::decode` (special tokens skipped).
#[derive(Clone)]
pub struct Detokenizer(pub Arc<CachedTokenizer>);

impl Detokenizer {
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.0.decode(ids, true).map_err(|e| e.to_string())
    }
}

impl EngineLease {
    pub fn detokenizer(&self) -> Detokenizer {
        Detokenizer(self.engine.tokenizer.clone())
    }
}

/// SSE body type of the streaming routes: the event receiver plus the lease.
pub type SseBody = LeasedStream<
    tokio_stream::wrappers::ReceiverStream<Result<axum::response::sse::Event, std::convert::Infallible>>,
>;

// ─── The slot ─────────────────────────────────────────────────────────────

struct Inner {
    phase: SlotPhase,
    engine: Option<Arc<LoadedEngine>>,
    last_error: Option<String>,
    /// Generation of the last load that failed.
    failed_gen: u64,
}

pub struct EngineSlot {
    cfg: ServerConfig,
    opts: SlotOptions,
    loader: Arc<dyn EngineLoader>,
    me: Weak<EngineSlot>,
    inner: RwLock<Inner>,
    /// Serializes load and unload (single flight).
    transition: tokio::sync::Mutex<()>,
    phase_tx: watch::Sender<SlotPhase>,
    activity: Arc<Activity>,
    load_gen: AtomicU64,
    tokens: Mutex<Vec<Weak<LiveToken>>>,
    /// Set by a shutdown unload: no more admissions or loads.
    closed: AtomicBool,
    loads_total: AtomicU64,
    unloads_api: AtomicU64,
    unloads_idle: AtomicU64,
    unloads_shutdown: AtomicU64,
    last_load_secs: AtomicU64,
    last_teardown_secs: AtomicU64,
    /// 0 = none, 1 = false, 2 = true.
    last_gate_ok: AtomicU8,
    last_unload: Mutex<Option<UnloadOutcome>>,
    retired: RetiredCounters,
    /// The idle watcher was spawned (17-10).
    watcher: AtomicBool,
}

fn f64_bits(v: f64) -> u64 {
    v.to_bits()
}

impl EngineSlot {
    pub fn new(cfg: ServerConfig, opts: SlotOptions, loader: Arc<dyn EngineLoader>) -> Arc<EngineSlot> {
        let (phase_tx, _) = watch::channel(SlotPhase::Unloaded);
        Arc::new_cyclic(|me| EngineSlot {
            cfg,
            opts,
            loader,
            me: me.clone(),
            inner: RwLock::new(Inner { phase: SlotPhase::Unloaded, engine: None, last_error: None, failed_gen: 0 }),
            transition: tokio::sync::Mutex::new(()),
            phase_tx,
            activity: Arc::new(Activity {
                active: AtomicUsize::new(0),
                drained: Notify::new(),
                last_done: Mutex::new(Instant::now()),
            }),
            load_gen: AtomicU64::new(0),
            tokens: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
            loads_total: AtomicU64::new(0),
            unloads_api: AtomicU64::new(0),
            unloads_idle: AtomicU64::new(0),
            unloads_shutdown: AtomicU64::new(0),
            last_load_secs: AtomicU64::new(f64_bits(0.0)),
            last_teardown_secs: AtomicU64::new(f64_bits(0.0)),
            last_gate_ok: AtomicU8::new(0),
            last_unload: Mutex::new(None),
            retired: RetiredCounters::default(),
            watcher: AtomicBool::new(false),
        })
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    fn set_phase(&self, g: &mut Inner, p: SlotPhase) {
        g.phase = p;
        self.phase_tx.send_replace(p);
    }

    /// Install an engine loaded on the calling thread (build_state's eager
    /// path). Sets Ready, `last_done = now`, `loads_total += 1`.
    pub fn install_loaded(&self, e: LoadedEngine) {
        let mut g = self.write();
        debug_assert!(g.engine.is_none(), "install_loaded over a loaded engine");
        *lock(&self.tokens) = e.pool.live_tokens();
        self.last_load_secs.store(f64_bits(e.load_secs), Ordering::Relaxed);
        g.engine = Some(Arc::new(e));
        g.last_error = None;
        self.loads_total.fetch_add(1, Ordering::Relaxed);
        *lock(&self.activity.last_done) = Instant::now();
        self.set_phase(&mut g, SlotPhase::Ready);
    }

    /// Admit a request if Ready (no waiting, no load).
    pub fn try_admit(&self) -> Option<EngineLease> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }
        self.admit()
    }

    fn admit(&self) -> Option<EngineLease> {
        let g = self.read();
        if g.phase != SlotPhase::Ready {
            return None;
        }
        let engine = g.engine.as_ref()?.clone();
        // Under the read lock: the unloader checks `active` under the write lock.
        self.activity.active.fetch_add(1, Ordering::AcqRel);
        Some(EngineLease { engine, activity: self.activity.clone() })
    }

    /// Lease the engine, loading it first when unloaded and auto-load is on.
    /// Waits are bounded by `load_timeout` (then 503 + Retry-After).
    pub async fn acquire(&self) -> Result<EngineLease, ServerError> {
        self.spawn_background();
        let deadline = tokio::time::Instant::now() + self.opts.load_timeout;
        loop {
            if let Some(l) = self.try_admit() {
                return Ok(l);
            }
            if self.closed.load(Ordering::Acquire) {
                return Err(ServerError::service_unavailable("server is shutting down"));
            }
            match self.phase() {
                SlotPhase::Ready => tokio::task::yield_now().await,
                SlotPhase::Unloaded => {
                    if !self.opts.auto_load {
                        return Err(ServerError::service_unavailable("model is unloaded; POST /load to load it"));
                    }
                    let gen = self.start_load();
                    self.wait_load(gen, deadline).await?;
                }
                SlotPhase::Loading => {
                    let gen = self.load_gen.load(Ordering::Acquire);
                    self.wait_load(gen, deadline).await?;
                }
                p @ (SlotPhase::Draining | SlotPhase::Unloading) => self.wait_phase_change(p, deadline).await?,
            }
        }
    }

    /// Start a background load if Unloaded; returns the generation of the
    /// load in flight.
    fn start_load(&self) -> u64 {
        let mut g = self.write();
        if g.phase != SlotPhase::Unloaded {
            return self.load_gen.load(Ordering::Acquire);
        }
        let gen = self.load_gen.fetch_add(1, Ordering::AcqRel) + 1;
        self.set_phase(&mut g, SlotPhase::Loading);
        drop(g);
        let me = self.me.upgrade().expect("EngineSlot alive");
        tokio::spawn(async move { me.run_load(gen).await });
        gen
    }

    async fn run_load(self: Arc<Self>, gen: u64) {
        let _t = self.transition.lock().await;
        let cfg = self.cfg.clone();
        let loader = self.loader.clone();
        let t0 = Instant::now();
        tracing::info!("engine slot: loading {}", cfg.model_path);
        let res = tokio::task::spawn_blocking(move || loader.load(&cfg))
            .await
            .map_err(|e| format!("model load task failed: {e}"))
            .and_then(|r| r);
        match res {
            Ok(mut e) => {
                if e.load_secs <= 0.0 {
                    e.load_secs = t0.elapsed().as_secs_f64();
                }
                tracing::info!("engine slot: loaded in {:.2}s", e.load_secs);
                self.install_loaded(e);
            }
            Err(msg) => {
                tracing::error!("engine slot: load failed: {msg}");
                let mut g = self.write();
                g.last_error = Some(msg);
                g.failed_gen = gen;
                self.set_phase(&mut g, SlotPhase::Unloaded);
            }
        }
    }

    /// Wait until the load of generation `gen` is over. Err: the load failed
    /// (500) or the deadline passed (503 + Retry-After; the load continues).
    async fn wait_load(&self, gen: u64, deadline: tokio::time::Instant) -> Result<(), ServerError> {
        let mut rx = self.phase_tx.subscribe();
        let waited = tokio::time::timeout_at(deadline, rx.wait_for(|p| *p != SlotPhase::Loading)).await;
        if waited.is_err() {
            return Err(ServerError::service_unavailable_retry(
                format!("model is still loading after {:?}; retry later", self.opts.load_timeout),
                LOAD_RETRY_AFTER_SECS,
            ));
        }
        let g = self.read();
        if g.phase == SlotPhase::Unloaded && g.failed_gen == gen {
            return Err(ServerError::internal(format!(
                "model load failed: {}",
                g.last_error.as_deref().unwrap_or("unknown error")
            )));
        }
        Ok(())
    }

    async fn wait_phase_change(&self, from: SlotPhase, deadline: tokio::time::Instant) -> Result<(), ServerError> {
        let mut rx = self.phase_tx.subscribe();
        let changed = tokio::time::timeout_at(deadline, rx.wait_for(|p| *p != from)).await.is_ok();
        match changed {
            true => Ok(()),
            false => Err(ServerError::service_unavailable_retry(
                format!("model is {}; retry later", from.name()),
                LOAD_RETRY_AFTER_SECS,
            )),
        }
    }

    /// Load the engine (idempotent; joins a load in flight).
    pub async fn load(&self) -> Result<LoadOutcome, ServerError> {
        self.spawn_background();
        let deadline = tokio::time::Instant::now() + self.opts.load_timeout;
        let mut first = true;
        loop {
            if self.closed.load(Ordering::Acquire) {
                return Err(ServerError::service_unavailable("server is shutting down"));
            }
            match self.phase() {
                SlotPhase::Ready => {
                    return Ok(LoadOutcome { already_loaded: first, load_secs: self.counters().last_load_secs });
                }
                SlotPhase::Unloaded => {
                    let gen = self.start_load();
                    self.wait_load(gen, deadline).await?;
                }
                SlotPhase::Loading => {
                    let gen = self.load_gen.load(Ordering::Acquire);
                    self.wait_load(gen, deadline).await?;
                }
                p @ (SlotPhase::Draining | SlotPhase::Unloading) => self.wait_phase_change(p, deadline).await?,
            }
            first = false;
        }
    }

    /// Unload the engine. Without `wait`, 409 while a lease is held; with
    /// `wait`, drain up to that long (then 409 and back to Ready). A
    /// `Shutdown` unload closes the slot and forces the teardown after the wait.
    pub async fn unload(&self, wait: Option<Duration>, reason: UnloadReason) -> Result<UnloadOutcome, ServerError> {
        self.unload_impl(wait, reason, None).await
    }

    /// `unload`, or with `idle = Some(d)` the idle watcher's unload: it goes
    /// ahead only if, under the transition lock and the slot write lock, the
    /// slot is Ready, no lease is held, nothing waits in the engine and the
    /// last completion (or load) is at least `d` old (Pitfall 6). Otherwise
    /// `Err(conflict("not idle"))`, which the watcher ignores.
    async fn unload_impl(
        &self,
        wait: Option<Duration>,
        reason: UnloadReason,
        idle: Option<Duration>,
    ) -> Result<UnloadOutcome, ServerError> {
        if idle.is_some() && self.phase() != SlotPhase::Ready {
            return Err(ServerError::conflict("not idle"));
        }
        let shutdown = reason == UnloadReason::Shutdown;
        if shutdown {
            self.closed.store(true, Ordering::Release);
        }
        let _t = loop {
            let t = self.transition.lock().await;
            if self.phase() != SlotPhase::Loading {
                break t;
            }
            // A load was started but has not taken the transition lock yet.
            drop(t);
            let mut rx = self.phase_tx.subscribe();
            let _ = rx.wait_for(|p| *p != SlotPhase::Loading).await;
        };
        {
            let mut g = self.write();
            match g.phase {
                SlotPhase::Unloaded if idle.is_some() => return Err(ServerError::conflict("not idle")),
                SlotPhase::Unloaded => {
                    return Ok(UnloadOutcome {
                        already_unloaded: true,
                        teardown_secs: 0.0,
                        engines_live_after: self.engines_live(),
                        cuda_context_active: lifecycle::cuda_primary_ctx_active(0),
                        pinned_host_bytes: crabinfer_core::serving::swap::PinnedAccountant::global().bytes(),
                        gate: lifecycle::RELEASE_GATE.name(),
                        gate_ok: true,
                    });
                }
                SlotPhase::Ready => {
                    let n = self.active();
                    if let Some(idle) = idle {
                        let waiting = g.engine.as_ref().map_or(0, |e| e.pool.num_waiting());
                        if n > 0 || waiting > 0 || self.last_done().elapsed() < idle {
                            return Err(ServerError::conflict("not idle"));
                        }
                    }
                    if n > 0 && wait.is_none() && !shutdown {
                        return Err(ServerError::conflict(format!("{n} request(s) active")));
                    }
                    self.set_phase(&mut g, SlotPhase::Draining);
                }
                _ if idle.is_some() => return Err(ServerError::conflict("not idle")),
                p => return Err(ServerError::internal(format!("unload: unexpected slot state {}", p.name()))),
            }
        }
        let limit = wait.unwrap_or(if shutdown { Duration::from_secs(30) } else { Duration::ZERO });
        if !self.wait_drained(limit).await {
            let n = self.active();
            if shutdown {
                tracing::warn!("shutdown: {n} request(s) still active after {limit:?}; forcing the unload");
            } else {
                let mut g = self.write();
                self.set_phase(&mut g, SlotPhase::Ready);
                return Err(ServerError::conflict(format!("{n} request(s) active")));
            }
        }
        let engine = {
            let mut g = self.write();
            self.set_phase(&mut g, SlotPhase::Unloading);
            g.engine.take()
        };
        let Some(engine) = engine else {
            let mut g = self.write();
            self.set_phase(&mut g, SlotPhase::Unloaded);
            return Err(ServerError::internal("unload: Ready slot without an engine"));
        };
        self.retired.fold(&EngineCounterSnapshot::of_loaded(&engine));
        if shutdown && self.active() > 0 {
            // Forced: stop the workers so streams end and their leases drop.
            engine.pool.shutdown();
        }
        tracing::info!("engine slot: unloading ({})", reason.label());
        let gate = lifecycle::RELEASE_GATE;
        let rep = match tokio::task::spawn_blocking(move || teardown(engine, gate)).await {
            Ok(r) => r,
            Err(e) => {
                tracing::error!("engine teardown task failed: {e}");
                TeardownResult { secs: 0.0, cuda_context_active: lifecycle::cuda_primary_ctx_active(0), gate_ok: false }
            }
        };
        let out = UnloadOutcome {
            already_unloaded: false,
            teardown_secs: rep.secs,
            engines_live_after: self.engines_live(),
            cuda_context_active: rep.cuda_context_active,
            pinned_host_bytes: crabinfer_core::serving::swap::PinnedAccountant::global().bytes(),
            gate: gate.name(),
            gate_ok: rep.gate_ok,
        };
        match reason {
            UnloadReason::Api => &self.unloads_api,
            UnloadReason::Idle => &self.unloads_idle,
            UnloadReason::Shutdown => &self.unloads_shutdown,
        }
        .fetch_add(1, Ordering::Relaxed);
        self.last_teardown_secs.store(f64_bits(out.teardown_secs), Ordering::Relaxed);
        self.last_gate_ok.store(if out.gate_ok { 2 } else { 1 }, Ordering::Relaxed);
        *lock(&self.last_unload) = Some(out.clone());
        tracing::info!(
            "engine slot: unloaded in {:.3}s (engines_live {}, cuda_context_active {:?}, pinned {} B, gate {} ok={})",
            out.teardown_secs,
            out.engines_live_after,
            out.cuda_context_active,
            out.pinned_host_bytes,
            out.gate,
            out.gate_ok
        );
        let mut g = self.write();
        self.set_phase(&mut g, SlotPhase::Unloaded);
        Ok(out)
    }

    /// Wait up to `limit` for `active == 0`.
    async fn wait_drained(&self, limit: Duration) -> bool {
        let until = tokio::time::Instant::now() + limit;
        loop {
            let n = self.activity.drained.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.active() == 0 {
                return true;
            }
            if tokio::time::timeout_at(until, n).await.is_err() {
                return self.active() == 0;
            }
        }
    }

    /// Start the slot's background tasks (the idle-unload watcher) once, on
    /// the current Tokio runtime. A no-op without `idle_unload`, outside a
    /// runtime, or when already started. Called by `build_state`, `acquire`
    /// and `load`, so the first async entry point starts it.
    pub fn spawn_background(&self) {
        let Some(idle) = self.opts.idle_unload else { return };
        let Ok(rt) = tokio::runtime::Handle::try_current() else { return };
        if self.watcher.swap(true, Ordering::AcqRel) {
            return;
        }
        let me = self.me.clone();
        rt.spawn(idle_watch(me, idle));
    }

    /// Cheap lock-free pre-check of the idle rule (re-checked under the locks).
    fn idle_due(&self, idle: Duration) -> bool {
        self.phase() == SlotPhase::Ready
            && self.active() == 0
            && self.last_done().elapsed() >= idle
            && self.peek(|e| e.pool.num_waiting()).unwrap_or(0) == 0
    }

    pub fn phase(&self) -> SlotPhase {
        self.read().phase
    }

    /// Leases currently held.
    pub fn active(&self) -> usize {
        self.activity.active.load(Ordering::Acquire)
    }

    /// When the last request finished (or the last load completed, if later).
    pub fn last_done(&self) -> Instant {
        *lock(&self.activity.last_done)
    }

    pub fn last_error(&self) -> Option<String> {
        self.read().last_error.clone()
    }

    /// Engines of this slot still alive (live tokens of the current or last engine).
    pub fn engines_live(&self) -> usize {
        lock(&self.tokens).iter().filter(|t| t.strong_count() > 0).count()
    }

    /// Read the loaded engine without admission (health/metrics). None unless Ready-ish.
    pub fn peek<R>(&self, f: impl FnOnce(&LoadedEngine) -> R) -> Option<R> {
        let g = self.read();
        g.engine.as_deref().map(f)
    }

    pub fn counters(&self) -> SlotCounters {
        SlotCounters {
            loads_total: self.loads_total.load(Ordering::Relaxed),
            unloads_api: self.unloads_api.load(Ordering::Relaxed),
            unloads_idle: self.unloads_idle.load(Ordering::Relaxed),
            unloads_shutdown: self.unloads_shutdown.load(Ordering::Relaxed),
            last_load_secs: f64::from_bits(self.last_load_secs.load(Ordering::Relaxed)),
            last_teardown_secs: f64::from_bits(self.last_teardown_secs.load(Ordering::Relaxed)),
            last_gate_ok: match self.last_gate_ok.load(Ordering::Relaxed) {
                0 => None,
                v => Some(v == 2),
            },
        }
    }

    /// Outcome of the last real unload.
    pub fn last_unload(&self) -> Option<UnloadOutcome> {
        lock(&self.last_unload).clone()
    }

    pub fn retired(&self) -> &RetiredCounters {
        &self.retired
    }

    /// Tests: a lease on the current engine, if Ready.
    pub fn current_for_test(&self) -> Option<EngineLease> {
        self.admit()
    }

    pub fn subscribe(&self) -> watch::Receiver<SlotPhase> {
        self.phase_tx.subscribe()
    }

    pub fn options(&self) -> &SlotOptions {
        &self.opts
    }

    /// The config loads use.
    pub fn config(&self) -> &ServerConfig {
        &self.cfg
    }
}

// ─── Idle watcher (17-10) ─────────────────────────────────────────────────

/// Tick of the idle watcher: `idle / 4`, between 50 ms and 1 s.
fn idle_tick(idle: Duration) -> Duration {
    (idle / 4).clamp(Duration::from_millis(50), Duration::from_secs(1))
}

/// Unloads the slot after `idle` without requests. Holds only a `Weak`, so
/// it exits once the slot is dropped (or closed by a shutdown unload).
async fn idle_watch(slot: Weak<EngineSlot>, idle: Duration) {
    let tick = idle_tick(idle);
    tracing::info!("engine slot: idle unload after {idle:?} without requests");
    loop {
        tokio::time::sleep(tick).await;
        let Some(s) = slot.upgrade() else { return };
        if s.closed.load(Ordering::Acquire) {
            return;
        }
        if !s.idle_due(idle) {
            continue;
        }
        match s.unload_impl(None, UnloadReason::Idle, Some(idle)).await {
            Ok(o) => tracing::info!(
                "engine slot: idle unload after {idle:?} (teardown {:.3}s, gate_ok {})",
                o.teardown_secs,
                o.gate_ok
            ),
            Err(e) => tracing::debug!("engine slot: idle unload skipped: {}", e.message),
        }
    }
}

// ─── Teardown ─────────────────────────────────────────────────────────────

struct TeardownResult {
    secs: f64,
    cuda_context_active: Option<bool>,
    gate_ok: bool,
}

/// Blocking teardown (Pattern 2 order). Runs in `spawn_blocking`.
fn teardown(loaded: Arc<LoadedEngine>, gate: ReleaseGate) -> TeardownResult {
    let t0 = Instant::now();
    let wait_until = t0 + HOLDER_WAIT;
    while Arc::strong_count(&loaded) > 1 && Instant::now() < wait_until {
        std::thread::sleep(Duration::from_millis(2));
    }
    let loaded = match Arc::try_unwrap(loaded) {
        Ok(l) => l,
        Err(arc) => {
            tracing::error!(
                "unload: {} holder(s) of the engine still alive after {HOLDER_WAIT:?}; workers stopped, device not released (lifecycle::engines_live = {})",
                Arc::strong_count(&arc) - 1,
                lifecycle::engines_live()
            );
            arc.pool.shutdown();
            drop(arc);
            return TeardownResult {
                secs: t0.elapsed().as_secs_f64(),
                cuda_context_active: lifecycle::cuda_primary_ctx_active(0),
                gate_ok: false,
            };
        }
    };
    // 1. Persisted state.
    match loaded.save_expert_profile() {
        Ok(Some(p)) => tracing::info!("expert profile saved to {}", p.display()),
        Ok(None) => {}
        Err(e) => tracing::warn!("expert profile save failed: {e}"),
    }
    let is_cuda = loaded.device.is_cuda();
    // 2. Destructure: every field is named so a new one cannot be forgotten.
    let LoadedEngine {
        pool,
        device,
        model_info,
        model_id,
        tokenizer,
        kv_budget,
        max_model_len,
        load_secs,
        effective_config,
        autofit,
        offload,
        host_kv,
        features,
    } = loaded;
    let rest = (model_info, model_id, tokenizer, kv_budget, max_model_len, load_secs, effective_config, autofit, offload, host_kv, features);
    // 3. Join the engine threads (the engines drop on their own threads).
    if let Err(e) = pool.shutdown_and_join(JOIN_TIMEOUT) {
        tracing::error!("unload: engine join failed: {e}");
    }
    // 4. Drop the rest, then the device, with the context bound.
    if let Err(e) = lifecycle::teardown_on_device(device, rest) {
        tracing::warn!("unload: teardown_on_device: {e}");
    }
    // 5. Release gate in force.
    let (ctx, gate_ok) = if is_cuda {
        match gate {
            ReleaseGate::ContextInactive => {
                if let Err(e) = lifecycle::release_primary_context(0) {
                    tracing::warn!("unload: release_primary_context: {e}");
                }
                let ctx = lifecycle::cuda_primary_ctx_active(0);
                let ok = ctx != Some(true);
                if !ok {
                    let _ = lifecycle::trim_device_memory(0);
                    tracing::error!(
                        "unload: CUDA primary context still active after teardown (lifecycle::engines_live = {}); trimmed device memory",
                        lifecycle::engines_live()
                    );
                }
                (ctx, ok)
            }
            ReleaseGate::Fallback => {
                if let Err(e) = lifecycle::trim_device_memory(0) {
                    tracing::warn!("unload: trim_device_memory: {e}");
                }
                (lifecycle::cuda_primary_ctx_active(0), true)
            }
        }
    } else {
        // A CPU engine held no context; the probe is reported as is.
        (lifecycle::cuda_primary_ctx_active(0), true)
    };
    // 6. Return freed heap to the OS.
    lifecycle::malloc_trim_host();
    TeardownResult { secs: t0.elapsed().as_secs_f64(), cuda_context_active: ctx, gate_ok }
}

#[cfg(test)]
mod tests;
