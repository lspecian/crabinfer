use crabinfer_core::engine::CrabInferEngine;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;

/// Shared application state.
///
/// Process-level only (17-04): the serving engine and everything that holds
/// VRAM, pinned/host-tier memory or a Device lives in
/// [`LoadedEngine`](crate::engine_slot::LoadedEngine) behind `slot`.
pub struct AppState {
    /// Legacy single-request engine (used when `slot` is None).
    pub engine: Option<Arc<CrabInferEngine>>,
    /// Serializes legacy inference requests.
    pub inference_lock: Mutex<()>,
    /// The serving engine slot (Some in `--serving` mode). Routes lease the
    /// engine with `slot.acquire().await?`.
    pub slot: Option<Arc<crate::engine_slot::EngineSlot>>,
    /// Model facts kept across unloads (model id, tokenizer, chat arch, context).
    pub static_meta: std::sync::RwLock<Option<StaticModelMeta>>,
    /// Server start time (unix epoch seconds)
    pub created_at: u64,
    /// Metrics counters
    pub metrics: ServerMetrics,
    /// Optional chat template override (architecture name or file path).
    pub chat_template: Option<String>,
    /// Strip volatile agent billing header lines from system prompts.
    pub normalize_agent_headers: bool,
    /// Per-request generation timeout (`--request-timeout-secs`); `None` =
    /// no timeout.
    pub request_timeout: Option<std::time::Duration>,
    /// This server's host RAM accountant (16-05). The expert arena and every
    /// worker's host KV tier reserve from it; `/metrics` renders its snapshot.
    /// `HostRamAccountant::global()` is only the process default.
    pub host_ram: Arc<crabinfer_core::serving::host_ram::HostRamAccountant>,
    /// Memoized system-prefix tokenization for the HKV-04 pin hint (16-06).
    pub system_prefix: crate::system_prefix::SystemPrefixCache,
}

impl AppState {
    fn meta<R>(&self, f: impl FnOnce(&StaticModelMeta) -> R) -> Option<R> {
        self.static_meta.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(f)
    }

    /// Model id for API responses (same in every slot state).
    pub fn model_id(&self) -> String {
        self.meta(|m| m.model_id.clone()).unwrap_or_default()
    }

    /// Model chat template architecture (before the `--chat-template` override).
    pub fn chat_arch(&self) -> String {
        self.meta(|m| m.chat_template_arch.clone()).unwrap_or_else(|| "llama".to_string())
    }

    /// Host-only tokenizer (serving mode).
    pub fn tokenizer(&self) -> Option<Arc<crabinfer_core::serving::tokenizer_cache::CachedTokenizer>> {
        self.meta(|m| m.tokenizer.clone()).flatten()
    }

    /// Effective context window (0 when unknown): the loaded engine's when
    /// loaded (it reflects --auto-fit, 17-07), else the static metadata.
    pub fn max_model_len(&self) -> usize {
        if let Some(n) = self.slot.as_ref().and_then(|s| s.peek(|e| e.max_model_len)) {
            return n;
        }
        self.meta(|m| m.max_model_len).unwrap_or(0)
    }

    /// Capability flags (23-08): the loaded engine's when loaded, else the
    /// static metadata's (defaults when neither is known).
    pub fn features(&self) -> ModelFeatures {
        if let Some(f) = self.slot.as_ref().and_then(|s| s.peek(|e| e.features)) {
            return f;
        }
        self.meta(|m| m.features).unwrap_or_default()
    }

    /// Image area cap of the loaded engine (`--max-image-pixels`, 23-13).
    pub fn max_image_pixels(&self) -> u64 {
        self.slot
            .as_ref()
            .and_then(|s| s.peek(|e| e.effective_config.max_image_pixels))
            .unwrap_or(crabinfer_core::serving::models::qwen4_vision::DEFAULT_MAX_IMAGE_PIXELS)
    }

    /// Save the expert profile (OFFL-05) of the loaded engine. `Ok(None)`
    /// when unloaded, without offload or without a profile path.
    pub fn save_expert_profile(&self) -> std::io::Result<Option<std::path::PathBuf>> {
        match self.slot.as_ref().and_then(|s| s.peek(|e| e.save_expert_profile())) {
            Some(r) => r,
            None => Ok(None),
        }
    }
}

/// Model facts that stay valid across unloads (17-04): set on the first load
/// (or, under `--lazy`, from metadata at startup) and kept while unloaded.
#[derive(Clone)]
pub struct StaticModelMeta {
    pub model_id: String,
    /// Host-only tokenizer (None in legacy mode).
    pub tokenizer: Option<Arc<crabinfer_core::serving::tokenizer_cache::CachedTokenizer>>,
    /// Chat template architecture (model metadata; `--chat-template` overrides it).
    pub chat_template_arch: String,
    pub max_model_len: usize,
    /// Capability flags of the effective engine config (23-08, /metrics).
    pub features: ModelFeatures,
}

/// Engine capability flags exposed on /metrics for every model (23-08):
/// `crabinfer_hybrid_recurrent`, `crabinfer_prefix_cache_enabled`,
/// `crabinfer_spec_enabled`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelFeatures {
    /// The model keeps recurrent state outside the paged KV cache (qwen4exp).
    pub hybrid_recurrent: bool,
    /// The engine runs with the prefix cache on.
    pub prefix_cache_enabled: bool,
    /// The engine resolves speculative decoding to anything but off.
    pub spec_enabled: bool,
    /// A vision tower is loaded: image content parts are accepted (23-13).
    /// Not a /metrics flag; exposed on /v1/models.
    pub vision: bool,
}

impl ModelFeatures {
    /// Flags implied by a (post-override) server config: prefix cache on
    /// unless `disable_prefix_cache`, spec on unless `--spec` resolves to off.
    pub fn from_config(cfg: &crate::ServerConfig, hybrid_recurrent: bool) -> Self {
        let spec_on = cfg
            .resolve_spec_mode()
            .map(|m| m != crabinfer_core::serving::draft::SpecMode::Off)
            .unwrap_or(false);
        Self { hybrid_recurrent, prefix_cache_enabled: !cfg.disable_prefix_cache, spec_enabled: spec_on, vision: false }
    }
}

/// Host KV tier sizing decided at startup (16-05), exposed via /metrics.
#[derive(Debug, Clone, Default)]
pub struct HostKvReport {
    /// Total tier budget across workers (0 = tier off).
    pub budget_bytes: u64,
    /// Budget per worker (`budget_bytes / workers`, rounded down to the 64 MiB chunk).
    pub per_worker_bytes: u64,
    /// Where the size came from: host-kv-cache-mib, swap-space, auto-default, default-off.
    pub source: String,
    /// Pinned host chunks (CUDA).
    pub pinned: bool,
    /// `host_ram.available()` when the tier was sized (after the model and arena load).
    pub available_at_sizing: u64,
}

/// Expert offload facts captured at load (Phase 14). The store is shared with
/// the model, so its counters are live.
pub struct OffloadState {
    pub store: Arc<crabinfer_core::serving::expert_offload::ExpertStore>,
    /// Effective worker count (always 1 under offload).
    pub workers: usize,
    /// Effective max concurrent sequences (max_num_seqs after the --offload-max-batch cap).
    pub max_batch: usize,
    /// Effective context window (--max-model-len, or the offload default).
    pub max_model_len: usize,
    /// Bytes the VRAM budget allowed the expert cache before the per-layer
    /// cap (OFFL-03; `crabinfer_expert_cache_budget_bytes`).
    pub cache_budget_bytes: u64,
    /// Free-VRAM floor kept after the fill (256 MiB + --vram-reserve-mib).
    pub vram_floor: u64,
    /// The startup budget table (logged at INFO).
    pub budget_table: String,
    /// Expert profile file (OFFL-05); None when the checkpoint could not be fingerprinted.
    pub profile_path: Option<std::path::PathBuf>,
    /// A matching profile was loaded at startup (`crabinfer_expert_profile_loaded`).
    pub profile_loaded: bool,
    /// Profile files rejected at startup (mismatch / corrupt).
    pub profile_rejected: u64,
}

/// KV memory budget computed at startup, exposed via /metrics.
#[derive(Debug, Clone)]
pub struct KvBudgetReport {
    pub budget_bytes: u64,
    pub bytes_per_block: u64,
    pub blocks_per_worker: u64,
    pub workers: u64,
    /// Resolved KV mode label (fp16, bf16, f32, int8, k8v4).
    pub kv_mode: String,
    /// GPU free-memory drop around the model load, before the draft model and
    /// the KV pool (weights only; 0 on CPU).
    pub weights_vram_bytes: u64,
    /// Metal `recommendedMaxWorkingSetSize` the KV budget was derived from
    /// (0 off Metal).
    pub device_working_set_bytes: u64,
}

// ─── Histogram ────────────────────────────────────────────────────────────

/// Lightweight histogram for latency tracking (no external deps).
///
/// Uses fixed Prometheus-style buckets. Thread-safe via atomics.
pub struct Histogram {
    /// Bucket upper bounds in seconds.
    bucket_bounds: &'static [f64],
    /// Cumulative counts per bucket + one for +Inf.
    bucket_counts: Vec<AtomicU64>,
    /// Sum of all observed values (stored as u64 microseconds).
    sum_us: AtomicU64,
    /// Total number of observations.
    count: AtomicU64,
}

/// Default latency buckets (in seconds): 5ms → 120s.
const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];

/// Fine-grained buckets for inter-token latency (in seconds): 1ms → 500ms.
const ITL_BUCKETS: &[f64] = &[
    0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5,
];

impl Histogram {
    pub fn new(buckets: &'static [f64]) -> Self {
        let bucket_counts = (0..=buckets.len())
            .map(|_| AtomicU64::new(0))
            .collect();
        Self {
            bucket_bounds: buckets,
            bucket_counts,
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    /// Record a value in seconds.
    pub fn observe(&self, value_secs: f64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us
            .fetch_add((value_secs * 1_000_000.0) as u64, Ordering::Relaxed);

        // Increment the first bucket where value <= bound
        for (i, &bound) in self.bucket_bounds.iter().enumerate() {
            if value_secs <= bound {
                self.bucket_counts[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        // +Inf bucket
        self.bucket_counts[self.bucket_bounds.len()].fetch_add(1, Ordering::Relaxed);
    }

    /// Format as Prometheus histogram lines.
    pub fn to_prometheus(&self, name: &str, help: &str) -> String {
        let mut out = format!(
            "# HELP {name} {help}\n# TYPE {name} histogram\n"
        );
        let mut cumulative = 0u64;
        for (i, &bound) in self.bucket_bounds.iter().enumerate() {
            cumulative += self.bucket_counts[i].load(Ordering::Relaxed);
            out.push_str(&format!(
                "{name}_bucket{{le=\"{bound}\"}} {cumulative}\n"
            ));
        }
        cumulative += self.bucket_counts[self.bucket_bounds.len()].load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {cumulative}\n"));
        let sum = self.sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let count = self.count.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_sum {sum:.6}\n"));
        out.push_str(&format!("{name}_count {count}\n"));
        out
    }
}

// ─── ServerMetrics ────────────────────────────────────────────────────────

/// Lightweight atomic counters and histograms for Prometheus metrics.
pub struct ServerMetrics {
    /// Total requests received (all endpoints).
    pub requests_total: AtomicU64,
    /// Total successful responses (2xx).
    pub requests_success: AtomicU64,
    /// Total error responses (4xx/5xx).
    pub requests_error: AtomicU64,
    /// Total tokens generated.
    pub tokens_generated: AtomicU64,
    /// Total prompt tokens processed.
    pub prompt_tokens: AtomicU64,
    /// Currently running requests.
    pub requests_running: AtomicU64,
    /// Requests whose system prompt was rewritten by prompt normalization.
    pub prompt_normalized_total: AtomicU64,

    /// End-to-end request latency (seconds).
    pub request_latency: Histogram,
    /// Time to first token (seconds).
    pub ttft: Histogram,
    /// Inter-token latency (seconds).
    pub itl: Histogram,

    /// Runs once on the first request (expert offload re-checks free VRAM).
    first_request_hook: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    first_request_seen: std::sync::atomic::AtomicBool,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_success: AtomicU64::new(0),
            requests_error: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            requests_running: AtomicU64::new(0),
            prompt_normalized_total: AtomicU64::new(0),
            request_latency: Histogram::new(LATENCY_BUCKETS),
            ttft: Histogram::new(LATENCY_BUCKETS),
            itl: Histogram::new(ITL_BUCKETS),
            first_request_hook: std::sync::Mutex::new(None),
            first_request_seen: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Register a hook run once, on the first request.
    pub fn set_first_request_hook(&self, f: Box<dyn FnOnce() + Send>) {
        *self.first_request_hook.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
    }

    pub fn inc_request(&self) {
        if !self.first_request_seen.swap(true, Ordering::AcqRel) {
            if let Some(f) = self.first_request_hook.lock().unwrap_or_else(|e| e.into_inner()).take() {
                f();
            }
        }
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_running.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_running(&self) {
        self.requests_running.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn inc_success(&self) {
        self.requests_success.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_error(&self) {
        self.requests_error.fetch_add(1, Ordering::Relaxed);
    }

    pub fn add_tokens(&self, prompt: u64, generated: u64) {
        self.prompt_tokens.fetch_add(prompt, Ordering::Relaxed);
        self.tokens_generated.fetch_add(generated, Ordering::Relaxed);
    }
}
