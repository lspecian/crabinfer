pub mod chat_template;
pub mod config;
pub mod prompt_normalize;
pub mod error;
pub mod engine_slot;
pub mod inproc;
pub mod autofit;
pub mod routes;
pub mod state;
pub mod system_prefix;
pub mod types;
// [17-10 lifecycle]
pub mod static_meta;


use crate::state::AppState;
use crabinfer_core::{EngineConfig, ModelInfo, engine::CrabInferEngine};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Configuration for starting the inference server.
#[derive(Clone)]
pub struct ServerConfig {
    pub model_path: String,
    pub host: String,
    pub port: u16,
    pub context_length: u32,
    pub cpu: bool,
    /// Advertise the server via Bonjour/mDNS (macOS only).
    pub advertise: bool,
    /// Use the new PagedAttention serving engine instead of the legacy engine.
    pub serving: bool,
    /// Path to a draft model (GGUF file or HF safetensors directory) for
    /// speculative decoding (optional). Only used when `serving` is true.
    pub draft_model_path: Option<String>,
    /// Number of draft tokens per speculative step (default: 4).
    pub num_draft_tokens: u32,
    /// Speculation mode: `auto|off|ngram|mtp|model`. `None` resolves to
    /// `auto` (see [`ServerConfig::resolve_spec_mode`]).
    pub spec: Option<String>,
    /// Advanced: minimum steps on a draft source before the `auto` selector
    /// may switch (default 8). toml `spec_dwell` / env `CRABINFER_SPEC_DWELL`.
    pub spec_dwell: usize,
    /// MTP draft tokens per step (`--mtp-depth`, default 1; clamped to
    /// 1..=3*num_mtp_layers by the engine). Depth > 1 is experimental.
    pub mtp_depth: usize,
    /// Disable CUDA graphs and use eager execution (for debugging).
    pub enforce_eager: bool,
    /// `--weights-via-host`: stage safetensors tensors on the host and upload
    /// them per tensor at layer construction (peak load VRAM ~= final weights).
    pub weights_via_host: bool,
    /// `--embeddings-on-host`: keep the safetensors embedding table on the CPU
    /// (host gather, `[n_tokens, H]` upload; disables CUDA graphs).
    pub embeddings_on_host: bool,
    /// `--half-lm-head`: keep an untied F16/BF16 lm_head in half precision
    /// (default: FP32 per DTYPE-04).
    pub half_lm_head: bool,
    /// Fraction of GPU memory to use for KV cache (0.0-1.0, default 0.90).
    pub gpu_memory_utilization: f64,
    /// Maximum concurrent sequences in the serving engine (default: 64).
    pub max_num_seqs: usize,
    /// Maximum tokens per scheduling step (default: 2048).
    pub max_num_batched_tokens: usize,
    /// Disable prefix caching.
    pub disable_prefix_cache: bool,
    /// Weight quantization method (none, int8). Default: none.
    pub quantization: String,
    /// KV cache mode (auto, fp16, bf16, int8, k8v4; fp8 is refused). Default: auto.
    /// `--kv` and `--kv-cache-dtype` both land here (see `config::resolve_kv_flags`).
    pub kv_cache_dtype: String,
    /// Pinned KV cache byte budget (`--kv-cache-memory-bytes`). Overrides the
    /// VRAM/RAM-derived budget. None = derive from the device.
    pub kv_cache_memory_bytes: Option<u64>,
    /// Model weight computation dtype (auto, f32, f16, bf16). Default: auto.
    pub dtype: String,
    /// Maximum model context length. None = use model default.
    pub max_model_len: Option<usize>,
    /// Chat template override. Architecture name (e.g., "chatml", "llama3")
    /// or path to a template file. None = auto-detect from model metadata.
    pub chat_template: Option<String>,
    /// Vision tower (mmproj GGUF) of a Qwen4 model (`--mmproj`, 23-13). None =
    /// the single `mmproj*.gguf` next to the model, if any; `"none"` = no
    /// image input. See [`resolve_mmproj`].
    pub mmproj: Option<String>,
    /// Images above this many pixels are downscaled, aspect kept
    /// (`--max-image-pixels`, default 4,194,304 = 4 MP).
    pub max_image_pixels: u64,
    /// CPU swap space for KV cache in GiB (0.0 = disabled). Default: 0.0.
    /// When > 0, preempted sequences have their KV cache blocks swapped to
    /// pinned CPU memory instead of being discarded.
    pub swap_space: f64,
    /// Number of inference workers (default: 1). Multiple workers share model
    /// weights but each has its own KV cache and scheduler. Requests are
    /// distributed round-robin across workers.
    pub workers: usize,
    /// Enable LoRA adapter serving.
    pub enable_lora: bool,
    /// Maximum number of LoRA adapters to keep in GPU memory simultaneously.
    pub max_loras: usize,
    /// Pre-registered LoRA adapter modules: `"name1=path1,name2=path2"`.
    pub lora_modules: Option<String>,
    /// Tokens per KV cache block. Must be a power of 2 between 8 and 64.
    /// Default: 16.
    pub block_size: usize,
    /// Request routing policy when multi-worker is enabled.
    /// `None` or `"round-robin"` → `RoutingPolicy::RoundRobin` (default, backward compatible).
    /// `"cache-aware"` → `RoutingPolicy::CacheAware` (route by KV-cache prefix match).
    /// Unknown strings fall back to `RoundRobin` with a warning log.
    pub routing_policy: Option<String>,
    /// Number of GPUs for tensor parallelism (default: 1 = no TP).
    /// Model weights are sharded across GPUs using NCCL for communication.
    pub tensor_parallel_size: usize,
    /// Number of pipeline parallel stages (default: 1 = disabled).
    /// Model layers are partitioned across stages for pipeline parallelism.
    pub pipeline_parallel_stages: usize,
    /// Strip volatile agent billing header lines from system prompts so
    /// identical agent prompts share a KV prefix (default: true).
    pub normalize_agent_headers: bool,
    /// Per-request generation timeout in seconds (`--request-timeout-secs`,
    /// default 120; 0 = no timeout). On expiry the engine-side sequence is
    /// cancelled and the client gets HTTP 504 (or a stream error event).
    pub request_timeout_secs: u64,
    /// Expert offload (`--expert-offload`): keep the routed experts of a
    /// symmetric GPTQ MoE checkpoint in host RAM (Q4_0 arena) with a VRAM slot
    /// cache; misses run on the CPU. Serving engine only; runs single-worker.
    pub expert_offload: bool,
    /// `--n-cpu-moe N`: the first N MoE layers get no VRAM slots (all CPU).
    pub n_cpu_moe: usize,
    /// `--expert-cache-slots N`: VRAM slots per cached MoE layer. None = 0 slots
    /// (every expert on the CPU) until 14-07 sizes the cache from free VRAM.
    pub expert_cache_slots: Option<usize>,
    /// `--offload-max-batch N` (default 4): max concurrent sequences under offload.
    pub offload_max_batch: usize,
    /// `--expert-pin-gib G`: cap on pinned arena GiB (0 = all pageable). None = auto.
    pub expert_pin_gib: Option<f64>,
    /// `--expert-cpu-threads N`: CPU expert pool workers. None = physical cores - 1.
    pub expert_cpu_threads: Option<usize>,
    /// `--dump-routing PATH`: JSONL routing trace under expert offload (14-06).
    pub dump_routing: Option<std::path::PathBuf>,
    /// `--expert-cache-mib auto|N` (default auto): VRAM expert cache budget,
    /// sized last from free VRAM. `--expert-cache-slots` overrides it.
    pub expert_cache_mib: config::ExpertCacheMib,
    /// `--vram-reserve-mib N` (default 0): added to the 256 MiB free-VRAM floor.
    pub vram_reserve_mib: u64,
    /// `--expert-profile PATH`: persisted expert usage profile (OFFL-05).
    /// None = `~/.cache/crabinfer/expert-profiles/<fingerprint16>.json`.
    pub expert_profile: Option<std::path::PathBuf>,
    /// `--expert-profile-save-secs N` (default 300; 0 = only on shutdown).
    pub expert_profile_save_secs: u64,
    /// `--expert-adapt on|off` (default off): adaptive swaps between steps (OFFL-06).
    pub expert_adapt: bool,
    /// `--expert-prefetch on|off` (default off): next-layer prefetch (OFFL-07).
    pub expert_prefetch: bool,
    // ── host KV tier (16-05) ──
    /// `--host-kv-cache-mib auto|0|N` (None = flag unset: auto on CUDA, 0
    /// elsewhere; `--swap-space G` sizes the tier when this is unset). See
    /// [`resolve_host_kv_size`].
    pub host_kv_cache_mib: Option<String>,
    /// `--host-ram-floor-mib N` (default 4096): free RAM the host KV tier and
    /// the expert arena must leave. Applied to this server's own accountant
    /// (`AppState.host_ram`); `HostRamAccountant::global()` is the process
    /// default, set from the flags only by the binaries.
    pub host_ram_floor_mib: u64,
    /// `--host-ram-limit-mib N`: cap on host RAM reserved through the
    /// accountant by all consumers (None = no cap). Same scope as the floor.
    pub host_ram_limit_mib: Option<u64>,
    /// TOML `host_kv_min_restore_blocks` (default 2): fewest host-hit blocks worth restoring.
    pub host_kv_min_restore_blocks: usize,
    /// `--pin-prefix-max-tokens N` (default 32768): upper bound on the auto-pinned prefix.
    pub pin_prefix_max_tokens: usize,
    // [17-10 lifecycle]
    /// `--lazy`: start without loading; the first request (or POST /load) loads (17-10).
    pub lazy: bool,
    /// `--idle-unload SECS`: unload after SECS without requests (None = off).
    pub idle_unload_secs: Option<u64>,
    /// `--load-timeout SECS` (default 300): bound on a request's wait for a load.
    pub load_timeout_secs: u64,
    /// Requests against an unloaded model trigger a load (default true; `--no-auto-load`).
    pub auto_load: bool,

    /// Auto-pin a shared system-prompt prefix (default true; `--no-auto-pin-prefix`).
    pub auto_pin_prefix: bool,
    // [17-07 autofit]
    /// `--auto-fit`: fill unset settings from the hardware planner at load time (17-07).
    pub auto_fit: bool,
    /// `--auto-fit-target-ctx N` (default min(max_position, 32768)).
    pub auto_fit_target_ctx: Option<usize>,
    /// Auto-fit fields the user set in TOML, env or CLI (auto-fit keeps them).
    pub autofit_user_set: Vec<String>,
    /// Tests only: plan against this hardware instead of nvidia-smi + the accountant.
    #[doc(hidden)]
    pub plan_hardware: Option<crabinfer_core::serving::planner::HardwareInfo>,

    /// Tests only: simulate this much available host RAM (MiB) in the
    /// per-AppState accountant. Also allows `auto` tier sizing on CPU.
    #[doc(hidden)]
    pub host_ram_simulated_available_mib: Option<u64>,
    /// HF repo id the model was resolved from by [`resolve_model_source`]
    /// (`model_path` is then the local snapshot dir). The model id is the
    /// repo id when set.
    pub hf_repo_id: Option<String>,
}

// ─── host KV tier (16-05) ─────────────────────────────────────────────────

/// Default `--host-ram-floor-mib` (4 GiB, = `DEFAULT_HOST_RAM_FLOOR`).
pub const DEFAULT_HOST_RAM_FLOOR_MIB: u64 =
    crabinfer_core::serving::host_ram::DEFAULT_HOST_RAM_FLOOR >> 20;
/// Default `--pin-prefix-max-tokens`.
pub const DEFAULT_PIN_PREFIX_MAX_TOKENS: usize = 32768;
/// Host tier allocation chunk (and per-worker rounding unit).
pub const HOST_KV_CHUNK_BYTES: u64 = 64 << 20;

/// Parsed `--host-kv-cache-mib`: `auto` or an explicit MiB count (`0` = off).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostKvSize {
    Auto,
    Mib(u64),
}

/// Resolve the host KV tier size from `--host-kv-cache-mib` and its alias
/// `--swap-space G` (GiB). Returns the size and its source label.
///
/// - Neither set: `Auto` on CUDA, `Mib(0)` elsewhere.
/// - `auto` on a non-CUDA device resolves to `Mib(0)` (info log).
/// - `--swap-space G` (G > 0) alone sizes the tier to `round(G * 1024)` MiB.
/// - Both set: they must agree on the same MiB count, otherwise
///   `"--swap-space and --host-kv-cache-mib disagree"`.
/// - `--swap-space 0` is ignored.
pub fn resolve_host_kv_size(
    host: Option<&str>,
    swap_space_gib: Option<f64>,
    is_cuda: bool,
) -> Result<(HostKvSize, &'static str), String> {
    resolve_host_kv_size_logged(host, swap_space_gib, is_cuda, true)
}

fn resolve_host_kv_size_logged(
    host: Option<&str>,
    swap_space_gib: Option<f64>,
    is_cuda: bool,
    log: bool,
) -> Result<(HostKvSize, &'static str), String> {
    let swap_mib = match swap_space_gib {
        Some(g) if g.is_finite() && g > 0.0 => Some((g * 1024.0).round() as u64),
        Some(g) if !g.is_finite() || g < 0.0 => {
            return Err(format!("--swap-space must be a non-negative number of GiB, got {g}"));
        }
        _ => None,
    };
    let host = host.map(config::parse_host_kv_cache_mib).transpose()?;
    let auto = |src: &'static str| {
        if is_cuda {
            (HostKvSize::Auto, src)
        } else {
            if log {
                tracing::info!("host KV tier: auto sizing applies to CUDA only; disabled on this device");
            }
            (HostKvSize::Mib(0), src)
        }
    };
    match (host, swap_mib) {
        (Some(h), Some(s)) => {
            if h != HostKvSize::Mib(s) {
                let hs = match h {
                    HostKvSize::Auto => "auto".to_string(),
                    HostKvSize::Mib(n) => n.to_string(),
                };
                return Err(format!(
                    "--swap-space and --host-kv-cache-mib disagree (--swap-space {} GiB = {s} MiB, --host-kv-cache-mib {hs})",
                    swap_space_gib.unwrap_or(0.0)
                ));
            }
            Ok((h, "host-kv-cache-mib"))
        }
        (Some(HostKvSize::Auto), None) => Ok(auto("host-kv-cache-mib")),
        (Some(h), None) => Ok((h, "host-kv-cache-mib")),
        (None, Some(s)) => {
            if log {
                tracing::info!(
                    "--swap-space sizes the host KV tier ({} GiB)",
                    swap_space_gib.unwrap_or(0.0)
                );
            }
            Ok((HostKvSize::Mib(s), "swap-space"))
        }
        (None, None) => {
            if is_cuda {
                Ok((HostKvSize::Auto, "auto-default"))
            } else {
                Ok((HostKvSize::Mib(0), "default-off"))
            }
        }
    }
}


/// Check `--host-kv-cache-mib` / `--swap-space` without logging (the
/// binaries call it before startup; [`build_state`] before the model load).
pub fn validate_host_kv_flags(config: &ServerConfig) -> Result<(), String> {
    let swap_gib = (config.swap_space != 0.0).then_some(config.swap_space);
    resolve_host_kv_size_logged(config.host_kv_cache_mib.as_deref(), swap_gib, true, false).map(|_| ())
}

/// Refuse the two v1.1 memory tiers that only add copies on unified memory
/// (20-03). Pure: the caller passes `device.is_metal()`.
///
/// - `--expert-offload` on Metal: the experts already sit in memory the GPU
///   reads directly.
/// - A requested host KV tier on Metal (`--host-kv-cache-mib auto|N>0` or
///   `--swap-space G>0`): KV blocks already live in unified memory; a full
///   pool preempts and recomputes. `--host-kv-cache-mib 0`, the unset default
///   and `--auto-pin-prefix` alone are fine (pinning needs a tier to act).
/// - Not Metal: always Ok (CUDA / CPU behaviour unchanged).
pub fn check_metal_serving_flags(config: &ServerConfig, is_metal: bool) -> Result<(), String> {
    if !is_metal {
        return Ok(());
    }
    if config.expert_offload {
        return Err("--expert-offload is not supported on Metal: Apple Silicon GPUs share unified memory \
with the CPU, so the experts are already resident in memory the GPU reads directly; remove \
--expert-offload (pick a smaller quantization if the model does not fit)"
            .to_string());
    }
    let host_requested = match config.host_kv_cache_mib.as_deref() {
        Some(h) => !matches!(config::parse_host_kv_cache_mib(h)?, HostKvSize::Mib(0)),
        None => false,
    };
    if host_requested || config.swap_space > 0.0 {
        return Err("the host KV tier (--host-kv-cache-mib / --swap-space) is not supported on Metal: \
KV blocks already live in unified memory; when the KV pool is full, sequences are preempted and \
recomputed instead. Remove the flag or pass --host-kv-cache-mib 0"
            .to_string());
    }
    Ok(())
}

// ─── hybrid recurrent models (23-08, QWN4-05) ─────────────────────────────

/// GGUF architectures whose models keep recurrent state outside the paged KV
/// cache (model-owned, per sequence: Gated DeltaNet conv + delta state, PLE
/// history, the QSA indexer pool). Reusing cached KV blocks, drafting and
/// rolling back, swapping KV blocks out, or quantizing KV are all unsafe or
/// unvalidated for them: the prefix cache and speculation are forced off,
/// quantized KV and swap/host-tier preemption are refused (QWN4-05). Prefix
/// reuse and spec rollback with state snapshots are QWN4-09.
pub const HYBRID_RECURRENT_ARCHS: &[&str] = &["qwen4exp"];

/// Whether `arch` (GGUF `general.architecture`) is in [`HYBRID_RECURRENT_ARCHS`].
pub fn is_hybrid_arch(arch: &str) -> bool {
    HYBRID_RECURRENT_ARCHS.contains(&arch)
}

/// `general.architecture` of a GGUF file, read from the header only (the
/// key-value section is scanned until the key is found; no tensor info, no
/// weights). `None` for non-GGUF files, GGUF v1, or a header without the key.
pub fn gguf_architecture(path: &std::path::Path) -> Option<String> {
    use std::io::Read;
    fn u32_(r: &mut impl Read) -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }
    fn u64_(r: &mut impl Read) -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }
    fn skip(r: &mut impl Read, n: u64) -> Option<()> {
        (std::io::copy(&mut r.take(n), &mut std::io::sink()).ok()? == n).then_some(())
    }
    fn string(r: &mut impl Read) -> Option<String> {
        let n = u64_(r)?;
        if n > 1 << 20 {
            return None;
        }
        let mut b = vec![0u8; n as usize];
        r.read_exact(&mut b).ok()?;
        String::from_utf8(b).ok()
    }
    /// Skip one value of GGUF type `ty`.
    fn skip_value(r: &mut impl Read, ty: u32, depth: u32) -> Option<()> {
        match ty {
            0 | 1 | 7 => skip(r, 1),
            2 | 3 => skip(r, 2),
            4 | 5 | 6 => skip(r, 4),
            10 | 11 | 12 => skip(r, 8),
            8 => {
                let n = u64_(r)?;
                skip(r, n)
            }
            9 if depth < 2 => {
                let elem = u32_(r)?;
                let n = u64_(r)?;
                match elem {
                    0 | 1 | 7 => skip(r, n),
                    2 | 3 => skip(r, n.checked_mul(2)?),
                    4 | 5 | 6 => skip(r, n.checked_mul(4)?),
                    10 | 11 | 12 => skip(r, n.checked_mul(8)?),
                    _ => (0..n).try_for_each(|_| skip_value(r, elem, depth + 1)),
                }
            }
            _ => None,
        }
    }
    let mut r = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    if u32_(&mut r)? != 0x4655_4747 {
        return None; // "GGUF" little-endian
    }
    if !matches!(u32_(&mut r)?, 2 | 3) {
        return None;
    }
    let _tensors = u64_(&mut r)?;
    let kvs = u64_(&mut r)?;
    for _ in 0..kvs {
        let key = string(&mut r)?;
        let ty = u32_(&mut r)?;
        if key == "general.architecture" {
            return (ty == 8).then(|| string(&mut r)).flatten();
        }
        skip_value(&mut r, ty, 0)?;
    }
    None
}

/// What [`check_hybrid_serving_flags`] forces for a hybrid recurrent model.
/// `Default` (`hybrid = false`) changes nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HybridOverrides {
    pub hybrid: bool,
    /// The GGUF architecture (empty when not hybrid).
    pub arch: String,
    /// Prefix cache forced off (even when the user did not pass --disable-prefix-cache).
    pub force_prefix_cache_off: bool,
    /// Speculation resolved to off (`--spec` unset or `auto`).
    pub spec_off: bool,
    /// `--workers` forced to this value (Some(1) when more were asked for).
    pub workers: Option<usize>,
    /// `--max-num-seqs` clamped to this value (the state-pool capacity).
    pub max_num_seqs: Option<usize>,
    /// Recurrent state slots (`CRABINFER_QWEN4_STATE_SLOTS`, default 16).
    pub state_slots: usize,
    /// One line per forced decision, logged once at load (`info`).
    pub notes: Vec<String>,
    /// Forced decisions that override an explicit user value (`warn`).
    pub warnings: Vec<String>,
}

impl HybridOverrides {
    /// Write the forced values into `cfg` (no-op when not hybrid).
    pub fn apply(&self, cfg: &mut ServerConfig) {
        if !self.hybrid {
            return;
        }
        if self.force_prefix_cache_off {
            cfg.disable_prefix_cache = true;
        }
        if self.spec_off {
            cfg.spec = Some("off".to_string());
        }
        if let Some(w) = self.workers {
            cfg.workers = w;
        }
        if let Some(n) = self.max_num_seqs {
            cfg.max_num_seqs = n;
        }
    }

    /// Log every forced decision (call once per load).
    pub fn log(&self) {
        for n in &self.notes {
            tracing::info!("{n}");
        }
        for w in &self.warnings {
            tracing::warn!("{w}");
        }
    }
}

/// Recurrent state slots the hybrid model will allocate: the same
/// `CRABINFER_QWEN4_STATE_SLOTS` rule the model applies at load.
pub fn hybrid_state_slots() -> Result<usize, String> {
    crabinfer_core::serving::models::qwen4_state::state_slots_from_env().map_err(|e| e.to_string())
}

/// QWN4-05 gate for hybrid recurrent models (see [`HYBRID_RECURRENT_ARCHS`]).
/// Pure in `config` and `arch` apart from the state slot count read from the
/// environment ([`hybrid_state_slots`]); see [`check_hybrid_serving_flags_with`].
pub fn check_hybrid_serving_flags(config: &ServerConfig, arch: &str) -> Result<HybridOverrides, String> {
    if !is_hybrid_arch(arch) {
        return Ok(HybridOverrides::default());
    }
    check_hybrid_serving_flags_with(config, arch, hybrid_state_slots()?)
}

/// [`check_hybrid_serving_flags`] with an explicit slot count. For a hybrid
/// `arch`:
/// - `--spec` unset or `auto`: speculation off. An explicit `ngram|mtp|model`
///   or any `--draft-model`: error (draft rollback needs state snapshots, QWN4-09).
/// - `--kv int8|k8v4`: error; `auto` and float modes are fine.
/// - `--swap-space > 0` or a requested host KV tier: error (preemption recomputes).
/// - prefix cache: forced off, never an error.
/// - `--workers > 1`: forced to 1 (one state pool per process). TP/PP > 1:
///   error (the runner is single-device).
/// - `--max-num-seqs` above the slot count: clamped to it.
///
/// A non-hybrid `arch` returns `HybridOverrides::default()`.
pub fn check_hybrid_serving_flags_with(
    config: &ServerConfig,
    arch: &str,
    state_slots: usize,
) -> Result<HybridOverrides, String> {
    use crabinfer_core::serving::draft::SpecMode;
    use crabinfer_core::serving::quantization::KVCacheDType;
    if !is_hybrid_arch(arch) {
        return Ok(HybridOverrides::default());
    }
    let mut o = HybridOverrides { hybrid: true, arch: arch.to_string(), state_slots, ..Default::default() };

    // Speculative decoding.
    if config.draft_model_path.is_some() {
        return Err(format!(
            "speculative decoding is not supported for {arch}: draft rollback needs recurrent-state snapshots (QWN4-09); remove --spec/--draft-model"
        ));
    }
    match config.resolve_spec_mode().map_err(|e| format!("Invalid --spec: {e}"))? {
        SpecMode::Off => o.spec_off = true,
        SpecMode::Auto => {
            o.spec_off = true;
            o.notes.push(format!(
                "{arch}: speculative decoding off (--spec auto resolves to none; draft rollback needs recurrent-state snapshots, QWN4-09)"
            ));
        }
        SpecMode::Fixed(_) => {
            return Err(format!(
                "speculative decoding is not supported for {arch}: draft rollback needs recurrent-state snapshots (QWN4-09); remove --spec/--draft-model"
            ));
        }
    }

    // KV cache mode.
    let kv: KVCacheDType = config.kv_cache_dtype.parse().map_err(|e: String| format!("Invalid KV cache dtype: {e}"))?;
    if matches!(kv, KVCacheDType::Int8 | KVCacheDType::K8V4) {
        return Err(format!(
            "quantized KV (--kv {}) is not supported for {arch} (hybrid recurrent model; not validated, QWN4-05); use --kv auto",
            config.kv_cache_dtype.trim().to_lowercase()
        ));
    }

    // Swap / host KV tier preemption.
    let host_requested = match config.host_kv_cache_mib.as_deref() {
        Some(h) => !matches!(config::parse_host_kv_cache_mib(h)?, HostKvSize::Mib(0)),
        None => false,
    };
    if config.swap_space > 0.0 || host_requested {
        return Err(format!(
            "--swap-space / --host-kv-cache-mib are not supported for {arch}: swapped KV blocks would not carry the \
             recurrent state, so preemption recomputes for hybrid models (QWN4-05; state snapshots are QWN4-09); \
             remove the flag or pass --host-kv-cache-mib 0"
        ));
    }

    // Parallelism.
    if config.tensor_parallel_size > 1 || config.pipeline_parallel_stages > 1 {
        return Err(format!(
            "--tensor-parallel-size / --pipeline-parallel-stages > 1 are not supported for {arch} (single-device runner \
             with a model-owned recurrent state pool)"
        ));
    }
    if config.workers > 1 {
        o.workers = Some(1);
        o.warnings.push(format!(
            "{arch}: --workers {} forced to 1 (one recurrent state pool of {state_slots} slots per process)",
            config.workers
        ));
    }

    // Prefix cache: always off.
    o.force_prefix_cache_off = true;
    o.notes.push(format!(
        "{arch}: prefix cache disabled (recurrent state is not cached with KV blocks, QWN4-09)"
    ));

    // Concurrency: one state slot per running sequence.
    if config.max_num_seqs > state_slots {
        o.max_num_seqs = Some(state_slots);
        o.notes.push(format!(
            "{arch}: max_num_seqs {} clamped to {state_slots} recurrent state slots (CRABINFER_QWEN4_STATE_SLOTS)",
            config.max_num_seqs
        ));
    }
    Ok(o)
}

/// Serve auto-selection for hybrid models (shared by `crabinfer serve`, the
/// `crabinfer-server` binary and [`run_server`]). Reads the GGUF arch of a
/// local model file; for a hybrid arch sets `config.serving = true` (the
/// legacy engine cannot load it) and runs [`check_hybrid_serving_flags`] so a
/// refused flag fails before anything heavy. Returns the overrides (None:
/// not a local GGUF file, or not hybrid). Does not apply them: the loader
/// does, and logs them once.
pub fn resolve_hybrid_serving(config: &mut ServerConfig) -> Result<Option<HybridOverrides>, String> {
    if crabinfer_core::serving::hub_download::is_hf_repo_id(&config.model_path) {
        return Ok(None);
    }
    let path = std::path::Path::new(&config.model_path);
    if !path.is_file() {
        return Ok(None);
    }
    let Some(arch) = gguf_architecture(path) else { return Ok(None) };
    if !is_hybrid_arch(&arch) {
        return Ok(None);
    }
    if !config.serving {
        tracing::info!("{arch} needs the serving engine; --serving implied");
        config.serving = true;
    }
    check_hybrid_serving_flags(config, &arch).map(Some)
}

// ─── vision tower (23-13, QWN4-07) ────────────────────────────────────────

/// The mmproj (vision tower GGUF) to load for `config`, 23-13:
/// - `--mmproj none` (any case): `Ok(None)`, image input off;
/// - `--mmproj PATH`: that file (an error if it does not exist, or the
///   model is not a hybrid/vision-capable arch);
/// - otherwise, for a hybrid arch (qwen4exp) GGUF: the single `mmproj*.gguf`
///   in the model's directory; `Ok(None)` when there is none, an error
///   naming the candidates when there are several;
/// - any other model: `Ok(None)`.
pub fn resolve_mmproj(config: &ServerConfig) -> Result<Option<std::path::PathBuf>, String> {
    let model = std::path::Path::new(&config.model_path);
    let vision_arch = model.is_file() && gguf_architecture(model).is_some_and(|a| is_hybrid_arch(&a));
    match config.mmproj.as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("none") => Ok(None),
        Some(v) => {
            let p = std::path::PathBuf::from(v);
            if !vision_arch {
                return Err(format!(
                    "--mmproj {v}: only Qwen4 (qwen4exp) GGUF models take a vision tower; {} is not one",
                    config.model_path
                ));
            }
            if !p.is_file() {
                return Err(format!("--mmproj {v}: no such file"));
            }
            Ok(Some(p))
        }
        None if vision_arch => {
            let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
            let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
                .map_err(|e| format!("{}: cannot list the model directory for an mmproj: {e}", dir.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && p.as_path() != model && is_mmproj_name(p))
                .collect();
            found.sort();
            match found.len() {
                0 => Ok(None),
                1 => Ok(found.pop()),
                _ => Err(format!(
                    "several mmproj files next to the model ({}); pick one with --mmproj PATH (or --mmproj none)",
                    found.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
                )),
            }
        }
        None => Ok(None),
    }
}

/// `mmproj*.gguf` (case-insensitive), e.g. `mmproj-Qwen4-35B-A3B-f16.gguf`.
fn is_mmproj_name(p: &std::path::Path) -> bool {
    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        let n = n.to_ascii_lowercase();
        n.starts_with("mmproj") && n.ends_with(".gguf")
    })
}

/// `auto` host KV budget: `min(8 GiB, 0.4 * (available - floor))` rounded
/// down to 256 MiB; 0 when that is under 512 MiB.
pub fn auto_host_kv_budget(available: u64, floor: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    let headroom = available.saturating_sub(floor);
    let raw = ((headroom as u128 * 2) / 5) as u64;
    let b = (raw.min(8 << 30) / (256 * MIB)) * (256 * MIB);
    if b < 512 * MIB { 0 } else { b }
}

/// Per-worker share of the host KV budget: `total / workers`, rounded down to
/// the 64 MiB chunk when at least one chunk; smaller budgets are kept as-is
/// (rounded down to 4 KiB) so tests can pin a tiny tier.
pub fn host_kv_per_worker(total: u64, workers: usize) -> u64 {
    let w = total / workers.max(1) as u64;
    if w >= HOST_KV_CHUNK_BYTES {
        w / HOST_KV_CHUNK_BYTES * HOST_KV_CHUNK_BYTES
    } else {
        w / 4096 * 4096
    }
}

/// Model identity for the host KV namespace (16-05): sha256 over the
/// checkpoint identity plus the load-time options that change KV values
/// (weight quantization, serving dtype).
///
/// - safetensors directory: the 14-07 expert-profile fingerprint (config.json,
///   quantize_config.json, each shard's name, size and header).
/// - GGUF file: the file size and its first 1 MiB (header + metadata + the
///   start of the tensor index).
pub fn host_kv_model_fingerprint(
    model_path: &std::path::Path,
    quantization: &str,
    serving_dtype: &str,
) -> std::io::Result<Vec<u8>> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut h = Sha256::new();
    h.update(b"crabinfer-host-kv-model\0");
    if crabinfer_core::serving::safetensors_loader::is_safetensors_dir(model_path) {
        let fp = crabinfer_core::serving::expert_offload::profile::fingerprint(model_path)?;
        h.update(b"safetensors\0");
        h.update(fp.as_bytes());
    } else {
        let mut f = std::fs::File::open(model_path)?;
        let size = f.metadata()?.len();
        let mut head = Vec::with_capacity(1 << 20);
        (&mut f).take(1 << 20).read_to_end(&mut head)?;
        h.update(b"gguf\0");
        h.update(size.to_le_bytes());
        h.update(&head);
    }
    h.update(b"\0quant=");
    h.update(quantization.as_bytes());
    h.update(b"\0dtype=");
    h.update(serving_dtype.as_bytes());
    Ok(h.finalize().to_vec())
}

/// Copy the host RAM flags into the process-default accountant
/// (`HostRamAccountant::global()`), for code paths that are not handed the
/// per-AppState instance. Called ONLY by the binaries right before
/// [`run_server`]; [`build_state`] never touches the global, so tests that
/// build several AppStates in one process do not leak floors into each other.
/// global() is the process default; per-AppState accounting uses AppState.host_ram.
pub fn apply_host_ram_flags_to_global(config: &ServerConfig) {
    let g = crabinfer_core::serving::host_ram::HostRamAccountant::global();
    g.set_free_floor(config.host_ram_floor_mib << 20);
    g.set_cap(config.host_ram_limit_mib.map(|m| m << 20));
}

/// Start the CrabInfer API server with the given configuration.
///
/// Loads the model, binds to `host:port`, and serves OpenAI + Anthropic
/// compatible endpoints until a SIGINT is received.
pub async fn run_server(mut config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    config::apply_env_overrides(&mut config);
    // 23-08: a hybrid recurrent GGUF (qwen4exp) implies the serving engine;
    // refused flags fail here, before the load.
    resolve_hybrid_serving(&mut config)?;
    // HF repo ids are downloaded here, on the server's runtime (no nested
    // runtime in the load path); the loader only sees local paths.
    if config.serving {
        resolve_model_source(&mut config).await?;
    }
    let state = build_state(&config)?;

    // OFFL-05: periodic expert profile save (also saved on unload and on
    // graceful shutdown). Reads the engine through the slot; a no-op while unloaded.
    if config.expert_offload && config.expert_profile_save_secs > 0 {
        let st = state.clone();
        let every = std::time::Duration::from_secs(config.expert_profile_save_secs);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(every);
            tick.tick().await;
            loop {
                tick.tick().await;
                let s = st.clone();
                match tokio::task::spawn_blocking(move || s.save_expert_profile()).await {
                    Ok(Ok(Some(p))) => tracing::debug!("expert profile saved to {}", p.display()),
                    Ok(Ok(None)) => {}
                    Ok(Err(e)) => tracing::warn!("expert profile save failed: {e}"),
                    Err(e) => tracing::warn!("expert profile save task: {e}"),
                }
            }
        });
    }

    let app = routes::create_router(state.clone());
    let addr = format!("{}:{}", config.host, config.port);
    tracing::info!("Starting server on {}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await?;

    tracing::info!("Server ready. Endpoints:");
    tracing::info!("  GET  http://{}/health", addr);
    tracing::info!("  GET  http://{}/ready", addr);
    tracing::info!("  GET  http://{}/v1/models", addr);
    tracing::info!("  POST http://{}/v1/chat/completions", addr);
    tracing::info!("  POST http://{}/v1/completions", addr);
    tracing::info!("  POST http://{}/v1/messages", addr);
    tracing::info!("  GET  http://{}/metrics", addr);

    if config.serving {
        tracing::info!("  Mode: PagedAttention serving engine (continuous batching)");
    } else {
        tracing::info!("  Mode: Legacy single-request engine");
    }

    if let Some(ref policy) = config.routing_policy {
        tracing::info!("  Routing policy: {}", policy);
    }

    // Bonjour/mDNS advertisement (macOS only)
    #[cfg(target_os = "macos")]
    let _advertise_child = if config.advertise {
        let service_name = format!("CrabInfer - {}", state.model_id());
        tracing::info!("Advertising via Bonjour: {} on port {}", service_name, config.port);
        match std::process::Command::new("dns-sd")
            .args(["-R", &service_name, "_crabinfer._tcp", "local", &config.port.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(child) => Some(child),
            Err(e) => {
                tracing::warn!("Failed to start Bonjour advertisement: {}", e);
                None
            }
        }
    } else {
        None
    };

    #[cfg(not(target_os = "macos"))]
    if config.advertise {
        tracing::warn!("Bonjour advertisement is only supported on macOS");
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(state.clone()))
        .await?;

    // Clean up Bonjour advertisement subprocess
    #[cfg(target_os = "macos")]
    if let Some(mut child) = _advertise_child {
        let _ = child.kill();
    }

    Ok(())
}

/// Load the model and build the shared [`AppState`] without binding a socket.
///
/// Used by [`run_server`] and by in-process HTTP tests (via `create_router`).
/// Sync, and creates no runtime: in serving mode the engine is loaded on the
/// calling thread and installed into the [`engine_slot::EngineSlot`]. HF repo
/// ids must be resolved first ([`resolve_model_source`]).
pub fn build_state(config: &ServerConfig) -> Result<Arc<AppState>, Box<dyn std::error::Error>> {
    tracing::info!("Loading model: {}", config.model_path);

    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    if (config.expert_adapt || config.expert_prefetch) && !config.expert_offload {
        return Err("--expert-adapt / --expert-prefetch require --expert-offload".into());
    }
    if config.dump_routing.is_some() && !config.expert_offload {
        return Err("--dump-routing requires --expert-offload (it traces the offloaded MoE layers)".into());
    }
    if config.expert_offload && !config.serving {
        return Err("--expert-offload requires --serving (the PagedAttention serving engine)".into());
    }
    // [17-10 lifecycle] --lazy / --idle-unload / --no-auto-load need --serving.
    engine_slot::validate_lifecycle_flags(config)?;
    // ── host KV tier (16-05): validate the size flags before the model load ──
    validate_host_kv_flags(config)?;

    // ── host RAM accountant (16-05): one per AppState, shared by the expert
    // arena (OffloadConfig.host_ram) and every worker's host KV tier. Never
    // the process-global one (see apply_host_ram_flags_to_global).
    let host_ram = {
        use crabinfer_core::serving::host_ram::HostRamAccountant;
        let floor = config.host_ram_floor_mib << 20;
        let cap = config.host_ram_limit_mib.map(|m| m << 20);
        match config.host_ram_simulated_available_mib {
            Some(m) => HostRamAccountant::shared_simulated(floor, cap, m << 20),
            None => HostRamAccountant::shared(floor, cap),
        }
    };

    let metrics = state::ServerMetrics::new();

    let (engine, slot, meta) = if config.serving {
        use engine_slot::{EngineLoader, EngineSlot, SlotOptions};
        let loader = Arc::new(ServingLoader { host_ram: Some(host_ram.clone()) });
        let slot = EngineSlot::new(config.clone(), SlotOptions::from_config(config), loader.clone());
        // [17-10 lifecycle]
        if config.lazy {
            let meta = static_meta::resolve_static_meta(config).map_err(Box::<dyn std::error::Error>::from)?;
            tracing::info!(
                "Lazy start: {} (max_model_len {}, chat template {}); the model loads on the first request",
                meta.model_id,
                meta.max_model_len,
                meta.chat_template_arch
            );
            slot.spawn_background();
            (None, Some(slot), meta)
        } else {

        // Eager load on the calling thread (no runtime is created).
        let loaded = loader.load(config).map_err(Box::<dyn std::error::Error>::from)?;
        tracing::info!(
            "Model loaded: {} ({}, {}) in {:.2}s",
            loaded.model_id,
            loaded.model_info.architecture,
            loaded.model_info.quantization,
            loaded.load_secs
        );
        // Expert offload: re-check free VRAM on the first request (Pitfall 10).
        // The hook holds only a Weak to the store, so it never keeps the
        // device alive across an unload.
        if let (Some(o), true) = (loaded.offload.as_ref(), cfg!(feature = "cuda")) {
            let store = Arc::downgrade(&o.store);
            let floor = o.vram_floor;
            metrics.set_first_request_hook(Box::new(move || {
                let Some(store) = store.upgrade() else { return };
                if let Some(f) = crabinfer_core::serving::gpu_memory::device_free_bytes(store.device()) {
                    if (f as u64) < floor {
                        tracing::warn!(
                            "expert offload: free VRAM {:.1} MiB at the first request is below the {:.1} MiB floor",
                            f as f64 / (1u64 << 20) as f64,
                            floor as f64 / (1u64 << 20) as f64
                        );
                    } else {
                        tracing::info!("expert offload: free VRAM {:.1} MiB at the first request", f as f64 / (1u64 << 20) as f64);
                    }
                }
            }));
        }
        let meta = loaded.static_meta();
        slot.install_loaded(loaded);
        slot.spawn_background();
        (None, Some(slot), meta)
        }
    } else {
        if let Some(arch) = gguf_architecture(std::path::Path::new(&config.model_path)).filter(|a| is_hybrid_arch(a)) {
            return Err(format!(
                "{arch} needs the serving engine (set serving = true; resolve_hybrid_serving does this for the binaries)"
            )
            .into());
        }
        let (engine, model_info, model_id) = load_legacy_engine(config)?;
        tracing::info!("Model loaded: {} ({}, {})", model_id, model_info.architecture, model_info.quantization);
        let meta = state::StaticModelMeta {
            model_id,
            tokenizer: None,
            chat_template_arch: model_info.architecture.clone(),
            max_model_len: config.context_length as usize,
            // Legacy engine: no prefix cache, no speculation.
            features: state::ModelFeatures::default(),
        };
        (Some(engine), None, meta)
    };

    Ok(Arc::new(AppState {
        engine,
        inference_lock: tokio::sync::Mutex::new(()),
        slot,
        static_meta: std::sync::RwLock::new(Some(meta)),
        created_at,
        metrics,
        chat_template: config.chat_template.clone(),
        normalize_agent_headers: config.normalize_agent_headers,
        request_timeout: (config.request_timeout_secs > 0)
            .then(|| std::time::Duration::from_secs(config.request_timeout_secs)),
        host_ram,
        system_prefix: system_prefix::SystemPrefixCache::new(config.auto_pin_prefix),
    }))
}

/// Resolve a HuggingFace repo id in `cfg.model_path` to its local snapshot
/// directory (downloading it if needed) and record the id in
/// `cfg.hf_repo_id`. A no-op for local paths. Async: call it on the server's
/// runtime before [`build_state`]; the loader refuses unresolved repo ids.
pub async fn resolve_model_source(cfg: &mut ServerConfig) -> Result<(), String> {
    if !crabinfer_core::serving::hub_download::is_hf_repo_id(&cfg.model_path) {
        return Ok(());
    }
    let repo_id = cfg.model_path.clone();
    tracing::info!("Detected HuggingFace repo ID: {repo_id}");
    let local_dir = crabinfer_core::serving::hub_download::ensure_model_cached(&repo_id)
        .await
        .map_err(|e| format!("Failed to download model from HuggingFace Hub: {e}"))?;
    tracing::info!("Model cached at: {}", local_dir.display());
    cfg.model_path = local_dir.to_string_lossy().into_owned();
    cfg.hf_repo_id = Some(repo_id);
    Ok(())
}

/// The serving-engine loader used by [`build_state`] and request-triggered
/// loads ([`engine_slot::EngineSlot::load`] runs it in `spawn_blocking`).
pub struct ServingLoader {
    /// The AppState's host RAM accountant (16-05). None: a fresh one from the config flags.
    pub host_ram: Option<Arc<crabinfer_core::serving::host_ram::HostRamAccountant>>,
}

impl engine_slot::EngineLoader for ServingLoader {
    fn load(&self, cfg: &ServerConfig) -> Result<engine_slot::LoadedEngine, String> {
        let t0 = std::time::Instant::now();
        let (cfg, autofit) = autofit::apply(cfg, self.host_ram.as_deref())?;
        let host_ram = self.host_ram.clone().unwrap_or_else(|| {
            crabinfer_core::serving::host_ram::HostRamAccountant::shared(
                cfg.host_ram_floor_mib << 20,
                cfg.host_ram_limit_mib.map(|m| m << 20),
            )
        });
        let mut loaded = load_serving_pool(&cfg, &host_ram).map_err(|e| e.to_string())?;
        loaded.autofit = autofit;
        loaded.load_secs = t0.elapsed().as_secs_f64();
        Ok(loaded)
    }
}

/// Primary `eos_token_id` of a safetensors model directory: the first id of
/// [`model_config_eos_ids`] (config.json first, then generation_config.json;
/// a list contributes its first element first, e.g. MiMo / Qwen chat
/// checkpoints: `<|im_end|>` 151645). `None` when neither file has one.
pub fn eos_from_model_config(model_dir: &std::path::Path) -> Option<u32> {
    model_config_eos_ids(model_dir).first().copied()
}

/// Every `eos_token_id` of a safetensors model directory (int or list, in
/// config.json then generation_config.json, deduplicated). Empty when
/// neither file names one.
pub fn model_config_eos_ids(model_dir: &std::path::Path) -> Vec<u32> {
    let read = |f: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(model_dir.join(f)).ok()?).ok()
    };
    union_eos_ids(read("config.json").as_ref(), read("generation_config.json").as_ref())
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            host: "127.0.0.1".to_string(),
            port: 8080,
            context_length: 4096,
            cpu: false,
            advertise: false,
            serving: false,
            draft_model_path: None,
            num_draft_tokens: 4,
            spec: None,
            spec_dwell: 8,
            mtp_depth: 1,
            enforce_eager: false,
            weights_via_host: false,
            embeddings_on_host: false,
            half_lm_head: false,
            gpu_memory_utilization: 0.90,
            max_num_seqs: 64,
            max_num_batched_tokens: 2048,
            disable_prefix_cache: false,
            quantization: "none".to_string(),
            kv_cache_dtype: "auto".to_string(),
            kv_cache_memory_bytes: None,
            dtype: "auto".to_string(),
            max_model_len: None,
            chat_template: None,
            mmproj: None,
            max_image_pixels: crabinfer_core::serving::models::qwen4_vision::DEFAULT_MAX_IMAGE_PIXELS,
            swap_space: 0.0,
            workers: 1,
            enable_lora: false,
            max_loras: 4,
            lora_modules: None,
            block_size: 16,
            routing_policy: None,
            tensor_parallel_size: 1,
            pipeline_parallel_stages: 1,
            normalize_agent_headers: true,
            request_timeout_secs: config::DEFAULT_REQUEST_TIMEOUT_SECS,
            expert_offload: false,
            n_cpu_moe: 0,
            expert_cache_slots: None,
            offload_max_batch: config::DEFAULT_OFFLOAD_MAX_BATCH,
            expert_pin_gib: None,
            expert_cpu_threads: None,
            dump_routing: None,
            expert_cache_mib: config::ExpertCacheMib::Auto,
            vram_reserve_mib: 0,
            expert_profile: None,
            expert_profile_save_secs: config::DEFAULT_PROFILE_SAVE_SECS,
            expert_adapt: false,
            expert_prefetch: false,
            host_kv_cache_mib: None,
            host_ram_floor_mib: DEFAULT_HOST_RAM_FLOOR_MIB,
            host_ram_limit_mib: None,
            host_kv_min_restore_blocks: 2,
            pin_prefix_max_tokens: DEFAULT_PIN_PREFIX_MAX_TOKENS,
            // [17-10 lifecycle]
            lazy: false,
            idle_unload_secs: None,
            load_timeout_secs: engine_slot::DEFAULT_LOAD_TIMEOUT_SECS,
            auto_load: true,

            auto_pin_prefix: true,
            // [17-07 autofit]
            auto_fit: false,
            auto_fit_target_ctx: None,
            autofit_user_set: Vec::new(),
            plan_hardware: None,

            host_ram_simulated_available_mib: None,
            hf_repo_id: None,
        }
    }
}

impl ServerConfig {
    /// Resolve `--spec` to a [`SpecMode`](crabinfer_core::serving::draft::SpecMode).
    ///
    /// Default (no `--spec`): `auto`. The adaptive selector picks n-gram,
    /// MTP (models with MTP layers), the draft model (when `--draft-model` is
    /// set) or none, per request. An invalid value errors listing
    /// `off, auto, ngram, mtp, model`.
    pub fn resolve_spec_mode(&self) -> Result<crabinfer_core::serving::draft::SpecMode, String> {
        use crabinfer_core::serving::draft::SpecMode;
        match self.spec.as_deref() {
            Some(s) => s.parse::<SpecMode>(),
            None => Ok(SpecMode::Auto),
        }
    }
}

/// Number of draft KV blocks that fit in the draft share of the budget.
///
/// The budget split hands out `split_draft_blocks` in units of the TARGET's
/// `target_bytes_per_block`; the draft cache is sized from the DRAFT config
/// in the float serving dtype (`draft_bytes_per_block`).
pub fn draft_kv_blocks(
    split_draft_blocks: usize,
    target_bytes_per_block: usize,
    draft_bytes_per_block: usize,
) -> usize {
    if draft_bytes_per_block == 0 {
        return 0;
    }
    split_draft_blocks * target_bytes_per_block / draft_bytes_per_block
}

/// Load the legacy single-request engine.
fn load_legacy_engine(
    config: &ServerConfig,
) -> Result<(Arc<CrabInferEngine>, ModelInfo, String), Box<dyn std::error::Error>> {
    let engine_config = EngineConfig {
        model_path: config.model_path.clone(),
        max_tokens: 4096,
        temperature: 0.7,
        top_p: 0.9,
        context_length: config.context_length,
        use_metal: !config.cpu,
        memory_limit_bytes: 0,
        metallib_path: String::new(),
    };

    let engine = CrabInferEngine::new(engine_config)?;
    let model_info = engine.model_info()?;
    let model_id = model_info.model_name.clone();

    Ok((Arc::new(engine), model_info, model_id))
}

/// Map an HF `model_type` to our chat template architecture name.
pub(crate) fn chat_template_arch(model_type: &str) -> &'static str {
    match model_type {
        "qwen2" | "qwen2_5" => "qwen2",
        "qwen3" | "qwen3_5" => "qwen2", // Qwen3 uses ChatML like Qwen2
        "qwen2_moe" | "qwen3_moe" => "qwen2", // Qwen MoE: ChatML
        "qwen4_exp" | "qwen4exp" | "qwen4" => "qwen4", // reasoning-effort turn + <think> prompt
        "phi3" | "phi" => "phi3",
        "gemma" | "gemma2" | "gemma3" => "gemma3",
        "mistral" => "mistral",
        // Encoder-only models don't use chat templates but need a
        // valid architecture name (not "llama") to avoid confusion.
        "bert" | "nomic_bert" => "bert",
        _ => "llama",
    }
}

/// Startup warning for `--kv k8v4` (13-09, KVQ-04). k8v4 passes the strict
/// perplexity / top-1 / KL limits but fails the frozen v1 chunked-vs-single-shot
/// prefix check (docs/validation/kv-quality-k8v4.md), so it ships experimental.
pub const K8V4_EXPERIMENTAL_WARNING: &str = "--kv k8v4 is experimental: it did not pass the full v1 KV quality gate \
     (chunked prefill can change greedy output earlier than with fp16; see docs/validation/kv-quality-k8v4.md). \
     Use --kv int8 for a validated quantized KV cache.";

/// Verify-row cap for speculative decoding (15-06, DRAFT-04 on GPU).
///
/// GGUF quantized matmuls on CUDA (candle `mul_mat_vec_via_q8_1`) run the
/// same per-row reduction (4 warps) for 1..=4 rows, but switch to 2 warps for
/// 5..=8 rows and to MMQ above 8. With int8 re-quantized activations the
/// changed summation order grows to ~0.5 logits on SmolLM2-360M Q8_0 (3060),
/// so a verify forward of more than 4 rows can flip greedy tokens that a
/// 1-row decode would not. Capping the verify at 4 rows keeps GGUF verify
/// bit-identical to plain decode (k <= 3 at batch 1). Other models keep the
/// SpecConfig default. `CRABINFER_SPEC_MAX_VERIFY_ROWS` overrides (>= 2).
pub fn spec_max_verify_rows(gguf_on_cuda: bool, env: Option<&str>) -> usize {
    let default = crabinfer_core::serving::draft::SpecConfig::default().max_verify_rows;
    if let Some(v) = env {
        match v.trim().parse::<usize>() {
            Ok(n) if n >= 2 => return n,
            _ => tracing::warn!("CRABINFER_SPEC_MAX_VERIFY_ROWS={v:?} ignored (expected an integer >= 2)"),
        }
    }
    if gguf_on_cuda { 4.min(default) } else { default }
}

/// MiMo-7B-RL `--spec mtp` vs `--spec off` tok/s ratio on Metal (22-05).
const METAL_MTP_AB_RATIO: &str = "0.92";

/// Draft sources `--spec auto` must not use. On Metal, MTP is excluded from
/// auto (also the default, no `--spec`): MiMo-7B-RL `--spec mtp` loses its
/// A/B against `--spec off` there (docs/validation/spec-mtp-metal-v1.2.md).
/// An explicit `--spec mtp` still enables it; CPU/CUDA are unchanged. Pure:
/// the caller passes `device.is_metal()` and the raw `--spec` value.
pub fn spec_auto_exclusions(
    is_metal: bool,
    explicit_spec: Option<&str>,
) -> Vec<crabinfer_core::serving::draft::DraftKind> {
    use crabinfer_core::serving::draft::{DraftKind, SpecMode};
    let auto = match explicit_spec {
        None => true,
        Some(s) => s.parse::<SpecMode>() == Ok(SpecMode::Auto),
    };
    if is_metal && auto { vec![DraftKind::Mtp] } else { Vec::new() }
}

/// Template family named by the model's own Jinja `chat_template`, from its
/// control tokens. `None` when the template is not one we render.
fn chat_template_family(template: &str) -> Option<&'static str> {
    if template.contains("<|im_start|>") {
        // Phi-4 style `<|im_start|>role<|im_sep|>` is not plain ChatML.
        (!template.contains("<|im_sep|>")).then_some("chatml")
    } else if template.contains("<|start_header_id|>") {
        Some("llama")
    } else if template.contains("<start_of_turn>") {
        Some("gemma3")
    } else if template.contains("<|user|>") && template.contains("<|end|>") {
        Some("phi3")
    } else {
        None
    }
}

/// Chat template architecture for a model.
///
/// There is no Jinja renderer, so the model's own `chat_template`
/// (tokenizer_config.json or GGUF `tokenizer.chat_template`) picks the
/// family when present; without one, ChatML control tokens in the vocab
/// (and no Llama-3 header tokens) mean ChatML. Otherwise `heuristic` (the
/// architecture-derived name) is kept. Models whose heuristic already renders
/// ChatML (Qwen) keep their label. Qwen4 (GGUF `qwen4exp`) is always the
/// `qwen4` family: its template has ChatML markers, but plain ChatML would drop
/// the reasoning-effort system turn and the `<think>` generation prompt.
pub(crate) fn detect_chat_arch(heuristic: &str, chat_template: Option<&str>, vocab_has: impl Fn(&str) -> bool) -> String {
    if matches!(heuristic, "qwen4exp" | "qwen4_exp" | "qwen4") {
        return "qwen4".to_string();
    }
    let family = match chat_template {
        Some(t) => chat_template_family(t),
        None => (vocab_has("<|im_start|>") && !vocab_has("<|start_header_id|>")).then_some("chatml"),
    };
    match family {
        Some("chatml") if matches!(heuristic, "qwen2" | "qwen3") => heuristic.to_string(),
        Some(f) => f.to_string(),
        None => heuristic.to_string(),
    }
}

/// `chat_template` from `<dir>/tokenizer_config.json`: a string, or a list of
/// `{name, template}` (the `default` entry, else the first).
pub(crate) fn safetensors_chat_template(dir: &std::path::Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    match v.get("chat_template")? {
        serde_json::Value::String(t) => Some(t.clone()),
        serde_json::Value::Array(list) => {
            let pick = list
                .iter()
                .find(|e| e.get("name").and_then(|n| n.as_str()) == Some("default"))
                .or_else(|| list.first())?;
            pick.get("template").and_then(|t| t.as_str()).map(str::to_string)
        }
        _ => None,
    }
}

/// Vocab heuristic EOS, used only when the model metadata names none.
fn heuristic_eos(vocab: impl Fn(&str) -> Option<u32>) -> Option<u32> {
    ["<|endoftext|>", "<|end|>", "</s>", "<|eot_id|>", "<|end_of_text|>"]
        .iter()
        .find_map(|t| vocab(t))
}

fn push_unique(ids: &mut Vec<u32>, id: u32) {
    if !ids.contains(&id) {
        ids.push(id);
    }
}

/// `eos_token_id` of a HF config JSON: an int or a list of ints.
fn json_eos_ids(v: Option<&serde_json::Value>) -> Vec<u32> {
    let to_u32 = |x: &serde_json::Value| x.as_u64().and_then(|n| u32::try_from(n).ok());
    match v.and_then(|v| v.get("eos_token_id")) {
        Some(serde_json::Value::Array(list)) => list.iter().filter_map(to_u32).collect(),
        Some(x) => to_u32(x).into_iter().collect(),
        None => Vec::new(),
    }
}

/// Union of `eos_token_id` from config.json then generation_config.json
/// (each an int or a list), deduplicated in that order.
fn union_eos_ids(config: Option<&serde_json::Value>, generation_config: Option<&serde_json::Value>) -> Vec<u32> {
    let mut ids = Vec::new();
    for id in json_eos_ids(config).into_iter().chain(json_eos_ids(generation_config)) {
        push_unique(&mut ids, id);
    }
    ids
}

/// Stop token ids of a safetensors model: [`union_eos_ids`] of its config
/// files; the vocab heuristic (else 2) only when neither names any. The
/// first id is the primary EOS.
pub(crate) fn resolve_safetensors_eos(
    config: Option<&serde_json::Value>,
    generation_config: Option<&serde_json::Value>,
    heuristic: impl FnOnce() -> Option<u32>,
) -> Vec<u32> {
    let mut ids = union_eos_ids(config, generation_config);
    if ids.is_empty() {
        ids.push(heuristic().unwrap_or(2));
    }
    ids
}

/// [`resolve_safetensors_eos`] for a model directory.
pub(crate) fn safetensors_eos_ids(dir: &std::path::Path, tokenizer: &tokenizers::Tokenizer) -> Vec<u32> {
    let ids = model_config_eos_ids(dir);
    if ids.is_empty() {
        return vec![heuristic_eos(|t| tokenizer.token_to_id(t)).unwrap_or(2)];
    }
    ids
}

/// Stop token ids of a GGUF model: `tokenizer.ggml.eos_token_id` (else the
/// vocab heuristic, else 2), plus the chat template's end-of-turn token when
/// the vocab has it: `<|im_end|>` for ChatML families, `<|eot_id|>` for Llama 3.
pub(crate) fn resolve_gguf_eos(gguf_eos: Option<u32>, chat_arch: &str, vocab: impl Fn(&str) -> Option<u32>) -> Vec<u32> {
    let mut ids = vec![gguf_eos.or_else(|| heuristic_eos(&vocab)).unwrap_or(2)];
    let end_of_turn = match chat_arch {
        "chatml" | "qwen2" | "qwen3" | "qwen4" => Some("<|im_end|>"),
        "llama" | "llama3" => Some("<|eot_id|>"),
        _ => None,
    };
    if let Some(id) = end_of_turn.and_then(&vocab) {
        push_unique(&mut ids, id);
    }
    ids
}

/// GGUF `tokenizer.chat_template`, if present.
pub(crate) fn gguf_chat_template(ct: &candle_core::quantized::gguf_file::Content) -> Option<String> {
    ct.metadata
        .get("tokenizer.chat_template")
        .and_then(|v| v.to_string().ok())
        .cloned()
}

/// Load the GGUF model directly and create the PagedAttention serving engine.
///
/// When `config.workers > 1`, multiple engine workers are created sharing the
/// same model weights (candle tensors are Arc-based internally) but each with
/// its own KV cache. KV cache blocks are split evenly across workers.
fn load_serving_pool(
    config: &ServerConfig,
    host_ram: &Arc<crabinfer_core::serving::host_ram::HostRamAccountant>,
) -> Result<engine_slot::LoadedEngine, Box<dyn std::error::Error>> {
    use candle_core::quantized::gguf_file;
    use crabinfer_core::serving::engine_loop::{EngineHandle, ServingEngineConfig};
    use crabinfer_core::serving::models::load_model_from_gguf;
    use crabinfer_core::serving::quantization::QuantizationMethod;
    use crabinfer_core::serving::worker_pool::WorkerPool;

    // ── HF repo ids are resolved by resolve_model_source (async, before the load) ──
    if crabinfer_core::serving::hub_download::is_hf_repo_id(&config.model_path) {
        return Err(format!(
            "unresolved HF repo id: call resolve_model_source first ({})",
            config.model_path
        )
        .into());
    }
    let resolved_model_path = std::path::PathBuf::from(&config.model_path);
    let hf_repo_id = config.hf_repo_id.clone();

    let model_path = resolved_model_path.as_path();
    let is_safetensors = crabinfer_core::serving::safetensors_loader::is_safetensors_dir(model_path);

    // ── 23-08 hybrid recurrent gate (QWN4-05), from the GGUF header before
    // any weight load: refused flags fail here; prefix cache, speculation,
    // workers and max_num_seqs are forced on a config copy every later step uses.
    let gguf_arch = if is_safetensors { None } else { gguf_architecture(model_path) };
    let hybrid = match gguf_arch.as_deref() {
        Some(a) => check_hybrid_serving_flags(config, a)?,
        None => HybridOverrides::default(),
    };
    let hybrid_config_storage;
    let config = if hybrid.hybrid {
        hybrid.log();
        let mut c = config.clone();
        hybrid.apply(&mut c);
        hybrid_config_storage = c;
        &hybrid_config_storage
    } else {
        config
    };

    // ── Select device ──
    let device = if config.cpu {
        candle_core::Device::Cpu
    } else {
        // Try CUDA first, then Metal, then CPU
        #[cfg(feature = "cuda")]
        {
            // Dedicated stream + no cudarc event tracking: both are required
            // for CUDA graph capture (see new_capturable_cuda_device).
            crabinfer_core::serving::cuda_graphs::new_capturable_cuda_device(0).unwrap_or_else(|_| {
                tracing::warn!("CUDA device not available, falling back to CPU");
                candle_core::Device::Cpu
            })
        }
        #[cfg(all(not(feature = "cuda"), feature = "metal"))]
        {
            candle_core::Device::new_metal(0).unwrap_or(candle_core::Device::Cpu)
        }
        #[cfg(all(not(feature = "cuda"), not(feature = "metal")))]
        {
            candle_core::Device::Cpu
        }
    };
    tracing::info!("Serving engine device: {:?}", device);
    // 20-03: expert offload and the host KV tier are refused on Metal before
    // any weight load (unified memory; preemption recomputes instead).
    check_metal_serving_flags(config, device.is_metal())?;

    let quantization: QuantizationMethod = config
        .quantization
        .parse()
        .map_err(|e: String| format!("Invalid quantization method: {e}"))?;
    if quantization != QuantizationMethod::None {
        tracing::info!("Weight quantization: {quantization}");
    }

    let kv_cache_dtype: crabinfer_core::serving::quantization::KVCacheDType = config
        .kv_cache_dtype
        .parse()
        .map_err(|e: String| format!("Invalid KV cache dtype: {e}"))?;
    if config.kv_cache_dtype.trim().eq_ignore_ascii_case("k8v4") {
        tracing::warn!("{K8V4_EXPERIMENTAL_WARNING}");
    }

    let serving_dtype: crabinfer_core::serving::quantization::ServingDType = config
        .dtype
        .parse()
        .map_err(|e: String| format!("Invalid dtype: {e}"))?;

    // Resolve the serving dtype to a concrete DType before loading model weights.
    // The model loader uses this to cast linear projection weights to BF16/F16/F32.
    let resolved_serving_dtype = crabinfer_core::serving::quantization::resolve_serving_dtype(
        serving_dtype, &device,
    ).map_err(|e| format!("Dtype resolution failed: {e}"))?;
    // Fail fast on a KV data dtype the device's kernels cannot run (BF16 on
    // Metal) before the weight load; build_engine checks it again.
    crabinfer_core::serving::quantization::check_kv_dtype_for_device(
        kv_cache_dtype.resolve(resolved_serving_dtype),
        &device,
    )?;

    let mut profile_info: Option<ProfileLoad> = None;
    // Weight VRAM: free device memory just before the model load (12-08).
    let vram_free_before_load = crabinfer_core::serving::gpu_memory::device_free_bytes(&device);

    // ── Load model + tokenizer + model info (branching on format) ──
    let mut gguf_chat_arch: Option<String> = None;
    let mut hybrid_state: Option<HybridStateInfo> = None;
    // 23-13: resolve the vision tower before any weight load (a bad
    // --mmproj or several candidates fail fast).
    let mmproj = resolve_mmproj(config)?;
    let (mut model, mut model_info, model_id, tokenizer, eos_token_ids) = if is_safetensors {
        tracing::info!("Detected HuggingFace safetensors directory");
        tracing::info!("Loading paged-attention model from safetensors...");

        // On CUDA, hand the loader a kernel backend so GPTQ/AWQ layers are
        // reformatted for the fused Marlin kernel (no-op for dense models).
        let marlin_backend: Option<std::sync::Arc<dyn crabinfer_core::serving::kernels::KernelBackend>> =
            if device.is_cuda() {
                Some(std::sync::Arc::from(crabinfer_core::serving::kernels::detect_backend(Some(&device))))
            } else {
                None
            };
        let model = if let Some(mut offload_cfg) = config::offload_config(config) {
            // Expert offload (Phase 14): routed experts go to the host arena.
            // 16-05: the arena reserves from this server's accountant (the same
            // Arc the host KV tier uses), never the process-global one.
            offload_cfg.host_ram = Some(host_ram.clone());
            // OFFL-05: fingerprint the checkpoint and try the saved profile.
            profile_info = Some(load_expert_profile(config, model_path, &mut offload_cfg));
            if config.expert_cache_slots.is_none() {
                tracing::warn!(
                    "--expert-cache-slots unset under --expert-offload: 0 VRAM slots per layer, every routed expert runs on the CPU"
                );
            }
            tracing::info!(
                "Expert offload: n_cpu_moe={} cache_slots_per_layer={:?} max_batch={} cpu_threads={:?} pin_gib={:?}",
                offload_cfg.n_cpu_moe,
                offload_cfg.cache_slots_per_layer,
                offload_cfg.max_batch,
                offload_cfg.cpu_threads,
                offload_cfg.pin_gib,
            );
            tracing::info!(
                "expert adapt: {}",
                if offload_cfg.adapt { "on" } else { "off (default; enable with --expert-adapt on)" }
            );
            tracing::info!(
                "expert prefetch: {}",
                if offload_cfg.prefetch { "on" } else { "off (default; enable with --expert-prefetch on)" }
            );
            crabinfer_core::serving::safetensors_loader::load_model_from_safetensors_with_options(
                model_path,
                &device,
                quantization,
                marlin_backend,
                resolved_serving_dtype,
                &crabinfer_core::serving::safetensors_loader::LoadOptions {
                    offload: Some(offload_cfg),
                    ..Default::default()
                },
            )
            .map_err(|e| format!("Failed to load safetensors model with --expert-offload: {e}"))?
        } else {
            let load_options = crabinfer_core::serving::safetensors_loader::LoadOptions {
                weights_via_host: config.weights_via_host,
                embeddings_on_host: config.embeddings_on_host,
                half_lm_head: config.half_lm_head,
                ..Default::default()
            };
            crabinfer_core::serving::safetensors_loader::load_model_from_safetensors_with_options(
                model_path, &device, quantization, marlin_backend, resolved_serving_dtype, &load_options,
            )
            .map_err(|e| format!("Failed to load safetensors model: {e}"))?
        };

        let model_config = model.config();
        // Use the HF repo ID as model name if we downloaded from Hub,
        // otherwise fall back to the directory name.
        let model_name = hf_repo_id.clone().unwrap_or_else(|| {
            model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });
        // Tokenizer: expect tokenizer.json inside the model directory
        let tokenizer_path = model_path.join("tokenizer.json");
        let tokenizer = if tokenizer_path.exists() {
            tracing::info!("Loading tokenizer from: {}", tokenizer_path.display());
            tokenizers::Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| format!("Failed to load tokenizer: {e}"))?
        } else {
            return Err(format!(
                "No tokenizer.json found in {}", model_path.display()
            ).into());
        };

        // Chat template architecture: the model's own chat_template (or ChatML
        // tokens in the vocab) first, config.json model_type as the fallback.
        let architecture = {
            let config_path = model_path.join("config.json");
            let heuristic = if config_path.exists() {
                let config_text = std::fs::read_to_string(&config_path).unwrap_or_default();
                let config_json: serde_json::Value =
                    serde_json::from_str(&config_text).unwrap_or_default();
                let model_type = config_json
                    .get("model_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("llama");
                chat_template_arch(model_type)
            } else {
                "llama"
            };
            let template = safetensors_chat_template(model_path);
            detect_chat_arch(heuristic, template.as_deref(), |t| tokenizer.token_to_id(t).is_some())
        };
        tracing::info!("Chat template: {architecture}");

        let model_info = ModelInfo {
            model_name: model_name.clone(),
            architecture,
            parameter_count: 0, // Not easily available from safetensors without counting
            active_parameter_count: 0,
            quantization: quantization.to_string(),
            file_size_bytes: 0,
            context_length: model_config.max_seq_len as u32,
            vocab_size: model_config.vocab_size as u32,
            is_moe: false,
            expert_count: 0,
            expert_used_count: 0,
        };


        // EOS from generation_config.json / config.json (vocab heuristic fallback)
        let eos = safetensors_eos_ids(model_path, &tokenizer);

        (model, model_info, model_name, tokenizer, eos)
    } else {
        // ── GGUF path ──
        if config.expert_offload {
            return Err(format!(
                "--expert-offload needs a HuggingFace safetensors directory with a symmetric GPTQ MoE checkpoint; GGUF ({}) is not supported",
                model_path.display()
            )
            .into());
        }
        let mut file = std::fs::File::open(model_path)
            .map_err(|e| format!("Failed to open model file: {e}"))?;
        // qwen4exp: read through read_qwen4_gguf so IQ quants get the
        // bartowski refusal message instead of candle's "unknown dtype".
        let ct = if hybrid.hybrid {
            crabinfer_core::serving::models::qwen4::read_qwen4_gguf(&mut file)
                .map_err(|e| format!("Failed to read GGUF content: {e}"))?
        } else {
            gguf_file::Content::read(&mut file).map_err(|e| format!("Failed to read GGUF content: {e}"))?
        };
        if hybrid.hybrid {
            hybrid_state = Some(HybridStateInfo::from_gguf(&ct)?);
        }

        let model_info = extract_model_info(&ct, model_path)?;
        let gguf_template = gguf_chat_template(&ct);
        // Use the HF repo ID if we downloaded from Hub, otherwise use GGUF metadata name
        let model_id = hf_repo_id.clone().unwrap_or_else(|| model_info.model_name.clone());

        let gguf_eos = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok());

        tracing::info!("Loading paged-attention model from GGUF...");
        let model = load_model_from_gguf(ct, &mut file, &device, quantization)
            .map_err(|e| format!("Failed to load model: {e}"))?;

        let tokenizer = load_tokenizer(model_path)?;
        // Chat template from the GGUF's own template (or vocab), applied after
        // arch_name below so error messages keep general.architecture.
        let chat_arch = detect_chat_arch(&model_info.architecture, gguf_template.as_deref(), |t| {
            tokenizer.token_to_id(t).is_some()
        });
        let eos = resolve_gguf_eos(gguf_eos, &chat_arch, |t| tokenizer.token_to_id(t));
        gguf_chat_arch = Some(chat_arch);

        (model, model_info, model_id, tokenizer, eos)
    };

    // ── Detect embedding-only architecture (BERT/NomicBert) ──
    // Encoder-only models have no KV cache, no autoregressive loop, and must
    // bypass the PagedAttention engine entirely. Detect from config.json and
    // return early with a lightweight embedding-only EngineHandle.
    if is_safetensors {
        let config_path = model_path.join("config.json");
        if config_path.exists() {
            let config_text = std::fs::read_to_string(&config_path)
                .unwrap_or_default();
            let arch_probe: crabinfer_core::serving::safetensors_loader::HfArchitectureProbe =
                serde_json::from_str(&config_text).unwrap_or_default();
            let architecture = crabinfer_core::serving::safetensors_loader::ModelArchitecture::detect_checked(
                &arch_probe.architectures,
                arch_probe.model_type.as_deref(),
            )?;
            if architecture.is_embedding_only() {
                tracing::info!(
                    "Detected embedding-only model ({:?}) — skipping PagedAttention engine",
                    architecture
                );
                let handle = EngineHandle::new_embedding_only(model, tokenizer);
                let pool = WorkerPool::new(vec![handle]);
                tracing::info!("Embedding-only serving engine started");
                let tokenizer = Arc::new(crabinfer_core::serving::tokenizer_cache::CachedTokenizer::new(
                    pool.tokenizer().clone(),
                    2048,
                ));
                return Ok(engine_slot::LoadedEngine {
                    pool,
                    device,
                    max_model_len: model_info.context_length as usize,
                    model_info,
                    model_id,
                    tokenizer,
                    kv_budget: None,
                    load_secs: 0.0,
                    effective_config: config.clone(),
                    autofit: None,
                    offload: None,
                    host_kv: None,
                    features: Default::default(),
                });
            }
        }
    }

    // ── 23-13 vision tower: on the model device before the weights are
    // measured (it counts as weights for the KV budget) and before any
    // worker clone (clone_model shares it).
    let vision = match mmproj.as_deref() {
        Some(p) => {
            let t0 = std::time::Instant::now();
            model.load_vision_tower(p).map_err(|e| format!("Failed to load the vision tower {}: {e}", p.display()))?;
            tracing::info!(
                "Vision tower loaded from {} in {:.2}s (image input on; images above {} px are downscaled)",
                p.display(),
                t0.elapsed().as_secs_f64(),
                config.max_image_pixels
            );
            true
        }
        None => {
            if hybrid.hybrid {
                tracing::info!("No vision tower (no mmproj*.gguf next to the model, or --mmproj none): image input off");
            }
            false
        }
    };

    // Weights only: measured before the draft model and the KV pool exist.
    let weights_vram_bytes = match (vram_free_before_load, crabinfer_core::serving::gpu_memory::device_free_bytes(&device)) {
        (Some(before), Some(after)) => before.saturating_sub(after) as u64,
        _ => 0,
    };
    if weights_vram_bytes > 0 {
        tracing::info!("Model weights VRAM: {:.3} GiB", weights_vram_bytes as f64 / (1u64 << 30) as f64);
    }
    // 23-08: the loaded runner must agree with the arch list, so a hybrid
    // model can never be served through a path that skipped the gate.
    if model.is_hybrid_recurrent() != hybrid.hybrid {
        return Err(format!(
            "{}: the model {} recurrent state outside the paged KV cache but the hybrid gate classified the file as {} \
             (HYBRID_RECURRENT_ARCHS = {HYBRID_RECURRENT_ARCHS:?})",
            gguf_arch.as_deref().unwrap_or("model"),
            if model.is_hybrid_recurrent() { "keeps" } else { "keeps no" },
            if hybrid.hybrid { "hybrid" } else { "not hybrid" },
        )
        .into());
    }
    if let Some(hs) = hybrid_state.as_ref() {
        // The PLE table is host-resident (mmap row gather): it is not part of
        // the GPU allocation measured above (used for the Metal weights guard
        // and the KV budget), but it does take host RAM.
        const GIB: f64 = (1u64 << 30) as f64;
        tracing::info!(
            "{}: weights on the GPU {:.2} GiB (measured), host-resident PLE table {:.2} GiB (mmap, host RAM; not counted as GPU weights)",
            hybrid.arch,
            weights_vram_bytes as f64 / GIB,
            hs.ple_host_bytes as f64 / GIB,
        );
    }

    let model_config = model.config().clone();
    tracing::info!("EOS token IDs: {eos_token_ids:?}");
    let eos_token_id = eos_token_ids[0];

    // ── Expert offload: single worker, batch cap, KV-friendly context ──
    // Applied before the KV budget so every downstream use (budget split,
    // worker loop, scheduler, engine max_model_len) sees the clamped values.
    let offload_config_storage;
    let mut offload_state = None;
    let config = if config.expert_offload {
        let store = model
            .expert_store()
            .ok_or("--expert-offload: model has no routed experts to offload")?;
        let limits = config::apply_offload_limits(
            config.workers,
            config.max_num_seqs,
            config.offload_max_batch,
            config.max_model_len,
            model_config.max_seq_len,
        );
        for w in &limits.warnings {
            tracing::warn!("{w}");
        }
        let r = store.report();
        tracing::info!(
            "Expert offload: arena {:.1} MiB ({:.1} MiB pinned), cache {:.1} MiB, workers={} max_num_seqs={} max_model_len={}",
            r.arena_bytes as f64 / (1u64 << 20) as f64,
            r.pinned_bytes as f64 / (1u64 << 20) as f64,
            r.cache_bytes as f64 / (1u64 << 20) as f64,
            limits.workers,
            limits.max_num_seqs,
            limits.max_model_len,
        );
        offload_state = Some(state::OffloadState {
            store,
            workers: limits.workers,
            max_batch: limits.max_num_seqs,
            max_model_len: limits.max_model_len,
            cache_budget_bytes: 0,
            vram_floor: 0,
            budget_table: String::new(),
            profile_path: profile_info.as_ref().and_then(|p| p.path.clone()),
            profile_loaded: profile_info.as_ref().is_some_and(|p| p.loaded),
            profile_rejected: profile_info.as_ref().map_or(0, |p| p.rejected),
        });
        let (max_num_batched_tokens, chunk_note) = config::offload_batched_tokens(config.max_num_batched_tokens);
        if let Some(n) = chunk_note {
            tracing::info!("{n}");
        }
        offload_config_storage = ServerConfig {
            workers: limits.workers,
            max_num_seqs: limits.max_num_seqs,
            max_model_len: Some(limits.max_model_len),
            max_num_batched_tokens,
            ..config.clone()
        };
        &offload_config_storage
    } else {
        config
    };

    // ── Speculation mode + draft model (loaded before the KV budget is
    // measured so the draft weights count as used memory) ──
    let spec_mode = config.resolve_spec_mode().map_err(|e| format!("Invalid --spec: {e}"))?;
    let draft_model = load_draft_model(config, spec_mode, &model_config, &device, quantization, resolved_serving_dtype)?;

    // ── Calculate KV cache budget from measured memory (after weights loaded) ──
    // CUDA: total VRAM x --gpu-memory-utilization minus VRAM already used minus an
    // activation reserve. Metal: the GPU working-set limit instead of VRAM, the
    // current GPU allocation as "used", and a demand cap (see kv_blocks_for).
    // Other devices: legacy RAM heuristic. The budget is split
    // once across all workers (and the draft model share).
    let num_workers = config.workers.max(1);
    // Architecture name for error messages (config.json model_type for
    // safetensors, GGUF general.architecture otherwise).
    let arch_name = if is_safetensors {
        std::fs::read_to_string(model_path.join("config.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.get("model_type").and_then(|m| m.as_str()).map(str::to_string))
            .unwrap_or_else(|| model_info.architecture.clone())
    } else {
        model_info.architecture.clone()
    };
    if let Some(a) = gguf_chat_arch.take() {
        tracing::info!("Chat template: {a}");
        model_info.architecture = a;
    }
    // The target cache has num_kv_layers() layers (target + MTP layers); the
    // KvCacheSpec counts data plus scale planes for quantized modes.
    let kv_model_config = kv_layer_config(model.as_ref());
    let reserve = crabinfer_core::serving::gpu_memory::activation_reserve(
        &kv_model_config,
        config.max_num_batched_tokens,
        config.max_num_seqs,
        num_workers,
    );
    let budget = crabinfer_core::serving::gpu_memory::MemoryBudget::from_device(
        &device,
        config.gpu_memory_utilization,
        reserve,
    );
    if budget.source == crabinfer_core::serving::gpu_memory::BudgetSource::MetalWorkingSet {
        metal_weights_guard(&budget, config.gpu_memory_utilization, config.kv_cache_memory_bytes)?;
    }
    // 23-08: reserve the recurrent state pool before sizing the KV pool. The
    // pool allocates lazily, so it is not in `used_now` yet; every slot can
    // hold a sequence of the effective max_model_len (the indexer pool grows
    // with it), and at most max_num_seqs slots are live at once.
    let budget = match hybrid_state.as_ref() {
        Some(hs) => {
            let max_len = config.max_model_len.unwrap_or(model_config.max_seq_len);
            let live_slots = hybrid.state_slots.min(config.max_num_seqs.max(1));
            let per_slot = hs.layout.bytes_per_slot(max_len);
            let reserved = per_slot.saturating_mul(live_slots as u64);
            const MB: f64 = 1e6;
            tracing::info!(
                "qwen4 state: {live_slots} slots x {:.1} MB = {:.1} MB reserved (max_model_len {max_len}, {} slots configured)",
                per_slot as f64 / MB,
                reserved as f64 / MB,
                hybrid.state_slots,
            );
            crabinfer_core::serving::gpu_memory::MemoryBudget {
                used_now: budget.used_now.saturating_add(reserved as usize),
                ..budget
            }
        }
        None => budget,
    };
    if let Some(n) = config.kv_cache_memory_bytes {
        tracing::info!("KV budget pinned by --kv-cache-memory-bytes: {n} bytes (device-derived budget ignored)");
    }
    let kv_plan = kv_blocks_for(
        config,
        &model_config,
        model.num_kv_layers(),
        resolved_serving_dtype,
        &budget,
        draft_model.is_some().then_some(0.15),
    )
    .map_err(|e| format!("{arch_name}: {e}"))?;
    let bytes_per_block = kv_plan.bytes_per_block;
    let split = kv_plan.split.clone();
    let target_blocks = split.blocks_per_worker;
    // Draft KV: the split's draft share is in TARGET block units; re-size it
    // with the DRAFT model's config in the float serving dtype (the draft
    // cache never uses a quantized KV mode, and always uses kernels::BLOCK_SIZE).
    let draft_bytes_per_block = draft_model
        .as_ref()
        .map(|d| {
            crabinfer_core::serving::quantization::KvCacheSpec::new(
                crabinfer_core::serving::quantization::KVCacheDType::Auto,
                resolved_serving_dtype,
                d.config(),
                d.config().num_layers,
                crabinfer_core::serving::kernels::BLOCK_SIZE,
            )
            .map(|s| s.bytes_per_block())
        })
        .transpose()
        .map_err(|e| format!("draft KV spec: {e}"))?;
    let draft_info = match (split.draft_blocks, draft_bytes_per_block) {
        (Some(b), Some(dbpb)) => Some(draft_kv_blocks(b, bytes_per_block, dbpb)),
        _ => None,
    };
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    tracing::info!(
        "KV budget: source={} total={:.2}GB fraction={:.2} used_now={:.2}GB reserve={:.2}GB kv={:.2}GB workers={} blocks_per_worker={} bytes_per_block={} kv_mode={}",
        budget.source.label(),
        budget.total as f64 / GB,
        budget.fraction,
        budget.used_now as f64 / GB,
        budget.activation_reserve as f64 / GB,
        split.kv_bytes as f64 / GB,
        num_workers,
        target_blocks,
        bytes_per_block,
        kv_plan.kv_mode,
    );
    // kv_blocks_for refuses budgets below the block floor (floor_override).
    {
        let allocated = num_workers * target_blocks * bytes_per_block
            + draft_info.unwrap_or(0) * draft_bytes_per_block.unwrap_or(0);
        if allocated > split.kv_bytes {
            if kv_plan.spec.is_quantized() {
                return Err(format!(
                    "KV allocation {allocated} bytes exceeds the KV budget {} bytes for --kv {}",
                    split.kv_bytes, kv_plan.kv_mode
                )
                .into());
            }
            debug_assert!(allocated <= split.kv_bytes);
            tracing::warn!("KV allocation {allocated} exceeds budget {}", split.kv_bytes);
        }
    }
    tracing::info!(
        "KV cache: {target_blocks} blocks/worker ({} tokens capacity, block_size={})",
        target_blocks * config.block_size,
        config.block_size,
    );
    let kv_report = state::KvBudgetReport {
        budget_bytes: split.kv_bytes as u64,
        bytes_per_block: bytes_per_block as u64,
        blocks_per_worker: target_blocks as u64,
        workers: num_workers as u64,
        kv_mode: kv_plan.kv_mode.clone(),
        weights_vram_bytes,
        device_working_set_bytes: if budget.source
            == crabinfer_core::serving::gpu_memory::BudgetSource::MetalWorkingSet
        {
            budget.total as u64
        } else {
            0
        },
    };

    // ── host KV tier (16-05): size it after the model (and expert arena) load ──
    // The arena reservation is already committed, so `auto` sizes from the
    // post-arena available RAM.
    let (host_kv_engine, host_kv_report) = {
        use crabinfer_core::serving::engine_loop::HostKvEngineConfig;
        const MIB: u64 = 1 << 20;
        let is_cuda = device.is_cuda();
        let swap_gib = (config.swap_space != 0.0).then_some(config.swap_space);
        // On Metal a requested tier was refused by check_metal_serving_flags, and
        // the simulated-RAM test override must not turn `auto` on there either:
        // Metal always resolves to the default-off path here.
        let auto_capable =
            !device.is_metal() && (is_cuda || config.host_ram_simulated_available_mib.is_some());
        let (size, source) = resolve_host_kv_size(
            config.host_kv_cache_mib.as_deref(),
            swap_gib,
            auto_capable,
        )?;
        let available_at_sizing = host_ram.available();
        let floor = host_ram.free_floor();
        let mut total = match size {
            HostKvSize::Auto => auto_host_kv_budget(available_at_sizing, floor),
            HostKvSize::Mib(n) => n.saturating_mul(MIB),
        };
        if total > 0 && config.disable_prefix_cache {
            tracing::warn!("host KV tier needs the prefix cache; disabled");
            total = 0;
        }
        let mut per_worker = host_kv_per_worker(total, num_workers);
        let fingerprint = if per_worker > 0 {
            match host_kv_model_fingerprint(model_path, &config.quantization, &format!("{resolved_serving_dtype:?}")) {
                Ok(fp) => Some(fp),
                Err(e) => {
                    tracing::warn!("host KV tier: cannot fingerprint {}: {e}; tier disabled", model_path.display());
                    per_worker = 0;
                    None
                }
            }
        } else {
            None
        };
        let total = per_worker * num_workers as u64;
        tracing::info!(
            "host KV tier: {} MiB ({source}), {} MiB/worker, floor {} MiB, pinned={is_cuda}",
            total / MIB,
            per_worker / MIB,
            floor / MIB,
        );
        let engine_cfg = fingerprint.map(|fp| {
            let mut hk = HostKvEngineConfig::new(per_worker, host_ram.clone());
            hk.model_fingerprint = fp;
            hk.want_pinned = is_cuda;
            hk.chunk_bytes = HOST_KV_CHUNK_BYTES.min(per_worker);
            hk.restore.min_restore_blocks = config.host_kv_min_restore_blocks;
            hk.pin.enabled = config.auto_pin_prefix;
            hk.pin.max_tokens = config.pin_prefix_max_tokens;
            hk
        });
        let report = state::HostKvReport {
            budget_bytes: total,
            per_worker_bytes: per_worker,
            source: source.to_string(),
            pinned: is_cuda && total > 0,
            available_at_sizing,
        };
        (engine_cfg, report)
    };

    // ── Parse LoRA modules ──
    let lora_modules = if let Some(ref lora_str) = config.lora_modules {
        crabinfer_core::serving::lora::parse_lora_modules(lora_str)
            .map_err(|e| format!("Failed to parse --lora-modules: {e}"))?
    } else {
        Vec::new()
    };

    if config.enable_lora {
        tracing::info!(
            "LoRA serving enabled: max_loras={}, registered adapters={}",
            config.max_loras,
            lora_modules.len(),
        );
        for (name, path) in &lora_modules {
            tracing::info!("  LoRA adapter: {} -> {}", name, path);
        }
    }

    // ── Create engine ──
    // Workers share one CUDA stream (and the model weights living on it).
    // Stream capture records every launch on that stream, so one worker
    // capturing while another decodes would splice foreign kernels into the
    // graph. Multi-worker serving therefore runs eager.
    let enforce_eager = if num_workers > 1 && !config.enforce_eager && device.is_cuda() {
        tracing::info!("CUDA graphs: disabled for --workers {num_workers} (workers share one CUDA stream)");
        true
    } else {
        config.enforce_eager
    };
    let engine_config = ServingEngineConfig {
        max_num_seqs: config.max_num_seqs,
        max_num_batched_tokens: config.max_num_batched_tokens,
        block_size: config.block_size,
        num_kv_cache_blocks: Some(target_blocks),
        enable_prefix_cache: !config.disable_prefix_cache,
        enforce_eager,
        gpu_memory_utilization: config.gpu_memory_utilization,
        quantization,
        kv_cache_dtype,
        serving_dtype,
        max_model_len: config.max_model_len,
        enable_lora: config.enable_lora,
        max_loras: config.max_loras,
        lora_modules,
        tensor_parallel_size: config.tensor_parallel_size,
        pipeline_parallel_stages: config.pipeline_parallel_stages,
        extra_eos_token_ids: eos_token_ids[1..].to_vec(),
        host_kv: host_kv_engine,
        ..ServingEngineConfig::default()
    };

    if config.pipeline_parallel_stages > 1 {
        tracing::info!(
            "Pipeline parallelism: {} stages (model layers will be partitioned)",
            config.pipeline_parallel_stages,
        );
    }

    if config.tensor_parallel_size > 1 {
        tracing::info!(
            "Tensor parallelism: {} GPUs (model weights will be sharded)",
            config.tensor_parallel_size,
        );
    }

    // ── Prepare for multi-worker mode ──
    // If more than 1 worker is requested, keep a clone-capable reference
    // to the model and clone tokenizer/device/config so we can create
    // additional workers after the first. clone_model() is cheap: candle
    // tensors share storage via Arc.
    let model_for_cloning: Option<Box<dyn crabinfer_core::serving::models::ModelRunner>> =
        if num_workers > 1 {
            Some(model.clone_model())
        } else {
            None
        };

    // Pre-clone values consumed by EngineHandle::start() that we need
    // again for additional workers.
    let extra_tokenizer = if num_workers > 1 { Some(tokenizer.clone()) } else { None };
    let extra_device = if num_workers > 1 { Some(device.clone()) } else { None };

    // ── Speculative drafting setup ──
    // Every worker gets a SpecRuntime with the resolved mode; only worker 0
    // gets the draft model (the Model source). The engine adds the ngram
    // source (ngram/auto) and the MTP source (any mode but off, MTP models)
    // on every worker.
    use crabinfer_core::serving::draft::SpecConfig;
    use crabinfer_core::serving::engine_loop::SpecSetup;
    let max_verify_rows = spec_max_verify_rows(
        !is_safetensors && device.is_cuda(),
        std::env::var("CRABINFER_SPEC_MAX_VERIFY_ROWS").ok().as_deref(),
    );
    let spec_config = SpecConfig {
        mode: spec_mode,
        num_draft_tokens: config.num_draft_tokens.max(1) as usize,
        mtp_depth: config.mtp_depth.max(1),
        max_num_batched_tokens: config.max_num_batched_tokens,
        max_verify_rows,
        selector: crabinfer_core::serving::draft::SelectorConfig {
            dwell: config.spec_dwell,
            ..Default::default()
        },
        auto_exclude: spec_auto_exclusions(device.is_metal(), config.spec.as_deref()),
        ..SpecConfig::default()
    };
    if spec_config.auto_exclude.contains(&crabinfer_core::serving::draft::DraftKind::Mtp) {
        tracing::info!(
            "Speculative drafting: MTP excluded from --spec auto on Metal (A/B {METAL_MTP_AB_RATIO}x vs off; \
             docs/validation/spec-mtp-metal-v1.2.md); use --spec mtp to enable"
        );
    }
    tracing::info!(
        "Speculation: mode={:?} k={} max_verify_rows={}",
        spec_config.mode,
        spec_config.num_draft_tokens,
        spec_config.max_verify_rows
    );

    // /metrics capability flags from the effective engine config (23-08).
    let features = state::ModelFeatures {
        vision,
        hybrid_recurrent: hybrid.hybrid,
        prefix_cache_enabled: engine_config.enable_prefix_cache,
        spec_enabled: spec_config.mode != crabinfer_core::serving::draft::SpecMode::Off,
    };

    let draft_state = match (draft_model, draft_info) {
        (Some(draft_model), Some(draft_blocks)) => {
            use crabinfer_core::serving::speculative::{SpeculativeConfig, SpeculativeState};
            let k = spec_config.num_draft_tokens;
            let legacy_cfg = SpeculativeConfig {
                num_draft_tokens: k,
                adaptive: false,
                min_draft_tokens: 1,
                max_draft_tokens: 8,
                shared_kv_cache: false,
            };
            // Draft KV in the float serving dtype (never a quantized KV mode).
            let speculative = SpeculativeState::new(
                draft_model,
                &device,
                draft_blocks,
                legacy_cfg,
                resolved_serving_dtype,
            )
            .map_err(|e| format!("Failed to create speculative state: {e}"))?;
            tracing::info!(
                "Draft model: K={}, draft KV blocks={} ({:.2}GB, {:?})",
                k,
                draft_blocks,
                (draft_blocks * draft_bytes_per_block.unwrap_or(0)) as f64 / GB,
                resolved_serving_dtype,
            );
            Some(speculative)
        }
        _ => None,
    };

    let sizing_device = device.clone();
    let handle = EngineHandle::start_with_spec(
        model,
        tokenizer,
        eos_token_id,
        device,
        engine_config.clone(),
        SpecSetup { config: spec_config.clone(), draft: draft_state },
    )
    .map_err(|e| format!("Failed to start serving engine ({arch_name}): {e}"))?;

    // ── Wrap in WorkerPool ──
    // For num_workers == 1, this is a thin wrapper with no overhead.
    // For num_workers > 1, additional workers are created by cloning the
    // model (sharing Arc-based weight tensors) and starting separate
    // EngineHandle instances. Each worker gets its own KV cache, scheduler,
    // and engine thread. Requests are distributed round-robin.
    let mut handles = vec![handle];

    if num_workers > 1 {
        tracing::info!(
            "Multi-worker mode: {} workers requested (model weight sharing via Arc tensors)",
            num_workers,
        );

        // The KV budget was split once across workers above (blocks_per_worker each).
        // All workers share model weights via tensor Arc cloning.
        let blocks_per_worker = target_blocks;
        let model_template = model_for_cloning
            .expect("model_for_cloning must be Some when num_workers > 1");
        let tok = extra_tokenizer.expect("extra_tokenizer must be Some when num_workers > 1");
        let dev = extra_device.expect("extra_device must be Some when num_workers > 1");

        for worker_idx in 1..num_workers {
            let cloned_model = model_template.clone_model();
            let worker_config = ServingEngineConfig {
                num_kv_cache_blocks: Some(blocks_per_worker),
                ..engine_config.clone()
            };

            let worker_handle = EngineHandle::start_with_spec(
                cloned_model,
                tok.clone(),
                eos_token_id,
                dev.clone(),
                worker_config,
                SpecSetup { config: spec_config.clone(), draft: None },
            )
            .map_err(|e| format!("Failed to start worker {worker_idx}: {e}"))?;

            handles.push(worker_handle);
            tracing::info!("Worker {worker_idx} started ({blocks_per_worker} KV blocks)");
        }
    }

    let policy = parse_routing_policy(config.routing_policy.as_deref());
    let pool = WorkerPool::new_with_policy(handles, policy, config.block_size);

    if let Some(ns) = pool.host_kv_namespace() {
        tracing::info!(
            "host KV namespace: {} (kv_mode={}, data_dtype={})",
            ns.hex,
            ns.kv_mode,
            ns.data_dtype
        );
    }

    tracing::info!(
        "PagedAttention serving engine started ({} worker{})",
        pool.num_workers(),
        if pool.num_workers() == 1 { "" } else { "s" },
    );

    // ── Expert offload: size the VRAM expert cache LAST (OFFL-03) ──
    // Weights, KV (capped above) and the ring are allocated now; activations
    // are reserved explicitly.
    if let Some(ref mut o) = offload_state {
        size_expert_cache(
            config,
            o,
            &sizing_device,
            &CacheSizingInputs {
                kv_blocks: num_workers * target_blocks,
                bytes_per_block,
                budget_reserve: reserve as u64,
                weights_vram_bytes,
                attn_heads: (kv_model_config.num_heads, kv_model_config.num_kv_heads, kv_model_config.head_size),
            },
        )?;
    }

    let tokenizer = Arc::new(crabinfer_core::serving::tokenizer_cache::CachedTokenizer::new(
        pool.tokenizer().clone(),
        2048,
    ));
    Ok(engine_slot::LoadedEngine {
        pool,
        device: sizing_device,
        model_info,
        model_id,
        tokenizer,
        kv_budget: Some(kv_report),
        max_model_len: config.max_model_len.unwrap_or(model_config.max_seq_len),
        load_secs: 0.0,
        effective_config: config.clone(),
        autofit: None,
        offload: offload_state,
        host_kv: Some(host_kv_report),
        features,
    })
}

/// Recurrent state facts of a hybrid GGUF, read from its metadata before the
/// weight load (23-08 memory sizing).
struct HybridStateInfo {
    /// Slot layout (the same one the model builds); `bytes_per_slot(max_len)`.
    layout: crabinfer_core::serving::models::qwen4_state::StateLayout,
    /// Bytes of the host-resident `per_layer_token_embd` table (0 if absent).
    ple_host_bytes: u64,
}

impl HybridStateInfo {
    fn from_gguf(ct: &candle_core::quantized::gguf_file::Content) -> Result<Self, String> {
        let c = crabinfer_core::serving::models::qwen4::Qwen4Config::from_gguf(ct)
            .map_err(|e| format!("qwen4exp config: {e}"))?;
        let ple_host_bytes = ct
            .tensor_infos
            .get("per_layer_token_embd.weight")
            .map(|t| {
                let dt = t.ggml_dtype;
                (t.shape.elem_count() / dt.block_size() * dt.type_size()) as u64
            })
            .unwrap_or(0);
        Ok(Self { layout: crabinfer_core::serving::models::qwen4_state::StateLayout::new(&c), ple_host_bytes })
    }
}

/// Outcome of the startup expert-profile lookup.
struct ProfileLoad {
    /// Where the profile is read from and saved to (None: no fingerprint).
    path: Option<std::path::PathBuf>,
    loaded: bool,
    /// 1 when a file was present but rejected (mismatch or corrupt).
    rejected: u64,
}

/// Fingerprint the checkpoint, try `--expert-profile` (or the default path)
/// and seed `cfg` with it (OFFL-05). Never fails startup: a missing,
/// mismatched or corrupt file only logs and leaves the profile empty.
fn load_expert_profile(
    config: &ServerConfig,
    model_dir: &std::path::Path,
    cfg: &mut crabinfer_core::serving::expert_offload::OffloadConfig,
) -> ProfileLoad {
    use crabinfer_core::serving::expert_offload::profile::{self, ExpertProfile, ProfileError};
    let fp = match profile::fingerprint(model_dir) {
        Ok(fp) => fp,
        Err(e) => {
            tracing::warn!("expert profile: cannot fingerprint {}: {e}; profile disabled", model_dir.display());
            return ProfileLoad { path: None, loaded: false, rejected: 0 };
        }
    };
    let path = config.expert_profile.clone().unwrap_or_else(|| profile::default_profile_path(&fp));
    let model_id = model_dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    cfg.profile_identity = Some((fp.clone(), model_id));
    match ExpertProfile::load(&path, &fp) {
        Ok(p) => {
            tracing::info!(
                "expert profile: loaded {} ({} decode tokens seen); cache fill and pin order follow it",
                path.display(),
                p.decode_tokens_seen
            );
            cfg.profile_seed = Some(p);
            ProfileLoad { path: Some(path), loaded: true, rejected: 0 }
        }
        Err(ProfileError::Missing) => {
            tracing::info!("expert profile: none at {} yet (will be saved there)", path.display());
            ProfileLoad { path: Some(path), loaded: false, rejected: 0 }
        }
        Err(e) => {
            tracing::warn!("expert profile: rejected {}: {e}; starting without a profile", path.display());
            ProfileLoad { path: Some(path), loaded: false, rejected: 1 }
        }
    }
}

/// What [`size_expert_cache`] needs from the KV budget block.
struct CacheSizingInputs {
    kv_blocks: usize,
    bytes_per_block: usize,
    /// `MemoryBudget.activation_reserve`.
    budget_reserve: u64,
    weights_vram_bytes: u64,
    /// `(num_heads, num_kv_heads, head_size)` for the SDPA prefill peak.
    attn_heads: (usize, usize, usize),
}

/// Size and fill the VRAM expert cache after everything else is allocated
/// (OFFL-03, Pattern 3): `budget = free - floor - reserve - activations - margin`,
/// slots assigned by the global ranking (capped at E per layer, 0 for CPU-only
/// layers), filled hottest first; re-check free VRAM and shrink the
/// lowest-ranked slots while it is below the floor. Logs the budget table.
/// `--expert-cache-slots` keeps the loader's static per-layer plan.
fn size_expert_cache(
    config: &ServerConfig,
    o: &mut state::OffloadState,
    device: &candle_core::Device,
    k: &CacheSizingInputs,
) -> Result<(), String> {
    use crabinfer_core::serving::expert_offload::budget::{self as eb, MIB};
    use crabinfer_core::serving::expert_offload::cache::VramExpertCache;
    use crabinfer_core::serving::expert_offload::LayerPlacement;
    use crabinfer_core::serving::gpu_memory::device_free_bytes;

    let store = std::sync::Arc::clone(&o.store);
    let spec = &store.spec;
    let n_layers = spec.moe_layers.len();
    let n_exp = spec.num_experts;
    let per_slot = VramExpertCache::bytes_for(&spec.shape, 1) as u64;
    let caps: Vec<usize> = (0..n_layers)
        .map(|l| if store.placement(l) == LayerPlacement::CpuOnly { 0 } else { n_exp })
        .collect();
    let cap_total: usize = caps.iter().sum();
    let reserve = config.vram_reserve_mib.saturating_mul(MIB);
    let floor = eb::vram_floor(reserve);
    // The same functions size the planner's offload rows (planner::offload).
    let (nh, nkv, hd) = k.attn_heads;
    let (activations, act_warn) = eb::offload_activations(&eb::OffloadActivationInputs {
        budget_reserve: k.budget_reserve,
        batched_tokens: config.max_num_batched_tokens,
        top_k: spec.top_k,
        hidden: spec.shape.hidden,
        inter: spec.shape.inter,
        num_heads: nh,
        num_kv_heads: nkv,
        head_size: hd,
        max_model_len: o.max_model_len,
    });
    if let Some(w) = act_warn {
        tracing::warn!("{w}");
    }
    // OFFL-05: the loaded profile's ranking (seeded counts), else id order.
    let seeded = store.profile_seeded().then(|| store.profile_snapshot());
    let ranking = crabinfer_core::serving::expert_offload::profile::fill_ranking(seeded.as_ref(), n_layers, n_exp);
    let ring_bytes = store.ring_report().1 as u64;
    let free = |d: &candle_core::Device| device_free_bytes(d).map(|f| f as u64);

    let budget_bytes;
    if let Some(s) = config.expert_cache_slots {
        if config.expert_cache_mib != config::ExpertCacheMib::Auto {
            tracing::warn!("--expert-cache-slots {s} and --expert-cache-mib both set; --expert-cache-slots wins");
        }
        // Static per-layer plan from the loader.
        budget_bytes = store.report().cache_bytes;
    } else {
        let free0 = free(device);
        let planned = eb::plan_offload_cache(free0, reserve, activations, per_slot, config.expert_cache_mib.explicit());
        for w in &planned.warnings {
            if free0.is_none() && config.expert_cache_mib == config::ExpertCacheMib::Auto {
                tracing::info!("expert cache: {w} (CPU device: pass --expert-cache-mib N or --expert-cache-slots N)");
            } else {
                tracing::warn!("expert cache: {w}");
            }
        }
        budget_bytes = planned.budget_bytes;
        let mut slots = planned.slots.min(cap_total);
        for attempt in 0..4 {
            let per_layer = eb::assign_slots_by_rank(&ranking, slots, &caps);
            let lens: Vec<usize> = per_layer.iter().map(Vec::len).collect();
            store
                .configure_cache(&lens, &|l| per_layer[l].clone())
                .map_err(|e| format!("expert cache fill: {e}"))?;
            let Some(after) = free(device) else { break };
            let need = floor + activations;
            if after >= need || slots == 0 {
                break;
            }
            let shrunk = eb::shrink_plan(slots, per_slot, need - after);
            tracing::warn!(
                "expert cache: free VRAM {:.1} MiB after the fill is below floor + activations {:.1} MiB; shrinking {slots} -> {shrunk} slots (attempt {})",
                after as f64 / MIB as f64,
                need as f64 / MIB as f64,
                attempt + 1
            );
            slots = shrunk;
        }
    }

    let report = store.report();
    let free_after = free(device);
    let diet = store.diet().cloned().unwrap_or_default();
    let ring_now = store.ring_report().1 as u64;
    let table = eb::format_budget_table(&eb::BudgetTable {
        total_vram: crabinfer_core::serving::gpu_memory::query_gpu_memory_info().map_or(0, |i| i.total_bytes as u64),
        max_model_len: o.max_model_len,
        max_batch: o.max_batch,
        non_expert_weights: k.weights_vram_bytes.saturating_sub(ring_bytes),
        attention: diet.attention_bytes,
        embed_host: diet.embed_host_bytes,
        lm_head: diet.lm_head_bytes,
        kv_blocks: k.kv_blocks,
        bytes_per_block: k.bytes_per_block,
        activations,
        ring: ring_now,
        floor,
        reserve,
        margin: eb::MARGIN,
        budget_bytes,
        cache_slots: report.cache_slots.iter().sum(),
        cache_bytes: report.cache_bytes,
        free_after,
    });
    tracing::info!("{table}");
    if let Some(f) = free_after {
        if f < floor {
            tracing::warn!(
                "expert offload: free VRAM {:.1} MiB after the cache fill is below the {:.1} MiB floor",
                f as f64 / MIB as f64,
                floor as f64 / MIB as f64
            );
        }
    }
    o.cache_budget_bytes = budget_bytes;
    o.vram_floor = floor;
    o.budget_table = table;
    Ok(())
}

/// KV cache layout and budget split chosen at startup.
#[derive(Debug, Clone)]
pub struct KvBlockPlan {
    pub spec: crabinfer_core::serving::quantization::KvCacheSpec,
    /// `spec.bytes_per_block()` (data + scale planes).
    pub bytes_per_block: usize,
    /// Resolved KV mode label: fp16, bf16, f32, int8 or k8v4.
    pub kv_mode: String,
    pub split: crabinfer_core::serving::gpu_memory::KvSplit,
}

/// Resolved KV mode label for metrics/logs: the float data dtype
/// (fp16/bf16/f32) for unquantized caches, else int8/k8v4.
pub fn kv_mode_label(spec: &crabinfer_core::serving::quantization::KvCacheSpec) -> String {
    use crabinfer_core::serving::quantization::KvQuantMode;
    match spec.mode {
        KvQuantMode::None => match spec.data_dtype {
            candle_core::DType::F16 => "fp16".to_string(),
            candle_core::DType::BF16 => "bf16".to_string(),
            candle_core::DType::F32 => "f32".to_string(),
            other => format!("{other:?}").to_lowercase(),
        },
        m => m.as_str().to_string(),
    }
}

/// Build the target KV spec from `config.kv_cache_dtype` and split `budget`
/// (pinned by `config.kv_cache_memory_bytes` when set) across
/// `config.workers` and an optional draft share. Pure: no allocation.
///
/// Errors (fp8, unsupported head_size, invalid mode) are startup errors.
pub fn kv_blocks_for(
    config: &ServerConfig,
    model_config: &crabinfer_core::serving::models::ModelConfig,
    num_kv_layers: usize,
    serving_dtype: candle_core::DType,
    budget: &crabinfer_core::serving::gpu_memory::MemoryBudget,
    draft_frac: Option<f64>,
) -> Result<KvBlockPlan, String> {
    use crabinfer_core::serving::quantization::{KVCacheDType, KvCacheSpec};
    let kv: KVCacheDType = config
        .kv_cache_dtype
        .parse()
        .map_err(|e: String| format!("Invalid KV cache dtype: {e}"))?;
    let spec = KvCacheSpec::new(kv, serving_dtype, model_config, num_kv_layers, config.block_size)?;
    let bytes_per_block = spec.bytes_per_block();
    let budget = budget
        .clone()
        .with_kv_bytes_override(config.kv_cache_memory_bytes.map(|b| b as usize));
    // Expert offload (OFFL-03): KV is capped at max_batch full-length sequences
    // so the expert cache, sized last, gets the rest of VRAM.
    // Metal (MTL-02): the same demand cap. On unified memory an unused KV pool
    // is RAM taken from the OS and other apps, and a pool larger than every
    // admitted sequence at full length (max_num_seqs x max_model_len) can
    // never be used.
    let metal = budget.source == crabinfer_core::serving::gpu_memory::BudgetSource::MetalWorkingSet;
    let cap = (config.expert_offload || metal).then(|| {
        crabinfer_core::serving::gpu_memory::offload_kv_blocks(
            config.max_num_seqs,
            config.max_model_len.unwrap_or(model_config.max_seq_len),
            config.block_size,
        )
    });
    let split = budget.split_capped(bytes_per_block, config.workers.max(1), draft_frac, cap);
    let kv_mode = kv_mode_label(&spec);
    if split.floor_override {
        return Err(kv_floor_error(config, &split, bytes_per_block, &kv_mode, draft_frac));
    }
    Ok(KvBlockPlan { spec, bytes_per_block, kv_mode, split })
}

/// Metal weights guard (MTL-02). With a device-derived budget, refuses to
/// start when the GPU allocation after the weight load already reaches
/// `working_set x --gpu-memory-utilization` (no room for any KV cache), naming
/// both sizes. With `--kv-cache-memory-bytes` pinned, only WARNs when the
/// pinned size exceeds the working-set headroom (the user chose it).
pub fn metal_weights_guard(
    budget: &crabinfer_core::serving::gpu_memory::MemoryBudget,
    gpu_memory_utilization: f64,
    kv_cache_memory_bytes: Option<u64>,
) -> Result<(), String> {
    const GIB: f64 = (1u64 << 30) as f64;
    let allowed = (budget.total as f64 * budget.fraction) as usize;
    match kv_cache_memory_bytes {
        None => {
            if budget.used_now >= allowed {
                return Err(format!(
                    "model needs {:.1} GiB of GPU memory but the Metal working-set budget is {:.1} GiB \
                     (recommendedMaxWorkingSetSize {:.1} GiB x --gpu-memory-utilization {}); \
                     use a smaller quantization or model",
                    budget.used_now as f64 / GIB,
                    allowed as f64 / GIB,
                    budget.total as f64 / GIB,
                    gpu_memory_utilization,
                ));
            }
        }
        Some(pinned) => {
            let headroom = allowed.saturating_sub(budget.used_now).saturating_sub(budget.activation_reserve);
            if pinned as usize > headroom {
                tracing::warn!(
                    "--kv-cache-memory-bytes {pinned} ({:.2} GiB) exceeds the Metal working-set headroom {:.2} GiB \
                     (recommendedMaxWorkingSetSize {:.1} GiB x {} minus {:.2} GiB allocated minus {:.2} GiB reserve)",
                    pinned as f64 / GIB,
                    headroom as f64 / GIB,
                    budget.total as f64 / GIB,
                    budget.fraction,
                    budget.used_now as f64 / GIB,
                    budget.activation_reserve as f64 / GIB,
                );
            }
        }
    }
    Ok(())
}

/// Startup error for a KV budget below the per-worker (or draft) block
/// floor. Raising it to the floor silently would allocate memory the budget
/// does not have and leave too few blocks to admit requests.
fn kv_floor_error(
    config: &ServerConfig,
    split: &crabinfer_core::serving::gpu_memory::KvSplit,
    bytes_per_block: usize,
    kv_mode: &str,
    draft_frac: Option<f64>,
) -> String {
    use crabinfer_core::serving::gpu_memory::{MIN_BLOCKS_PER_WORKER, MIN_DRAFT_BLOCKS};
    let workers = config.workers.max(1);
    let bpb = bytes_per_block.max(1);
    let f = draft_frac.unwrap_or(0.0);
    let draft_bytes = (split.kv_bytes as f64 * f) as usize;
    let target_blocks = (split.kv_bytes - draft_bytes) / bpb / workers;
    // Bytes that satisfy both floors under the same split.
    let target_need = MIN_BLOCKS_PER_WORKER * bpb * workers;
    let mut need = (target_need as f64 / (1.0 - f)).ceil() as usize;
    if f > 0.0 {
        need = need.max((MIN_DRAFT_BLOCKS as f64 * bpb as f64 / f).ceil() as usize);
    }
    let what = if target_blocks < MIN_BLOCKS_PER_WORKER {
        format!("{target_blocks} blocks/worker, below the minimum of {MIN_BLOCKS_PER_WORKER}")
    } else {
        format!(
            "{} draft blocks, below the minimum of {MIN_DRAFT_BLOCKS}",
            draft_bytes / bpb
        )
    };
    let source = match config.kv_cache_memory_bytes {
        Some(n) => format!("pinned by --kv-cache-memory-bytes {n}"),
        None => format!(
            "--gpu-memory-utilization {} minus memory in use minus the activation reserve",
            config.gpu_memory_utilization
        ),
    };
    format!(
        "KV cache budget too small: {} bytes ({source}) holds {what} \
         ({bpb} bytes/block, --kv {kv_mode}, {workers} worker(s)). At least {need} bytes are needed. \
         Raise --gpu-memory-utilization or --kv-cache-memory-bytes, lower --max-num-batched-tokens \
         (activation reserve) or --workers, or use a smaller --kv mode (int8, k8v4).",
        split.kv_bytes
    )
}

/// Model config with `num_layers = model.num_kv_layers()` (target layers plus
/// MTP layers): the KV budget must count every allocated cache layer.
pub fn kv_layer_config(model: &dyn crabinfer_core::serving::models::ModelRunner) -> crabinfer_core::serving::models::ModelConfig {
    crabinfer_core::serving::models::ModelConfig { num_layers: model.num_kv_layers(), ..model.config().clone() }
}

/// Load the draft model for the `model` speculation source.
///
/// Returns `None` when the resolved mode never uses a draft model (a
/// configured `--draft-model` is then ignored with a warning). Accepts a GGUF
/// file or an HF safetensors directory; the draft must share the target's
/// vocabulary size.
fn load_draft_model(
    config: &ServerConfig,
    spec_mode: crabinfer_core::serving::draft::SpecMode,
    target_config: &crabinfer_core::serving::models::ModelConfig,
    device: &candle_core::Device,
    quantization: crabinfer_core::serving::quantization::QuantizationMethod,
    serving_dtype: candle_core::DType,
) -> Result<Option<Box<dyn crabinfer_core::serving::models::ModelRunner>>, Box<dyn std::error::Error>> {
    use crabinfer_core::serving::draft::{DraftKind, SpecMode};
    use crabinfer_core::serving::quantization::QuantizationMethod;

    let uses_model = matches!(spec_mode, SpecMode::Auto | SpecMode::Fixed(DraftKind::Model));
    let Some(draft_path) = config.draft_model_path.as_deref() else {
        if spec_mode == SpecMode::Fixed(DraftKind::Model) {
            return Err("--spec model requires --draft-model".into());
        }
        return Ok(None);
    };
    if !uses_model {
        tracing::warn!("--draft-model {draft_path} ignored: --spec {spec_mode:?} does not use a draft model");
        return Ok(None);
    }

    let path = std::path::Path::new(draft_path);
    tracing::info!("Loading draft model for speculative decoding: {}", draft_path);
    let draft = if crabinfer_core::serving::safetensors_loader::is_safetensors_dir(path) {
        crabinfer_core::serving::safetensors_loader::load_model_from_safetensors(
            path,
            device,
            QuantizationMethod::None,
            serving_dtype,
        )
        .map_err(|e| format!("Failed to load draft model: {e}"))?
    } else {
        let mut file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open draft model file: {e}"))?;
        let ct = candle_core::quantized::gguf_file::Content::read(&mut file)
            .map_err(|e| format!("Failed to read draft GGUF content: {e}"))?;
        crabinfer_core::serving::models::load_model_from_gguf(ct, &mut file, device, quantization)
            .map_err(|e| format!("Failed to load draft model: {e}"))?
    };

    let dc = draft.config();
    if dc.vocab_size != target_config.vocab_size {
        return Err(format!(
            "draft model vocab size {} does not match target vocab size {}: \
             speculative decoding needs a draft with the same tokenizer",
            dc.vocab_size, target_config.vocab_size
        )
        .into());
    }
    tracing::info!(
        "Draft model loaded: {} layers, {} KV heads, {} head_size",
        dc.num_layers,
        dc.num_kv_heads,
        dc.head_size,
    );
    Ok(Some(draft))
}

/// Parse a routing policy string into a [`crabinfer_core::serving::worker_pool::RoutingPolicy`].
///
/// - `"cache-aware"` → `RoutingPolicy::CacheAware`
/// - `"round-robin"` or `None` → `RoutingPolicy::RoundRobin` (default)
/// - Any other string → `RoutingPolicy::RoundRobin` with a warning log
fn parse_routing_policy(
    opt: Option<&str>,
) -> crabinfer_core::serving::worker_pool::RoutingPolicy {
    use crabinfer_core::serving::worker_pool::RoutingPolicy;
    match opt {
        Some("cache-aware") => {
            tracing::info!("Using cache-aware routing policy");
            RoutingPolicy::CacheAware
        }
        Some("round-robin") | None => RoutingPolicy::RoundRobin,
        Some(other) => {
            tracing::warn!(
                "Unknown routing-policy '{}', falling back to round-robin",
                other,
            );
            RoutingPolicy::RoundRobin
        }
    }
}

/// Extract ModelInfo from GGUF metadata.
pub(crate) fn extract_model_info(
    ct: &candle_core::quantized::gguf_file::Content,
    model_path: &std::path::Path,
) -> Result<ModelInfo, Box<dyn std::error::Error>> {
    let md = &ct.metadata;

    // Model name: try GGUF metadata, fall back to filename
    let model_name = md
        .get("general.name")
        .and_then(|v| v.to_string().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            model_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

    // Architecture
    let architecture = md
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "llama".to_string());

    // Quantization type from the general.file_type or from tensor inspection
    let quantization = md
        .get("general.file_type")
        .and_then(|v| v.to_u32().ok())
        .map(|ft| gguf_file_type_name(ft))
        .unwrap_or_else(|| "unknown".to_string());

    // Parameter count (approximate from element counts)
    let parameter_count: u64 = ct
        .tensor_infos
        .values()
        .map(|t| t.shape.elem_count() as u64)
        .sum();

    // File size
    let file_size_bytes = std::fs::metadata(model_path)
        .map(|m| m.len())
        .unwrap_or(0);

    // Context length
    let context_length = md
        .get(&format!("{architecture}.context_length"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(4096);

    // Vocab size
    let vocab_size = md
        .get(&format!("{architecture}.embedding_length"))
        .and_then(|v| v.to_u32().ok())
        .unwrap_or(0); // Will be overridden by actual embedding table size

    Ok(ModelInfo {
        model_name,
        architecture,
        parameter_count,
        active_parameter_count: parameter_count, // Dense model: active == total
        quantization,
        file_size_bytes,
        context_length,
        vocab_size,
        is_moe: false,
        expert_count: 0,
        expert_used_count: 0,
    })
}

/// Map GGUF file_type integer to a human-readable quantization name.
fn gguf_file_type_name(ft: u32) -> String {
    // llama.cpp `llama_ftype` numbering (general.file_type).
    let name = match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return format!("type_{ft}"),
    };
    name.to_string()
}

#[cfg(test)]
mod gguf_file_type_name_tests {
    use super::gguf_file_type_name;

    #[test]
    fn matches_llama_cpp_ftype_numbering() {
        assert_eq!(gguf_file_type_name(7), "Q8_0");
        assert_eq!(gguf_file_type_name(8), "Q5_0");
        assert_eq!(gguf_file_type_name(10), "Q2_K");
        assert_eq!(gguf_file_type_name(15), "Q4_K_M");
        assert_eq!(gguf_file_type_name(17), "Q5_K_M");
        assert_eq!(gguf_file_type_name(18), "Q6_K");
        assert_eq!(gguf_file_type_name(32), "BF16");
        assert_eq!(gguf_file_type_name(99), "type_99");
    }
}

/// Load tokenizer from a tokenizer.json file adjacent to the model.
pub(crate) fn load_tokenizer(
    model_path: &std::path::Path,
) -> Result<tokenizers::Tokenizer, Box<dyn std::error::Error>> {
    let model_dir = model_path
        .parent()
        .ok_or("invalid model path")?;

    let model_stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();

    // Search order: model-specific dirs first (with suffix stripping), then adjacent, then parent
    let stem_dirs = model_stem_to_dirs(model_stem);
    let mut candidates: Vec<std::path::PathBuf> = stem_dirs
        .iter()
        .map(|d| model_dir.join(d).join("tokenizer.json"))
        .collect();
    candidates.push(model_dir.join("tokenizer.json"));
    if let Some(parent) = model_dir.parent() {
        candidates.push(parent.join("tokenizer.json"));
    }

    for path in &candidates {
        if path.exists() {
            tracing::info!("Loading tokenizer from: {}", path.display());
            let tokenizer = tokenizers::Tokenizer::from_file(path)
                .map_err(|e| format!("Failed to load tokenizer: {e}"))?;
            return Ok(tokenizer);
        }
    }

    Err(format!(
        "No tokenizer.json found. Searched: {:?}",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
    )
    .into())
}

/// Convert a model filename stem to candidate tokenizer directory names.
/// e.g. "qwen2.5-7b-instruct-q4_k_m" -> ["qwen2.5-7b-instruct", "qwen2.5-7b"]
fn model_stem_to_dirs(stem: &str) -> Vec<String> {
    let s = stem.to_lowercase();
    // Strip common quantization suffixes
    let s = s
        .trim_end_matches("-gguf")
        .trim_end_matches(".gguf");
    // Strip quantization like -q4_k_m, -q5_k_s, -q8_0, etc.
    let base = if let Some(idx) = s.rfind("-q") {
        s[..idx].to_string()
    } else if let Some(idx) = s.rfind("-f16") {
        s[..idx].to_string()
    } else if let Some(idx) = s.rfind("-f32") {
        s[..idx].to_string()
    } else {
        s.to_string()
    };

    let mut candidates = vec![base.clone()];
    // Also try stripping common instruction-tuning suffixes
    for suffix in ["-instruct", "-chat", "-it", "-hf"] {
        if let Some(stripped) = base.strip_suffix(suffix) {
            candidates.push(stripped.to_string());
        }
    }
    candidates
}

async fn shutdown_signal(state: Arc<AppState>) {
    // Wait for SIGINT (Ctrl+C) or SIGTERM (Docker/K8s)
    let ctrl_c = tokio::signal::ctrl_c();

    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("failed to install SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {},
            _ = sigterm.recv() => {},
        }
    }
    #[cfg(not(unix))]
    {
        ctrl_c.await.expect("failed to install CTRL+C handler");
    }

    tracing::info!("Shutdown signal received, draining in-flight requests...");

    // Drain (up to 30 s), save the expert profile and tear the engine down
    // through the slot; later requests get 503.
    if let Some(slot) = state.slot.as_ref() {
        match slot
            .unload(Some(std::time::Duration::from_secs(30)), engine_slot::UnloadReason::Shutdown)
            .await
        {
            Ok(o) => tracing::info!(
                "Serving engine shut down (teardown {:.3}s, engines_live {})",
                o.teardown_secs,
                o.engines_live_after
            ),
            Err(e) => tracing::warn!("serving engine shutdown: {}", e.message),
        }
    }
}

#[cfg(test)]
mod host_kv_sizing_tests {
    use super::*;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn host_kv_resolve_auto_cuda() {
        assert_eq!(resolve_host_kv_size(None, None, true).unwrap().0, HostKvSize::Auto);
        assert_eq!(resolve_host_kv_size(None, None, false).unwrap().0, HostKvSize::Mib(0));
    }

    #[test]
    fn host_kv_resolve_flag() {
        assert_eq!(resolve_host_kv_size(Some("512"), None, false).unwrap(), (HostKvSize::Mib(512), "host-kv-cache-mib"));
        assert_eq!(resolve_host_kv_size(Some("0"), None, true).unwrap().0, HostKvSize::Mib(0));
        assert_eq!(resolve_host_kv_size(Some("auto"), None, true).unwrap().0, HostKvSize::Auto);
        assert_eq!(resolve_host_kv_size(Some("AUTO"), None, false).unwrap().0, HostKvSize::Mib(0));
        assert!(resolve_host_kv_size(Some("abc"), None, true).is_err());
        assert!(resolve_host_kv_size(Some("-5"), None, true).is_err());
    }

    #[test]
    fn host_kv_resolve_swap_alias() {
        assert_eq!(resolve_host_kv_size(None, Some(1.5), false).unwrap(), (HostKvSize::Mib(1536), "swap-space"));
        assert_eq!(resolve_host_kv_size(Some("1536"), Some(1.5), false).unwrap().0, HostKvSize::Mib(1536));
        let e = resolve_host_kv_size(Some("512"), Some(1.0), false).unwrap_err();
        assert!(e.contains("--swap-space and --host-kv-cache-mib disagree"), "{e}");
        let e = resolve_host_kv_size(Some("auto"), Some(1.0), true).unwrap_err();
        assert!(e.contains("disagree"), "{e}");
        // --swap-space 0 is ignored.
        assert_eq!(resolve_host_kv_size(Some("512"), Some(0.0), false).unwrap().0, HostKvSize::Mib(512));
        assert_eq!(resolve_host_kv_size(None, Some(0.0), true).unwrap().0, HostKvSize::Auto);
        assert!(resolve_host_kv_size(None, Some(-1.0), true).is_err());
        // validate_host_kv_flags uses the same rule.
        let c = ServerConfig { swap_space: 1.0, host_kv_cache_mib: Some("512".into()), ..Default::default() };
        assert!(validate_host_kv_flags(&c).unwrap_err().contains("disagree"));
    }

    #[test]
    fn host_kv_auto_budget() {
        assert_eq!(auto_host_kv_budget(25 * GIB, 4 * GIB), 8 * GIB);
        assert_eq!(auto_host_kv_budget(6 * GIB, 4 * GIB), 768 * MIB);
        assert_eq!(auto_host_kv_budget(5 * GIB, 4 * GIB), 0);
        assert_eq!(auto_host_kv_budget(3 * GIB, 4 * GIB), 0);
        assert_eq!(auto_host_kv_budget(64 * GIB, 0), 8 * GIB);
    }

    #[test]
    fn host_kv_per_worker_split() {
        // 8 GiB / 3 = 2730.67 MiB, rounded down to the 64 MiB chunk.
        assert_eq!(host_kv_per_worker(8 * GIB, 3), 2688 * MIB);
        assert_eq!(host_kv_per_worker(8 * GIB, 3) % HOST_KV_CHUNK_BYTES, 0);
        assert_eq!(host_kv_per_worker(8 * GIB, 1), 8 * GIB);
        // Sub-chunk explicit budgets still work.
        assert_eq!(host_kv_per_worker(8 * MIB, 1), 8 * MIB);
        assert_eq!(host_kv_per_worker(0, 4), 0);
    }

    #[test]
    fn host_kv_floor_default() {
        use crabinfer_core::serving::host_ram::{HostRamAccountant, DEFAULT_HOST_RAM_FLOOR};
        let c = ServerConfig::default();
        assert_eq!(c.host_ram_floor_mib, 4096);
        assert_eq!(c.host_ram_floor_mib << 20, DEFAULT_HOST_RAM_FLOOR);
        let a = HostRamAccountant::shared(c.host_ram_floor_mib << 20, c.host_ram_limit_mib.map(|m| m << 20));
        assert_eq!(a.free_floor(), DEFAULT_HOST_RAM_FLOOR);
        assert_eq!(a.cap(), None);
        assert!(c.auto_pin_prefix);
        assert_eq!(c.pin_prefix_max_tokens, 32768);
        assert_eq!(c.host_kv_min_restore_blocks, 2);
        assert!(c.host_kv_cache_mib.is_none());
    }

    #[test]
    fn host_kv_model_fingerprint_gguf_and_options() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.gguf");
        let b = dir.path().join("b.gguf");
        std::fs::write(&a, vec![1u8; 4096]).unwrap();
        std::fs::write(&b, vec![2u8; 4096]).unwrap();
        let fa = host_kv_model_fingerprint(&a, "none", "F16").unwrap();
        assert_eq!(fa.len(), 32);
        assert_eq!(fa, host_kv_model_fingerprint(&a, "none", "F16").unwrap());
        assert_ne!(fa, host_kv_model_fingerprint(&b, "none", "F16").unwrap());
        assert_ne!(fa, host_kv_model_fingerprint(&a, "int8", "F16").unwrap());
        assert_ne!(fa, host_kv_model_fingerprint(&a, "none", "BF16").unwrap());
        assert!(host_kv_model_fingerprint(&dir.path().join("missing.gguf"), "none", "F16").is_err());
    }
}

#[cfg(test)]
mod tests {
    use crabinfer_core::serving::hub_download::is_hf_repo_id;
    use crabinfer_core::serving::worker_pool::RoutingPolicy;

    // 20-03: expert offload and a requested host KV tier are refused on Metal.
    #[test]
    fn check_metal_serving_flags_policy() {
        use super::{check_metal_serving_flags, ServerConfig};
        let base = ServerConfig::default();
        assert!(check_metal_serving_flags(&base, true).is_ok(), "defaults start on Metal");

        let offload = ServerConfig { expert_offload: true, ..ServerConfig::default() };
        let e = check_metal_serving_flags(&offload, true).unwrap_err();
        assert!(e.contains("not supported on Metal") && e.contains("unified memory"), "{e}");
        assert!(check_metal_serving_flags(&offload, false).is_ok(), "CUDA/CPU unchanged");

        for host in ["512", "auto", "AUTO"] {
            let c = ServerConfig { host_kv_cache_mib: Some(host.into()), ..ServerConfig::default() };
            let e = check_metal_serving_flags(&c, true).unwrap_err();
            assert!(e.contains("not supported on Metal") && e.contains("recomputed"), "{host}: {e}");
            assert!(check_metal_serving_flags(&c, false).is_ok());
        }
        let swap = ServerConfig { swap_space: 4.0, ..ServerConfig::default() };
        let e = check_metal_serving_flags(&swap, true).unwrap_err();
        assert!(e.contains("recomputed"), "{e}");
        assert!(check_metal_serving_flags(&swap, false).is_ok());

        let zero = ServerConfig { host_kv_cache_mib: Some("0".into()), ..ServerConfig::default() };
        assert!(check_metal_serving_flags(&zero, true).is_ok());
        let pin = ServerConfig { host_kv_cache_mib: None, auto_pin_prefix: true, ..ServerConfig::default() };
        assert!(check_metal_serving_flags(&pin, true).is_ok());
    }

    #[test]
    fn chat_template_for_moe_model_types() {
        assert_eq!(super::chat_template_arch("qwen2_moe"), "qwen2");
        assert_eq!(super::chat_template_arch("qwen3_moe"), "qwen2");
        assert_eq!(super::chat_template_arch("olmoe"), "llama");
        assert_eq!(super::chat_template_arch("qwen2"), "qwen2");
        assert_eq!(super::chat_template_arch("something_else"), "llama");
    }

    const SMOL_TEMPLATE: &str = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
    const LLAMA3_TEMPLATE: &str = "{{- bos_token }}{%- for message in messages %}{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{%- endif %}";
    const QWEN_TEMPLATE: &str = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}";

    /// Regression: SmolLM2 (model_type / general.architecture "llama", ChatML
    /// template) was rendered with the Llama-3 template.
    #[test]
    fn chat_arch_prefers_model_template() {
        let none = |_: &str| false;
        // SmolLM2: llama model_type, ChatML template -> chatml.
        assert_eq!(super::detect_chat_arch("llama", Some(SMOL_TEMPLATE), none), "chatml");
        // Qwen keeps its label (same ChatML rendering) for both HF and GGUF names.
        assert_eq!(super::detect_chat_arch("qwen2", Some(QWEN_TEMPLATE), none), "qwen2");
        assert_eq!(super::detect_chat_arch("qwen3", Some(QWEN_TEMPLATE), none), "qwen3");
        // Llama 3 stays llama.
        assert_eq!(super::detect_chat_arch("llama", Some(LLAMA3_TEMPLATE), none), "llama");
        // Unrecognised template / no template: architecture heuristic.
        assert_eq!(super::detect_chat_arch("mistral", Some("{{ '[INST] ' + m + ' [/INST]' }}"), none), "mistral");
        assert_eq!(super::detect_chat_arch("llama", None, none), "llama");
        // Phi-4 style (<|im_start|>..<|im_sep|>) is not plain ChatML: keep the heuristic.
        assert_eq!(super::detect_chat_arch("phi3", Some("<|im_start|>user<|im_sep|>{{m}}<|im_end|>"), none), "phi3");
        // No template: ChatML control tokens in the vocab (and no Llama-3 header tokens).
        let chatml_vocab = |t: &str| t == "<|im_start|>" || t == "<|im_end|>";
        assert_eq!(super::detect_chat_arch("llama", None, chatml_vocab), "chatml");
        let both = |t: &str| t == "<|im_start|>" || t == "<|start_header_id|>";
        assert_eq!(super::detect_chat_arch("llama", None, both), "llama");
        // The resolved name renders ChatML through the shared template code.
        let msgs = vec![crate::types::common::ChatMessage {
            role: "user".to_string(),
            content: Some("hi".into()),
            tool_call_id: None,
            tool_calls: None,
            name: None,
            reasoning_content: None,
        }];
        let p = crate::chat_template::apply_chat_template(&super::detect_chat_arch("llama", Some(SMOL_TEMPLATE), none), &msgs);
        assert_eq!(p, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    /// tokenizer_config.json `chat_template`: a string, or a list of named templates.
    #[test]
    fn safetensors_chat_template_string_or_list() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(super::safetensors_chat_template(d.path()), None);
        std::fs::write(d.path().join("tokenizer_config.json"), serde_json::json!({"chat_template": SMOL_TEMPLATE}).to_string()).unwrap();
        assert_eq!(super::safetensors_chat_template(d.path()).as_deref(), Some(SMOL_TEMPLATE));
        let list = serde_json::json!({"chat_template": [
            {"name": "tool_use", "template": "x"},
            {"name": "default", "template": LLAMA3_TEMPLATE},
        ]});
        std::fs::write(d.path().join("tokenizer_config.json"), list.to_string()).unwrap();
        assert_eq!(super::safetensors_chat_template(d.path()).as_deref(), Some(LLAMA3_TEMPLATE));
    }

    /// On-disk models (skipped when absent): SmolLM2 safetensors + GGUF -> chatml,
    /// Qwen2.5 unchanged.
    #[test]
    fn chat_arch_on_disk_models() {
        let Some(home) = std::env::var_os("HOME") else { return };
        let models = std::path::Path::new(&home).join(".crabinfer/models");
        let st = |name: &str| -> Option<String> {
            let dir = models.join(name);
            let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
            let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).ok()?;
            let mt = cfg["model_type"].as_str()?.to_string();
            let tmpl = super::safetensors_chat_template(&dir);
            Some(super::detect_chat_arch(super::chat_template_arch(&mt), tmpl.as_deref(), |t| tok.token_to_id(t).is_some()))
        };
        if let Some(a) = st("smollm2-360m-instruct-st") {
            assert_eq!(a, "chatml");
        }
        if let Some(a) = st("qwen2.5-0.5b-instruct") {
            assert_eq!(a, "qwen2");
        }
        let gguf = models.join("smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf");
        if let Ok(mut f) = std::fs::File::open(&gguf) {
            let ct = candle_core::quantized::gguf_file::Content::read(&mut f).unwrap();
            let arch = ct.metadata["general.architecture"].to_string().unwrap().clone();
            assert_eq!(arch, "llama");
            let tmpl = super::gguf_chat_template(&ct);
            assert!(tmpl.is_some());
            assert_eq!(super::detect_chat_arch(&arch, tmpl.as_deref(), |_| false), "chatml");
        }
    }

    /// EOS from HF JSON: generation_config.json then config.json, int or list,
    /// deduplicated in order; the vocab heuristic only when neither gives any.
    #[test]
    fn safetensors_eos_union_of_configs() {
        use serde_json::json;
        let heur = || Some(0u32);
        // (config.json, generation_config.json)
        let ids = |c: Option<serde_json::Value>, g: Option<serde_json::Value>| {
            super::resolve_safetensors_eos(c.as_ref(), g.as_ref(), heur)
        };
        assert_eq!(ids(Some(json!({"eos_token_id": 2})), Some(json!({"eos_token_id": 2}))), vec![2]);
        assert_eq!(
            ids(Some(json!({"eos_token_id": 151645})), Some(json!({"eos_token_id": [151645, 151643]}))),
            vec![151645, 151643]
        );
        assert_eq!(ids(None, Some(json!({"eos_token_id": [7, 9]}))), vec![7, 9]);
        // config.json first (15-07 precedence), then generation_config extras.
        assert_eq!(ids(Some(json!({"eos_token_id": 5})), Some(json!({"eos_token_id": [6, 5]}))), vec![5, 6]);
        assert_eq!(ids(Some(json!({"eos_token_id": null})), Some(json!({"eos_token_id": 4}))), vec![4]);
        // Neither file names an eos (absent, null, wrong type): heuristic.
        assert_eq!(ids(None, None), vec![0]);
        assert_eq!(ids(Some(json!({"bos_token_id": 1})), Some(json!({"eos_token_id": null}))), vec![0]);
        assert_eq!(ids(None, Some(json!({"eos_token_id": "x"}))), vec![0]);
        assert_eq!(super::resolve_safetensors_eos(None, None, || None), vec![2]);
        // Directory form: model_config_eos_ids / eos_from_model_config agree.
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), r#"{"eos_token_id": 151645}"#).unwrap();
        std::fs::write(d.path().join("generation_config.json"), r#"{"eos_token_id": [151645, 151643]}"#).unwrap();
        assert_eq!(super::model_config_eos_ids(d.path()), vec![151645, 151643]);
        assert_eq!(super::eos_from_model_config(d.path()), Some(151645));
    }

    /// GGUF: tokenizer.ggml.eos_token_id plus the chat family's end-of-turn
    /// token when the vocab has it.
    #[test]
    fn gguf_eos_adds_end_of_turn() {
        let vocab = |t: &str| match t {
            "<|im_end|>" => Some(2),
            "<|eot_id|>" => Some(128009),
            "<|endoftext|>" => Some(0),
            _ => None,
        };
        assert_eq!(super::resolve_gguf_eos(Some(2), "chatml", vocab), vec![2]);
        assert_eq!(super::resolve_gguf_eos(Some(0), "chatml", vocab), vec![0, 2]);
        assert_eq!(super::resolve_gguf_eos(Some(151643), "qwen2", vocab), vec![151643, 2]);
        assert_eq!(super::resolve_gguf_eos(Some(128001), "llama", vocab), vec![128001, 128009]);
        assert_eq!(super::resolve_gguf_eos(Some(1), "gemma3", vocab), vec![1]);
        assert_eq!(super::resolve_gguf_eos(Some(128001), "llama", |_| None), vec![128001]);
        // No GGUF eos: vocab heuristic first.
        assert_eq!(super::resolve_gguf_eos(None, "chatml", vocab), vec![0, 2]);
    }

    /// On-disk models (skipped when absent): SmolLM2 stops on <|im_end|> (2),
    /// Qwen2.5 on both <|im_end|> and <|endoftext|>; SmolLM2 GGUF on 2.
    #[test]
    fn eos_on_disk_models() {
        let Some(home) = std::env::var_os("HOME") else { return };
        let models = std::path::Path::new(&home).join(".crabinfer/models");
        let st = |name: &str| -> Option<Vec<u32>> {
            let dir = models.join(name);
            let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).ok()?;
            Some(super::safetensors_eos_ids(&dir, &tok))
        };
        if let Some(ids) = st("smollm2-360m-instruct-st") {
            assert_eq!(ids, vec![2]);
        }
        if let Some(ids) = st("qwen2.5-0.5b-instruct") {
            assert_eq!(ids, vec![151645, 151643]);
        }
        let gguf = models.join("smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf");
        let tok = tokenizers::Tokenizer::from_file(models.join("smollm2-360m-q8/tokenizer.json"));
        if let (Ok(mut f), Ok(tok)) = (std::fs::File::open(&gguf), tok) {
            let ct = candle_core::quantized::gguf_file::Content::read(&mut f).unwrap();
            let eos = ct.metadata.get("tokenizer.ggml.eos_token_id").and_then(|v| v.to_u32().ok());
            let ids = super::resolve_gguf_eos(eos, "chatml", |t| tok.token_to_id(t));
            assert!(ids.contains(&2), "{ids:?}");
        }
    }

    /// Verify is_hf_repo_id returns true for HF repo IDs, triggering the download branch.
    #[test]
    fn test_hf_repo_id_triggers_download_branch() {
        // Verify is_hf_repo_id returns true for repo IDs
        assert!(is_hf_repo_id("meta-llama/Llama-3.1-8B-Instruct-GPTQ"));
        assert!(is_hf_repo_id("TheBloke/Mistral-7B-GPTQ"));
        // Verify is_hf_repo_id returns false for local paths
        assert!(!is_hf_repo_id("/models/llama"));
        assert!(!is_hf_repo_id("./models/llama"));
        assert!(!is_hf_repo_id("model.gguf"));
    }

    #[test]
    fn test_parse_routing_policy_string() {
        assert_eq!(
            super::parse_routing_policy(Some("cache-aware")),
            RoutingPolicy::CacheAware
        );
        assert_eq!(
            super::parse_routing_policy(Some("round-robin")),
            RoutingPolicy::RoundRobin
        );
        assert_eq!(
            super::parse_routing_policy(None),
            RoutingPolicy::RoundRobin
        );
        assert_eq!(
            super::parse_routing_policy(Some("garbage")),
            RoutingPolicy::RoundRobin
        );
    }

    /// GGUF on CUDA caps verify at 4 rows (bit-exact mmvq regime); others
    /// keep the default; the env override wins when valid.
    #[test]
    fn spec_max_verify_rows_rules() {
        let d = crabinfer_core::serving::draft::SpecConfig::default().max_verify_rows;
        assert_eq!(super::spec_max_verify_rows(true, None), 4);
        assert_eq!(super::spec_max_verify_rows(false, None), d);
        assert_eq!(super::spec_max_verify_rows(true, Some("32")), 32);
        assert_eq!(super::spec_max_verify_rows(false, Some(" 6 ")), 6);
        assert_eq!(super::spec_max_verify_rows(true, Some("1")), 4);
        assert_eq!(super::spec_max_verify_rows(true, Some("x")), 4);
    }

    /// 22-05: on Metal, `--spec auto` (also the default, no `--spec`)
    /// excludes MTP; an explicit `--spec mtp` and CPU/CUDA exclude nothing.
    #[test]
    fn metal_spec_auto_excludes_mtp() {
        use crabinfer_core::serving::draft::DraftKind;
        use super::spec_auto_exclusions;
        assert_eq!(spec_auto_exclusions(true, None), vec![DraftKind::Mtp]);
        assert_eq!(spec_auto_exclusions(true, Some("auto")), vec![DraftKind::Mtp]);
        assert_eq!(spec_auto_exclusions(true, Some(" AUTO ")), vec![DraftKind::Mtp]);
        for explicit in ["mtp", "ngram", "off", "model"] {
            assert!(spec_auto_exclusions(true, Some(explicit)).is_empty(), "{explicit}");
        }
        for spec in [None, Some("auto"), Some("mtp")] {
            assert!(spec_auto_exclusions(false, spec).is_empty(), "{spec:?}");
        }
    }

    /// Draft KV is re-sized from the DRAFT config in float bytes: the target's
    /// share (in target blocks) converted to draft blocks.
    #[test]
    fn draft_kv_blocks_uses_draft_config() {
        use crabinfer_core::serving::gpu_memory::kv_block_bytes;
        use crabinfer_core::serving::models::ModelConfig;
        let cfg = |layers, kv_heads, head| ModelConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_heads: 4,
            num_kv_heads: kv_heads,
            num_layers: layers,
            head_size: head,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: head,
            max_seq_len: 1024,
        };
        let target = cfg(32, 8, 128);
        let draft = cfg(4, 2, 64);
        // Target uses a 1-byte quantized KV; the draft stays in 2-byte float.
        let target_bpb = kv_block_bytes(&target, 1, 16);
        let draft_bpb = kv_block_bytes(&draft, 2, 16);
        let split_draft_blocks = 100;
        let got = super::draft_kv_blocks(split_draft_blocks, target_bpb, draft_bpb);
        assert_eq!(got, (split_draft_blocks * target_bpb) / draft_bpb);
        assert_ne!(got, split_draft_blocks);
        assert!(got * draft_bpb <= split_draft_blocks * target_bpb);
        assert_eq!(super::draft_kv_blocks(5, target_bpb, 0), 0);
    }

    /// 15-07: config.json, then generation_config.json, then None (tokenizer fallback).
    #[test]
    fn eos_from_config() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(super::eos_from_model_config(d.path()), None, "no files: tokenizer fallback");
        std::fs::write(d.path().join("config.json"), r#"{"hidden_size": 8}"#).unwrap();
        assert_eq!(super::eos_from_model_config(d.path()), None, "no eos field: tokenizer fallback");
        std::fs::write(d.path().join("generation_config.json"), r#"{"eos_token_id": [151645, 151643]}"#).unwrap();
        assert_eq!(super::eos_from_model_config(d.path()), Some(151645), "generation_config list: first");
        std::fs::write(d.path().join("config.json"), r#"{"eos_token_id": 151645}"#).unwrap();
        std::fs::write(d.path().join("generation_config.json"), r#"{"eos_token_id": 151643}"#).unwrap();
        assert_eq!(super::eos_from_model_config(d.path()), Some(151645), "config.json wins");
        std::fs::write(d.path().join("config.json"), r#"{"eos_token_id": null}"#).unwrap();
        assert_eq!(super::eos_from_model_config(d.path()), Some(151643), "null falls through");
    }

    /// The KV budget counts the MTP cache layer (num_kv_layers), and is
    /// unchanged for models without MTP.
    #[test]
    fn mtp_budget_counts_extra_layer() {
        use crabinfer_core::serving::gpu_memory::kv_block_bytes;
        use crabinfer_core::serving::models::ModelConfig;
        use crabinfer_core::serving::quantization::QuantizationMethod;
        use crabinfer_core::serving::safetensors_loader::load_model_from_safetensors;
        use crabinfer_core::serving::testing::{tiny_llama, tiny_mimo};
        let dev = candle_core::Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        tiny_mimo::write_tiny_mimo(d.path(), tiny_mimo::TinyMimoVariant::BigramIdentity).unwrap();
        let m = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, candle_core::DType::F32).unwrap();
        let cfg = super::kv_layer_config(m.as_ref());
        assert_eq!(cfg.num_layers, tiny_mimo::NUM_LAYERS + 1);
        let want = ModelConfig { num_layers: tiny_mimo::NUM_LAYERS + 1, ..m.config().clone() };
        assert_eq!(kv_block_bytes(&cfg, 4, 16), kv_block_bytes(&want, 4, 16));
        assert!(kv_block_bytes(&cfg, 4, 16) > kv_block_bytes(m.config(), 4, 16));

        let d = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(d.path()).unwrap();
        let m = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, candle_core::DType::F32).unwrap();
        let cfg = super::kv_layer_config(m.as_ref());
        assert_eq!(cfg.num_layers, tiny_llama::NUM_LAYERS);
        assert_eq!(kv_block_bytes(&cfg, 4, 16), kv_block_bytes(m.config(), 4, 16));
    }

    /// The server budget comes from KvCacheSpec: float matches the legacy
    /// data-only formula (num_kv_layers included), quantized modes count
    /// scale planes, and --kv-cache-memory-bytes pins the budget.
    #[test]
    fn kv_blocks_for_uses_spec_bytes() {
        use crabinfer_core::serving::gpu_memory::{kv_block_bytes, MemoryBudget};
        use crabinfer_core::serving::models::ModelConfig;
        let mc = ModelConfig {
            hidden_size: 512,
            intermediate_size: 1024,
            num_heads: 8,
            num_kv_heads: 4,
            num_layers: 6,
            head_size: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: 64,
            max_seq_len: 1024,
        };
        let budget = MemoryBudget::from_device(&candle_core::Device::Cpu, 0.9, 0);
        let mk = |kv: &str, bytes: Option<u64>| super::ServerConfig {
            kv_cache_dtype: kv.to_string(),
            kv_cache_memory_bytes: bytes,
            ..super::ServerConfig::default()
        };
        // Float: identical to kv_block_bytes over num_kv_layers (7 = 6 + MTP).
        let p = super::kv_blocks_for(&mk("fp16", None), &mc, 7, candle_core::DType::F32, &budget, None).unwrap();
        let want = kv_block_bytes(&ModelConfig { num_layers: 7, ..mc.clone() }, 2, 16);
        assert_eq!(p.bytes_per_block, want);
        assert_eq!(p.kv_mode, "fp16");
        let p = super::kv_blocks_for(&mk("auto", None), &mc, 6, candle_core::DType::F32, &budget, None).unwrap();
        assert_eq!(p.kv_mode, "f32");
        assert_eq!(p.bytes_per_block, kv_block_bytes(&mc, 4, 16));

        // Pinned budget: block count follows the override exactly.
        let pin = 1u64 << 24;
        let f16 = super::kv_blocks_for(&mk("fp16", Some(pin)), &mc, 6, candle_core::DType::F16, &budget, None).unwrap();
        assert_eq!(f16.split.kv_bytes, pin as usize);
        assert_eq!(f16.split.blocks_per_worker, pin as usize / f16.bytes_per_block);
        let i8 = super::kv_blocks_for(&mk("int8", Some(pin)), &mc, 6, candle_core::DType::F16, &budget, None).unwrap();
        assert_eq!(i8.kv_mode, "int8");
        // Scales are counted: more than data-only 1 byte/elem.
        assert!(i8.bytes_per_block > kv_block_bytes(&mc, 1, 16));
        assert!(i8.split.blocks_per_worker * i8.bytes_per_block <= pin as usize);
        let ratio = i8.split.blocks_per_worker as f64 / f16.split.blocks_per_worker as f64;
        assert!(ratio >= 1.85, "int8/fp16 block ratio {ratio}");

        let err = super::kv_blocks_for(&mk("fp8", None), &mc, 6, candle_core::DType::F16, &budget, None).unwrap_err();
        assert!(err.contains("sm_89"), "{err}");
    }

    /// Regression: a KV budget below the 16-block floor used to be silently
    /// raised to 16 blocks (WARN only); the server then started and timed
    /// requests out with 200 and 0 tokens. It must refuse at startup.
    #[test]
    fn kv_budget_below_floor_refuses_startup() {
        use crabinfer_core::serving::gpu_memory::{MemoryBudget, MIN_BLOCKS_PER_WORKER};
        use crabinfer_core::serving::models::ModelConfig;
        let mc = ModelConfig {
            hidden_size: 512,
            intermediate_size: 1024,
            num_heads: 8,
            num_kv_heads: 4,
            num_layers: 6,
            head_size: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: 64,
            max_seq_len: 1024,
        };
        let budget = MemoryBudget::from_device(&candle_core::Device::Cpu, 0.9, 0);
        let mk = |bytes: u64, workers: usize| super::ServerConfig {
            kv_cache_dtype: "fp16".to_string(),
            kv_cache_memory_bytes: Some(bytes),
            workers,
            ..super::ServerConfig::default()
        };
        let ok = super::kv_blocks_for(&mk(1 << 24, 1), &mc, 6, candle_core::DType::F16, &budget, None).unwrap();
        let bpb = ok.bytes_per_block;
        assert!(!ok.split.floor_override);

        // Exactly the floor is accepted.
        let floor = (MIN_BLOCKS_PER_WORKER * bpb) as u64;
        let p = super::kv_blocks_for(&mk(floor, 1), &mc, 6, candle_core::DType::F16, &budget, None).unwrap();
        assert_eq!(p.split.blocks_per_worker, MIN_BLOCKS_PER_WORKER);

        // One byte short: refuse, naming the budget, the block math and the flags.
        let err = super::kv_blocks_for(&mk(floor - 1, 1), &mc, 6, candle_core::DType::F16, &budget, None)
            .unwrap_err();
        assert!(err.contains(&format!("{}", floor - 1)), "budget missing: {err}");
        assert!(err.contains("15 blocks"), "block count missing: {err}");
        assert!(err.contains(&format!("{floor}")), "required bytes missing: {err}");
        for flag in ["--kv-cache-memory-bytes", "--gpu-memory-utilization", "--max-num-batched-tokens", "--workers", "--kv"] {
            assert!(err.contains(flag), "{flag} missing: {err}");
        }

        // The floor is per worker: 2 workers need twice the bytes.
        let err = super::kv_blocks_for(&mk(floor, 2), &mc, 6, candle_core::DType::F16, &budget, None).unwrap_err();
        assert!(err.contains("8 blocks"), "{err}");
        assert!(err.contains(&format!("{}", 2 * floor)), "{err}");

        // A draft share below MIN_DRAFT_BLOCKS also refuses.
        let err = super::kv_blocks_for(&mk(floor * 2, 1), &mc, 6, candle_core::DType::F16, &budget, Some(0.01))
            .unwrap_err();
        assert!(err.contains("draft"), "{err}");
    }

    /// MTL-02: a Metal working-set budget caps the KV pool at max_num_seqs
    /// full-length sequences; a RAM-heuristic budget of the same size does not.
    #[test]
    fn kv_blocks_for_caps_metal_working_set() {
        use crabinfer_core::serving::gpu_memory::{metal_budget, offload_kv_blocks, BudgetSource, MemoryBudget};
        use crabinfer_core::serving::models::ModelConfig;
        const GIB: usize = 1 << 30;
        let mc = ModelConfig {
            hidden_size: 512,
            intermediate_size: 1024,
            num_heads: 8,
            num_kv_heads: 4,
            num_layers: 6,
            head_size: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: 64,
            max_seq_len: 1024,
        };
        let cfg = super::ServerConfig {
            kv_cache_dtype: "fp16".to_string(),
            max_num_seqs: 4,
            max_model_len: Some(1000),
            ..super::ServerConfig::default()
        };
        let metal = metal_budget(96 * GIB, 2 * GIB, 0.9, GIB);
        let p = super::kv_blocks_for(&cfg, &mc, 6, candle_core::DType::F16, &metal, None).unwrap();
        let budget_blocks = (metal.kv_bytes() / p.bytes_per_block).min(crabinfer_core::serving::gpu_memory::MAX_BLOCKS_PER_WORKER);
        let demand = 4 * 1000usize.div_ceil(16);
        assert_eq!(offload_kv_blocks(4, 1000, 16), demand);
        assert_eq!(p.split.blocks_per_worker, budget_blocks.min(demand));
        assert_eq!(p.split.blocks_per_worker, 252);

        // Same numbers labelled as the RAM heuristic: no cap.
        let ram = MemoryBudget { source: BudgetSource::RamHeuristic, ..metal.clone() };
        let q = super::kv_blocks_for(&cfg, &mc, 6, candle_core::DType::F16, &ram, None).unwrap();
        assert_eq!(q.split.blocks_per_worker, budget_blocks);
        assert!(q.split.blocks_per_worker > p.split.blocks_per_worker);

        // Without --max-model-len the model's max_seq_len (1024) is the length.
        let cfg2 = super::ServerConfig { max_model_len: None, ..cfg.clone() };
        let p2 = super::kv_blocks_for(&cfg2, &mc, 6, candle_core::DType::F16, &metal, None).unwrap();
        assert_eq!(p2.split.blocks_per_worker, 4 * 64);
    }

    /// MTL-02 weights guard: refuse when the allocation after the load already
    /// reaches working_set x fraction, naming both sizes; a pinned KV size only warns.
    #[test]
    fn metal_weights_guard_refuses_oversize_model() {
        use crabinfer_core::serving::gpu_memory::metal_budget;
        const GIB: usize = 1 << 30;
        assert!(super::metal_weights_guard(&metal_budget(96 * GIB, 40 * GIB, 0.9, GIB), 0.9, None).is_ok());
        let b = metal_budget(16 * GIB, 15 * GIB, 0.9, GIB);
        let err = super::metal_weights_guard(&b, 0.9, None).unwrap_err();
        assert!(err.contains("model needs 15.0 GiB"), "{err}");
        assert!(err.contains("working-set budget is 14.4 GiB"), "{err}");
        assert!(err.contains("recommendedMaxWorkingSetSize 16.0 GiB"), "{err}");
        assert!(err.contains("--gpu-memory-utilization 0.9"), "{err}");
        assert!(err.contains("smaller quantization or model"), "{err}");
        // Pinned --kv-cache-memory-bytes: never refuses (WARN only).
        assert!(super::metal_weights_guard(&b, 0.9, Some(1 << 30)).is_ok());
    }
}

/// 23-08 (QWN4-05): the hybrid recurrent gate, serve auto-selection and the
/// load path on the tiny qwen4exp fixture.
#[cfg(test)]
mod hybrid_gate_tests {
    use super::*;
    use crabinfer_core::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};

    const SLOTS: usize = 16;

    fn gate(c: &ServerConfig) -> Result<HybridOverrides, String> {
        check_hybrid_serving_flags_with(c, "qwen4exp", SLOTS)
    }

    #[test]
    fn hybrid_gate_default_config_forces_prefix_and_spec_off() {
        let c = ServerConfig::default();
        let o = gate(&c).expect("defaults are accepted");
        assert!(o.hybrid && o.force_prefix_cache_off && o.spec_off, "{o:?}");
        assert_eq!(o.workers, None);
        // Default max_num_seqs 64 > 16 slots.
        assert_eq!(o.max_num_seqs, Some(SLOTS));
        assert!(o.notes.iter().any(|n| n.contains("prefix cache disabled") && n.contains("QWN4-09")), "{:?}", o.notes);
        assert!(o.notes.iter().any(|n| n.contains("--spec auto resolves to none")), "{:?}", o.notes);
        let mut eff = c.clone();
        o.apply(&mut eff);
        assert!(eff.disable_prefix_cache);
        assert_eq!(eff.spec.as_deref(), Some("off"));
        assert_eq!(eff.resolve_spec_mode().unwrap(), crabinfer_core::serving::draft::SpecMode::Off);
        assert_eq!(eff.max_num_seqs, SLOTS);
        let f = state::ModelFeatures::from_config(&eff, true);
        assert_eq!(f, state::ModelFeatures { hybrid_recurrent: true, prefix_cache_enabled: false, spec_enabled: false, vision: false });
        // `--spec auto` explicitly and `--spec off` behave like the default.
        for s in ["auto", "AUTO", "off"] {
            let c = ServerConfig { spec: Some(s.into()), ..Default::default() };
            assert!(gate(&c).unwrap().spec_off, "{s}");
        }
        // The user's own --disable-prefix-cache is fine too.
        let c = ServerConfig { disable_prefix_cache: true, ..Default::default() };
        assert!(gate(&c).unwrap().force_prefix_cache_off);
    }

    #[test]
    fn hybrid_gate_explicit_spec_is_refused() {
        for s in ["ngram", "mtp", "model"] {
            let c = ServerConfig { spec: Some(s.into()), ..Default::default() };
            let e = gate(&c).unwrap_err();
            assert!(e.contains("QWN4-09") && e.contains("qwen4exp") && e.contains("--spec"), "{s}: {e}");
        }
        // An invalid value still reports the parse error.
        let c = ServerConfig { spec: Some("bogus".into()), ..Default::default() };
        assert!(gate(&c).unwrap_err().contains("Invalid --spec"));
    }

    #[test]
    fn hybrid_gate_draft_model_is_refused() {
        for spec in [None, Some("off"), Some("model")] {
            let c = ServerConfig {
                draft_model_path: Some("/tmp/draft.gguf".into()),
                spec: spec.map(str::to_string),
                ..Default::default()
            };
            let e = gate(&c).unwrap_err();
            assert!(e.contains("QWN4-09") && e.contains("--draft-model"), "{spec:?}: {e}");
        }
    }

    #[test]
    fn hybrid_gate_quantized_kv_is_refused() {
        for kv in ["int8", "INT8", "k8v4"] {
            let c = ServerConfig { kv_cache_dtype: kv.into(), ..Default::default() };
            let e = gate(&c).unwrap_err();
            assert!(e.contains("qwen4exp") && e.contains("QWN4-05") && e.contains("--kv auto"), "{kv}: {e}");
        }
    }

    #[test]
    fn hybrid_gate_kv_auto_and_float_are_accepted() {
        for kv in ["auto", "fp16", "f16"] {
            let c = ServerConfig { kv_cache_dtype: kv.into(), ..Default::default() };
            assert!(gate(&c).is_ok(), "{kv}");
        }
    }

    #[test]
    fn hybrid_gate_swap_and_host_tier_are_refused() {
        let c = ServerConfig { swap_space: 1.0, ..Default::default() };
        let e = gate(&c).unwrap_err();
        assert!(e.contains("qwen4exp") && e.contains("preemption recomputes for hybrid models"), "{e}");
        for h in ["512", "auto"] {
            let c = ServerConfig { host_kv_cache_mib: Some(h.into()), ..Default::default() };
            assert!(gate(&c).unwrap_err().contains("recomputes"), "{h}");
        }
        let c = ServerConfig { host_kv_cache_mib: Some("0".into()), swap_space: 0.0, ..Default::default() };
        assert!(gate(&c).is_ok());
    }

    #[test]
    fn hybrid_gate_workers_forced_to_one() {
        let c = ServerConfig { workers: 4, ..Default::default() };
        let o = gate(&c).unwrap();
        assert_eq!(o.workers, Some(1));
        assert!(o.warnings.iter().any(|w| w.contains("--workers 4 forced to 1")), "{:?}", o.warnings);
        let mut eff = c.clone();
        o.apply(&mut eff);
        assert_eq!(eff.workers, 1);
        assert_eq!(gate(&ServerConfig { workers: 1, ..Default::default() }).unwrap().workers, None);
        // TP / PP cannot work for the single-device runner: refused.
        for c in [
            ServerConfig { tensor_parallel_size: 2, ..Default::default() },
            ServerConfig { pipeline_parallel_stages: 2, ..Default::default() },
        ] {
            assert!(gate(&c).unwrap_err().contains("not supported for qwen4exp"));
        }
    }

    #[test]
    fn hybrid_gate_max_num_seqs_clamped_to_slots() {
        let c = ServerConfig { max_num_seqs: 256, ..Default::default() };
        let o = gate(&c).unwrap();
        assert_eq!(o.max_num_seqs, Some(SLOTS));
        assert!(o.notes.iter().any(|n| n.contains("max_num_seqs 256 clamped to 16")), "{:?}", o.notes);
        let mut eff = c.clone();
        o.apply(&mut eff);
        assert_eq!(eff.max_num_seqs, SLOTS);
        // At or below the slot count: unchanged.
        for n in [8, SLOTS] {
            let o = gate(&ServerConfig { max_num_seqs: n, ..Default::default() }).unwrap();
            assert_eq!(o.max_num_seqs, None, "{n}");
        }
        // A different slot count (CRABINFER_QWEN4_STATE_SLOTS) moves the clamp.
        let o = check_hybrid_serving_flags_with(&c, "qwen4exp", 4).unwrap();
        assert_eq!(o.max_num_seqs, Some(4));
    }

    #[test]
    fn hybrid_gate_non_hybrid_arch_is_unchanged() {
        let flagged = ServerConfig {
            spec: Some("ngram".into()),
            kv_cache_dtype: "int8".into(),
            swap_space: 1.0,
            workers: 4,
            max_num_seqs: 256,
            ..Default::default()
        };
        for arch in ["llama", "qwen3moe", "qwen35moe", ""] {
            assert!(!is_hybrid_arch(arch));
            for c in [ServerConfig::default(), flagged.clone()] {
                let o = check_hybrid_serving_flags(&c, arch).unwrap();
                assert_eq!(o, HybridOverrides::default(), "{arch}");
                let mut eff = c.clone();
                o.apply(&mut eff);
                assert_eq!(eff.disable_prefix_cache, c.disable_prefix_cache);
                assert_eq!(eff.spec, c.spec);
                assert_eq!((eff.workers, eff.max_num_seqs), (c.workers, c.max_num_seqs));
            }
        }
        assert!(is_hybrid_arch("qwen4exp"));
    }

    /// Serve auto-selection: a qwen4exp GGUF implies --serving; a qwen3moe
    /// GGUF and a llama safetensors dir are left alone.
    #[test]
    fn hybrid_gate_serve_auto_selection() {
        let q4 = tempfile::tempdir().unwrap();
        let spec = write_tiny_qwen4_gguf(q4.path(), &TinyQwen4Params::dense_f32()).unwrap();
        assert_eq!(gguf_architecture(&spec.gguf_path).as_deref(), Some("qwen4exp"));
        let mut c = ServerConfig { model_path: spec.gguf_path.to_string_lossy().into_owned(), ..Default::default() };
        assert!(!c.serving);
        let o = resolve_hybrid_serving(&mut c).unwrap().expect("hybrid");
        assert!(c.serving, "qwen4exp must imply --serving");
        assert!(o.hybrid && o.force_prefix_cache_off && o.spec_off);
        // Refused flags fail fast at this point (before any load).
        let mut bad = ServerConfig { kv_cache_dtype: "int8".into(), ..c.clone() };
        assert!(resolve_hybrid_serving(&mut bad).unwrap_err().contains("QWN4-05"));

        let moe = tempfile::tempdir().unwrap();
        let ms = crabinfer_core::serving::testing::tiny_qwen_moe_gguf::write_tiny_qwen3moe_gguf(
            moe.path(),
            &Default::default(),
        )
        .unwrap();
        assert_eq!(gguf_architecture(&ms.gguf_path).as_deref(), Some("qwen3moe"));
        let mut c = ServerConfig { model_path: ms.gguf_path.to_string_lossy().into_owned(), ..Default::default() };
        assert!(resolve_hybrid_serving(&mut c).unwrap().is_none());
        assert!(!c.serving);

        let ll = tempfile::tempdir().unwrap();
        crabinfer_core::serving::testing::tiny_llama::write_tiny_llama(ll.path()).unwrap();
        let mut c = ServerConfig { model_path: ll.path().to_string_lossy().into_owned(), ..Default::default() };
        assert!(resolve_hybrid_serving(&mut c).unwrap().is_none());
        assert!(!c.serving);
        // Not GGUF / missing / HF repo ids: no arch, no change.
        assert_eq!(gguf_architecture(&ll.path().join("config.json")), None);
        assert_eq!(gguf_architecture(&ll.path().join("missing.gguf")), None);
        let mut c = ServerConfig { model_path: "org/repo".into(), ..Default::default() };
        assert!(resolve_hybrid_serving(&mut c).unwrap().is_none());
    }

    fn fixture_cfg() -> (ServerConfig, tempfile::TempDir) {
        let d = tempfile::tempdir().unwrap();
        let spec = write_tiny_qwen4_gguf(d.path(), &TinyQwen4Params::dense_f32()).unwrap();
        let c = ServerConfig {
            model_path: spec.gguf_path.to_string_lossy().into_owned(),
            serving: true,
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            max_model_len: Some(1024),
            dtype: "f32".into(),
            ..ServerConfig::default()
        };
        (c, d)
    }

    /// The real load path on CPU: defaults (prefix cache on, `--spec auto`,
    /// max_num_seqs 64, workers 2) come out forced, the features report
    /// 1/0/0, and the engine generates.
    #[test]
    fn hybrid_gate_load_applies_overrides() {
        use engine_slot::EngineLoader;
        let (mut c, _d) = fixture_cfg();
        c.workers = 2;
        let loaded = ServingLoader { host_ram: None }.load(&c).expect("qwen4exp fixture loads on the serving engine");
        let slots = hybrid_state_slots().unwrap();
        assert_eq!(
            loaded.features,
            state::ModelFeatures { hybrid_recurrent: true, prefix_cache_enabled: false, spec_enabled: false, vision: false }
        );
        assert_eq!(loaded.static_meta().features, loaded.features);
        let eff = &loaded.effective_config;
        assert!(eff.disable_prefix_cache);
        assert_eq!(eff.spec.as_deref(), Some("off"));
        assert_eq!(eff.workers, 1);
        assert_eq!(eff.max_num_seqs, 64.min(slots));
        assert_eq!(loaded.pool.num_workers(), 1);
        // Lazy static metadata agrees with the eager load.
        assert_eq!(static_meta::resolve_static_meta(&c).unwrap().features, loaded.features);

        let params = crabinfer_core::serving::sequence::SamplingParams {
            temperature: 0.0,
            max_tokens: 6,
            ..Default::default()
        };
        let mut rx = loaded.pool.submit(vec![10, 20, 30, 40, 50], params).unwrap();
        let mut n = 0;
        while let Some(t) = rx.blocking_recv() {
            assert_ne!(t.finish_reason, Some(crabinfer_core::serving::sequence::FinishReason::Error));
            n += 1;
            if t.finish_reason.is_some() {
                break;
            }
        }
        assert_eq!(n, 6);
        assert_eq!(loaded.pool.prefix_cache_hits(), 0);
        loaded.pool.shutdown_and_join(std::time::Duration::from_secs(30)).unwrap();
    }

    /// Refused flags fail the load with the hybrid message (before weights).
    #[test]
    fn hybrid_gate_load_refuses_flags() {
        use engine_slot::EngineLoader;
        let (c, _d) = fixture_cfg();
        for (bad, want) in [
            (ServerConfig { kv_cache_dtype: "int8".into(), ..c.clone() }, "QWN4-05"),
            (ServerConfig { spec: Some("ngram".into()), ..c.clone() }, "QWN4-09"),
            (ServerConfig { swap_space: 1.0, ..c.clone() }, "recomputes"),
        ] {
            let e = ServingLoader { host_ram: None }.load(&bad).err().expect("refused");
            assert!(e.contains(want) && e.contains("qwen4exp"), "{want}: {e}");
        }
        // The legacy engine cannot load qwen4exp: build_state refuses it clearly.
        let legacy = ServerConfig { serving: false, ..c.clone() };
        let e = build_state(&legacy).err().expect("legacy refused").to_string();
        assert!(e.contains("needs the serving engine"), "{e}");
    }
}

/// 23-09 (QWN4-04): qwen4exp renders with the `qwen4` chat family.
#[cfg(test)]
mod qwen4_chat_arch_tests {
    use super::*;
    use crabinfer_core::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};

    const QWEN4_JINJA: &str = include_str!("../../crabinfer-core/src/serving/testing/golden/qwen4/chat_template.jinja");

    #[test]
    fn qwen4_template_chat_arch() {
        let none = |_: &str| false;
        let chatml_vocab = |t: &str| t == "<|im_start|>" || t == "<|im_end|>";
        // The official template has <|im_start|>: it must not downgrade qwen4exp to chatml.
        assert_eq!(detect_chat_arch("qwen4exp", Some(QWEN4_JINJA), none), "qwen4");
        assert_eq!(detect_chat_arch("qwen4exp", None, chatml_vocab), "qwen4");
        assert_eq!(chat_template_arch("qwen4_exp"), "qwen4");
        // Other architectures with the same markers are unchanged.
        assert_eq!(detect_chat_arch("llama", Some(QWEN4_JINJA), none), "chatml");
        assert_eq!(detect_chat_arch("qwen3", Some(QWEN4_JINJA), none), "qwen3");
        // <|im_end|> stops a qwen4 turn.
        let vocab = |t: &str| (t == "<|im_end|>").then_some(248046);
        assert_eq!(resolve_gguf_eos(Some(248046), "qwen4", vocab), vec![248046]);
        assert_eq!(resolve_gguf_eos(Some(248044), "qwen4", vocab), vec![248044, 248046]);
        // The fixture GGUF (general.architecture qwen4exp) resolves to qwen4.
        let d = tempfile::tempdir().unwrap();
        let spec = write_tiny_qwen4_gguf(d.path(), &TinyQwen4Params::dense_f32()).unwrap();
        let c = ServerConfig {
            model_path: spec.gguf_path.to_string_lossy().into_owned(),
            serving: true,
            cpu: true,
            ..ServerConfig::default()
        };
        assert_eq!(static_meta::resolve_static_meta(&c).unwrap().chat_template_arch, "qwen4");
    }
}
