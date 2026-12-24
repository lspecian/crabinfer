//! TOML configuration file support for CrabInfer.
//!
//! Precedence (highest to lowest): CLI flags > env vars > TOML file > defaults.
//!
//! Usage:
//! ```ignore
//! let cfg = load_config(None)?;                    // try ./crabinfer.toml
//! let mut server = cfg.to_server_config();         // fill defaults
//! apply_env_overrides(&mut server);                // env > TOML
//! apply_cli_overrides(&mut server, &cli_overrides); // CLI > env > TOML
//! ```

use crate::ServerConfig;
use serde::Deserialize;
use std::path::Path;

/// Deserialized representation of a `crabinfer.toml` file.
///
/// Every field is `Option<T>` so partial configs work naturally: omitted
/// keys stay `None` and get filled with defaults in [`to_server_config`].
#[derive(Debug, Deserialize, Default, Clone)]
#[serde(default)]
pub struct CrabInferConfig {
    pub model: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub context_length: Option<u32>,
    pub cpu: Option<bool>,
    pub advertise: Option<bool>,
    pub serving: Option<bool>,
    pub draft_model: Option<String>,
    pub num_draft_tokens: Option<u32>,
    /// Speculation mode: auto|off|ngram|mtp|model (default auto).
    pub spec: Option<String>,
    /// Advanced: auto-selector dwell in steps (default 8).
    pub spec_dwell: Option<usize>,
    /// MTP draft tokens per step (default 1).
    pub mtp_depth: Option<usize>,
    pub enforce_eager: Option<bool>,
    /// Stage safetensors weights on the host during load (15-07).
    pub weights_via_host: Option<bool>,
    /// Keep the embedding table on the host (15-07).
    pub embeddings_on_host: Option<bool>,
    /// Keep an untied half lm_head in half precision (15-07).
    pub half_lm_head: Option<bool>,
    pub gpu_memory_utilization: Option<f64>,
    pub max_num_seqs: Option<usize>,
    pub max_num_batched_tokens: Option<usize>,
    pub disable_prefix_cache: Option<bool>,
    pub quantization: Option<String>,
    /// KV cache mode (auto, fp16, bf16, int8, k8v4). TOML key `kv` is an alias.
    #[serde(alias = "kv")]
    pub kv_cache_dtype: Option<String>,
    /// Pinned KV cache byte budget (overrides the VRAM/RAM-derived budget).
    pub kv_cache_memory_bytes: Option<u64>,
    pub dtype: Option<String>,
    pub max_model_len: Option<usize>,
    pub chat_template: Option<String>,
    /// Qwen4 vision tower (mmproj GGUF) path; `none` disables image input (23-13).
    pub mmproj: Option<String>,
    /// Images larger than this many pixels are downscaled (default 4194304 = 4 MP).
    pub max_image_pixels: Option<u64>,
    pub swap_space: Option<f64>,
    pub workers: Option<usize>,
    pub enable_lora: Option<bool>,
    pub max_loras: Option<usize>,
    pub lora_modules: Option<String>,
    pub block_size: Option<usize>,
    pub routing_policy: Option<String>,
    pub tensor_parallel_size: Option<usize>,
    pub pipeline_parallel_stages: Option<usize>,
    pub normalize_agent_headers: Option<bool>,
    /// Per-request generation timeout in seconds (0 = none; default 120).
    pub request_timeout_secs: Option<u64>,
    /// Expert offload (Phase 14): routed experts in host RAM.
    pub expert_offload: Option<bool>,
    pub n_cpu_moe: Option<usize>,
    pub expert_cache_slots: Option<usize>,
    pub offload_max_batch: Option<usize>,
    pub expert_pin_gib: Option<f64>,
    pub expert_cpu_threads: Option<usize>,
    pub dump_routing: Option<std::path::PathBuf>,
    /// `expert_cache_mib = "auto"` or an integer MiB.
    pub expert_cache_mib: Option<ExpertCacheMib>,
    pub vram_reserve_mib: Option<u64>,
    pub expert_profile: Option<std::path::PathBuf>,
    pub expert_profile_save_secs: Option<u64>,
    /// `expert_adapt = true` (14-08, OFFL-06). Default false.
    pub expert_adapt: Option<bool>,
    /// `expert_prefetch = true` (14-08, OFFL-07). Default false.
    pub expert_prefetch: Option<bool>,
    // host KV tier (16-05)
    /// `host_kv_cache_mib = "auto"` / `0` / an integer MiB.
    #[serde(default, deserialize_with = "de_host_kv_mib")]
    pub host_kv_cache_mib: Option<String>,
    /// Free-RAM floor in MiB (default 4096).
    pub host_ram_floor_mib: Option<u64>,
    /// Host RAM limit in MiB for every accountant consumer.
    pub host_ram_limit_mib: Option<u64>,
    /// Minimum host-hit blocks worth restoring (TOML only; default 2).
    pub host_kv_min_restore_blocks: Option<usize>,
    /// Upper bound on the auto-pinned system-prompt prefix (default 32768).
    pub pin_prefix_max_tokens: Option<usize>,
    // [17-10 lifecycle]
    /// Start without loading the model; load on the first request (17-10).
    pub lazy: Option<bool>,
    /// Unload after N seconds without requests (0 = off).
    pub idle_unload_secs: Option<u64>,
    /// Bound on a request's wait for a load (default 300).
    pub load_timeout_secs: Option<u64>,
    /// Requests trigger a load when unloaded (default true).
    pub auto_load: Option<bool>,

    /// Auto-pin a shared system-prompt prefix (default true).
    pub auto_pin_prefix: Option<bool>,
    // [17-07 autofit]
    /// Fill unset settings from the hardware planner at load time (17-07).
    pub auto_fit: Option<bool>,
    /// Auto-fit target context (default min(max_position, 32768)).
    pub auto_fit_target_ctx: Option<usize>,

}

/// CLI override values. Each `Some` value means the user explicitly passed
/// the flag and should win over TOML + env.
#[derive(Debug, Default, Clone)]
pub struct CliOverrides {
    pub model: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub context_length: Option<u32>,
    pub cpu: Option<bool>,
    pub advertise: Option<bool>,
    pub serving: Option<bool>,
    pub draft_model: Option<String>,
    pub num_draft_tokens: Option<u32>,
    /// Speculation mode: auto|off|ngram|mtp|model (None = auto).
    pub spec: Option<String>,
    /// MTP draft tokens per step (default 1).
    pub mtp_depth: Option<usize>,
    pub enforce_eager: Option<bool>,
    /// Stage safetensors weights on the host during load (15-07).
    pub weights_via_host: Option<bool>,
    /// Keep the embedding table on the host (15-07).
    pub embeddings_on_host: Option<bool>,
    /// Keep an untied half lm_head in half precision (15-07).
    pub half_lm_head: Option<bool>,
    pub gpu_memory_utilization: Option<f64>,
    pub max_num_seqs: Option<usize>,
    pub max_num_batched_tokens: Option<usize>,
    pub disable_prefix_cache: Option<bool>,
    pub quantization: Option<String>,
    /// Resolved `--kv` / `--kv-cache-dtype` (see [`resolve_kv_flags`]).
    pub kv_cache_dtype: Option<String>,
    /// `--kv-cache-memory-bytes`.
    pub kv_cache_memory_bytes: Option<u64>,
    pub dtype: Option<String>,
    pub max_model_len: Option<usize>,
    pub chat_template: Option<String>,
    /// `--mmproj PATH|none` (23-13).
    pub mmproj: Option<String>,
    /// `--max-image-pixels N` (23-13).
    pub max_image_pixels: Option<u64>,
    pub swap_space: Option<f64>,
    pub workers: Option<usize>,
    pub enable_lora: Option<bool>,
    pub max_loras: Option<usize>,
    pub lora_modules: Option<String>,
    pub block_size: Option<usize>,
    pub routing_policy: Option<String>,
    pub tensor_parallel_size: Option<usize>,
    pub pipeline_parallel_stages: Option<usize>,
    pub normalize_agent_headers: Option<bool>,
    /// `--request-timeout-secs N` (0 = no timeout).
    pub request_timeout_secs: Option<u64>,
    /// `--expert-offload` (Some(true) when passed).
    pub expert_offload: Option<bool>,
    /// `--n-cpu-moe`.
    pub n_cpu_moe: Option<usize>,
    /// `--expert-cache-slots`.
    pub expert_cache_slots: Option<usize>,
    /// `--offload-max-batch`.
    pub offload_max_batch: Option<usize>,
    /// `--expert-pin-gib`.
    pub expert_pin_gib: Option<f64>,
    /// `--expert-cpu-threads`.
    pub expert_cpu_threads: Option<usize>,
    /// `--dump-routing PATH`.
    pub dump_routing: Option<std::path::PathBuf>,
    /// `--expert-cache-mib auto|N`.
    pub expert_cache_mib: Option<ExpertCacheMib>,
    /// `--vram-reserve-mib N`.
    pub vram_reserve_mib: Option<u64>,
    /// `--expert-profile PATH`.
    pub expert_profile: Option<std::path::PathBuf>,
    /// `--expert-profile-save-secs N`.
    pub expert_profile_save_secs: Option<u64>,
    /// `--expert-adapt on|off`.
    pub expert_adapt: Option<bool>,
    /// `--expert-prefetch on|off`.
    pub expert_prefetch: Option<bool>,
    // host KV tier (16-05)
    /// `--host-kv-cache-mib auto|0|N`.
    pub host_kv_cache_mib: Option<String>,
    /// `--host-ram-floor-mib N`.
    pub host_ram_floor_mib: Option<u64>,
    /// `--host-ram-limit-mib N`.
    pub host_ram_limit_mib: Option<u64>,
    /// `--pin-prefix-max-tokens N`.
    pub pin_prefix_max_tokens: Option<usize>,
    // [17-10 lifecycle]
    /// `--lazy`.
    pub lazy: Option<bool>,
    /// `--idle-unload SECS`.
    pub idle_unload_secs: Option<u64>,
    /// `--load-timeout SECS`.
    pub load_timeout_secs: Option<u64>,
    /// `--no-auto-load` (Some(false) when passed).
    pub auto_load: Option<bool>,

    /// `--no-auto-pin-prefix` (Some(false) when passed).
    pub auto_pin_prefix: Option<bool>,
    // [17-07 autofit]
    /// `--auto-fit`.
    pub auto_fit: Option<bool>,
    /// `--auto-fit-target-ctx N`.
    pub auto_fit_target_ctx: Option<usize>,

}

impl CrabInferConfig {
    /// Merge CLI overrides into this config. For each `Some` value in
    /// `overrides`, the corresponding field is replaced.
    pub fn merge_cli_overrides(&mut self, overrides: &CliOverrides) {
        macro_rules! merge {
            ($field:ident) => {
                if overrides.$field.is_some() {
                    self.$field = overrides.$field.clone();
                }
            };
        }
        merge!(model);
        merge!(host);
        merge!(port);
        merge!(context_length);
        merge!(cpu);
        merge!(advertise);
        merge!(serving);
        merge!(draft_model);
        merge!(num_draft_tokens);
        merge!(spec);
        merge!(mtp_depth);
        merge!(enforce_eager);
        merge!(weights_via_host);
        merge!(embeddings_on_host);
        merge!(half_lm_head);
        merge!(gpu_memory_utilization);
        merge!(max_num_seqs);
        merge!(max_num_batched_tokens);
        merge!(disable_prefix_cache);
        merge!(quantization);
        merge!(kv_cache_dtype);
        merge!(kv_cache_memory_bytes);
        merge!(dtype);
        merge!(max_model_len);
        merge!(chat_template);
        merge!(mmproj);
        merge!(max_image_pixels);
        merge!(swap_space);
        merge!(workers);
        merge!(enable_lora);
        merge!(max_loras);
        merge!(lora_modules);
        merge!(block_size);
        merge!(routing_policy);
        merge!(tensor_parallel_size);
        merge!(pipeline_parallel_stages);
        merge!(normalize_agent_headers);
        merge!(request_timeout_secs);
        merge!(expert_offload);
        merge!(n_cpu_moe);
        merge!(expert_cache_slots);
        merge!(offload_max_batch);
        merge!(expert_pin_gib);
        merge!(expert_cpu_threads);
        merge!(dump_routing);
        merge!(expert_cache_mib);
        merge!(vram_reserve_mib);
        merge!(expert_profile);
        merge!(expert_profile_save_secs);
        merge!(expert_adapt);
        merge!(expert_prefetch);
        // host KV tier (16-05)
        merge!(host_kv_cache_mib);
        merge!(host_ram_floor_mib);
        merge!(host_ram_limit_mib);
        merge!(pin_prefix_max_tokens);
        // [17-10 lifecycle]
        merge!(lazy);
        merge!(idle_unload_secs);
        merge!(load_timeout_secs);
        merge!(auto_load);

        merge!(auto_pin_prefix);
        // [17-07 autofit]
        merge!(auto_fit);
        merge!(auto_fit_target_ctx);

    }

    /// Convert to a concrete [`ServerConfig`] filling in defaults for any
    /// `None` fields.
    pub fn to_server_config(&self) -> ServerConfig {
        ServerConfig {
            model_path: self.model.clone().unwrap_or_default(),
            host: self.host.clone().unwrap_or_else(|| "127.0.0.1".to_string()),
            port: self.port.unwrap_or(8080),
            context_length: self.context_length.unwrap_or(4096),
            cpu: self.cpu.unwrap_or(false),
            advertise: self.advertise.unwrap_or(false),
            serving: self.serving.unwrap_or(false),
            draft_model_path: self.draft_model.clone(),
            num_draft_tokens: self.num_draft_tokens.unwrap_or(4),
            spec: self.spec.clone(),
            spec_dwell: self.spec_dwell.unwrap_or(8),
            mtp_depth: self.mtp_depth.unwrap_or(1).max(1),
            enforce_eager: self.enforce_eager.unwrap_or(false),
            weights_via_host: self.weights_via_host.unwrap_or(false),
            embeddings_on_host: self.embeddings_on_host.unwrap_or(false),
            half_lm_head: self.half_lm_head.unwrap_or(false),
            gpu_memory_utilization: self.gpu_memory_utilization.unwrap_or(0.90),
            max_num_seqs: self.max_num_seqs.unwrap_or(64),
            max_num_batched_tokens: self.max_num_batched_tokens.unwrap_or(2048),
            disable_prefix_cache: self.disable_prefix_cache.unwrap_or(false),
            quantization: self.quantization.clone().unwrap_or_else(|| "none".to_string()),
            kv_cache_dtype: self.kv_cache_dtype.clone().unwrap_or_else(|| "auto".to_string()),
            kv_cache_memory_bytes: self.kv_cache_memory_bytes,
            dtype: self.dtype.clone().unwrap_or_else(|| "auto".to_string()),
            max_model_len: self.max_model_len,
            chat_template: self.chat_template.clone(),
            mmproj: self.mmproj.clone(),
            max_image_pixels: self
                .max_image_pixels
                .unwrap_or(crabinfer_core::serving::models::qwen4_vision::DEFAULT_MAX_IMAGE_PIXELS),
            swap_space: self.swap_space.unwrap_or(0.0),
            workers: self.workers.unwrap_or(1),
            enable_lora: self.enable_lora.unwrap_or(false),
            max_loras: self.max_loras.unwrap_or(4),
            lora_modules: self.lora_modules.clone(),
            block_size: self.block_size.unwrap_or(16),
            routing_policy: self.routing_policy.clone(),
            tensor_parallel_size: self.tensor_parallel_size.unwrap_or(1),
            pipeline_parallel_stages: self.pipeline_parallel_stages.unwrap_or(1),
            normalize_agent_headers: self.normalize_agent_headers.unwrap_or(true),
            request_timeout_secs: self.request_timeout_secs.unwrap_or(DEFAULT_REQUEST_TIMEOUT_SECS),
            expert_offload: self.expert_offload.unwrap_or(false),
            n_cpu_moe: self.n_cpu_moe.unwrap_or(0),
            expert_cache_slots: self.expert_cache_slots,
            offload_max_batch: self.offload_max_batch.unwrap_or(DEFAULT_OFFLOAD_MAX_BATCH),
            expert_pin_gib: self.expert_pin_gib,
            expert_cpu_threads: self.expert_cpu_threads,
            dump_routing: self.dump_routing.clone(),
            expert_cache_mib: self.expert_cache_mib.unwrap_or_default(),
            vram_reserve_mib: self.vram_reserve_mib.unwrap_or(0),
            expert_profile: self.expert_profile.clone(),
            expert_profile_save_secs: self.expert_profile_save_secs.unwrap_or(DEFAULT_PROFILE_SAVE_SECS),
            // 14-08: adaptive swaps and next-layer prefetch ship default off.
            expert_adapt: self.expert_adapt.unwrap_or(false),
            expert_prefetch: self.expert_prefetch.unwrap_or(false),
            // host KV tier (16-05)
            host_kv_cache_mib: self.host_kv_cache_mib.clone(),
            host_ram_floor_mib: self.host_ram_floor_mib.unwrap_or(crate::DEFAULT_HOST_RAM_FLOOR_MIB),
            host_ram_limit_mib: self.host_ram_limit_mib,
            host_kv_min_restore_blocks: self.host_kv_min_restore_blocks.unwrap_or(2),
            pin_prefix_max_tokens: self.pin_prefix_max_tokens.unwrap_or(crate::DEFAULT_PIN_PREFIX_MAX_TOKENS),
            auto_pin_prefix: self.auto_pin_prefix.unwrap_or(true),
            // [17-10 lifecycle]
            lazy: self.lazy.unwrap_or(false),
            idle_unload_secs: self.idle_unload_secs.filter(|&s| s > 0),
            load_timeout_secs: self.load_timeout_secs.unwrap_or(crate::engine_slot::DEFAULT_LOAD_TIMEOUT_SECS),
            auto_load: self.auto_load.unwrap_or(true),

            host_ram_simulated_available_mib: None,
            hf_repo_id: None,
            // [17-07 autofit]
            auto_fit: self.auto_fit.unwrap_or(false),
            auto_fit_target_ctx: self.auto_fit_target_ctx,
            autofit_user_set: crate::autofit::user_set_from(&[
                ("max_model_len", self.max_model_len.is_some()),
                ("kv_cache_dtype", self.kv_cache_dtype.is_some()),
                ("expert_offload", self.expert_offload.is_some()),
                ("n_cpu_moe", self.n_cpu_moe.is_some()),
                ("max_num_seqs", self.max_num_seqs.is_some()),
                ("gpu_memory_utilization", self.gpu_memory_utilization.is_some()),
            ]),
            plan_hardware: None,

        }
    }
}

/// Load a [`CrabInferConfig`] from a TOML file.
///
/// - If `path` is `Some`, load from that exact path (error if missing).
/// - If `path` is `None`, try `./crabinfer.toml` in the current directory.
///   If the file doesn't exist, return a default config (no error).
pub fn load_config(path: Option<&Path>) -> Result<CrabInferConfig, Box<dyn std::error::Error>> {
    match path {
        Some(p) => {
            let contents = std::fs::read_to_string(p)
                .map_err(|e| format!("Failed to read config file {}: {e}", p.display()))?;
            let cfg: CrabInferConfig = toml::from_str(&contents)
                .map_err(|e| format!("Failed to parse config file {}: {e}", p.display()))?;
            Ok(cfg)
        }
        None => {
            let default_path = Path::new("crabinfer.toml");
            if default_path.exists() {
                let contents = std::fs::read_to_string(default_path)
                    .map_err(|e| format!("Failed to read crabinfer.toml: {e}"))?;
                let cfg: CrabInferConfig = toml::from_str(&contents)
                    .map_err(|e| format!("Failed to parse crabinfer.toml: {e}"))?;
                Ok(cfg)
            } else {
                Ok(CrabInferConfig::default())
            }
        }
    }
}

/// Apply environment variable overrides to a [`ServerConfig`].
///
/// Supported variables:
/// - `CRABINFER_HOST` -- host to bind to
/// - `CRABINFER_PORT` -- port number
/// - `CRABINFER_GPU_MEMORY_UTILIZATION` -- GPU memory fraction (0.0-1.0)
/// - `CRABINFER_MAX_NUM_SEQS` -- maximum concurrent sequences
/// - `CRABINFER_MAX_NUM_BATCHED_TOKENS` -- max tokens per scheduling step
/// - `CRABINFER_MAX_MODEL_LEN` -- override model context length
/// - `CRABINFER_QUANTIZATION` -- weight quantization method
/// - `CRABINFER_KV_CACHE_DTYPE` -- KV cache data type
/// - `CRABINFER_KV` -- KV cache mode (alias of `CRABINFER_KV_CACHE_DTYPE`; wins on conflict, with a warning)
/// - `CRABINFER_KV_CACHE_MEMORY_BYTES` -- pinned KV cache byte budget
/// - `CRABINFER_DTYPE` -- model weight dtype (auto, f32, f16, bf16)
/// - `CRABINFER_CHAT_TEMPLATE` -- chat template override
/// - `CRABINFER_ENFORCE_EAGER` -- set to "1" or "true" to disable CUDA graphs
/// - `CRABINFER_SWAP_SPACE` -- CPU swap space for KV cache in GiB (0 = disabled)
/// - `CRABINFER_ROUTING_POLICY` -- request routing policy: round-robin or cache-aware
/// - `CRABINFER_SPEC` -- speculation mode: auto|off|ngram|mtp|model (default auto)
/// - `CRABINFER_SPEC_DWELL` -- advanced: auto-selector dwell in steps (default 8)
/// - `CRABINFER_MTP_DEPTH` -- MTP draft tokens per step (default 1)
/// - `CRABINFER_REQUEST_TIMEOUT_SECS` -- per-request generation timeout (0 = none, default 120)
/// - `CRABINFER_HOST_KV_CACHE_MIB` -- host KV tier size: auto, 0 or MiB (16-05)
/// - `CRABINFER_HOST_RAM_FLOOR_MIB` -- free-RAM floor in MiB (default 4096)
/// - `CRABINFER_HOST_RAM_LIMIT_MIB` -- host RAM limit in MiB for all accountant consumers
pub fn apply_env_overrides(config: &mut ServerConfig) {
    use std::env;

    // host KV tier (16-05)
    if let Ok(v) = env::var("CRABINFER_HOST_KV_CACHE_MIB") {
        match parse_host_kv_cache_mib(&v) {
            Ok(_) => config.host_kv_cache_mib = Some(v.trim().to_string()),
            Err(e) => tracing::warn!("ignoring CRABINFER_HOST_KV_CACHE_MIB: {e}"),
        }
    }
    if let Ok(v) = env::var("CRABINFER_HOST_RAM_FLOOR_MIB") {
        match v.trim().parse::<u64>() {
            Ok(n) => config.host_ram_floor_mib = n,
            Err(_) => tracing::warn!("ignoring invalid CRABINFER_HOST_RAM_FLOOR_MIB={v:?}"),
        }
    }
    if let Ok(v) = env::var("CRABINFER_HOST_RAM_LIMIT_MIB") {
        match v.trim().parse::<u64>() {
            Ok(n) => config.host_ram_limit_mib = Some(n),
            Err(_) => tracing::warn!("ignoring invalid CRABINFER_HOST_RAM_LIMIT_MIB={v:?}"),
        }
    }

    if let Ok(v) = env::var("CRABINFER_REQUEST_TIMEOUT_SECS") {
        match v.trim().parse() {
            Ok(n) => config.request_timeout_secs = n,
            Err(_) => tracing::warn!("CRABINFER_REQUEST_TIMEOUT_SECS={v:?} is not a whole number of seconds; ignored"),
        }
    }

    if let Ok(v) = env::var("CRABINFER_NORMALIZE_AGENT_HEADERS") {
        match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" => config.normalize_agent_headers = false,
            "1" | "true" | "on" => config.normalize_agent_headers = true,
            _ => {}
        }
    }

    if let Ok(v) = env::var("CRABINFER_HOST") {
        config.host = v;
    }
    if let Ok(v) = env::var("CRABINFER_PORT") {
        if let Ok(p) = v.parse() {
            config.port = p;
        }
    }
    if let Ok(v) = env::var("CRABINFER_GPU_MEMORY_UTILIZATION") {
        if let Ok(f) = v.parse() {
            config.gpu_memory_utilization = f;
        }
    }
    if let Ok(v) = env::var("CRABINFER_MAX_NUM_SEQS") {
        if let Ok(n) = v.parse() {
            config.max_num_seqs = n;
        }
    }
    if let Ok(v) = env::var("CRABINFER_MAX_NUM_BATCHED_TOKENS") {
        if let Ok(n) = v.parse() {
            config.max_num_batched_tokens = n;
        }
    }
    if let Ok(v) = env::var("CRABINFER_MAX_MODEL_LEN") {
        if let Ok(n) = v.parse() {
            config.max_model_len = Some(n);
        }
    }
    if let Ok(v) = env::var("CRABINFER_QUANTIZATION") {
        config.quantization = v;
    }
    let env_kv = env::var("CRABINFER_KV").ok();
    let env_kv_dtype = env::var("CRABINFER_KV_CACHE_DTYPE").ok();
    match resolve_kv_flags(env_kv.as_deref(), env_kv_dtype.as_deref()) {
        Ok(Some(v)) => config.kv_cache_dtype = v,
        Ok(None) => {}
        Err(e) => {
            tracing::warn!("CRABINFER_KV and CRABINFER_KV_CACHE_DTYPE: {e}; using CRABINFER_KV");
            if let Some(v) = env_kv {
                config.kv_cache_dtype = v;
            }
        }
    }
    if let Ok(v) = env::var("CRABINFER_KV_CACHE_MEMORY_BYTES") {
        match v.trim().parse::<u64>() {
            Ok(n) => config.kv_cache_memory_bytes = Some(n),
            Err(_) => tracing::warn!("ignoring invalid CRABINFER_KV_CACHE_MEMORY_BYTES={v:?}"),
        }
    }
    if let Ok(v) = env::var("CRABINFER_DTYPE") {
        config.dtype = v;
    }
    if let Ok(v) = env::var("CRABINFER_CHAT_TEMPLATE") {
        config.chat_template = Some(v);
    }
    if let Ok(v) = env::var("CRABINFER_ENFORCE_EAGER") {
        config.enforce_eager = v == "1" || v.eq_ignore_ascii_case("true");
    }
    if let Ok(v) = env::var("CRABINFER_WEIGHTS_VIA_HOST") {
        config.weights_via_host = v == "1" || v.eq_ignore_ascii_case("true");
    }
    if let Ok(v) = env::var("CRABINFER_EMBEDDINGS_ON_HOST") {
        config.embeddings_on_host = v == "1" || v.eq_ignore_ascii_case("true");
    }
    if let Ok(v) = env::var("CRABINFER_HALF_LM_HEAD") {
        config.half_lm_head = v == "1" || v.eq_ignore_ascii_case("true");
    }
    if let Ok(v) = env::var("CRABINFER_SWAP_SPACE") {
        if let Ok(f) = v.parse() {
            config.swap_space = f;
        }
    }
    if let Ok(v) = env::var("CRABINFER_WORKERS") {
        if let Ok(n) = v.parse() {
            config.workers = n;
        }
    }
    if let Ok(v) = env::var("CRABINFER_BLOCK_SIZE") {
        if let Ok(n) = v.parse() {
            config.block_size = n;
        }
    }
    if let Ok(v) = env::var("CRABINFER_TENSOR_PARALLEL_SIZE") {
        if let Ok(n) = v.parse() {
            config.tensor_parallel_size = n;
        }
    }
    if let Ok(v) = env::var("CRABINFER_PIPELINE_PARALLEL_STAGES") {
        if let Ok(n) = v.parse() {
            config.pipeline_parallel_stages = n;
        }
    }
    if let Ok(v) = env::var("CRABINFER_ROUTING_POLICY") {
        config.routing_policy = Some(v);
    }
    if let Ok(v) = env::var("CRABINFER_SPEC") {
        config.spec = Some(v);
    }
    // 23-13: vision tower and image cap.
    if let Ok(v) = env::var("CRABINFER_MMPROJ") {
        config.mmproj = Some(v);
    }
    if let Ok(v) = env::var("CRABINFER_MAX_IMAGE_PIXELS") {
        match parse_max_image_pixels(&v) {
            Ok(n) => config.max_image_pixels = n,
            Err(e) => tracing::warn!("ignoring CRABINFER_MAX_IMAGE_PIXELS={v:?}: {e}"),
        }
    }
    if let Ok(v) = env::var("CRABINFER_SPEC_DWELL") {
        match v.trim().parse::<usize>() {
            Ok(d) => config.spec_dwell = d,
            _ => tracing::warn!("ignoring invalid CRABINFER_SPEC_DWELL={v:?} (expected an integer)"),
        }
    }
    // [17-10 lifecycle]
    crate::engine_slot::apply_lifecycle_env(config, |k| env::var(k).ok());

    if let Ok(v) = env::var("CRABINFER_MTP_DEPTH") {
        match v.trim().parse::<usize>() {
            Ok(d) if d >= 1 => config.mtp_depth = d,
            _ => tracing::warn!("ignoring invalid CRABINFER_MTP_DEPTH={v:?} (expected an integer >= 1)"),
        }
    }
    // [17-07 autofit]
    crate::autofit::apply_autofit_env(config, |k| env::var(k).ok());

}

/// Merge `--kv` with `--kv-cache-dtype` (or the matching env vars).
///
/// Both are parsed as [`KVCacheDType`](crabinfer_core::serving::quantization::KVCacheDType).
/// If both are set and parse to different modes this errors
/// ("--kv and --kv-cache-dtype disagree"); otherwise whichever is set is
/// returned (`--kv` spelling preferred when both agree). Invalid values error
/// with the parser's message.
pub fn resolve_kv_flags(kv: Option<&str>, kv_cache_dtype: Option<&str>) -> Result<Option<String>, String> {
    use crabinfer_core::serving::quantization::KVCacheDType;
    let parse = |flag: &str, v: &str| -> Result<KVCacheDType, String> {
        v.parse::<KVCacheDType>().map_err(|e| format!("invalid {flag} {v:?}: {e}"))
    };
    match (kv, kv_cache_dtype) {
        (Some(a), Some(b)) => {
            let (pa, pb) = (parse("--kv", a)?, parse("--kv-cache-dtype", b)?);
            if pa != pb {
                return Err(format!("--kv and --kv-cache-dtype disagree (--kv {a}, --kv-cache-dtype {b})"));
            }
            Ok(Some(a.to_string()))
        }
        (Some(a), None) => parse("--kv", a).map(|_| Some(a.to_string())),
        (None, Some(b)) => parse("--kv-cache-dtype", b).map(|_| Some(b.to_string())),
        (None, None) => Ok(None),
    }
}

/// Apply CLI overrides to a fully-resolved [`ServerConfig`].
///
/// Only fields where the user explicitly passed a CLI flag (`Some`) are
/// overwritten. This is the final step and gives CLI the highest precedence.
pub fn apply_cli_overrides(config: &mut ServerConfig, overrides: &CliOverrides) {
    if let Some(v) = overrides.normalize_agent_headers {
        config.normalize_agent_headers = v;
    }
    if let Some(v) = overrides.request_timeout_secs {
        config.request_timeout_secs = v;
    }
    if overrides.mmproj.is_some() {
        config.mmproj = overrides.mmproj.clone();
    }
    if let Some(v) = overrides.max_image_pixels {
        config.max_image_pixels = v;
    }
    if let Some(ref v) = overrides.model {
        config.model_path = v.clone();
    }
    if let Some(ref v) = overrides.host {
        config.host = v.clone();
    }
    if let Some(v) = overrides.port {
        config.port = v;
    }
    if let Some(v) = overrides.context_length {
        config.context_length = v;
    }
    if let Some(v) = overrides.cpu {
        config.cpu = v;
    }
    if let Some(v) = overrides.advertise {
        config.advertise = v;
    }
    if let Some(v) = overrides.serving {
        config.serving = v;
    }
    if overrides.draft_model.is_some() {
        config.draft_model_path = overrides.draft_model.clone();
    }
    if let Some(v) = overrides.num_draft_tokens {
        config.num_draft_tokens = v;
    }
    if overrides.spec.is_some() {
        config.spec = overrides.spec.clone();
    }
    if let Some(v) = overrides.mtp_depth {
        config.mtp_depth = v.max(1);
    }
    if let Some(v) = overrides.enforce_eager {
        config.enforce_eager = v;
    }
    if let Some(v) = overrides.weights_via_host {
        config.weights_via_host = v;
    }
    if let Some(v) = overrides.embeddings_on_host {
        config.embeddings_on_host = v;
    }
    if let Some(v) = overrides.half_lm_head {
        config.half_lm_head = v;
    }
    if let Some(v) = overrides.gpu_memory_utilization {
        config.gpu_memory_utilization = v;
    }
    if let Some(v) = overrides.max_num_seqs {
        config.max_num_seqs = v;
    }
    if let Some(v) = overrides.max_num_batched_tokens {
        config.max_num_batched_tokens = v;
    }
    if let Some(v) = overrides.disable_prefix_cache {
        config.disable_prefix_cache = v;
    }
    if let Some(ref v) = overrides.quantization {
        config.quantization = v.clone();
    }
    if let Some(ref v) = overrides.kv_cache_dtype {
        config.kv_cache_dtype = v.clone();
    }
    if overrides.kv_cache_memory_bytes.is_some() {
        config.kv_cache_memory_bytes = overrides.kv_cache_memory_bytes;
    }
    if let Some(ref v) = overrides.dtype {
        config.dtype = v.clone();
    }
    if overrides.max_model_len.is_some() {
        config.max_model_len = overrides.max_model_len;
    }
    if overrides.chat_template.is_some() {
        config.chat_template = overrides.chat_template.clone();
    }
    if let Some(v) = overrides.swap_space {
        config.swap_space = v;
    }
    if let Some(v) = overrides.workers {
        config.workers = v;
    }
    if let Some(v) = overrides.enable_lora {
        config.enable_lora = v;
    }
    if let Some(v) = overrides.max_loras {
        config.max_loras = v;
    }
    if overrides.lora_modules.is_some() {
        config.lora_modules = overrides.lora_modules.clone();
    }
    if let Some(v) = overrides.block_size {
        config.block_size = v;
    }
    if overrides.routing_policy.is_some() {
        config.routing_policy = overrides.routing_policy.clone();
    }
    if let Some(v) = overrides.tensor_parallel_size {
        config.tensor_parallel_size = v;
    }
    if let Some(v) = overrides.pipeline_parallel_stages {
        config.pipeline_parallel_stages = v;
    }
    if let Some(v) = overrides.expert_offload {
        config.expert_offload = v;
    }
    if let Some(v) = overrides.n_cpu_moe {
        config.n_cpu_moe = v;
    }
    if overrides.expert_cache_slots.is_some() {
        config.expert_cache_slots = overrides.expert_cache_slots;
    }
    if let Some(v) = overrides.offload_max_batch {
        config.offload_max_batch = v;
    }
    if overrides.expert_pin_gib.is_some() {
        config.expert_pin_gib = overrides.expert_pin_gib;
    }
    if overrides.expert_cpu_threads.is_some() {
        config.expert_cpu_threads = overrides.expert_cpu_threads;
    }
    if overrides.dump_routing.is_some() {
        config.dump_routing = overrides.dump_routing.clone();
    }
    if let Some(v) = overrides.expert_cache_mib {
        config.expert_cache_mib = v;
    }
    if let Some(v) = overrides.vram_reserve_mib {
        config.vram_reserve_mib = v;
    }
    if overrides.expert_profile.is_some() {
        config.expert_profile = overrides.expert_profile.clone();
    }
    if let Some(v) = overrides.expert_profile_save_secs {
        config.expert_profile_save_secs = v;
    }
    if let Some(v) = overrides.expert_adapt {
        config.expert_adapt = v;
    }
    if let Some(v) = overrides.expert_prefetch {
        config.expert_prefetch = v;
    }
    // host KV tier (16-05)
    if overrides.host_kv_cache_mib.is_some() {
        config.host_kv_cache_mib = overrides.host_kv_cache_mib.clone();
    }
    if let Some(v) = overrides.host_ram_floor_mib {
        config.host_ram_floor_mib = v;
    }
    if overrides.host_ram_limit_mib.is_some() {
        config.host_ram_limit_mib = overrides.host_ram_limit_mib;
    }
    if let Some(v) = overrides.pin_prefix_max_tokens {
        config.pin_prefix_max_tokens = v;
    }
    // [17-10 lifecycle]
    if let Some(v) = overrides.lazy {
        config.lazy = v;
    }
    if let Some(v) = overrides.idle_unload_secs {
        config.idle_unload_secs = (v > 0).then_some(v);
    }
    if let Some(v) = overrides.load_timeout_secs {
        config.load_timeout_secs = v;
    }
    if let Some(v) = overrides.auto_load {
        config.auto_load = v;
    }

    if let Some(v) = overrides.auto_pin_prefix {
        config.auto_pin_prefix = v;
    }
    // [17-07 autofit]
    crate::autofit::apply_autofit_cli(config, overrides);

}

// ─── host KV tier (16-05) ─────────────────────────────────────────────────

/// Parse `--host-kv-cache-mib`: `auto` or a non-negative integer MiB count.
pub fn parse_host_kv_cache_mib(s: &str) -> Result<crate::HostKvSize, String> {
    use crate::HostKvSize;
    let t = s.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(HostKvSize::Auto);
    }
    t.parse::<u64>()
        .map(HostKvSize::Mib)
        .map_err(|_| format!("--host-kv-cache-mib expects 'auto', 0 or a MiB count, got {s:?}"))
}

/// TOML `host_kv_cache_mib`: an integer or a string (`"auto"`, `"512"`).
fn de_host_kv_mib<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        N(u64),
        S(String),
    }
    let v = Option::<Raw>::deserialize(d)?;
    match v {
        None => Ok(None),
        Some(Raw::N(n)) => Ok(Some(n.to_string())),
        Some(Raw::S(s)) => {
            parse_host_kv_cache_mib(&s).map_err(serde::de::Error::custom)?;
            Ok(Some(s.trim().to_string()))
        }
    }
}

/// Host KV tier flags shared by `crabinfer-server` and `crabinfer serve`.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct HostKvArgs {
    /// Host RAM tier for evicted prefix KV blocks (default auto on CUDA, 0 elsewhere)
    #[arg(long, value_name = "auto|0|N", value_parser = validate_host_kv_cache_mib)]
    pub host_kv_cache_mib: Option<String>,

    /// Keep at least N MiB of RAM free; host KV tier and expert arena both honor it (default 4096)
    #[arg(long, value_name = "N")]
    pub host_ram_floor_mib: Option<u64>,

    /// Upper bound in MiB on host RAM reserved by the host KV tier and the expert arena together
    #[arg(long, value_name = "N")]
    pub host_ram_limit_mib: Option<u64>,

    /// Upper bound on the auto-pinned shared system-prompt prefix (default 32768)
    #[arg(long, value_name = "N")]
    pub pin_prefix_max_tokens: Option<usize>,

    /// Do not auto-pin a shared system-prompt prefix in the host KV tier
    #[arg(long)]
    pub no_auto_pin_prefix: bool,
}

fn validate_host_kv_cache_mib(s: &str) -> Result<String, String> {
    parse_host_kv_cache_mib(s).map(|_| s.trim().to_string())
}

impl HostKvArgs {
    /// Copy the passed flags into `o`.
    pub fn apply(&self, o: &mut CliOverrides) {
        o.host_kv_cache_mib = self.host_kv_cache_mib.clone();
        o.host_ram_floor_mib = self.host_ram_floor_mib;
        o.host_ram_limit_mib = self.host_ram_limit_mib;
        o.pin_prefix_max_tokens = self.pin_prefix_max_tokens;
        o.auto_pin_prefix = self.no_auto_pin_prefix.then_some(false);
    }
}

// ─── Image input (23-13) ───────────────────────────────────────────────────

/// `--mmproj` / `--max-image-pixels` (serve, run, chat).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct VisionArgs {
    /// Qwen4 vision tower (mmproj GGUF). Default: the single mmproj-*.gguf next to the model; `none` turns image input off
    #[arg(long, value_name = "PATH|none")]
    pub mmproj: Option<String>,

    /// Images larger than this many pixels are downscaled, keeping aspect ratio (default 4194304 = 4 MP)
    #[arg(long, value_name = "N", value_parser = parse_max_image_pixels)]
    pub max_image_pixels: Option<u64>,
}

impl VisionArgs {
    /// Copy the passed flags into `o`.
    pub fn apply(&self, o: &mut CliOverrides) {
        o.mmproj = self.mmproj.clone();
        o.max_image_pixels = self.max_image_pixels;
    }
}

/// `--max-image-pixels`: an integer >= the processor minimum (65,536 px).
pub fn parse_max_image_pixels(s: &str) -> Result<u64, String> {
    use crabinfer_core::serving::models::qwen4_vision::MIN_IMAGE_PIXELS;
    let n: u64 = s.trim().replace('_', "").parse().map_err(|_| format!("expected an integer pixel count, got {s:?}"))?;
    if n < MIN_IMAGE_PIXELS {
        return Err(format!("must be at least {MIN_IMAGE_PIXELS} (the image processor's minimum), got {n}"));
    }
    Ok(n)
}

// ─── Expert offload (Phase 14) ────────────────────────────────────────────

/// Default `--offload-max-batch`: hit rates collapse above batch 4 (Pitfall 5).
pub const DEFAULT_OFFLOAD_MAX_BATCH: usize = 4;

/// `--expert-cache-mib auto|N`: VRAM expert cache budget under offload.
/// `Auto` sizes the cache last from free VRAM (OFFL-03); `Mib(n)` caps it at
/// `n` MiB (never above what `Auto` would allow on CUDA).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "CacheMibRaw")]
pub enum ExpertCacheMib {
    #[default]
    Auto,
    Mib(u64),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CacheMibRaw {
    N(u64),
    S(String),
}

impl TryFrom<CacheMibRaw> for ExpertCacheMib {
    type Error = String;
    fn try_from(r: CacheMibRaw) -> Result<Self, String> {
        match r {
            CacheMibRaw::N(n) => Ok(ExpertCacheMib::Mib(n)),
            CacheMibRaw::S(s) => parse_expert_cache_mib(&s),
        }
    }
}

impl ExpertCacheMib {
    /// Explicit MiB, or None for auto.
    pub fn explicit(self) -> Option<u64> {
        match self {
            ExpertCacheMib::Auto => None,
            ExpertCacheMib::Mib(n) => Some(n),
        }
    }
}

/// Parse `--expert-cache-mib`: `auto` or a non-negative integer.
pub fn parse_expert_cache_mib(s: &str) -> Result<ExpertCacheMib, String> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(ExpertCacheMib::Auto);
    }
    t.parse::<u64>()
        .map(ExpertCacheMib::Mib)
        .map_err(|_| format!("--expert-cache-mib expects 'auto' or a MiB count, got {s:?}"))
}

/// Default `--expert-profile-save-secs` (periodic expert profile save; 0 = off).
pub const DEFAULT_PROFILE_SAVE_SECS: u64 = 300;

/// Default `--request-timeout-secs` (per-request generation timeout).
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 120;

/// Context window used under `--expert-offload` when `--max-model-len` is unset.
pub const OFFLOAD_DEFAULT_MAX_MODEL_LEN: usize = 8192;

/// Prefill chunk cap (`--max-num-batched-tokens`) under `--expert-offload`.
/// The expert cache fills VRAM down to the floor, so a prefill chunk's
/// transients (MoE intermediates, SDPA K/V repeats and score tiles over the
/// whole context) must fit what is left. 2048-token chunks over a 4K context
/// OOMed Qwen3-30B-A3B on a 6 GB RTX 3060; 512 did not, at the same prompt
/// tok/s, because offloaded prefill is bound by the CPU expert misses (14-09).
pub const OFFLOAD_MAX_BATCHED_TOKENS: usize = 512;

/// `max_num_batched_tokens` clamped to [`OFFLOAD_MAX_BATCHED_TOKENS`], with a
/// log line when it changed. Pure.
pub fn offload_batched_tokens(max_num_batched_tokens: usize) -> (usize, Option<String>) {
    if max_num_batched_tokens > OFFLOAD_MAX_BATCHED_TOKENS {
        (
            OFFLOAD_MAX_BATCHED_TOKENS,
            Some(format!(
                "--max-num-batched-tokens {max_num_batched_tokens} clamped to {OFFLOAD_MAX_BATCHED_TOKENS} under --expert-offload (prefill chunk transients must fit the VRAM the expert cache leaves)"
            )),
        )
    } else {
        (max_num_batched_tokens.max(1), None)
    }
}

/// The [`OffloadConfig`](crabinfer_core::serving::expert_offload::OffloadConfig)
/// for `config`, or `None` when `--expert-offload` is off.
pub fn offload_config(config: &ServerConfig) -> Option<crabinfer_core::serving::expert_offload::OffloadConfig> {
    config.expert_offload.then(|| crabinfer_core::serving::expert_offload::OffloadConfig {
        n_cpu_moe: config.n_cpu_moe,
        cache_slots_per_layer: config.expert_cache_slots,
        max_batch: config.offload_max_batch.max(1),
        cpu_threads: config.expert_cpu_threads,
        pin_gib: config.expert_pin_gib,
        dump_routing: config.dump_routing.clone(),
        staging_tokens: config.max_num_batched_tokens.max(1),
        adapt: config.expert_adapt,
        prefetch: config.expert_prefetch,
        max_chunk_bytes: pin_chunk_bytes_from_env(std::env::var("CRABINFER_EXPERT_PIN_CHUNK_MIB").ok().as_deref()),
        ..Default::default()
    })
}

/// Server default expert-arena pin chunk (128 MiB; the core arena default is 1 GiB).
///
/// On the 14-09 host (Linux 7.0, NVIDIA 580) every `cuMemHostRegister` migrated
/// the chunk's pages before the long-term pin, isolating the whole chunk at
/// once (`nr_isolated_anon` = chunk size). With 1 GiB chunks that tripped the
/// kernel's too-many-isolated reclaim throttle: one chunk took 488 s, another
/// did not finish in 9 min. 128 MiB chunks pinned 15.19 GiB in 12 s.
pub const OFFLOAD_PIN_CHUNK_BYTES: usize = 128 << 20;

/// `CRABINFER_EXPERT_PIN_CHUNK_MIB`: expert arena pin chunk size (MiB, >= 2),
/// else [`OFFLOAD_PIN_CHUNK_BYTES`]. Pure.
pub fn pin_chunk_bytes_from_env(v: Option<&str>) -> usize {
    match v.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(mib) if mib >= 2 => mib << 20,
        Some(_) | None => {
            if let Some(bad) = v {
                tracing::warn!("CRABINFER_EXPERT_PIN_CHUNK_MIB={bad:?} is not a MiB count >= 2; ignored");
            }
            OFFLOAD_PIN_CHUNK_BYTES
        }
    }
}

/// `on|off` (also `true|false`, `1|0`) for `--expert-adapt` / `--expert-prefetch`.
pub fn parse_on_off(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        other => Err(format!("expected on|off, got {other:?}")),
    }
}

/// Effective serving limits under expert offload.
#[derive(Debug, Clone, PartialEq)]
pub struct OffloadLimits {
    pub workers: usize,
    pub max_num_seqs: usize,
    pub max_model_len: usize,
    /// One startup WARN per adjustment.
    pub warnings: Vec<String>,
}

/// Offload runs single-worker (one arena, one CPU pool) with at most `cap`
/// concurrent sequences. An unset `max_model_len` becomes
/// [`OFFLOAD_DEFAULT_MAX_MODEL_LEN`] (capped at the model's `native` context) so
/// the KV cache does not take the expert cache's VRAM. Pure.
pub fn apply_offload_limits(
    workers: usize,
    max_num_seqs: usize,
    cap: usize,
    max_model_len: Option<usize>,
    native: usize,
) -> OffloadLimits {
    let cap = cap.max(1);
    let mut warnings = Vec::new();
    if workers > 1 {
        warnings.push(format!(
            "--workers {workers} forced to 1 under --expert-offload (one host arena and one CPU expert pool)"
        ));
    }
    let eff_seqs = if max_num_seqs > cap {
        warnings.push(format!(
            "--max-num-seqs {max_num_seqs} clamped to --offload-max-batch {cap} under --expert-offload (expert cache hit rates collapse at larger batches)"
        ));
        cap
    } else {
        max_num_seqs.max(1)
    };
    let eff_len = match max_model_len {
        Some(n) => n,
        None => {
            let n = OFFLOAD_DEFAULT_MAX_MODEL_LEN.min(native.max(1));
            warnings.push(format!(
                "--max-model-len unset under --expert-offload; defaulting to {n} so KV does not take the expert cache's VRAM"
            ));
            n
        }
    };
    OffloadLimits { workers: 1, max_num_seqs: eff_seqs, max_model_len: eff_len, warnings }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pin_chunk_bytes_env() {
        let def = super::OFFLOAD_PIN_CHUNK_BYTES;
        assert_eq!(super::pin_chunk_bytes_from_env(None), def);
        assert_eq!(super::pin_chunk_bytes_from_env(Some("128")), 128 << 20);
        assert_eq!(super::pin_chunk_bytes_from_env(Some("1")), def);
        assert_eq!(super::pin_chunk_bytes_from_env(Some("x")), def);
    }

    #[test]
    fn offload_batched_tokens_clamps_to_cap() {
        assert_eq!(super::offload_batched_tokens(2048).0, super::OFFLOAD_MAX_BATCHED_TOKENS);
        assert!(super::offload_batched_tokens(2048).1.is_some());
        assert_eq!(super::offload_batched_tokens(256), (256, None));
        assert_eq!(super::offload_batched_tokens(512), (512, None));
    }

    use super::*;

    #[test]
    fn test_full_toml_deserialization() {
        let toml_str = r#"
model = "/models/llama-7b.gguf"
host = "0.0.0.0"
port = 9090
context_length = 8192
cpu = true
advertise = true
serving = true
draft_model = "/models/draft.gguf"
num_draft_tokens = 8
enforce_eager = true
gpu_memory_utilization = 0.75
max_num_seqs = 128
max_num_batched_tokens = 4096
disable_prefix_cache = true
quantization = "int8"
kv_cache_dtype = "fp16"
max_model_len = 16384
chat_template = "llama3"
swap_space = 2.0
"#;
        let cfg: CrabInferConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.model.as_deref(), Some("/models/llama-7b.gguf"));
        assert_eq!(cfg.host.as_deref(), Some("0.0.0.0"));
        assert_eq!(cfg.port, Some(9090));
        assert_eq!(cfg.context_length, Some(8192));
        assert_eq!(cfg.cpu, Some(true));
        assert_eq!(cfg.advertise, Some(true));
        assert_eq!(cfg.serving, Some(true));
        assert_eq!(cfg.draft_model.as_deref(), Some("/models/draft.gguf"));
        assert_eq!(cfg.num_draft_tokens, Some(8));
        assert_eq!(cfg.enforce_eager, Some(true));
        assert_eq!(cfg.gpu_memory_utilization, Some(0.75));
        assert_eq!(cfg.max_num_seqs, Some(128));
        assert_eq!(cfg.max_num_batched_tokens, Some(4096));
        assert_eq!(cfg.disable_prefix_cache, Some(true));
        assert_eq!(cfg.quantization.as_deref(), Some("int8"));
        assert_eq!(cfg.kv_cache_dtype.as_deref(), Some("fp16"));
        assert_eq!(cfg.max_model_len, Some(16384));
        assert_eq!(cfg.chat_template.as_deref(), Some("llama3"));
        assert_eq!(cfg.swap_space, Some(2.0));
    }

    #[test]
    fn test_partial_toml_uses_defaults() {
        let toml_str = r#"
model = "/models/tiny.gguf"
port = 3000
"#;
        let cfg: CrabInferConfig = toml::from_str(toml_str).unwrap();
        let sc = cfg.to_server_config();

        assert_eq!(sc.model_path, "/models/tiny.gguf");
        assert_eq!(sc.port, 3000);
        // Defaults for missing fields
        assert_eq!(sc.host, "127.0.0.1");
        assert_eq!(sc.context_length, 4096);
        assert!(!sc.cpu);
        assert!(!sc.advertise);
        assert!(!sc.serving);
        assert_eq!(sc.num_draft_tokens, 4);
        assert!(!sc.enforce_eager);
        assert!((sc.gpu_memory_utilization - 0.90).abs() < 0.001);
        assert_eq!(sc.max_num_seqs, 64);
        assert_eq!(sc.max_num_batched_tokens, 2048);
        assert!(!sc.disable_prefix_cache);
        assert_eq!(sc.quantization, "none");
        assert_eq!(sc.kv_cache_dtype, "auto");
        assert!(sc.max_model_len.is_none());
        assert!(sc.chat_template.is_none());
        assert!((sc.swap_space - 0.0).abs() < 0.001);
    }

    #[test]
    fn test_merge_cli_overrides() {
        // Start with a TOML config
        let toml_str = r#"
model = "/models/llama.gguf"
host = "0.0.0.0"
port = 9090
quantization = "int8"
"#;
        let mut cfg: CrabInferConfig = toml::from_str(toml_str).unwrap();

        // CLI overrides only port and quantization
        let overrides = CliOverrides {
            port: Some(7070),
            quantization: Some("none".to_string()),
            ..Default::default()
        };
        cfg.merge_cli_overrides(&overrides);

        // port and quantization overridden by CLI
        assert_eq!(cfg.port, Some(7070));
        assert_eq!(cfg.quantization.as_deref(), Some("none"));
        // model and host kept from TOML
        assert_eq!(cfg.model.as_deref(), Some("/models/llama.gguf"));
        assert_eq!(cfg.host.as_deref(), Some("0.0.0.0"));
    }

    #[test]
    fn test_load_config_missing_explicit_path_errors() {
        let result = load_config(Some(Path::new("/nonexistent/crabinfer.toml")));
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_toml_produces_defaults() {
        let cfg: CrabInferConfig = toml::from_str("").unwrap();
        let sc = cfg.to_server_config();

        assert_eq!(sc.model_path, "");
        assert_eq!(sc.host, "127.0.0.1");
        assert_eq!(sc.port, 8080);
        assert_eq!(sc.context_length, 4096);
        assert!(!sc.cpu);
        assert!(!sc.serving);
        assert_eq!(sc.quantization, "none");
        assert_eq!(sc.kv_cache_dtype, "auto");
    }

    #[test]
    fn test_block_size_default() {
        let cfg = CrabInferConfig::default();
        let sc = cfg.to_server_config();
        assert_eq!(sc.block_size, 16);
    }

    #[test]
    fn test_block_size_from_toml() {
        let toml_str = r#"
model = "/models/test.gguf"
block_size = 32
"#;
        let cfg: CrabInferConfig = toml::from_str(toml_str).unwrap();
        let sc = cfg.to_server_config();
        assert_eq!(sc.block_size, 32);
    }

    #[test]
    fn test_block_size_cli_override() {
        let cfg = CrabInferConfig::default();
        let mut sc = cfg.to_server_config();
        assert_eq!(sc.block_size, 16);

        let overrides = CliOverrides {
            block_size: Some(8),
            ..Default::default()
        };
        apply_cli_overrides(&mut sc, &overrides);
        assert_eq!(sc.block_size, 8);
    }

    #[test]
    fn test_block_size_validation_helper() {
        // Test the validation logic that cmd_serve uses
        fn is_valid_block_size(bs: usize) -> bool {
            bs.is_power_of_two() && bs >= 8 && bs <= 64
        }

        assert!(is_valid_block_size(8));
        assert!(is_valid_block_size(16));
        assert!(is_valid_block_size(32));
        assert!(is_valid_block_size(64));
        assert!(!is_valid_block_size(4));   // too small
        assert!(!is_valid_block_size(128)); // too large
        assert!(!is_valid_block_size(12));  // not power of 2
        assert!(!is_valid_block_size(0));   // zero
        assert!(!is_valid_block_size(3));   // not power of 2
    }

    #[test]
    fn test_routing_policy_toml() {
        let toml_str = r#"
model = "/models/test.gguf"
routing_policy = "cache-aware"
"#;
        let cfg: CrabInferConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.routing_policy.as_deref(), Some("cache-aware"));
        let sc = cfg.to_server_config();
        assert_eq!(sc.routing_policy.as_deref(), Some("cache-aware"));
    }

    #[test]
    fn test_routing_policy_cli_override() {
        let cfg = CrabInferConfig::default();
        let mut sc = cfg.to_server_config();
        assert!(sc.routing_policy.is_none());

        let overrides = CliOverrides {
            routing_policy: Some("cache-aware".to_string()),
            ..Default::default()
        };
        apply_cli_overrides(&mut sc, &overrides);
        assert_eq!(sc.routing_policy.as_deref(), Some("cache-aware"));
    }

    #[test]
    fn test_routing_policy_default_none() {
        let cfg = CrabInferConfig::default();
        let sc = cfg.to_server_config();
        assert!(sc.routing_policy.is_none());
    }

    #[test]
    fn test_routing_policy_env_override() {
        let env_var = "CRABINFER_ROUTING_POLICY";
        // Use a unique marker value to avoid collision with other parallel tests
        let marker = "cache-aware-env-test-marker-07-01";
        std::env::set_var(env_var, marker);

        let cfg = CrabInferConfig::default();
        let mut sc = cfg.to_server_config();
        apply_env_overrides(&mut sc);

        assert_eq!(sc.routing_policy.as_deref(), Some(marker));

        std::env::remove_var(env_var);
    }

    #[test]
    fn test_apply_cli_overrides_on_server_config() {
        let cfg = CrabInferConfig::default();
        let mut sc = cfg.to_server_config();

        let overrides = CliOverrides {
            host: Some("0.0.0.0".to_string()),
            port: Some(3000),
            model: Some("/models/test.gguf".to_string()),
            ..Default::default()
        };
        apply_cli_overrides(&mut sc, &overrides);

        assert_eq!(sc.host, "0.0.0.0");
        assert_eq!(sc.port, 3000);
        assert_eq!(sc.model_path, "/models/test.gguf");
        // Unchanged defaults
        assert_eq!(sc.context_length, 4096);
        assert!(!sc.cpu);
    }

    #[test]
    fn test_normalize_agent_headers_env_and_default() {
        let mut c = ServerConfig::default();
        assert!(c.normalize_agent_headers);
        std::env::set_var("CRABINFER_NORMALIZE_AGENT_HEADERS", "0");
        apply_env_overrides(&mut c);
        std::env::remove_var("CRABINFER_NORMALIZE_AGENT_HEADERS");
        assert!(!c.normalize_agent_headers);
        assert!(CrabInferConfig::default().to_server_config().normalize_agent_headers);
    }

    /// `request_timeout_secs`: default 120, TOML < env < CLI, 0 = no timeout.
    #[test]
    fn test_request_timeout_secs_toml_env_cli_and_default() {
        assert_eq!(ServerConfig::default().request_timeout_secs, 120);
        assert_eq!(CrabInferConfig::default().to_server_config().request_timeout_secs, 120);

        let cfg: CrabInferConfig = toml::from_str("request_timeout_secs = 300").unwrap();
        let mut sc = cfg.to_server_config();
        assert_eq!(sc.request_timeout_secs, 300);

        std::env::set_var("CRABINFER_REQUEST_TIMEOUT_SECS", "0");
        apply_env_overrides(&mut sc);
        std::env::remove_var("CRABINFER_REQUEST_TIMEOUT_SECS");
        assert_eq!(sc.request_timeout_secs, 0, "env overrides TOML; 0 = no timeout");

        apply_cli_overrides(&mut sc, &CliOverrides { request_timeout_secs: Some(15), ..Default::default() });
        assert_eq!(sc.request_timeout_secs, 15, "CLI overrides env");

        let mut merged = CrabInferConfig { request_timeout_secs: Some(1), ..Default::default() };
        merged.merge_cli_overrides(&CliOverrides { request_timeout_secs: Some(9), ..Default::default() });
        assert_eq!(merged.to_server_config().request_timeout_secs, 9);
    }

    #[test]
    fn test_spec_toml_cli_env_and_default() {
        use crabinfer_core::serving::draft::{DraftKind, SpecMode};
        // toml
        let mut cfg: CrabInferConfig = toml::from_str("spec = \"ngram\"\n").unwrap();
        assert_eq!(cfg.spec.as_deref(), Some("ngram"));
        assert_eq!(
            cfg.to_server_config().resolve_spec_mode().unwrap(),
            SpecMode::Fixed(DraftKind::Ngram)
        );
        // CLI overrides toml
        let overrides = CliOverrides { spec: Some("auto".to_string()), ..Default::default() };
        cfg.merge_cli_overrides(&overrides);
        let mut sc = cfg.to_server_config();
        assert_eq!(sc.resolve_spec_mode().unwrap(), SpecMode::Auto);
        sc.spec = None;
        apply_cli_overrides(&mut sc, &overrides);
        assert_eq!(sc.spec.as_deref(), Some("auto"));

        // env
        let mut sc = ServerConfig::default();
        std::env::set_var("CRABINFER_SPEC", "mtp");
        apply_env_overrides(&mut sc);
        std::env::remove_var("CRABINFER_SPEC");
        assert_eq!(sc.resolve_spec_mode().unwrap(), SpecMode::Fixed(DraftKind::Mtp));

        // default rule: auto, with or without a draft model (auto includes
        // the model arm when a draft is loaded); off only when asked
        let mut sc = ServerConfig::default();
        assert_eq!(sc.resolve_spec_mode().unwrap(), SpecMode::Auto);
        sc.draft_model_path = Some("/models/draft".to_string());
        assert_eq!(sc.resolve_spec_mode().unwrap(), SpecMode::Auto);
        sc.spec = Some("off".to_string());
        assert_eq!(sc.resolve_spec_mode().unwrap(), SpecMode::Off);
        sc.spec = None;

        // invalid value lists the options
        sc.spec = Some("bogus".to_string());
        let err = sc.resolve_spec_mode().unwrap_err();
        for opt in ["off", "auto", "ngram", "mtp", "model"] {
            assert!(err.contains(opt), "{err}");
        }
    }

    #[test]
    fn test_loader_memory_flags() {
        let sc = CrabInferConfig::default().to_server_config();
        assert!(!sc.weights_via_host && !sc.embeddings_on_host && !sc.half_lm_head, "default off");
        let toml_cfg: CrabInferConfig =
            toml::from_str("weights_via_host = true\nembeddings_on_host = true\nhalf_lm_head = true\n").unwrap();
        let sc = toml_cfg.to_server_config();
        assert!(sc.weights_via_host && sc.embeddings_on_host && sc.half_lm_head);
        let mut sc = CrabInferConfig::default().to_server_config();
        apply_cli_overrides(
            &mut sc,
            &CliOverrides {
                weights_via_host: Some(true),
                embeddings_on_host: Some(true),
                half_lm_head: Some(true),
                ..Default::default()
            },
        );
        assert!(sc.weights_via_host && sc.embeddings_on_host && sc.half_lm_head);
    }

    #[test]
    fn test_default_spec_is_auto_and_spec_dwell() {
        use crabinfer_core::serving::draft::SpecMode;
        assert_eq!(ServerConfig::default().resolve_spec_mode().unwrap(), SpecMode::Auto);
        assert_eq!(CrabInferConfig::default().to_server_config().resolve_spec_mode().unwrap(), SpecMode::Auto);
        assert_eq!(ServerConfig::default().spec_dwell, 8);
        let cfg: CrabInferConfig = toml::from_str("spec_dwell = 2\n").unwrap();
        assert_eq!(cfg.to_server_config().spec_dwell, 2);
        let mut sc = ServerConfig::default();
        std::env::set_var("CRABINFER_SPEC_DWELL", "3");
        apply_env_overrides(&mut sc);
        std::env::remove_var("CRABINFER_SPEC_DWELL");
        assert_eq!(sc.spec_dwell, 3);
    }

    #[test]
    fn test_mtp_depth_toml_cli_env() {
        assert_eq!(ServerConfig::default().mtp_depth, 1);
        let mut cfg: CrabInferConfig = toml::from_str("mtp_depth = 2\n").unwrap();
        assert_eq!(cfg.to_server_config().mtp_depth, 2);
        let overrides = CliOverrides { mtp_depth: Some(3), ..Default::default() };
        cfg.merge_cli_overrides(&overrides);
        assert_eq!(cfg.to_server_config().mtp_depth, 3);
        let mut sc = ServerConfig::default();
        apply_cli_overrides(&mut sc, &CliOverrides { mtp_depth: Some(0), ..Default::default() });
        assert_eq!(sc.mtp_depth, 1, "depth is at least 1");
        std::env::set_var("CRABINFER_MTP_DEPTH", "2");
        apply_env_overrides(&mut sc);
        std::env::remove_var("CRABINFER_MTP_DEPTH");
        assert_eq!(sc.mtp_depth, 2);
    }

    #[test]
    fn test_kv_flag_resolution() {
        assert_eq!(resolve_kv_flags(None, None).unwrap(), None);
        assert_eq!(resolve_kv_flags(Some("int8"), None).unwrap().as_deref(), Some("int8"));
        assert_eq!(resolve_kv_flags(None, Some("k8v4")).unwrap().as_deref(), Some("k8v4"));
        // Same mode under two spellings is fine.
        assert_eq!(resolve_kv_flags(Some("int8"), Some("i8")).unwrap().as_deref(), Some("int8"));
        let err = resolve_kv_flags(Some("int8"), Some("fp16")).unwrap_err();
        assert!(err.contains("--kv and --kv-cache-dtype disagree"), "{err}");
        assert!(resolve_kv_flags(Some("bogus"), None).is_err());
        assert!(resolve_kv_flags(None, Some("bogus")).is_err());
    }

    #[test]
    fn test_kv_toml_alias_and_memory_bytes() {
        let cfg: CrabInferConfig =
            toml::from_str("kv = \"int8\"\nkv_cache_memory_bytes = 1048576\n").unwrap();
        assert_eq!(cfg.kv_cache_dtype.as_deref(), Some("int8"));
        let sc = cfg.to_server_config();
        assert_eq!(sc.kv_cache_dtype, "int8");
        assert_eq!(sc.kv_cache_memory_bytes, Some(1_048_576));
        let cfg: CrabInferConfig = toml::from_str("kv_cache_dtype = \"k8v4\"\n").unwrap();
        assert_eq!(cfg.to_server_config().kv_cache_dtype, "k8v4");
        assert_eq!(CrabInferConfig::default().to_server_config().kv_cache_memory_bytes, None);
        assert_eq!(ServerConfig::default().kv_cache_memory_bytes, None);
    }

    #[test]
    fn test_kv_cli_overrides_and_env() {
        let mut cfg = CrabInferConfig::default();
        let overrides = CliOverrides {
            kv_cache_dtype: resolve_kv_flags(Some("k8v4"), None).unwrap(),
            kv_cache_memory_bytes: Some(4096),
            ..Default::default()
        };
        cfg.merge_cli_overrides(&overrides);
        assert_eq!(cfg.kv_cache_dtype.as_deref(), Some("k8v4"));
        assert_eq!(cfg.kv_cache_memory_bytes, Some(4096));
        let mut sc = ServerConfig::default();
        apply_cli_overrides(&mut sc, &overrides);
        assert_eq!(sc.kv_cache_dtype, "k8v4");
        assert_eq!(sc.kv_cache_memory_bytes, Some(4096));

        let mut sc = ServerConfig::default();
        std::env::set_var("CRABINFER_KV", "int8");
        std::env::set_var("CRABINFER_KV_CACHE_MEMORY_BYTES", "8192");
        apply_env_overrides(&mut sc);
        std::env::remove_var("CRABINFER_KV");
        std::env::remove_var("CRABINFER_KV_CACHE_MEMORY_BYTES");
        assert_eq!(sc.kv_cache_dtype, "int8");
        assert_eq!(sc.kv_cache_memory_bytes, Some(8192));
    }

    /// host KV tier keys (16-05): TOML < env < CLI, the same precedence as the other keys.
    #[test]
    fn host_kv_config_toml_env() {
        let cfg: CrabInferConfig = toml::from_str(
            "host_kv_cache_mib = \"auto\"\nhost_ram_floor_mib = 2048\nhost_ram_limit_mib = 16384\n\
             host_kv_min_restore_blocks = 3\npin_prefix_max_tokens = 1024\nauto_pin_prefix = false\n",
        )
        .unwrap();
        let mut sc = cfg.to_server_config();
        assert_eq!(sc.host_kv_cache_mib.as_deref(), Some("auto"));
        assert_eq!(sc.host_ram_floor_mib, 2048);
        assert_eq!(sc.host_ram_limit_mib, Some(16384));
        assert_eq!(sc.host_kv_min_restore_blocks, 3);
        assert_eq!(sc.pin_prefix_max_tokens, 1024);
        assert!(!sc.auto_pin_prefix);
        // An integer TOML value works too; garbage is a parse error.
        let n: CrabInferConfig = toml::from_str("host_kv_cache_mib = 512").unwrap();
        assert_eq!(n.host_kv_cache_mib.as_deref(), Some("512"));
        assert!(toml::from_str::<CrabInferConfig>("host_kv_cache_mib = \"lots\"").is_err());

        std::env::set_var("CRABINFER_HOST_KV_CACHE_MIB", "256");
        std::env::set_var("CRABINFER_HOST_RAM_FLOOR_MIB", "1024");
        std::env::set_var("CRABINFER_HOST_RAM_LIMIT_MIB", "8192");
        apply_env_overrides(&mut sc);
        std::env::remove_var("CRABINFER_HOST_KV_CACHE_MIB");
        std::env::remove_var("CRABINFER_HOST_RAM_FLOOR_MIB");
        std::env::remove_var("CRABINFER_HOST_RAM_LIMIT_MIB");
        assert_eq!(sc.host_kv_cache_mib.as_deref(), Some("256"), "env overrides TOML");
        assert_eq!(sc.host_ram_floor_mib, 1024);
        assert_eq!(sc.host_ram_limit_mib, Some(8192));

        let mut o = CliOverrides::default();
        HostKvArgs {
            host_kv_cache_mib: Some("0".into()),
            host_ram_floor_mib: Some(512),
            host_ram_limit_mib: None,
            pin_prefix_max_tokens: Some(64),
            no_auto_pin_prefix: true,
        }
        .apply(&mut o);
        apply_cli_overrides(&mut sc, &o);
        assert_eq!(sc.host_kv_cache_mib.as_deref(), Some("0"), "CLI overrides env");
        assert_eq!(sc.host_ram_floor_mib, 512);
        assert_eq!(sc.host_ram_limit_mib, Some(8192), "unset CLI flag keeps env");
        assert_eq!(sc.pin_prefix_max_tokens, 64);
        assert!(!sc.auto_pin_prefix);

        let mut merged = CrabInferConfig { host_ram_floor_mib: Some(1), ..Default::default() };
        merged.merge_cli_overrides(&CliOverrides { host_ram_floor_mib: Some(9), ..Default::default() });
        assert_eq!(merged.to_server_config().host_ram_floor_mib, 9);
        // Defaults.
        let d = CrabInferConfig::default().to_server_config();
        assert_eq!(d.host_ram_floor_mib, 4096);
        assert!(d.host_kv_cache_mib.is_none() && d.auto_pin_prefix);
    }

    #[test]
    fn offload_flags_parse() {
        // Defaults: offload off, max_batch 4, no OffloadConfig.
        let sc = CrabInferConfig::default().to_server_config();
        assert!(!sc.expert_offload);
        assert_eq!(sc.offload_max_batch, 4);
        assert_eq!(sc.n_cpu_moe, 0);
        assert!(sc.expert_cache_slots.is_none() && sc.expert_pin_gib.is_none() && sc.expert_cpu_threads.is_none());
        assert!(offload_config(&sc).is_none());
        let d = ServerConfig::default();
        assert!(!d.expert_offload);
        assert_eq!(d.offload_max_batch, 4);

        // CLI flags land in ServerConfig and the OffloadConfig.
        let overrides = CliOverrides {
            expert_offload: Some(true),
            n_cpu_moe: Some(2),
            expert_cache_slots: Some(6),
            offload_max_batch: Some(2),
            expert_pin_gib: Some(0.0),
            expert_cpu_threads: Some(3),
            ..Default::default()
        };
        let mut sc = ServerConfig::default();
        apply_cli_overrides(&mut sc, &overrides);
        assert!(sc.expert_offload);
        assert_eq!(sc.n_cpu_moe, 2);
        assert_eq!(sc.expert_cache_slots, Some(6));
        assert_eq!(sc.offload_max_batch, 2);
        assert_eq!(sc.expert_pin_gib, Some(0.0));
        assert_eq!(sc.expert_cpu_threads, Some(3));
        let oc = offload_config(&sc).expect("offload on");
        assert_eq!(oc.n_cpu_moe, 2);
        assert_eq!(oc.cache_slots_per_layer, Some(6));
        assert_eq!(oc.max_batch, 2);
        assert_eq!(oc.cpu_threads, Some(3));
        assert_eq!(oc.pin_gib, Some(0.0));
        assert_eq!(oc.pin_cap_bytes(), Some(0));
        assert!(oc.host_ram.is_none());
        let def = crabinfer_core::serving::expert_offload::OffloadConfig::default();
        assert_eq!(oc.max_chunk_bytes, OFFLOAD_PIN_CHUNK_BYTES);

        // A TOML key behaves like its flag, and merge! lets the CLI win.
        let mut cfg: CrabInferConfig = toml::from_str(
            "expert_offload = true\nn_cpu_moe = 2\nexpert_cache_slots = 6\noffload_max_batch = 2\nexpert_pin_gib = 0.0\nexpert_cpu_threads = 3\n",
        )
        .unwrap();
        let from_toml = cfg.to_server_config();
        let a = offload_config(&from_toml).unwrap();
        assert_eq!(
            (a.n_cpu_moe, a.cache_slots_per_layer, a.max_batch, a.cpu_threads, a.pin_gib),
            (oc.n_cpu_moe, oc.cache_slots_per_layer, oc.max_batch, oc.cpu_threads, oc.pin_gib)
        );
        cfg.merge_cli_overrides(&CliOverrides { n_cpu_moe: Some(1), expert_cache_slots: Some(8), ..Default::default() });
        let merged = cfg.to_server_config();
        assert_eq!((merged.n_cpu_moe, merged.expert_cache_slots, merged.offload_max_batch), (1, Some(8), 2));
    }

    /// 14-08: --expert-adapt / --expert-prefetch parse on|off, default false
    /// everywhere, and reach the OffloadConfig.
    #[test]
    fn offload_adapt_prefetch_flags() {
        assert_eq!(parse_on_off("on"), Ok(true));
        assert_eq!(parse_on_off("OFF"), Ok(false));
        assert_eq!(parse_on_off("true"), Ok(true));
        assert!(parse_on_off("maybe").is_err());
        let sc = CrabInferConfig::default().to_server_config();
        assert!(!sc.expert_adapt && !sc.expert_prefetch, "both default off");
        let d = ServerConfig::default();
        assert!(!d.expert_adapt && !d.expert_prefetch);
        let mut on = ServerConfig { expert_offload: true, ..ServerConfig::default() };
        let oc = offload_config(&on).unwrap();
        assert!(!oc.adapt && !oc.prefetch);
        apply_cli_overrides(&mut on, &CliOverrides { expert_adapt: Some(true), expert_prefetch: Some(true), ..Default::default() });
        let oc = offload_config(&on).unwrap();
        assert!(oc.adapt && oc.prefetch);
        let t: CrabInferConfig = toml::from_str("expert_adapt = true
").unwrap();
        let sc = t.to_server_config();
        assert!(sc.expert_adapt && !sc.expert_prefetch);
    }

    #[test]
    fn offload_cache_mib_parse() {
        assert_eq!(parse_expert_cache_mib("auto").unwrap(), ExpertCacheMib::Auto);
        assert_eq!(parse_expert_cache_mib("AUTO").unwrap(), ExpertCacheMib::Auto);
        assert_eq!(parse_expert_cache_mib("100").unwrap(), ExpertCacheMib::Mib(100));
        assert!(parse_expert_cache_mib("-1").is_err() && parse_expert_cache_mib("lots").is_err());
        let sc = CrabInferConfig::default().to_server_config();
        assert_eq!((sc.expert_cache_mib, sc.vram_reserve_mib), (ExpertCacheMib::Auto, 0));
        let t: CrabInferConfig = toml::from_str("expert_cache_mib = 64\nvram_reserve_mib = 128\n").unwrap();
        assert_eq!(t.to_server_config().expert_cache_mib, ExpertCacheMib::Mib(64));
        assert_eq!(t.to_server_config().vram_reserve_mib, 128);
        let t: CrabInferConfig = toml::from_str("expert_cache_mib = \"auto\"\n").unwrap();
        assert_eq!(t.expert_cache_mib, Some(ExpertCacheMib::Auto));
        let mut sc = CrabInferConfig::default().to_server_config();
        apply_cli_overrides(
            &mut sc,
            &CliOverrides { expert_cache_mib: Some(ExpertCacheMib::Mib(1)), vram_reserve_mib: Some(7), ..Default::default() },
        );
        assert_eq!((sc.expert_cache_mib, sc.vram_reserve_mib), (ExpertCacheMib::Mib(1), 7));
        assert_eq!((sc.expert_profile.as_ref(), sc.expert_profile_save_secs), (None, 300));
        apply_cli_overrides(
            &mut sc,
            &CliOverrides {
                expert_profile: Some("/tmp/p.json".into()),
                expert_profile_save_secs: Some(0),
                ..Default::default()
            },
        );
        assert_eq!(sc.expert_profile.as_deref(), Some(std::path::Path::new("/tmp/p.json")));
        assert_eq!(sc.expert_profile_save_secs, 0);
    }

    #[test]
    fn offload_clamp_pure() {
        let l = apply_offload_limits(2, 64, 4, Some(4096), 32768);
        assert_eq!((l.workers, l.max_num_seqs, l.max_model_len), (1, 4, 4096));
        assert_eq!(l.warnings.len(), 2, "{:?}", l.warnings);
        assert!(l.warnings[0].contains("--workers 2"), "{:?}", l.warnings);
        assert!(l.warnings[1].contains("--max-num-seqs 64") && l.warnings[1].contains("4"), "{:?}", l.warnings);
        let l = apply_offload_limits(1, 3, 4, Some(4096), 32768);
        assert_eq!((l.workers, l.max_num_seqs, l.max_model_len), (1, 3, 4096));
        assert!(l.warnings.is_empty(), "{:?}", l.warnings);
        // cap 0 is treated as 1.
        assert_eq!(apply_offload_limits(1, 8, 0, Some(64), 128).max_num_seqs, 1);
    }

    #[test]
    fn offload_max_model_len_default() {
        let l = apply_offload_limits(1, 4, 4, None, 40960);
        assert_eq!(l.max_model_len, 8192);
        assert_eq!(l.warnings.len(), 1);
        assert_eq!(
            l.warnings[0],
            "--max-model-len unset under --expert-offload; defaulting to 8192 so KV does not take the expert cache's VRAM"
        );
        // Explicit value is kept with no warning.
        let l = apply_offload_limits(1, 4, 4, Some(16384), 40960);
        assert_eq!(l.max_model_len, 16384);
        assert!(l.warnings.is_empty());
        // A model with a shorter native context is not pushed past its RoPE tables.
        let l = apply_offload_limits(1, 4, 4, None, 1024);
        assert_eq!(l.max_model_len, 1024);
        assert_eq!(l.warnings.len(), 1);
    }
}
