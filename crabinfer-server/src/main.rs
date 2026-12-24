use clap::Parser;
use crabinfer_server::config::{self, CliOverrides};
use std::path::Path;

#[derive(Parser)]
#[command(name = "crabinfer-server", about = "CrabInfer OpenAI/Anthropic-compatible API server")]
struct Cli {
    /// Path to a crabinfer.toml configuration file
    #[arg(long)]
    config: Option<String>,

    /// Path to a GGUF model file or HuggingFace safetensors directory
    #[arg(long)]
    model: Option<String>,

    /// Port to listen on
    #[arg(long)]
    port: Option<u16>,

    /// Host to bind to
    #[arg(long)]
    host: Option<String>,

    /// Context length (max tokens the model can see)
    #[arg(long)]
    context_length: Option<u32>,

    /// Disable Metal GPU acceleration (CPU only)
    #[arg(long)]
    cpu: bool,

    /// Advertise via Bonjour/mDNS for LAN discovery (macOS only)
    #[arg(long)]
    advertise: bool,

    /// Use the PagedAttention serving engine with continuous batching
    #[arg(long)]
    serving: bool,

    /// Path to a draft model (GGUF file or HF safetensors directory) for speculative decoding (requires --serving)
    #[arg(long)]
    draft_model: Option<String>,

    /// Number of draft tokens per speculative step
    #[arg(long)]
    num_draft_tokens: Option<u32>,

    /// Speculation mode: auto|off|ngram|mtp|model (default: auto, which
    /// picks n-gram, MTP, the --draft-model or none per request from
    /// measured acceptance and cost). ngram/mtp speculate greedy requests only;
    /// the model source also speculates sampled requests with
    /// temperature-only scaling (top_p/top_k/penalties are ignored on that
    /// path, as in v1.0)
    #[arg(long)]
    spec: Option<String>,

    /// MTP draft tokens per step for models with MTP layers (default 1;
    /// clamped to 1..=3*num_mtp_layers; depth > 1 is experimental)
    #[arg(long)]
    mtp_depth: Option<usize>,

    /// Disable CUDA graphs and use eager execution (for debugging)
    #[arg(long)]
    enforce_eager: bool,

    /// Safetensors: stage weights on the host and upload them per tensor while
    /// layers are built, so peak VRAM during load is about the final weight size
    #[arg(long)]
    weights_via_host: bool,

    /// Safetensors: keep the embedding table in host RAM (token lookup on the
    /// CPU, rows uploaded per step). Saves vocab*hidden*4 bytes of VRAM; disables
    /// CUDA graphs
    #[arg(long)]
    embeddings_on_host: bool,

    /// Safetensors: keep an untied F16/BF16 lm_head in half precision instead of
    /// FP32 (saves vocab*hidden*2 bytes; half logits tie more often)
    #[arg(long)]
    half_lm_head: bool,

    /// Fraction of GPU memory to use for KV cache (0.0-1.0)
    #[arg(long)]
    gpu_memory_utilization: Option<f64>,

    /// Maximum concurrent sequences
    #[arg(long)]
    max_num_seqs: Option<usize>,

    /// Maximum tokens per scheduling step
    #[arg(long)]
    max_num_batched_tokens: Option<usize>,

    /// Disable prefix caching
    #[arg(long)]
    disable_prefix_cache: bool,

    /// Weight quantization method: none, int8 (W8A16), gptq, awq
    #[arg(long)]
    quantization: Option<String>,

    /// KV cache data type: auto, fp16, bf16, int8, k8v4 (same values as --kv)
    #[arg(long)]
    kv_cache_dtype: Option<String>,

    /// KV cache mode: auto, fp16, bf16, int8, k8v4. int8 ~1.9x and k8v4 ~2.4x the KV blocks of fp16 (k8v4 is experimental; int8 is the validated quantized mode). fp8 is not supported on this target.
    #[arg(long, value_name = "MODE")]
    kv: Option<String>,

    /// Pin the KV cache byte budget (overrides the VRAM/RAM-derived budget)
    #[arg(long, value_name = "N")]
    kv_cache_memory_bytes: Option<u64>,

    /// Model weight dtype: auto, f32, f16, bf16 (default: auto)
    #[arg(long, help = "Model weight dtype: auto, f32, f16, bf16 (default: auto)")]
    dtype: Option<String>,

    /// Maximum model context length (overrides model default)
    #[arg(long)]
    max_model_len: Option<usize>,

    /// Chat template override: architecture name (chatml, llama3, phi3, gemma) or template file path
    #[arg(long)]
    chat_template: Option<String>,

    /// GiB of host RAM for the KV prefix tier (alias of --host-kv-cache-mib)
    #[arg(long)]
    swap_space: Option<f64>,

    /// Number of inference workers (default: 1)
    #[arg(long)]
    workers: Option<usize>,

    /// Enable LoRA adapter serving (requires --serving)
    #[arg(long)]
    enable_lora: bool,

    /// Maximum number of LoRA adapters to keep in GPU memory simultaneously (default: 4)
    #[arg(long)]
    max_loras: Option<usize>,

    /// Pre-register LoRA adapter modules: name1=path1,name2=path2
    #[arg(long)]
    lora_modules: Option<String>,

    /// Tokens per KV cache block (must be power of 2 between 8 and 64, default 16)
    #[arg(long)]
    block_size: Option<usize>,

    /// Request routing policy: round-robin (default) or cache-aware (route by KV-cache prefix match)
    #[arg(long)]
    routing_policy: Option<String>,

    /// Number of GPUs for tensor parallelism (default: 1 = no TP)
    #[arg(long)]
    tensor_parallel_size: Option<usize>,

    /// Number of pipeline parallel stages (default: 1 = disabled)
    #[arg(long)]
    pipeline_parallel_stages: Option<usize>,

    /// Disable stripping of volatile agent billing header lines from system prompts
    #[arg(long)]
    no_normalize_agent_headers: bool,

    /// Per-request generation timeout in seconds (default 120; 0 = no
    /// timeout). A request still generating at the deadline is cancelled in
    /// the engine and answered with HTTP 504 (streams end with an error event)
    #[arg(long, value_name = "SECS")]
    request_timeout_secs: Option<u64>,

    /// Expert offload: keep the routed experts of a MoE model in host RAM and
    /// cache some in VRAM; misses run on the CPU. Requires --serving and a
    /// symmetric GPTQ MoE checkpoint (safetensors). Runs single-worker:
    /// --workers is forced to 1 and --max-num-seqs is capped at --offload-max-batch
    #[arg(long)]
    expert_offload: bool,

    /// Expert offload: the first N MoE layers get no VRAM expert slots (all CPU)
    #[arg(long, value_name = "N")]
    n_cpu_moe: Option<usize>,

    /// Expert offload: VRAM expert slots per cached MoE layer (capped at the
    /// expert count; unset = 0, every expert on the CPU)
    #[arg(long, value_name = "N")]
    expert_cache_slots: Option<usize>,

    /// Expert offload: max concurrent sequences (default 4; --max-num-seqs above it is clamped)
    #[arg(long, value_name = "N")]
    offload_max_batch: Option<usize>,

    /// Expert offload: cap on pinned (page-locked) arena GiB; 0 keeps the arena pageable
    #[arg(long, value_name = "GIB")]
    expert_pin_gib: Option<f64>,

    /// Expert offload: CPU expert pool threads (default: physical cores minus one)
    #[arg(long, value_name = "N")]
    expert_cpu_threads: Option<usize>,

    /// Expert offload: write the router's top-k ids per (step, MoE layer) as JSONL to PATH (policy replay)
    #[arg(long, value_name = "PATH")]
    dump_routing: Option<std::path::PathBuf>,

    /// Expert offload: VRAM expert cache budget, `auto` (default: sized last
    /// from free VRAM after weights, KV, activations and the ring, keeping a
    /// 256 MiB floor) or a MiB cap. --expert-cache-slots overrides it
    #[arg(long, value_name = "auto|N", value_parser = config::parse_expert_cache_mib)]
    expert_cache_mib: Option<config::ExpertCacheMib>,

    /// Expert offload: extra free VRAM (MiB) kept on top of the 256 MiB floor (default 0)
    #[arg(long, value_name = "N")]
    vram_reserve_mib: Option<u64>,

    /// Expert offload: expert usage profile file (default
    /// ~/.cache/crabinfer/expert-profiles/<model fingerprint>.json). Loaded at
    /// startup when its fingerprint matches; orders the cache fill
    #[arg(long, value_name = "PATH")]
    expert_profile: Option<std::path::PathBuf>,

    /// Expert offload: save the expert profile every N seconds (default 300; 0 = only on shutdown)
    #[arg(long, value_name = "N")]
    expert_profile_save_secs: Option<u64>,

    /// Expert offload: adaptive expert swaps between steps from short-horizon
    /// routing counts (default off)
    #[arg(long, value_name = "on|off", value_parser = config::parse_on_off)]
    expert_adapt: Option<bool>,

    /// Expert offload: predict the next MoE layer's experts and prefetch them
    /// into the transient ring during the current layer (default off)
    #[arg(long, value_name = "on|off", value_parser = config::parse_on_off)]
    expert_prefetch: Option<bool>,
    // [17-10 lifecycle]
    // --lazy, --idle-unload, --load-timeout, --no-auto-load (17-10)
    #[command(flatten)]
    lifecycle: crabinfer_server::engine_slot::LifecycleArgs,


    // host KV tier (16-05): --host-kv-cache-mib, --host-ram-floor-mib,
    // --host-ram-limit-mib, --pin-prefix-max-tokens, --no-auto-pin-prefix
    #[command(flatten)]
    host_kv: config::HostKvArgs,
    // [17-07 autofit]
    // --auto-fit, --auto-fit-target-ctx (17-07)
    #[command(flatten)]
    autofit: crabinfer_server::autofit::AutofitArgs,
    // 23-13: --mmproj, --max-image-pixels
    #[command(flatten)]
    vision: config::VisionArgs,

}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    // 1. Load TOML config (explicit path or ./crabinfer.toml)
    let toml_cfg = match config::load_config(cli.config.as_deref().map(Path::new)) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("Config error: {e}");
            std::process::exit(1);
        }
    };

    // 2. Convert TOML to ServerConfig (fills defaults for None fields)
    let mut server_config = toml_cfg.to_server_config();

    // 3. Apply env var overrides (env > TOML)
    config::apply_env_overrides(&mut server_config);

    // 4. Apply CLI overrides (CLI > env > TOML)
    // Boolean flags: only override if the user actually passed them (true).
    // clap sets them to false by default, so we treat false as "not passed".
    let kv_cache_dtype = match config::resolve_kv_flags(cli.kv.as_deref(), cli.kv_cache_dtype.as_deref()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    let overrides = CliOverrides {
        model: cli.model,
        host: cli.host,
        port: cli.port,
        context_length: cli.context_length,
        cpu: if cli.cpu { Some(true) } else { None },
        advertise: if cli.advertise { Some(true) } else { None },
        serving: if cli.serving { Some(true) } else { None },
        draft_model: cli.draft_model,
        num_draft_tokens: cli.num_draft_tokens,
        spec: cli.spec,
        mtp_depth: cli.mtp_depth,
        enforce_eager: if cli.enforce_eager { Some(true) } else { None },
        weights_via_host: if cli.weights_via_host { Some(true) } else { None },
        embeddings_on_host: if cli.embeddings_on_host { Some(true) } else { None },
        half_lm_head: if cli.half_lm_head { Some(true) } else { None },
        gpu_memory_utilization: cli.gpu_memory_utilization,
        max_num_seqs: cli.max_num_seqs,
        max_num_batched_tokens: cli.max_num_batched_tokens,
        disable_prefix_cache: if cli.disable_prefix_cache { Some(true) } else { None },
        quantization: cli.quantization,
        kv_cache_dtype,
        kv_cache_memory_bytes: cli.kv_cache_memory_bytes,
        dtype: cli.dtype,
        max_model_len: cli.max_model_len,
        chat_template: cli.chat_template,
        swap_space: cli.swap_space,
        workers: cli.workers,
        enable_lora: if cli.enable_lora { Some(true) } else { None },
        max_loras: cli.max_loras,
        lora_modules: cli.lora_modules,
        block_size: cli.block_size,
        routing_policy: cli.routing_policy,
        tensor_parallel_size: cli.tensor_parallel_size,
        pipeline_parallel_stages: cli.pipeline_parallel_stages,
        normalize_agent_headers: if cli.no_normalize_agent_headers { Some(false) } else { None },
        request_timeout_secs: cli.request_timeout_secs,
        expert_offload: if cli.expert_offload { Some(true) } else { None },
        n_cpu_moe: cli.n_cpu_moe,
        expert_cache_slots: cli.expert_cache_slots,
        offload_max_batch: cli.offload_max_batch,
        expert_pin_gib: cli.expert_pin_gib,
        expert_cpu_threads: cli.expert_cpu_threads,
        dump_routing: cli.dump_routing.clone(),
        expert_cache_mib: cli.expert_cache_mib,
        vram_reserve_mib: cli.vram_reserve_mib,
        expert_profile: cli.expert_profile.clone(),
        expert_profile_save_secs: cli.expert_profile_save_secs,
        expert_adapt: cli.expert_adapt,
        expert_prefetch: cli.expert_prefetch,
        // [17-10 lifecycle]
        lazy: cli.lifecycle.lazy_override(),
        idle_unload_secs: cli.lifecycle.idle_unload,
        load_timeout_secs: cli.lifecycle.load_timeout,
        auto_load: cli.lifecycle.auto_load_override(),

        ..Default::default()
    };
    let mut overrides = overrides;
    cli.host_kv.apply(&mut overrides);
    // [17-07 autofit]
    cli.autofit.apply(&mut overrides);
    cli.vision.apply(&mut overrides);

    config::apply_cli_overrides(&mut server_config, &overrides);

    // host KV tier (16-05): fail fast on conflicting --swap-space / --host-kv-cache-mib.
    if let Err(e) = crabinfer_server::validate_host_kv_flags(&server_config) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }

    // Validate: model path is required (from TOML, env, or CLI)
    if server_config.model_path.is_empty() {
        eprintln!("Error: --model is required (or set 'model' in crabinfer.toml)");
        std::process::exit(1);
    }

    // 23-08: a hybrid recurrent GGUF (qwen4exp) implies --serving; refused
    // flags fail here, before any weight load.
    if let Err(e) = crabinfer_server::resolve_hybrid_serving(&mut server_config) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }

    // global() is the process default; per-AppState accounting uses
    // AppState.host_ram. Set it from the flags here (never in build_state).
    crabinfer_server::apply_host_ram_flags_to_global(&server_config);
    if let Err(e) = crabinfer_server::run_server(server_config).await {
        eprintln!("Server error: {}", e);
        std::process::exit(1);
    }
}
