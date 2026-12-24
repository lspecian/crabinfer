mod cmd_assistant;
mod cmd_auth;
mod cmd_bench;
mod cmd_chat;
mod cmd_connect; // [17-08 connect]
mod cmd_info;
mod cmd_inproc;
mod cmd_mcp;
mod cmd_models;
mod cmd_run;
mod cmd_serve;
mod cmd_plan;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "crabinfer", about = "Local LLM inference on Apple Silicon")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show device capabilities and recommended models
    Info,
    // [17-07 plan]
    /// What fits on this machine: weight quant x KV x context x expert offload rows (metadata only)
    Plan(cmd_plan::PlanArgs),


    /// One-shot inference
    Run {
        /// Path to GGUF model file
        #[arg(long)]
        model: String,

        /// Input prompt
        #[arg(long)]
        prompt: String,

        /// Maximum tokens to generate
        #[arg(long, default_value = "128")]
        max_tokens: u32,

        /// Sampling temperature
        #[arg(long, default_value = "0.7")]
        temperature: f32,

        /// Top-p sampling
        #[arg(long, default_value = "0.9")]
        top_p: f32,

        /// Context window size
        #[arg(long, default_value = "4096")]
        context_length: u32,

        /// Force CPU-only (skip Metal)
        #[arg(long)]
        cpu: bool,

        /// Stream tokens as they are generated
        #[arg(long)]
        stream: bool,

        /// Qwen4 models: apply the chat template to --prompt (one user message)
        /// instead of completing it as raw text
        #[arg(long)]
        chat: bool,

        /// Qwen4 models: reasoning effort, one of xhigh, high, low, off
        /// (none = off, medium = high). Default high. Ignored for other models.
        #[arg(long, value_name = "EFFORT")]
        reasoning_effort: Option<String>,

        /// Qwen4 models: do not print the reasoning (thinking) text
        #[arg(long)]
        hide_reasoning: bool,

        /// Attach an image (png, jpeg, webp) to the prompt; repeatable.
        /// Implies --chat. Needs a vision model (Qwen4 with its mmproj).
        #[arg(long = "image", value_name = "PATH")]
        images: Vec<std::path::PathBuf>,

        // 23-13: --mmproj, --max-image-pixels
        #[command(flatten)]
        vision: crabinfer_server::config::VisionArgs,
    },

    /// Interactive chat REPL
    Chat {
        /// Path to GGUF model file
        #[arg(long)]
        model: String,

        /// Maximum tokens per response
        #[arg(long, default_value = "512")]
        max_tokens: u32,

        /// Sampling temperature
        #[arg(long, default_value = "0.7")]
        temperature: f32,

        /// Context window size
        #[arg(long, default_value = "4096")]
        context_length: u32,

        /// Force CPU-only (skip Metal)
        #[arg(long)]
        cpu: bool,

        /// Qwen4 models: reasoning effort, one of xhigh, high, low, off
        /// (none = off, medium = high). Default high. Ignored for other models.
        #[arg(long, value_name = "EFFORT")]
        reasoning_effort: Option<String>,

        /// Qwen4 models: do not print the reasoning (thinking) text
        #[arg(long)]
        hide_reasoning: bool,

        // 23-13: --mmproj, --max-image-pixels (images: /image PATH in the REPL)
        #[command(flatten)]
        vision: crabinfer_server::config::VisionArgs,
    },

    /// Run CPU vs Metal benchmarks
    Bench {
        /// Path to GGUF model file
        #[arg(long)]
        model: String,

        /// Benchmark prompt
        #[arg(long, default_value = "Explain the theory of relativity in simple terms.")]
        prompt: String,

        /// Maximum tokens to generate
        #[arg(long, default_value = "128")]
        max_tokens: u32,

        /// Sampling temperature
        #[arg(long, default_value = "0.7")]
        temperature: f32,

        /// Context window size
        #[arg(long, default_value = "4096")]
        context_length: u32,
    },

    /// Manage API keys for cloud providers
    Auth {
        #[command(subcommand)]
        action: AuthAction,
    },

    /// Manage model catalog and downloads
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },

    /// Interactive AI assistant with tool calling
    Assistant {
        /// Cloud provider: openai, anthropic, google, ollama, vllm
        #[arg(long, default_value = "openai")]
        provider: String,

        /// Model to use (e.g., gpt-4o, claude-sonnet-4-20250514)
        #[arg(long, default_value = "gpt-4o")]
        model: String,

        /// Maximum tokens per response
        #[arg(long, default_value = "2048")]
        max_tokens: u32,

        /// Sampling temperature
        #[arg(long, default_value = "0.7")]
        temperature: f32,

        /// Data directory for state persistence
        #[arg(long)]
        data_dir: Option<String>,

        /// Knowledge files to index for RAG
        #[arg(long)]
        knowledge: Vec<String>,
    },

    /// Manage MCP (Model Context Protocol) servers
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },

    /// Start OpenAI/Anthropic-compatible API server
    Serve {
        /// Path to a crabinfer.toml configuration file
        #[arg(long)]
        config: Option<String>,

        /// Path to GGUF model file or HuggingFace safetensors directory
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

        /// Weight quantization method: none, int8 (W8A16), gptq, awq, fp8 (E4M3)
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

        /// Serving dtype: auto, f16, bf16, f32 (auto = F16 on Metal, BF16 on
        /// Ampere+ CUDA, F32 on CPU)
        #[arg(long)]
        dtype: Option<String>,

        /// Expert offload: keep the routed experts of a MoE model in host RAM and
        /// cache some in VRAM; misses run on the CPU. Requires --serving and a
        /// symmetric GPTQ MoE checkpoint (safetensors). Runs single-worker:
        /// --workers is forced to 1 and --max-num-seqs is capped at --offload-max-batch.
        /// Not supported on Metal (unified memory)
        #[arg(long)]
        expert_offload: bool,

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

        /// Number of GPUs for tensor parallelism (default: 1 = no TP)
        #[arg(long)]
        tensor_parallel_size: Option<usize>,

        /// Number of pipeline parallel stages (default: 1 = disabled)
        #[arg(long)]
        pipeline_parallel_stages: Option<usize>,
        // [17-10 lifecycle]
        // --lazy, --idle-unload, --load-timeout, --no-auto-load (17-10)
        #[command(flatten)]
        lifecycle: crabinfer_server::engine_slot::LifecycleArgs,

        // host KV tier (16-05)
        #[command(flatten)]
        host_kv: crabinfer_server::config::HostKvArgs,
        // [17-07 autofit]
        // --auto-fit, --auto-fit-target-ctx (17-07)
        #[command(flatten)]
        autofit: crabinfer_server::autofit::AutofitArgs,
        // 23-13: --mmproj, --max-image-pixels
        #[command(flatten)]
        vision: crabinfer_server::config::VisionArgs,

    },
    // [17-08 connect]
    /// Point Claude Code, OpenCode or Codex CLI at the local server (prints by default; --write applies)
    Connect(cmd_connect::ConnectArgs),

}

#[derive(Subcommand)]
enum AuthAction {
    /// Store an API key for a provider (openai, anthropic, google)
    Set {
        /// Provider name
        provider: String,
    },
    /// List configured providers
    List,
    /// Remove a stored API key
    Remove {
        /// Provider name
        provider: String,
    },
    /// Validate a stored API key
    Test {
        /// Provider name
        provider: String,
    },
}

#[derive(Subcommand)]
enum ModelsAction {
    /// List available models from the catalog
    List {
        /// Only show models compatible with this device
        #[arg(long)]
        compatible: bool,

        /// Filter by category: general, code, reasoning
        #[arg(long)]
        category: Option<String>,
    },
    /// Show recommended models for this device
    Recommend,
    /// Download a model from HuggingFace
    Pull {
        /// Model ID from the catalog
        id: String,
    },
    /// List downloaded models
    Downloaded,
    /// Remove a downloaded model
    Remove {
        /// Model ID to remove
        id: String,
    },
    /// Show storage information
    Storage,
}

#[derive(Subcommand)]
enum McpAction {
    /// List configured MCP servers
    List,
    /// Add an MCP server
    Add {
        /// Unique server name
        #[arg(long)]
        name: String,
        /// Transport: stdio or http
        #[arg(long)]
        transport: String,
        /// For stdio: command to run. For http: URL
        #[arg(long)]
        command: String,
        /// Command-line arguments (stdio only)
        #[arg(long)]
        args: Vec<String>,
        /// Description
        #[arg(long, default_value = "")]
        description: String,
    },
    /// Remove an MCP server
    Remove {
        /// Server name to remove
        name: String,
    },
    /// Enable a disabled server
    Enable {
        /// Server name
        name: String,
    },
    /// Disable a server
    Disable {
        /// Server name
        name: String,
    },
    /// Test connection to an MCP server
    Test {
        /// Server name
        name: String,
    },
    /// Run CrabInfer as an MCP server (stdio)
    Serve,
}

fn main() {
    // Logs go to stderr so `run` / `chat` keep stdout for the model's text.
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_target(false)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Info => cmd_info::run(),
        // [17-07 plan]
        Commands::Plan(a) => std::process::exit(cmd_plan::run(&a)),

        Commands::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            top_p,
            context_length,
            cpu,
            stream,
            chat,
            reasoning_effort,
            hide_reasoning,
            images,
            vision,
        } => cmd_run::run(
            &model,
            &prompt,
            max_tokens,
            temperature,
            top_p,
            context_length,
            cpu,
            stream,
            chat,
            reasoning_effort.as_deref(),
            hide_reasoning,
            &images,
            &vision,
        ),
        Commands::Chat {
            model,
            max_tokens,
            temperature,
            context_length,
            cpu,
            reasoning_effort,
            hide_reasoning,
            vision,
        } => cmd_chat::run(&model, max_tokens, temperature, context_length, cpu, reasoning_effort.as_deref(), hide_reasoning, &vision),
        Commands::Bench {
            model,
            prompt,
            max_tokens,
            temperature,
            context_length,
        } => cmd_bench::run(&model, &prompt, max_tokens, temperature, context_length),
        Commands::Auth { action } => match action {
            AuthAction::Set { provider } => cmd_auth::set(&provider),
            AuthAction::List => cmd_auth::list(),
            AuthAction::Remove { provider } => cmd_auth::remove(&provider),
            AuthAction::Test { provider } => cmd_auth::test(&provider),
        },
        Commands::Models { action } => match action {
            ModelsAction::List { compatible, category } => {
                cmd_models::list(compatible, category.as_deref())
            }
            ModelsAction::Recommend => cmd_models::recommend(),
            ModelsAction::Pull { id } => cmd_models::pull(&id),
            ModelsAction::Downloaded => cmd_models::downloaded(),
            ModelsAction::Remove { id } => cmd_models::remove(&id),
            ModelsAction::Storage => cmd_models::storage(),
        },
        Commands::Assistant {
            provider,
            model,
            max_tokens,
            temperature,
            data_dir,
            knowledge,
        } => cmd_assistant::run(
            &provider,
            &model,
            max_tokens,
            temperature,
            data_dir.as_deref(),
            &knowledge,
        ),
        Commands::Mcp { action } => match action {
            McpAction::List => cmd_mcp::list(),
            McpAction::Add {
                name,
                transport,
                command,
                args,
                description,
            } => cmd_mcp::add(&name, &transport, &command, &args, &description),
            McpAction::Remove { name } => cmd_mcp::remove(&name),
            McpAction::Enable { name } => cmd_mcp::toggle(&name, true),
            McpAction::Disable { name } => cmd_mcp::toggle(&name, false),
            McpAction::Test { name } => cmd_mcp::test_server(&name),
            McpAction::Serve => cmd_mcp::serve(),
        },
        Commands::Serve {
            config,
            model,
            port,
            host,
            context_length,
            cpu,
            advertise,
            serving,
            draft_model,
            num_draft_tokens,
            spec,
            mtp_depth,
            enforce_eager,
            weights_via_host,
            embeddings_on_host,
            half_lm_head,
            gpu_memory_utilization,
            max_num_seqs,
            max_num_batched_tokens,
            disable_prefix_cache,
            quantization,
            kv_cache_dtype,
            kv,
            kv_cache_memory_bytes,
            dtype,
            expert_offload,
            max_model_len,
            chat_template,
            swap_space,
            workers,
            enable_lora,
            max_loras,
            lora_modules,
            block_size,
            tensor_parallel_size,
            pipeline_parallel_stages,
            // [17-10 lifecycle]
            lifecycle,

            host_kv,
            // [17-07 autofit]
            autofit,
            vision,
        } => cmd_serve::run(
            config.as_deref(),
            model.as_deref(),
            host.as_deref(),
            port,
            context_length,
            cpu,
            advertise,
            serving,
            draft_model,
            num_draft_tokens,
            spec,
            mtp_depth,
            enforce_eager,
            weights_via_host,
            embeddings_on_host,
            half_lm_head,
            gpu_memory_utilization,
            max_num_seqs,
            max_num_batched_tokens,
            disable_prefix_cache,
            quantization.as_deref(),
            kv_cache_dtype.as_deref(),
            kv.as_deref(),
            kv_cache_memory_bytes,
            dtype,
            expert_offload,
            max_model_len,
            chat_template,
            swap_space,
            workers,
            enable_lora,
            max_loras,
            lora_modules,
            block_size,
            tensor_parallel_size,
            pipeline_parallel_stages,
            // [17-10 lifecycle]
            lifecycle,

            host_kv,
            // [17-07 autofit]
            autofit,
            vision,
        ),
        // [17-08 connect]
        Commands::Connect(args) => std::process::exit(cmd_connect::run(args)),

    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 20-03: `crabinfer serve` takes --dtype and --expert-offload and maps them
    // into the server config (cmd_serve.rs used to hard-code dtype: None).
    #[test]
    fn serve_parses_dtype_and_expert_offload() {
        let cli = Cli::try_parse_from([
            "crabinfer", "serve", "--model", "m.gguf", "--serving", "--dtype", "f16",
            "--expert-offload",
        ])
        .expect("serve flags parse");
        let Commands::Serve { dtype, expert_offload, .. } = cli.command else {
            panic!("expected the serve subcommand");
        };
        assert_eq!(dtype.as_deref(), Some("f16"));
        assert!(expert_offload);

        let overrides = cmd_serve::dtype_offload_overrides(dtype, expert_offload);
        assert_eq!(overrides.dtype.as_deref(), Some("f16"));
        assert_eq!(overrides.expert_offload, Some(true));
        let mut cfg = crabinfer_server::config::CrabInferConfig::default().to_server_config();
        crabinfer_server::config::apply_cli_overrides(&mut cfg, &overrides);
        assert_eq!(cfg.dtype, "f16");
        assert!(cfg.expert_offload);
    }

    #[test]
    fn serve_defaults_leave_dtype_and_offload_unset() {
        let cli = Cli::try_parse_from(["crabinfer", "serve", "--model", "m.gguf"]).unwrap();
        let Commands::Serve { dtype, expert_offload, .. } = cli.command else {
            panic!("expected the serve subcommand");
        };
        let overrides = cmd_serve::dtype_offload_overrides(dtype, expert_offload);
        assert_eq!(overrides.dtype, None);
        assert_eq!(overrides.expert_offload, None);
    }
}
