//! `crabinfer plan` (17-07, OPS-05): what fits on this machine?
//!
//! Reads model metadata only (config.json and safetensors headers, or the GGUF
//! header) and the hardware (nvidia-smi + the host-RAM accountant; never the
//! CUDA driver), then prints `planner::plan` rows (weight quant x KV x context
//! x expert offload) and the `planner::choose` pick the server's `--auto-fit`
//! would apply. Never loads weights, never creates a CUDA context.

use crabinfer_core::serving::planner::{
    self, choose_for, default_target_ctx, format_table, kv_flag, plan, row_summary, smallest_need, HardwareInfo, ModelMeta,
    OffloadChoice, Phase14OffloadBudget, PlanDevice, PlanRequest, PlanRow,
};
use crabinfer_core::serving::quantization::KVCacheDType;
use std::path::PathBuf;

const MIB: u64 = 1 << 20;

#[derive(clap::Args, Debug, Clone)]
pub struct PlanArgs {
    /// Model(s): a safetensors directory, a GGUF file, or a HuggingFace repo id
    /// already in the local cache (~/.cache/crabinfer; metadata only, nothing is downloaded)
    #[arg(required = true, value_name = "MODEL")]
    pub models: Vec<String>,

    /// Context lengths to evaluate (repeatable; default 4096..131072, clipped to the model)
    #[arg(long = "context", value_name = "N")]
    pub contexts: Vec<usize>,

    /// KV cache modes to evaluate (comma list of auto,int8,k8v4; default all). k8v4 rows are
    /// experimental and only recommended when --kv names experimental modes alone
    #[arg(long, value_name = "LIST", value_delimiter = ',')]
    pub kv: Vec<String>,

    /// Concurrent sequences (server --max-num-seqs; default 64)
    #[arg(long, value_name = "N")]
    pub max_num_seqs: Option<usize>,

    /// Inference workers (default 1)
    #[arg(long, value_name = "N")]
    pub workers: Option<usize>,

    /// Extra VRAM to keep free (MiB)
    #[arg(long, value_name = "N")]
    pub reserve_mib: Option<u64>,

    /// Plan for this much VRAM (MiB, all free) instead of the detected GPU
    #[arg(long, value_name = "N")]
    pub vram_mib: Option<u64>,

    /// Plan for this much host RAM (MiB, all available) instead of the detected RAM
    #[arg(long, value_name = "N")]
    pub ram_mib: Option<u64>,

    /// Target context for the recommendation (default min(max_position, 32768))
    #[arg(long, value_name = "N")]
    pub target_ctx: Option<usize>,

    /// Print JSON (one object per model; an array when several models are given)
    #[arg(long)]
    pub json: bool,
}

/// Local path of a model argument. Hub ids resolve to the local cache only.
fn resolve(model: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(model);
    if p.exists() {
        return Ok(p);
    }
    if crabinfer_core::serving::hub_download::is_hf_repo_id(model) {
        let cache = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .ok_or("no cache directory")?
            .join("crabinfer")
            .join(format!("models--{}", model.replace('/', "--")))
            .join("snapshots");
        if let Ok(rd) = std::fs::read_dir(&cache) {
            let mut snaps: Vec<PathBuf> =
                rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|d| d.join("config.json").exists()).collect();
            snaps.sort();
            if let Some(s) = snaps.pop() {
                return Ok(s);
            }
        }
        return Err(format!(
            "{model} is not in the local cache ({}); `crabinfer plan` reads metadata only and does not download \
             weights: pass a local path, or start the server once with --model {model}",
            cache.display()
        ));
    }
    Err(format!("{model}: no such file or directory"))
}

fn hardware(a: &PlanArgs) -> HardwareInfo {
    match (a.vram_mib, a.ram_mib) {
        (Some(v), Some(r)) => HardwareInfo::fixed(v, r),
        (v, r) => {
            let mut hw = HardwareInfo::detect();
            if let Some(v) = v {
                hw.vram_total = v * MIB;
                hw.vram_free = v * MIB;
                if v > 0 && hw.device == PlanDevice::Cpu {
                    hw.device = PlanDevice::Cuda { name: "fixed".into(), sm: (8, 6) };
                }
            }
            if let Some(r) = r {
                hw.ram.mem_total = r * MIB;
                hw.ram.mem_available = r * MIB;
                hw.ram.cgroup_max = None;
                hw.ram_reserved_elsewhere = 0;
            }
            hw
        }
    }
}

fn request(a: &PlanArgs) -> Result<PlanRequest, String> {
    let mut req = PlanRequest::default();
    if !a.contexts.is_empty() {
        req.contexts = a.contexts.clone();
    }
    if !a.kv.is_empty() {
        req.kv_modes = a
            .kv
            .iter()
            .map(|k| k.trim().parse::<KVCacheDType>().map_err(|e| format!("--kv {k}: {e}")))
            .collect::<Result<_, _>>()?;
    }
    if let Some(n) = a.max_num_seqs {
        req.max_num_seqs = n;
    }
    if let Some(n) = a.workers {
        req.workers = n;
    }
    if let Some(n) = a.reserve_mib {
        req.reserve_mib = n;
    }
    Ok(req)
}

fn row_json(r: &PlanRow) -> serde_json::Value {
    let offload = match &r.offload {
        OffloadChoice::None => serde_json::json!("none"),
        OffloadChoice::Experts { n_cpu_moe, cache_slots } => {
            serde_json::json!({"n_cpu_moe": n_cpu_moe, "cache_slots": cache_slots})
        }
    };
    serde_json::json!({
        "weights": r.weight_quant.label(),
        "kv": kv_flag(r.kv),
        "max_model_len": r.max_model_len,
        "offload": offload,
        "vram_need": r.vram_need,
        "vram_reserved": r.vram_reserved,
        "kv_experimental": !planner::kv_validated(r.kv),
        "ram_need": r.ram_need,
        "fits": r.fits,
        "headroom_vram": r.headroom_vram,
        "headroom_ram": r.headroom_ram,
        "notes": r.notes,
    })
}

fn hardware_json(hw: &HardwareInfo) -> serde_json::Value {
    let device = match &hw.device {
        PlanDevice::Cuda { name, sm } => serde_json::json!({"cuda": name, "sm": format!("{}.{}", sm.0, sm.1)}),
        PlanDevice::Cpu => serde_json::json!("cpu"),
    };
    serde_json::json!({
        "device": device,
        "vram_total": hw.vram_total,
        "vram_free": hw.vram_free,
        "ram_total": hw.ram.mem_total,
        "ram_available": hw.ram.mem_available,
        "ram_budget": hw.ram_budget(),
        "cuda_ctx_overhead": planner::CUDA_CTX_OVERHEAD_BYTES,
    })
}

/// Returns the process exit code (0 ok, 2 bad input or unreadable metadata).
pub fn run(a: &PlanArgs) -> i32 {
    let req = match request(a) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error: {e}");
            return 2;
        }
    };
    let hw = hardware(a);
    let mut out_json = Vec::new();
    for (i, model) in a.models.iter().enumerate() {
        let meta = match resolve(model).and_then(|p| ModelMeta::read(&p)) {
            // Hub models are named by their repo id (as the server does), not the snapshot hash.
            Ok(mut m) => {
                if !std::path::Path::new(model).exists() {
                    m.id = model.clone();
                }
                m
            }
            Err(e) => {
                eprintln!("Error: cannot read model metadata for {model}: {e}");
                return 2;
            }
        };
        let rows = plan(&meta, &hw, &req, &Phase14OffloadBudget);
        let target = a.target_ctx.unwrap_or_else(|| default_target_ctx(&meta));
        // Validated KV modes only, unless --kv named experimental modes alone.
        let pick = choose_for(&rows, target, &req.kv_modes);
        if a.json {
            out_json.push(serde_json::json!({
                "model": model,
                "id": meta.id,
                "arch": format!("{:?}", meta.arch),
                "max_position": meta.max_position,
                "weight_bytes": meta.weight_bytes_total,
                "hardware": hardware_json(&hw),
                "target_ctx": target,
                "rows": rows.iter().map(row_json).collect::<Vec<_>>(),
                "recommended": pick.map(row_json),
            }));
            continue;
        }
        if i > 0 {
            println!();
        }
        print!("{}", format_table(&rows, &hw, &meta));
        match pick {
            Some(r) => {
                let mut flags = format!("--max-model-len {} --kv-cache-dtype {}", r.max_model_len, kv_flag(r.kv));
                if let OffloadChoice::Experts { n_cpu_moe, .. } = r.offload {
                    flags.push_str(&format!(" --expert-offload --n-cpu-moe {n_cpu_moe}"));
                }
                let exp = if planner::kv_validated(r.kv) { "" } else { "; experimental KV, requested with --kv" };
                println!("Recommended (auto-fit): {} (target ctx {target}; {flags}{exp})", row_summary(r));
            }
            None => {
                let smallest = smallest_need(&rows)
                    .map(|r| format!("; smallest need {}", row_summary(r)))
                    .unwrap_or_default();
                println!(
                    "Recommended (auto-fit): nothing fits at ctx <= {target} (usable VRAM {} MiB, RAM budget {} MiB{smallest})",
                    planner::usable_vram(&hw, &req) / MIB,
                    hw.ram_budget() / MIB
                );
            }
        }
    }
    if a.json {
        let v = if out_json.len() == 1 { out_json.pop().unwrap() } else { serde_json::Value::Array(out_json) };
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
    }
    0
}
