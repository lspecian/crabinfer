//! Auto-fit of the serving config to the hardware (17-07, OPS-06).
//!
//! [`apply`] runs first in `ServingLoader::load`, so it runs at load time: on
//! the eager start, on the first request after `--lazy` and on every reload
//! (a `--lazy` start stays GPU-free). With `auto_fit` it reads the model
//! metadata (`planner::ModelMeta`), the hardware (`planner::HardwareInfo`:
//! nvidia-smi and the server's host-RAM accountant, never the CUDA driver),
//! enumerates `planner::plan` rows (with Phase 14 offload rows) and copies the
//! `planner::choose` row into the config, only for the settings the user left
//! unset (`ServerConfig.autofit_user_set`, filled by config.rs from TOML, env
//! and CLI): max_model_len, kv_cache_dtype, expert offload (on, n_cpu_moe,
//! max_num_seqs capped at the offload batch) and gpu_memory_utilization.

use crate::ServerConfig;
use crabinfer_core::serving::host_ram::HostRamAccountant;
use crabinfer_core::serving::planner::{
    self, choose_for, default_target_ctx, kv_flag, plan, row_summary, smallest_need, HardwareInfo, ModelMeta, NoOffload,
    OffloadBudget, OffloadChoice, Phase14OffloadBudget, PlanDevice, PlanRequest, WeightQuant,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const MIB: u64 = 1 << 20;

/// Settings auto-fit may change. A name in `autofit_user_set` keeps the user's value.
pub const AUTOFIT_FIELDS: &[&str] = &[
    "max_model_len",
    "kv_cache_dtype",
    "expert_offload",
    "n_cpu_moe",
    "max_num_seqs",
    "gpu_memory_utilization",
];

/// Times [`apply`] probed hardware and planned (tests: a `--lazy` start must not).
pub static PLAN_RUNS: AtomicUsize = AtomicUsize::new(0);

/// What auto-fit chose for a load (reported in `/metrics`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AutofitReport {
    /// Label of the chosen plan row.
    pub chosen: String,
    pub predicted_vram_bytes: u64,
    pub predicted_ram_bytes: u64,
    /// ServerConfig fields auto-fit set (names).
    pub fields_set: Vec<String>,
    /// Fields the user set (kept as given).
    pub user_set: Vec<String>,
    pub max_model_len: usize,
}

// ─── Flags, env and the user-set mask ─────────────────────────────────────

/// `--auto-fit`, `--auto-fit-target-ctx` (flattened into both CLIs).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct AutofitArgs {
    /// Fill unset settings (context length, KV cache mode, expert offload, GPU
    /// memory utilization) from the hardware planner (`crabinfer plan`) at load time
    #[arg(long)]
    pub auto_fit: bool,

    /// Auto-fit target context (default min(model max position, 32768))
    #[arg(long, value_name = "N")]
    pub auto_fit_target_ctx: Option<usize>,
}

impl AutofitArgs {
    pub fn apply(&self, o: &mut crate::config::CliOverrides) {
        if self.auto_fit {
            o.auto_fit = Some(true);
        }
        if self.auto_fit_target_ctx.is_some() {
            o.auto_fit_target_ctx = self.auto_fit_target_ctx;
        }
    }
}

/// Add `name` to the user-set mask (deduplicated).
pub fn mark_user_set(cfg: &mut ServerConfig, name: &str) {
    if !cfg.autofit_user_set.iter().any(|n| n == name) {
        cfg.autofit_user_set.push(name.to_string());
    }
}

/// Names of `pairs` whose value was given (`true`).
pub fn user_set_from(pairs: &[(&str, bool)]) -> Vec<String> {
    pairs.iter().filter(|(_, set)| *set).map(|(n, _)| n.to_string()).collect()
}

fn env_bool(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Env: `CRABINFER_AUTO_FIT`, `CRABINFER_AUTO_FIT_TARGET_CTX`; and the
/// auto-fit fields the env set are marked user-set.
pub fn apply_autofit_env(cfg: &mut ServerConfig, get: impl Fn(&str) -> Option<String>) {
    if let Some(v) = get("CRABINFER_AUTO_FIT") {
        match env_bool(&v) {
            Some(b) => cfg.auto_fit = b,
            None => tracing::warn!("ignoring invalid CRABINFER_AUTO_FIT={v:?} (expected true/false)"),
        }
    }
    if let Some(v) = get("CRABINFER_AUTO_FIT_TARGET_CTX") {
        match v.trim().parse::<usize>() {
            Ok(n) if n > 0 => cfg.auto_fit_target_ctx = Some(n),
            _ => tracing::warn!("ignoring invalid CRABINFER_AUTO_FIT_TARGET_CTX={v:?}"),
        }
    }
    for (var, field) in [
        ("CRABINFER_MAX_MODEL_LEN", "max_model_len"),
        ("CRABINFER_KV", "kv_cache_dtype"),
        ("CRABINFER_KV_CACHE_DTYPE", "kv_cache_dtype"),
        ("CRABINFER_GPU_MEMORY_UTILIZATION", "gpu_memory_utilization"),
        ("CRABINFER_MAX_NUM_SEQS", "max_num_seqs"),
    ] {
        if get(var).is_some() {
            mark_user_set(cfg, field);
        }
    }
}

/// CLI overrides: auto-fit flags, and the auto-fit fields the CLI set are marked user-set.
pub fn apply_autofit_cli(cfg: &mut ServerConfig, o: &crate::config::CliOverrides) {
    if let Some(v) = o.auto_fit {
        cfg.auto_fit = v;
    }
    if o.auto_fit_target_ctx.is_some() {
        cfg.auto_fit_target_ctx = o.auto_fit_target_ctx;
    }
    for (field, set) in [
        ("max_model_len", o.max_model_len.is_some()),
        ("kv_cache_dtype", o.kv_cache_dtype.is_some()),
        ("expert_offload", o.expert_offload.is_some()),
        ("n_cpu_moe", o.n_cpu_moe.is_some()),
        ("max_num_seqs", o.max_num_seqs.is_some()),
        ("gpu_memory_utilization", o.gpu_memory_utilization.is_some()),
    ] {
        if set {
            mark_user_set(cfg, field);
        }
    }
}

// ─── apply ────────────────────────────────────────────────────────────────

fn mib(b: u64) -> u64 {
    b / MIB
}

/// Fit `cfg` to the hardware. Identity without `auto_fit`.
pub fn apply(
    cfg: &ServerConfig,
    host_ram: Option<&HostRamAccountant>,
) -> Result<(ServerConfig, Option<AutofitReport>), String> {
    if !cfg.auto_fit {
        return Ok((cfg.clone(), None));
    }
    PLAN_RUNS.fetch_add(1, Ordering::Relaxed);
    let meta = ModelMeta::read(std::path::Path::new(&cfg.model_path))
        .map_err(|e| format!("auto-fit: cannot read model metadata: {e}"))?;
    let hw = match &cfg.plan_hardware {
        Some(h) => h.clone(),
        None => match host_ram {
            Some(a) => HardwareInfo::detect_with_accountant(a),
            None => HardwareInfo::detect(),
        },
    };
    if hw.device == PlanDevice::Cpu {
        tracing::warn!("auto-fit: no CUDA GPU found (nvidia-smi); the config is used as given");
        return Ok((cfg.clone(), None));
    }
    let user = |f: &str| cfg.autofit_user_set.iter().any(|n| n == f);

    let mut req = PlanRequest {
        max_num_seqs: cfg.max_num_seqs,
        max_num_batched_tokens: cfg.max_num_batched_tokens,
        workers: cfg.workers.max(1),
        block_size: cfg.block_size,
        offload_max_batch: cfg.offload_max_batch,
        offload_prefetch: cfg.expert_prefetch,
        weight_quant: vec![if cfg.quantization.eq_ignore_ascii_case("int8") {
            WeightQuant::Int8Runtime
        } else {
            WeightQuant::Native
        }],
        ..PlanRequest::default()
    };
    if user("max_model_len") {
        if let Some(n) = cfg.max_model_len {
            req.contexts = vec![n];
        }
    }
    if user("kv_cache_dtype") {
        req.kv_modes = vec![cfg.kv_cache_dtype.parse().map_err(|e: String| format!("auto-fit: --kv-cache-dtype: {e}"))?];
    }
    if user("gpu_memory_utilization") {
        req.gpu_memory_utilization = cfg.gpu_memory_utilization;
    }
    let offload_off = user("expert_offload") && !cfg.expert_offload;
    let provider: &dyn OffloadBudget = if offload_off { &NoOffload } else { &Phase14OffloadBudget };
    let mut rows = plan(&meta, &hw, &req, provider);
    if user("expert_offload") && cfg.expert_offload {
        rows.retain(|r| r.offload != OffloadChoice::None);
    }
    if user("n_cpu_moe") {
        rows.retain(|r| match r.offload {
            OffloadChoice::None => true,
            OffloadChoice::Experts { n_cpu_moe, .. } => n_cpu_moe == cfg.n_cpu_moe,
        });
    }
    let mut target = cfg.auto_fit_target_ctx.unwrap_or_else(|| default_target_ctx(&meta));
    if let (true, Some(n)) = (user("max_model_len"), cfg.max_model_len) {
        target = target.max(n);
    }
    // Validated KV modes only (never k8v4 on its own); an explicit --kv k8v4
    // leaves req.kv_modes = [k8v4] and is honoured.
    let Some(row) = choose_for(&rows, target, &req.kv_modes) else {
        let smallest = smallest_need(&rows)
            .map(|r| format!("smallest need {} MiB VRAM / {} MiB RAM ({})", mib(r.vram_need), mib(r.ram_need), row_summary(r)))
            .unwrap_or_else(|| "no row could be sized".to_string());
        return Err(format!(
            "auto-fit: no configuration of {} fits at ctx <= {target}: {smallest}; available {} MiB usable VRAM \
             ({} MiB free of {} MiB at {:.2} utilization), {} MiB host RAM budget",
            meta.id,
            mib(planner::usable_vram(&hw, &req)),
            mib(hw.vram_free),
            mib(hw.vram_total),
            req.gpu_memory_utilization,
            mib(hw.ram_budget())
        ));
    };

    let mut out = cfg.clone();
    let mut set: Vec<String> = Vec::new();
    if !user("max_model_len") {
        out.max_model_len = Some(row.max_model_len);
        set.push("max_model_len".into());
    }
    if !user("kv_cache_dtype") {
        out.kv_cache_dtype = kv_flag(row.kv).to_string();
        set.push("kv_cache_dtype".into());
    }
    if let OffloadChoice::Experts { n_cpu_moe, .. } = row.offload {
        if !user("expert_offload") {
            out.expert_offload = true;
            set.push("expert_offload".into());
        }
        if !user("n_cpu_moe") {
            out.n_cpu_moe = n_cpu_moe;
            set.push("n_cpu_moe".into());
        }
        if !user("max_num_seqs") && out.max_num_seqs > cfg.offload_max_batch {
            out.max_num_seqs = cfg.offload_max_batch.max(1);
            set.push("max_num_seqs".into());
        }
    }
    if !user("gpu_memory_utilization") && hw.vram_total > 0 {
        // The server's budget subtracts all VRAM in use, so memory used by
        // other processes is added back; 5% margin, capped at 0.95.
        let elsewhere = hw.vram_total.saturating_sub(hw.vram_free);
        // Offload rows keep vram_reserved (activations + floor + margin) free on
        // top of their resident need.
        let u = ((row.vram_need + row.vram_reserved + elsewhere) as f64 / hw.vram_total as f64 + 0.05).min(0.95);
        out.gpu_memory_utilization = (u * 1000.0).ceil() / 1000.0;
        set.push("gpu_memory_utilization".into());
    }
    let report = AutofitReport {
        chosen: row_summary(row),
        predicted_vram_bytes: row.vram_need,
        predicted_ram_bytes: row.ram_need,
        fields_set: set,
        user_set: cfg.autofit_user_set.clone(),
        max_model_len: out.max_model_len.unwrap_or(row.max_model_len),
    };
    tracing::info!(
        "auto-fit: {} (target ctx {target}); set: [{}]; user-set: [{}]; gpu_memory_utilization {:.3}",
        report.chosen,
        report.fields_set.join(", "),
        report.user_set.join(", "),
        out.gpu_memory_utilization
    );
    Ok((out, Some(report)))
}

/// `/metrics` auto-fit series (17-07): `crabinfer_autofit_applied`, the
/// predicted VRAM/RAM of the chosen row, and one `crabinfer_autofit_field_set`
/// line per field auto-fit set. Read from the loaded engine (0 while unloaded).
pub fn metrics_text(state: &crate::state::AppState) -> String {
    use std::fmt::Write;
    let rep = state.slot.as_ref().and_then(|s| s.peek(|e| e.autofit.clone())).flatten();
    let mut s = String::new();
    let (applied, vram, ram) = match &rep {
        Some(r) => (1, r.predicted_vram_bytes, r.predicted_ram_bytes),
        None => (0, 0, 0),
    };
    let _ = write!(
        s,
        "# HELP crabinfer_autofit_applied 1 when the loaded engine's config came from --auto-fit.\n\
         # TYPE crabinfer_autofit_applied gauge\n\
         crabinfer_autofit_applied {applied}\n\
         # HELP crabinfer_autofit_predicted_vram_bytes Planner VRAM need of the auto-fit row.\n\
         # TYPE crabinfer_autofit_predicted_vram_bytes gauge\n\
         crabinfer_autofit_predicted_vram_bytes {vram}\n\
         # HELP crabinfer_autofit_predicted_ram_bytes Planner host RAM need of the auto-fit row.\n\
         # TYPE crabinfer_autofit_predicted_ram_bytes gauge\n\
         crabinfer_autofit_predicted_ram_bytes {ram}\n"
    );
    if let Some(r) = &rep {
        let _ = writeln!(s, "# HELP crabinfer_autofit_field_set Settings auto-fit filled in (user-set ones are absent).");
        let _ = writeln!(s, "# TYPE crabinfer_autofit_field_set gauge");
        for f in &r.fields_set {
            let _ = writeln!(s, "crabinfer_autofit_field_set{{field=\"{f}\"}} 1");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autofit_off_is_identity() {
        let cfg = crate::ServerConfig { model_path: "x".into(), workers: 3, ..Default::default() };
        let (out, rep) = apply(&cfg, None).unwrap();
        assert_eq!(out.model_path, "x");
        assert_eq!(out.workers, 3);
        assert!(rep.is_none());
    }

    #[test]
    fn autofit_marks_and_env() {
        let mut c = crate::ServerConfig::default();
        let vars = [("CRABINFER_AUTO_FIT", "1"), ("CRABINFER_MAX_MODEL_LEN", "1024"), ("CRABINFER_AUTO_FIT_TARGET_CTX", "8192")];
        apply_autofit_env(&mut c, |k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()));
        assert!(c.auto_fit);
        assert_eq!(c.auto_fit_target_ctx, Some(8192));
        assert_eq!(c.autofit_user_set, vec!["max_model_len".to_string()]);
        // Applying the env twice (run_server re-applies it) does not duplicate names.
        apply_autofit_env(&mut c, |k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()));
        assert_eq!(c.autofit_user_set.len(), 1);
        let o = crate::config::CliOverrides { kv_cache_dtype: Some("int8".into()), auto_fit: Some(false), ..Default::default() };
        apply_autofit_cli(&mut c, &o);
        assert!(!c.auto_fit);
        assert_eq!(c.autofit_user_set, vec!["max_model_len".to_string(), "kv_cache_dtype".to_string()]);
        assert_eq!(user_set_from(&[("a", true), ("b", false)]), vec!["a".to_string()]);
    }
}
