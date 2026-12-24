use crate::engine_slot::{EngineCounterSnapshot, EngineSlot, SlotPhase};
use crate::state::AppState;
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// GET /health — detailed server status.
///
/// Returns 200 with JSON including model info, KV cache usage, queue depth,
/// and uptime. Compatible with Kubernetes liveness probes.
pub async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let uptime_seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        .saturating_sub(state.created_at);

    let mut response = json!({
        "status": "ok",
        "model": state.model_id(),
        "uptime_seconds": uptime_seconds,
    });

    // Engine state (17-11): the same fields in every state.
    {
        let obj = response.as_object_mut().unwrap();
        match state.slot.as_ref() {
            Some(slot) => {
                let phase = slot.phase();
                let opts = slot.options();
                obj.insert("loaded".into(), json!(phase == SlotPhase::Ready));
                obj.insert("state".into(), json!(phase.name()));
                obj.insert("last_error".into(), json!(slot.last_error()));
                obj.insert("active_requests".into(), json!(slot.active()));
                obj.insert("lazy".into(), json!(opts.lazy));
                obj.insert("idle_unload_s".into(), json!(opts.idle_unload.map(|d| d.as_secs())));
            }
            None => {
                obj.insert("loaded".into(), json!(state.engine.is_some()));
                obj.insert("state".into(), json!(if state.engine.is_some() { "ready" } else { "unloaded" }));
                obj.insert("last_error".into(), Value::Null);
                obj.insert("active_requests".into(), json!(state.metrics.requests_running.load(Ordering::Relaxed)));
                obj.insert("lazy".into(), json!(false));
                obj.insert("idle_unload_s".into(), Value::Null);
            }
        }
    }

    // KV fields only when Ready (read through the slot, no admission)
    let kv = state.slot.as_ref().filter(|s| s.phase() == SlotPhase::Ready).and_then(|slot| {
        slot.peek(|loaded| {
            let engine = &loaded.pool;
            (engine.kv_cache_usage(), engine.kv_blocks_used(), engine.kv_blocks_total(), engine.in_flight_count())
        })
    });
    if let Some((kv_usage, kv_used, kv_total, in_flight)) = kv {
        let obj = response.as_object_mut().unwrap();
        obj.insert("kv_cache_usage".into(), json!(kv_usage));
        obj.insert("kv_cache_blocks_used".into(), json!(kv_used));
        obj.insert("kv_cache_blocks_total".into(), json!(kv_total));
        obj.insert("queue_depth".into(), json!(in_flight));
    }

    Json(response)
}

/// GET /ready — Kubernetes readiness probe.
///
/// 200 when the server can serve: the engine is Ready, or it is Unloaded and
/// a request would auto-load it. 503 otherwise (loading, draining, unloading,
/// unloaded without auto-load, shut down).
pub async fn ready(State(state): State<Arc<AppState>>) -> StatusCode {
    let can_serve = match state.slot.as_ref() {
        Some(s) => match s.phase() {
            SlotPhase::Ready => true,
            SlotPhase::Unloaded => s.options().auto_load,
            _ => false,
        },
        None => state.engine.is_some(),
    };
    if can_serve {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

/// Engine lifecycle series (17-11). Reads only slot state and the free CUDA
/// context probe (`cuDevicePrimaryCtxGetState`, never creates a context).
pub fn lifecycle_metrics_text(slot: &EngineSlot) -> String {
    use crabinfer_core::serving::lifecycle;
    use std::fmt::Write;
    let phase = slot.phase();
    let c = slot.counters();
    let mut out = String::with_capacity(2048);
    let _ = write!(
        out,
        "# HELP crabinfer_model_loaded 1 if the model is loaded and serving.\n\
         # TYPE crabinfer_model_loaded gauge\n\
         crabinfer_model_loaded {}\n\
         # HELP crabinfer_model_state Engine slot state (1 for the current state).\n\
         # TYPE crabinfer_model_state gauge\n",
        (phase == SlotPhase::Ready) as u8
    );
    for p in SlotPhase::ALL {
        let _ = writeln!(out, "crabinfer_model_state{{state=\"{}\"}} {}", p.name(), (p == phase) as u8);
    }
    let _ = write!(
        out,
        "# HELP crabinfer_model_loads_total Completed model loads.\n\
         # TYPE crabinfer_model_loads_total counter\n\
         crabinfer_model_loads_total {}\n\
         # HELP crabinfer_model_unloads_total Completed model unloads, by reason.\n\
         # TYPE crabinfer_model_unloads_total counter\n\
         crabinfer_model_unloads_total{{reason=\"api\"}} {}\n\
         crabinfer_model_unloads_total{{reason=\"idle\"}} {}\n\
         crabinfer_model_unloads_total{{reason=\"shutdown\"}} {}\n\
         # HELP crabinfer_model_load_seconds Duration of the last model load.\n\
         # TYPE crabinfer_model_load_seconds gauge\n\
         crabinfer_model_load_seconds {:.6}\n\
         # HELP crabinfer_model_teardown_seconds Duration of the last engine teardown.\n\
         # TYPE crabinfer_model_teardown_seconds gauge\n\
         crabinfer_model_teardown_seconds {:.6}\n\
         # HELP crabinfer_engines_live Engines of this server still alive (0 after an unload).\n\
         # TYPE crabinfer_engines_live gauge\n\
         crabinfer_engines_live {}\n\
         # HELP crabinfer_engines_live_process Serving engines alive in the whole process.\n\
         # TYPE crabinfer_engines_live_process gauge\n\
         crabinfer_engines_live_process {}\n",
        c.loads_total,
        c.unloads_api,
        c.unloads_idle,
        c.unloads_shutdown,
        c.last_load_secs,
        c.last_teardown_secs,
        slot.engines_live(),
        lifecycle::engines_live(),
    );
    if let Some(active) = lifecycle::cuda_primary_ctx_active(0) {
        let _ = write!(
            out,
            "# HELP crabinfer_cuda_context_active 1 if the CUDA primary context of device 0 is active.\n\
             # TYPE crabinfer_cuda_context_active gauge\n\
             crabinfer_cuda_context_active {}\n",
            active as u8
        );
    }
    let _ = write!(
        out,
        "# HELP crabinfer_release_gate VRAM release gate in force (label gate).\n\
         # TYPE crabinfer_release_gate gauge\n\
         crabinfer_release_gate{{gate=\"{}\"}} 1\n\
         # HELP crabinfer_release_gate_ok 1 if the last unload met the release gate (1 before any unload).\n\
         # TYPE crabinfer_release_gate_ok gauge\n\
         crabinfer_release_gate_ok {}\n\
         # HELP crabinfer_active_requests Requests currently holding the engine.\n\
         # TYPE crabinfer_active_requests gauge\n\
         crabinfer_active_requests {}\n",
        lifecycle::RELEASE_GATE.name(),
        c.last_gate_ok.unwrap_or(true) as u8,
        slot.active(),
    );
    out
}

/// GET /metrics — Prometheus text exposition format
/// Prometheus text for the process-wide pinned host memory gauge.
pub fn pinned_gauge_text() -> String {
    format!(
        "# HELP crabinfer_pinned_host_bytes Pinned (page-locked) host memory currently allocated by this process.\n\
         # TYPE crabinfer_pinned_host_bytes gauge\n\
         crabinfer_pinned_host_bytes {}\n",
        crabinfer_core::serving::swap::PinnedAccountant::global().bytes()
    )
}

/// GPU memory gauges: weights taken by the load (startup), the Metal
/// working-set limit (startup; 0 off Metal) and the live GPU allocation
/// (Metal `currentAllocatedSize`, read without a sync; 0 off Metal).
pub fn gpu_memory_gauge_text(weights_vram_bytes: u64, working_set_bytes: u64, allocated_bytes: u64) -> String {
    format!(
        "# HELP crabinfer_model_weights_vram_bytes GPU memory taken by the model load, before the KV pool (0 on CPU).\n\
         # TYPE crabinfer_model_weights_vram_bytes gauge\n\
         crabinfer_model_weights_vram_bytes {weights_vram_bytes}\n\
         # HELP crabinfer_gpu_working_set_bytes Metal recommendedMaxWorkingSetSize used for the KV budget (0 off Metal).\n\
         # TYPE crabinfer_gpu_working_set_bytes gauge\n\
         crabinfer_gpu_working_set_bytes {working_set_bytes}\n\
         # HELP crabinfer_gpu_allocated_bytes Live Metal GPU allocation, currentAllocatedSize (0 off Metal).\n\
         # TYPE crabinfer_gpu_allocated_bytes gauge\n\
         crabinfer_gpu_allocated_bytes {allocated_bytes}\n"
    )
}

/// KV mode and bytes-per-block gauges (from the startup KvBudgetReport).
pub fn kv_mode_gauge_text(kv_mode: &str, bytes_per_block: u64) -> String {
    format!(
        "# HELP crabinfer_kv_cache_dtype KV cache mode as resolved at startup (label dtype).\n\
         # TYPE crabinfer_kv_cache_dtype gauge\n\
         crabinfer_kv_cache_dtype{{dtype=\"{kv_mode}\"}} 1\n\
         # HELP crabinfer_kv_bytes_per_block KV cache bytes per block (data + scale planes, all layers).\n\
         # TYPE crabinfer_kv_bytes_per_block gauge\n\
         crabinfer_kv_bytes_per_block {bytes_per_block}\n"
    )
}

/// Host KV tier (HKV-05) and host RAM accountant (HKV-03) series, plus
/// `crabinfer_prompt_tokens_computed_total` (16-05).
///
/// Without a tier (`host` None) the host_kv series render as zeros so scrapes
/// stay stable. `crabinfer_host_kv_budget_bytes` comes from the tier stats
/// (it is part of them); the startup report adds
/// `crabinfer_host_ram_available_at_sizing_bytes`. The namespace info line is
/// emitted only when a tier exists.
pub fn host_kv_metrics_text(
    host: Option<&crabinfer_core::serving::host_kv::HostKvStatsSnapshot>,
    ns: Option<&crabinfer_core::serving::engine_loop::HostKvNamespaceInfo>,
    report: Option<&crate::state::HostKvReport>,
    ram: &crabinfer_core::serving::host_ram::HostRamSnapshot,
    prompt_tokens_computed: u64,
) -> String {
    use std::fmt::Write;
    let mut out = match host {
        Some(h) => h.prometheus_text(),
        None => crabinfer_core::serving::host_kv::HostKvStatsSnapshot::default().prometheus_text(),
    };
    if !out.contains("# TYPE crabinfer_host_kv_budget_bytes ") {
        let _ = write!(
            out,
            "# HELP crabinfer_host_kv_budget_bytes Host KV tier configured budget.\n\
             # TYPE crabinfer_host_kv_budget_bytes gauge\n\
             crabinfer_host_kv_budget_bytes {}\n",
            report.map_or(0, |r| r.budget_bytes)
        );
    }
    let _ = write!(
        out,
        "# HELP crabinfer_host_ram_available_at_sizing_bytes Available host RAM when the host KV tier was sized (after the model and expert arena load).\n\
         # TYPE crabinfer_host_ram_available_at_sizing_bytes gauge\n\
         crabinfer_host_ram_available_at_sizing_bytes {}\n",
        report.map_or(0, |r| r.available_at_sizing)
    );
    if let Some(ns) = ns {
        let _ = write!(
            out,
            "# HELP crabinfer_host_kv_namespace_info Host KV tier isolation namespace (model, KV mode, dtype).\n\
             # TYPE crabinfer_host_kv_namespace_info gauge\n\
             crabinfer_host_kv_namespace_info{{namespace=\"{}\",kv_mode=\"{}\",data_dtype=\"{}\"}} 1\n",
            ns.hex, ns.kv_mode, ns.data_dtype
        );
    }
    out.push_str(&ram.prometheus_text());
    let _ = write!(
        out,
        "# HELP crabinfer_prompt_tokens_computed_total Prompt tokens actually run through prefill (excludes GPU prefix hits and host-tier restores).\n\
         # TYPE crabinfer_prompt_tokens_computed_total counter\n\
         crabinfer_prompt_tokens_computed_total {prompt_tokens_computed}\n"
    );
    out
}

#[cfg(test)]
mod host_kv_metrics_tests {
    use super::host_kv_metrics_text;
    use crabinfer_core::serving::engine_loop::HostKvNamespaceInfo;
    use crabinfer_core::serving::host_kv::HostKvStatsSnapshot;
    use crabinfer_core::serving::host_ram::HostRamSnapshot;

    const HKV05: &[&str] = &[
        "crabinfer_host_kv_restored_tokens_total",
        "crabinfer_host_kv_restored_blocks_total",
        "crabinfer_host_kv_demoted_blocks_total",
        "crabinfer_host_kv_deduped_blocks_total",
        "crabinfer_host_kv_evictions_total",
        "crabinfer_host_kv_lookups_total",
        "crabinfer_host_kv_hits_total",
        "crabinfer_host_kv_hit_rate",
        "crabinfer_host_kv_skipped_total",
        "crabinfer_host_kv_bytes",
        "crabinfer_host_kv_capacity_bytes",
        "crabinfer_host_kv_budget_bytes",
        "crabinfer_host_kv_blocks",
        "crabinfer_host_kv_copy_bytes_total",
        "crabinfer_host_kv_restore_seconds_total",
        "crabinfer_prefix_pinned_tokens",
        "crabinfer_prefix_pin_events_total",
        "crabinfer_host_ram_reserved_bytes",
        "crabinfer_host_ram_floor_bytes",
        "crabinfer_host_ram_available_bytes",
        "crabinfer_host_ram_refusals_total",
        "crabinfer_host_ram_available_at_sizing_bytes",
        "crabinfer_prompt_tokens_computed_total",
    ];

    fn type_lines(t: &str) -> Vec<&str> {
        t.lines().filter(|l| l.starts_with("# TYPE ")).map(|l| l.split(' ').nth(2).unwrap()).collect()
    }

    #[test]
    fn metrics_host_kv_present() {
        let snap = HostKvStatsSnapshot {
            restored_tokens: 144,
            restored_blocks: 9,
            budget_bytes: 8 << 20,
            lookups: 4,
            hits: 1,
            ..Default::default()
        };
        let ram = HostRamSnapshot { reserved_host_kv: 8 << 20, floor: 1 << 30, cap: Some(2 << 30), ..Default::default() };
        let ns = HostKvNamespaceInfo { hex: "abc123".into(), kv_mode: "int8".into(), data_dtype: "U8".into() };
        let rep = crate::state::HostKvReport { budget_bytes: 8 << 20, available_at_sizing: 77, ..Default::default() };
        let t = host_kv_metrics_text(Some(&snap), Some(&ns), Some(&rep), &ram, 321);
        for name in HKV05 {
            assert!(t.contains(&format!("# TYPE {name} ")), "missing {name}\n{t}");
        }
        assert!(t.contains("# TYPE crabinfer_prompt_tokens_computed_total counter\n"));
        assert!(t.contains("crabinfer_prompt_tokens_computed_total 321\n"));
        assert!(t.contains("crabinfer_host_kv_restored_tokens_total 144\n"));
        assert!(t.contains("crabinfer_host_kv_budget_bytes 8388608\n"));
        assert!(t.contains("crabinfer_host_ram_available_at_sizing_bytes 77\n"));
        assert!(t.contains("crabinfer_host_ram_limit_bytes 2147483648\n"));
        assert!(t.contains("crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"} 8388608\n"));
        assert!(t.contains(
            "crabinfer_host_kv_namespace_info{namespace=\"abc123\",kv_mode=\"int8\",data_dtype=\"U8\"} 1\n"
        ));
        let types = type_lines(&t);
        let mut dedup = types.clone();
        dedup.sort();
        dedup.dedup();
        assert_eq!(types.len(), dedup.len(), "duplicate TYPE lines");
    }

    #[test]
    fn metrics_host_kv_absent() {
        let t = host_kv_metrics_text(None, None, None, &HostRamSnapshot::default(), 0);
        assert!(t.contains("crabinfer_host_kv_restored_tokens_total 0\n"));
        assert!(t.contains("crabinfer_host_kv_budget_bytes 0\n"));
        assert!(t.contains("crabinfer_host_kv_skipped_total{reason=\"floor\"} 0\n"));
        assert!(t.contains("crabinfer_host_ram_reserved_bytes{consumer=\"expert_arena\"} 0\n"));
        assert!(t.contains("# TYPE crabinfer_host_ram_floor_bytes gauge\n"));
        assert!(t.contains("crabinfer_prompt_tokens_computed_total 0\n"));
        assert!(!t.contains("crabinfer_host_kv_namespace_info"));
        assert!(!t.contains("crabinfer_host_ram_limit_bytes"), "no cap, no limit series");
    }
}

/// Prometheus text for `crabinfer_attention_fa2_varlen_calls_total`.
pub fn fa2_varlen_gauge_text(calls: u64) -> String {
    format!(
        "# HELP crabinfer_attention_fa2_varlen_calls_total FlashAttention-2 varlen prefill calls (per layer; 0 without flash-attn).\n\
         # TYPE crabinfer_attention_fa2_varlen_calls_total counter\n\
         crabinfer_attention_fa2_varlen_calls_total {calls}\n"
    )
}

/// Capability gauges (23-08, QWN4-05), emitted for every model so the gate
/// and dashboards see 0/1 everywhere.
pub fn model_features_text(f: &crate::state::ModelFeatures) -> String {
    format!(
        "# HELP crabinfer_hybrid_recurrent 1 if the model keeps recurrent state outside the paged KV cache (qwen4exp).\n\
         # TYPE crabinfer_hybrid_recurrent gauge\n\
         crabinfer_hybrid_recurrent {}\n\
         # HELP crabinfer_prefix_cache_enabled 1 if the engine runs with the prefix cache on.\n\
         # TYPE crabinfer_prefix_cache_enabled gauge\n\
         crabinfer_prefix_cache_enabled {}\n\
         # HELP crabinfer_spec_enabled 1 if speculative decoding is enabled (--spec resolves to anything but off).\n\
         # TYPE crabinfer_spec_enabled gauge\n\
         crabinfer_spec_enabled {}\n",
        f.hybrid_recurrent as u8, f.prefix_cache_enabled as u8, f.spec_enabled as u8,
    )
}

#[cfg(test)]
mod model_features_tests {
    use crate::state::ModelFeatures;

    #[test]
    fn hybrid_gate_metrics_render_three_gauges() {
        let qwen4 = ModelFeatures { hybrid_recurrent: true, prefix_cache_enabled: false, spec_enabled: false, vision: false };
        let t = super::model_features_text(&qwen4);
        for (name, v) in [("crabinfer_hybrid_recurrent", 1), ("crabinfer_prefix_cache_enabled", 0), ("crabinfer_spec_enabled", 0)] {
            assert!(t.contains(&format!("# HELP {name} ")), "{name} HELP\n{t}");
            assert!(t.contains(&format!("# TYPE {name} gauge\n")), "{name} TYPE\n{t}");
            assert!(t.contains(&format!("\n{name} {v}\n")), "{name} value\n{t}");
        }
        let dense = ModelFeatures { hybrid_recurrent: false, prefix_cache_enabled: true, spec_enabled: true, vision: false };
        let t = super::model_features_text(&dense);
        assert!(t.contains("crabinfer_hybrid_recurrent 0\n"));
        assert!(t.contains("crabinfer_prefix_cache_enabled 1\n"));
        assert!(t.contains("crabinfer_spec_enabled 1\n"));
    }
}

/// Prometheus text for `crabinfer_preemptions_total` (20-03).
pub fn preemptions_metric_text(preemptions: u64) -> String {
    format!(
        "# HELP crabinfer_preemptions_total Sequences preempted (blocks freed, recomputed on readmission).\n\
         # TYPE crabinfer_preemptions_total counter\n\
         crabinfer_preemptions_total {preemptions}\n"
    )
}

#[cfg(test)]
mod preemption_metrics_tests {
    #[test]
    fn metrics_exposes_preemptions_total() {
        let t = super::preemptions_metric_text(7);
        assert!(t.contains("# HELP crabinfer_preemptions_total "));
        assert!(t.contains("# TYPE crabinfer_preemptions_total counter\n"));
        assert!(t.contains("crabinfer_preemptions_total 7\n"));
        assert!(super::preemptions_metric_text(0).contains("crabinfer_preemptions_total 0\n"));
    }
}

pub async fn metrics(State(state): State<Arc<AppState>>) -> String {
    let m = &state.metrics;
    let requests_total = m.requests_total.load(Ordering::Relaxed);
    let requests_success = m.requests_success.load(Ordering::Relaxed);
    let requests_error = m.requests_error.load(Ordering::Relaxed);
    let tokens_generated = m.tokens_generated.load(Ordering::Relaxed);
    let prompt_tokens = m.prompt_tokens.load(Ordering::Relaxed);
    let requests_running = m.requests_running.load(Ordering::Relaxed);
    let prompt_normalized = m.prompt_normalized_total.load(Ordering::Relaxed);

    let mut out = format!(
        "# HELP crabinfer_requests_total Total inference requests received.\n\
         # TYPE crabinfer_requests_total counter\n\
         crabinfer_requests_total {requests_total}\n\
         # HELP crabinfer_requests_success Total successful responses.\n\
         # TYPE crabinfer_requests_success counter\n\
         crabinfer_requests_success {requests_success}\n\
         # HELP crabinfer_requests_error Total error responses.\n\
         # TYPE crabinfer_requests_error counter\n\
         crabinfer_requests_error {requests_error}\n\
         # HELP crabinfer_tokens_generated Total tokens generated.\n\
         # TYPE crabinfer_tokens_generated counter\n\
         crabinfer_tokens_generated {tokens_generated}\n\
         # HELP crabinfer_prompt_tokens Total prompt tokens processed.\n\
         # TYPE crabinfer_prompt_tokens counter\n\
         crabinfer_prompt_tokens {prompt_tokens}\n\
         # HELP crabinfer_requests_running Number of currently running requests.\n\
         # TYPE crabinfer_requests_running gauge\n\
         crabinfer_requests_running {requests_running}\n\
         # HELP crabinfer_prompt_normalized_total Requests whose system prompt was rewritten by normalization.\n\
         # TYPE crabinfer_prompt_normalized_total counter\n\
         crabinfer_prompt_normalized_total {prompt_normalized}\n"
    );

    out.push_str(&pinned_gauge_text());
    // 23-08: capability gauges (every model, every slot state).
    out.push_str(&model_features_text(&state.features()));
    // [17-07 autofit]
    out.push_str(&crate::autofit::metrics_text(&state));


    // Latency histograms
    out.push_str(&m.request_latency.to_prometheus(
        "crabinfer_request_latency_seconds",
        "End-to-end request latency in seconds.",
    ));
    out.push_str(&m.ttft.to_prometheus(
        "crabinfer_time_to_first_token_seconds",
        "Time to first token in seconds.",
    ));
    out.push_str(&m.itl.to_prometheus(
        "crabinfer_inter_token_latency_seconds",
        "Inter-token latency in seconds.",
    ));

    // Serving engine metrics: read through the slot (no admission) while loaded.
    let loaded_text = state.slot.as_ref().and_then(|slot| {
        slot.peek(|loaded| {
            let engine = &loaded.pool;
            // Engine counters report retired (unloaded engines) + live (17-11).
            let c = slot.retired().total_with(Some(&EngineCounterSnapshot::of_loaded(loaded)));
            let mut out = String::new();
            let kv_used = engine.kv_blocks_used();
            let kv_total = engine.kv_blocks_total();
            let kv_usage = engine.kv_cache_usage();
            let in_flight = engine.in_flight_count();
            out.push_str(&format!(
                "# HELP crabinfer_kv_cache_blocks_used Number of KV cache blocks in use.\n\
                 # TYPE crabinfer_kv_cache_blocks_used gauge\n\
                 crabinfer_kv_cache_blocks_used {kv_used}\n\
                 # HELP crabinfer_kv_cache_blocks_total Total KV cache blocks allocated.\n\
                 # TYPE crabinfer_kv_cache_blocks_total gauge\n\
                 crabinfer_kv_cache_blocks_total {kv_total}\n\
                 # HELP crabinfer_kv_cache_usage_ratio KV cache usage ratio (0.0-1.0).\n\
                 # TYPE crabinfer_kv_cache_usage_ratio gauge\n\
                 crabinfer_kv_cache_usage_ratio {kv_usage:.4}\n\
                 # HELP crabinfer_in_flight_requests Number of in-flight inference requests.\n\
                 # TYPE crabinfer_in_flight_requests gauge\n\
                 crabinfer_in_flight_requests {in_flight}\n"
            ));
            if let Some(ref b) = loaded.kv_budget {
                let allocated = kv_total as u64 * b.bytes_per_block;
                out.push_str(&format!(
                    "# HELP crabinfer_kv_budget_bytes KV cache byte budget computed at startup.\n\
                     # TYPE crabinfer_kv_budget_bytes gauge\n\
                     crabinfer_kv_budget_bytes {}\n\
                     # HELP crabinfer_kv_allocated_bytes KV cache bytes allocated across all workers.\n\
                     # TYPE crabinfer_kv_allocated_bytes gauge\n\
                     crabinfer_kv_allocated_bytes {allocated}\n",
                    b.budget_bytes
                ));
                out.push_str(&kv_mode_gauge_text(&b.kv_mode, b.bytes_per_block));
                let gpu_allocated = crabinfer_core::serving::gpu_memory::device_allocated_bytes(&loaded.device)
                    .unwrap_or(0) as u64;
                out.push_str(&gpu_memory_gauge_text(
                    b.weights_vram_bytes,
                    b.device_working_set_bytes,
                    gpu_allocated,
                ));
            }
            out.push_str(&format!(
                "# HELP crabinfer_cuda_graphs_enabled 1 if CUDA graph capture is enabled for the served model.\n\
                 # TYPE crabinfer_cuda_graphs_enabled gauge\n\
                 crabinfer_cuda_graphs_enabled {}\n\
                 # HELP crabinfer_cuda_graphs_captured Number of CUDA graphs captured.\n\
                 # TYPE crabinfer_cuda_graphs_captured gauge\n\
                 crabinfer_cuda_graphs_captured {}\n\
                 # HELP crabinfer_cuda_graph_replays_total Decode steps served by CUDA graph replay.\n\
                 # TYPE crabinfer_cuda_graph_replays_total counter\n\
                 crabinfer_cuda_graph_replays_total {}\n",
                engine.cuda_graphs_enabled() as u8,
                engine.cuda_graphs_captured(),
                c.graph_replays
            ));
            let prefix_hit_rate = engine.prefix_cache_hit_rate();
            let prefix_hits = c.prefix_hits;
            let prefix_misses = c.prefix_misses;
            let prefix_hit_tokens = c.prefix_hit_tokens;
            let num_waiting = engine.num_waiting();
            out.push_str(&format!(
                "# HELP crabinfer_prefix_cache_hit_rate Prefix cache hit rate (0.0-1.0).\n\
                 # TYPE crabinfer_prefix_cache_hit_rate gauge\n\
                 crabinfer_prefix_cache_hit_rate {prefix_hit_rate:.4}\n\
                 # HELP crabinfer_prefix_cache_hits_total Admitted sequences that reused prefix-cached KV blocks.\n\
                 # TYPE crabinfer_prefix_cache_hits_total counter\n\
                 crabinfer_prefix_cache_hits_total {prefix_hits}\n\
                 # HELP crabinfer_prefix_cache_misses_total Admitted sequences that reused no cached blocks.\n\
                 # TYPE crabinfer_prefix_cache_misses_total counter\n\
                 crabinfer_prefix_cache_misses_total {prefix_misses}\n\
                 # HELP crabinfer_prefix_cache_hit_tokens_total Prompt tokens served from the prefix cache instead of prefill (includes host-tier restores).\n\
                 # TYPE crabinfer_prefix_cache_hit_tokens_total counter\n\
                 crabinfer_prefix_cache_hit_tokens_total {prefix_hit_tokens}\n\
                 # HELP crabinfer_requests_waiting Number of requests waiting in scheduler queue.\n\
                 # TYPE crabinfer_requests_waiting gauge\n\
                 crabinfer_requests_waiting {num_waiting}\n"
            ));
            // host KV tier + host RAM accountant (16-05).
            out.push_str(&host_kv_metrics_text(
                engine.host_kv_stats().map(|_| c.host_kv.clone()).as_ref(),
                engine.host_kv_namespace().as_ref(),
                loaded.host_kv.as_ref(),
                &state.host_ram.snapshot(),
                c.prompt_tokens_computed,
            ));
            // Recompute preemptions (20-03; retired + live across unloads).
            out.push_str(&preemptions_metric_text(c.preemptions));
            // FA2 varlen prefill calls (13-01 counter; 0 without flash-attn).
            out.push_str(&fa2_varlen_gauge_text(
                crabinfer_core::serving::models::attention::FA2_VARLEN_CALLS
                    .load(std::sync::atomic::Ordering::Relaxed),
            ));

            // Guided decoding index cache metrics
            let gc = engine.guided_cache_stats();
            out.push_str(&format!(
                "# HELP crabinfer_guided_cache_hits Total guided decoding index cache hits.\n\
                 # TYPE crabinfer_guided_cache_hits counter\n\
                 crabinfer_guided_cache_hits {}\n\
                 # HELP crabinfer_guided_cache_misses Total guided decoding index cache misses.\n\
                 # TYPE crabinfer_guided_cache_misses counter\n\
                 crabinfer_guided_cache_misses {}\n\
                 # HELP crabinfer_guided_cache_size Current number of entries in the guided decoding index cache.\n\
                 # TYPE crabinfer_guided_cache_size gauge\n\
                 crabinfer_guided_cache_size {}\n\
                 # HELP crabinfer_guided_cache_evictions Total guided decoding index cache evictions.\n\
                 # TYPE crabinfer_guided_cache_evictions counter\n\
                 crabinfer_guided_cache_evictions {}\n",
                c.guided_hits, c.guided_misses, gc.size, c.guided_evictions,
            ));

            // Speculative drafting counters (Phase 15), summed across workers.
            out.push_str(&spec_metrics_text(&c.spec));
            // MoE step metrics (12-06). Emitted for every serving model (zeros
            // for dense ones) so dashboards stay stable.
            out.push_str(&moe_metrics_text(&c.moe));

            // Expert offload (Phase 14): only when --expert-offload is on.
            if let Some(ref o) = loaded.offload {
            out.push_str(&offload_metrics_text(
                &o.store.report(),
                &c.offload,
                o.workers,
                o.max_batch,
                o.max_model_len,
            ));
            out.push_str(&offload_metrics_text_v2(&c.offload, &o.store.request_hit_rate(), &o.store.probe()));
            out.push_str(&offload_budget_metrics_text(o.cache_budget_bytes, o.vram_floor));
            out.push_str(&offload_profile_metrics_text(o.profile_loaded, o.profile_rejected));
            out.push_str(&offload_adapt_metrics_text(
                &c.offload,
                o.store.adapt_enabled(),
                o.store.prefetch_enabled(),
            ));
            }
            out
        })
    });
    match loaded_text {
        Some(t) => out.push_str(&t),
        // Legacy engine or unloaded: no tier, the accountant series are still emitted.
        None => out.push_str(&state.host_ram.snapshot().prometheus_text()),
    }
    // [17-11 lifecycle-metrics]
    if let Some(slot) = state.slot.as_ref() {
        out.push_str(&lifecycle_metrics_text(slot));
    }

    // Tokens per second (computed gauge)
    let uptime_seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        .saturating_sub(state.created_at);
    if uptime_seconds > 0 {
        let tps = tokens_generated as f64 / uptime_seconds as f64;
        out.push_str(&format!(
            "# HELP crabinfer_tokens_per_second Average tokens generated per second.\n\
             # TYPE crabinfer_tokens_per_second gauge\n\
             crabinfer_tokens_per_second {tps:.2}\n"
        ));
    }
    // [17-06 responses]
    out.push_str(&super::responses::metrics_text());

    out
}

/// Prometheus text for the speculative drafting counters.
///
/// Per-source families carry `{source="ngram|mtp|model"}`, skips carry
/// `{reason=..}`, and source switches carry `{to="none|ngram|mtp|model"}`.
/// Every label value is always emitted (zeros allowed). No per-request labels.
pub(crate) fn spec_metrics_text(
    m: &crabinfer_core::serving::draft::SpecMetricsSnapshot,
) -> String {
    use crabinfer_core::serving::draft::{DraftKind, SkipReason};
    use std::fmt::Write;

    let mut out = String::new();
    let secs = |nanos: u64| nanos as f64 / 1e9;

    let per_source: [(&str, &str, &str, fn(&crabinfer_core::serving::draft::SpecMetricsSnapshot, DraftKind) -> String); 5] = [
        ("crabinfer_spec_drafts_total", "counter", "Draft proposals made, by source.", |m, k| m.drafts(k).to_string()),
        ("crabinfer_spec_draft_tokens_offered_total", "counter", "Draft tokens offered for verification, by source.", |m, k| m.offered(k).to_string()),
        ("crabinfer_spec_draft_tokens_accepted_total", "counter", "Draft tokens accepted by the target, by source.", |m, k| m.accepted(k).to_string()),
        ("crabinfer_spec_emitted_tokens_total", "counter", "Tokens committed by verify steps (accepted + final), by source.", |m, k| m.emitted(k).to_string()),
        ("crabinfer_spec_draft_seconds_total", "counter", "Time spent drafting, by source.", |m, k| format!("{:.6}", m.draft_nanos(k) as f64 / 1e9)),
    ];
    for (name, ty, help, get) in per_source {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} {ty}");
        for k in DraftKind::SOURCES {
            let _ = writeln!(out, "{name}{{source=\"{}\"}} {}", k.label(), get(m, k));
        }
    }

    let _ = write!(
        out,
        "# HELP crabinfer_spec_verify_steps_total Speculative verify steps (one target forward each).\n\
         # TYPE crabinfer_spec_verify_steps_total counter\n\
         crabinfer_spec_verify_steps_total {}\n\
         # HELP crabinfer_spec_verify_seconds_total Time spent in verify forwards.\n\
         # TYPE crabinfer_spec_verify_seconds_total counter\n\
         crabinfer_spec_verify_seconds_total {:.6}\n",
        m.verify_steps,
        secs(m.verify_nanos),
    );

    let _ = writeln!(out, "# HELP crabinfer_spec_skipped_total Sequences not speculated in a step, by reason.");
    let _ = writeln!(out, "# TYPE crabinfer_spec_skipped_total counter");
    for r in SkipReason::ALL {
        let _ = writeln!(out, "crabinfer_spec_skipped_total{{reason=\"{}\"}} {}", r.label(), m.skipped(r));
    }

    let _ = writeln!(out, "# HELP crabinfer_spec_source_switches_total Draft source switches, by destination source.");
    let _ = writeln!(out, "# TYPE crabinfer_spec_source_switches_total counter");
    for k in DraftKind::ALL {
        let _ = writeln!(out, "crabinfer_spec_source_switches_total{{to=\"{}\"}} {}", k.label(), m.switches_to(k));
    }

    let _ = write!(
        out,
        "# HELP crabinfer_spec_mtp_enabled 1 if an MTP draft source is active on any worker.\n\
         # TYPE crabinfer_spec_mtp_enabled gauge\n\
         crabinfer_spec_mtp_enabled {}\n",
        m.mtp_enabled as u8,
    );
    out
}

#[cfg(test)]
mod spec_metrics_tests {
    use super::spec_metrics_text;
    use crabinfer_core::serving::draft::SpecMetricsSnapshot;

    #[test]
    fn spec_metrics_text_shape_and_values() {
        let mut m = SpecMetricsSnapshot::default();
        m.offered[2] = 10;
        m.accepted[2] = 9;
        m.draft_nanos[2] = 1_500_000_000;
        m.verify_steps = 4;
        m.skipped[3] = 2;
        let t = spec_metrics_text(&m);
        assert!(t.contains("# TYPE crabinfer_spec_draft_tokens_offered_total counter"));
        assert!(t.contains("crabinfer_spec_draft_tokens_offered_total{source=\"model\"} 10\n"));
        assert!(t.contains("crabinfer_spec_draft_tokens_accepted_total{source=\"model\"} 9\n"));
        assert!(t.contains("crabinfer_spec_draft_tokens_accepted_total{source=\"ngram\"} 0\n"));
        assert!(t.contains("crabinfer_spec_draft_seconds_total{source=\"model\"} 1.500000\n"));
        assert!(t.contains("crabinfer_spec_verify_steps_total 4\n"));
        assert!(t.contains("crabinfer_spec_skipped_total{reason=\"lookahead_alloc\"} 2\n"));
        assert!(t.contains("crabinfer_spec_source_switches_total{to=\"none\"} 0\n"));
        assert!(t.contains("crabinfer_spec_mtp_enabled 0\n"));
    }
}


/// Prometheus text for expert offload (14-05): arena/cache gauges from
/// `ExpertStore::report()`, counters from `ExpertStore::stats()`, and the
/// effective single-worker limits.
pub fn offload_metrics_text(
    r: &crabinfer_core::serving::expert_offload::OffloadReport,
    s: &crabinfer_core::serving::expert_offload::OffloadStatsSnapshot,
    workers: usize,
    max_batch: usize,
    max_model_len: usize,
) -> String {
    let slots: usize = r.cache_slots.iter().sum();
    format!(
        "# HELP crabinfer_expert_arena_bytes Host RAM held by the routed-expert arena (layout bytes).\n\
         # TYPE crabinfer_expert_arena_bytes gauge\n\
         crabinfer_expert_arena_bytes {}\n\
         # HELP crabinfer_expert_arena_pinned_bytes Arena bytes that are page-locked (pinned) host memory.\n\
         # TYPE crabinfer_expert_arena_pinned_bytes gauge\n\
         crabinfer_expert_arena_pinned_bytes {}\n\
         # HELP crabinfer_expert_cache_bytes Expert slot cache bytes (VRAM on CUDA, host on the CPU backend).\n\
         # TYPE crabinfer_expert_cache_bytes gauge\n\
         crabinfer_expert_cache_bytes {}\n\
         # HELP crabinfer_expert_cache_slots Expert cache slots summed over MoE layers.\n\
         # TYPE crabinfer_expert_cache_slots gauge\n\
         crabinfer_expert_cache_slots {slots}\n\
         # HELP crabinfer_expert_hits_total Routed expert assignments served from the slot cache.\n\
         # TYPE crabinfer_expert_hits_total counter\n\
         crabinfer_expert_hits_total {}\n\
         # HELP crabinfer_expert_misses_total Routed expert assignments computed on the CPU pool.\n\
         # TYPE crabinfer_expert_misses_total counter\n\
         crabinfer_expert_misses_total {}\n\
         # HELP crabinfer_expert_cpu_computed_total Distinct (layer, expert) evaluations run on the CPU pool.\n\
         # TYPE crabinfer_expert_cpu_computed_total counter\n\
         crabinfer_expert_cpu_computed_total {}\n\
         # HELP crabinfer_offload_workers Serving workers under expert offload (always 1).\n\
         # TYPE crabinfer_offload_workers gauge\n\
         crabinfer_offload_workers {workers}\n\
         # HELP crabinfer_offload_max_batch Max concurrent sequences under expert offload (after the --offload-max-batch cap).\n\
         # TYPE crabinfer_offload_max_batch gauge\n\
         crabinfer_offload_max_batch {max_batch}\n\
         # HELP crabinfer_offload_max_model_len Context window under expert offload.\n\
         # TYPE crabinfer_offload_max_model_len gauge\n\
         crabinfer_offload_max_model_len {max_model_len}\n",
        r.arena_bytes, r.pinned_bytes, r.cache_bytes, s.hits, s.misses, s.cpu_experts,
    )
}

/// Prometheus text for the 14-06 offload series: PCIe bytes, overlap and step
/// counters, computed tokens, the per-request hit-rate histogram and the
/// startup probe gauges (tau, pinned H2D GB/s).
pub fn offload_metrics_text_v2(
    s: &crabinfer_core::serving::expert_offload::OffloadStatsSnapshot,
    h: &crabinfer_core::serving::expert_offload::stats::HistogramSnapshot,
    p: &crabinfer_core::serving::expert_offload::stats::OffloadProbe,
) -> String {
    use std::fmt::Write;
    let mut out = format!(
        "# HELP crabinfer_expert_pcie_bytes_total Expert bytes copied host to device (cache fill and prefill ring).\n\
         # TYPE crabinfer_expert_pcie_bytes_total counter\n\
         crabinfer_expert_pcie_bytes_total {}\n\
         # HELP crabinfer_expert_layers_overlapped_total Offloaded MoE layer calls whose GPU hits were still running when the CPU misses started.\n\
         # TYPE crabinfer_expert_layers_overlapped_total counter\n\
         crabinfer_expert_layers_overlapped_total {}\n\
         # HELP crabinfer_expert_offload_steps_total Engine steps that ran offloaded MoE layers.\n\
         # TYPE crabinfer_expert_offload_steps_total counter\n\
         crabinfer_expert_offload_steps_total {}\n\
         # HELP crabinfer_expert_tokens_total Token rows forwarded through the offloaded MoE layers (computed tokens, prefix-cache hits excluded).\n\
         # TYPE crabinfer_expert_tokens_total counter\n\
         crabinfer_expert_tokens_total {}\n\
         # HELP crabinfer_expert_offload_tau Prefill streaming threshold: tokens per expert from which a miss is streamed to the GPU (-1 = never).\n\
         # TYPE crabinfer_expert_offload_tau gauge\n\
         crabinfer_expert_offload_tau {}\n\
         # HELP crabinfer_expert_h2d_gbps Pinned host-to-device GB/s measured at startup (0 = not measured).\n\
         # TYPE crabinfer_expert_h2d_gbps gauge\n\
         crabinfer_expert_h2d_gbps {:.3}\n\
         # HELP crabinfer_expert_request_hit_rate Per-request expert cache hit rate (hits / routed assignments).\n\
         # TYPE crabinfer_expert_request_hit_rate histogram\n",
        s.pcie_bytes,
        s.layers_overlapped,
        s.steps,
        s.tokens,
        if p.tau == usize::MAX { -1i64 } else { p.tau as i64 },
        p.h2d_gbps,
    );
    for (le, c) in &h.buckets {
        let le = if le.is_infinite() { "+Inf".to_string() } else { format!("{le:.1}") };
        let _ = writeln!(out, "crabinfer_expert_request_hit_rate_bucket{{le=\"{le}\"}} {c}");
    }
    let _ = writeln!(out, "crabinfer_expert_request_hit_rate_sum {}", h.sum);
    let _ = writeln!(out, "crabinfer_expert_request_hit_rate_count {}", h.count);
    out
}

/// Prometheus text for the 14-07 size-last budget: the bytes the VRAM budget
/// allowed the expert cache and the free-VRAM floor.
pub fn offload_budget_metrics_text(budget_bytes: u64, floor: u64) -> String {
    format!(
        "# HELP crabinfer_expert_cache_budget_bytes VRAM the size-last budget allowed the expert cache (before the per-layer cap).\n\
         # TYPE crabinfer_expert_cache_budget_bytes gauge\n\
         crabinfer_expert_cache_budget_bytes {budget_bytes}\n\
         # HELP crabinfer_expert_vram_floor_bytes Free VRAM kept after the expert cache fill (256 MiB + --vram-reserve-mib).\n\
         # TYPE crabinfer_expert_vram_floor_bytes gauge\n\
         crabinfer_expert_vram_floor_bytes {floor}\n"
    )
}

/// Prometheus text for adaptive swaps (OFFL-06) and next-layer prefetch (OFFL-07).
pub fn offload_adapt_metrics_text(
    s: &crabinfer_core::serving::expert_offload::OffloadStatsSnapshot,
    adapt: bool,
    prefetch: bool,
) -> String {
    format!(
        "# HELP crabinfer_expert_swaps_total Adaptive expert swaps installed between steps (--expert-adapt).\n\
         # TYPE crabinfer_expert_swaps_total counter\n\
         crabinfer_expert_swaps_total {}\n\
         # HELP crabinfer_expert_adapt_enabled 1 if adaptive expert swaps are on.\n\
         # TYPE crabinfer_expert_adapt_enabled gauge\n\
         crabinfer_expert_adapt_enabled {}\n\
         # HELP crabinfer_expert_prefetch_issued_total Experts staged by next-layer prefetch (--expert-prefetch).\n\
         # TYPE crabinfer_expert_prefetch_issued_total counter\n\
         crabinfer_expert_prefetch_issued_total {}\n\
         # HELP crabinfer_expert_prefetch_used_total Prefetched experts that served at least one assignment.\n\
         # TYPE crabinfer_expert_prefetch_used_total counter\n\
         crabinfer_expert_prefetch_used_total {}\n\
         # HELP crabinfer_expert_prefetch_enabled 1 if next-layer prefetch is on and some layer has a dense router.\n\
         # TYPE crabinfer_expert_prefetch_enabled gauge\n\
         crabinfer_expert_prefetch_enabled {}\n",
        s.swaps,
        u8::from(adapt),
        s.prefetch_issued,
        s.prefetch_used,
        u8::from(prefetch),
    )
}

/// Prometheus text for the expert profile (OFFL-05).
pub fn offload_profile_metrics_text(loaded: bool, rejected: u64) -> String {
    format!(
        "# HELP crabinfer_expert_profile_loaded 1 if a matching expert usage profile was loaded at startup.\n\
         # TYPE crabinfer_expert_profile_loaded gauge\n\
         crabinfer_expert_profile_loaded {}\n\
         # HELP crabinfer_expert_profile_rejected_total Expert profile files rejected at startup (fingerprint mismatch or corrupt).\n\
         # TYPE crabinfer_expert_profile_rejected_total counter\n\
         crabinfer_expert_profile_rejected_total {rejected}\n",
        u8::from(loaded)
    )
}

#[cfg(test)]
mod offload_metrics_tests {
    use super::offload_metrics_text;
    use crabinfer_core::serving::expert_offload::{LayerPlacement, OffloadReport, OffloadStatsSnapshot};

    #[test]
    fn offload_metrics_text_shape() {
        let r = OffloadReport {
            arena_bytes: 1000,
            pinned_bytes: 600,
            cache_bytes: 300,
            cache_slots: vec![0, 4, 4],
            placement: vec![LayerPlacement::CpuOnly, LayerPlacement::Cached, LayerPlacement::Cached],
        };
        let s = OffloadStatsSnapshot { hits: 7, misses: 5, cpu_experts: 3, ..Default::default() };
        let t = offload_metrics_text(&r, &s, 1, 4, 8192);
        for (name, ty, v) in [
            ("crabinfer_expert_arena_bytes", "gauge", "1000"),
            ("crabinfer_expert_arena_pinned_bytes", "gauge", "600"),
            ("crabinfer_expert_cache_bytes", "gauge", "300"),
            ("crabinfer_expert_cache_slots", "gauge", "8"),
            ("crabinfer_offload_workers", "gauge", "1"),
            ("crabinfer_offload_max_batch", "gauge", "4"),
            ("crabinfer_offload_max_model_len", "gauge", "8192"),
            ("crabinfer_expert_hits_total", "counter", "7"),
            ("crabinfer_expert_misses_total", "counter", "5"),
            ("crabinfer_expert_cpu_computed_total", "counter", "3"),
        ] {
            assert!(t.contains(&format!("# HELP {name} ")), "{name} HELP\n{t}");
            assert!(t.contains(&format!("# TYPE {name} {ty}\n")), "{name} TYPE\n{t}");
            assert!(t.contains(&format!("\n{name} {v}\n")), "{name} = {v}\n{t}");
        }
    }

    #[test]
    fn offload_budget_metrics_shape() {
        let t = super::offload_budget_metrics_text(123, 256 << 20);
        assert!(t.contains("# TYPE crabinfer_expert_cache_budget_bytes gauge\ncrabinfer_expert_cache_budget_bytes 123\n"));
        assert!(t.contains("crabinfer_expert_vram_floor_bytes 268435456\n"));
        let t = super::offload_profile_metrics_text(true, 0);
        assert!(t.contains("# TYPE crabinfer_expert_profile_loaded gauge\ncrabinfer_expert_profile_loaded 1\n"));
        assert!(t.contains("# TYPE crabinfer_expert_profile_rejected_total counter\ncrabinfer_expert_profile_rejected_total 0\n"));
    }

    #[test]
    fn offload_adapt_metrics_shape() {
        let s = OffloadStatsSnapshot { swaps: 7, prefetch_issued: 5, prefetch_used: 3, ..Default::default() };
        let t = super::offload_adapt_metrics_text(&s, true, false);
        assert!(t.contains("# TYPE crabinfer_expert_swaps_total counter\ncrabinfer_expert_swaps_total 7\n"));
        assert!(t.contains("# TYPE crabinfer_expert_adapt_enabled gauge\ncrabinfer_expert_adapt_enabled 1\n"));
        assert!(t.contains("crabinfer_expert_prefetch_issued_total 5\n"));
        assert!(t.contains("crabinfer_expert_prefetch_used_total 3\n"));
        assert!(t.contains("# TYPE crabinfer_expert_prefetch_enabled gauge\ncrabinfer_expert_prefetch_enabled 0\n"));
    }

    #[test]
    fn offload_metrics_v2_shape() {
        use crabinfer_core::serving::expert_offload::stats::{OffloadHistogram, OffloadProbe};
        let s = OffloadStatsSnapshot { pcie_bytes: 99, layers_overlapped: 3, steps: 5, tokens: 40, ..Default::default() };
        let h = OffloadHistogram::default();
        h.observe(0.25);
        h.observe(0.95);
        let p = OffloadProbe { h2d_gbps: 6.7, tau: 9, ..Default::default() };
        let t = super::offload_metrics_text_v2(&s, &h.snapshot(), &p);
        for (name, ty, v) in [
            ("crabinfer_expert_pcie_bytes_total", "counter", "99"),
            ("crabinfer_expert_layers_overlapped_total", "counter", "3"),
            ("crabinfer_expert_offload_steps_total", "counter", "5"),
            ("crabinfer_expert_tokens_total", "counter", "40"),
            ("crabinfer_expert_offload_tau", "gauge", "9"),
            ("crabinfer_expert_h2d_gbps", "gauge", "6.700"),
        ] {
            assert!(t.contains(&format!("# TYPE {name} {ty}\n")), "{name} TYPE\n{t}");
            assert!(t.contains(&format!("\n{name} {v}\n")), "{name} = {v}\n{t}");
        }
        assert!(t.contains("# TYPE crabinfer_expert_request_hit_rate histogram\n"));
        assert!(t.contains("crabinfer_expert_request_hit_rate_bucket{le=\"0.2\"} 0\n"), "{t}");
        assert!(t.contains("crabinfer_expert_request_hit_rate_bucket{le=\"0.3\"} 1\n"), "{t}");
        assert!(t.contains("crabinfer_expert_request_hit_rate_bucket{le=\"1.0\"} 2\n"), "{t}");
        assert!(t.contains("crabinfer_expert_request_hit_rate_bucket{le=\"+Inf\"} 2\n"), "{t}");
        assert!(t.contains("crabinfer_expert_request_hit_rate_count 2\n"), "{t}");
        assert!(t.contains("crabinfer_expert_request_hit_rate_sum 1.2\n"), "{t}");
        let never = super::offload_metrics_text_v2(&s, &h.snapshot(), &OffloadProbe::default());
        assert!(never.contains("\ncrabinfer_expert_offload_tau -1\n"));
    }
}

/// One label per `ExecutorKind::ALL` entry, in the same order (the array
/// length is checked at compile time).
const MOE_EXECUTOR_LABELS: [&str; crabinfer_core::serving::models::moe::ExecutorKind::ALL.len()] =
    ["per_token", "grouped", "fused_half", "indexed_w4a16", "offloaded", "indexed_gguf"];

/// Prometheus text for the MoE counters (12-06, MOE-07).
fn moe_metrics_text(m: &crabinfer_core::serving::engine_loop::MoeMetricsSnapshot) -> String {
    let moe_nonfinite_total = m.nonfinite_total;
    let mut out = format!(
        "# HELP crabinfer_moe_steps_total Engine steps whose forward ran MoE layers.\n\
         # TYPE crabinfer_moe_steps_total counter\n\
         crabinfer_moe_steps_total {}\n\
         # HELP crabinfer_moe_distinct_experts_per_step Mean distinct experts per MoE layer in the last MoE step.\n\
         # TYPE crabinfer_moe_distinct_experts_per_step gauge\n\
         crabinfer_moe_distinct_experts_per_step {:.3}\n\
         # HELP crabinfer_moe_distinct_experts_max Max distinct experts over MoE layers in the last MoE step.\n\
         # TYPE crabinfer_moe_distinct_experts_max gauge\n\
         crabinfer_moe_distinct_experts_max {}\n\
         # HELP crabinfer_moe_nonfinite_total Sequences failed for non-finite MoE output or logits (never cached).\n\
         # TYPE crabinfer_moe_nonfinite_total counter\n\
         crabinfer_moe_nonfinite_total {moe_nonfinite_total}\n\
         # HELP crabinfer_moe_host_syncs_total MoE routing host syncs (RoutePlan::host calls).\n\
         # TYPE crabinfer_moe_host_syncs_total counter\n\
         crabinfer_moe_host_syncs_total {}\n\
         # HELP crabinfer_moe_executor_calls_total MoE layer calls per expert executor.\n\
         # TYPE crabinfer_moe_executor_calls_total counter\n",
        m.steps_total,
        m.distinct_experts_milli as f64 / 1000.0,
        m.distinct_experts_max,
        m.host_syncs_total,
    );
    for (label, n) in MOE_EXECUTOR_LABELS.iter().zip(m.executor_calls) {
        out.push_str(&format!("crabinfer_moe_executor_calls_total{{executor=\"{label}\"}} {n}\n"));
    }
    out
}

#[cfg(test)]
mod moe_metrics_tests {
    use super::*;
    use crabinfer_core::serving::engine_loop::MoeMetricsSnapshot;
    use crabinfer_core::serving::models::moe::ExecutorKind;

    #[test]
    fn moe_metrics_text_format() {
        let mut m = MoeMetricsSnapshot { steps_total: 3, distinct_experts_milli: 2500, ..Default::default() };
        m.executor_calls[crabinfer_core::serving::engine_loop::moe_kind_index(ExecutorKind::Grouped)] = 9;
        let t = moe_metrics_text(&m);
        assert!(t.contains("crabinfer_moe_steps_total 3\n"));
        assert!(t.contains("crabinfer_moe_distinct_experts_per_step 2.500\n"));
        assert!(t.contains("crabinfer_moe_executor_calls_total{executor=\"grouped\"} 9\n"));
        assert!(t.contains("crabinfer_moe_executor_calls_total{executor=\"per_token\"} 0\n"));
        assert_eq!(t.matches("crabinfer_moe_executor_calls_total{").count(), ExecutorKind::ALL.len());
        // Labels line up with ExecutorKind::ALL.
        assert_eq!(ExecutorKind::ALL[1], ExecutorKind::Grouped);
        assert_eq!(ExecutorKind::ALL[3], ExecutorKind::IndexedW4A16);
        assert_eq!(ExecutorKind::ALL[5], ExecutorKind::IndexedGguf);
        assert!(t.contains("crabinfer_moe_executor_calls_total{executor=\"indexed_gguf\"} 0\n"));
    }

    #[test]
    fn moe_labels_cover_all_executors() {
        assert_eq!(MOE_EXECUTOR_LABELS.len(), ExecutorKind::ALL.len());
        // Every label is distinct, and the IndexedGguf slot carries "indexed_gguf".
        let mut seen = std::collections::HashSet::new();
        for l in MOE_EXECUTOR_LABELS {
            assert!(seen.insert(l), "duplicate MoE executor label {l}");
        }
        let idx = crabinfer_core::serving::engine_loop::moe_kind_index(ExecutorKind::IndexedGguf);
        assert_eq!(MOE_EXECUTOR_LABELS[idx], "indexed_gguf");
        let mut m = MoeMetricsSnapshot::default();
        m.executor_calls[idx] = 48;
        let t = moe_metrics_text(&m);
        assert!(t.contains("crabinfer_moe_executor_calls_total{executor=\"indexed_gguf\"} 48\n"));
    }
}

#[cfg(test)]
mod pinned_tests {
    use super::*;

    #[test]
    fn metrics_exposes_pinned_gauge() {
        let t = pinned_gauge_text();
        assert!(t.contains("# TYPE crabinfer_pinned_host_bytes gauge"));
        let v = t.lines().last().unwrap().split_whitespace().last().unwrap();
        assert!(v.parse::<u64>().is_ok());
    }
}

#[cfg(test)]
mod kv_mode_tests {
    use super::*;

    #[test]
    fn metrics_exposes_kv_mode_gauges() {
        let t = kv_mode_gauge_text("int8", 4352);
        assert!(t.contains("# TYPE crabinfer_kv_cache_dtype gauge"));
        assert!(t.contains("crabinfer_kv_cache_dtype{dtype=\"int8\"} 1\n"), "{t}");
        assert!(t.contains("# TYPE crabinfer_kv_bytes_per_block gauge"));
        assert!(t.contains("crabinfer_kv_bytes_per_block 4352\n"), "{t}");
    }

    #[test]
    fn metrics_exposes_gpu_memory_gauges() {
        let t = gpu_memory_gauge_text(1 << 30, 96 << 30, 3 << 30);
        for name in ["crabinfer_model_weights_vram_bytes", "crabinfer_gpu_working_set_bytes", "crabinfer_gpu_allocated_bytes"] {
            assert!(t.contains(&format!("# HELP {name} ")), "{name}\n{t}");
            assert!(t.contains(&format!("# TYPE {name} gauge\n")), "{name}\n{t}");
        }
        assert!(t.contains("crabinfer_model_weights_vram_bytes 1073741824\n"), "{t}");
        assert!(t.contains("crabinfer_gpu_working_set_bytes 103079215104\n"), "{t}");
        assert!(t.contains("crabinfer_gpu_allocated_bytes 3221225472\n"), "{t}");
        assert!(t.contains("(0 on CPU)"), "{t}");
        assert!(!t.contains("0 off CUDA"), "{t}");
        // Off Metal both new series render as 0 (stable scrapes).
        let cpu = gpu_memory_gauge_text(0, 0, 0);
        assert!(cpu.contains("crabinfer_gpu_working_set_bytes 0\n"));
        assert!(cpu.contains("crabinfer_gpu_allocated_bytes 0\n"));
    }
}

#[cfg(test)]
mod lifecycle_metrics_tests {
    use super::lifecycle_metrics_text;
    use crate::engine_slot::{EngineLoader, EngineSlot, LoadedEngine, SlotOptions};

    struct NoLoad;
    impl EngineLoader for NoLoad {
        fn load(&self, _: &crate::ServerConfig) -> Result<LoadedEngine, String> {
            Err("no".into())
        }
    }

    #[test]
    fn lifecycle_metrics_unloaded_shape() {
        let slot = EngineSlot::new(crate::ServerConfig::default(), SlotOptions::default(), std::sync::Arc::new(NoLoad));
        let t = lifecycle_metrics_text(&slot);
        for line in [
            "crabinfer_model_loaded 0\n",
            "crabinfer_model_state{state=\"unloaded\"} 1\n",
            "crabinfer_model_state{state=\"ready\"} 0\n",
            "crabinfer_model_loads_total 0\n",
            "crabinfer_model_unloads_total{reason=\"api\"} 0\n",
            "crabinfer_model_unloads_total{reason=\"idle\"} 0\n",
            "crabinfer_model_unloads_total{reason=\"shutdown\"} 0\n",
            "crabinfer_engines_live 0\n",
            "crabinfer_release_gate{gate=\"context_inactive\"} 1\n",
            "crabinfer_release_gate_ok 1\n",
            "crabinfer_active_requests 0\n",
        ] {
            assert!(t.contains(line), "missing {line:?}\n{t}");
        }
        for name in ["crabinfer_model_load_seconds", "crabinfer_model_teardown_seconds", "crabinfer_engines_live_process"] {
            assert!(t.contains(&format!("# TYPE {name} gauge\n")), "{name}");
        }
        assert_eq!(t.matches("crabinfer_model_state{").count(), 5);
    }
}
