//! 10-cycle in-process CUDA load/unload test under the release gate in force
//! (17-05, OPS-02 / OPS-03). Three scenarios on the GPU, each started with
//! `--lazy`: dense (tiny_llama), Phase 14 expert offload (offload fixture) and
//! the Phase 16 host KV tier (tiny_llama with a small GPU KV pool so prefix
//! blocks demote to the host tier). Every cycle is POST /load, one greedy
//! chat, POST /unload through the real router; after each unload the test
//! samples the CUDA primary-context probe (via /metrics), this PID's VRAM in
//! `nvidia-smi --query-compute-apps` and the pinned-bytes accountant, and
//! evaluates `lifecycle::evaluate_gate(RELEASE_GATE, ..)`.
//!
//! Run under the GPU flock with `CRABINFER_EXPECT_GATE` (A|B) from 17-01-SUMMARY.md.
#![cfg(feature = "cuda")]

mod common;
#[path = "common/offload.rs"]
mod offload_common;

use std::sync::Arc;
use std::time::Instant;

use axum::http::StatusCode;
use common::{get_json, get_text, metric, metric_sum, post_admin, post_json, try_metric};
use crabinfer_core::serving::lifecycle::{self, evaluate_gate, GateSample, ReleaseGate, RELEASE_GATE};
use crabinfer_core::serving::testing::tiny_llama;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, ServerConfig};
use serde_json::{json, Value};

const CYCLES: usize = 10;
const JSON_CT: Option<&str> = Some("application/json");

fn pinned() -> u64 {
    crabinfer_core::serving::swap::PinnedAccountant::global().bytes()
}

/// This process's VRAM in nvidia-smi compute-apps (None = not listed).
fn proc_vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .expect("nvidia-smi");
    let me = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let mut it = l.split(',').map(str::trim);
        (it.next() == Some(me.as_str())).then(|| it.next().and_then(|v| v.parse().ok()).unwrap_or(0))
    })
}

async fn metrics(st: &Arc<AppState>) -> String {
    let (s, t) = get_text(st, "/metrics").await;
    assert_eq!(s, StatusCode::OK);
    t
}

fn gate_letter(g: ReleaseGate) -> &'static str {
    match g {
        ReleaseGate::ContextInactive => "A",
        ReleaseGate::Fallback => "B",
    }
}

fn dense_config(dir: &std::path::Path, f: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    tiny_llama::write_tiny_llama(dir).expect("tiny_llama fixture");
    let mut c = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: false,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        dtype: "f32".into(),
        spec: Some("off".into()),
        lazy: true,
        ..ServerConfig::default()
    };
    f(&mut c);
    c
}

/// Extra per-scenario work while loaded and checks after each unload.
struct Hooks {
    /// Runs after the cycle's chat while loaded (e.g. flood the host tier).
    while_loaded: Box<dyn Fn(Arc<AppState>) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>>,
    /// Series to read after each unload, each with the value it must return to.
    back_to: Vec<(String, f64)>,
    /// Series that must have been > 0 at least once while loaded.
    seen_loaded: Vec<String>,
}

fn no_hooks() -> Hooks {
    Hooks { while_loaded: Box::new(|_| Box::pin(async {})), back_to: vec![], seen_loaded: vec![] }
}

/// Sum of all `name{...}` lines (0 when absent, e.g. while unloaded).
fn series(t: &str, name: &str) -> f64 {
    if name.contains('{') {
        try_metric(t, name).unwrap_or(0.0)
    } else {
        metric_sum(t, name)
    }
}

async fn run_scenario(name: &str, cfg: ServerConfig, hooks: Hooks) -> Value {
    let b0 = pinned();
    let st = build_state(&cfg).unwrap_or_else(|e| panic!("{name}: build_state: {e}"));
    let t = metrics(&st).await;
    assert_eq!(
        metric(&t, "crabinfer_cuda_context_active"),
        0.0,
        "{name}: a --lazy server starts without a CUDA context"
    );
    assert_eq!(lifecycle::cuda_primary_ctx_active(0), Some(false), "{name}: lazy start created a context");
    assert_eq!(metric(&t, "crabinfer_model_loads_total"), 0.0);
    assert!(proc_vram_mib().is_none(), "{name}: PID listed by nvidia-smi before the first load");
    let gate_line = format!("crabinfer_release_gate{{gate=\"{}\"}}", RELEASE_GATE.name());
    assert_eq!(metric(&t, &gate_line), 1.0, "{name}: /metrics gate != RELEASE_GATE\n{t}");
    let base: Vec<f64> = hooks.back_to.iter().map(|(s, _)| series(&t, s)).collect();
    for ((s, want), got) in hooks.back_to.iter().zip(&base) {
        assert_eq!(*got, *want, "{name}: {s} before the first load");
    }

    let mut samples = Vec::new();
    let mut cycles = Vec::new();
    let mut seen = vec![false; hooks.seen_loaded.len()];
    for cycle in 1..=CYCLES {
        let (s, v) = post_admin(&st, "/load", None, JSON_CT).await;
        assert_eq!(s, StatusCode::OK, "{name} cycle {cycle}: /load {v}");
        let load_s = v["load_seconds"].as_f64().unwrap_or(0.0);
        let (s, v) = post_json(
            &st,
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role": "user", "content": format!("cycle {cycle} hello")}],
                   "max_tokens": 8, "temperature": 0}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name} cycle {cycle}: chat {v}");
        assert!(v["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0, "{name} cycle {cycle}: no tokens {v}");
        assert!(v["choices"][0]["message"]["content"].is_string(), "{v}");
        // /v1/responses (17-06) holds its own lease: the unload below must still reach the gate.
        let (s, v) = post_json(
            &st,
            "/v1/responses",
            json!({"model": st.model_id(), "input": format!("cycle {cycle} hi"), "max_output_tokens": 8}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name} cycle {cycle}: responses {v}");
        assert!(v["output"].is_array(), "{name} cycle {cycle}: responses {v}");
        (hooks.while_loaded)(st.clone()).await;
        let t = metrics(&st).await;
        assert_eq!(metric(&t, "crabinfer_model_loaded"), 1.0);
        assert_eq!(metric(&t, "crabinfer_cuda_context_active"), 1.0, "{name}: loaded on CUDA");
        let vram_loaded = proc_vram_mib();
        let pinned_loaded = pinned();
        for (i, s) in hooks.seen_loaded.iter().enumerate() {
            seen[i] |= series(&t, s) > 0.0;
        }

        let t0 = Instant::now();
        let (s, v) = post_admin(&st, "/unload", None, JSON_CT).await;
        assert_eq!(s, StatusCode::OK, "{name} cycle {cycle}: /unload {v}");
        assert_eq!(v["gate_ok"], true, "{name} cycle {cycle}: {v}");
        let unload_wall = t0.elapsed().as_secs_f64();
        let t = metrics(&st).await;
        assert_eq!(metric(&t, "crabinfer_engines_live"), 0.0, "{name} cycle {cycle}");
        assert_eq!(metric(&t, "crabinfer_model_loaded"), 0.0);
        for ((s, want), _) in hooks.back_to.iter().zip(&base) {
            assert_eq!(series(&t, s), *want, "{name} cycle {cycle}: {s} after unload\n{t}");
        }
        let ctx = try_metric(&t, "crabinfer_cuda_context_active").map(|v| v != 0.0);
        let sample = GateSample { cycle, ctx_active: ctx, proc_vram_mib: proc_vram_mib(), pinned_bytes: pinned() };
        assert_eq!(metric(&t, "crabinfer_pinned_host_bytes"), sample.pinned_bytes as f64);
        cycles.push(json!({
            "cycle": cycle,
            "load_seconds": load_s,
            "teardown_seconds": v["teardown_seconds"],
            "unload_wall_seconds": unload_wall,
            "proc_vram_loaded_mib": vram_loaded,
            "pinned_loaded_bytes": pinned_loaded,
            "ctx_active": sample.ctx_active,
            "proc_vram_mib": sample.proc_vram_mib,
            "pinned_bytes": sample.pinned_bytes,
        }));
        samples.push(sample);
    }
    for (i, s) in hooks.seen_loaded.iter().enumerate() {
        assert!(seen[i], "{name}: {s} never > 0 while loaded (the scenario did not exercise it)");
    }
    let verdict = evaluate_gate(RELEASE_GATE, b0, &samples);
    let t = metrics(&st).await;
    let out = json!({
        "scenario": name,
        "gate": gate_letter(RELEASE_GATE),
        "gate_name": RELEASE_GATE.name(),
        "b0_pinned": b0,
        "loads_total": metric(&t, "crabinfer_model_loads_total"),
        "unloads_api": metric(&t, "crabinfer_model_unloads_total{reason=\"api\"}"),
        "cycles": cycles,
        "verdict": if verdict.ok { "PASS" } else { "FAIL" },
        "partial": verdict.partial,
        "reasons": verdict.reasons,
    });
    println!("LIFECYCLE_CUDA {out}");
    assert!(verdict.ok, "{name}: gate {} failed: {:?}", RELEASE_GATE.name(), verdict.reasons);
    assert_eq!(metric(&t, "crabinfer_model_loads_total"), CYCLES as f64);
    let (_, h) = get_json(&st, "/health").await;
    assert_eq!(h["state"], "unloaded");
    drop(st);
    out
}

// covers: OPS-02, OPS-03
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cuda_lifecycle_ten_cycles() {
    if lifecycle::cuda_primary_ctx_active(0).is_none() {
        panic!("no CUDA device: this binary only runs on the GPU");
    }
    // Preflight: the gate in force matches 17-01-SUMMARY (CRABINFER_EXPECT_GATE).
    let expect = std::env::var("CRABINFER_EXPECT_GATE").expect("CRABINFER_EXPECT_GATE (A|B) from 17-01-SUMMARY.md");
    assert_eq!(expect.trim(), gate_letter(RELEASE_GATE), "RELEASE_GATE differs from 17-01-SUMMARY's GATE line");

    // Dense.
    let dir = tempfile::tempdir().unwrap();
    run_scenario("dense", dense_config(dir.path(), |_| {}), no_hooks()).await;

    // Phase 14 expert offload.
    {
        use offload_common::{fixture, offload_config, OffloadFixture};
        let (dir, _info) = fixture(OffloadFixture::Default);
        let cfg = offload_config(dir.path(), |c| {
            c.lazy = true;
            c.host_ram_floor_mib = 0;
            // Pin the arena, so pinned host RAM is really allocated and must return.
            c.expert_pin_gib = Some(1.0);
        });
        let hooks = Hooks {
            while_loaded: Box::new(|_| Box::pin(async {})),
            back_to: vec![
                ("crabinfer_expert_arena_bytes".into(), 0.0),
                ("crabinfer_expert_arena_pinned_bytes".into(), 0.0),
                ("crabinfer_host_ram_reserved_bytes{consumer=\"expert_arena\"}".into(), 0.0),
            ],
            seen_loaded: vec![
                "crabinfer_expert_arena_bytes".into(),
                "crabinfer_expert_arena_pinned_bytes".into(),
                "crabinfer_pinned_host_bytes".into(),
                "crabinfer_host_ram_reserved_bytes{consumer=\"expert_arena\"}".into(),
            ],
        };
        run_scenario("offload", cfg, hooks).await;
    }

    // Phase 16 host KV tier: 24 GPU KV blocks, so prefix blocks demote.
    {
        let dir = tempfile::tempdir().unwrap();
        let bpb = {
            let mut c = dense_config(dir.path(), |_| {});
            c.lazy = false;
            let probe = build_state(&c).expect("probe");
            let bpb = metric(&metrics(&probe).await, "crabinfer_kv_bytes_per_block") as u64;
            assert_eq!(post_admin(&probe, "/unload", None, JSON_CT).await.0, StatusCode::OK);
            bpb
        };
        assert!(bpb > 0);
        let cfg = dense_config(dir.path(), |c| {
            c.host_kv_cache_mib = Some("8".into());
            c.host_ram_floor_mib = 0;
            c.kv_cache_memory_bytes = Some(24 * bpb);
        });
        let hooks = Hooks {
            while_loaded: Box::new(|st| {
                Box::pin(async move {
                    for seed in ["flood one jumps the queue ", "flood two packs the boxes ", "flood three judges vows ", "flood four "] {
                        let prompt: String = seed.repeat(8).chars().take(120).collect();
                        let (s, v) = post_json(
                            &st,
                            "/v1/completions",
                            json!({"model": "x", "prompt": prompt, "max_tokens": 2, "temperature": 0}),
                        )
                        .await;
                        assert_eq!(s, StatusCode::OK, "{v}");
                    }
                })
            }),
            back_to: vec![("crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"}".into(), 0.0)],
            seen_loaded: vec!["crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"}".into()],
        };
        run_scenario("host_tier", cfg, hooks).await;
    }
}
