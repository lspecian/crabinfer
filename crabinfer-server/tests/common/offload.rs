//! Shared helpers for the expert-offload HTTP e2e tests (Phase 14).
//!
//! Include with `#[path = "common/offload.rs"] mod offload_common;`. Later
//! offload e2e files (14-06/07/08) reuse it read-only.
//!
//! Every request goes through the real router in-process
//! (`tower::ServiceExt::oneshot`); no network, no downloads. The device is
//! CUDA when the crate is built with `--features cuda`, else the CPU.
#![allow(dead_code)]

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
pub use crabinfer_core::serving::testing::offload_fixtures::{OffloadFixture, OffloadFixtureInfo};
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

/// True when the tests run on the GPU (`--features cuda`).
pub const ON_CUDA: bool = cfg!(feature = "cuda");

/// Pinned KV budget for every offload test, so the KV pool does not absorb
/// (or hide) VRAM freed by the expert cache.
pub const KV_BYTES: u64 = 16 << 20;

/// Serializes the offload tests of one binary: they read process-wide
/// counters (pinned bytes, host-RAM reservations) and, on CUDA, measure VRAM.
pub fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Write an offload fixture into a fresh temp dir.
pub fn fixture(spec: OffloadFixture) -> (tempfile::TempDir, OffloadFixtureInfo) {
    let dir = tempfile::tempdir().expect("tempdir");
    let info = crabinfer_core::serving::testing::offload_fixtures::write_offload_fixture(dir.path(), spec)
        .expect("write offload fixture");
    (dir, info)
}

/// Rewrite `max_position_embeddings` in the fixture's config.json (to test
/// context defaults above the fixture's 1024 positions).
pub fn set_max_position_embeddings(dir: &Path, n: usize) {
    let p = dir.join("config.json");
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    v["max_position_embeddings"] = json!(n);
    std::fs::write(&p, v.to_string()).unwrap();
}

/// Bytes of one routed expert in the Q4_0 arena.
pub fn expert_bytes(info: &OffloadFixtureInfo) -> u64 {
    info.expert_shape.expert_bytes() as u64
}

/// Number of MoE layers in the fixture.
pub fn moe_layers(info: &OffloadFixtureInfo) -> usize {
    (0..info.params.num_layers).filter(|&i| info.params.is_moe_layer(i)).count()
}

/// Serving config with expert offload on: eager, 1 worker, block 16,
/// max_num_seqs 4, 256 batched tokens, pinned KV, 2 CPU expert threads,
/// 4 cache slots per layer. `f` customizes it.
pub fn offload_config(dir: &Path, f: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    let mut cfg = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: !ON_CUDA,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        kv_cache_memory_bytes: Some(KV_BYTES),
        spec: Some("off".to_string()),
        expert_offload: true,
        expert_cache_slots: Some(4),
        expert_cpu_threads: Some(2),
        // Fixture arenas are tiny; the 4 GiB default floor makes hosted
        // runners (about 4 GiB available) refuse to load them.
        host_ram_floor_mib: 256,
        ..ServerConfig::default()
    };
    f(&mut cfg);
    cfg
}

pub fn state(cfg: &ServerConfig) -> Arc<AppState> {
    build_state(cfg).unwrap_or_else(|e| panic!("build_state: {e}"))
}

pub async fn post_json(state: &Arc<AppState>, path: &str, body: Value) -> (StatusCode, Value) {
    let app = routes::create_router(state.clone());
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let v = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    (status, v)
}

/// One greedy chat completion. Panics unless HTTP 200 with string content and
/// finish_reason stop/length. Returns (content, finish_reason).
pub async fn chat(state: &Arc<AppState>, prompt: &str, max_tokens: usize) -> (String, String) {
    let (status, body) = post_json(
        state,
        "/v1/chat/completions",
        json!({
            "model": "x",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "chat: {body}");
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("no content: {body}"))
        .to_string();
    let finish = body["choices"][0]["finish_reason"].as_str().unwrap_or("").to_string();
    assert!(finish == "stop" || finish == "length", "finish_reason {finish:?}: {body}");
    (content, finish)
}

pub async fn metrics_text(state: &Arc<AppState>) -> String {
    let app = routes::create_router(state.clone());
    let req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1 << 24).await.unwrap();
    String::from_utf8_lossy(&bytes).to_string()
}

/// Value of the unlabelled (or exactly-labelled) series `name`, or None.
pub fn try_metric(text: &str, name: &str) -> Option<f64> {
    text.lines().filter(|l| !l.starts_with('#')).find_map(|l| {
        let (k, v) = l.rsplit_once(' ')?;
        (k == name).then(|| v.parse().ok()).flatten()
    })
}

/// Like [`try_metric`] but panics when the series is missing.
pub fn metric(text: &str, name: &str) -> f64 {
    try_metric(text, name).unwrap_or_else(|| panic!("metric {name} missing from /metrics:\n{text}"))
}

/// Scrape /metrics and read one series.
pub async fn scrape(state: &Arc<AppState>, name: &str) -> f64 {
    metric(&metrics_text(state).await, name)
}

/// Free device memory (CUDA only).
pub fn free_vram() -> Option<u64> {
    crabinfer_core::serving::gpu_memory::query_gpu_memory_info().map(|i| i.free_bytes as u64)
}

/// Drop `state` and wait (up to 30 s) until every engine thread has dropped
/// its model, so the arena, pinned memory and slot cache are released.
pub fn drop_and_wait(state: Arc<AppState>) {
    let slot = state.slot.clone();
    let live = slot.as_ref().and_then(|s| s.peek(|e| e.pool.live_tokens())).unwrap_or_default();
    if let Some(s) = slot.as_ref() {
        s.peek(|e| e.pool.shutdown());
        assert_eq!(s.active(), 0, "a lease is still held");
    }
    drop(slot);
    assert_eq!(Arc::strong_count(&state), 1, "AppState still shared");
    drop(state);
    let t0 = std::time::Instant::now();
    while live.iter().any(|w| w.strong_count() > 0) {
        assert!(t0.elapsed() < std::time::Duration::from_secs(30), "engine did not exit");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Run `#[ignore]` test `name` of this binary in a child process (fresh CUDA
/// context; nothing else allocated) with `envs`, and return its stdout.
/// Panics unless exactly one test passed.
pub fn run_child(name: &str, envs: &[(&str, String)]) -> String {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args([name, "--exact", "--ignored", "--test-threads=1", "--nocapture"]);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child {name} failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("test result: ok. 1 passed"), "child {name} ran no test:\n{stdout}");
    stdout
}

/// `key=value` pairs printed by a child after `tag`.
pub fn child_values(stdout: &str, tag: &str) -> std::collections::HashMap<String, f64> {
    // `--nocapture` output can share a line with "test <name> ... ".
    let line = stdout
        .lines()
        .find_map(|l| l.find(tag).map(|i| &l[i + tag.len()..]))
        .unwrap_or_else(|| panic!("no {tag} line in child output:\n{stdout}"));
    line
        .split_whitespace()
        .filter_map(|kv| {
            let (k, v) = kv.split_once('=')?;
            Some((k.to_string(), v.parse().ok()?))
        })
        .collect()
}
