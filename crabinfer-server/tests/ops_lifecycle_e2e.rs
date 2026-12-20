//! HTTP lifecycle acceptance (17-11): /load, /unload (409/wait), the admin
//! guard, state reporting in /health, /ready and /v1/models, lifecycle
//! metrics, counters across reloads, and teardown of host reservations.
//! CPU tiny-MoE fixture, in-process router, no network. With the `cuda`
//! feature one more test unloads a CUDA engine and checks the release gate.

mod common;

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use common::{get_json, get_text, metric, metric_sum, post_admin, post_json, start_held_stream, try_metric};
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, ServerConfig};
use serde_json::{json, Value};

const JSON_CT: Option<&str> = Some("application/json");

/// Tests in this binary run one at a time (process-wide engine counters and
/// the CUDA context are shared).
fn serial() -> MutexGuard<'static, ()> {
    static M: Mutex<()> = Mutex::new(());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

fn config(dir: &std::path::Path, f: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    write_tiny_moe(dir).expect("write fixture");
    let mut c = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        spec: Some("off".into()),
        ..ServerConfig::default()
    };
    f(&mut c);
    c
}

fn fixture_state(dir: &std::path::Path, f: impl FnOnce(&mut ServerConfig)) -> Arc<AppState> {
    build_state(&config(dir, f)).unwrap_or_else(|e| panic!("build_state: {e}"))
}

fn chat_body(content: &str, max_tokens: u32, stream: bool) -> Value {
    json!({"model": "x", "messages": [{"role": "user", "content": content}],
           "max_tokens": max_tokens, "temperature": 0, "stream": stream})
}

async fn chat(state: &Arc<AppState>, content: &str) -> (StatusCode, Value) {
    post_json(state, "/v1/chat/completions", chat_body(content, 4, false)).await
}

async fn metrics(state: &Arc<AppState>) -> String {
    let (s, t) = get_text(state, "/metrics").await;
    assert_eq!(s, StatusCode::OK);
    t
}

async fn unload(state: &Arc<AppState>, query: &str) -> (StatusCode, Value) {
    post_admin(state, &format!("/unload{query}"), None, JSON_CT).await
}

async fn load(state: &Arc<AppState>) -> (StatusCode, Value) {
    post_admin(state, "/load", None, JSON_CT).await
}

// covers: OPS-01, OPS-02
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn load_unload() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});
    assert_eq!(chat(&st, "hello").await.0, StatusCode::OK);

    let (s, v) = unload(&st, "").await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "unloaded");
    assert_eq!(v["already_unloaded"], false);
    assert_eq!(v["engines_live"], 0);
    assert_eq!(v["gate"], "context_inactive");
    assert_eq!(v["gate_ok"], true, "{v}");
    assert!(v["teardown_seconds"].as_f64().unwrap() >= 0.0);

    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_model_loaded"), 0.0);
    assert_eq!(metric(&t, "crabinfer_engines_live"), 0.0);
    assert_eq!(metric(&t, "crabinfer_model_unloads_total{reason=\"api\"}"), 1.0);
    assert_eq!(metric(&t, "crabinfer_release_gate_ok"), 1.0);

    let (s, v) = load(&st).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "loaded");
    assert_eq!(v["already_loaded"], false);
    assert_eq!(v["model"], st.model_id());
    assert!(v["load_seconds"].as_f64().unwrap() > 0.0);
    let (s, v) = load(&st).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["already_loaded"], true);
    assert_eq!(chat(&st, "hello again").await.0, StatusCode::OK);
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_model_loaded"), 1.0);
    assert_eq!(metric(&t, "crabinfer_model_loads_total"), 2.0);
    assert_eq!(metric(&t, "crabinfer_engines_live"), 1.0);
}

// covers: OPS-01
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unload_409_while_streaming() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});
    let (s, body) = start_held_stream(&st, chat_body("stream me", 8, true)).await;
    assert_eq!(s, StatusCode::OK);

    let (s, v) = unload(&st, "").await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["type"], "conflict");
    assert_eq!(v["error"]["message"], "1 request(s) active");
    assert_eq!(v["error"]["code"], 409);
    let (_, h) = get_json(&st, "/health").await;
    assert_eq!(h["active_requests"], 1, "{h}");
    assert_eq!(h["state"], "ready");
    assert_eq!(metric(&metrics(&st).await, "crabinfer_active_requests"), 1.0);

    drop(body);
    let (s, v) = unload(&st, "").await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["engines_live"], 0);
}

// covers: OPS-01
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unload_wait() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});

    // wait=5: succeeds once the held body is dropped.
    let (_, body) = start_held_stream(&st, chat_body("wait for me", 8, true)).await;
    let st2 = st.clone();
    let t0 = Instant::now();
    let un = tokio::spawn(async move { unload(&st2, "?wait=5").await });
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!un.is_finished(), "unload waits for the active request");
    drop(body);
    let (s, v) = un.await.unwrap();
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert_eq!(v["already_unloaded"], false);

    // wait=1 with a body held for 3 s: 409, still ready.
    assert_eq!(load(&st).await.0, StatusCode::OK);
    let (_, body) = start_held_stream(&st, chat_body("hold me", 8, true)).await;
    let holder = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(3)).await;
        drop(body);
    });
    let t0 = Instant::now();
    let (s, v) = unload(&st, "?wait=1").await;
    assert_eq!(s, StatusCode::CONFLICT, "{v}");
    assert!(t0.elapsed() >= Duration::from_secs(1));
    assert_eq!(v["error"]["message"], "1 request(s) active");
    let (_, h) = get_json(&st, "/health").await;
    assert_eq!(h["state"], "ready", "{h}");
    assert_eq!(h["loaded"], true);
    holder.await.unwrap();
    assert_eq!(chat(&st, "still serving").await.0, StatusCode::OK);
}

// covers: OPS-01
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_flight() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});
    assert_eq!(unload(&st, "").await.0, StatusCode::OK);
    let loads0 = metric(&metrics(&st).await, "crabinfer_model_loads_total");

    let mut tasks = Vec::new();
    for i in 0..4 {
        let st = st.clone();
        tasks.push(tokio::spawn(async move { chat(&st, &format!("concurrent {i}")).await }));
    }
    for t in tasks {
        let (s, v) = t.await.unwrap();
        assert_eq!(s, StatusCode::OK, "{v}");
    }
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_model_loads_total"), loads0 + 1.0, "exactly one load");
    assert_eq!(metric(&t, "crabinfer_model_loaded"), 1.0);
}

// covers: OPS-01
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admin_guard_http() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});
    for path in ["/load", "/unload"] {
        let (s, v) = post_admin(&st, path, Some("http://evil.example"), JSON_CT).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{path} {v}");
        assert_eq!(v["error"]["type"], "forbidden");
        let (s, _) = post_admin(&st, path, Some("null"), JSON_CT).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{path} Origin: null");
        let (s, _) = post_admin(&st, path, None, Some("text/plain")).await;
        assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{path}");
    }
    assert_eq!(metric(&metrics(&st).await, "crabinfer_model_loaded"), 1.0, "refused requests changed nothing");
    let (s, v) = post_admin(&st, "/load", Some("http://localhost:3000"), JSON_CT).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (s, v) = post_admin(&st, "/unload", Some("http://localhost:3000"), JSON_CT).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (s, v) = post_admin(&st, "/load", None, JSON_CT).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (s, v) = post_admin(&st, "/unload", None, JSON_CT).await;
    assert_eq!(s, StatusCode::OK, "{v}");

    // Legacy (non-serving) mode.
    let legacy = Arc::new(AppState {
        engine: None,
        inference_lock: tokio::sync::Mutex::new(()),
        slot: None,
        static_meta: std::sync::RwLock::new(None),
        created_at: 0,
        metrics: crabinfer_server::state::ServerMetrics::new(),
        chat_template: None,
        normalize_agent_headers: true,
        request_timeout: None,
        host_ram: crabinfer_core::serving::host_ram::HostRamAccountant::shared(0, None),
        system_prefix: crabinfer_server::system_prefix::SystemPrefixCache::new(false),
    });
    for path in ["/load", "/unload"] {
        let (s, v) = post_admin(&legacy, path, None, JSON_CT).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{path} {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("requires --serving"), "{v}");
    }
}

// covers: OPS-04
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn state_reporting() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});

    let (s, h) = get_json(&st, "/health").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h["loaded"], true, "{h}");
    assert_eq!(h["state"], "ready");
    assert_eq!(h["active_requests"], 0);
    assert!(h["last_error"].is_null());
    assert_eq!(h["lazy"], false);
    assert!(h.get("kv_cache_blocks_total").is_some(), "KV fields when ready: {h}");
    assert_eq!(get_text(&st, "/ready").await.0, StatusCode::OK);
    let (_, m) = get_json(&st, "/v1/models").await;
    let m0 = m["data"][0].clone();
    assert_eq!(m0["status"], "loaded", "{m}");
    assert_eq!(m0["loaded"], true);
    let max_len = m0["max_model_len"].as_u64().unwrap();
    assert!(max_len > 0);
    let id = m0["id"].as_str().unwrap().to_string();

    assert_eq!(unload(&st, "").await.0, StatusCode::OK);
    let (s, h) = get_json(&st, "/health").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h["loaded"], false, "{h}");
    assert_eq!(h["state"], "unloaded");
    assert_eq!(h["model"], id);
    assert!(h.get("kv_cache_blocks_total").is_none(), "no KV fields while unloaded: {h}");
    assert_eq!(get_text(&st, "/ready").await.0, StatusCode::OK, "unloaded with auto-load can serve");
    let (_, m) = get_json(&st, "/v1/models").await;
    let m1 = &m["data"][0];
    assert_eq!(m1["id"], id.as_str());
    assert_eq!(m1["status"], "unloaded");
    assert_eq!(m1["loaded"], false);
    assert_eq!(m1["max_model_len"].as_u64().unwrap(), max_len);
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_model_state{state=\"unloaded\"}"), 1.0);
    assert_eq!(metric(&t, "crabinfer_model_state{state=\"ready\"}"), 0.0);
    assert_eq!(metric(&t, "crabinfer_active_requests"), 0.0);
    assert!(try_metric(&t, "crabinfer_kv_cache_blocks_total").is_none(), "no engine series while unloaded");
    // Tokenize uses the resident tokenizer: no load.
    let (s, v) = post_json(&st, "/v1/tokenize", json!({"model": "x", "prompt": "abc"})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(metric(&metrics(&st).await, "crabinfer_model_loaded"), 0.0, "tokenize did not load");
}

/// Prefix-cache admissions (hits + misses) and hits from /metrics.
fn prefix(t: &str) -> (f64, f64) {
    let hits = metric(t, "crabinfer_prefix_cache_hits_total");
    (hits + metric(t, "crabinfer_prefix_cache_misses_total"), hits)
}

// covers: OPS-02, OPS-04
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn counters_survive_reload() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});
    let prompt = "abcdefghijklmnopqrstuvwxyz abcdefghijklmnopqrstuvwxyz abcdefghij";
    assert_eq!(chat(&st, prompt).await.0, StatusCode::OK);
    assert_eq!(chat(&st, prompt).await.0, StatusCode::OK);
    let t = metrics(&st).await;
    let (seqs0, hits0) = prefix(&t);
    assert!(hits0 >= 1.0, "second identical prompt hits the prefix cache\n{t}");
    let moe0 = metric(&t, "crabinfer_moe_steps_total");
    assert!(moe0 > 0.0);

    assert_eq!(unload(&st, "").await.0, StatusCode::OK);
    assert_eq!(load(&st).await.0, StatusCode::OK);
    let t = metrics(&st).await;
    let (seqs1, hits1) = prefix(&t);
    assert!(seqs1 >= seqs0 && hits1 >= hits0, "monotonic across reload: {seqs0}/{hits0} -> {seqs1}/{hits1}");
    assert!(metric(&t, "crabinfer_moe_steps_total") >= moe0);

    assert_eq!(chat(&st, prompt).await.0, StatusCode::OK);
    let t = metrics(&st).await;
    let (seqs2, hits2) = prefix(&t);
    assert!(seqs2 > seqs1, "the new request counts on top of the retired ones");
    assert!(hits2 >= hits1);
    assert!(metric(&t, "crabinfer_moe_steps_total") > moe0);
}

// covers: OPS-02
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn teardown_returns_host_reservations() {
    let _g = serial();
    let pinned = || crabinfer_core::serving::swap::PinnedAccountant::global().bytes();
    let pinned0 = pinned();
    let dir = tempfile::tempdir().unwrap();
    // Size the GPU KV pool to 24 blocks so prefix blocks get evicted and
    // demoted into the host KV tier, which then reserves from this server's
    // accountant (the tier grows on demand).
    let bpb = {
        let probe = fixture_state(dir.path(), |_| {});
        let bpb = metric(&metrics(&probe).await, "crabinfer_kv_bytes_per_block") as u64;
        assert_eq!(unload(&probe, "").await.0, StatusCode::OK);
        bpb
    };
    let st = fixture_state(dir.path(), |c| {
        c.host_kv_cache_mib = Some("8".into());
        c.host_ram_floor_mib = 0;
        c.kv_cache_memory_bytes = Some(24 * bpb);
    });
    let flood = |st: Arc<AppState>| async move {
        for seed in ["flood one jumps the queue ", "flood two packs the boxes ", "flood three judges vows ", "flood four "] {
            let prompt: String = seed.repeat(8).chars().take(120).collect();
            let (s, v) = post_json(&st, "/v1/completions", json!({"model": "x", "prompt": prompt, "max_tokens": 2, "temperature": 0})).await;
            assert_eq!(s, StatusCode::OK, "{v}");
        }
    };
    flood(st.clone()).await;
    let t = metrics(&st).await;
    let reserved_loaded = metric_sum(&t, "crabinfer_host_ram_reserved_bytes");
    assert!(reserved_loaded > 0.0, "the host tier holds a reservation while loaded\n{t}");

    assert_eq!(unload(&st, "").await.0, StatusCode::OK);
    let t = metrics(&st).await;
    // Before the first load this AppState's accountant had nothing reserved.
    assert_eq!(metric_sum(&t, "crabinfer_host_ram_reserved_bytes"), 0.0, "{t}");
    assert_eq!(metric(&t, "crabinfer_pinned_host_bytes"), pinned0 as f64);
    assert_eq!(pinned(), pinned0);

    // Reload and refill reserves again; a second unload returns it again.
    assert_eq!(load(&st).await.0, StatusCode::OK);
    flood(st.clone()).await;
    assert!(metric_sum(&metrics(&st).await, "crabinfer_host_ram_reserved_bytes") > 0.0);
    assert_eq!(unload(&st, "").await.0, StatusCode::OK);
    assert_eq!(metric_sum(&metrics(&st).await, "crabinfer_host_ram_reserved_bytes"), 0.0);
}

// covers: OPS-04
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn messages_running_count_returns_to_zero() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |_| {});
    let body = |stream: bool| {
        json!({"model": "x", "max_tokens": 4, "stream": stream,
               "messages": [{"role": "user", "content": "hello"}]})
    };
    let (s, v) = post_json(&st, "/v1/messages", body(false)).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let (s, _) = post_json(&st, "/v1/messages", body(true)).await;
    assert_eq!(s, StatusCode::OK);
    // The streaming producer task ends right after the body is read.
    let t0 = Instant::now();
    loop {
        let t = metrics(&st).await;
        if metric(&t, "crabinfer_requests_running") == 0.0 {
            assert_eq!(metric(&t, "crabinfer_active_requests"), 0.0);
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "requests_running stuck after /v1/messages\n{t}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// CUDA build: unload a CUDA engine through the HTTP path and check Gate A
/// (primary context inactive, no engine alive, pinned back to the start).
// covers: OPS-02
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cuda_unload_releases_context() {
    use crabinfer_core::serving::lifecycle::cuda_primary_ctx_active;
    let _g = serial();
    if cuda_primary_ctx_active(0).is_none() {
        eprintln!("cuda_unload_releases_context: no CUDA device");
        return;
    }
    let pinned0 = crabinfer_core::serving::swap::PinnedAccountant::global().bytes();
    let dir = tempfile::tempdir().unwrap();
    let st = fixture_state(dir.path(), |c| {
        c.cpu = false;
        c.dtype = "f32".into();
    });
    assert_eq!(cuda_primary_ctx_active(0), Some(true));
    for cycle in 0..2 {
        let (s, v) = chat(&st, "on the gpu").await;
        assert_eq!(s, StatusCode::OK, "cycle {cycle}: {v}");
        let (s, v) = unload(&st, "").await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["gate_ok"], true, "cycle {cycle}: {v}");
        assert_eq!(v["cuda_context_active"], false, "cycle {cycle}: {v}");
        assert_eq!(v["engines_live"], 0);
        assert_eq!(v["pinned_host_bytes"].as_u64().unwrap(), pinned0);
        let t = metrics(&st).await;
        assert_eq!(metric(&t, "crabinfer_cuda_context_active"), 0.0, "metrics read the probe without creating a context");
        assert_eq!(cuda_primary_ctx_active(0), Some(false), "/metrics created no context");
        assert_eq!(load(&st).await.0, StatusCode::OK);
    }
    assert_eq!(chat(&st, "after reloads").await.0, StatusCode::OK);
    assert_eq!(unload(&st, "").await.0, StatusCode::OK);
}

// ── lazy / idle (17-10) ──
