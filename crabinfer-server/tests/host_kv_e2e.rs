//! HTTP acceptance tests for the host KV tier (16-05: HKV-01, HKV-02,
//! HKV-03, HKV-05; 16-06 appends HKV-04 at the end).
//!
//! Every request goes through the real router in-process. The CPU tests use
//! the tiny dense Llama fixture with a pinned 24-block KV pool, so a prompt A
//! followed by B and C is evicted from the GPU pool and demoted to the host
//! tier; A again restores from the host. Each test builds its own AppState
//! (and so its own host RAM accountant); none touches process globals except
//! the CUDA test, which reads the global pinned gauge under the GPU lock
//! (`flock /tmp/crabinfer-gpu.lock`).

mod common;
#[path = "common/offload.rs"]
mod offload_common;

use std::path::Path;
use std::sync::Arc;

use axum::http::StatusCode;
use candle_core::DType;
use common::{get_text, metric, metric_sum, post_json, try_metric};
use crabinfer_core::serving::host_ram::HostRamAccountant;
use crabinfer_core::serving::models::ModelConfig;
use crabinfer_core::serving::quantization::{KVCacheDType, KvCacheSpec};
use crabinfer_core::serving::testing::tiny_llama::{self, write_tiny_llama};
use crabinfer_server::state::AppState;
use crabinfer_server::{auto_host_kv_budget, build_state, resolve_host_kv_size, ServerConfig};
use serde_json::json;

const MIB: u64 = 1 << 20;
const BLOCK: u64 = 16;
const POOL_BLOCKS: u64 = 24;

// ── fixture ──

fn tiny_llama_config() -> ModelConfig {
    ModelConfig {
        hidden_size: tiny_llama::HIDDEN,
        intermediate_size: tiny_llama::INTER,
        num_heads: tiny_llama::NUM_HEADS,
        num_kv_heads: tiny_llama::NUM_KV_HEADS,
        num_layers: tiny_llama::NUM_LAYERS,
        head_size: tiny_llama::HEAD_SIZE,
        vocab_size: tiny_llama::VOCAB,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_dim: tiny_llama::HEAD_SIZE,
        max_seq_len: tiny_llama::MAX_POS,
    }
}

/// KV bytes per block of the tiny Llama for `kv` in `dtype`.
fn bytes_per_block(kv: KVCacheDType, dtype: DType) -> u64 {
    KvCacheSpec::new(kv, dtype, &tiny_llama_config(), tiny_llama::NUM_LAYERS, BLOCK as usize)
        .unwrap()
        .bytes_per_block() as u64
}

/// Dense tiny Llama on the CPU: eager, 1 worker, block 16, a 24-block pool,
/// speculation off, host tier 8 MiB with a 0 floor. `f` customizes it.
fn host_config(dir: &Path, f: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    let mut c = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: BLOCK as usize,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        max_model_len: Some(512),
        spec: Some("off".into()),
        dtype: "f32".into(),
        kv_cache_memory_bytes: Some(POOL_BLOCKS * bytes_per_block(KVCacheDType::Auto, DType::F32)),
        host_kv_cache_mib: Some("8".into()),
        host_ram_floor_mib: 0,
        ..ServerConfig::default()
    };
    f(&mut c);
    c
}

fn host_state(dir: &Path, f: impl FnOnce(&mut ServerConfig)) -> Arc<AppState> {
    write_tiny_llama(dir).expect("write tiny llama");
    build_state(&host_config(dir, f)).unwrap_or_else(|e| panic!("build_state: {e}"))
}

/// Deterministic character text of `n` chars (the fixture tokenizer is
/// character-level, so about `n` tokens).
fn text(seed: &str, n: usize) -> String {
    let mut s = String::new();
    let mut i = 0usize;
    while s.len() < n {
        s.push_str(seed);
        s.push(' ');
        s.push_str(&format!("{}", ["alpha", "beta", "gamma", "delta", "omega"][i % 5]));
        s.push(' ');
        i += 1;
    }
    s.truncate(n);
    s
}

fn prompt_a() -> String {
    text("the quick brown fox jumps over the lazy dog", 150)
}
fn prompt_b() -> String {
    text("pack my box with five dozen liquor jugs now", 180)
}
fn prompt_c() -> String {
    text("sphinx of black quartz judge my vow again", 180)
}

/// Greedy /v1/completions; returns (text, prompt_tokens).
async fn complete(state: &Arc<AppState>, prompt: &str, salt: Option<&str>) -> (String, u64) {
    let mut body = json!({ "model": "x", "prompt": prompt, "max_tokens": 8, "temperature": 0 });
    if let Some(s) = salt {
        body["cache_salt"] = json!(s);
    }
    let (status, v) = post_json(state, "/v1/completions", body).await;
    assert_eq!(status, StatusCode::OK, "completions: {v}");
    let t = v["choices"][0]["text"].as_str().unwrap_or_else(|| panic!("no text: {v}")).to_string();
    (t, v["usage"]["prompt_tokens"].as_u64().unwrap_or(0))
}

/// Greedy /v1/chat/completions with a system message; returns (content, prompt_tokens).
async fn chat(state: &Arc<AppState>, system: &str, user: &str) -> (String, u64) {
    let (status, v) = post_json(
        state,
        "/v1/chat/completions",
        json!({
            "model": "x",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 8,
            "temperature": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "chat: {v}");
    let t = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
    (t, v["usage"]["prompt_tokens"].as_u64().unwrap_or(0))
}

async fn scrape(state: &Arc<AppState>) -> String {
    let (s, t) = get_text(state, "/metrics").await;
    assert_eq!(s, StatusCode::OK);
    t
}

const RESTORED: &str = "crabinfer_host_kv_restored_tokens_total";
const DEMOTED: &str = "crabinfer_host_kv_demoted_blocks_total";
const COMPUTED: &str = "crabinfer_prompt_tokens_computed_total";
const HIT_TOKENS: &str = "crabinfer_prefix_cache_hit_tokens_total";

/// Counter deltas over the warm A run.
#[derive(Debug, Default)]
struct Deltas {
    restored: f64,
    demoted_total: f64,
    computed: f64,
    hit_tokens: f64,
    prompt_tokens: u64,
}

/// A (cold), B, C, scrape, A (warm), scrape. `salt_warm` overrides the salt
/// of the warm A run (default: the same as cold).
async fn scenario(state: &Arc<AppState>, salt: Option<&str>, salt_warm: Option<Option<&str>>) -> (String, String, Deltas, String) {
    let (cold, _) = complete(state, &prompt_a(), salt).await;
    complete(state, &prompt_b(), salt).await;
    complete(state, &prompt_c(), salt).await;
    let before = scrape(state).await;
    let (warm, pt) = complete(state, &prompt_a(), salt_warm.unwrap_or(salt)).await;
    let after = scrape(state).await;
    let d = |n: &str| metric(&after, n) - metric(&before, n);
    let deltas = Deltas {
        restored: d(RESTORED),
        demoted_total: metric(&after, DEMOTED),
        computed: d(COMPUTED),
        hit_tokens: d(HIT_TOKENS),
        prompt_tokens: pt,
    };
    (cold, warm, deltas, after)
}

fn assert_restore_bound(d: &Deltas) {
    assert!(d.restored > 0.0, "nothing restored: {d:?}");
    assert_eq!(d.restored as u64 % BLOCK, 0, "restored tokens must be whole blocks: {d:?}");
    assert!(d.demoted_total > 0.0, "nothing demoted: {d:?}");
    assert!(
        d.computed <= (d.prompt_tokens as f64 - d.restored + BLOCK as f64),
        "computed {} > prompt {} - restored {} + {BLOCK}",
        d.computed,
        d.prompt_tokens,
        d.restored
    );
    assert!(d.hit_tokens >= d.restored, "hit tokens {} < restored {}", d.hit_tokens, d.restored);
}

// ── HKV-01: restore after eviction ──

// covers: HKV-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv01_restore_after_eviction() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let (cold, warm, d, t) = scenario(&st, None, None).await;
    println!("hkv01: restored={} computed={} prompt={} hit_tokens={} demoted={}", d.restored, d.computed, d.prompt_tokens, d.hit_tokens, d.demoted_total);
    assert_restore_bound(&d);
    assert_eq!(warm, cold, "host-restored text differs from the cold run");
    assert!(metric(&t, "crabinfer_host_kv_capacity_bytes") > 0.0, "{t}");
}

// covers: HKV-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv01_chat_restore() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let sys = text("you are a careful assistant who answers briefly", 140);
    let (cold, _) = chat(&st, &sys, "hello there").await;
    complete(&st, &prompt_b(), None).await;
    complete(&st, &prompt_c(), None).await;
    let before = scrape(&st).await;
    let (warm, pt) = chat(&st, &sys, "hello there").await;
    let after = scrape(&st).await;
    let d = Deltas {
        restored: metric(&after, RESTORED) - metric(&before, RESTORED),
        demoted_total: metric(&after, DEMOTED),
        computed: metric(&after, COMPUTED) - metric(&before, COMPUTED),
        hit_tokens: metric(&after, HIT_TOKENS) - metric(&before, HIT_TOKENS),
        prompt_tokens: pt,
    };
    println!("hkv01_chat: {d:?}");
    assert_restore_bound(&d);
    assert_eq!(warm, cold, "chat: host-restored text differs from cold");
}

// covers: HKV-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv01_swap_space_alias() {
    let dir = tempfile::tempdir().unwrap();
    // 8 MiB = 0.0078125 GiB; --host-kv-cache-mib unset.
    let st = host_state(dir.path(), |c| {
        c.host_kv_cache_mib = None;
        c.swap_space = 0.0078125;
    });
    let t = scrape(&st).await;
    assert_eq!(metric(&t, "crabinfer_host_kv_budget_bytes") as u64, 8 * MIB, "{t}");
    assert_eq!(st.slot.as_ref().unwrap().current_for_test().expect("loaded").host_kv.clone().unwrap().source, "swap-space");
    let (cold, warm, d, _) = scenario(&st, None, None).await;
    assert!(d.restored > 0.0, "--swap-space tier restored nothing: {d:?}");
    assert_eq!(warm, cold);
}

// covers: HKV-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv01_disabled() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |c| c.host_kv_cache_mib = Some("0".into()));
    let (cold, warm, d, t) = scenario(&st, None, None).await;
    assert_eq!(d.restored, 0.0, "{t}");
    assert_eq!(metric(&t, RESTORED), 0.0);
    assert_eq!(metric(&t, DEMOTED), 0.0, "{t}");
    assert_eq!(metric(&t, "crabinfer_host_kv_budget_bytes"), 0.0);
    assert!(!t.contains("crabinfer_host_kv_namespace_info"), "no tier, no namespace");
    assert_eq!(warm, cold, "text must not depend on the tier");
}

// covers: HKV-01
#[test]
fn hkv01_conflict() {
    let e = resolve_host_kv_size(Some("512"), Some(1.0), false).unwrap_err();
    assert!(e.contains("--swap-space and --host-kv-cache-mib disagree"), "{e}");
    let dir = tempfile::tempdir().unwrap();
    write_tiny_llama(dir.path()).unwrap();
    let cfg = host_config(dir.path(), |c| {
        c.host_kv_cache_mib = Some("512".into());
        c.swap_space = 1.0;
    });
    let err = build_state(&cfg).err().expect("conflict must fail startup").to_string();
    assert!(err.contains(&e), "{err} vs {e}");
}

// ── HKV-02: isolation ──

// covers: HKV-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv02_salt_isolation() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    // s1 blocks are demoted by B and C; A under s2 must not see them.
    let (_, _, d2, _) = scenario(&st, Some("s1"), Some(Some("s2"))).await;
    assert_eq!(d2.restored, 0.0, "s2 restored s1's blocks: {d2:?}");
    // Evict again (A/s2 is now resident), then A under s1 restores.
    complete(&st, &prompt_b(), Some("s1")).await;
    complete(&st, &prompt_c(), Some("s1")).await;
    let before = scrape(&st).await;
    complete(&st, &prompt_a(), Some("s1")).await;
    let after = scrape(&st).await;
    let r1 = metric(&after, RESTORED) - metric(&before, RESTORED);
    println!("hkv02: s2 restored {} then s1 restored {r1}", d2.restored);
    assert!(r1 > 0.0, "s1 again restored nothing");
}

// covers: HKV-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv02_namespace_differs_by_kv_mode() {
    let ns = |t: &str| -> Vec<String> {
        t.lines().filter(|l| l.starts_with("crabinfer_host_kv_namespace_info{")).map(str::to_string).collect()
    };
    let label = |l: &str, k: &str| -> String {
        let p = format!("{k}=\"");
        let s = &l[l.find(&p).unwrap() + p.len()..];
        s[..s.find('"').unwrap()].to_string()
    };
    let d1 = tempfile::tempdir().unwrap();
    let a = host_state(d1.path(), |_| {});
    let ta = scrape(&a).await;
    let d2 = tempfile::tempdir().unwrap();
    let b = host_state(d2.path(), |c| {
        c.kv_cache_dtype = "int8".into();
        c.kv_cache_memory_bytes = Some(POOL_BLOCKS * bytes_per_block(KVCacheDType::Int8, DType::F32));
    });
    let tb = scrape(&b).await;
    let (la, lb) = (ns(&ta), ns(&tb));
    assert_eq!(la.len(), 1, "{ta}");
    assert_eq!(lb.len(), 1, "{tb}");
    println!("hkv02 ns: {} | {}", la[0], lb[0]);
    assert_ne!(label(&la[0], "namespace"), label(&lb[0], "namespace"));
    assert_ne!(label(&la[0], "kv_mode"), label(&lb[0], "kv_mode"));
    assert_eq!(label(&lb[0], "kv_mode"), "int8");
}

// ── HKV-03: host RAM floor, cap, shared accountant ──

// covers: HKV-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv03_floor_skips() {
    let dir = tempfile::tempdir().unwrap();
    // 1 PiB floor: always above available RAM.
    let st = host_state(dir.path(), |c| c.host_ram_floor_mib = 1 << 30);
    let (_, _, d, t) = scenario(&st, None, None).await; // every request asserted 200
    assert!(metric(&t, "crabinfer_host_kv_skipped_total{reason=\"floor\"}") > 0.0, "{t}");
    assert_eq!(metric(&t, "crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"}"), 0.0, "{t}");
    assert_eq!(metric(&t, RESTORED), 0.0);
    assert_eq!(d.restored, 0.0);
    assert_eq!(metric(&t, "crabinfer_host_ram_floor_bytes") as u64, 1u64 << 50);
}

// covers: HKV-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv03_reserved_matches_capacity() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let (_, _, _, t) = scenario(&st, None, None).await;
    let reserved = metric(&t, "crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"}");
    let cap = metric(&t, "crabinfer_host_kv_capacity_bytes");
    assert!(cap > 0.0, "{t}");
    assert_eq!(reserved, cap, "{t}");
    assert_eq!(metric(&t, "crabinfer_host_ram_floor_bytes"), 0.0);
    // This server's accountant is the one in AppState.
    assert_eq!(st.host_ram.reserved(crabinfer_core::serving::host_ram::HostRamConsumer::HostKv) as f64, reserved);
}

// covers: HKV-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv03_limit_cap() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |c| c.host_ram_limit_mib = Some(1));
    let (_, _, _, t) = scenario(&st, None, None).await;
    assert!(metric(&t, "crabinfer_host_kv_capacity_bytes") <= MIB as f64, "{t}");
    assert!(metric(&t, "crabinfer_host_kv_skipped_total{reason=\"cap\"}") > 0.0, "{t}");
    assert_eq!(metric(&t, "crabinfer_host_ram_limit_bytes") as u64, MIB);
}

/// The expert arena and the host tier reserve from ONE accountant; the
/// auto tier budget is computed from the post-arena available RAM.
// covers: HKV-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv03_offload_shared() {
    use offload_common::{fixture, offload_config, OffloadFixture};
    let _g = offload_common::serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    let base = |c: &mut ServerConfig| {
        c.cpu = true;
        c.host_ram_simulated_available_mib = Some(65536);
        c.host_ram_floor_mib = 0;
        c.host_kv_cache_mib = Some("auto".into());
    };
    // (1) offload OFF.
    let off = build_state(&offload_config(dir.path(), |c| {
        base(c);
        c.expert_offload = false;
    }))
    .unwrap_or_else(|e| panic!("off: {e}"));
    let t_off = scrape(&off).await;
    let at_sizing_off = metric(&t_off, "crabinfer_host_ram_available_at_sizing_bytes") as u64;
    let budget_off = metric(&t_off, "crabinfer_host_kv_budget_bytes") as u64;
    let bpb = metric(&t_off, "crabinfer_kv_bytes_per_block") as u64;
    assert_eq!(metric(&t_off, "crabinfer_host_ram_reserved_bytes{consumer=\"expert_arena\"}"), 0.0);
    offload_common::drop_and_wait(off);

    // (2) offload ON with a small pool so the scenario evicts.
    let on = build_state(&offload_config(dir.path(), |c| {
        base(c);
        c.kv_cache_memory_bytes = Some(POOL_BLOCKS * bpb);
    }))
    .unwrap_or_else(|e| panic!("on: {e}"));
    let (_, _, d, t) = scenario(&on, None, None).await;
    let arena = metric(&t, "crabinfer_host_ram_reserved_bytes{consumer=\"expert_arena\"}") as u64;
    let host_kv = metric(&t, "crabinfer_host_ram_reserved_bytes{consumer=\"host_kv\"}") as u64;
    let other = metric(&t, "crabinfer_host_ram_reserved_bytes{consumer=\"other\"}") as u64;
    let at_sizing_on = metric(&t, "crabinfer_host_ram_available_at_sizing_bytes") as u64;
    let budget_on = metric(&t, "crabinfer_host_kv_budget_bytes") as u64;
    println!(
        "hkv03_offload: arena={arena} host_kv={host_kv} other={other} at_sizing off={at_sizing_off} on={at_sizing_on} budget off={budget_off} on={budget_on} restored={}",
        d.restored
    );
    assert!(arena > 0, "{t}");
    assert!(host_kv > 0, "host tier reserved nothing under offload: {d:?}\n{t}");
    assert_eq!(arena, metric(&t, "crabinfer_expert_arena_bytes") as u64, "arena reservation = arena size");
    assert_eq!(other, 0, "CPU, no prefetch: nothing else charged");
    assert_eq!(at_sizing_on, at_sizing_off - arena, "the arena lowers available RAM by exactly its size");
    assert_eq!(budget_on, auto_host_kv_budget(at_sizing_on, 0));
    assert!(budget_on <= budget_off);
    assert!(budget_on > 0);
    offload_common::drop_and_wait(on);
}

/// build_state never mutates HostRamAccountant::global() (only the binaries do).
// covers: HKV-03
#[test]
fn global_untouched_by_build_state() {
    let g = HostRamAccountant::global();
    let (floor, cap) = (g.free_floor(), g.cap());
    let dir = tempfile::tempdir().unwrap();
    write_tiny_llama(dir.path()).unwrap();
    let st = build_state(&host_config(dir.path(), |c| {
        c.host_ram_floor_mib = 1234;
        c.host_ram_limit_mib = Some(999);
    }))
    .unwrap();
    assert_eq!(st.host_ram.free_floor(), 1234 << 20);
    assert_eq!(st.host_ram.cap(), Some(999 << 20));
    assert_eq!(g.free_floor(), floor);
    assert_eq!(g.cap(), cap);
}

// ── HKV-05: metric series ──

// covers: HKV-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv05_metric_series() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let (_, _, _, t) = scenario(&st, None, None).await;
    for (name, ty) in [
        ("crabinfer_host_kv_restored_tokens_total", "counter"),
        ("crabinfer_host_kv_restored_blocks_total", "counter"),
        ("crabinfer_host_kv_demoted_blocks_total", "counter"),
        ("crabinfer_host_kv_deduped_blocks_total", "counter"),
        ("crabinfer_host_kv_evictions_total", "counter"),
        ("crabinfer_host_kv_lookups_total", "counter"),
        ("crabinfer_host_kv_hits_total", "counter"),
        ("crabinfer_host_kv_hit_rate", "gauge"),
        ("crabinfer_host_kv_skipped_total", "counter"),
        ("crabinfer_host_kv_bytes", "gauge"),
        ("crabinfer_host_kv_capacity_bytes", "gauge"),
        ("crabinfer_host_kv_budget_bytes", "gauge"),
        ("crabinfer_host_kv_blocks", "gauge"),
        ("crabinfer_host_kv_copy_bytes_total", "counter"),
        ("crabinfer_host_kv_restore_seconds_total", "counter"),
        ("crabinfer_prefix_pinned_tokens", "gauge"),
        ("crabinfer_prefix_pin_events_total", "counter"),
        ("crabinfer_host_kv_namespace_info", "gauge"),
        ("crabinfer_host_ram_reserved_bytes", "gauge"),
        ("crabinfer_host_ram_pending_bytes", "gauge"),
        ("crabinfer_host_ram_floor_bytes", "gauge"),
        ("crabinfer_host_ram_available_bytes", "gauge"),
        ("crabinfer_host_ram_refusals_total", "counter"),
        ("crabinfer_host_ram_available_at_sizing_bytes", "gauge"),
        ("crabinfer_prompt_tokens_computed_total", "counter"),
        ("crabinfer_pinned_host_bytes", "gauge"),
    ] {
        assert!(t.contains(&format!("# TYPE {name} {ty}\n")), "missing TYPE {name} {ty}");
    }
    for r in ["floor", "cap", "budget", "disabled", "copy_error", "min_blocks", "capturing"] {
        assert!(try_metric(&t, &format!("crabinfer_host_kv_skipped_total{{reason=\"{r}\"}}")).is_some(), "skip {r}");
    }
    for c in ["host_kv", "expert_arena", "other"] {
        assert!(try_metric(&t, &format!("crabinfer_host_ram_reserved_bytes{{consumer=\"{c}\"}}")).is_some());
    }
    let lookups = metric(&t, "crabinfer_host_kv_lookups_total");
    let hits = metric(&t, "crabinfer_host_kv_hits_total");
    assert!(lookups > 0.0 && hits > 0.0, "{t}");
    assert!((metric(&t, "crabinfer_host_kv_hit_rate") - hits / lookups).abs() < 1e-3);
    assert!(metric_sum(&t, "crabinfer_host_kv_copy_bytes_total") > 0.0);

    // no_duplicate_type_lines over the full /metrics text.
    let mut types: Vec<&str> = t.lines().filter(|l| l.starts_with("# TYPE ")).collect();
    let n = types.len();
    types.sort();
    types.dedup();
    assert_eq!(types.len(), n, "duplicate # TYPE lines in /metrics");
}

// ── CUDA: pinned host bytes through the server ──

/// Pinned chunks appear in crabinfer_pinned_host_bytes once blocks are
/// demoted and go back to the baseline after the state is dropped (closes
/// the 11-02 --swap-space finding). Run under `flock /tmp/crabinfer-gpu.lock`.
// covers: HKV-01
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cuda_hkv01_pinned_bytes() {
    use crabinfer_core::serving::swap::PinnedAccountant;
    let _g = offload_common::serial();
    let baseline = PinnedAccountant::global().bytes();
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |c| {
        c.cpu = false;
        c.dtype = "f16".into();
        c.kv_cache_memory_bytes = Some(POOL_BLOCKS * bytes_per_block(KVCacheDType::Auto, DType::F16));
    });
    let t0 = scrape(&st).await;
    let base_gauge = metric(&t0, "crabinfer_pinned_host_bytes");
    let (cold, warm, d, t) = scenario(&st, None, None).await;
    let pinned = metric(&t, "crabinfer_pinned_host_bytes");
    println!("cuda_hkv01: baseline={baseline} gauge before={base_gauge} after={pinned} restored={}", d.restored);
    assert!(st.slot.as_ref().unwrap().current_for_test().expect("loaded").host_kv.clone().unwrap().pinned);
    assert!(pinned > base_gauge, "{t}");
    assert!(d.restored > 0.0, "{d:?}");
    assert_eq!(warm, cold);
    offload_common::drop_and_wait(st);
    assert_eq!(PinnedAccountant::global().bytes(), baseline, "pinned bytes not returned after drop");
}

// ── HKV-04 auto-pin (16-06) ──

fn sys_prompt(seed: &str) -> String {
    text(seed, 120)
}

fn chat_msgs(system: &str, user: &str) -> Vec<crabinfer_server::types::common::ChatMessage> {
    let m = |role: &str, c: &str| crabinfer_server::types::common::ChatMessage {
        role: role.into(),
        content: Some(c.into()),
        tool_call_id: None,
        tool_calls: None,
        name: None,
        reasoning_content: None,
    };
    vec![m("system", system), m("user", user)]
}

/// The route's own hint for (system, user): same template, same encoder,
/// same SystemPrefixCache call.
fn route_hint(state: &Arc<AppState>, system: &str, user: &str) -> usize {
    let arch = crabinfer_server::routes::openai::resolve_architecture(state);
    let msgs = chat_msgs(system, user);
    let lease = state.slot.as_ref().unwrap().current_for_test().expect("loaded");
    let pool = &lease.pool;
    let prompt = crabinfer_server::chat_template::apply_chat_template(&arch, &msgs);
    let toks = pool.encode(&prompt).unwrap();
    state
        .system_prefix
        .hint(&arch, &msgs, &toks, |t| pool.encode(t).map_err(|e| e.to_string()))
        .expect("route would send no hint")
}

/// Greedy chat with optional cache_salt; max_tokens 4.
async fn chat_salted(state: &Arc<AppState>, system: &str, user: &str, salt: Option<&str>) {
    let mut body = json!({
        "model": "x",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": 4,
        "temperature": 0
    });
    if let Some(s) = salt {
        body["cache_salt"] = json!(s);
    }
    let (status, v) = post_json(state, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "chat: {v}");
}

/// Three distinct 180-token completions that evict unpinned GPU blocks.
async fn flood(state: &Arc<AppState>) {
    for seed in ["flood one jumps the queue", "flood two packs the boxes", "flood three judges vows"] {
        complete(state, &text(seed, 180), None).await;
    }
}

const PIN_TOKENS: &str = "crabinfer_prefix_pinned_tokens";
const PIN_EVENTS: &str = "crabinfer_prefix_pin_events_total";

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_pin_after_two_conversations() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let s = sys_prompt("you are the build agent for the crab project");
    let lcp = route_hint(&st, &s, "first task");
    let p = (lcp as u64 / BLOCK * BLOCK) as f64;
    chat_salted(&st, &s, "first task", None).await;
    let t1 = scrape(&st).await;
    assert_eq!(metric(&t1, PIN_EVENTS), 0.0, "first sighting never pins");
    chat_salted(&st, &s, "second task", None).await;
    let t = scrape(&st).await;
    println!("hkv04_pin: lcp={lcp} P={p} pinned={} events={}", metric(&t, PIN_TOKENS), metric(&t, PIN_EVENTS));
    assert!(metric(&t, PIN_EVENTS) >= 1.0, "{t}");
    assert!(p > 0.0 && p <= 32768.0);
    assert_eq!(metric(&t, PIN_TOKENS), p, "{t}");
}

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_new_conversation_starts_after_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let s = sys_prompt("you are the review agent for the crab project");
    let p = (route_hint(&st, &s, "u1") as u64 / BLOCK * BLOCK) as f64;
    chat_salted(&st, &s, "u1", None).await;
    chat_salted(&st, &s, "u2", None).await;
    let before_flood = scrape(&st).await;
    flood(&st).await;
    let before = scrape(&st).await;
    assert!(metric(&before, DEMOTED) > metric(&before_flood, DEMOTED), "flood evicted nothing");
    chat_salted(&st, &s, "u3", None).await;
    let after = scrape(&st).await;
    let hit = metric(&after, HIT_TOKENS) - metric(&before, HIT_TOKENS);
    println!("hkv04_new: P={p} hit={hit} restored={}", metric(&after, RESTORED) - metric(&before, RESTORED));
    assert!(hit >= p, "new conversation hit {hit} < pinned {p}");
}

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_subagent_messages_path() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let s = sys_prompt("you are the orchestrator agent for the crab project");
    let p = (route_hint(&st, &s, "u1") as u64 / BLOCK * BLOCK) as f64;
    // Two conversations through /v1/messages pin S.
    for u in ["plan the work", "split the work"] {
        let (status, v) = post_json(
            &st,
            "/v1/messages",
            json!({"model": "x", "max_tokens": 4, "temperature": 0, "system": s, "messages": [{"role": "user", "content": u}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }
    assert!(metric(&scrape(&st).await, PIN_EVENTS) >= 1.0);
    flood(&st).await;
    let before = scrape(&st).await;
    let (status, v) = post_json(
        &st,
        "/v1/messages",
        json!({"model": "x", "max_tokens": 4, "temperature": 0, "system": s, "messages": [{"role": "user", "content": "sub-agent: run the tests"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let after = scrape(&st).await;
    let hit = metric(&after, HIT_TOKENS) - metric(&before, HIT_TOKENS);
    println!("hkv04_subagent: P={p} hit={hit}");
    assert!(hit >= p, "sub-agent hit {hit} < pinned {p}");
}

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_bound_exact() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |c| c.pin_prefix_max_tokens = 32);
    let s = sys_prompt("you are the docs agent for the crab project");
    chat_salted(&st, &s, "u1", None).await;
    chat_salted(&st, &s, "u2", None).await;
    let t = scrape(&st).await;
    assert_eq!(metric(&t, PIN_TOKENS), 32.0, "{t}");
    for i in 0..5 {
        chat_salted(&st, &s, &format!("more {i}"), None).await;
        assert!(metric(&scrape(&st).await, PIN_TOKENS) <= 32.0);
    }
}

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_entries_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let systems: Vec<String> = ["first tenant agent prompt", "second tenant agent prompt", "third tenant agent prompt"]
        .iter()
        .map(|s| sys_prompt(s))
        .collect();
    let mut ps: Vec<f64> = Vec::new();
    for s in &systems {
        ps.push((route_hint(&st, s, "a") as u64 / BLOCK * BLOCK) as f64);
        chat_salted(&st, s, "a", None).await;
        chat_salted(&st, s, "b", None).await;
        let t = scrape(&st).await;
        ps.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let two: f64 = ps.iter().take(2).sum();
        assert!(metric(&t, PIN_TOKENS) <= two, "more than 2 live pins: {} > {two}", metric(&t, PIN_TOKENS));
    }
    let t = scrape(&st).await;
    println!("hkv04_entries: pinned={} events={}", metric(&t, PIN_TOKENS), metric(&t, PIN_EVENTS));
    assert!(metric(&t, PIN_EVENTS) >= 2.0, "{t}");
}

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_salt_separate() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |_| {});
    let s = sys_prompt("you are the tenant agent for the crab project");
    chat_salted(&st, &s, "u1", Some("t1")).await;
    chat_salted(&st, &s, "u2", Some("t1")).await;
    assert!(metric(&scrape(&st).await, PIN_EVENTS) >= 1.0);
    flood(&st).await;
    let before = scrape(&st).await;
    chat_salted(&st, &s, "u3", Some("t2")).await;
    let after = scrape(&st).await;
    let hit = metric(&after, HIT_TOKENS) - metric(&before, HIT_TOKENS);
    assert_eq!(hit, 0.0, "tenant t2 reused t1's pinned prefix");
}

// covers: HKV-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hkv04_disabled() {
    let dir = tempfile::tempdir().unwrap();
    let st = host_state(dir.path(), |c| c.auto_pin_prefix = false);
    assert!(!st.system_prefix.enabled());
    let s = sys_prompt("you are the build agent for the crab project");
    chat_salted(&st, &s, "u1", None).await;
    chat_salted(&st, &s, "u2", None).await;
    flood(&st).await;
    chat_salted(&st, &s, "u3", None).await;
    let t = scrape(&st).await;
    assert_eq!(metric(&t, PIN_EVENTS), 0.0, "{t}");
    assert_eq!(metric(&t, PIN_TOKENS), 0.0);
}
