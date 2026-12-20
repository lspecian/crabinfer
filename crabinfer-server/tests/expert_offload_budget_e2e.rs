//! Expert offload size-last VRAM budget and persisted expert profile through
//! the real server (14-07): OFFL-03 and OFFL-05.
//!
//! CPU with `--features cpu-only`, the GPU with `--features cuda` (run with
//! `--test-threads=1` under the GPU lock). The CUDA budget runs use one fresh
//! child process per configuration, so allocator state from an earlier run
//! cannot blur the measured free VRAM.

#[path = "common/offload.rs"]
mod offload_common;

use offload_common::*;

use crabinfer_core::serving::expert_offload::profile::{fingerprint, ExpertProfile};

const MIB: u64 = 1 << 20;
const FLOOR: u64 = 256 * MIB;

/// Prompts for the profile runs (varied, so routing covers the fixture).
const PROMPTS: [&str; 4] = ["hello offload", "the quick brown fox", "numbers 1 2 3 4 5", "profile warmup run"];
const PROBE: &str = "measure the hit rate";

/// Hits and misses deltas of one greedy completion: hits / (hits + misses).
async fn hit_rate(st: &std::sync::Arc<crabinfer_server::state::AppState>, prompt: &str, n: usize) -> f64 {
    let t0 = metrics_text(st).await;
    chat(st, prompt, n).await;
    let t1 = metrics_text(st).await;
    let d = |name: &str| metric(&t1, name) - metric(&t0, name);
    let (h, m) = (d("crabinfer_expert_hits_total"), d("crabinfer_expert_misses_total"));
    assert!(h + m > 0.0, "no routed assignments");
    h / (h + m)
}

fn copy_dir(src: &std::path::Path, dst: &std::path::Path) {
    for e in std::fs::read_dir(src).unwrap() {
        let p = e.unwrap().path();
        if p.is_file() {
            std::fs::copy(&p, dst.join(p.file_name().unwrap())).unwrap();
        }
    }
}

// ─── OFFL-03 ────────────────────────────────────────────────────────────

/// One size-last run (child process on CUDA): Large fixture, offload,
/// `--expert-cache-mib auto`, `--vram-reserve-mib $OFFL03_RESERVE_MIB`, KV
/// not pinned (so the offload KV cap is what bounds it).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "run by offl03_size_last in a child process"]
async fn offl03_child() {
    let dir = std::path::PathBuf::from(std::env::var("OFFL03_DIR").unwrap());
    let reserve: u64 = std::env::var("OFFL03_RESERVE_MIB").unwrap().parse().unwrap();
    let pinned0 = crabinfer_core::serving::swap::PinnedAccountant::global().bytes();
    let st = state(&offload_config(&dir, |c| {
        c.expert_cache_slots = None;
        c.kv_cache_memory_bytes = None;
        c.vram_reserve_mib = reserve;
        c.expert_profile = Some(dir.join("no-profile.json"));
    }));
    let free_after = free_vram().unwrap_or(0);
    chat(&st, "size last", 4).await;
    let t = metrics_text(&st).await;
    let lease = st.slot.as_ref().unwrap().current_for_test().expect("loaded");
    let o = lease.offload.as_ref().unwrap();
    println!("{}", o.budget_table);
    let kv_bpb = metric(&t, "crabinfer_kv_bytes_per_block") as u64;
    let cap = crabinfer_core::serving::gpu_memory::offload_kv_blocks(o.max_batch, o.max_model_len, 16) as u64;
    let line = format!(
        "OFFL03 budget={} slots={} cache={} floor={} free_after={} kv_alloc={} kv_cap_bytes={} max_batch={} max_model_len={} ring={}",
        metric(&t, "crabinfer_expert_cache_budget_bytes") as u64,
        metric(&t, "crabinfer_expert_cache_slots") as u64,
        metric(&t, "crabinfer_expert_cache_bytes") as u64,
        metric(&t, "crabinfer_expert_vram_floor_bytes") as u64,
        free_after,
        metric(&t, "crabinfer_kv_allocated_bytes") as u64,
        cap * kv_bpb,
        o.max_batch,
        o.max_model_len,
        o.store.ring_report().1,
    );
    drop(lease);
    drop_and_wait(st);
    let pinned1 = crabinfer_core::serving::swap::PinnedAccountant::global().bytes();
    println!("{line} pinned_before={pinned0} pinned_after={pinned1}");
}

/// OFFL-03 on the GPU: the cache is sized after KV with a floor, the reserve
/// flag moves the budget by exactly its MiB, the VRAM budget (not the E cap)
/// binds, free VRAM stays above the floor, and KV is capped.
// covers: OFFL-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl03_size_last() {
    if !ON_CUDA {
        eprintln!("offl03_size_last: CUDA only (sizing from free VRAM)");
        return;
    }
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Large);
    let per_slot = expert_bytes(&info);
    let all = (moe_layers(&info) * info.params.num_experts) as u64;
    let run = |r: u64| {
        let out = run_child(
            "offl03_child",
            &[("OFFL03_DIR", dir.path().display().to_string()), ("OFFL03_RESERVE_MIB", r.to_string())],
        );
        println!("{out}");
        child_values(&out, "OFFL03 ")
    };
    // Run 1 (calibration): plain auto.
    let a = run(0);
    let b = a["budget"] as u64;
    assert_eq!(a["floor"] as u64, FLOOR, "floor gauge");
    assert_eq!(a["pinned_after"], a["pinned_before"], "pinned gauge back to baseline after the drop");
    assert_eq!(a["slots"] as u64, (b / per_slot).min(all), "run 1: planner arithmetic");
    assert!(a["kv_alloc"] <= a["kv_cap_bytes"], "KV capped: {a:?}");
    assert!(a["free_after"] as u64 >= FLOOR, "free after fill {a:?}");
    // Run 2: a reserve that leaves N + 0.5 slots of budget.
    let n = 10u64;
    let want = (n * per_slot) + per_slot / 2;
    if b < want {
        // Free VRAM is already the constraint.
        assert!((a["slots"] as u64) < all, "{a:?}");
        println!("offl03: B {b} < {n} slots; free VRAM already binds");
        return;
    }
    let r = (b - want) / MIB;
    let c = run(r);
    let b2 = c["budget"] as u64;
    let slots = c["slots"] as u64;
    println!("offl03: B={b} R={r} MiB B2={b2} slots={slots} per_slot={per_slot} all={all}");
    assert_eq!(slots, (b2 / per_slot).min(all), "run 2: planner arithmetic");
    let moved = b as i64 - r as i64 * MIB as i64;
    assert!((b2 as i64 - moved).unsigned_abs() <= 8 * MIB, "reserve moved the budget by R: B2 {b2} vs {moved}");
    assert!((2..all).contains(&slots), "VRAM budget binds, not the E cap: {slots}");
    assert!(c["free_after"] as u64 >= FLOOR, "free after fill {c:?}");
    assert_eq!(c["floor"] as u64, FLOOR + r * MIB);
    assert!(c["kv_alloc"] <= c["kv_cap_bytes"], "KV capped: {c:?}");
    assert_eq!(c["cache"] as u64, slots * per_slot);
}

/// OFFL-03 on the CPU: `--expert-cache-mib 1` gives floor(1 MiB / per_slot)
/// slots, capped by placement; `auto` gives 0.
// covers: OFFL-03
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl03_cpu_explicit() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Default);
    let per_slot = expert_bytes(&info);
    let all = (moe_layers(&info) * info.params.num_experts) as u64;
    let st = state(&offload_config(dir.path(), |c| {
        c.expert_cache_slots = None;
        c.expert_cache_mib = crabinfer_server::config::ExpertCacheMib::Mib(1);
        c.expert_profile = Some(dir.path().join("none.json"));
    }));
    chat(&st, "explicit budget", 4).await;
    let t = metrics_text(&st).await;
    let slots = metric(&t, "crabinfer_expert_cache_slots") as u64;
    assert_eq!(slots, (MIB / per_slot).min(all), "{t}");
    assert_eq!(metric(&t, "crabinfer_expert_cache_budget_bytes") as u64, MIB);
    assert_eq!(metric(&t, "crabinfer_expert_cache_bytes") as u64, slots * per_slot);
    assert!(metric(&t, "crabinfer_expert_hits_total") > 0.0, "{t}");
    println!("offl03_cpu_explicit: slots={slots} per_slot={per_slot}");
    drop_and_wait(st);
    if !ON_CUDA {
        let st = state(&offload_config(dir.path(), |c| {
            c.expert_cache_slots = None;
            c.expert_profile = Some(dir.path().join("none.json"));
        }));
        let t = metrics_text(&st).await;
        assert_eq!(metric(&t, "crabinfer_expert_cache_slots"), 0.0, "CPU auto gives 0 slots");
        drop_and_wait(st);
    }
}

// ─── OFFL-05 ────────────────────────────────────────────────────────────

fn skewed_cfg(dir: &std::path::Path, profile: &std::path::Path) -> crabinfer_server::ServerConfig {
    offload_config(dir, |c| {
        c.expert_cache_slots = Some(3);
        c.expert_profile = Some(profile.to_path_buf());
    })
}

/// OFFL-05: the profile saved after run 1 is fingerprinted, ranks the hot
/// experts first, and a restart with it fills the cache with them and gets a
/// higher hit rate on the same prompt than a restart without a profile.
// covers: OFFL-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl05_profile_roundtrip() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Skewed);
    let pdir = tempfile::tempdir().unwrap();
    let path = pdir.path().join("profile.json");
    let mut hot = info.hot_experts.clone();
    hot.sort();
    let layers = moe_layers(&info);

    // Run 1: no profile file yet.
    let st = state(&skewed_cfg(dir.path(), &path));
    assert_eq!(scrape(&st, "crabinfer_expert_profile_loaded").await, 0.0);
    assert_eq!(scrape(&st, "crabinfer_expert_profile_rejected_total").await, 0.0);
    for p in PROMPTS {
        chat(&st, p, 12).await;
    }
    let saved = st.save_expert_profile().unwrap().expect("profile path");
    assert_eq!(saved, path);
    drop_and_wait(st);
    let fp = fingerprint(dir.path()).unwrap();
    let prof = ExpertProfile::load(&path, &fp).expect("saved profile loads with the model fingerprint");
    assert!(prof.decode_tokens_seen > 0);
    let mut hot_top = 0usize;
    for l in 0..layers {
        let mut top: Vec<u32> = prof.layer_order(l)[..3].to_vec();
        top.sort();
        hot_top += top.iter().filter(|e| hot.contains(e)).count();
        println!("offl05: layer {l} top-3 {top:?} counts {:?}", prof.counts[l]);
    }
    // The Skewed fixture's hot set takes >= 85% of the assignments overall,
    // but its layer 1 routes more to expert 12 than to 14, so the per-layer
    // top-3 is the hot set in all layers but at most one slot.
    let total: f32 = prof.counts.iter().flatten().sum();
    let hot_mass: f32 = prof.counts.iter().map(|r| hot.iter().map(|&e| r[e as usize]).sum::<f32>()).sum();
    assert!(hot_mass >= 0.8 * total, "hot share {}", hot_mass / total);
    assert!(hot_top + 1 >= 3 * layers, "per-layer top-3 hot experts: {hot_top} of {}", 3 * layers);
    assert!(prof.counts.iter().all(|r| r[0] == 0.0), "relabelled cold expert 0 never routed");

    // Run 2: same path -> loaded, cache holds the profile's top 3 per layer.
    let st = state(&skewed_cfg(dir.path(), &path));
    assert_eq!(scrape(&st, "crabinfer_expert_profile_loaded").await, 1.0);
    let lease = st.slot.as_ref().unwrap().current_for_test().expect("loaded");
    let store = &lease.offload.as_ref().unwrap().store;
    for l in 0..layers {
        let res: Vec<u32> = store.cache().read().unwrap().residents(l).into_iter().flatten().collect();
        assert_eq!(res, prof.layer_order(l)[..3].to_vec(), "layer {l}: cache filled hottest first");
    }
    drop(lease);
    let with = hit_rate(&st, PROBE, 12).await;
    drop_and_wait(st);

    // Run 3: profile path in an empty dir -> loaded 0, id-order fill.
    let empty = tempfile::tempdir().unwrap();
    let st = state(&skewed_cfg(dir.path(), &empty.path().join("profile.json")));
    assert_eq!(scrape(&st, "crabinfer_expert_profile_loaded").await, 0.0);
    let without = hit_rate(&st, PROBE, 12).await;
    drop_and_wait(st);
    println!("offl05: hit rate with profile {with:.3}, without {without:.3}");
    assert!(with > without, "profile raises the hit rate: {with} vs {without}");
    assert!(with >= 0.8, "hot set resident: hit rate {with}");
}

/// OFFL-05: a profile whose fingerprint does not match the checkpoint (one
/// innocuous config.json key added) is rejected: loaded 0, rejected_total 1.
// covers: OFFL-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl05_mismatch() {
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Skewed);
    let pdir = tempfile::tempdir().unwrap();
    let path = pdir.path().join("profile.json");
    let st = state(&skewed_cfg(dir.path(), &path));
    chat(&st, "seed", 4).await;
    st.save_expert_profile().unwrap();
    drop_and_wait(st);
    assert!(path.exists());

    let copy = tempfile::tempdir().unwrap();
    copy_dir(dir.path(), copy.path());
    let cfgp = copy.path().join("config.json");
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfgp).unwrap()).unwrap();
    v["crabinfer_test_note"] = serde_json::json!("innocuous");
    std::fs::write(&cfgp, v.to_string()).unwrap();
    assert_ne!(fingerprint(dir.path()).unwrap(), fingerprint(copy.path()).unwrap());

    let st = state(&skewed_cfg(copy.path(), &path));
    let t = metrics_text(&st).await;
    assert_eq!(metric(&t, "crabinfer_expert_profile_loaded"), 0.0, "{t}");
    assert_eq!(metric(&t, "crabinfer_expert_profile_rejected_total"), 1.0, "{t}");
    chat(&st, "still serves", 4).await;
    drop_and_wait(st);
    // The original checkpoint still accepts it.
    let st = state(&skewed_cfg(dir.path(), &path));
    assert_eq!(scrape(&st, "crabinfer_expert_profile_loaded").await, 1.0);
    drop_and_wait(st);
}
