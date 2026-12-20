//! Expert offload through the real server (14-05): OFFL-01, OFFL-04, OFFL-09.
//!
//! Sym-GPTQ Qwen3-MoE offload fixtures are served with `--expert-offload` via
//! `build_state()` + the in-process router, and every effect is read from
//! /metrics. CPU with `--features cpu-only`, the GPU with `--features cuda`
//! (run with `--test-threads=1` under the GPU lock; VRAM is measured).

#[path = "common/offload.rs"]
mod offload_common;

use offload_common::*;

const PROMPT: &str = "hello offload";

/// OFFL-01: experts served from the host arena; on CUDA the arena is pinned
/// and counted in the process pinned gauge.
// covers: OFFL-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl01_serves_from_arena() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Default);
    let st = state(&offload_config(dir.path(), |c| c.expert_cache_slots = Some(4)));
    let (content, _) = chat(&st, PROMPT, 6).await;
    assert!(!content.is_empty(), "empty completion");

    let t = metrics_text(&st).await;
    let e = info.params.num_experts as u64;
    let want_arena = moe_layers(&info) as u64 * e * expert_bytes(&info);
    assert_eq!(metric(&t, "crabinfer_expert_arena_bytes") as u64, want_arena, "{t}");
    assert!(metric(&t, "crabinfer_expert_misses_total") > 0.0, "{t}");
    assert!(metric(&t, "crabinfer_expert_cpu_computed_total") > 0.0, "{t}");
    assert!(metric(&t, "crabinfer_expert_hits_total") > 0.0, "4 slots of 16 should hit sometimes\n{t}");
    assert_eq!(
        metric(&t, "crabinfer_expert_cache_slots") as usize,
        4 * moe_layers(&info),
        "{t}"
    );
    assert_eq!(
        metric(&t, "crabinfer_expert_cache_bytes") as u64,
        4 * moe_layers(&info) as u64 * expert_bytes(&info),
        "{t}"
    );
    let pinned = metric(&t, "crabinfer_expert_arena_pinned_bytes");
    if ON_CUDA {
        assert!(pinned > 0.0, "arena not pinned on CUDA\n{t}");
        assert!(metric(&t, "crabinfer_pinned_host_bytes") >= pinned, "{t}");
    }
    println!("offl01: arena={want_arena} pinned={pinned}");
    drop_and_wait(st);
}

/// OFFL-01: `--expert-pin-gib 0` keeps the arena pageable and still serves.
// covers: OFFL-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl01_pageable_fallback() {
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    let st = state(&offload_config(dir.path(), |c| c.expert_pin_gib = Some(0.0)));
    let (content, _) = chat(&st, PROMPT, 6).await;
    assert!(!content.is_empty());
    let t = metrics_text(&st).await;
    assert_eq!(metric(&t, "crabinfer_expert_arena_pinned_bytes"), 0.0, "{t}");
    assert!(metric(&t, "crabinfer_expert_misses_total") > 0.0, "{t}");
    drop_and_wait(st);
}

/// OFFL-01: dropping the AppState (and its engine) returns the pinned arena
/// bytes and the host-RAM arena reservation.
// covers: OFFL-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl01_drop_returns_pinned() {
    use crabinfer_core::serving::host_ram::{HostRamAccountant, HostRamConsumer};
    use crabinfer_core::serving::swap::PinnedAccountant;
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    let pinned0 = PinnedAccountant::global().bytes();
    let arena0 = HostRamAccountant::global().reserved(HostRamConsumer::ExpertArena);
    let st = state(&offload_config(dir.path(), |_| {}));
    chat(&st, PROMPT, 2).await;
    let report = st.slot.as_ref().unwrap().current_for_test().expect("loaded").offload.as_ref().expect("offload state").store.report();
    // 16-05: the arena reserves from this server's accountant (AppState.host_ram),
    // not the process-global one.
    let acct = st.host_ram.clone();
    assert!(acct.reserved(HostRamConsumer::ExpertArena) >= report.arena_bytes);
    assert_eq!(HostRamAccountant::global().reserved(HostRamConsumer::ExpertArena), arena0, "global() charged");
    if ON_CUDA {
        assert!(report.pinned_bytes > 0);
        assert!(PinnedAccountant::global().bytes() >= pinned0 + report.pinned_bytes);
    }
    drop_and_wait(st);
    assert_eq!(PinnedAccountant::global().bytes(), pinned0, "pinned bytes not returned");
    assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), 0, "arena reservation not returned");
    assert_eq!(HostRamAccountant::global().reserved(HostRamConsumer::ExpertArena), arena0);
}

/// One OFFL-04 run: (cache_bytes, misses, hits, content, VRAM consumed by startup).
struct Offl04Run {
    cache: u64,
    misses: u64,
    hits: u64,
    content: String,
    consumed: Option<u64>,
}

fn offl04_fixture() -> OffloadFixture {
    if ON_CUDA { OffloadFixture::Large } else { OffloadFixture::Default }
}

async fn offl04_run(n_cpu_moe: usize) -> Offl04Run {
    let (dir, _info) = fixture(offl04_fixture());
    let free0 = free_vram();
    let st = state(&offload_config(dir.path(), |c| {
        c.n_cpu_moe = n_cpu_moe;
        c.expert_cache_slots = Some(16);
    }));
    let free1 = free_vram();
    let (content, _) = chat(&st, PROMPT, 8).await;
    let t = metrics_text(&st).await;
    let run = Offl04Run {
        cache: metric(&t, "crabinfer_expert_cache_bytes") as u64,
        misses: metric(&t, "crabinfer_expert_misses_total") as u64,
        hits: metric(&t, "crabinfer_expert_hits_total") as u64,
        content,
        consumed: free0.zip(free1).map(|(a, b)| a.saturating_sub(b)),
    };
    drop_and_wait(st);
    run
}

/// Child half of `offl04_n_cpu_moe` on CUDA: one startup in a fresh process,
/// so the VRAM delta is not blurred by an earlier run's allocator state.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "run by offl04_n_cpu_moe in a child process"]
async fn offl04_child() {
    let n: usize = std::env::var("OFFL04_N_CPU_MOE").unwrap().parse().unwrap();
    let r = offl04_run(n).await;
    println!(
        "OFFL04 cache={} misses={} hits={} consumed={} content_len={}",
        r.cache,
        r.misses,
        r.hits,
        r.consumed.unwrap_or(0),
        r.content.len()
    );
}

/// OFFL-04: `--n-cpu-moe 2` drops two layers' slots (cache bytes and, on CUDA,
/// startup VRAM) and turns their assignments into CPU misses.
// covers: OFFL-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl04_n_cpu_moe() {
    let _g = serial();
    let (_d, info) = fixture(offl04_fixture());
    let e = info.params.num_experts as u64;
    let freed = 2 * e * expert_bytes(&info);
    let (a, b) = if ON_CUDA {
        let get = |n: usize| {
            let out = run_child("offl04_child", &[("OFFL04_N_CPU_MOE", n.to_string())]);
            let v = child_values(&out, "OFFL04 ");
            Offl04Run {
                cache: v["cache"] as u64,
                misses: v["misses"] as u64,
                hits: v["hits"] as u64,
                content: String::new(),
                consumed: Some(v["consumed"] as u64),
            }
        };
        (get(0), get(2))
    } else {
        (offl04_run(0).await, offl04_run(2).await)
    };
    println!(
        "offl04: A cache={} misses={} hits={} consumed={:?} | B cache={} misses={} hits={} consumed={:?} | freed slot bytes={freed}",
        a.cache, a.misses, a.hits, a.consumed, b.cache, b.misses, b.hits, b.consumed
    );
    assert_eq!(b.cache, a.cache - freed, "cache bytes A {} B {}", a.cache, b.cache);
    assert_eq!(a.misses, 0, "all experts resident in run A");
    assert!(a.hits > 0);
    assert!(b.misses > a.misses);
    if ON_CUDA {
        let (ca, cb) = (a.consumed.unwrap(), b.consumed.unwrap());
        let delta = ca as i64 - cb as i64;
        println!("offl04: startup VRAM A {ca} B {cb} delta {delta} (freed slot bytes {freed})");
        assert!(
            delta >= freed as i64 - (4 << 20),
            "VRAM delta {delta} < freed {freed} - 4 MiB"
        );
    } else {
        // Host backend: hits and misses are bit-identical, so greedy text matches.
        assert_eq!(a.content, b.content);
    }
}

/// OFFL-09: --workers 2 and --max-num-seqs 16 are forced to 1 worker and the
/// default batch cap 4; two concurrent requests both complete.
// covers: OFFL-09
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn offl09_single_worker_cap() {
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    let st = state(&offload_config(dir.path(), |c| {
        c.workers = 2;
        c.max_num_seqs = 16;
    }));
    assert_eq!(st.slot.as_ref().unwrap().current_for_test().expect("loaded").pool.num_workers(), 1);
    let t = metrics_text(&st).await;
    assert_eq!(metric(&t, "crabinfer_offload_workers"), 1.0, "{t}");
    assert_eq!(metric(&t, "crabinfer_offload_max_batch"), 4.0, "{t}");
    let (r1, r2) = tokio::join!(chat(&st, "first request", 6), chat(&st, "second one", 6));
    assert!(!r1.0.is_empty() && !r2.0.is_empty());
    assert!(scrape(&st, "crabinfer_expert_misses_total").await > 0.0);
    drop_and_wait(st);
}

/// OFFL-09: an unset --max-model-len defaults to 8192 under offload; an
/// explicit value is kept.
// covers: OFFL-09
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl09_max_model_len_default() {
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    set_max_position_embeddings(dir.path(), 32768);
    let st = state(&offload_config(dir.path(), |c| c.max_model_len = None));
    assert_eq!(scrape(&st, "crabinfer_offload_max_model_len").await, 8192.0);
    chat(&st, PROMPT, 2).await;
    drop_and_wait(st);

    let st = state(&offload_config(dir.path(), |c| c.max_model_len = Some(2048)));
    assert_eq!(scrape(&st, "crabinfer_offload_max_model_len").await, 2048.0);
    drop_and_wait(st);
}

/// Without --expert-offload the same checkpoint serves on Phase 12's path and
/// /metrics has no offload series; GGUF and non-serving modes are refused.
// covers: OFFL-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offload_off_no_metrics_and_refusals() {
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    let st = state(&offload_config(dir.path(), |c| c.expert_offload = false));
    assert!(st.slot.as_ref().unwrap().current_for_test().expect("loaded").offload.is_none());
    chat(&st, PROMPT, 2).await;
    let t = metrics_text(&st).await;
    assert!(!t.contains("crabinfer_expert_"), "offload series without --expert-offload:\n{t}");
    assert!(!t.contains("crabinfer_offload_"), "{t}");
    drop_and_wait(st);

    let err = crabinfer_server::build_state(&offload_config(dir.path(), |c| c.serving = false))
        .err()
        .expect("non-serving offload must fail")
        .to_string();
    assert!(err.contains("requires --serving"), "{err}");

    let gguf = dir.path().join("model.gguf");
    std::fs::write(&gguf, b"not a gguf").unwrap();
    let err = crabinfer_server::build_state(&offload_config(&gguf, |_| {}))
        .err()
        .expect("GGUF offload must fail")
        .to_string();
    assert!(err.contains("GGUF"), "{err}");
}
