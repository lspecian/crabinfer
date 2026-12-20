//! Adaptive expert swaps (OFFL-06) and next-layer prefetch (OFFL-07) through
//! the real server (14-08). Both ship default off.
//!
//! CPU with `--features cpu-only`, the GPU with `--features cuda` (run with
//! `--test-threads=1` under the GPU lock).
//!
//! Set `CRABINFER_OFFLOAD_TRACE_OUT=/path.jsonl` to keep the Skewed-fixture
//! `--dump-routing` trace of the adapt-off arm (14-10's replay tool input).

#[path = "common/offload.rs"]
mod offload_common;

use offload_common::*;

const PROMPT: &str = "adaptive expert cache check: the same prompt, again and again";

/// Skewed fixture, 2 slots per layer, no saved profile (a fresh path in an
/// empty dir, never saved mid-run): the static fill is the cold ids 0, 1.
fn skewed_cfg(dir: &std::path::Path, profile_dir: &std::path::Path, f: impl FnOnce(&mut crabinfer_server::ServerConfig)) -> crabinfer_server::ServerConfig {
    offload_config(dir, |c| {
        c.expert_cache_slots = Some(2);
        c.expert_profile = Some(profile_dir.join("profile.json"));
        c.expert_profile_save_secs = 0;
        f(c);
    })
}

/// (hits, misses) from /metrics.
async fn hm(st: &std::sync::Arc<crabinfer_server::state::AppState>) -> (f64, f64) {
    let t = metrics_text(st).await;
    (metric(&t, "crabinfer_expert_hits_total"), metric(&t, "crabinfer_expert_misses_total"))
}

/// Six completions of the same prompt; returns (hit rate over the last 3,
/// swaps_total, texts).
async fn six_completions(cfg: &crabinfer_server::ServerConfig) -> (f64, f64, Vec<String>) {
    let st = state(cfg);
    let mut texts = Vec::new();
    let mut mark = (0.0, 0.0);
    for i in 0..6 {
        if i == 3 {
            mark = hm(&st).await;
        }
        texts.push(chat(&st, PROMPT, 16).await.0);
    }
    let end = hm(&st).await;
    let (h, m) = (end.0 - mark.0, end.1 - mark.1);
    let t = metrics_text(&st).await;
    let swaps = metric(&t, "crabinfer_expert_swaps_total");
    drop_and_wait(st);
    (h / (h + m).max(1.0), swaps, texts)
}

/// OFFL-06: adapt off never swaps; adapt on swaps hot experts in between
/// steps and the hit rate of the later completions rises.
// covers: OFFL-06
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl06_adapt_e2e() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Skewed);
    let p_off = tempfile::tempdir().unwrap();
    let p_on = tempfile::tempdir().unwrap();
    let trace = p_off.path().join("trace.jsonl");
    let off = skewed_cfg(dir.path(), p_off.path(), |c| c.dump_routing = Some(trace.clone()));
    let on = skewed_cfg(dir.path(), p_on.path(), |c| c.expert_adapt = true);
    let (r_off, s_off, t_off) = six_completions(&off).await;
    let (r_on, s_on, t_on) = six_completions(&on).await;
    println!("offl06: hit rate (last 3 completions) off {r_off:.3} on {r_on:.3}; swaps off {s_off} on {s_on}");
    assert_eq!(s_off, 0.0, "adapt off: no swaps");
    assert!(s_on > 0.0, "adapt on: swaps happened");
    assert!(r_on > r_off, "adapt raises the hit rate on the skewed fixture: {r_on} vs {r_off}");
    if !ON_CUDA {
        // Host backend: hits and misses run the same kernel on byte copies.
        assert_eq!(t_off, t_on, "swaps must not change the greedy text");
    }
    // The adapt-off trace (Skewed fixture) for 14-10's replay tool.
    let text = std::fs::read_to_string(&trace).unwrap();
    let recs = text.lines().count();
    assert!(recs >= 6 * moe_layers(&info), "{recs} routing records");
    if let Ok(out) = std::env::var("CRABINFER_OFFLOAD_TRACE_OUT") {
        std::fs::write(&out, &text).unwrap();
        println!("offl06: saved {recs} routing records to {out}");
    }
}

/// OFFL-07: prefetch on issues and uses ring prefetches; off leaves both
/// counters at 0. CUDA: the extra PCIe bytes cover every issued expert.
// covers: OFFL-07
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl07_prefetch_e2e() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Skewed);
    let mut out = Vec::new();
    for prefetch in [false, true] {
        // A fresh profile dir per arm: the off arm's shutdown save must not seed the on arm.
        let pd = tempfile::tempdir().unwrap();
        let st = state(&skewed_cfg(dir.path(), pd.path(), |c| c.expert_prefetch = prefetch));
        let (text, _) = chat(&st, PROMPT, 16).await;
        let t = metrics_text(&st).await;
        let v = |n: &str| metric(&t, n);
        let row = (
            text,
            v("crabinfer_expert_prefetch_issued_total"),
            v("crabinfer_expert_prefetch_used_total"),
            v("crabinfer_expert_pcie_bytes_total"),
            v("crabinfer_expert_prefetch_enabled"),
            v("crabinfer_expert_hits_total"),
        );
        println!(
            "offl07 prefetch={prefetch}: issued {} used {} pcie {} enabled {} hits {}",
            row.1, row.2, row.3, row.4, row.5
        );
        out.push(row);
        drop_and_wait(st);
    }
    let (off, on) = (&out[0], &out[1]);
    assert_eq!((off.1, off.2, off.4), (0.0, 0.0, 0.0), "prefetch off: counters 0, gauge 0");
    assert_eq!(on.4, 1.0, "fixture routers are dense: prefetch enabled");
    assert!(on.1 > 0.0, "prefetch issued");
    assert!(on.2 <= on.1, "used <= issued");
    assert!(on.5 >= off.5, "prefetched experts count as hits");
    if ON_CUDA {
        let eb = expert_bytes(&info) as f64;
        assert!(on.3 - off.3 >= on.1 * eb, "pcie on {} - off {} >= issued {} x {eb}", on.3, off.3, on.1);
    } else {
        assert!(on.2 > 0.0, "host: prefetched experts are used");
        assert_eq!(on.0, off.0, "host backend: prefetch is bit-exact");
    }
}

/// No adapt/prefetch flags: both gauges and counters read 0; the flags are
/// refused without --expert-offload.
// covers: OFFL-06, OFFL-07
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn defaults_off() {
    let _g = serial();
    let (dir, _info) = fixture(OffloadFixture::Default);
    let cfg = offload_config(dir.path(), |_| {});
    assert!(!cfg.expert_adapt && !cfg.expert_prefetch);
    let st = state(&cfg);
    chat(&st, "defaults stay off", 6).await;
    let t = metrics_text(&st).await;
    for n in [
        "crabinfer_expert_adapt_enabled",
        "crabinfer_expert_prefetch_enabled",
        "crabinfer_expert_swaps_total",
        "crabinfer_expert_prefetch_issued_total",
        "crabinfer_expert_prefetch_used_total",
    ] {
        assert_eq!(metric(&t, n), 0.0, "{n}\n{t}");
    }
    drop_and_wait(st);
    let mut c = offload_config(dir.path(), |c| c.expert_adapt = true);
    c.expert_offload = false;
    let e = crabinfer_server::build_state(&c).err().expect("refused").to_string();
    assert!(e.contains("--expert-adapt"), "{e}");
}
