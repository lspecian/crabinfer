//! Expert offload observability through the real server (14-06): OFFL-08
//! (per-request hit rate, CPU experts, PCIe bytes in /metrics) and OFFL-02
//! (CPU misses concurrent with GPU hits), plus `--dump-routing`.
//!
//! CPU with `--features cpu-only`, the GPU with `--features cuda` (run with
//! `--test-threads=1` under the GPU lock).

#[path = "common/offload.rs"]
mod offload_common;

use offload_common::*;

const C: [&str; 9] = [
    "crabinfer_expert_hits_total",
    "crabinfer_expert_misses_total",
    "crabinfer_expert_cpu_computed_total",
    "crabinfer_expert_pcie_bytes_total",
    "crabinfer_expert_layers_overlapped_total",
    "crabinfer_expert_offload_steps_total",
    "crabinfer_expert_tokens_total",
    "crabinfer_expert_request_hit_rate_count",
    "crabinfer_expert_request_hit_rate_sum",
];

fn read_all(t: &str) -> Vec<f64> {
    C.iter().map(|n| metric(t, n)).collect()
}

/// OFFL-08: counters and the per-request histogram move with generation, and
/// hits + misses equals computed tokens x MoE layers x top_k.
// covers: OFFL-08
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl08_metrics_move() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Default);
    let st = state(&offload_config(dir.path(), |c| c.expert_cache_slots = Some(4)));
    let t0 = metrics_text(&st).await;
    let before = read_all(&t0);
    // Startup gauges.
    let tau = metric(&t0, "crabinfer_expert_offload_tau");
    let gbps = metric(&t0, "crabinfer_expert_h2d_gbps");
    if ON_CUDA {
        assert!(tau >= 1.0 && gbps > 0.0, "probe ran on CUDA: tau {tau} h2d {gbps}\n{t0}");
        assert!(before[3] > 0.0, "startup cache fill counts PCIe bytes\n{t0}");
    } else {
        assert_eq!((tau, gbps), (-1.0, 0.0), "CPU: never stream, no probe");
    }
    // Two distinct prompts: neither hits the other's prefix blocks (11-05).
    chat(&st, "the quick brown fox jumps over", 16).await;
    chat(&st, "a completely different second request about trees", 16).await;
    let t1 = metrics_text(&st).await;
    let after = read_all(&t1);
    let d: Vec<f64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
    println!("offl08 deltas: {:?}", C.iter().zip(&d).collect::<Vec<_>>());
    assert!(d[0] > 0.0 && d[1] > 0.0 && d[2] > 0.0, "hits/misses/cpu_computed must move\n{t1}");
    assert_eq!(d[7], 2.0, "one hit-rate observation per finished request\n{t1}");
    assert!(d[8] >= 0.0 && d[8] <= 2.0, "hit-rate sum in [0, count]");
    assert!(d[5] > 0.0, "offload steps counted");
    let layers = moe_layers(&info) as f64;
    let k = info.params.top_k as f64;
    assert!(d[6] > 0.0);
    assert_eq!(d[0] + d[1], d[6] * layers * k, "hits + misses == computed tokens x MoE layers x top_k\n{t1}");
    if ON_CUDA {
        assert!(after[3] > 0.0, "{t1}");
    }
    // Histogram shape: cumulative buckets ending in +Inf == count.
    let inf = metric(&t1, "crabinfer_expert_request_hit_rate_bucket{le=\"+Inf\"}");
    assert_eq!(inf, after[7]);
    let one = metric(&t1, "crabinfer_expert_request_hit_rate_bucket{le=\"1.0\"}");
    assert_eq!(one, after[7], "rates are <= 1");
    assert!(metric(&t1, "crabinfer_expert_request_hit_rate_bucket{le=\"0.1\"}") <= one);
    // No live per-request accumulators remain.
    let lease = st.slot.as_ref().unwrap().current_for_test().expect("loaded");
    assert_eq!(lease.offload.as_ref().unwrap().store.request_hit_rate().count, after[7] as u64);
    drop(lease);
    drop_and_wait(st);
}

/// OFFL-02: misses run on the CPU while hits run on the GPU; deterministic
/// across two fresh servers.
// covers: OFFL-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offl02_cpu_concurrent() {
    let _g = serial();
    // CUDA: the Large fixture (bigger GEMMs keep the GPU busy past the CPU-miss
    // start) with a pageable arena, so prefill misses stay on the CPU (no ring
    // streaming) and overlap in prefill as well as decode.
    let spec = if ON_CUDA { OffloadFixture::Large } else { OffloadFixture::Default };
    let (dir, _info) = fixture(spec);
    let cfg = offload_config(dir.path(), |c| {
        c.expert_cache_slots = Some(4);
        if ON_CUDA {
            c.expert_pin_gib = Some(0.0);
        }
    });
    let prompt = "concurrency check: misses on the cpu, hits on the gpu, all at once, \
                  with a prompt long enough that prefill runs real GEMMs on both sides";
    let st = state(&cfg);
    let (a, _) = chat(&st, prompt, 12).await;
    let t = metrics_text(&st).await;
    let (cpu, hits, ovl) = (
        metric(&t, "crabinfer_expert_cpu_computed_total"),
        metric(&t, "crabinfer_expert_hits_total"),
        metric(&t, "crabinfer_expert_layers_overlapped_total"),
    );
    println!("offl02: cpu_computed={cpu} hits={hits} overlapped={ovl}");
    assert!(cpu > 0.0 && hits > 0.0, "{t}");
    if ON_CUDA {
        assert!(ovl > 0.0, "GPU hits overlapped CPU misses in at least one layer\n{t}");
    } else {
        assert_eq!(ovl, 0.0, "host backend never overlaps");
    }
    drop_and_wait(st);
    // Same greedy request on a fresh server: identical text.
    let st2 = state(&cfg);
    let (b, _) = chat(&st2, prompt, 12).await;
    assert_eq!(a, b, "greedy output differs across fresh servers");
    drop_and_wait(st2);
}

/// `--dump-routing`: one JSONL record per (step, MoE layer, phase) with top-k
/// ids; refused without `--expert-offload`.
// covers: OFFL-08
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dump_routing_jsonl_http() {
    let _g = serial();
    let (dir, info) = fixture(OffloadFixture::Default);
    let path = dir.path().join("trace.jsonl");
    let st = state(&offload_config(dir.path(), |c| c.dump_routing = Some(path.clone())));
    chat(&st, "routing trace please", 5).await;
    drop_and_wait(st); // flushes the writer
    let text = std::fs::read_to_string(&path).unwrap();
    let recs: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).expect("valid JSON")).collect();
    let layers = moe_layers(&info) as u64;
    let k = info.params.top_k;
    let pre = recs.iter().filter(|r| r["phase"] == "prefill").count() as u64;
    let dec = recs.iter().filter(|r| r["phase"] == "decode").count() as u64;
    println!("dump_routing: {} records ({pre} prefill, {dec} decode)", recs.len());
    assert!(pre >= layers && pre % layers == 0, "{text}");
    assert!(dec >= 4 * layers && dec % layers == 0, "5 tokens: >= 4 decode steps\n{text}");
    let mut last = (0u64, 0u64);
    for (i, r) in recs.iter().enumerate() {
        let key = (r["step"].as_u64().unwrap(), r["layer"].as_u64().unwrap());
        assert!(key.1 < layers);
        assert!(i == 0 || key >= last, "step order");
        last = key;
        for row in r["ids"].as_array().unwrap() {
            let row = row.as_array().unwrap();
            assert_eq!(row.len(), k);
            assert!(row.iter().all(|e| e.as_u64().unwrap() < info.params.num_experts as u64));
        }
    }
    // Refused without offload.
    let mut c = offload_config(dir.path(), |c| c.dump_routing = Some(path.clone()));
    c.expert_offload = false;
    let e = crabinfer_server::build_state(&c).err().expect("refused").to_string();
    assert!(e.contains("--dump-routing"), "{e}");
}
