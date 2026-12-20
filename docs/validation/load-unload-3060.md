# Load/unload validation on the RTX 3060 (17-05, OPS-02 / OPS-03)

Does `POST /unload` (and the idle unload) really give the GPU and the pinned
host RAM back, every time, on real hardware? This file is the evidence: an
in-process 10-cycle test on three engine kinds and an out-of-process 10-cycle
run against a real model, both judged by the release gate in force.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, driver 580.178.04, CUDA 12.0 toolkit (sm_86)
- Host: 31.5 GiB RAM, Linux 7.0.0-44-generic
- Build: `crabinfer-server --no-default-features --features cuda` (dev profile with `CARGO_PROFILE_DEV_DEBUG=0`; see the note below)
- The GPU is shared with another executor; every run held `flock /tmp/crabinfer-gpu.lock` for its whole lifetime and began with an empty `nvidia-smi --query-compute-apps`.

## Gate in force

`GATE: A` (17-01-SUMMARY.md), `lifecycle::RELEASE_GATE = ReleaseGate::ContextInactive`, `/metrics`
`crabinfer_release_gate{gate="context_inactive"} 1`.

- **Gate A (context_inactive):** after every unload `cuDevicePrimaryCtxGetState` reports the
  primary context inactive (`crabinfer_cuda_context_active 0`), the server PID is absent from
  `nvidia-smi --query-compute-apps` (<= 16 MiB counts as absent) and GPU `memory.used` <= B0 + 64 MiB.
- Gate B (fallback, OPS-02 partial; not in force): per-process VRAM <= B_ctx + 64 MiB and slope
  < 16 MiB/cycle over cycles 2..N.
- Both gates: the pinned-bytes accountant equals its baseline after every unload, `crabinfer_engines_live 0`.
  Out of process also: RssAnon <= R1 + 256 MiB with slope < 16 MiB/cycle over cycles 2..N, and
  MemAvailable no more than `AB_RAM_TOL_MIB` below B0.

The Rust `lifecycle::evaluate_gate` and its Python mirror in `scripts/verify_load_unload.py`
(`--self-test` runs the Rust unit-test cases) decide the verdicts.

## In-process: `crabinfer-server/tests/ops_lifecycle_cuda.rs`

`CRABINFER_EXPECT_GATE=A flock /tmp/crabinfer-gpu.lock cargo test -p crabinfer-server --no-default-features --features cuda --test ops_lifecycle_cuda -- --test-threads=1 --nocapture`

Every scenario starts with `--lazy` (context inactive and PID not listed before the first load),
then runs 10 x (POST /load, greedy chat, POST /unload) through the real router.

| Scenario | Fixture | Cycles | ctx after every unload | PID in compute-apps after unload | PID VRAM loaded | pinned loaded -> after | load s | teardown s | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| dense | tiny_llama, f32 | 10 | inactive (10/10) | absent (10/10) | 680 MiB | 0 -> 0 | 0.22-1.93 (first load builds kernels) | 0.095-0.110 | PASS (gate A) |
| offload | Phase 14 offload fixture, `expert_pin_gib 1` (pinned arena) | 10 | inactive (10/10) | absent (10/10) | 174 MiB | 2,785,280 -> 0 B | 0.27-0.31 | 0.084-0.095 | PASS (gate A) |
| host_tier | tiny_llama, 24 GPU KV blocks, `host_kv_cache_mib 8` (forced demotions) | 10 | inactive (10/10) | absent (10/10) | 168 MiB | 8,388,608 -> 0 B | 0.20-0.21 | 0.076-0.087 | PASS (gate A) |

Also asserted per cycle: `crabinfer_engines_live 0`; offload: `crabinfer_expert_arena_bytes`,
`crabinfer_expert_arena_pinned_bytes` and `crabinfer_host_ram_reserved_bytes{consumer="expert_arena"}`
> 0 while loaded and 0 after each unload; host tier: `crabinfer_host_ram_reserved_bytes{consumer="host_kv"}`
> 0 while loaded and 0 after each unload. Test time 15.2 s.

## Out of process: `scripts/verify_load_unload.py`

`flock /tmp/crabinfer-gpu.lock python3 -I scripts/verify_load_unload.py --bin target/debug/crabinfer-server --model Qwen/Qwen2.5-0.5B-Instruct --cycles 10 --idle-unload 3 --expect-gate A --doc docs/validation/load-unload-3060.md --evidence-out docs/validation/load-unload-3060.evidence.json`

The server runs with `--serving --lazy --idle-unload 3`; 10 API cycles, then one idle cycle (a
chat, then the idle unload). Raw samples are in `load-unload-3060.evidence.json`. The block below
is written by the script.

<!-- verdict:begin -->

Written by `scripts/verify_load_unload.py` at 2026-12-20T01:05:30.555803+00:00.

- commit: `d866fd9e1267df198d47c7bca938494de9227c78` (tree_clean: true)
- model: `Qwen/Qwen2.5-0.5B-Instruct`; gate: A (`context_inactive`)
- B0: memory.used 18 MiB, MemAvailable 28357 MiB; pinned after start 0 B; R1 (RssAnon, cycle 1) 320 MiB; RssAnon slope (cycles 2..N) 0.06 MiB/cycle; MemAvailable tol 256 MiB (cycles vs cycle 1; after exit vs B0: 28159 MiB)
- lazy start: {"pid": 3608032, "ctx_active": 0.0, "listed_in_compute_apps": false, "proc_vram_mib": null, "model_loads_total": 0.0, "pinned_bytes": 0, "rss_anon_mib": 105.43359375}

| cycle | load s | teardown s | PID VRAM loaded MiB | PID VRAM after MiB | memory.used MiB | ctx | pinned B | RssAnon MiB | MemAvailable MiB | gate_ok |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.50 | 0.270 | 4832 | absent | 50 | false | 0 | 320 | 27943 | true |
| 2 | 1.08 | 0.255 | 4854 | absent | 50 | false | 0 | 320 | 27777 | true |
| 3 | 1.08 | 0.268 | 4864 | absent | 50 | false | 0 | 320 | 27833 | true |
| 4 | 1.08 | 0.250 | 4864 | absent | 50 | false | 0 | 321 | 27779 | true |
| 5 | 1.10 | 0.252 | 4860 | absent | 50 | false | 0 | 321 | 27852 | true |
| 6 | 1.08 | 0.256 | 4854 | absent | 50 | false | 0 | 321 | 27853 | true |
| 7 | 1.09 | 0.254 | 4854 | absent | 50 | false | 0 | 321 | 27834 | true |
| 8 | 1.08 | 0.265 | 4860 | absent | 50 | false | 0 | 321 | 27744 | true |
| 9 | 1.08 | 0.264 | 4860 | absent | 50 | false | 0 | 321 | 27708 | true |
| 10 | 1.08 | 0.263 | 4854 | absent | 50 | false | 0 | 321 | 27728 | true |
| idle (3.4 s) | - | - | 4904 | absent | 50 | false | 0 | 321 | 27926 | - |

VERDICT: PASS (gate A)

<!-- verdict:end -->

## Notes

- Dev-profile binary: the disk was nearly full and shared, so no separate fat-LTO release tree was
  built. Teardown order, the release gate and the measured quantities do not depend on the
  optimization level; load times would be shorter in release.
- MemAvailable is a whole-machine reading on a machine shared with another build; the RssAnon
  check on the server PID is the precise host-RAM signal.
- 30B offload rows (quiet-GPU window, 2026-12-20): Qwen3-30B-A3B-GPTQ-Int4 with `--expert-offload`,
  3 API cycles plus 1 idle cycle on the release build. The result was `VERDICT: PASS (gate A)`:
  15.19 GiB pinned per load, `pinned 0 B` and the PID absent after every unload, and teardown in
  1.34-1.37 s. See `load-unload-3060-offload.md` and `load-unload-3060-offload.evidence.json`.
