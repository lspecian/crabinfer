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
(not run yet)
<!-- verdict:end -->

## Notes

- Dev-profile binary: the disk was nearly full and shared, so no separate fat-LTO release tree was
  built. Teardown order, the release gate and the measured quantities do not depend on the
  optimization level; load times would be shorter in release.
- MemAvailable is a whole-machine reading on a machine shared with another build; the RssAnon
  check on the server PID is the precise host-RAM signal.
