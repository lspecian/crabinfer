---
phase: 11-foundations-debt-harness
plan: 02
subsystem: testing
tags: [benchmark, pinned-memory, metrics, leak-detection]
provides:
  - "PinnedAccountant::global() process-wide pinned RAM accountant (Phase 14/16 must register)"
  - "crabinfer_pinned_host_bytes gauge in /metrics"
  - "scripts/ab_bench.py interleaved A/B harness with VRAM/RAM/pinned baseline checks, --self-test"
key-files:
  created: [scripts/ab_bench.py]
  modified: [crabinfer-core/src/serving/swap.rs, crabinfer-server/src/routes/health.rs, crabinfer-server/src/state.rs]
metrics:
  completed: 2026-12-19
---

# Phase 11 Plan 02: Pinned Accountant and A/B Harness Summary

PinnedAccountant wired into SwapBuffer pinned alloc/drop and exposed as `crabinfer_pinned_host_bytes`; `scripts/ab_bench.py` runs ABBA-interleaved server arms, reports median tok/s with A-vs-A' noise verdict and fails on VRAM/RAM/pinned leaks; dead guided-cache metrics removed.

## Commits
- 3a7fc67: pinned accountant + gauge + dead code removal
- 2cea272: ab_bench.py

## Deviations
- Gauge unit test targets a `pinned_gauge_text()` helper in health.rs instead of building a minimal AppState (AppState has no cheap constructor).
- CUDA pinned test creates a candle CUDA device first (cuMemAllocHost needs a current context).

## Real RTX 3060 run (smollm2-360m-q8, --serving, gpu-memory-utilization 0.5, 2 rounds x 5 req x 64 tok)
```
order: A0,B0,A'0,A'1,B1,A1
arm A : median 868.4 tok/s (req 848.5-954.6; rounds 871.5, 864.8) pinned=[0,0]
arm B (--enforce-eager): median 866.6 tok/s (rounds 870.0, 866.5)
arm A': median 861.0 tok/s (rounds 859.5, 861.1)
A vs B: delta -0.2% (A-vs-A' noise 0.9%) -> within noise
```
Exit 0: VRAM and MemAvailable returned to baseline after every server exit.

## Findings
- **`--swap-space 1` is a no-op in the server.** Run A vs `--swap-space 1`: pinned gauge stayed 0 in both arms. `SwapManager::new` has no callers outside swap.rs; `swap_space` is parsed in main.rs/config.rs/lib.rs but never wired into the serving engine. So no nonzero pinned gauge could be observed end-to-end; coverage comes from the CUDA unit test `pinned_swap_buffer_accounted`. Phase 14/16 will be the first real pinned consumers.
- Enforce-eager shows no difference from CUDA graphs on this tiny model (within noise).

## Verification
- `python3 scripts/ab_bench.py --self-test`: SELF-TEST OK
- CPU: core `pinned` 2 pass, server lib 92 pass
- CUDA: core lib 926 pass, server+cli 92 pass + tiny_moe_e2e pass

## Self-Check: PASSED
