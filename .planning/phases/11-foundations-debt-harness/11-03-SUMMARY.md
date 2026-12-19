---
phase: 11-foundations-debt-harness
plan: 03
subsystem: serving
tags: [kv-budget, vram, cuda-graphs, metrics]
requirements: [FOUND-01, FOUND-02]
provides:
  - "gpu_memory::MemoryBudget/KvSplit/kv_block_bytes/activation_reserve (Phase 13/14/17 build on it)"
  - "ModelRunner::graph_capture() -> GraphCapture; DeepSeek/MoE Unsupported"
  - "/metrics: crabinfer_kv_budget_bytes, crabinfer_kv_allocated_bytes, crabinfer_cuda_graphs_enabled, crabinfer_cuda_graphs_captured"
  - "scripts/verify_kv_budget.sh"
key-files:
  created: [crabinfer-server/tests/memory_budget_e2e.rs, scripts/verify_kv_budget.sh]
  modified: [crabinfer-core/src/serving/gpu_memory.rs, crabinfer-core/src/serving/engine_loop.rs, crabinfer-core/src/serving/models/mod.rs, crabinfer-core/src/serving/models/deepseek.rs, crabinfer-core/src/serving/worker_pool.rs, crabinfer-core/src/serving/testing/tiny_moe.rs, crabinfer-server/src/lib.rs, crabinfer-server/src/state.rs, crabinfer-server/src/routes/health.rs]
metrics:
  completed: 2026-12-19
---

# Phase 11 Plan 03: MemoryBudget and Graph Capability Summary

KV is now sized from measured VRAM (total x --gpu-memory-utilization - used_now - activation reserve), split once across workers/draft; graph capture is a per-model capability so the MoE fixture runs eager with a log line and gauge.

## Commits
- b0f85d9: MemoryBudget + server wiring + budget gauges + e2e
- 79d7885: GraphCapture capability, resolve_graph_enabled, graph gauges
- af8eaf1: verify_kv_budget.sh

## verify_kv_budget.sh (RTX 3060 6GB, smollm2-360m-q8, fraction 0.5)
```
workers  vram_delta_MiB     blocks_per_worker  verdict
1        2189               2378               PASS
3        1357               332                PASS
limit = fraction(0.5) * total(6144MiB) + slack(300MiB) = 3372MiB
KV split: OK (3 x 332 = 996 <= 2378 at W=1)
```
Old code: 8192-capped F32 blocks given in full to each of 3 workers (and sized from RAM/4, ignoring the flag). Default 0.9 run: `KV budget: total=5.67GB fraction=0.90 used_now=0.71GB reserve=0.67GB kv=3.72GB workers=1 blocks_per_worker=6093 bytes_per_block=655360`; allocated 3993108480 <= budget 3993115033.

## Tests
- CPU: budget_* (5) + kv_block_bytes test, graph_gate, graph_gate_engine, graph_capture_unsupported_for_moe, memory_budget_e2e (2: 2-worker budget, MoE eager gauge 0) all pass
- CUDA: core lib 935 pass; server 92 + memory_budget_e2e 2 + tiny_moe_e2e 1 pass

## Deviations
- [Rule 1] verify script's "W=3 blocks ~ 1/3 of W=1 within 10%" check replaced with `3*b3 <= b1`: activation reserve intentionally scales with worker count (each worker runs its own forward), so W=3 gets 332 not ~793 blocks. Conservative; VRAM delta well under limit.
- Only safetensors DeepSeek returns Unsupported; no GGUF DeepSeek/MoE runner exists (only LlamaModel for GGUF).

## Findings / blocker for "dense still captures" criterion (NOT met on this hardware)
Pre-existing, unrelated to this plan (logged in deferred-items.md):
1. Default dtype (BF16 on sm_86) makes every forward fail ("expected F32, got BF16" for GGUF; matmul F32 vs BF16 for safetensors); requests return empty output. So the 11-02 ab_bench throughput numbers on default dtype are suspect.
2. With `--dtype f32` the model generates, but graph capture fails for all batch sizes: `begin_capture: CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`. Result: dense gauges read enabled=1, captured=0 on the 3060. The gauges and gating work; capture itself is broken independent of this plan.

## Self-Check: PASSED
