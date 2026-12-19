---
phase: 11-foundations-debt-harness
plan: 01
subsystem: testing
tags: [moe, deepseek, fixtures, axum, test-harness]
requires: []
provides:
  - "write_tiny_moe(dir): deterministic DeepSeekV2-format tiny MoE model (feature test-fixtures)"
  - "crabinfer_server::build_state(&ServerConfig) and Default for ServerConfig"
  - "crabinfer-server/tests/ in-process HTTP harness (tower oneshot)"
affects: [12, 14, 15, 16, 11-05]
tech-stack:
  added: [tower (dev), tempfile (dev, server)]
  patterns: [in-process router tests, seeded xorshift fixtures]
key-files:
  created:
    - crabinfer-core/src/serving/testing/mod.rs
    - crabinfer-core/src/serving/testing/tiny_moe.rs
    - crabinfer-server/tests/tiny_moe_e2e.rs
  modified:
    - crabinfer-core/Cargo.toml
    - crabinfer-core/src/serving/mod.rs
    - crabinfer-core/src/serving/models/deepseek.rs
    - crabinfer-core/src/serving/kernels/mod.rs
    - crabinfer-server/src/lib.rs
    - crabinfer-server/Cargo.toml
key-decisions:
  - "Fixture: hidden 64, 4 heads, nope 8/rope 8/v 16, kv_lora 16, 3 layers (0 dense), 8 experts top-2 + 1 shared, expert inner 32, vocab 128, max_pos 1024"
  - "Tokenizer: WordLevel, Split regex (?s). Isolated, Lowercase normalizer; llama3 + chatml specials as added tokens; <|endoftext|>=id 0"
metrics:
  duration: 25min
  completed: 2026-12-19
---

# Phase 11 Plan 01: Tiny-MoE Fixture and HTTP Harness Summary

Deterministic synthetic DeepSeekV2 MoE fixture that loads and generates on CPU through the real server router with no network, plus the reusable `build_state()` test harness.

## Tasks
1. Fixture writer + CPU forward proof: commit 2381170
2. build_state split + HTTP e2e: commit b12414a

## Deviations from Plan

**1. [Rule 1 - Bug] DeepSeek CPU forward failed: "input has to be contiguous"**
- Found during: Task 1 (generation test; first run looked green until finish_reason was asserted)
- Fix: `kv_a.narrow(...)` latent made `.contiguous()` before `kv_a_norm` in `MlaLayer::forward` (models/deepseek.rs)
- Regression coverage: `tiny_moe_generates_tokens_on_cpu` asserts finish reason is MaxTokens/EndOfSequence (not Cancelled)

**2. [Rule 3 - Blocking] CPU device got CUDA backend in cuda-feature builds**
- Issue: `detect_backend` returned CudaBackend for `Device::Cpu` ("expected CUDA tensor"), failing the CPU generation test in the CUDA suite
- Fix: `detect_backend` returns `CpuBackend` when the device is CPU (crabinfer-core/src/serving/kernels/mod.rs, outside the plan's file list, minimal)
- Commit: b12414a

The two planned e2e tests (chat completion, metrics) are one test function, `tiny_moe_chat_completion_and_metrics`, because the metrics assertion depends on the completion.

## Notes for later phases
- DeepSeek `sdpa_attention` attends only within the current chunk (no cache read), so decode steps attend to themselves only; output is finite but not semantically correct. Phase 12 should address with routing/attention correctness. Not touched here.
- Server architecture mapping sends `deepseek_v2` to the "llama" chat template (llama3 specials), which the fixture tokenizer supports.

## Verification
- `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib`: 894 pass (5 tiny_moe)
- `cargo test -p crabinfer-server --no-default-features --features cpu-only --test tiny_moe_e2e`: pass; lib 91 pass
- Workspace `--no-run` (cpu-only,providers) compiles
- CUDA: core lib 923 pass (918 baseline + 5 new), server+cli 91 pass + e2e pass

## Self-Check: PASSED
