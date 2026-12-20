---
phase: 2
slug: performance-optimization
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-03-13
---

# Phase 2 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust `#[test]` + `cargo test` |
| **Config file** | `Cargo.toml` (workspace) |
| **Quick run command** | `cargo test -p crabinfer-core --no-default-features --lib serving` |
| **Full suite command** | `cargo test -p crabinfer-core --no-default-features && cargo test -p crabinfer-server` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `cargo test -p crabinfer-core --no-default-features --lib serving`
- **After every plan wave:** Run `cargo test -p crabinfer-core --no-default-features && cargo test -p crabinfer-server`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 2-00-01 | 00 | 0 | ALL | stub | `cargo test -p crabinfer-core --no-default-features -- fused_layernorm_tests arena_tests tokenizer_tests` | W0 creates | ⬜ pending |
| 2-01-01 | 01 | 1 | KERN-01 | unit | `cargo test -p crabinfer-core --no-default-features -- fused_layernorm` | W0 stub | ⬜ pending |
| 2-01-02 | 01 | 1 | KERN-02 | unit | `cargo test -p crabinfer-core --no-default-features -- kernel_backend_layernorm` | W0 stub | ⬜ pending |
| 2-02-01 | 02 | 1 | MOPT-01 | unit | `cargo test -p crabinfer-core --no-default-features -- arena_alloc` | W0 stub | ⬜ pending |
| 2-02-02 | 02 | 1 | MOPT-02 | unit | `cargo test -p crabinfer-core --no-default-features -- buffer_pool` | W0 stub | ⬜ pending |
| 2-02-03 | 02 | 1 | MOPT-03 | unit | `cargo test -p crabinfer-core --no-default-features -- zero_alloc` | W0 stub | ⬜ pending |
| 2-03-01 | 03 | 1 | TOKN-01 | unit | `cargo test -p crabinfer-core --no-default-features -- parallel_tokenize` | W0 stub | ⬜ pending |
| 2-03-02 | 03 | 1 | TOKN-02 | unit | `cargo test -p crabinfer-core --no-default-features -- tokenizer_cache` | W0 stub | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] Test stubs for fused LayerNorm+linear kernel (KERN-01, KERN-02)
- [ ] Test stubs for arena allocator and buffer pool (MOPT-01, MOPT-02, MOPT-03)
- [ ] Test stubs for parallel tokenization and cache (TOKN-01, TOKN-02)

*Existing test infrastructure covers framework setup — only new test files needed.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Fused LayerNorm+linear on CUDA | KERN-01 | Requires CUDA GPU | Run model inference, verify fused kernel selected |
| Zero CUDA allocations in hot path | MOPT-03 | Requires CUDA profiling | Run nsys/nvprof during inference |
| Parallel tokenization throughput | TOKN-01 | Requires load testing | Benchmark with concurrent requests |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
