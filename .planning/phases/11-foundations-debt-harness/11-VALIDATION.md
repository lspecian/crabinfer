---
phase: 11
slug: foundations-debt-harness
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-12-19
---

# Phase 11 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust `#[test]` / `#[tokio::test]` via cargo; Python stdlib self-test for bench script |
| **Config file** | workspace `Cargo.toml` (none separate) |
| **Env prefix (rimini)** | `export PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86` |
| **Quick run command** | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers --lib <filter>` |
| **Full suite command** | `cargo test -p crabinfer-core --no-default-features --features cuda,providers --lib && cargo test -p crabinfer-server -p crabinfer-cli --no-default-features --features cuda` |
| **Estimated runtime** | quick < 30 s (incremental); full ~3–10 min incl. CUDA build |

---

## Sampling Rate

- **After every task commit:** CPU quick-run filter for the touched module
- **After every plan wave:** full suite (counts must stay ≥ 918 core / 91 server, plus new tests)
- **Before `/gsd:verify-work`:** full suite green + 3060 manual checks recorded in SUMMARY
- **Max feedback latency:** 60 seconds for quick runs

---

## Per-Task Verification Map

| Req | Behavior | Test Type | Automated Command | File Exists | Status |
|-----|----------|-----------|-------------------|-------------|--------|
| FOUND-01 | `MemoryBudget` splits KV across N workers, never exceeds fraction | unit | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers --lib gpu_memory::tests::budget` | ❌ W0 | ⬜ pending |
| FOUND-01 | Real VRAM ≤ fraction with `--workers 3` on 3060 | script | `scripts/verify_kv_budget.sh` | ❌ W0 | ⬜ pending |
| FOUND-02 | Graph gate: Unsupported → disabled w/ reason; dense → enabled | unit | `... --lib engine_loop::tests::graph_gate` | ❌ W0 | ⬜ pending |
| FOUND-02 | DeepSeek reports Unsupported; Llama Supported | unit | `... --lib graph_capture` | ❌ W0 | ⬜ pending |
| FOUND-01 | HTTP: KV budget shared across two workers stays within the fraction | e2e | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test memory_budget_e2e kv_budget_shared_across_two_workers` | ✅ | ✅ green |
| FOUND-02 | HTTP: MoE fixture serves eager (graphs disabled with reason) without --enforce-eager | e2e | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test memory_budget_e2e moe_fixture_runs_eager_without_enforce_flag` | ✅ | ✅ green |
| FOUND-03 | Tiny-MoE fixture loads; CPU forward gives finite logits | unit | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib tiny_moe` | ❌ W0 | ⬜ pending |
| FOUND-03 | Server generates via fixture, no network | integration | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test tiny_moe_e2e` | ❌ W0 | ⬜ pending |
| FOUND-04 | Bench interleaving + baseline-failure exit code | script self-test | `python3 scripts/ab_bench.py --self-test` | ❌ W0 | ⬜ pending |
| FOUND-04 | `crabinfer_pinned_host_bytes` gauge tracks pinned allocs | unit | `... --lib pinned` | ❌ W0 | ⬜ pending |
| FOUND-05 | Dead code removed, builds clean | build+grep | `cargo build -p crabinfer-server --no-default-features --features cpu-only && ! grep -rn update_guided_cache_stats crabinfer-server/src` | n/a | ⬜ pending |
| FOUND-05 | VERIFICATION docs exist, nyquist flags flipped | grep | `test -f .planning/phases/01-model-loading-and-quantization/01-VERIFICATION.md` | ❌ | ⬜ pending |
| FOUND-06 | Validation script lints and runs locally | script | `bash -n scripts/h100-validate.sh && scripts/h100-validate.sh --local` | ❌ | ⬜ pending |
| PNORM-01 | Billing-header strip unit cases; array-form `system` accepted | unit | `cargo test -p crabinfer-server --no-default-features --features cpu-only prompt_normalize` | ❌ W0 | ⬜ pending |
| PNORM-01 | Replay: requests differing only in `cch` → prefix-hit counters rise | integration | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test anthropic_prefix` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `crabinfer-core/src/serving/testing/tiny_moe.rs` + `test-fixtures` feature (FOUND-03)
- [ ] First CPU `forward()` of tiny DeepSeek (de-risk)
- [ ] `build_state()` split out of `run_server`; `crabinfer-server/tests/` with `tower`/`tempfile` dev-deps
- [ ] `MemoryBudget` pure-function tests (FOUND-01)
- [ ] `scripts/ab_bench.py --self-test` stub harness (FOUND-04)
- [ ] Billing-header line format confirmed (redacted capture; no private prompt content committed)

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| VRAM within fraction across workers | FOUND-01 | needs real GPU + nvidia-smi | run `scripts/verify_kv_budget.sh` on 3060, record in SUMMARY |
| Dense model captures CUDA graphs | FOUND-02 | needs real GPU + model | serve SmolLM2 GGUF, check `crabinfer_cuda_graphs_captured > 0` |
| Real A/B bench run | FOUND-04 | needs real GPU | `python3 scripts/ab_bench.py --rounds 3 ...`, record |
| H100 validation | FOUND-06 | paid Vast.ai rental, human-gated | user rents H100, runs `scripts/h100-validate.sh`, executor fills docs |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 60s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
