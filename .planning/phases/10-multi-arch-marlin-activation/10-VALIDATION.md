---
phase: 10
slug: multi-arch-marlin-activation
status: complete
nyquist_compliant: true
wave_0_complete: true
created: 2026-07-01
---

# Phase 10 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust built-in (`#[test]`) via cargo |
| **Config file** | `Cargo.toml` workspace |
| **Quick run command** | `cargo test -p crabinfer-core marlin 2>&1 \| tail -10` |
| **Full suite command** | `cargo test -p crabinfer-core 2>&1 \| tail -10` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run quick command
- **After every plan wave:** Run full suite command
- **Before `/gsd:verify-work 10`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 10-01-01 | 01 | 1 | QLOAD-03 | unit | `cargo test -p crabinfer-core test_phi3_activate_marlin` | ✅ | ✅ green |
| 10-01-02 | 01 | 1 | QLOAD-03 | unit | `cargo test -p crabinfer-core test_mistral_activate_marlin` | ✅ | ✅ green |
| 10-01-03 | 01 | 1 | QLOAD-03 | unit | `cargo test -p crabinfer-core test_deepseek_activate_marlin` | ✅ | ✅ green |
| 10-01-04 | 01 | 1 | QLOAD-03 | regression | `cargo test -p crabinfer-core` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `crabinfer-core/src/serving/models/phi3.rs` — add `activate_marlin` method + `test_phi3_activate_marlin` in `#[cfg(test)] mod tests`
- [x] `crabinfer-core/src/serving/models/mistral.rs` — add `activate_marlin` method + `test_mistral_activate_marlin`
- [x] `crabinfer-core/src/serving/models/deepseek.rs` — add `activate_marlin` method + `test_deepseek_activate_marlin`
- [x] `crabinfer-core/src/serving/safetensors_loader.rs` — wire `activate_marlin` calls in Phi3/Mistral/DeepSeekV2 early-return branches

*No new test framework needed — cargo test works today.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Actual Marlin CUDA kernel dispatch on Phi3/Mistral/DeepSeek GPTQ models | QLOAD-03 | Requires H100/GPU hardware + real GPTQ checkpoint | 1. Load `TheBloke/Mistral-7B-Instruct-v0.2-GPTQ` on CUDA 2. Profile forward pass, confirm Marlin kernel invoked (not naive dequant+matmul) |
| Throughput improvement (1.5-2x) on Phi3/Mistral/DeepSeek GPTQ | QLOAD-03 | Requires benchmark harness + real checkpoint | 1. Baseline throughput unfused 2. Fused throughput 3. Confirm 1.5-2x speedup |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-12-19 (Phase 11 plan 06)

**Evidence:** Verified 2026-12-19 (cuda,providers --lib): test_phi3_activate_marlin (3), test_mistral_activate_marlin (3), test_deepseek_activate_marlin (5) pass; full core suite 940 pass. Real-kernel throughput check is in scripts/h100-validate.sh (marlin).
