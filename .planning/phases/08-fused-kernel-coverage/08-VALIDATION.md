---
phase: 08
slug: fused-kernel-coverage
status: complete
nyquist_compliant: true
wave_0_complete: true
created: 2026-04-18
---

# Phase 08 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust built-in test (`cargo test`) |
| **Config file** | none — standard Cargo workspace |
| **Quick run command** | `cargo test -p crabinfer-core serving::models --lib` |
| **Full suite command** | `cargo test --workspace` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `cargo test -p crabinfer-core serving::models --lib 2>&1 | tail -5`
- **After every plan wave:** Run `cargo test --workspace 2>&1 | tail -10`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 08-01-01 | 01 | 1 | KERN-01 | unit | `cargo test -p crabinfer-core deepseek::tests::test_deepseek_fused_linear_matches_unfused --lib` | ✅ | ✅ green |
| 08-01-02 | 01 | 1 | KERN-01 | unit | `cargo test -p crabinfer-core mistral::tests::test_mistral_fused_linear_matches_unfused --lib` | ✅ | ✅ green |
| 08-01-03 | 01 | 1 | KERN-01 | unit | `cargo test -p crabinfer-core phi3::tests::test_phi3_fused_linear_matches_unfused --lib` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `crabinfer-core/src/serving/models/deepseek.rs` — add `test_deepseek_fused_linear_matches_unfused` in existing `mod tests`
- [x] `crabinfer-core/src/serving/models/mistral.rs` — add `test_mistral_fused_linear_matches_unfused`
- [x] `crabinfer-core/src/serving/models/phi3.rs` — add `test_phi3_fused_linear_matches_unfused`

*All three test files already exist; only new test functions needed in existing `#[cfg(test)] mod tests` blocks.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| CUDA backend actually uses the fused kernel (not default fallback) for DeepSeek/Mistral/Phi3 | KERN-01 | Requires H100/GPU hardware; CpuBackend tests cover the wiring but not the CUDA-specific dispatch | 1. Build with `--features cuda` 2. Run a small prompt through each model 3. Confirm logs/profiler show fused kernel dispatch |
| Generation quality matches unfused path on a real checkpoint | KERN-01 | Requires loaded model weights (multi-GB) | 1. Generate N tokens with fused path 2. Force unfused via feature flag 3. Confirm identical/near-identical outputs |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-12-19 (Phase 11 plan 06)

**Evidence:** Verified 2026-12-19 (cuda,providers --lib): test_{deepseek,mistral,phi3}_fused_linear_matches_unfused pass. CUDA dispatch manual item: exercised by CUDA suite on RTX 3060 (940 core tests).
