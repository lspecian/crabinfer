---
phase: 06
slug: embedding-model-loader
status: complete
nyquist_compliant: true
wave_0_complete: true
created: 2026-04-04
---

# Phase 06 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust built-in (`cargo test`) |
| **Config file** | `Cargo.toml` (workspace) |
| **Quick run command** | `cargo test -p crabinfer-core serving::models::bert -- --nocapture` |
| **Full suite command** | `cargo test --workspace` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `cargo test -p crabinfer-core serving::models -- --nocapture 2>&1 | tail -5`
- **After every plan wave:** Run `cargo test --workspace 2>&1 | tail -20`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 06-01-01 | 01 | 1 | EMBD-02 | unit | `cargo test -p crabinfer-core test_bert_embed_shape` | ✅ | ✅ green |
| 06-01-02 | 01 | 1 | EMBD-02 | unit | `cargo test -p crabinfer-core test_nomic_bert_config_parse` | ✅ | ✅ green |
| 06-01-03 | 01 | 1 | EMBD-02 | unit | `cargo test -p crabinfer-core test_detect_architecture_bert` | ✅ | ✅ green |
| 06-01-04 | 01 | 1 | EMBD-02 | unit | `cargo test -p crabinfer-core test_detect_architecture_nomic_bert` | ✅ | ✅ green |
| 06-01-05 | 01 | 1 | EMBD-02 | unit | `cargo test -p crabinfer-core test_bert_mean_pool` | ✅ | ✅ green |

---

## Wave 0 Requirements

- [x] `crabinfer-core/src/serving/models/bert.rs` — new file; covers EMBD-02 unit tests
- [x] Test stubs in `crabinfer-core/src/serving/safetensors_loader.rs` for `test_detect_architecture_bert` and `test_detect_architecture_nomic_bert`
- [x] No framework install needed (cargo test already works)

*If none: "Existing infrastructure covers all phase requirements."*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| embed() vectors for related texts have cosine sim > 0.5 | EMBD-02 | Requires downloading nomic-embed model (~500MB) | 1. `crabinfer serve --model nomic-ai/nomic-embed-text-v1.5` 2. `POST /v1/embeddings` with related/unrelated text pairs 3. Verify cosine sim > 0.5 for related |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-12-19 (Phase 11 plan 06)

**Evidence:** Verified 2026-12-19 (cuda,providers --lib): test_bert_embed_shape, test_nomic_bert_config_parse, test_detect_architecture_bert (2), test_detect_architecture_nomic_bert, test_bert_mean_pool (2) pass. Manual cosine check automated in scripts/h100-validate.sh (embed).
