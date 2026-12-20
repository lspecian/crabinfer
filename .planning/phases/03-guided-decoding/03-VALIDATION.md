---
phase: 3
slug: guided-decoding
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-03-13
---

# Phase 3 — Validation Strategy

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
| 3-00-01 | 00 | 0 | ALL | stub | `cargo test -p crabinfer-core --no-default-features -- guided_decoding_tests` | W0 creates | ⬜ pending |
| 3-01-01 | 01 | 1 | GDEC-01 | unit | `cargo test -p crabinfer-core --no-default-features -- guided_decoding::tests::test_json_schema` | W0 stub | ⬜ pending |
| 3-01-02 | 01 | 1 | GDEC-02 | unit | `cargo test -p crabinfer-core --no-default-features -- guided_decoding::tests::test_regex` | W0 stub | ⬜ pending |
| 3-02-01 | 02 | 1 | GDEC-03 | unit | `cargo test -p crabinfer-core --no-default-features -- guided_decoding::tests::test_logit_mask` | W0 stub | ⬜ pending |
| 3-02-02 | 02 | 1 | GDEC-04 | unit | `cargo test -p crabinfer-core --no-default-features -- guided_decoding::tests::test_mask_overhead` | W0 stub | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] Test stubs for JSON Schema constraint (GDEC-01)
- [ ] Test stubs for regex DFA constraint (GDEC-02)
- [ ] Test stubs for token-level masking integration (GDEC-03)
- [ ] Test stubs for overhead measurement (GDEC-04)

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| End-to-end JSON Schema constrained generation | GDEC-01 | Requires model inference | Send request with json_schema response_format, validate output |
| <5% overhead measurement | GDEC-04 | Requires GPU benchmarking | Compare latency with/without constraints |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
