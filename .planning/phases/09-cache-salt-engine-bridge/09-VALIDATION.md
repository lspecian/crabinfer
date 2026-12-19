---
phase: 09
slug: cache-salt-engine-bridge
status: complete
nyquist_compliant: true
wave_0_complete: true
created: 2026-06-20
---

# Phase 09 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust built-in (`#[test]`) via cargo |
| **Config file** | none — standard cargo test |
| **Quick run command** | `cargo test -p crabinfer-core --lib serving::scheduler 2>&1 \| tail -5` |
| **Full suite command** | `cargo test -p crabinfer-core --lib 2>&1 \| tail -10` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run quick command
- **After every plan wave:** Run full suite command
- **Before `/gsd:verify-work 9`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 09-01-01 | 01 | 1 | PCCH-01 | unit | `cargo test -p crabinfer-core --lib serving::scheduler::tests::test_cache_salt_isolation` | ✅ | ✅ green |
| 09-01-02 | 01 | 1 | PCCH-01 | unit | `cargo test -p crabinfer-core --lib serving::scheduler::tests::test_cache_salt_shared_hit` | ✅ | ✅ green |
| 09-01-03 | 01 | 1 | PCCH-01 | unit | `cargo test -p crabinfer-core --lib serving::scheduler::tests::test_cache_no_salt_backward_compat` | ✅ | ✅ green |
| 09-01-04 | 01 | 1 | PCCH-01 | unit | `cargo test -p crabinfer-core --lib serving::scheduler::tests::test_register_completed_blocks_chunked` | ✅ | ✅ green |
| 09-02-01 | 02 | 2 | PCCH-02 | unit | `cargo test -p crabinfer-core --lib serving::worker_pool::tests::test_cache_aware_routing_with_salt` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `crabinfer-core/src/serving/scheduler.rs` — add `test_cache_salt_isolation`, `test_cache_salt_shared_hit`, `test_cache_no_salt_backward_compat`, `test_register_completed_blocks_chunked` in existing `#[cfg(test)] mod tests`
- [x] `crabinfer-core/src/serving/worker_pool.rs` — add `test_cache_aware_routing_with_salt` in existing test module

*No new test framework needed — cargo test works today.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| End-to-end tenant isolation via HTTP | PCCH-01 | Requires running server + multi-request HTTP client | 1. Start server 2. POST same prompt twice with `cache_salt: "a"` and `cache_salt: "b"` 3. Confirm via `/metrics` that prefix cache hit count = 0 across the two |
| Cache-aware routing dispatches different-salt requests to different workers | PCCH-02 | Requires multi-worker server with load | 1. `--workers 4 --routing-policy cache-aware` 2. Issue 8 requests across 2 salts 3. Confirm routing distribution differs from prefix-overlap-only |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-12-19 (Phase 11 plan 06)

**Evidence:** Verified 2026-12-19 (cuda,providers --lib): test_cache_salt_isolation, test_cache_salt_shared_hit, test_cache_no_salt_backward_compat, test_register_completed_blocks_chunked, test_cache_aware_routing_with_salt pass.
