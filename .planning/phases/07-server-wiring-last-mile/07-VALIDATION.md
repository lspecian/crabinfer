---
phase: 07
slug: server-wiring-last-mile
status: complete
nyquist_compliant: true
wave_0_complete: true
created: 2026-04-05
---

# Phase 07 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust built-in test (`#[test]`, `#[cfg(test)]`) |
| **Config file** | none — cargo test discovers tests inline |
| **Quick run command** | `cargo test --package crabinfer-server -q 2>&1 \| tail -5` |
| **Full suite command** | `cargo test --workspace -q 2>&1 \| tail -10` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `cargo test --package crabinfer-server -q 2>&1 | tail -5`
- **After every plan wave:** Run `cargo test --workspace -q 2>&1 | tail -10`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 07-01-01 | 01 | 1 | WORK-03 | unit | `cargo test --package crabinfer-server test_routing_policy_toml -q` | ✅ | ✅ green |
| 07-01-02 | 01 | 1 | WORK-03 | unit | `cargo test --package crabinfer-server test_routing_policy_fallback -q` | ✅ | ✅ green |
| 07-02-01 | 02 | 1 | PCCH-01 | unit | `cargo test --package crabinfer-server test_cache_salt_deserialization -q` | ✅ | ✅ green |
| 07-02-02 | 02 | 1 | PCCH-01 | unit | `cargo test --package crabinfer-server test_cache_salt_default_none -q` | ✅ | ✅ green |
| 07-03-01 | 03 | 1 | TOKN-01 | unit | `cargo test --package crabinfer-server test_into_texts_batch -q` | ✅ | ✅ green |
| 07-04-01 | 04 | 1 | (flow) | unit | `cargo test --package crabinfer-server test_completion_request_deser -q` | ✅ | ✅ green |
| 07-04-02 | 04 | 1 | (flow) | unit | `cargo test --package crabinfer-server test_completion_response_ser -q` | ✅ | ✅ green |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [x] `crabinfer-server/src/config.rs` — add `test_routing_policy_toml` and `test_routing_policy_fallback` tests
- [x] `crabinfer-server/src/types/openai.rs` — add `test_cache_salt_deserialization` and `test_cache_salt_default_none` tests
- [x] `crabinfer-server/src/types/openai.rs` — add `CompletionRequest` and `CompletionResponse` types with `test_completion_request_deser` and `test_completion_response_ser` tests

*No new test framework install required — `cargo test` works today.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| `crabinfer serve --routing-policy cache-aware --workers 4` activates CacheAware end-to-end | WORK-03 | Requires running server with multi-worker model | 1. Start server with flag 2. Send 2 requests with shared prefix 3. Confirm logs show CacheAware route to same worker |
| `cache_salt` in request body isolates KV cache across tenants | PCCH-01 | Requires running server + repeated requests with different salts | 1. POST with `cache_salt: "a"` 2. POST same prompt with `cache_salt: "b"` 3. Confirm second request misses cache |
| `POST /v1/completions` returns valid completion | (flow) | Requires loaded model | 1. POST `{"model":"...","prompt":"hello"}` 2. Verify response has `choices[].text` and `object: "text_completion"` |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 30s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** approved 2026-12-19 (Phase 11 plan 06)

**Evidence:** Verified 2026-12-19 (crabinfer-server --features cuda): test_routing_policy_toml, test_cache_salt_deserialization, test_cache_salt_default_none, test_into_texts_batch, test_completion_request_deser, test_completion_response_ser pass. test_routing_policy_fallback does not exist; covered by test_routing_policy_{default_none,cli_override,env_override}.
