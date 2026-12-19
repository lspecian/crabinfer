---
phase: 11-foundations-debt-harness
plan: 04
subsystem: server
tags: [anthropic, prompt-normalization, prefix-cache, claude-code]
requires: [11-01, 11-03]
provides:
  - "/v1/messages accepts array system + tool/thinking/unknown blocks"
  - "Billing-header line stripping before templating (opt-out)"
  - "crabinfer_prompt_normalized_total counter"
affects: [11-05]
key-files:
  created:
    - crabinfer-server/src/prompt_normalize.rs
    - crabinfer-server/tests/anthropic_messages_e2e.rs
    - crabinfer-server/tests/fixtures/claude_code_request.redacted.json
  modified:
    - crabinfer-server/src/types/anthropic.rs
    - crabinfer-server/src/routes/anthropic.rs
    - crabinfer-server/src/routes/health.rs
    - crabinfer-server/src/state.rs
    - crabinfer-server/src/config.rs
    - crabinfer-server/src/lib.rs
    - crabinfer-server/src/main.rs
    - crabinfer-cli/src/cmd_serve.rs
decisions:
  - "Thinking / redacted_thinking / unknown blocks are dropped when flattening; image -> [image]; tool_use -> '[tool_use name=N] <json>'; tool_result -> '[tool_result] <text>'"
  - "Opt-out via --no-normalize-agent-headers (server binary), CRABINFER_NORMALIZE_AGENT_HEADERS=0 (env, also works for the CLI serve command), toml normalize_agent_headers"
metrics:
  tasks: 3
  completed: 2026-12-19
---

# Phase 11 Plan 04: Claude Code request parsing and billing-header normalization

Anthropic `/v1/messages` now parses real Claude Code requests (array `system`, tool/thinking/unknown blocks) and strips `x-anthropic-billing-header:` lines from the system prompt before templating, via one shared `build_messages` used by both streaming and non-streaming paths.

## Capture provenance
Real capture SUCCEEDED (`claude -p hi` against a local listener with a dummy key; raw bodies kept only in scratchpad and deleted). Findings:
- `system` is an array of 3 text blocks; block 0 (index 0) is the billing line alone, no cache_control; blocks 1 and 2 carry `cache_control {type, ttl}`.
- Billing line shape (fake values): `x-anthropic-billing-header: cc_version=0.0.0.000; cc_entrypoint=cli;`. This version had NO `cch=` field (the plan's assumption); the version string carries a suffix that may vary.
- Two identical-prompt captures had identical system blocks; the only differing content was within message text blocks (not investigated further, values not inspected).
- Top-level keys also include tools, metadata, thinking, context_management, output_config.
- Messages: user content is an array of text blocks; real requests also contain `role: "system"` messages whose blocks are `text` and `tool_addition` (unknown type, now ignored by flattening).
- Follow-ups (out of scope): volatile content inside the user message text blocks (kind unverified) may still hurt prefix sharing; `role:"system"` mid-conversation messages are passed through as-is.

## Deviations
- [Rule 3] `crabinfer-cli/src/cmd_serve.rs` CliOverrides literal needed the new field (`None`); env var still controls it there.
- Tasks 2 and 3 are in two commits but route code needed the type change, so commit 912b7d1 alone does not compile the routes (af92d59 completes it).
- `MessagesRequest.messages` is now `Vec<AnthropicMessage>` (flattened to ChatMessage); the redacted fixture used a synthetic 3-block system with the real shape.

## Verification
- CPU: `cargo test -p crabinfer-server --no-default-features --features cpu-only` all green (104 lib, 5 new e2e, plus existing e2e).
- CUDA: `-p crabinfer-server -p crabinfer-cli --features cuda` green.
- Core suite untouched.

## Commits
- 7e10fb1 test(11-04): redacted Claude Code request fixture
- 912b7d1 feat(11-04): Anthropic array system + lenient content blocks + billing header normalizer
- af92d59 feat(11-04): normalize agent billing header before templating (opt-out, counter)

## Self-Check: PASSED
