---
gsd_state_version: 1.0
milestone: v1.1
milestone_name: MoE & Local Efficiency
status: complete
stopped_at: v1.1 shipped and archived; next milestone not yet defined
last_updated: "2026-12-20T15:00:00.000Z"
last_activity: 2026-12-20 - v1.1 merged to main (PR #1, 96b5736) and archived
progress:
  total_phases: 7
  completed_phases: 7
  total_plans: 65
  completed_plans: 65
  percent: 100
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-12-20)

**Core value:** Ship every CUDA/Linux feature buildable on RTX 3060, closing the gap with vLLM for single-GPU deployments; since v1.1 this includes large MoE models and long agent sessions on a 6 GB GPU.
**Current focus:** Planning the next milestone (`/gsd:new-milestone`)

## Current Position

Milestone: v1.1 MoE & Local Efficiency — SHIPPED 2026-12-20 (phases 11-17, 65 plans, 46/47 requirements; KVQ-04 partial by owner decision)
Branch: main at 96b5736 (merge of PR #1). v1.1-impl and docs/v1.1-roadmap are fully merged.
Next phase number: 18
Progress: [##########] 100% (v1.1)

## Archives

- Roadmap: .planning/milestones/v1.1-ROADMAP.md
- Requirements: .planning/milestones/v1.1-REQUIREMENTS.md
- Audit: .planning/milestones/v1.1-MILESTONE-AUDIT.md (committed copy: docs/validation/v1.1-milestone-audit.md)
- Phase directories 11-17 remain in .planning/phases/ (archive later with `/gsd:cleanup`)

## Accumulated Context

### Standing owner decisions (see PROJECT.md Key Decisions)
- k8v4 KV is experimental and never auto-selected; int8 is the validated quantized KV.
- int8 gate keeps its PASS of record; the HEAD chunked near-tie FAIL is documented.
- Paid GPU rentals need owner approval, after checking the Vast.ai balance.
- 30B / pinned-RAM runs happen only on a quiet machine.

### Open items carried to the next milestone
- v1.2 candidates: PROJECT.md "Active (candidates for v1.2)".
- release.yml still uses the retired macos-14 runner and has no candle-fork checkout; fix before pushing a `v*` tag (tags trigger the release workflow).
- Candle fork: lspecian/candle `ios-metal-fix` at f1bc1bba (pushed). Another session's uncommitted edits in ../candle (candle-core/src/tensor.rs, candle-core/src/variable.rs, candle-transformers/src/models/quantized_qwen3_moe.rs) must not be staged or reverted.

## Session Continuity

Last session: 2026-12-20 — v1.1 executed end to end, validated on the RTX 3060 and one H100 NVL rental, CI fixed (Linux, macOS, Electron), merged and archived.
Resume with: `/gsd:new-milestone`
