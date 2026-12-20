# Roadmap: CrabInfer

**Core Value:** Ship every CUDA/Linux feature buildable on RTX 3060, closing gap with vLLM for single-GPU deployments

## Milestones

- ✅ **v1.0 CUDA Linux Track** — Phases 1-10 (shipped 2026-07-01) — [Archive](milestones/v1.0-ROADMAP.md)
- ✅ **v1.1 MoE & Local Efficiency** — Phases 11-17 (shipped 2026-12-20) — [Archive](milestones/v1.1-ROADMAP.md)
- 📋 **v1.2** — not yet planned (`/gsd:new-milestone`)

## Phases

<details>
<summary>✅ v1.0 CUDA Linux Track (Phases 1-10) — SHIPPED 2026-07-01</summary>

12 phases · 34 plans · 27/27 v1 requirements satisfied · 851 tests passing

- [x] Phase 1: Model Loading and Quantization (4/4 plans) — 2026-03-13
- [x] Phase 1.1: CUDA Graph Capture + Candle Patches (3/3 plans) — 2026-04-02
- [x] Phase 1.2: BF16/FP16 Serving Support (4/4 plans) — 2026-04-04
- [x] Phase 2: Performance Optimization (4/4 plans) — 2026-04-04
- [x] Phase 3: Guided Decoding (5/5 plans) — 2026-04-04
- [x] Phase 4: Production Infrastructure (4/4 plans) — 2026-04-04
- [x] Phase 5: Wiring Fixes (2/2 plans) — 2026-04-04
- [x] Phase 6: Embedding Model Loader (2/2 plans) — 2026-04-04
- [x] Phase 7: Server Wiring Last-Mile (4/4 plans) — 2026-04-18
- [x] Phase 8: Fused Kernel Coverage (1/1 plan) — 2026-06-20
- [x] Phase 9: Cache Salt Engine Bridge (2/2 plans) — 2026-07-01
- [x] Phase 10: Multi-Architecture Marlin Activation (2/2 plans) — 2026-07-01

Full details: [milestones/v1.0-ROADMAP.md](milestones/v1.0-ROADMAP.md)

</details>

<details>
<summary>✅ v1.1 MoE & Local Efficiency (Phases 11-17) — SHIPPED 2026-12-20</summary>

7 phases · 65 plans · 46/47 requirements satisfied (KVQ-04 k8v4 partial by owner decision) · CPU 1457 + 400, CUDA 1580 + 406 tests passing · merged in PR #1 (96b5736)

- [x] Phase 11: Foundations, Debt & Harness (7/7 plans) — 2026-12-19
- [x] Phase 12: Batched MoE & MoE Arch Coverage (8/8 plans) — 2026-12-19
- [x] Phase 13: KV Quantization (9/9 plans) — 2026-12-19
- [x] Phase 14: Expert Offload (10/10 plans) — 2026-12-20
- [x] Phase 15: Speculative Drafting (9/9 plans) — 2026-12-19
- [x] Phase 16: Host KV Tier & Pinned Prefix (11/11 plans; 16-08 skipped, not required) — 2026-12-20
- [x] Phase 17: Ops & UX (11/11 plans) — 2026-12-20

Full details: [milestones/v1.1-ROADMAP.md](milestones/v1.1-ROADMAP.md) · Audit: [milestones/v1.1-MILESTONE-AUDIT.md](milestones/v1.1-MILESTONE-AUDIT.md)

</details>

## Progress

| Phase | Milestone | Plans Complete | Status | Completed |
|-------|-----------|----------------|--------|-----------|
| All 1-10 | v1.0 | 34/34 | Shipped | 2026-07-01 |
| All 11-17 | v1.1 | 65/65 | Shipped | 2026-12-20 |

---
*v1.0 shipped 2026-07-01. v1.1 shipped 2026-12-20. Next phase number: 18.*
