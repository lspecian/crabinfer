# Roadmap: CrabInfer

**Core Value:** Ship every CUDA/Linux feature buildable on RTX 3060, closing gap with vLLM for single-GPU deployments

## Milestones

- ✅ **v1.0 CUDA Linux Track** — Phases 1-10 (shipped 2026-07-01) — [Archive](milestones/v1.0-ROADMAP.md)
- 🚧 **v1.1 MoE & Local Efficiency** — Phases 11-17 (in progress)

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

### 🚧 v1.1 MoE & Local Efficiency (Phases 11-17)

**Milestone goal:** Run large MoE models and long agent sessions efficiently on a single 6GB GPU via Strata-inspired techniques, adapted to CrabInfer's batched engine.

**Acceptance rule (all phases):** every runtime feature is verified end-to-end through the real server/engine path with an observable effect (metric counter, VRAM delta, or output change). API-surface-only wiring does not count as complete.

- [x] **Phase 11: Foundations, Debt & Harness** - Shared memory budget, graph-capture flag, tiny-MoE fixture, A/B bench, v1.0 debt, billing-header normalization
- [x] **Phase 12: Batched MoE & MoE Arch Coverage** *(research flag)* - GPU-routed batched MoE; DeepSeek, Qwen2/3-MoE, OLMoE, Marlin experts
- [x] **Phase 13: KV Quantization** - int8 KV (and k8v4) with quality gates
- [x] **Phase 14: Expert Offload** *(deepest research flag, highest risk)* - Pinned-RAM experts, CPU misses, VRAM cache; Qwen3-30B-A3B on 6GB
- [x] **Phase 15: Speculative Drafting** *(research flag)* - DraftSource abstraction, n-gram, MTP, adaptive selection
- [x] **Phase 16: Host KV Tier & Pinned Prefix** - Host-RAM prefix tier and auto-pinned system prompt
- [x] **Phase 17: Ops & UX** - Load/unload, idle unload, planner, connect, Responses API, final integration audit

## Phase Details

### Phase 11: Foundations, Debt & Harness
**Goal**: The engine has the budgeting, flags, fixtures and benchmarks that every later phase needs, v1.0 debt is closed, and Claude Code sessions get prefix-cache reuse.
**Depends on**: Nothing (first phase of v1.1)
**Requirements**: FOUND-01, FOUND-02, FOUND-03, FOUND-04, FOUND-05, FOUND-06, PNORM-01
**Success Criteria** (what must be TRUE):
  1. With multiple workers, total KV allocation across workers stays within the configured VRAM fraction (observable via startup log and VRAM reading)
  2. Loading a MoE model logs that it runs eager (no graph capture) instead of failing capture silently; dense models still capture
  3. A synthetic tiny-MoE model loads and generates through the server in CI with no downloads
  4. The A/B benchmark script reports tok/s for interleaved runs and fails if VRAM or pinned RAM do not return to baseline
  5. Replaying a Claude Code session on `/v1/messages` shows rising prefix-hit counters in `/metrics`; v1.0 VERIFICATION docs and H100 validation notes exist and dead code is removed
**Plans**: 7 plans (5 waves)

Plans:
- [x] 11-01-PLAN.md — Tiny-MoE fixture (DeepSeekV2 format), CPU forward proof, build_state() split, HTTP e2e harness (FOUND-03) [W1]
- [x] 11-02-PLAN.md — PinnedAccountant + crabinfer_pinned_host_bytes, ab_bench.py interleaved A/B harness, dead guided-cache metrics removed (FOUND-04, FOUND-05) [W1]
- [x] 11-03-PLAN.md — VRAM-based MemoryBudget shared across workers + per-model graph-capture capability (MoE eager) with /metrics gauges (FOUND-01, FOUND-02) [W2]
- [x] 11-04-PLAN.md — Claude Code request capture (redacted fixture), array system + lenient blocks, billing-header normalization with opt-out and counter (PNORM-01) [W3]
- [x] 11-05-PLAN.md — Admission-time prefix cache reuse fix, prefix hit/miss/token counters, Claude Code replay acceptance test (PNORM-01) [W4]
- [x] 11-06-PLAN.md — v1.0 VERIFICATION/VALIDATION debt docs + h100-validate.sh with 3060 pre-validation (FOUND-05, FOUND-06) [W3]
- [ ] 11-07-PLAN.md — H100 validation run on rented Vast.ai instance (human checkpoint, non-blocking) (FOUND-06) [W5]

### Phase 12: Batched MoE & MoE Arch Coverage
**Goal**: MoE models run through a batched, GPU-routed forward path, and DeepSeek, Qwen2/3-MoE and OLMoE checkpoints are served correctly.
**Research flag**: Needs `/gsd:research-phase` (Marlin vs `moe_gemm`, candle op gaps, Qwen3-MoE config, V3 routing)
**Depends on**: Phase 11 (fixture, graph flag)
**Parallelizable with**: Phase 13
**Requirements**: MOE-01, MOE-02, MOE-03, MOE-04, MOE-05, MOE-06, MOE-07
**Success Criteria** (what must be TRUE):
  1. A batched request on a MoE model produces output matching the old per-token loop within tolerance, including skewed routing (empty expert, all-to-one), with at most one host sync per layer
  2. DeepSeek V2/V3 outputs honor `norm_topk_prob`, `routed_scaling_factor` and sigmoid+bias/group routing per config
  3. Qwen2-MoE, Qwen3-MoE and OLMoE checkpoints are detected as MoE and generate coherent text through the server
  4. A GPTQ/AWQ quantized MoE model serves correctly via the batched path
  5. `/metrics` shows distinct experts activated per step, and a forced non-finite MoE output is never published to the prefix cache
**Plans**: 8 plans (4 waves)

Plans:
- [ ] 12-01-PLAN.md — MoeBlock core: device router (RouterConfig, V2/V3 semantics), ExpertExecutor seam (host-visible RoutePlan for Phase 14), Grouped + PerToken executors, MoeStats, DeepSeek swap (MOE-01, MOE-02) [W1]
- [ ] 12-02-PLAN.md — Fixture writers (DeepSeek V2 yarn/group, V3, Qwen2-MoE, Qwen3-MoE, OLMoE, Qwen3-MoE GPTQ + dense twin, skewed, poisoned) + HF golden logits via uv (MOE-02..06 infra) [W1]
- [ ] 12-03-PLAN.md — FusedHalf CUDA executor (candle moe_gemm) + fork light-offsets patch; parity + executor-kind tests on 3060 (MOE-01) [W2]
- [ ] 12-04-PLAN.md — Qwen2-MoE / Qwen3-MoE / OLMoE model, ordered arch rule table + DeltaNet rejection, goldens + HTTP e2e (MOE-03, MOE-04) [W2]
- [ ] 12-05-PLAN.md — DeepSeek MLA: padded V, paged decode, 11-05 cached prefill, YaRN, interleaved RoPE, V2/V3 goldens (MOE-02) [W2]
- [ ] 12-06-PLAN.md — Engine NaN guard (no prefix-cache publish), MoE /metrics (distinct experts, executor calls), server e2e (MOE-06, MOE-07) [W2]
- [ ] 12-07-PLAN.md — Indexed W4A16 kernel + CPU-stacked GPTQ experts, Qwen3-MoE GPTQ path (Qwen3-30B-A3B key map), Marlin offset fix (MOE-05, MOE-03) [W3]
- [ ] 12-08-PLAN.md — 3060 gate: CUDA fused-default server test, real Qwen2/3-MoE + OLMoE-GPTQ vs HF, ab_bench batched vs per-token, H100 V2-Lite script (non-blocking checkpoint) (all MOE) [W4]

### Phase 13: KV Quantization
**Goal**: Users can serve with int8 (or k8v4) KV cache, getting roughly twice the KV capacity with quality verified.
**Depends on**: Phase 11 (MemoryBudget)
**Parallelizable with**: Phase 12
**Requirements**: KVQ-01, KVQ-02, KVQ-03, KVQ-04
**Success Criteria** (what must be TRUE):
  1. `--kv int8` serves requests with FlashAttention-2 prefill and chunked prefill working, and measured KV VRAM drops accordingly
  2. The startup block count with int8 is about 1.9x fp16, and prefix-cache blocks never alias across KV dtypes
  3. The int8 quality gate passes at 8-16K context (perplexity delta, needle retrieval, top-1 agreement within documented thresholds)
  4. `--kv k8v4` serves requests and passes its own quality gate
**Plans**: 9 plans (5 waves)

Plans:
- [ ] 13-01-PLAN.md — Context-aware prefill on top of 11-05: backend gather_kv, FA2 varlen with cu_k, 256-row tiled SDPA, mixed-batch fix, paged_attention_v1 smem race, FA2 build check, verify_kv_quant.sh --check chunked (KVQ-01 prereq) [W1]
- [ ] 13-02-PLAN.md — Core plumbing: KVCacheDType int8/k8v4, KvCacheSpec (bytes incl. scales, planes, hash tag), KV-mode tag at all 3 hash sites, engine scale-plane allocation, supports_quantized_kv capability, fp8/MLA/head refusals, draft no-share (KVQ-03) [W1]
- [ ] 13-03-PLAN.md — Server/CLI: --kv alias, --kv-cache-memory-bytes, spec-based budget, kv dtype + bytes/block gauges, kv_quant_e2e refusal/budget tests (KVQ-03) [W2]
- [ ] 13-04-PLAN.md — int8 kernels: CPU reference + CUDA quantize-on-write, fused-dequant paged_attention_v1, dequant gather; parity tests (KVQ-01) [W2]
- [ ] 13-05-PLAN.md — Quality gate tooling: thresholds frozen first, kv_quality harness, HTTP needle, gate runner, fp16 baseline + noise floor + model validity (KVQ-02, KVQ-04) [W2]
- [ ] 13-06-PLAN.md — int8 end to end: ForwardContext.kv_quant, attention quant dispatch, engine wiring, graph/FA2/chunked tests, server e2e, 3060 blocks/VRAM/chunked checks (KVQ-01, KVQ-03) [W3]
- [ ] 13-07-PLAN.md — int8 quality gate run at 8K/16K from a pinned worktree, results doc (KVQ-02) [W4]
- [ ] 13-08-PLAN.md — k8v4 kernels: H32 warp FWHT, 4-bit V, rotated-domain decode, CPU reference, head-64 tiny_llama (KVQ-04) [W4]
- [ ] 13-09-PLAN.md — k8v4 end to end: engine/graph/server e2e, 3060 checks, k8v4 gate run + verdict handling (KVQ-04) [W5]

### Phase 14: Expert Offload
**Goal**: Users can serve a MoE model whose experts exceed VRAM, ending with Qwen3-30B-A3B GPTQ-Int4 running on the 6GB RTX 3060.
**Research flag**: Deepest research flag; highest risk. Needs `/gsd:research-phase` (CPU expert format, cudarc pinned/stream/event APIs, pinned limits, realistic hit rates)
**Depends on**: Phase 12 (batched MoE), Phase 13 (KV budget math)
**Requirements**: OFFL-01, OFFL-02, OFFL-03, OFFL-04, OFFL-05, OFFL-06, OFFL-07, OFFL-08, OFFL-09, OFFL-10
**Plan increments**: (0) measurement spike (routing-trace replay, PCIe probe, CPU per-expert probe); (a) pinned host arena + H2D streaming + layer placement (OFFL-01, 04, 09); (b) concurrent CPU misses + profile-ordered static cache sized last (OFFL-02, 03, 08); (c) persisted profile, then adaptive swaps and prefetch gated by A/B (OFFL-05, 06, 07); (d) 6GB headline run (OFFL-10)
**Success Criteria** (what must be TRUE):
  1. A MoE model larger than VRAM serves requests with experts in pinned host RAM, falling back to pageable memory when memlock/cgroup limits block pinning
  2. `/metrics` reports per-request expert hit rate, CPU-computed experts and PCIe bytes, and they move during generation
  3. The VRAM expert cache is sized after other allocations with a safety floor, and `n_cpu_moe`-style layer placement changes measured VRAM use
  4. A persisted, model-fingerprinted expert profile is reloaded on restart and orders cache fill; adaptive swaps and prefetch are default-on only if A/B shows a gain
  5. Offload runs single-worker with a batch cap and warns when exceeded; Qwen3-30B-A3B GPTQ-Int4 runs on the 3060 with tok/s documented
**Plans**: 10 plans (7 waves)

Plans:
- [ ] 14-01-PLAN.md: CPU expert path: Q4_0xQ8_0 AVX2 kernel (runtime dispatch), pinned rayon pool, offload_probe + 3060 probe doc (OFFL-02) [W1]
- [ ] 14-02-PLAN.md: Host arena (mmap+THP, chunked cuMemHostRegister, pageable fallback, accountant), RAM budget, exact GPTQ-sym to Q4_0 repack, streaming expert loader fns (OFFL-01) [W1]
- [ ] 14-03-PLAN.md: Candle fork Q4_0 moe_gemm_gguf (+ zeroed skipped rows), VRAM slot cache with copy stream/events (OFFL-02, OFFL-03) [W1]
- [ ] 14-04-PLAN.md: OffloadedExperts behind the Phase 12 seam, offload load branch, n_cpu_moe placement, symmetric offload fixtures (OFFL-01, OFFL-04) [W2; needs 12-01/02/04/07]
- [ ] 14-05-PLAN.md: Server flags, single-worker + batch cap, offload /metrics, HTTP e2e (OFFL-01, OFFL-04, OFFL-09) [W3; needs 13-03]
- [ ] 14-06-PLAN.md: One pinned sync per layer, hit/miss overlap, prefill ring streaming (tau), per-request hit rate + PCIe bytes, --dump-routing (OFFL-02, OFFL-08) [W4; needs 12-06, 13-06]
- [ ] 14-07-PLAN.md: KV cap + cache sized last with floor, host embed / half lm_head, persisted fingerprinted profile ordering fill (OFFL-03, OFFL-05) [W5; needs 13-02, 13-03]
- [ ] 14-08-PLAN.md: Adaptive swaps (backend-aware swap budget) + next-layer prefetch (default off) (OFFL-06, OFFL-07) [W6; needs 13-09]
- [ ] 14-09-PLAN.md: Qwen3-30B-A3B GPTQ-Int4 headline on 3060 6GB (quiet-machine checkpoint) + A/B default decisions (OFFL-06, OFFL-07, OFFL-10) [W7; needs 14-08, 14-10]
- [ ] 14-10-PLAN.md: Offline tooling: routing-dump replay (LRU/LFU/Belady), ab_bench --prompts-file/--metrics/--pre-start-cmd, offload prompts (OFFL-06, OFFL-07) [W1]

### Phase 15: Speculative Drafting
**Goal**: Requests use speculative drafting from MTP, n-gram or a draft model, chosen adaptively, without changing greedy output.
**Research flag**: Needs `/gsd:research-phase` (MTP checkpoint and tensor layout, MTP KV under prefix hits/preemption)
**Depends on**: Phase 11 (adaptive cost term uses offload metrics from Phase 14)
**Requirements**: DRAFT-01, DRAFT-02, DRAFT-03, DRAFT-04, DRAFT-05, DRAFT-06
**Success Criteria** (what must be TRUE):
  1. The existing draft-model path runs through `DraftSource` in `engine_loop.rs` with no regression, and n-gram drafting accepts tokens on repetitive prompts
  2. An MTP-bearing dense checkpoint serves with MTP drafting and shows accepted draft tokens
  3. Under greedy decoding, speculative output equals non-speculative output in a randomized test, including guided-decoding requests
  4. Draft source is switched per request based on measured acceptance x cost with hysteresis, visible in `/metrics` drafts offered/accepted per source
**Plans**: 9 plans (6 waves)

Plans:
- [ ] 15-01-PLAN.md — Core: DraftSource runtime, single-forward expanded-row verify, ModelDraft (chunked catch-up, preempt reset), engine hooks (commit_token, step_once, spec_invariants), SpecMetrics (DRAFT-01) [W1, after 11-05 merge]
- [ ] 15-02-PLAN.md — MiMo detection, MTP layer + ModelRunner hidden/MTP methods, tiny_mimo fixture, MTP reference tests (DRAFT-03) [W1]
- [ ] 15-09-PLAN.md — Server/CLI: safetensors --draft-model, draft KV budget fix, --spec flag, per-source /metrics, tests/common harness, HTTP e2e (DRAFT-01, DRAFT-06) [W2]
- [ ] 15-03-PLAN.md — N-gram (lazy history) and MTP draft sources, MTP KV as extra cache layer, hidden plumbing, --mtp-depth, e2e acceptance (DRAFT-02, DRAFT-03, DRAFT-06) [W3]
- [ ] 15-04-PLAN.md — Guided verify walk, randomized + staggered-arrival greedy equivalence, prefix/preempt equivalence, HTTP equivalence (DRAFT-04) [W4]
- [ ] 15-05-PLAN.md — Adaptive per-request selector (EWMA x cost, 3% margin, dwell, shadow, probe), --spec auto default, mid-request switch e2e (DRAFT-05, DRAFT-06) [W4]
- [ ] 15-06-PLAN.md — Verify through padded decode CUDA graphs, verify_spec.sh, 3060 real-model validation (ngram, draft model, auto) (DRAFT-01/02/04/06) [W5]
- [ ] 15-07-PLAN.md — 3060 MiMo-7B GPTQ fit (host-staged load, FP16 lm_head, host embeddings, per-prefix GPTQ) + real MTP run; gated on debugger Qwen2/Marlin fixes (DRAFT-03) [W6]
- [ ] 15-08-PLAN.md — H100 MiMo-7B-RL MTP validation (human checkpoint, non-blocking, bundled with 11-07) (DRAFT-03) [W6]

DRAFT-03 stays Partial until 15-07 passes or 15-08 runs.

### Phase 16: Host KV Tier & Pinned Prefix
**Goal**: Agent sessions keep their prefix KV across GPU eviction via a host-RAM tier, with the shared system prompt pinned.
**Depends on**: Phase 13 (int8 blocks), Phase 14 (shared RAM accountant), Phase 11 (PNORM-01)
**Requirements**: HKV-01, HKV-02, HKV-03, HKV-04, HKV-05
**Success Criteria** (what must be TRUE):
  1. A prefix evicted from GPU under pressure is restored on a later hit, shown by host-tier restored tokens in `/metrics` and reduced prefill time
  2. Tenants with different cache salts, models or KV dtypes never receive each other's host-tier blocks
  3. Host KV tier and expert arena draw from one RAM accountant that respects a free-RAM floor
  4. A new conversation or sub-agent starts after the auto-pinned system prompt prefix, and pinned size stays bounded
**Plans**: TBD

### Phase 17: Ops & UX
**Goal**: Users can manage the model lifecycle, plan configurations for their hardware, and connect coding agents with one command.
**Depends on**: Phase 11 and Phase 14 (MemoryBudget for planner/auto-fit)
**Requirements**: OPS-01, OPS-02, OPS-03, OPS-04, OPS-05, OPS-06, OPS-07, OPS-08
**Success Criteria** (what must be TRUE):
  1. `POST /load` and `/unload` work; unload returns 409 during active requests; `/health` and `/v1/models` report loaded/unloaded state
  2. The model unloads after the idle timeout, lazy start loads on first request, and a 10x load/unload loop returns VRAM and pinned RAM to baseline
  3. `crabinfer plan` lists fitting model/quantization/context/offload configurations, and the server can auto-fit from it
  4. `crabinfer connect` configures Claude Code, OpenCode and Codex with backups, and Codex CLI works against `/v1/responses`
  5. A final milestone audit confirms every v1.1 feature has a passing HTTP-level acceptance test (no orphaned features)
**Plans**: TBD

## Dependencies and Parallelism

Critical path: 11 -> 12 -> 14 -> 16 -> 17. Phase 13 runs in parallel with Phase 12 (needs only 11). Phase 15 needs only 11 (its adaptive cost term consumes Phase 14 metrics) and is the reorder candidate if Phase 14 slips. A mid-milestone integration audit is advised after Phase 15.

## Progress

| Phase | Milestone | Plans Complete | Status | Completed |
|-------|-----------|----------------|--------|-----------|
| All 1-10 | v1.0 | 34/34 | Shipped | 2026-07-01 |
| 11. Foundations, Debt & Harness | v1.1 | 7/7 | Complete | 2026-12-19 |
| 12. Batched MoE & MoE Arch Coverage | v1.1 | 8/8 | Complete | 2026-12-19 |
| 13. KV Quantization | v1.1 | 9/9 | Complete (k8v4 experimental) | 2026-12-19 |
| 14. Expert Offload | v1.1 | 10/10 | Complete | 2026-12-20 |
| 15. Speculative Drafting | v1.1 | 9/9 | Complete | 2026-12-19 |
| 16. Host KV Tier & Pinned Prefix | v1.1 | 10/11 | Complete (16-08 not required) | 2026-12-20 |
| 17. Ops & UX | v1.1 | 11/11 | Complete (17-09 owner review pending) | 2026-12-20 |

---
*v1.0 shipped 2026-07-01. v1.1 roadmap created 2026-11-24.*
