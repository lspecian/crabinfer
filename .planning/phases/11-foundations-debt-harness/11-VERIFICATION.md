---
phase: 11-foundations-debt-harness
verified: 2026-12-19T05:30:00Z
status: human_needed
score: 5/5 success criteria verified in code and on the 3060; FOUND-06 H100 run pending (6/7 requirements satisfied, 1 needs human)
re_verification: false
human_verification:
  - test: "11-07: rent an H100 on Vast.ai and run scripts/h100-validate.sh (graph, bf16, marlin, embed), then fill the H100 validation doc"
    expected: "All four checks PASS on sm_90: graphs captured > 0 and faster than --enforce-eager; 'Serving dtype: BF16' with coherent output; Marlin layers > 0, 'Paris' probe, tok/s far above the v1.0 0.23 tok/s naive baseline; nomic-embed dim 768 with margin >= 0.1"
    why_human: "Paid rental that needs the user's approval. It is bundled into one H100 session near the end of the milestone. The 3060 pre-validation (docs/validation/3060-prevalidation-v1.1.md, commit 8557b85) is 4/4 PASS."
  - test: "Optional: point a real Claude Code session at /v1/messages (ANTHROPIC_BASE_URL) for 3 or more turns and watch crabinfer_prefix_cache_hit_tokens_total"
    expected: "hit_tokens_total rises on every turn after the first"
    why_human: "The automated replay uses a synthetic cch= header that follows the real request shape. The real 11-04 capture had no cch= field, and no live Claude Code session has been measured."
---

# Phase 11: Foundations, Debt & Harness Verification Report

**Phase Goal:** The engine has the budgeting, flags, fixtures and benchmarks that every later phase needs, v1.0 debt is closed, and Claude Code sessions get prefix-cache reuse.
**Verified:** 2026-12-19T05:30:00Z against HEAD 5960334 (branch v1.1-impl)
**Status:** human_needed. Only the H100 run (11-07, FOUND-06) is left, and it is a deferred paid checkpoint.
**Re-verification:** No. This is the initial verification.

## Test runs (executed by the verifier)

Environment: `PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86`. Every GPU command ran under `flock /tmp/crabinfer-gpu.lock`.

| Suite | Command | Result |
|-------|---------|--------|
| Core CUDA lib | `cargo test -p crabinfer-core --no-default-features --features cuda,providers,test-fixtures --lib` | **962 passed**, 0 failed, 5 ignored |
| Server lib | `cargo test -p crabinfer-server --no-default-features --features cuda` | **104 passed** |
| anthropic_messages_e2e | same | **5 passed** |
| anthropic_prefix | same | **5 passed** |
| memory_budget_e2e | same | **2 passed** |
| tiny_moe_e2e | same | **1 passed** |
| ab_bench self-test | `python3 scripts/ab_bench.py --self-test` | SELF-TEST OK |
| h100-validate lint | `bash -n scripts/h100-validate.sh` | OK |
| KV budget on real VRAM | `scripts/verify_kv_budget.sh --bin target/release/crabinfer-server --model SmolLM2-360M-Q8_0.gguf` (fraction 0.5) | **PASS**: W=1 2287 MiB / 2378 blocks; W=3 1343 MiB / 332 blocks per worker; limit 3372 MiB |

Every count matches the expected numbers.

## Goal Achievement

### Observable Truths (ROADMAP success criteria)

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | With multiple workers, total KV allocation stays within the configured VRAM fraction (startup log and VRAM reading) | VERIFIED | `gpu_memory::MemoryBudget::from_device` + `split()` (gpu_memory.rs:76-170) is called once in `crabinfer-server/src/lib.rs:527`. It logs `KV budget: total=... fraction=... workers=... blocks_per_worker=...` and warns if the allocation exceeds the budget. `memory_budget_e2e::kv_budget_shared_across_two_workers` asserts allocated <= budget and total blocks = 2 x per_worker through /metrics. The verifier re-ran the real VRAM check on the 3060 and it passed (table above). |
| 2 | A MoE model logs that it runs eager and dense models still capture | VERIFIED | `ModelRunner::graph_capture()` (models/mod.rs:118) returns Unsupported for DeepSeek (deepseek.rs:815) and for GPTQ/AWQ (`graph_capture_for_linear`). `resolve_graph_enabled` (engine_loop.rs:236, :463) logs `CUDA graphs: disabled (runs eager): {reason}` (:479). The e2e test `moe_fixture_runs_eager_without_enforce_flag` asserts `crabinfer_cuda_graphs_enabled 0` without `--enforce-eager`. Dense capture is covered by the CUDA engine test in tiny_llama.rs:421 (`captured > 0`, passing in the 962 suite) and by the 3060 server check (captured=6, 195.6 vs 165.5 tok/s eager). |
| 3 | A synthetic tiny-MoE model loads and generates through the server in CI with no downloads | VERIFIED | `serving/testing/tiny_moe.rs` (DeepSeekV2, 8 routed experts top-2 + shared, 3 layers) sits behind the `test-fixtures` feature. The server dev-dep enables it. `tiny_moe_e2e::tiny_moe_chat_completion_and_metrics` drives a chat completion through the router and asserts completion_tokens >= 1 and tokens_generated > 0. It passes. |
| 4 | The A/B benchmark reports tok/s for interleaved runs and fails if VRAM or pinned RAM do not return to baseline | VERIFIED | `scripts/ab_bench.py` runs ABBA plus an optional A' noise arm and reports median tok/s. It exits 1 on a VRAM (nvidia-smi) or host MemAvailable leak, or if the pinned gauge is missing or negative. The self-test passes. `PinnedAccountant` is wired into the SwapBuffer alloc and drop paths (swap.rs:105,196) and exposed as `crabinfer_pinned_host_bytes` (health.rs:59,102). It has been used for real on the 3060 (11-02 run, and as the graph A/B inside h100-validate). |
| 5 | A Claude Code replay on /v1/messages shows rising prefix-hit counters; v1.0 VERIFICATION docs and H100 validation notes exist; dead code is removed | VERIFIED (H100 part human_needed) | `prompt_normalize.rs` strips billing-header lines. It is called from the shared `build_messages` (routes/anthropic.rs:18) for both the streaming and non-streaming paths, and increments `crabinfer_prompt_normalized_total`. Admission-time prefix reuse is in scheduler.rs and the counters are `crabinfer_prefix_cache_{hits,misses,hit_tokens}_total`. `anthropic_prefix::replay_with_normalization` asserts hit tokens rise on requests 2 and 3 (>= 480 each) and normalized_total == 3. The opt-out test confirms the effect. The output-equality tests confirm that a cache hit does not change greedy output (MoE and Llama). 01-VERIFICATION.md (new) and 04-VERIFICATION.md (refreshed, 10/10) exist. The nyquist flags read true for 01.2, 06, 07, 08, 09 and 10. `update_guided_cache_stats` is absent from the tree. The remaining guided-cache metrics read live `engine.guided_cache_stats()`, so they are not dead. The 3060 validation notes exist. The H100 notes are pending 11-07. |

**Score:** 5/5 truths verified at the code and 3060 level. FOUND-06 needs the H100 run, which is a human step.

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `crabinfer-core/src/serving/gpu_memory.rs` | MemoryBudget/KvSplit/kv_block_bytes/activation_reserve | VERIFIED | Substantive, with 5 budget unit tests. Wired into server lib.rs:513-534. |
| `crabinfer-core/src/serving/engine_loop.rs` | resolve_graph_enabled + eager log + gauges | VERIFIED | Called at engine construction (:463). |
| `crabinfer-core/src/serving/models/{mod,deepseek}.rs` | graph_capture() capability | VERIFIED | Default Supported. DeepSeek and packed-INT4 are Unsupported. |
| `crabinfer-core/src/serving/testing/tiny_moe.rs` | Deterministic tiny MoE writer | VERIFIED | Used by 4 server test files. |
| `crabinfer-core/src/serving/swap.rs` (PinnedAccountant) | Process-wide pinned accounting | VERIFIED (see warning) | Wired into SwapBuffer. The server currently has no pinned consumer. |
| `scripts/ab_bench.py` | Interleaved A/B with leak checks | VERIFIED | Self-test OK. Also used by h100-validate.sh. |
| `scripts/verify_kv_budget.sh` | Real VRAM budget check | VERIFIED | The verifier re-ran it and it passed. |
| `crabinfer-server/src/prompt_normalize.rs` | Billing-header stripper | VERIFIED | Unit tests plus route wiring. |
| `crabinfer-server/tests/{tiny_moe_e2e,memory_budget_e2e,anthropic_messages_e2e,anthropic_prefix}.rs` | e2e via the real router | VERIFIED | All pass (1/2/5/5). |
| `crabinfer-server/tests/fixtures/claude_code_request.redacted.json` | Redacted real-shape capture | VERIFIED | Present. |
| `scripts/h100-validate.sh` | 4-check validation script | VERIFIED | Lints clean. `--local` gives 4/4 PASS on the 3060. |
| `docs/validation/3060-prevalidation-v1.1.md` | Pre-validation report | VERIFIED | Commit 8557b85: graph, bf16, marlin (168 layers, Paris) and embed all PASS. Tracked in git. |
| `.planning/phases/01-*/01-VERIFICATION.md`, `04-*/04-VERIFICATION.md` | v1.0 debt docs | VERIFIED (local only) | Both exist. `.planning/` is gitignored and these two files are not force-added (see warnings). |

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|----|--------|---------|
| server `build_state` | `MemoryBudget::from_device` / `split` | lib.rs:527-534 | WIRED | `target_blocks` goes to `num_kv_cache_blocks`. The KvBudgetReport goes to /metrics. |
| engine construction | `model.graph_capture()` | `resolve_graph_enabled` | WIRED | The gauge `crabinfer_cuda_graphs_enabled` reflects the result (asserted in e2e). |
| `/v1/messages` (stream and non-stream) | `normalize_system` | `build_messages` | WIRED | anthropic.rs:54 and :213 both use it. |
| scheduler admission | prefix cache lookup | `lookup_prefix_cache` + `num_computed_tokens` advance | WIRED | Hit tokens are observable in /metrics. Output equality holds. |
| prefill attention | cached paged K/V | `gather_cached_kv` + offset causal mask | WIRED | The equality test fails when the gather is disabled (per 11-05). The verifier confirmed the test passes now. |
| SwapBuffer | PinnedAccountant | add/sub on alloc/drop | WIRED | But `--swap-space` is not plumbed into the serving engine, so the server gauge always reads 0. |
| server safetensors load | CUDA backend (Marlin) | `load_model_from_safetensors_with_backend` | WIRED | The 3060 run reports 168 Marlin layers. |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| FOUND-01 | 11-03 | KV budget divided across workers within the VRAM fraction | SATISFIED | memory_budget_e2e (2 pass). verify_kv_budget.sh PASS, re-run by the verifier. |
| FOUND-02 | 11-03 | Per-model graph capability; MoE eager with a log line | SATISFIED | e2e gauge assertion, unit tests, and dense capture on the 3060 (6 graphs). |
| FOUND-03 | 11-01 | Tiny-MoE fixture for CI | SATISFIED | tiny_moe_e2e passes with no network. |
| FOUND-04 | 11-02 | Interleaved A/B bench with VRAM/pinned baseline asserts | SATISFIED | Self-test OK, real runs recorded. See the pinned warning. |
| FOUND-05 | 11-02, 11-06 | v1.0 debt: 01/04 VERIFICATION, nyquist flags, dead code | SATISFIED | All present and checked by grep. The docs are local only. |
| FOUND-06 | 11-06, 11-07 | H100 runtime validation documented | NEEDS HUMAN | 3060 pre-validation 4/4 PASS. The H100 run is deferred to a paid session (11-07). This is not a code gap. |
| PNORM-01 | 11-04, 11-05 | Claude Code replay gets prefix reuse via billing-header normalization | SATISFIED | anthropic_prefix replay tests. 3060 `verify_prefix_reuse.sh`: +1824 hit tokens with identical output. |

No requirements are orphaned. All 7 IDs mapped to Phase 11 are claimed by a plan. REQUIREMENTS.md still lists FOUND-01, 02, 04 and 05 as Pending in the checklist and traceability table, so that bookkeeping needs updating.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| crabinfer-server (swap_space plumbing) | n/a | `--swap-space` is parsed but `SwapManager::new` has no caller in serving | Warning | The pinned gauge is never nonzero through the real server. Its observable-effect proof is only the CUDA unit test `pinned_swap_buffer_accounted`. Phase 14/16 must add a server e2e that sees nonzero pinned bytes and a return to 0. |
| .planning/phases/01-*/01-VERIFICATION.md | frontmatter | human_verification says "FIX FIRST (deferred-items.md)" for Marlin | Info | This is stale. Marlin now passes on the 3060 (168 layers, Paris). Update the text when 11-07 runs. |
| .planning/phases/11-*/11-VALIDATION.md | frontmatter | `status: draft`, `nyquist_compliant: false`, every row "pending" | Warning | This phase's own validation contract was never filled in, although FOUND-05 flips the flags for other phases. Mark the rows green and set the flag. |
| .gitignore:57 | n/a | `.planning/` ignored; 01-VERIFICATION, 04-VERIFICATION and 6 VALIDATION flag edits are untracked | Info | The FOUND-05 evidence lives only on local disk. Other VERIFICATION files are force-added, so consider `git add -f` for consistency. |
| scripts/h100-validate.sh / ab_bench | n/a | `AB_RAM_TOL_MIB=4096` needed on the shared dev box | Info | The host-RAM leak check is loose on the 3060. Use the default tolerance on the dedicated H100. |
| .planning/debug/*.md | status | 3 sessions `awaiting_human_verify` | Info | The fixes are verified by tests and by the 3060 rerun. Close them after 11-07. |

There are no blocker anti-patterns. No TODO or placeholder stubs were found in the phase's key files.

### Known residuals (out of Phase 11 scope, tracked in deferred-items.md / SUMMARYs)

- AWQ packing likely uses the wrong layout, which still needs a test with a real AWQ checkpoint. This belongs to Phase 12 (MOE-05) or a debt item.
- Marlin under graph capture is not validated. Quantized safetensors models deliberately run eager.
- Multi-worker CUDA serving forces eager mode because the workers share one stream.
- MLA with v_head_dim != qk head dim skips the context gather. Phase 12-05 addresses this.
- Flash-attn varlen is bypassed when the cache supplies context. Phase 13-01 addresses this.

## Human Verification Required

### 1. H100 validation run (11-07, FOUND-06)
**Test:** On a rented H100 (after the user approves the cost), run `scripts/h100-validate.sh` and write the H100 report alongside the 3060 one.
**Expected:** graph, bf16, marlin and embed all PASS. Marlin tok/s should be well above the v1.0 baseline.
**Why human:** Paid external hardware that needs the user's approval.

### 2. Live Claude Code session replay (optional)
**Test:** Set `ANTHROPIC_BASE_URL` to the local server, run a few Claude Code turns, and scrape `/metrics`.
**Expected:** `crabinfer_prefix_cache_hit_tokens_total` rises each turn.
**Why human:** Needs an interactive real client. The automated test uses a synthetic header in the real request shape.

## Gaps Summary

No code gaps block the phase goal. The budgeting (MemoryBudget), flags (per-model graph capability), fixture (tiny MoE), benchmark (ab_bench with leak checks), v1.0 debt closure and Claude Code prefix reuse all exist, are wired, and have e2e tests through the real server router with observable /metrics effects. All of these pass at the expected counts (962 / 104 / 5 / 5 / 2 / 1). The KV budget was also re-checked on real VRAM. The only outstanding item is the deferred H100 run (FOUND-06), which needs a human. Small follow-ups that do not block:
1. Update the REQUIREMENTS.md checkboxes and traceability for FOUND-01, 02, 04 and 05.
2. Fill in 11-VALIDATION.md (set rows green, `nyquist_compliant: true`).
3. Optionally `git add -f` the 01/04 VERIFICATION files and the VALIDATION flag edits.
4. Carry a server-level pinned-bytes e2e into Phase 14/16. That is where the first real pinned consumer lands.

---

_Verified: 2026-12-19T05:30:00Z_
_Verifier: Claude (gsd-verifier)_
