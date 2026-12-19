---
phase: 11-foundations-debt-harness
plan: 05
subsystem: serving
tags: [prefix-cache, scheduler, attention, metrics, claude-code, PNORM-01]
requires: [11-03, 11-04]
provides:
  - "Admission-time prefix cache reuse (scheduler hashes prompt blocks, reuses cached KV, prefills only the remainder)"
  - "Context-aware prefill attention (SDPA gathers cached K/V from the paged cache; standard + MLA)"
  - "/metrics: crabinfer_prefix_cache_{hits,misses,hit_tokens}_total counters"
  - "scripts/verify_prefix_reuse.sh (GPU check)"
affects: [13 (attention / flash-attn varlen with context builds on gather_cached_kv)]
tech-stack:
  patterns:
    - "Uncounted lookup + record-on-admission for prefix counters (no retry overcount)"
    - "One salted hash-chain helper shared by lookup and registration"
key-files:
  created:
    - crabinfer-server/tests/anthropic_prefix.rs
    - scripts/verify_prefix_reuse.sh
  modified:
    - crabinfer-core/src/serving/scheduler.rs
    - crabinfer-core/src/serving/kv_cache.rs
    - crabinfer-core/src/serving/block_pool.rs
    - crabinfer-core/src/serving/models/attention.rs
    - crabinfer-core/src/serving/models/deepseek.rs
    - crabinfer-core/src/serving/engine_loop.rs
    - crabinfer-core/src/serving/worker_pool.rs
    - crabinfer-server/src/routes/health.rs
decisions:
  - "Reuse is capped at (num_tokens-1)/block_size blocks so at least one token is recomputed and logits exist"
  - "Hit/miss/hit-token counters are recorded once per successful admission (preempted-and-readmitted sequences count again)"
  - "Prefill with cached context uses SDPA over [gathered cached K/V ++ fresh K/V] with an offset causal mask; flash-attn varlen is skipped whenever any sequence has cached context (left for Phase 13)"
  - "MLA gathers context only when the cache head geometry equals the layer's (qk head == v head); otherwise old behavior"
metrics:
  tasks: 3
  completed: 2026-12-19
---

# Phase 11 Plan 05: Admission-time prefix reuse Summary

New requests now reuse cached prompt KV blocks at admission: the scheduler hashes the prompt's full blocks with the same salted chain used for registration, touches the cached blocks, sets `num_computed_tokens` to the hit length and prefills only the rest. Prefill attention now reads that cached context from the paged cache, and `/metrics` exposes hit/miss/hit-token counters. On the 3060, a repeated 1839-token prompt reuses 1824 tokens with identical greedy output.

## Root cause (for the milestone audit)
Three separate gaps, all "wired at the API, orphaned in the engine":
1. **Admission never looked up hits.** New sequences start with `block_hashes: Vec::new()`. `Scheduler::lookup_prefix_cache` returned None when that list was empty, so it only ever ran for preempted sequences.
2. **Even when blocks were returned, `num_computed_tokens` was not advanced.** `num_uncomputed` was computed before the lookup, so the full prompt was prefilled again.
3. **Prefill attention ignored cached context** (the TODO in `attention.rs`, which the Phase 13 research also flagged). SDPA prefill only attended over the step's own K/V. A real hit would therefore have produced wrong outputs while the counters rose. The same bug affected chunked prefill (prompts over the batch budget) and mixed decode+prefill steps. DeepSeek MLA had its own SDPA that never read the cache at all, decode included.

## What was built
- **scheduler.rs:**
  - `salted_block_hash_chain` is now the single `from_tokens_salted` path, used by both the lookup and `register_completed_blocks`.
  - `lookup_prefix_cache(seq_id) -> (block_ids, hashes)` makes no counter changes.
  - The waiting loop uses the hit before sizing the allocation. Its capacity check also counts cached blocks rescued from the free queue. If allocation fails, the touched blocks are freed and the sequence is requeued.
  - It sets `seq.block_hashes` (the Sequence field, not `seq.blocks.block_hashes`) to the hit prefix, so registration continues the chain, and it sets `num_prefix_cached_tokens`.
  - Added getters for hits, misses and hit tokens.
- **block_pool.rs / kv_cache.rs:**
  - Added `lookup_prefix_cache_hit` (no counting), `record_prefix_lookup(hit_tokens)` and the `prefix_cache_hit_tokens` counter.
  - `find_prefix_cache_hit` keeps its old counting semantics and now also adds hit tokens.
- **attention.rs (commit `7e840a8`):**
  - `gather_cached_kv` does `index_select` over the sequence's block-table row, then permute/reshape. It is dtype-agnostic and works on CPU and CUDA, with K and V head sizes taken from their own cache shapes.
  - `causal_mask_with_offset` lets query i see keys `0..=ctx+i`.
  - SDPA prefill prepends the cached K/V (cast to the activation dtype) to the fresh chunk K/V.
  - The flash-attn varlen path is bypassed when any sequence has cached context.
- **deepseek.rs (commit `207506f`):** MLA `sdpa_attention` uses the same gather and offset mask.
- **engine_loop.rs / worker_pool.rs / health.rs:**
  - The engine stores absolute scheduler totals into `Arc<AtomicU64>` right after each `schedule()`. This follows the `prefix_cache_hit_rate_bps` pattern and covers the embedding-only constructor too.
  - `WorkerPool` sums the totals across workers.
  - `/metrics` emits `crabinfer_prefix_cache_hits_total`, `crabinfer_prefix_cache_misses_total` and `crabinfer_prefix_cache_hit_tokens_total` (counters). The hit-rate gauge is kept.

## Measured evidence
**CPU replay test (tiny MoE, char-level tokenizer, block 16), `hit_tokens_total` before and after each of 3 requests:**
- With normalization: `[0, 0, 560, 1120]`. Request 1 is a miss; requests 2 and 3 reuse 560 tokens each. `crabinfer_prompt_normalized_total == 3`.
- Without normalization: `[0, 0, 80, 160]`. Only 80 tokens per request are shared: the template preamble plus the header bytes before the `cch=` value. After that the whole stable system prompt is recomputed.

**3060 CUDA (`scripts/verify_prefix_reuse.sh`, SmolLM2-360M-Instruct Q8_0 GGUF, release build):**
```
== prefix cache ON
prompt_tokens=1839
hit_tokens_total: before=0 after_req1=0 after_req2=1824 (hits=1 misses=1)
wall time (info): req1=1.166s req2=0.372s
completion 1: 
The answer is: blue.
completion 2: 
The answer is: blue.
hit tokens rose by 1824: OK
cold == warm: OK
== prefix cache OFF (--disable-prefix-cache)
completion (no cache): 
The answer is: blue.
hit_tokens_total (no cache): 0; wall time (info): 1.151s
warm == no-cache: OK
PASS
```
(The answer is correct: record 42 is blue. The model stopped at EOS before max_tokens 32.)

**Billing header note (from 11-04's real capture):** the real header had no `cch=`, and it was identical across runs. In that case normalization does not change prefix hits: the system prompt is shared either way. Whatever differs inside the user-message text blocks only limits reuse from the first differing token onward. Everything before it, including the full system prompt and tools, is still reused. This was not measured on a real Claude Code session, because the raw captures were deleted in 11-04.

## Tests
- **Core CPU** (`--features cpu-only,providers,test-fixtures --lib`): 916 pass.
  - New attention tests: offset mask, plus suffix-over-cached-prefix equals full prefill. The second one was verified to fail with the gather disabled.
  - New block_pool tests: uncounted lookup + record, and disabled lookup.
  - New scheduler tests: `prefix_reuse_second_request`, `prefix_reuse_full_prompt_hit_backs_off`, `prefix_reuse_salt_isolation`, `prefix_reuse_disabled`, `prefix_counters_once_per_admission`, `prefix_reuse_register_continues_chain`.
- **Core CUDA** (`--features cuda,providers,test-fixtures --lib`): 950 pass (baseline 940 + 10 new).
- **Server** (CPU and CUDA): lib 104, anthropic_messages_e2e 5, anthropic_prefix 5 (new), memory_budget_e2e 2, tiny_moe_e2e 1. All pass; CLI builds and passes.
- **anthropic_prefix.rs:**
  - `prefix_output_equality` (tiny MoE) and `prefix_output_equality_tiny_llama` compare greedy output for cold, warm hit, and `disable_prefix_cache`. The Llama one fails with the gather disabled.
  - `metrics_expose_prefix_counters`, `replay_with_normalization`, `replay_without_normalization`.

## Deviations from Plan

### Auto-fixed Issues
**1. [Rule 3 - Blocking] Prefill attention did not attend to cached context**
- **Found during:** reading the batch builder in Task 1 step 3. The coordinator's Phase 13 note flagged the same bug.
- **Fix:** context-aware SDPA prefill: gather from the paged cache, then an offset causal mask. Flash-attn varlen is bypassed in that case and left for Phase 13.
- **Files:** models/attention.rs
- **Commit:** 7e840a8. Its message is "fix(11-05): prefill attention reads cached prefix K/V from the paged cache". It was committed before the coordinator asked for the name "context-aware prefill attention", and I did not rewrite history.

**2. [Rule 1 - Bug] DeepSeek MLA attention never read the paged cache, decode included**
- **Found during:** Task 2. `prefix_output_equality` failed on tiny MoE.
- **Fix:** MLA `sdpa_attention` gathers cached K/V when the cache head geometry matches. This also changes (corrects) MLA decode: it now attends to the full context.
- **Files:** models/deepseek.rs, models/attention.rs (helpers `pub(crate)`, separate K/V head sizes)
- **Commit:** 207506f

**3. [Plan assumption] "Without normalization, hit tokens do not increase"**
- With a character-level tokenizer, the shared bytes before the `cch` value (the header is about 73 characters) form full blocks. So un-normalized requests still reuse about 80 tokens each.
- The test asserts the honest version: each un-normalized delta is at most header length + 64, and normalization adds more than 256 tokens on top. The plan's literal must-have ("does not rise") is not true for this tokenizer.
- Requests 2 and 3 use cch values 11111/22222/33333 as planned.

**4. [Test design] `prefix_counters_once_per_admission` disables the watermarks**
- With 5 blocks, a full pool triggers high-watermark preemption, and readmission is legitimately counted again. Watermarks are set to 2.0 so the test exercises the allocation-retry path. The filler request uses 31 tokens so its decode slot fits.

### Deferred Issues
- The tiny Llama equality test is in the server test file (HTTP level), not as a core unit test.
- For MLA configs where v_head_dim != qk head dim (real DeepSeek-V2), the paged cache is allocated with a single head_size, so K/V do not round-trip. Context gather is skipped there (old behavior). This is a pre-existing limitation.
- ~~Chunked prefill samples after a non-final chunk~~: fixed in 08f2e93 (see the addendum below).
- Performance: the gather does an `index_select` over the full context per layer for prefill-with-context steps (and for MLA decode). This is acceptable for correctness now; Phase 13 can replace it with a paged-prefill kernel.

## Commits (branch wt/11-05)
- 7e840a8 fix(11-05): prefill attention reads cached prefix K/V from the paged cache
- ba3ef1c fix(11-05): admission-time prefix cache reuse in scheduler
- 207506f fix(11-05): context-aware prefill attention for DeepSeek MLA
- 48b8739 feat(11-05): prefix cache hit/miss/token counters + Claude Code replay acceptance test
- f6fc2a8 test(11-05): CUDA prefix reuse verification script

## Addendum: chunked prefill continuation (coordinator follow-up, commit 08f2e93)

The Phase 13 plan checker found that chunked prefill never continued. Three problems:
- The scheduler's running loop hard-coded `num_tokens = 1`, so once a sequence was running, the rest of its prompt was fed one token per step.
- `sample_and_distribute` sampled, appended and sent a token after every non-final chunk.
- `is_all_decode` was `all(!is_first_schedule)`, so the speculative path could take a step that still contained a prefill.

It also turned up two more bugs:
- When the token budget ran out, the old running loop rebuilt `self.running` from only the sequences it had scheduled, so a running sequence that missed out was silently dropped.
- The draft-model prefill sync processed `prompt[0..num_tokens]` from position 0 on first schedule only. That is wrong after a prefix hit (it skipped the hit tokens) and wrong for later chunks.

**Fix (`08f2e93` fix(11-05): continue chunked prefill across steps; no sampling mid-prefill):**
- **Scheduler `schedule_running`:**
  - Runs in two passes over the priority-ordered running set. Decode sequences go first (1 token each), so they never starve behind a long prompt.
  - Then sequences still in prefill (`is_prefill()` or more than 1 token uncomputed) get `min(uncomputed, remaining budget)` tokens. These go through `allocate_slots`, and preemption on failure works as before.
  - Running sequences skipped for budget or `max_num_seqs` stay RUNNING with their blocks.
- **Engine `sample_and_distribute`:** when `num_computed + num_tokens < seq.num_tokens()` (a non-final chunk), it runs `update_after_step` and `register_completed_blocks` and then skips sample, append and send.
- **`is_all_decode`** (the speculative gate) = every scheduled sequence has `num_tokens == 1` and is not in prefill.
- **Draft sync** catches up on every prompt token the target has computed that the draft has not, covering chunks and prefix hits.

**Tests:**
- `test_chunked_prefill_completion` was rewritten. With budget 10 and a 25-token prompt it asserts chunks of 10, 10, 5, then decode of 1.
- New scheduler tests:
  - `test_chunked_prefill_with_decode_mixed`: budget 8. The decode sequence gets 1 token every step while a 20-token prompt is chunked 7/7/6.
  - `test_running_not_dropped_when_budget_exhausted`
  - `prefix_reuse_with_suffix_longer_than_budget`: 32-token hit, a 28-token suffix chunked 10/10/8, the hash chain continues, and the hit is counted once.
- New engine test `tiny_llama_chunked_prefill_matches_unchunked` (CPU, tiny Llama):
  - Setup: a short prompt A is decoding while a long prompt B (more than 70 tokens) is submitted.
  - Greedy output for A and B with budget 16 equals the output with budget 4096. This covers mixed decode+prefill batches.
  - Also with the prefix cache on and a warm 40-token prefix: hit of at least 32 tokens, the suffix is longer than the budget, and B's output is still identical.
  - Against the old scheduler/engine code it fails: B gives `[44, 74, 123, ...]` vs `[6, 75, 20, ...]`.

**GPU re-check** (rebuilt release, 3060, SmolLM2-360M Q8):
- `verify_prefix_reuse.sh`: PASS (+1824 hit tokens, identical output).
- New `--max-num-batched-tokens 256` option, where the cold 1839-token prompt is prefilled in 8 chunks: also PASS. The completion "The answer is: blue." is identical for the chunked cold run, the prefix-hit run, and the no-cache run. Wall time (for information only): 0.89s cold, 0.37s with the hit.
- Commit `cbdbceb` adds that script option.

**Test counts after the fix:**

| Suite | Result |
|---|---|
| Core CPU lib | 920 pass |
| Core CUDA lib | 954 pass |
| Server, CPU and CUDA | lib 104, anthropic_messages_e2e 5, anthropic_prefix 5, memory_budget_e2e 2, tiny_moe_e2e 1, all pass |
| CLI | passes |

**Commits added:**
- 08f2e93 fix(11-05): continue chunked prefill across steps; no sampling mid-prefill
- cbdbceb test(11-05): verify_prefix_reuse.sh --max-num-batched-tokens option

## Self-Check: PASSED
