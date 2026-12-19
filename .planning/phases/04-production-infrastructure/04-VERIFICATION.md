---
phase: 04-production-infrastructure
verified: 2026-12-19T03:30:00Z
status: passed
score: 10/10 must-haves verified
re_verification:
  previous_status: gaps_found
  previous_score: 6/10
  gaps_closed:
    - "--workers N spawns N workers (Phase 5-7: clone_model + shared Arc weights)"
    - "Workers share weights (clone_model() clones Arc tensors)"
    - "Embedding model loader (Phase 6: BERT/NomicBert encoder; EngineHandle::embed uses encoder)"
    - "Round-robin / cache-aware distribution end-to-end (Phase 7 --routing-policy wiring)"
    - "Per-worker VRAM budget (Phase 11 plan 03 FOUND-01: MemoryBudget splits KV once across workers)"
  gaps_remaining: []
human_verification: []
---

## Re-verification in Phase 11 (2026-12-19)

The original report (2026-03-13, below) is kept as history. All three gaps were closed after it:

| Original gap | Closed by | Current evidence |
|---|---|---|
| Multi-worker was a no-op (truths 9, 10; WORK-01/02/03) | Phases 5 and 7 | `crabinfer-server/src/lib.rs:504-645` creates `num_workers` handles via `ModelRunner::clone_model()` (`models/mod.rs:138`, Arc-shared candle tensors). `memory_budget_e2e::kv_budget_shared_across_two_workers` passes with 2 workers; routing policy tests `test_routing_policy_{toml,cli_override,env_override,default_none}` and `worker_pool::tests::test_cache_aware_routing_with_salt` pass. |
| Per-worker VRAM over-allocation (found in v1.0 audit) | Phase 11 plan 03 (FOUND-01) | `scripts/verify_kv_budget.sh` on RTX 3060, 2026-12-19: W=1 delta 2287 MiB / 2378 blocks, W=3 delta 1343 MiB / 332 blocks per worker, both under limit 3372 MiB: PASS. |
| Embeddings were stubs (truth 8; EMBD-02) | Phase 6 | `serving/models/bert.rs` (`test_bert_embed_shape`, `test_nomic_bert_config_parse`, `test_bert_mean_pool`) and `EngineHandle::embed` uses the encoder (`engine_loop.rs:787-815`); hash fallback only when no encoder/table. Real-model cosine check: `docs/validation/3060-prevalidation-v1.1.md` (embed row). |

Status of all 10 truths: 1-7 unchanged VERIFIED; 8 VERIFIED (Phase 6); 9 VERIFIED; 10 VERIFIED. Requirements EMBD-02, WORK-01, WORK-02, WORK-03 now SATISFIED. Both original human-verification items (TOML precedence, embeddings shape) are covered by config.rs tests (`test_merge_cli_overrides`, routing tests) and the 3060 embed check.

Residual note: with `--workers > 1` CUDA graphs are disabled (workers share one CUDA stream); logged at startup (`lib.rs:592`).

---
# Original report (2026-03-13, superseded)


# Phase 4: Production Infrastructure Verification Report

**Phase Goal:** The server runs across multiple workers with shared weights, reads config from TOML, safely isolates cache across tenants, and serves embedding vectors via the standard OpenAI endpoint
**Verified:** 2026-03-13T14:30:00Z
**Status:** gaps_found
**Re-verification:** No -- initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | A crabinfer.toml file configures the server without CLI flags | VERIFIED | config.rs: load_config() reads TOML, to_server_config() fills defaults. 6 unit tests pass. |
| 2 | CLI flags override TOML values when both are present (CLI > env > TOML > defaults) | VERIFIED | config.rs: apply_cli_overrides() + apply_env_overrides() implement full precedence chain. Test test_merge_cli_overrides confirms. |
| 3 | Requests with different cache salt values cannot share cached KV blocks | VERIFIED | block.rs: from_tokens_salted() mixes salt bytes into FNV-1a. kv_cache.rs tests confirm different salts produce different hashes and cache lookups fail across tenants. |
| 4 | Requests with the same salt can still share prefix cache blocks | VERIFIED | block.rs: test_block_hash_salted_none_backward_compat confirms salt=None matches from_tokens. kv_cache.rs test confirms same salt finds cached blocks. |
| 5 | Block hashes exposed via EngineHandle API for cache-aware routing | VERIFIED | engine_loop.rs: block_hashes() reads Arc<Mutex<Vec<BlockHash>>> snapshot updated each engine loop step. block_pool.rs: active_block_hashes() filters ref_count > 0. 3 tests pass. |
| 6 | POST /v1/embeddings returns vectors in OpenAI format for single input | VERIFIED | routes/embeddings.rs: create_embeddings handler returns EmbeddingResponse with object="list", data array, usage. types/embeddings.rs: 5 serialization/deserialization tests pass. Route registered at /v1/embeddings in routes/mod.rs. |
| 7 | POST /v1/embeddings returns vectors for batched inputs | VERIFIED | types/embeddings.rs: EmbeddingInput::Batch(Vec<String>) with serde untagged enum. into_texts() normalizes both variants. test_deserialize_batch_input confirms. |
| 8 | Embedding model can be loaded alongside or instead of a generative model | FAILED | EngineHandle::embed() produces stub 128-dim vectors from token IDs. ModelRunner::embed() default returns error. No embedding model loader exists. |
| 9 | --workers N spawns N inference workers sharing model weights | FAILED | WorkerPool abstraction exists but load_serving_engine() always creates WorkerPool::new(vec![handle]) with a single handle regardless of config.workers value. |
| 10 | Requests are distributed across workers (round-robin or cache-aware) | PARTIAL | WorkerPool::submit() implements round-robin via AtomicUsize. 5 tests verify distribution logic. However, since only 1 worker is ever created, this is untested end-to-end. |

**Score:** 6/10 truths verified (truths 8, 9, 10 failed/partial)

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `crabinfer-server/src/config.rs` | TOML config parsing, merge logic | VERIFIED | 445 lines, CrabInferConfig, CliOverrides, load_config, apply_env_overrides, apply_cli_overrides, 6 tests |
| `crabinfer-core/src/serving/block.rs` | Salt-aware BlockHash::from_tokens_salted | VERIFIED | from_tokens delegates to from_tokens_salted. Salt mixed into FNV-1a initial state. 4 salt tests. |
| `crabinfer-core/src/serving/sequence.rs` | cache_salt field on SamplingParams | VERIFIED | cache_salt: Option<String> at line 75, default None |
| `crabinfer-core/src/serving/engine_loop.rs` | block_hashes() and embed() on EngineHandle | VERIFIED (structure) | block_hashes() at line 536 reads snapshot. embed() at line 553 exists but returns stub vectors. |
| `crabinfer-core/src/serving/block_pool.rs` | active_block_hashes() | VERIFIED | Line 219: filters ref_count > 0 blocks with hashes. 3 tests. |
| `crabinfer-server/src/types/embeddings.rs` | EmbeddingRequest, EmbeddingResponse types | VERIFIED | 138 lines, full OpenAI format types, 5 tests |
| `crabinfer-server/src/routes/embeddings.rs` | POST /v1/embeddings handler | VERIFIED | 61 lines, handles single/batch input, returns OpenAI format, proper error handling |
| `crabinfer-core/src/serving/worker_pool.rs` | WorkerPool with submit(), round-robin | VERIFIED | 213 lines, full EngineHandle API parity, 5 tests |
| `crabinfer-server/src/state.rs` | AppState with WorkerPool | VERIFIED | serving_engine: Option<WorkerPool> at line 17 |
| `crabinfer-server/src/lib.rs` | Multi-worker engine startup | PARTIAL | WorkerPool wrapping exists but always creates single worker. Comment acknowledges ModelRunner: Clone needed. |

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| config.rs | lib.rs | load_config() called before run_server() | WIRED | lib.rs line 63: config::apply_env_overrides(&mut config) |
| cmd_serve.rs | config.rs | CLI args override TOML | WIRED | CLI builds CliOverrides, calls merge_cli_overrides and apply_cli_overrides |
| block.rs | kv_cache.rs | Salt passed to BlockHash computation | WIRED | kv_cache.rs tests call from_tokens_salted with salt, verify isolation |
| engine_loop.rs | block_pool.rs | block_hashes() reads active hashes | WIRED | engine_loop.rs line 746: scheduler.active_block_hashes() updates snapshot |
| routes/embeddings.rs | engine_loop.rs | calls engine.embed(tokens) | WIRED | embeddings.rs line 30: engine.embed(texts) |
| routes/mod.rs | routes/embeddings.rs | route registration | WIRED | routes/mod.rs line 25: .route("/v1/embeddings", post(embeddings::create_embeddings)) |
| worker_pool.rs | engine_loop.rs | WorkerPool holds Vec<EngineHandle> | WIRED | submit() delegates to workers[idx].submit() |
| lib.rs | worker_pool.rs | run_server creates WorkerPool | PARTIAL | Creates WorkerPool but always with single handle |
| routes/openai.rs | state.rs | Routes use WorkerPool | WIRED | openai.rs functions accept &WorkerPool |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-----------|-------------|--------|----------|
| CONF-01 | 04-01 | TOML config file support | SATISFIED | config.rs with full parsing, load_config, 6 tests |
| CONF-02 | 04-01 | Config precedence: CLI > env > TOML > defaults | SATISFIED | apply_cli_overrides, apply_env_overrides, merge_cli_overrides chain |
| PCCH-01 | 04-02 | Cache salting for tenant isolation | SATISFIED | from_tokens_salted with salt mixing, cache_salt on SamplingParams, kv_cache isolation tests |
| PCCH-02 | 04-02 | Cache-aware routing via block hash exposure | SATISFIED | EngineHandle::block_hashes(), BlockPool::active_block_hashes(), snapshot pattern |
| EMBD-01 | 04-03 | POST /v1/embeddings returning OpenAI format | SATISFIED | Route handler, types, wired into router. Returns correct format (even though vectors are stubs). |
| EMBD-02 | 04-03 | Load embedding models (nomic-embed, gte-small) | BLOCKED | No embedding model loader exists. embed() returns stub vectors. ModelRunner::embed() default returns error. |
| EMBD-03 | 04-03 | Batch embedding support | SATISFIED | EmbeddingInput::Batch variant, into_texts() normalizes, handler iterates batch |
| WORK-01 | 04-04 | Spawn N inference workers behind load balancer | BLOCKED | WorkerPool exists but load_serving_engine always creates 1 worker. |
| WORK-02 | 04-04 | Shared model weights via mmap across workers | BLOCKED | Cannot verify; multiple workers never created |
| WORK-03 | 04-04 | Request routing: round-robin or cache-aware | PARTIAL | Round-robin logic verified by 5 tests; untested end-to-end with multiple workers |

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| engine_loop.rs | 563 | Stub embedding (128-dim deterministic vector) | Blocker | EMBD-02 unmet: no real embedding model output |
| lib.rs | 439-449 | Always creates 1 worker regardless of --workers N | Blocker | WORK-01/02 unmet: multi-worker is a no-op |
| engine_loop.rs | 1948,1983 | TODO: logprobs for speculative tokens | Info | Pre-existing, not phase 4 scope |

### Human Verification Required

### 1. TOML Config End-to-End

**Test:** Create a crabinfer.toml with port=9090, host=0.0.0.0. Start server without CLI flags. Verify it binds to 0.0.0.0:9090. Then restart with --port 7070 and verify CLI wins.
**Expected:** Server uses TOML values when no CLI flags. CLI overrides TOML when both present.
**Why human:** Requires running the server binary with a model.

### 2. Embeddings Endpoint Response Shape

**Test:** POST to /v1/embeddings with {"model":"test","input":["hello","world"]}. Verify response has object="list", two embedding objects with correct indices.
**Expected:** Valid OpenAI-format JSON response with 128-dim float vectors.
**Why human:** Requires running server with a loaded model.

### Gaps Summary

Three gaps block full goal achievement:

1. **Multi-worker serving is a no-op (WORK-01, WORK-02, WORK-03):** The WorkerPool abstraction is correct and tested, but `load_serving_engine()` in lib.rs always creates a single EngineHandle regardless of the `--workers N` flag value. The comment on line 439-441 explicitly acknowledges this: "multi-worker model cloning requires ModelRunner: Clone which will be added when the full multi-GPU pipeline lands." The root cause is that `ModelRunner` (a trait object `Box<dyn ModelRunner>`) cannot be cloned to create additional worker instances.

2. **Embedding model loading is missing (EMBD-02):** The /v1/embeddings endpoint exists and returns correct OpenAI-format responses, but the actual embedding computation is a stub producing deterministic 128-dim vectors from token IDs. No code exists to load a dedicated embedding model (nomic-embed, gte-small). ModelRunner::embed() has only a default error implementation.

3. **Round-robin untested end-to-end (WORK-03 partial):** The round-robin distribution algorithm works correctly in unit tests, but cannot be verified end-to-end because only one worker is ever instantiated. This gap is a consequence of gap #1.

---

_Verified: 2026-03-13T14:30:00Z_
_Verifier: Claude (gsd-verifier)_
