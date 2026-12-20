---
gsd_state_version: 1.0
milestone: v1.1
milestone_name: MoE & Local Efficiency
status: planning
stopped_at: Completed 11-04-PLAN.md
last_updated: "2026-12-19T00:55:38.233Z"
last_activity: 2026-11-24 - v1.1 roadmap created (7 phases, 47/47 requirements mapped)
progress:
  total_phases: 7
  completed_phases: 0
  total_plans: 7
  completed_plans: 0
  percent: 0
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-11-24)

**Core value:** Ship every CUDA/Linux feature buildable on RTX 3060, closing gap with vLLM for single-GPU deployments; v1.1 extends to large MoE models and agent workloads
**Current focus:** Phase 11 - Foundations, Debt & Harness

## Current Position

Phase: 11 of 17 (Foundations, Debt & Harness)
Plan: 11-01..11-04 complete (fixture+harness; pinned gauge; MemoryBudget; Anthropic normalization)
Status: In progress
Last activity: 2026-11-24 - v1.1 roadmap created (7 phases, 47/47 requirements mapped)

Progress: [..........] 0% (v1.1)

## Performance Metrics

**Velocity (v1.1):**
- Total plans completed: 1 (11-01: 25min, 2 tasks, 8 files)

*v1.0 per-plan history archived in milestones/v1.0-ROADMAP.md*

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Setup: AWQ reuses GPTQ INT4 infrastructure (same W4A16 packed format)
- Setup: KernelBackend trait for fused ops with unfused defaults (CPU/Metal unaffected)
- Setup: Safetensors loader delegates to candle MmapedSafetensors
- [Phase 01]: Norm weights and embeddings always loaded as FP in quantized models
- [Phase 01]: GptqLinear qweight_marlin and backend fields default to None — Plan 03 populates
- [Phase 01]: reformat_for_marlin() stub returns Ok(false) — Plan 03 implements real Marlin reformatting
- [Phase 01-model-loading-and-quantization]: Plan 00: Test stubs upgraded to concrete tests because implementations existed from prior session commits (b03b5ab, b8e95fe, 1f1062a)
- [Phase 01-model-loading-and-quantization]: sha2 and anyhow made non-optional dependencies since verify_sha256 is core functionality (not cloud-only)
- [Phase 01-model-loading-and-quantization]: sha2 made non-optional (always-on) — SHA-256 is core security, not just for providers
- [Phase 01-model-loading-and-quantization]: tokio::runtime::Handle::current().block_on() for sync-to-async bridge in load_serving_engine
- [Phase 01-model-loading-and-quantization]: HF repo ID used as model_id instead of directory basename for consistent reporting
- [Phase 04]: Salt bytes mixed into FNV-1a initial state on first block only; chaining propagates salt
- [Phase 04]: Arc<Mutex<Vec<BlockHash>>> snapshot pattern for non-blocking block_hashes() reads
- [Phase 01.1]: Tests gated with cfg(feature=cuda) so they compile only when CUDA toolchain available
- [Phase 01.1]: I32 as default metadata_dtype for CUDA graph buffers (matches vLLM, halves metadata memory)
- [Phase 01.1]: Safetensors loader uses direct GPU load with CPU fallback for I32/I16 tensors
- [Phase 01.2]: Wave 0 stubs use #[should_panic(expected = 'not yet implemented')] so they compile but fail at runtime — Plan 01 will replace todo!() with real assertions
- [Phase 01.2]: DTYPE-06 (forward pass dtype) has no dedicated test — candle matmul uses tensor native dtype automatically; covered by GPU integration testing
- [Phase 01.2]: weight_dtype_bytes added as final parameter to profile_gpu_memory (after kv_dtype_bytes) for API consistency
- [Phase 01.2]: VRAM savings log guarded by serving_dtype != DType::F32 to avoid noisy F32-only startup logs
- [Phase 03-guided-decoding]: IndexCache::new(vocab, max_entries) + new_default(vocab) API: explicit capacity; default 256
- [Phase 03-guided-decoding]: store() not fetch_add() for guided cache counters — IndexCache snapshots are absolute cumulative values
- [Phase 03-guided-decoding]: guided_cache_stats() reads from EngineHandle shared atomics directly — no engine thread round-trip needed at /metrics read path
- [Phase 03-guided-decoding]: validate_constraint_via_tempvocab: WorkerPool::validate_constraint() builds temporary vocabulary per call — no caching, but correct and avoids architectural changes
- [Phase 03-guided-decoding]: stop_token_suppression: implemented inline in sample_and_distribute() using guided_states.contains_key() — no new message types needed
- [Phase 05-wiring-fixes]: RoutingPolicy::RoundRobin remains the default for backward compatibility; new_with_policy() opt-in to CacheAware
- [Phase 05-wiring-fixes]: block_size field on WorkerPool (default 16) mirrors KV cache block size for hash chunking
- [Phase 05-wiring-fixes]: parse_lfs_sha256_map extracted as pure function for testability without HTTP
- [Phase 05-wiring-fixes]: graceful degradation on HF API failure: empty map + warn, never block download
- [Phase 06-embedding-model-loader]: BertEmbeddingRunner wraps candle-transformers BertModel; NomicBertRunner implements custom encoder inline for non-standard nomic-bert architecture
- [Phase 06-embedding-model-loader]: clone_model() reloads from disk for embedding models (not cheaply clonable)
- [Phase 06-embedding-model-loader]: broadcast_matmul via unsqueeze(0) for 3D x 2D tensor matmul (candle requires same rank)
- [Phase 06-embedding-model-loader]: embedding_model field in EngineHandle as Arc<Mutex<Box<dyn ModelRunner>>> for encoder-only bypass; new_embedding_only() uses dropped receiver so submit() returns Err(Shutdown) safely
- [Phase 06-embedding-model-loader]: HfArchitectureProbe and ModelArchitecture made pub (not pub(crate)) so server crate can detect embedding-only architecture without re-reading config.json in a separate function
- [Phase 07-server-wiring-last-mile]: parse_routing_policy() as private helper near WorkerPool construction site — pure function, easily unit-testable; unknown strings degrade to RoundRobin with warning, never panic
- [Phase 07-server-wiring-last-mile]: TOKN-01: Source-level contract tests chosen over runtime mocks to pin batch embed call chain — avoids tokenizer trait refactor; std::fs::read_to_string + CARGO_MANIFEST_DIR pattern established
- [Phase 07-server-wiring-last-mile]: cache_salt placed adjacent to priority in ChatCompletionRequest for consistent CrabInfer extension grouping; serde(default) preserves backward compatibility
- [Phase 07-server-wiring-last-mile]: 503 returned for /v1/completions when serving engine missing — no legacy fallback; logprobs serializes as null (not omitted) per OpenAI client expectations
- [Phase 08-fused-kernel-coverage]: No per-model #[cfg(feature = 'cuda')] guards — KernelBackend trait handles dispatch internally
- [Phase 08-fused-kernel-coverage]: Quantized lm_head handled automatically by forward_linear_fused None-branch (no caller changes)
- [Phase 09-cache-salt-engine-bridge]: Task 3 gating approach (b): internal decode-phase early return inside register_completed_blocks keeps engine_loop call unconditional and minimal
- [Phase 09-cache-salt-engine-bridge]: seq.block_hashes (Sequence field) is the target for PCCH-01, not seq.blocks.block_hashes (SequenceBlocks) — dual-field trap avoided
- [Phase 09-cache-salt-engine-bridge]: BlockHash::from_tokens_salted is the only hashing call in register_completed_blocks; None salt preserves backward compat via block.rs:55
- [Phase 09-cache-salt-engine-bridge]: compute_prompt_hashes and best_prefix_worker accept Option<&str> salt; None preserves pre-PCCH-02 behavior
- [Phase 09-cache-salt-engine-bridge]: submit() extracts sampling_params.cache_salt.as_deref() at CacheAware branch only; RoundRobin path unchanged
- [Phase 09-cache-salt-engine-bridge]: PCCH-01 (storage) and PCCH-02 (routing) use same from_tokens_salted with same cache_salt — both hash domains align
- [Phase 10-multi-arch-marlin-activation]: activate_marlin placed in per-model files (not safetensors_loader.rs) because DeepSeek MoeLayer fields and Phi3 qkv_proj are private to their modules
- [Phase 10-multi-arch-marlin-activation]: Activation block copied verbatim from Qwen reference — identical guard structure ensures consistency across all 5 architectures
- [Phase 11]: Tiny-MoE fixture: DeepSeekV2 format, char-level WordLevel tokenizer, vocab 128, max_pos 1024; build_state() split from run_server

- [Phase 11-01]: Tiny-MoE fixture is DeepSeekV2 format, char-level tokenizer (vocab 128); build_state() split from run_server for in-process HTTP tests
- [Phase 11-01]: detect_backend returns CpuBackend for CPU devices even in cuda builds

### Pending Todos

None yet.

### Roadmap Evolution

- Phase 01.1 inserted after Phase 1: CUDA Graph Capture and Candle Fork Patches (URGENT) — H100 testing revealed CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED is the #1 performance gap vs vLLM (30-40%)
- Phase 01.2 inserted after Phase 1: BF16/FP16 Serving Support (URGENT) — H100 testing showed FP32-only serving wastes 2x VRAM (40GB vs needed 20GB)

### Blockers/Concerns

- v1.1 Phase 14 (Expert Offload) is highest risk; 6GB hit rates unmeasured, so start with a measurement spike
- Phases 12, 14, 15 carry research flags (run /gsd:research-phase first)
- Phase 12 and 13 can run in parallel; Phase 15 is the reorder candidate if 14 slips
- Qwen2/3-MoE currently misdetected as dense Qwen (safetensors_loader.rs:236); fixed in Phase 12
- MTP test checkpoint (MiMo-7B candidate) unverified before Phase 15

## Session Continuity

Last session: 2026-12-19T00:55:38.231Z
Stopped at: Completed 11-06-PLAN.md (marlin 3060 check FAIL, see deferred-items.md)
Resume file: None

### Carry-forward for Phase 12 (found in 11-01)
- DeepSeek `sdpa_attention` (deepseek.rs MLA) attends only within the current chunk and never reads the paged KV cache → decode steps attend only to themselves; logits finite but semantically wrong. MUST be fixed in Phase 12 alongside MOE-02 routing correctness (add a greedy-vs-reference test).
- (11-02) `--swap-space` is a no-op in the server: SwapManager::new has no callers outside swap.rs. Phase 16 (host KV tier) must wire the real pinned path; PinnedAccountant is ready.

## Progress log (2026-12-19)
- Phase 11: code complete; VERIFICATION = human_needed (only FOUND-06 H100 run pending — bundle with 15-08/12-08 H100 items, needs Luis's cost approval).
- Merged to v1.1-impl: 11-05 (prefix reuse + chunked prefill continuation), RopeStyle fix, Marlin server activation, Qwen bias-add graph capture, 12-01.
- Execution model: per-phase worktrees crabinfer-wt-{12,13,15} on wt/{N}; plans start with `git merge v1.1-impl`; orchestrator merges each finished plan. GPU lock /tmp/crabinfer-gpu.lock.
- Carry-forward for Phase 16: `--swap-space` still no-op in server; HKV must add a server e2e showing nonzero then zero pinned bytes.
- Known gaps logged: AWQ packing likely wrong (12-07 adds AWQ grouped parity), Marlin under graph capture untested (GPTQ/AWQ run eager).

## 2026-12-20: v1.1 complete

All phases 11-17 done; milestone audit 46/47 green (KVQ-04 partial by owner decision), approved by Luis. PR #1 (v1.1-impl -> main) open. Candle fork commits (ios-metal-fix up to f1bc1bba) still unpushed. Next: merge PR, then /gsd:complete-milestone and v1.2 planning (see v1.2 follow-ups in the PR body).
