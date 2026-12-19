# Phase 11: Foundations, Debt & Harness - Research

**Researched:** 2026-12-19
**Domain:** Rust/candle PagedAttention serving engine internals (VRAM budgeting, CUDA graph gating, synthetic test fixtures, bench harness, Anthropic-API prompt normalization, milestone debt)
**Confidence:** HIGH on code-level findings (read from source on branch v1.1-impl); MEDIUM on Claude Code header format (secondary sources); LOW on pinned-RAM observability beyond the one probe run here.

<user_constraints>
## User Constraints (from CONTEXT.md)

No `11-CONTEXT.md` exists for this phase (no discuss-phase run). Constraints come from the approved v1.1 roadmap and the orchestrator brief:

### Locked Decisions
- Phase requirement IDs: FOUND-01, FOUND-02, FOUND-03, FOUND-04, FOUND-05, FOUND-06, PNORM-01.
- v1.1 scope (approved): v1.0 debt cleanup folded into this phase; MoE runs eager in v1.1 (explicit capability flag); Qwen MoE support is Phase 12, not here.
- FOUND-06 (H100 validation) needs a paid Vast.ai rental: plan it as a separate, human-gated plan (checkpoint) so the rest of the phase is not blocked.
- Environment: RTX 3060 Laptop 6GB sm_86, CUDA 12.0, 30GB RAM, 16 cores; NCCL behind the `nccl` feature; branch `v1.1-impl`.

### Claude's Discretion
- Design of `MemoryBudget`, the capability-flag API shape, fixture layout, bench script design, normalization design, and plan/wave split.

### Deferred Ideas (OUT OF SCOPE)
- Batched MoE rewrite, Qwen2/3-MoE detection, DeepSeek routing correctness (Phase 12); int8 KV (13); offload (14); drafting (15); host KV tier (16); ops/UX (17).
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| FOUND-01 | Multi-worker KV budget divided across workers; total never exceeds VRAM fraction | Root cause found: server sizes KV from **system RAM** (not VRAM), ignores `gpu_memory_utilization`, and gives each worker the full block count. Fix = `MemoryBudget` in `gpu_memory.rs` + use in `load_serving_engine` |
| FOUND-02 | Models declare graph-capture capability; MoE runs eager with a startup log | Add `ModelRunner::supports_graph_capture()` (default true); DeepSeek returns false; gate `CudaGraphConfig.enabled` in `engine_loop.rs:423` |
| FOUND-03 | Synthetic tiny-MoE fixture, no downloads | DeepSeekV2 arch is the only MoE the loader accepts; exact tensor names/shapes documented below; write with `candle_core::safetensors::save` |
| FOUND-04 | Interleaved A/B bench asserting VRAM/pinned-RAM baseline | New `scripts/ab_bench.py` (stdlib, ABBA + noise arm). Pinned RAM is NOT visible in `/proc` (probe-verified) -> needs an engine-reported gauge |
| FOUND-05 | v1.0 debt closed | Exact file list and the dead-code scope (method AND 4 fields) below |
| FOUND-06 | H100 validation documented | Validation checklist + script design; human-gated plan; most items can be pre-validated on the local 3060 |
| PNORM-01 | Claude Code prefix reuse on `/v1/messages` | Three blockers found: `system` is `Option<String>` (array form -> 422), no header stripping, `/metrics` has only a hit-rate gauge (no counters) |
</phase_requirements>

## Summary

Phase 11 is almost entirely "touch existing code" work, and the research turned up several things the roadmap does not state. (1) The v1.0 "multi-worker KV budget" debt is bigger than "divide by N": `load_serving_engine` (`crabinfer-server/src/lib.rs:447,852`) computes KV blocks from **25% of system RAM capped at 8 GB, assuming F32 KV**, passes the result as `num_kv_cache_blocks: Some(..)`, which makes the engine's VRAM-aware `profile_gpu_memory` path (`engine_loop.rs:337-355`) unreachable from the server. `--gpu-memory-utilization` is therefore silently ignored on the server path, and each extra worker is given the same full block count. The fix must replace the RAM heuristic with a VRAM-based budget, not just divide it. (2) PNORM-01 has more blockers than the header: `MessagesRequest.system` is `Option<String>`, but Claude Code sends `system` as an array of text blocks, so those requests currently fail deserialization before any normalization could run; and `/metrics` exposes only `crabinfer_prefix_cache_hit_rate` (a gauge averaged across workers), not hit/miss counters. (3) Pinned host memory (`cudaHostAlloc`) does not appear in `VmLck`, `VmPin` or `/proc/meminfo` `Unevictable` (verified by probe on this machine), so the A/B harness's "pinned RAM returns to baseline" assertion needs an engine-side accounting gauge.

The remaining items are routine: a default-method capability flag on `ModelRunner` (MoE's per-token `to_vec1()` host sync and MLA's per-call host-built mask make DeepSeek uncapturable), a synthetic DeepSeekV2-format tiny model written at test time, a stdlib Python ABBA benchmark script, VERIFICATION/VALIDATION doc work, and a scripted H100 validation run.

**Primary recommendation:** Build a pure, unit-testable `MemoryBudget` (inputs injected, so it tests on CPU), route `load_serving_engine` through it, then add the other six items as independent plans; keep FOUND-06 as a final checkpoint plan.

## Standard Stack

No new crates are required for the Rust work. Use what is already in the workspace.

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| candle-core (lspecian fork, branch `ios-metal-fix`) | git | `safetensors::save`, `Tensor`, CUDA mem query via `cudarc` re-export | Already the engine's tensor lib; `cuMemGetInfo_v2` already used in `gpu_memory.rs:226` |
| tokenizers | existing | Load a handwritten `tokenizer.json` for the fixture | Server already requires `tokenizer.json` in a safetensors dir (`lib.rs:~330`) |
| tempfile 3 | existing dev-dep in core | Fixture directories | Already a dev-dependency of `crabinfer-core` |
| axum 0.8 + `tower` (`util` feature, dev-dep) | existing / add dev-dep | In-process `oneshot` HTTP tests of `create_router` | Avoids binding ports in CI |
| Python 3 stdlib (`urllib`, `subprocess`, `statistics`) | n/a | `scripts/ab_bench.py` | Matches existing `scripts/benchmark.py` (no pip deps) |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` | driver | Device-level VRAM reading in bench/validation scripts | Bench baseline assertion; no NVML crate (project decision) |
| `/proc/<pid>/status` `VmRSS` | kernel | Leak proxy for host memory | Bench baseline assertion (pinned memory shows up in RSS once touched, not in VmLck/VmPin) |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| In-process router test | Spawn `run_server` on a free port | Port race + slower; only needed if router construction cannot be split out |
| `Tensor::randn` for fixture weights | Hand-rolled seeded xorshift filling `Vec<f32>` | **Use xorshift.** CPU candle RNG is not seedable, so `randn` makes fixture output non-deterministic |
| New metrics crate | Existing hand-formatted Prometheus in `routes/health.rs` | Keep existing style |

**Installation:** no new runtime deps. Dev-dep only: `tower = { version = "0.5", features = ["util"] }` and `tempfile = "3"` in `crabinfer-server/Cargo.toml`. Core gets a `test-fixtures` feature (or `#[cfg(any(test, feature = "test-fixtures"))]`) so the server crate's tests can call the fixture writer.

## Architecture Patterns

### Recommended Project Structure
```
crabinfer-core/src/serving/
├── gpu_memory.rs          # + MemoryBudget (pure struct + fn), measured-used VRAM
├── models/mod.rs          # + ModelRunner::supports_graph_capture()
├── models/deepseek.rs     # override -> Unsupported("MoE routing syncs to host")
├── engine_loop.rs         # gate CudaGraphConfig.enabled; prefix hit/miss atomics
├── worker_pool.rs         # sum prefix hits/misses
└── testing/tiny_moe.rs    # NEW (cfg test / feature test-fixtures): write_tiny_moe(dir)
crabinfer-server/
├── src/lib.rs             # use MemoryBudget; split run_server into build_state() + serve
├── src/types/anthropic.rs # SystemPrompt enum (String | blocks)
├── src/prompt_normalize.rs# NEW: normalize_system()
├── src/routes/anthropic.rs# one build_messages(req) helper used by BOTH paths
├── src/routes/health.rs   # + prefix counters, graphs gauge, budget gauges
└── tests/                 # NEW: tiny_moe_e2e.rs, anthropic_prefix.rs
scripts/ab_bench.py, scripts/h100-validate.sh
```

### Pattern 1: MemoryBudget (FOUND-01)
**What:** A pure value type computed once at startup from injected numbers, so unit tests need no GPU.
**Facts from source:**
- `estimate_kv_cache_blocks` (`lib.rs:852`): RAM/4 capped 8 GB, assumes 4-byte KV, clamps 16..8192, ignores device. Used for CUDA too.
- Engine path with `num_kv_cache_blocks: None` calls `profile_gpu_memory` which uses `estimate_weights_memory` (an estimate) and `gpu_memory_utilization`, clamp 16..65536. The server never reaches it.
- Per worker the engine allocates `allocate_kv_caches(.., num_blocks, ..)` (`engine_loop.rs:352`), so N workers = N x blocks. Draft model share is a separate 85/15 split (`lib.rs:449-457`).
- Weights are loaded **before** block counting (`lib.rs` model load precedes `estimate_kv_cache_blocks`), so measured used VRAM is available: `used = total - free` from `query_gpu_memory_info()` (`gpu_memory.rs:221`).
- `query_gpu_memory_info` calls `CudaDevice::new_with_stream(0)` each time (creates a new stream handle); acceptable at startup, do not call it per step.

**Design:**
```rust
// gpu_memory.rs (sketch)
pub struct MemoryBudget { pub total: usize, pub used_now: usize, pub fraction: f64, pub activation_reserve: usize }
impl MemoryBudget {
    pub fn kv_bytes(&self) -> usize { ((self.total as f64 * self.fraction) as usize)
        .saturating_sub(self.used_now + self.activation_reserve) }
    /// Split once: workers share one pool; draft model takes `draft_frac` of the total.
    pub fn kv_blocks_per_worker(&self, bytes_per_block: usize, workers: usize, draft_frac: f64) -> (usize /*target*/, usize /*draft*/) { .. }
}
```
- `bytes_per_block` must use the **resolved KV dtype** (`kv_cache_block_bytes(model_config, kv_dtype_bytes)` already exists, `gpu_memory.rs:36`), not hard-coded F4. Expose the same `resolve(serving_dtype)` the engine uses.
- Non-CUDA devices (Metal unified memory, CPU): keep the existing RAM heuristic behind the same API so behavior there is unchanged.
- Keep clamps, but never let the `max(16)` floor break the budget invariant silently: log a WARN when the floor overrides the budget.
- Startup log (the success criterion): one table line, e.g. `KV budget: total=6.0GB fraction=0.90 weights_used=... reserve=... kv=... workers=N blocks_per_worker=B dtype=...`. Also export `crabinfer_kv_budget_bytes` and `crabinfer_kv_allocated_bytes` gauges (feeds later planner and Phase 14).
- Observable check: `nvidia-smi` used VRAM after startup with `--workers 1` vs `--workers 3` stays <= fraction x total (use SmolLM2-360M GGUF at `~/.crabinfer/models/smollm2-360m-q8/`, fits easily; with the old code N x 8192-clamped blocks overshoots).

### Pattern 2: Graph-capture capability (FOUND-02)
**Facts:** `CudaGraphConfig.enabled = !config.enforce_eager` (`engine_loop.rs:423`). `warmup_cuda_graphs` logs "disabled (--enforce-eager)" when not enabled (`:1252`), which would be a wrong message for model-gated disable. DeepSeek is uncapturable for two reasons, not one: `MoeLayer::forward` does `token_probs.to_vec1()` per token (`deepseek.rs:420`, D2H sync) AND `MlaLayer::sdpa_attention` builds the causal mask on host with `Tensor::from_slice` and loops per sequence (`:~330`). So dense-FFN layers of a DeepSeek model are also uncapturable; the flag should be per model, reason "MoE routing and MLA SDPA require host sync".
**Design:**
```rust
pub enum GraphCapture { Supported, Unsupported(&'static str) }
trait ModelRunner { fn graph_capture(&self) -> GraphCapture { GraphCapture::Supported } /* default: all 4 test mocks compile unchanged */ }
// engine_loop.rs start_inner
let (enabled, reason) = resolve_graph_enabled(config.enforce_eager, model.graph_capture());
// log: "CUDA graphs: disabled for this model (runs eager): <reason>" vs "... disabled (--enforce-eager)"
```
- Extract `resolve_graph_enabled` as a pure fn for a unit test. Also gate `prepare_warmup()` buffer allocation (currently allocates graph buffers even when unused).
- Expose gauges `crabinfer_cuda_graphs_enabled` (0/1) and `crabinfer_cuda_graphs_captured` so the behavior is visible over HTTP (project rule: effect visible via HTTP/metrics). Check `ModelRunner` impls: `SafetensorsLlamaModel`, `SafetensorsQwenModel`, `LlamaModel`, `SafetensorsMistralModel`, `SafetensorsPhi3Model`, `SafetensorsDeepSeekModel`, 2 BERT runners (encoder-only never reach the engine loop), mocks in `speculative.rs`/`engine_loop.rs`.
- GGUF MoE: `load_model_from_gguf` DeepSeek path (if any) must also return Unsupported; grep GGUF registry entries when implementing.
- Dense models must still capture: verify with SmolLM2 GGUF on the 3060, expect the existing log line `CUDA graph warmup complete: N/M graphs captured` with N>0.

### Pattern 3: Synthetic tiny-MoE fixture (FOUND-03)
**Facts:**
- The safetensors loader accepts exactly one MoE architecture: `DeepSeekV2` (arch detect `safetensors_loader.rs:245`, `model_type` contains "deepseek"). Qwen MoE is misdetected as dense Qwen; do not use it (Phase 12).
- `SafetensorsDeepSeekModel::from_safetensors` requires MLA tensors always (`kv_a_proj`, `kv_a_layernorm`, `kv_b_proj`); there is no non-MLA path. `q_lora_rank` may be omitted (direct `q_proj`).
- `DeepSeekConfig` has no `moe_intermediate_size`; expert dims come from tensor shapes, so experts may differ from `intermediate_size`.
- KV cache is allocated with `head_size = qk_nope + qk_rope` for both K and V; MLA writes V with `v_head_dim`. **Choose `v_head_dim == qk_nope_head_dim + qk_rope_head_dim`** so the V cache write cannot mismatch.
- The embedding-only/other branches are skipped for this arch; `server` needs `tokenizer.json`; `model_info.is_moe` is hard-coded `false` on the safetensors path (`lib.rs:~316`), so do not assert on it (Phase 12 fixes).

**Recommended config (CPU-friendly, ~1.5 MB):** hidden 64, heads 4, nope 8, rope 8, v 16, kv_lora_rank 16, `q_lora_rank` absent, layers 3, `first_k_dense_replace` 1 (layer 0 dense, layers 1-2 MoE), `n_routed_experts` 8, `num_experts_per_tok` 2, `n_shared_experts` 1, intermediate 128, vocab 64, `max_position_embeddings` 256, `architectures: ["DeepseekV2ForCausalLM"]`, `model_type: "deepseek_v2"`.

**Tensor names/shapes to write** (all F32, `[out, in]` layout):
- `model.embed_tokens.weight [64,64]`, `model.norm.weight [64]`, `lm_head.weight [64,64]`
- per layer `i`: `input_layernorm.weight [64]`, `post_attention_layernorm.weight [64]`, `self_attn.q_proj.weight [4*16, 64]`, `self_attn.kv_a_proj_with_mqa.weight [16+8, 64]`, `self_attn.kv_a_layernorm.weight [16]`, `self_attn.kv_b_proj.weight [4*(8+16), 16]`, `self_attn.o_proj.weight [64, 4*16]`
- dense layer 0: `mlp.{gate,up}_proj.weight [128,64]`, `mlp.down_proj.weight [64,128]`
- MoE layers: `mlp.gate.weight [8,64]`, `mlp.experts.{0..7}.{gate,up}_proj.weight [32,64]`, `.down_proj.weight [64,32]`, `mlp.shared_experts.{gate,up,down}_proj.weight` (same dims as dense with 32)
**Writing:** `candle_core::safetensors::save(&HashMap<String,Tensor>, dir.join("model.safetensors"))`. Weights from a seeded xorshift (scale ~0.05; norm weights 1.0). Norm weights are loaded FP32-always; everything else follows `serving_dtype` (F32 on CPU).
**Tokenizer:** hand-write `tokenizer.json` (WordLevel model, 64 entries incl. `<|endoftext|>` and `[UNK]`, `Whitespace` pre-tokenizer, `unk_token`). EOS auto-detect looks for `<|endoftext|>` etc., else defaults to id 2 (`lib.rs:~340`).
**API:** `pub fn write_tiny_moe(dir: &Path) -> Result<TinyMoeSpec>` returning the dims, so tests compute expected block sizes. Put the module in core under `cfg(any(test, feature="test-fixtures"))`.
**CI e2e:** `crabinfer-server/tests/tiny_moe_e2e.rs`: write fixture to `tempfile::tempdir()`, build `ServerConfig { cpu: true, serving: true, model_path: dir, .. }`, create `AppState` through a new `build_state(config)` (refactor of `run_server`, which currently interleaves state build and `TcpListener::bind`), call `routes::create_router(state)` with `tower::ServiceExt::oneshot` for `POST /v1/chat/completions` (temperature 0, max_tokens 4) and `GET /metrics`. Existing CI (`.github/workflows/ci.yml`) runs `cargo test --workspace --features cpu-only,providers` on ubuntu-latest, so this runs with no downloads.
**Unverified risk (do in Wave 0):** that the CPU `KernelBackend` supports `fused_rope`/`reshape_and_cache` for the MLA path with these tiny dims. DeepSeek currently has only config-parse tests (no forward test), so the first forward on CPU may expose bugs; budget a task to fix them (that is exactly what the fixture is for).

### Pattern 4: Interleaved A/B bench (FOUND-04)
- New `scripts/ab_bench.py` (stdlib; reuse the request code style of `scripts/benchmark.py`).
- Arms defined as two server command lines (`--arm-a "crabinfer-server ... --flag"`, `--arm-b "..."`), run order ABBA...; a third "A-vs-A" noise arm option, as Strata does (research PITFALLS #25: count-based assertions in tests, wall-clock only in benchmarks).
- Each round: start server, wait on `/health`, 1 warmup request (discard), N timed requests, read `/metrics`, stop server (SIGTERM, wait for exit), then sample baseline. Report tok/s median + spread per arm and a delta that says "within noise" when delta < A-vs-A spread.
- Baseline assertions: before the first round record `nvidia-smi memory.used` (MiB) and process-wide pinned gauge; after each server exit assert `memory.used` within tolerance (default 64 MiB, flag) of baseline, else exit nonzero. For pinned RAM: scrape `crabinfer_pinned_host_bytes` just before shutdown (must be >=0) and assert system `MemAvailable` returns to within tolerance after exit. **Pinned memory is invisible in `VmLck`/`VmPin`/`Unevictable`** (probe: 1 GiB `cudaHostAlloc` showed 0 kB in all three; only `VmRSS` moved). So Phase 11 should add a tiny process-wide `PinnedAccountant` (AtomicU64) that `SwapBuffer::try_allocate_pinned` (`swap.rs:96`) registers with, exposed as `crabinfer_pinned_host_bytes`; Phase 14/16 reuse it. Without it the pinned half of FOUND-04 is untestable.
- Script exit code is the CI-like contract; add `--self-test` mode using a stub HTTP server so the script's logic (interleaving order, tolerance failure) is tested without a GPU.

### Pattern 5: Claude Code prompt normalization (PNORM-01)
**Facts (source):**
- `MessagesRequest.system: Option<String>` (`types/anthropic.rs:23`). Anthropic API (and Claude Code) send `system` as `[{"type":"text","text":"...","cache_control":{...}}, ...]`. Today that is a 422. Must add `#[serde(untagged)] enum SystemPrompt { Text(String), Blocks(Vec<SystemBlock>) }`.
- Both the non-streaming (`routes/anthropic.rs:26-35`) and streaming (`:192-200`) paths duplicate the system-prepend code. Extract one `build_messages(&req)` used by both, or normalization will be applied to one path only (PITFALLS #17: normalization must apply to the prompt that is actually tokenized, never only to a cache key).
- Prompt flow: messages -> `apply_chat_template(architecture, messages)` -> `engine.encode(prompt)` -> `engine.submit(tokens, params)` -> scheduler hashes token blocks. Normalizing the **text before the template** guarantees identical token ids for identical stable content.
- Message content parts: `ContentPart` accepts only `text` and `image_url` (`types/openai.rs:154`). Real Claude Code sessions contain `tool_use`/`tool_result`/`thinking` blocks, which will 422. For the "replay a session" criterion, either replay a text-only capture or add lenient flattening in the Anthropic route (recommended: flatten unknown block types to text; keep scope small, document it).
**Header format (MEDIUM, secondary sources):** Claude Code injects, as plain text in the first system block (not an HTTP header), a line like `x-anthropic-billing-header: cc_version=<ver>.<hash>; cc_entrypoint=<cli|...>; cch=<per-request value>;`. The `cch` value changes each request, breaking byte/token-prefix matching. Documented fix on the client side: `CLAUDE_CODE_ATTRIBUTION_HEADER=0` (SGLang docs and Claude's LLM-gateway docs). Server-side stripping is the fallback and is what PNORM-01 requires. Sources: docs.sglang.io Anthropic API page; code.claude.com/docs/en/llm-gateway; claudeissues.com issue 68900. **Confirm the exact line format with a real captured request before finalizing the matcher** (open question 1).
**Design:** `normalize_system(blocks) -> Vec<String>`: for each block, drop **only lines whose trimmed-start begins (case-insensitive) with `x-anthropic-billing-header:`**; drop the block if it becomes empty; do not use broad regexes on user content. Enabled by default; env/flag to disable (`CRABINFER_NORMALIZE_AGENT_HEADERS=0`). Count rewrites in a `crabinfer_prompt_normalized_total` counter so it is observable. Keep unit tests on a captured-format string plus negative cases (user text mentioning the header name mid-line is untouched).
**Prefix metrics (blocker):** `/metrics` currently has `crabinfer_prefix_cache_hit_rate` only (a rate gauge averaged across workers, `worker_pool.rs:237`). `BlockPool` already has `prefix_cache_hits`/`prefix_cache_misses` and `KVCacheManager` exposes `prefix_cache_hits()`/`misses()` (`kv_cache.rs:146-152`), but nothing publishes them; the engine thread only publishes the rate in basis points (`engine_loop.rs:1000-1002`). Add `prefix_cache_hits`/`misses` (and ideally `prefix_cache_hit_tokens`, since `find_prefix_cache_hit` already returns `num_tokens`) as `Arc<AtomicU64>` published beside the bps value, summed in `WorkerPool`, emitted as `crabinfer_prefix_cache_hits_total` / `_misses_total` / `_hit_tokens_total` counters. Check that `find_prefix_cache_hit` is not called repeatedly for the same waiting sequence (it increments counters on every call); if it is, "rising" counters may overcount, so assert on tokens or per-request deltas.
**Replay test (CI, no GPU):** tiny-MoE fixture or any CPU fixture with a few repetitive text blocks; send three `/v1/messages` requests whose `system[0]` differs only in `cch=`; assert `hit_tokens_total` increases on requests 2 and 3, and that with normalization disabled it does not. Block size is 16 by default, so system prompt must exceed one block (>=32 tokens) for a hit to register.

### Anti-Patterns to Avoid
- **Dividing the existing RAM heuristic by N** and calling FOUND-01 done: the RAM-based number is wrong on CUDA regardless of workers.
- **Hard-coding F32 bytes/element** in the budget: KV dtype is configurable (and int8 arrives in Phase 13).
- **Asserting on log text in CI** (brittle): assert on `/metrics` gauges or pure functions, check logs only in the manual 3060 verification.
- **Wall-clock assertions in tests** (PITFALLS #25): counters for tests, timing for the bench only.
- **Normalizing only the cache key or only one of the two `/v1/messages` code paths.**
- **Using `Tensor::randn` for fixtures** (non-deterministic on CPU).

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Writing fixture weights | Custom binary writer | `candle_core::safetensors::save` | Format correctness, loader parity |
| Tokenizer for the fixture | Custom tokenizer | Hand-written `tokenizer.json` loaded by `tokenizers` | Server loads it exactly the same way as real models |
| VRAM query | NVML bindings / parsing nvidia-smi in Rust | existing `query_gpu_memory_info()` (`cuMemGetInfo_v2`) | Already in repo; project chose no NVML |
| HTTP in tests | Binding sockets | `tower::ServiceExt::oneshot` on `create_router` | Faster, no port races in CI |
| Statistics in bench | Custom stats | `statistics.median/stdev` | Stdlib |
| System-block parsing | Regex over whole prompt | Line-prefix match on `x-anthropic-billing-header:` only | Avoids rewriting user content (PITFALLS #17) |

**Key insight:** every item here already has 70% of its machinery in the repo (`profile_gpu_memory`, `query_gpu_memory_info`, `BlockPool` counters, `SwapBuffer` pinned alloc, `benchmark.py`); the work is wiring and exposing, which is exactly where v1.0 repeatedly went wrong ("wired at API, orphaned in engine"). Every plan needs an HTTP-visible effect.

## Common Pitfalls

### Pitfall 1: Budget "fixed" but still unreachable
**What goes wrong:** New `MemoryBudget` is added but `load_serving_engine` still passes `Some(blocks)` from the old estimator.
**Why:** The engine path with `None` is already VRAM-aware but unused by the server.
**How to avoid:** Delete `estimate_kv_cache_blocks` for CUDA (keep for Metal/CPU), add an assertion/log of `sum(blocks_per_worker x bytes_per_block) <= kv_bytes`, verify with `nvidia-smi` at `--workers 1` and `--workers 3`.
**Warning signs:** Startup log blocks count unchanged when changing `--gpu-memory-utilization`.

### Pitfall 2: The 16-block floor / 8192 cap hides the budget
**What goes wrong:** `clamp(16, 8192)` forces blocks above the budget on small free memory (or caps at 8192 so the VRAM fraction is never reached).
**How to avoid:** Raise the cap to match `profile_gpu_memory` (65536) or remove it for CUDA; WARN if the floor exceeds the budget; unit-test the floor case.

### Pitfall 3: Capture flag set, but lazy capture still runs
**What goes wrong:** `run_step` lazily captures when `is_enabled()` (`engine_loop.rs:1199`); if only warmup is gated, MoE still attempts capture on first decode.
**How to avoid:** Gate through `CudaGraphConfig.enabled` (single source). Test: with Unsupported model, `num_captured()==0` and no capture attempt after N decode steps.

### Pitfall 4: Fixture "loads" but forward on CPU is broken
**What goes wrong:** Never exercised DeepSeek forward on CPU; MLA/rope/`reshape_and_cache` CPU paths may fail or the KV head geometry may mismatch.
**How to avoid:** Wave 0 task: fixture + a direct `forward()` unit test before building the server e2e on top. Pick `v_head_dim = nope+rope`.

### Pitfall 5: Pinned RAM assertion that can never fail
**What goes wrong:** Checking `VmLck`/`VmPin` shows 0 always (probe-verified), so the check passes vacuously.
**How to avoid:** Engine-side `crabinfer_pinned_host_bytes` gauge from a process-wide accountant, plus `MemAvailable`/RSS return-to-baseline after exit.

### Pitfall 6: Normalization correct but system array still 422
**What goes wrong:** Header stripping tested on a string, but real requests (array system) never reach it.
**How to avoid:** Test with the array form and `cache_control` fields; also test `system` as plain string.

### Pitfall 7: Counter noise
**What goes wrong:** `find_prefix_cache_hit` increments hit/miss on every lookup, including retries of the same waiting sequence, and `prefix_cache_hit_rate` is averaged across workers.
**How to avoid:** Add a hit-tokens counter; replay-test with deltas, not absolute rates.

### Pitfall 8: H100 spend burned on setup
**What goes wrong:** A rental ($3.22/hr in the v1.0 report) spent on build/debug.
**How to avoid:** Run the full validation script on the local 3060 first (graph capture, BF16 auto, Marlin, nomic-embed all work on sm_86); H100 run is then a single scripted pass with a hard time box (~1 hr) and results captured to a file.

## Code Examples

### Writing the fixture weights (candle safetensors API)
```rust
// Source: candle-core safetensors module (fork), pattern used by loader in safetensors_loader.rs
let mut w: HashMap<String, Tensor> = HashMap::new();
let mut rng = Xorshift(0x9E3779B97F4A7C15);          // deterministic, own impl
let mut t = |shape: &[usize]| Tensor::from_vec(rng.vec(shape.iter().product(), 0.05), shape, &Device::Cpu);
w.insert("model.embed_tokens.weight".into(), t(&[64, 64])?);
// ... per-layer names exactly as listed in Pattern 3
candle_core::safetensors::save(&w, dir.join("model.safetensors"))?;
std::fs::write(dir.join("config.json"), config_json)?;
std::fs::write(dir.join("tokenizer.json"), tokenizer_json)?;
```

### Capability gate
```rust
// engine_loop.rs start_inner (replaces `enabled: !config.enforce_eager`)
fn resolve_graph_enabled(enforce_eager: bool, cap: GraphCapture) -> (bool, Option<String>) {
    match (enforce_eager, cap) {
        (true, _) => (false, Some("--enforce-eager".into())),
        (false, GraphCapture::Unsupported(why)) => (false, Some(format!("model runs eager: {why}"))),
        (false, GraphCapture::Supported) => (true, None),
    }
}
```

### Normalization
```rust
// prompt_normalize.rs
const BILLING: &str = "x-anthropic-billing-header:";
pub fn strip_billing_header(text: &str) -> (String, bool) {
    let mut changed = false;
    let kept: Vec<&str> = text.lines().filter(|l| {
        let drop = l.trim_start().to_ascii_lowercase().starts_with(BILLING);
        changed |= drop; !drop
    }).collect();
    (kept.join("\n"), changed)
}
```

### Ephemeral replay test shape
```rust
// three requests, system[0].text = format!("x-anthropic-billing-header: cc_version=2.1.0.abc; cc_entrypoint=cli; cch={};\n", i) + STABLE_SYSTEM
// assert metrics["crabinfer_prefix_cache_hit_tokens_total"] strictly increases after request 2 and 3
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Server estimates KV blocks from system RAM | Budget from measured free VRAM x fraction, shared across workers | this phase | Real VRAM bound; `--gpu-memory-utilization` honored |
| Silent graph-capture failure for MoE | Explicit capability flag + log + gauge | this phase | Phase 12/14 can rely on it |
| Client-side `CLAUDE_CODE_ATTRIBUTION_HEADER=0` workaround | Server-side line stripping (client env stays as documented hint, Phase 17 `connect`) | this phase | Works for unmodified clients |

**Deprecated/outdated:**
- `estimate_kv_cache_blocks` for CUDA devices (RAM heuristic).
- `ServerMetrics::update_guided_cache_stats` and the four `guided_cache_*` atomics in `ServerMetrics`: `/metrics` already reads guided stats directly from `engine.guided_cache_stats()` (`health.rs:~134`); nothing outside `state.rs` references the fields (grep-verified), so remove method **and** fields.

## FOUND-05 and FOUND-06 detail

**FOUND-05 file list (all under `.planning/phases/`):**
- `01-model-loading-and-quantization/01-VERIFICATION.md` is missing (create; evidence from SUMMARYs + existing tests, mirror the format of `01.1-VERIFICATION.md`, frontmatter `status`, `score`).
- `04-production-infrastructure/04-VERIFICATION.md` is stale (`status: gaps_found`, 6/10; WORK-01/02 gaps were closed by later phases 5-7). Re-verify against current code and rewrite; note that multi-worker now exists but VRAM budget is closed by FOUND-01 in this phase (order the doc update **after** FOUND-01).
- `nyquist_compliant: false` in `VALIDATION.md` for 01.2, 06, 07, 08, 09, 10 (six phases; flip frontmatter and the matching checklist box after confirming the stated tests exist and pass). Phase 04 has no VALIDATION.md.
- Dead code: `crabinfer-server/src/state.rs:165` method + fields `guided_cache_*` (lines ~126-135, 150-153).
- Also record H100 status in `01.1-VERIFICATION.md` / `01.2-VERIFICATION.md` (`human_needed`) once FOUND-06 data lands.
- Note for the doc work: the last v1.0 commit (`953c88e`) already made the CUDA suite pass on the 3060; the VERIFICATION docs can cite 3060 runtime evidence (918 core / 91 server+cli tests) for items previously "needs H100", reserving H100 for sm_90-only claims.

**FOUND-06 what to validate (from v1.0 audit + `docs/H100-CUDA-TEST-REPORT.md`):**
1. CUDA graph capture: `cargo test --no-default-features --features cuda -- cuda_kernel_tests cuda_graph_capture`; serve Qwen3-8B (BF16) and confirm log `CUDA graph warmup complete: N/M` with N>0; tok/s with vs without `--enforce-eager` (v1.0 report baseline: 50.6 tok/s sequential eager FP32, ITL ~16 ms).
2. BF16 auto-detection: `--dtype auto` on sm_90 resolves to BF16 (log + VRAM roughly half of the F32 40 GB baseline).
3. Marlin throughput: JunHowie/Qwen3-8B-GPTQ-Int4; baseline in report 0.23 tok/s (CPU dequant), expect >> that; record tok/s and `Activated Marlin ...` log.
4. nomic-embed semantic quality: `nomic-ai/nomic-embed-text-v1.5` via `/v1/embeddings`; assert cosine(similar pair) > cosine(dissimilar pair) with margin (script-checked), dimension 768.
**Scripting:** `scripts/h100-validate.sh` (extends the style of `scripts/gpu-test-setup.sh` / `gpu-test-models.sh`; both already assume Vast.ai) writes `docs/H100-VALIDATION-v1.1.md` skeleton plus raw logs to a results dir. **Plan split:** Plan A (autonomous): write the script, run every step it supports on the local 3060 (nomic-embed and graph capture and BF16 and Marlin are all sm_86-capable), commit results as "3060 pre-validation". Plan B (`checkpoint:human-action`): user rents H100, runs `scripts/h100-validate.sh`, drops the output into `docs/`; executor then fills in VERIFICATION docs. Plan B must not block other plans (put in last wave, `autonomous: false`).

## Open Questions

1. **Exact Claude Code billing line format and which blocks it can appear in**
   - Known: plain-text line starting `x-anthropic-billing-header:` with `cc_version`, `cc_entrypoint`, `cch` in the first system block (secondary sources only); `cch` varies per request.
   - Unclear: whether any other volatile content exists (e.g. date, cwd in other blocks) and the exact separators.
   - Recommendation: capture one real request via a logging proxy (or the server with `RUST_LOG` body dump) in the first plan; build the matcher + test fixtures from it. Keep the matcher prefix-based so format drift is tolerated.
2. **Does DeepSeek forward work on the CPU backend?** (never exercised; see Pitfall 4). Resolve in Wave 0 of the fixture plan; budget fix time.
3. **Scheduler lookup frequency vs hit counters** (Pitfall 7): inspect `scheduler.rs` call sites of `get_computed_blocks` during the metrics plan.
4. **Tool_use/tool_result blocks in `/v1/messages` replay**: lenient flattening in scope or text-only replay? Recommendation: include minimal flattening; confirm with the user if it grows.
5. **GGUF DeepSeek path**: confirm whether a GGUF MoE loader exists and needs the same flag (grep `ArchitectureEntry` names at implementation time).
6. **Metal/CPU budget parity**: keep the RAM heuristic there; no data on whether it also over-allocates with multiple workers on unified memory. Apply the same per-worker division regardless of device.

## Validation Architecture

Nyquist validation is enabled (`.planning/config.json` `workflow.nyquist_validation: true`).

### Test Framework
| Property | Value |
|----------|-------|
| Framework | Rust built-in `#[test]` / `#[tokio::test]` via cargo; Python stdlib `unittest`-style self-test for the bench script |
| Config file | workspace `Cargo.toml`; no separate config |
| Env prefix (this machine) | `export PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86` |
| Quick run (CPU, fast) | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers --lib <filter>` |
| Core full (CUDA) | `cargo test -p crabinfer-core --no-default-features --features cuda,providers --lib` (918 pass baseline) |
| Server/CLI full (CUDA) | `cargo test -p crabinfer-server -p crabinfer-cli --no-default-features --features cuda` (91 pass baseline) |
| CI-equivalent | `cargo test --workspace --features cpu-only,providers` |

### Phase Requirements -> Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| FOUND-01 | `MemoryBudget` splits KV across N workers, never exceeds fraction; floor warns | unit | `cargo test -p crabinfer-core --features cpu-only gpu_memory::tests::budget` | ❌ Wave 0 |
| FOUND-01 | Real VRAM stays <= fraction with `--workers 3` | manual+script (3060) | `scripts/verify_kv_budget.sh` (start SmolLM2 GGUF with workers 1 and 3, compare `nvidia-smi` used to `fraction*total`, parse `KV budget:` log) | ❌ Wave 0 |
| FOUND-02 | Pure gate: Unsupported -> disabled with reason; dense -> enabled; enforce_eager -> disabled | unit | `cargo test -p crabinfer-core --features cpu-only engine_loop::tests::graph_gate` | ❌ Wave 0 |
| FOUND-02 | DeepSeek runner reports Unsupported; Llama Supported | unit | `cargo test -p crabinfer-core --features cpu-only models::deepseek::tests::graph_capture` | ❌ Wave 0 |
| FOUND-02 | Dense model still captures on 3060; MoE logs eager | integration (CUDA) | `cargo test -p crabinfer-core --no-default-features --features cuda --lib graph` + manual SmolLM2 serve, `/metrics` `crabinfer_cuda_graphs_captured > 0` | partial (graph tests exist) |
| FOUND-03 | Fixture writes valid dir; loader returns a runner; `forward()` yields finite `[T, vocab]` logits | unit | `cargo test -p crabinfer-core --features cpu-only,test-fixtures tiny_moe` | ❌ Wave 0 |
| FOUND-03 | Server generates through `/v1/chat/completions` with fixture, no network | integration | `cargo test -p crabinfer-server --features cpu-only --test tiny_moe_e2e` | ❌ Wave 0 |
| FOUND-04 | Bench interleaving order + baseline-failure exit code | script self-test | `python3 scripts/ab_bench.py --self-test` | ❌ Wave 0 |
| FOUND-04 | Real run reports tok/s and passes baseline | manual (3060) | `python3 scripts/ab_bench.py --arm-a "..." --arm-b "..." --rounds 3` | ❌ |
| FOUND-05 | Dead code removed, builds clean | build | `cargo build --workspace --features cpu-only,providers && ! grep -rn update_guided_cache_stats crabinfer-server/src` | n/a |
| FOUND-05 | VERIFICATION/VALIDATION docs exist and flags flipped | grep check | `test -f .planning/phases/01-model-loading-and-quantization/01-VERIFICATION.md && ! grep -l "nyquist_compliant: false" .planning/phases/*/*VALIDATION.md` | ❌ |
| FOUND-06 | Script lints; 3060 pre-run produces results file; H100 run documented | script + human checkpoint | `bash -n scripts/h100-validate.sh`; `scripts/h100-validate.sh --local`; H100: human | ❌ |
| PNORM-01 | `strip_billing_header` unit cases (positive, negative, array/string system) | unit | `cargo test -p crabinfer-server --features cpu-only prompt_normalize` | ❌ Wave 0 |
| PNORM-01 | Array-form `system` deserializes | unit | `cargo test -p crabinfer-server --features cpu-only anthropic::tests` | partial (cache_salt tests exist) |
| PNORM-01 | Replay: 3 requests differing only in `cch` -> hit-tokens counter rises; disabled -> flat | integration | `cargo test -p crabinfer-server --features cpu-only --test anthropic_prefix` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** the CPU quick-run filter for the touched module (< 30 s each; keep CUDA builds out of the inner loop, they are slow).
- **Per wave merge:** CI-equivalent workspace test plus the CUDA core and server suites listed above (confirm counts stay >= 918 / 91 plus new tests).
- **Phase gate:** all of the above green, plus 3060 manual checks (FOUND-01 VRAM, FOUND-02 dense capture, FOUND-04 real A/B run) recorded in the phase SUMMARY, before `/gsd:verify-work`.

### Wave 0 Gaps
- [ ] `crabinfer-core/src/serving/testing/tiny_moe.rs` + `test-fixtures` feature in `crabinfer-core/Cargo.toml` (FOUND-03)
- [ ] `build_state()` split out of `run_server` and `crabinfer-server/tests/` directory with `tower`/`tempfile` dev-deps (FOUND-03, PNORM-01)
- [ ] `MemoryBudget` pure-function tests in `gpu_memory.rs` (FOUND-01)
- [ ] `scripts/ab_bench.py --self-test` stub-server harness (FOUND-04)
- [ ] Real Claude Code request capture saved as test fixture JSON (PNORM-01)
- [ ] First CPU `forward()` run of DeepSeek tiny model (de-risks everything built on the fixture)

## Sources

### Primary (HIGH confidence)
- Local source, branch `v1.1-impl`: `crabinfer-server/src/lib.rs` (load_serving_engine, estimate_kv_cache_blocks), `crabinfer-core/src/serving/{gpu_memory,engine_loop,worker_pool,cuda_graphs,block_pool,kv_cache,swap}.rs`, `serving/models/deepseek.rs`, `serving/safetensors_loader.rs`, `crabinfer-server/src/{state,types/anthropic,types/openai,routes/anthropic,routes/health}.rs`, `.github/workflows/ci.yml`
- `.planning/` REQUIREMENTS, ROADMAP, STATE, PROJECT, research/{SUMMARY,ARCHITECTURE,PITFALLS}.md, milestones/v1.0-MILESTONE-AUDIT.md, phase 01.1/04 VERIFICATION docs, VALIDATION frontmatter greps
- `docs/H100-CUDA-TEST-REPORT.md` (v1.0 baseline numbers, Vast.ai $3.22/hr)
- Direct probe on this machine (2026-12-19): 1 GiB `cudaHostAlloc` produced no change in `VmLck`, `VmPin`, `/proc/meminfo` `Unevictable`/`Mlocked`; only `VmRSS` changed

### Secondary (MEDIUM confidence)
- https://docs.sglang.io/docs/basic_usage/anthropic_api.md and https://code.claude.com/docs/en/llm-gateway.md : `CLAUDE_CODE_ATTRIBUTION_HEADER=0` for prefix-cache reuse with non-Anthropic gateways
- https://claudeissues.com/issue/68900-billing-header-nonce-cch-in-system-prompt-breaks-prompt-caching-on-third-party-p : `cch` nonce breaks caching, stripping gave ~99.7% hit rate for one user
- https://minzique.github.io/claude-code-re/research/ : header injected as text into the first system block, not an HTTP header

### Tertiary (LOW confidence)
- Exact line format/other volatile fields (needs a real capture); the llama.cpp-specific claims came from a single article and are not relied upon here

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH, no new deps, all APIs already used in repo
- Architecture: HIGH for FOUND-01/02/05 and PNORM-01 code locations (read directly); MEDIUM for fixture (CPU forward of MLA untested); MEDIUM for bench design
- Pitfalls: HIGH for budget/metrics/pinned (verified in source or by probe); MEDIUM for header format

**Research date:** 2026-12-19
**Valid until:** 2026-01-18 for code facts (repo moves; re-grep line numbers); Claude Code header format may change with client releases, recheck at implementation time
