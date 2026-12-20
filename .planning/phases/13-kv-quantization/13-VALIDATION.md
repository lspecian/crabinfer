---
phase: 13
slug: kv-quantization
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-12-19
---

# Phase 13: Validation Strategy

> Per-phase validation contract. It maps every requirement (KVQ-01..04) and every ROADMAP success criterion to an automated command and a test file. Milestone rule: every runtime feature needs an e2e test through the real server or engine with an observable effect (a metric, a VRAM delta or an output change).

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust `#[test]` / `#[tokio::test]` (cargo), in-process axum `oneshot` HTTP tests in `crabinfer-server/tests/`, bash/python3 scripts on the 3060 |
| **Config file** | none (feature flags select the backend) |
| **CUDA env** | `export PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86`, always `--no-default-features --features cuda[,flash-attn],providers[,test-fixtures]` |
| **GPU lock** | every GPU command is wrapped in `flock /tmp/crabinfer-gpu.lock ...`; in-process CUDA tests also take `gpu_lock()` (tiny_llama.rs pattern) |
| **Quick run (CPU)** | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib <filter>` (filters: `kv_quant`, `k8v4`, `kv_tag`, `gather_kv`, `context_prefill`, `mixed_batch`, `int8`) |
| **Server e2e (CPU)** | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test kv_quant_e2e` |
| **Full suite (CUDA)** | `flock <lock> cargo test -p crabinfer-core --no-default-features --features cuda,providers,test-fixtures --lib && flock <lock> cargo test -p crabinfer-server -p crabinfer-cli --no-default-features --features cuda` |
| **FA2 suite** | the same with `--features cuda,flash-attn,providers,test-fixtures`. Its build is proven, or recorded as blocked, in 13-01 Task 1 |
| **Estimated runtime** | quick < 60 s incremental; CUDA full 3-10 min; first FA2 build can take tens of minutes; each quality gate run takes minutes to an hour |

---

## Sampling Rate

- **After every task commit:** the CPU quick-run filter for the touched module, plus the CUDA filter when kernels change
- **After every plan wave:** CPU full + CUDA full + `kv_quant_e2e`. From W3 on, also the `verify_kv_quant.sh` checks on the 3060
- **Before `/gsd:verify-work`:** everything green, plus `kv-quality-int8.md` and `kv-quality-k8v4.md` committed with verdicts
- **Max feedback latency:** 60 s for quick runs. Gate scripts are wave-level, not per task

---

## Requirement / Success Criterion -> Test Map

| ID | Behavior (observable effect) | Plan/Task | Type | Automated Command | Test File | Exists |
|----|------------------------------|-----------|------|-------------------|-----------|--------|
| KVQ-01 (pre) | gather_kv returns the written tokens (CPU, CUDA f32/f16/bf16, GQA, block edges) | 13-01 T1 | unit | `... cpu-only ... --lib gather_kv` and `flock <lock> ... cuda ... --lib -- gather_kv` | kernels/cpu_backend.rs, kernels/cuda_backend.rs | ❌ W0 |
| KVQ-01 (pre) | paged_attention_v1 smem race fixed (ctx 300, 8 warps, parity to CPU) | 13-01 T1 | unit (CUDA) | `flock <lock> ... cuda ... --lib -- paged_attention_v1` | kernels/cuda_backend.rs | ❌ W0 |
| (precond) | 11-05 commits 7e840a8/ba3ef1c/207506f and the "continue chunked prefill" commit are ancestors of HEAD; `gather_cached_kv` present; `enum RopeStyle` committed; kernels/models clean | 13-01, 13-02 preconditions | git/grep | `for c in 7e840a8 ba3ef1c 207506f; do git merge-base --is-ancestor $c HEAD; done && git merge-base --is-ancestor $(git log --format=%H -1 --grep "continue chunked prefill") HEAD && grep -q "pub(crate) fn gather_cached_kv" crabinfer-core/src/serving/models/attention.rs && git grep -q "pub enum RopeStyle" HEAD -- crabinfer-core/src/serving/kernels/backend.rs` | n/a | gate |
| KVQ-01 (pre) | Backend gather_kv == 11-05 gather_cached_kv (helpers kept pub(crate), unchanged) | 13-01 T2 | unit | `... cpu-only ... --lib gather_kv_matches_gather_cached_kv` | models/attention.rs / cpu_backend.rs | ❌ W0 |
| KVQ-01 (pre) | Chunked prefill logits == single shot. Mixed-batch decode == solo. Tiled == untiled SDPA for BOTH fresh (start_pos 0, q 700) and context (q 600 / ctx 900) prefill | 13-01 T2 | integration | `... cpu-only ... --lib -- context_prefill mixed_batch` (+ CUDA, + FA2 `fa2_context_prefill`) | testing/tiny_llama.rs | ❌ W0 |
| KVQ-01 / SC1 (chunked) | Server: ~8K prompt gives identical greedy text at 512 vs 8192 batched tokens | 13-01 T3 | e2e script (3060) | `flock <lock> scripts/verify_kv_quant.sh --check chunked` | scripts/verify_kv_quant.sh | ❌ W0 |
| KVQ-01 / SC1 (FA2) | `--features cuda,flash-attn` builds on the 3060. FA2 varlen used with cu_k != cu_q | 13-01 T1/T2 | build + integration | `cargo build -p crabinfer-core --no-default-features --features cuda,flash-attn,providers --lib` and `... --lib -- fa2_context_prefill` | tiny_llama.rs | ❌ W0 |
| KVQ-03 | KvCacheSpec bytes include scales. Ratio fp16/int8 >= 1.85 and fp16/k8v4 >= 2.3 at D=64. None mode == kv_block_bytes | 13-02 T1 | unit | `... cpu-only ... --lib kv_quant` | quantization.rs (kv_quant_spec_*) | ❌ W0 |
| KVQ-03 / SC2 (no alias) | Mode tag changes hashes. fp16 hashes unchanged. worker_pool hashes == scheduler hashes under int8 | 13-02 T2 | unit | `... cpu-only ... --lib -- kv_tag block:: scheduler:: worker_pool::` + grep (no prod `from_tokens_salted(`) | block.rs, scheduler.rs, worker_pool.rs | ❌ W0 |
| guard | Engine refuses fp8 (sm_89), int8 on DeepSeek MLA (capability), k8v4 on head%32!=0, non-CPU/CUDA devices. Draft KV never shared when quantized | 13-02 T3 | unit | `... cpu-only ... --lib` (engine_loop tests, speculative tests) | engine_loop.rs, speculative.rs | ❌ W0 |
| guard (e2e) | The same refusals through build_state/HTTP. --kv vs --kv-cache-dtype conflict refused | 13-03 T2 | e2e HTTP (CPU) | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test kv_quant_e2e refuses` | crabinfer-server/tests/kv_quant_e2e.rs | ❌ W0 |
| KVQ-03 | Server budget uses the spec. `--kv-cache-memory-bytes` pins the budget. Gauges `crabinfer_kv_cache_dtype{dtype}` and `crabinfer_kv_bytes_per_block` | 13-03 T1/T2 | unit + e2e HTTP | `cargo test -p crabinfer-server -p crabinfer-cli --no-default-features --features cpu-only` and `--test kv_quant_e2e budget` | config.rs, health.rs, kv_quant_e2e.rs | ❌ W0 |
| KVQ-01 | int8 CPU reference round trip error <= absmax/254. NaN/Inf gives finite output. CPU decode over int8 == float over dequant | 13-04 T1 | unit | `... cpu-only ... --lib kv_quant` | kernels/kv_quant_ref.rs | ❌ W0 |
| KVQ-01 | CUDA reshape_and_cache_int8, paged_attention_v1_int8 and gather_kv_int8 == CPU reference (f32/f16/bf16, GQA, D 16/64/128) | 13-04 T2 | unit (CUDA) | `flock <lock> ... cuda ... --lib -- cuda_int8` | kernels/cuda_backend.rs | ❌ W0 |
| KVQ-02/04 | Thresholds frozen and committed before any int8/k8v4 measurement | 13-05 T1 | git/grep | `test "$(git log --oneline -- docs/validation/kv-quality-thresholds.json \| wc -l)" -eq 1` | docs/validation/kv-quality.md, kv-quality-thresholds.json | ❌ W0 |
| KVQ-02 | Harness self-check (identical modes give KL 0, agreement 1) on CPU with the tiny fixture | 13-05 T2 | smoke | `cargo run -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --example kv_quality -- --fixture tiny-llama --device cpu --dtype f32 --ref f32 --modes f32 --n 200 --chunk 32 --decode-tail 16 --skip 16 --self-check --out <scratch>/selfcheck.json` | crabinfer-core/examples/kv_quality.rs | ❌ W0 |
| KVQ-02 | Baseline: noise floor (bf16 vs fp16 KV), fp16 needle, model validity (Qwen2 check) | 13-05 T3 | GPU script | `flock <lock> scripts/kv_quality_gate.sh --mode bf16 --out-dir /tmp/crabinfer-kvq/bf16` then gate-result.json exists with exit_code 0 (or 2 if 16K BLOCKED) | docs/validation/kv-quality-baseline.md | ❌ W0 |
| KVQ-01 | tiny_llama int8: CPU close to f32. CUDA == CPU int8. Graph replay == eager. Chunked == single shot. FA2 context prefill over int8 | 13-06 T1 | integration | `... cpu-only ... --lib int8` and `flock <lock> ... cuda ... --lib` (+ FA2 `fa2_context_prefill`) | testing/tiny_llama.rs | ❌ W0 |
| KVQ-01/03 / SC1-2 | Server `--kv int8` returns 200 + text. Gauge dtype=int8. Allocated <= budget. Blocks ratio == helper. Prefix-hit tokens rise and output is identical | 13-06 T2 | e2e HTTP (CPU) | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test kv_quant_e2e int8` | kv_quant_e2e.rs | ❌ W0 |
| SC1 / SC2 | 3060: int8 startup blocks >= 1.85x fp16 with allocated <= budget. VRAM drop >= 85% of predicted at equal blocks. Chunked int8 keeps the first 32 tokens identical | 13-06 T2 | e2e script (3060) | `flock <lock> scripts/verify_kv_quant.sh --kv int8 --check blocks` / `--check vram` / `--check chunked` | scripts/verify_kv_quant.sh | ❌ W0 |
| KVQ-01 / SC1 (FA2 e2e) | cuda,flash-attn server, SmolLM2-360M safetensors bf16, `--kv int8`: chunked check passes and `crabinfer_attention_fa2_varlen_calls_total` rises / FA2 info log present; GAP if FA2 blocked | 13-06 T2 | e2e script (3060) | `flock <lock> scripts/verify_kv_quant.sh --kv int8 --check chunked --model <st dir> --model-dtype bf16 --server-features cuda,flash-attn --expect-fa2` | scripts/verify_kv_quant.sh, routes/health.rs | ❌ W0 |
| KVQ-01 (draft) | int8 + draft model: greedy == int8 without draft, verify rows (q_len > 1) through the quant path; or clear refusal | 13-06 T1 | integration (CPU) | `... cpu-only ... --lib int8_with_draft_model` | engine/tiny_llama tests | ❌ W0 |
| guard (W7) | Float reshape_and_cache / paged_attention / gather_kv refuse a U8 cache ("quantized cache passed to float kernel") on CPU and CUDA | 13-04 T1/T2 | unit | `... cpu-only ... --lib float_kernels_reject_u8_cache` and `flock <lock> ... cuda ... --lib -- cuda_float_kernels_reject_u8_cache` | cpu_backend.rs, cuda_backend.rs | ❌ W0 |
| KVQ-03 (W5) | KV layer count comes from ModelRunner::num_kv_layers (MTP extra layer counted) | 13-02 T3 | unit | `... cpu-only ... --lib num_kv_layers` | models/mod.rs / engine_loop.rs | ❌ W0 |
| KVQ-02 / SC3 | int8 gate at 8K (16K if a valid model exists): PPL delta, top-1, KL, needle, chunked, all within frozen thresholds; BLOCKED 16K => `Verdict: PASS (8K only), SC3 partial` + gap | 13-07 T1 | GPU gate | `flock <lock> scripts/kv_quality_gate.sh --mode int8 --n 8192[,16384] ...` | docs/validation/kv-quality-int8.md | ❌ W0 |
| KVQ-04 | H32 involution. 4-bit round-trip bound. Rotated-domain decode == dequant-then-attend. Head-64 fixture | 13-08 T1 | unit | `... cpu-only ... --lib -- kv_quant k8v4 tiny_llama` | kernels/kv_quant_ref.rs, testing/tiny_llama.rs | ❌ W0 |
| KVQ-04 | CUDA k8v4 kernels == CPU reference | 13-08 T2 | unit (CUDA) | `flock <lock> ... cuda ... --lib -- cuda_k8v4` | kernels/cuda_backend.rs | ❌ W0 |
| KVQ-04 / SC4 | Server `--kv k8v4` (head-64 fixture) returns 200 + text. Gauge dtype=k8v4. Blocks ratio >= 2.3. Graph and chunked parity | 13-09 T1 | e2e HTTP + integration | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test kv_quant_e2e k8v4` and `... --lib k8v4` | kv_quant_e2e.rs, tiny_llama.rs | ❌ W0 |
| KVQ-04 / SC4 | 3060 k8v4 blocks/VRAM/chunked checks and the k8v4 gate verdict (PASS / PASS-RELAXED with warning / FAIL = gap) | 13-09 T2 | e2e script + GPU gate | `flock <lock> scripts/verify_kv_quant.sh --kv k8v4 --check blocks` / `--check vram` / `--check chunked`, verdict line == gate-result.json verdict/exit code, and `flock <lock> scripts/kv_quality_gate.sh --mode k8v4 ...` | docs/validation/kv-quality-k8v4.md | ❌ W0 |

`...` = `cargo test -p crabinfer-core --no-default-features --features` and `<lock>` = `/tmp/crabinfer-gpu.lock`.
*Status: every row is pending (W0 = the test or file is created by the plan/task named in the row).*

### Success Criteria coverage
| ROADMAP SC | Rows |
|------------|------|
| SC1: `--kv int8` serves with FA2 + chunked prefill; KV VRAM drops | KVQ-01 (pre) chunked/FA2 rows, 13-06 T1/T2 rows, verify_kv_quant `vram` |
| SC2: int8 startup blocks ~1.9x fp16; no aliasing of prefix blocks across dtypes | 13-02 T1/T2, 13-03 T2, 13-06 T2 (`blocks`, prefix-hit) |
| SC3: int8 gate passes at 8-16K | 13-05 T1/T3, 13-07 T1 |
| SC4: `--kv k8v4` serves and passes its own gate | 13-08, 13-09 |

---

## Wave 0 Requirements (gaps: nothing below exists yet)

- [ ] 11-05 landed: 7e840a8, ba3ef1c, 207506f and `fix(11-05): continue chunked prefill across steps; no sampling mid-prefill` are ancestors of HEAD (`git merge-base --is-ancestor`), `11-05-SUMMARY.md` exists. Both 13-01 and 13-02 STOP without it
- [ ] RopeStyle fix committed (`pub enum RopeStyle` at HEAD; `fused_rope(.., style)`, `PagedAttentionLayer::new(.., rope_style, device)`) and kernels/models clean in git status
- [ ] `--features cuda,flash-attn` build proven on the 3060, with its time recorded and the marker `/tmp/crabinfer-kvq/fa2_build_ok` written (13-01 T1). If it fails, the FA2 clause of KVQ-01 is a recorded blocker; FA2 verifies print BLOCKED and never count as a pass
- [ ] `scripts/verify_kv_quant.sh` with a `--check` dispatcher (13-01 T3)
- [ ] `crabinfer-server/tests/kv_quant_e2e.rs` copying the memory_budget_e2e helpers (13-03 T2)
- [ ] `kernels/kv_quant_ref.rs` CPU reference (13-04 T1)
- [ ] `docs/validation/kv-quality.md` and `kv-quality-thresholds.json`, committed before any measurement (13-05 T1)
- [ ] `crabinfer-core/examples/kv_quality.rs`, `scripts/kv_needle.py`, `scripts/kv_quality_gate.sh` (13-05 T2)
- [ ] Model downloads: SmolLM2-360M-Instruct safetensors and Qwen2.5-0.5B-Instruct, plus the validity check. Qwen2.5 is expected valid after the RopeStyle fix; a validity failure is a regression to report (13-05 T3)
- [ ] `TinyLlamaSpec` head-64 fixture for k8v4 (13-08 T1)

---

## Manual-Only Verifications

None. Every GPU check is scripted and runs autonomously under the GPU lock. The quality gates are long-running and run at wave level, not per task. Their pass/fail is computed mechanically from the frozen JSON.

---

## Validation Sign-Off

- [x] All tasks have an `<automated>` verify
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references (flip when the W0 items above are done)
- [x] No watch-mode flags
- [x] Feedback latency < 60 s for quick runs
- [ ] `nyquist_compliant: true` set in frontmatter (after execution evidence)

**Approval:** pending
