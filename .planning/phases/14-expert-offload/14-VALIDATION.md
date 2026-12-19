---
phase: 14
slug: expert-offload
status: draft
nyquist_compliant: true
wave_0_complete: true
created: 2026-12-19
---

# Phase 14: Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust `#[test]` / `#[tokio::test]` (core in-module tests + `crabinfer-server/tests/*` in-process HTTP harness via `build_state()` + tower oneshot); Python stdlib self-tests (`ab_bench.py`, `replay_cache_policy.py`); bash script with `preflight` (`offload_headline.sh`) |
| **Config file** | none (Cargo features `cpu-only`, `cuda`, `test-fixtures`) |
| **Env prefix (3060)** | `export PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86` |
| **GPU lock** | every GPU command is wrapped in `flock /tmp/crabinfer-gpu.lock <cmd>` |
| **Quick run command** | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib expert_offload` |
| **Full suite command** | CPU: `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib && cargo test -p crabinfer-server --no-default-features --features cpu-only`. CUDA: `flock <lock> cargo test -p crabinfer-core --no-default-features --features cuda,test-fixtures --lib expert_offload -- --test-threads=1 && flock <lock> cargo test -p crabinfer-server --no-default-features --features cuda --test 'expert_offload*' -- --test-threads=1` |
| **Estimated runtime** | quick < 30 s incremental; full CPU about 3-5 min; CUDA suite about 5-10 min including build; OFFL-10 headline + A/B about 90 min (quiet machine) |

---

## Sampling Rate

- **After every task commit:** the CPU quick-run filter for the touched module.
- **After every plan wave:** the full CPU suite, plus the CUDA `expert_offload` filters on the 3060 under flock. The Phase 12 `moe` filter must stay green from 14-04 on.
- **Before `/gsd:verify-work`:** full CPU + CUDA suites green; the probe doc (14-01) and the headline doc (14-09) exist with real numbers; A/B verdicts recorded.
- **Max feedback latency:** 60 seconds for quick runs.

---

## Per-Task Verification Map

| Task | Plan | Wave | Req | Behavior | Test Type | Automated Command | File Exists | Status |
|------|------|------|-----|----------|-----------|-------------------|-------------|--------|
| 14-01-T1 | 01 | 1 | OFFL-02 | Q4_0xQ8_0 AVX2 == scalar; AVX2 selected at runtime; expert_forward vs f32 ref | unit | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers --lib expert_offload::cpu_kernel` | ❌ W0 | ⬜ pending |
| 14-01-T2 | 01 | 1 | OFFL-02 | Pool pinned to physical cores; bitwise thread-invariant misses | unit | `... --lib expert_offload::cpu_pool` | ❌ W0 | ⬜ pending |
| 14-01-T3 | 01 | 1 | OFFL-02 (spike) | PCIe / WC read / CPU GB/s / join latency measured on 3060 | script (GPU) | `cargo build ... --example offload_probe && test -s docs/validation/offload-probe-3060.md` | ❌ W0 | ⬜ pending |
| 14-02-T1 | 02 | 1 | OFFL-01 | Arena layout; chunked pin; pageable fallback; accountant exact; RAM budget refuse | unit + CUDA | `... --lib -- expert_offload::arena expert_offload::budget` (+ CUDA under flock) | ❌ W0 | ⬜ pending |
| 14-02-T2 | 02 | 1 | OFFL-01 | GPTQ-sym to Q4_0 bit-exact; asym/desc_act refused; streaming loader; non-expert VRAM only | unit + CUDA | `... --lib -- expert_offload::repack expert_offload::loader` | ❌ W0 | ⬜ pending |
| 14-03-T1 | 03 | 1 | OFFL-02 | Fork `moe_gemm_gguf` Q4_0 decode/prefill parity; -1 rows zero | CUDA unit | `flock <lock> cargo test ... --features cuda --lib expert_offload::cache::gguf_kernel_tests` | ❌ W0 | ⬜ pending |
| 14-03-T2 | 03 | 1 | OFFL-03 | Slot mapping; slot GEMM parity; overwrite ordering with events; pageable sync path | unit + CUDA | `... --lib expert_offload::cache` | ❌ W0 | ⬜ pending |
| 14-04-T1 | 04 | 2 | OFFL-04 | Symmetric offload fixtures (+ high-id skew, large); placement; store stats | unit | `... --features cpu-only,providers,test-fixtures --lib -- offload_fixtures expert_offload::tests` | ❌ W0 | ⬜ pending |
| 14-04-T2 | 04 | 2 | OFFL-01, OFFL-04 | Offload branch loads experts to arena only; parity vs Phase 12 path (top-1 >= 95%, KL <= 0.01); n_cpu_moe effect; deterministic repeat | unit + CUDA | `... --lib expert_offload && ... --lib moe` | ❌ W0 | ⬜ pending |
| 14-05-T1 | 05 | 3 | OFFL-09 | Flags parse; single-worker + cap clamp with warnings; metrics text | unit | `cargo test -p crabinfer-server --no-default-features --features cpu-only --lib offload` | ❌ W0 | ⬜ pending |
| 14-05-T2 | 05 | 3 | OFFL-01, 04, 09 | HTTP: arena/pinned gauges, pin-gib 0 fallback, pinned returns to baseline, n_cpu_moe VRAM + miss delta, workers forced 1 | e2e (CPU + CUDA) | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test expert_offload_e2e` (+ cuda under flock) | ❌ W0 | ⬜ pending |
| 14-06-T1 | 06 | 4 | OFFL-02 | One sync per layer; overlap counter > 0 (CUDA); tau from probe; ring prefill parity; no prefill admission | unit + CUDA | `... --lib expert_offload` (+ cuda under flock, `--test-threads=1`) | ❌ W0 | ⬜ pending |
| 14-06-T2 | 06 | 4 | OFFL-02, OFFL-08 | Per-request attribution; histogram; counters move over HTTP; dump-routing JSONL | unit + e2e | `... --lib expert_offload::stats && cargo test -p crabinfer-server ... --test expert_offload_metrics_e2e` | ❌ W0 | ⬜ pending |
| 14-07-T1 | 07 | 5 | OFFL-03 | KV cap; size-last plan; rank assignment; shrink loop; host embed parity; budget table | unit | `... --lib -- gpu_memory expert_offload::budget host_embed` | ❌ W0 | ⬜ pending |
| 14-07-T2 | 07 | 5 | OFFL-05 | Profile observe/decay/ranking; fingerprint stable and cheap; atomic save; mismatch rejected | unit | `... --lib expert_offload::profile` | ❌ W0 | ⬜ pending |
| 14-07-T3 | 07 | 5 | OFFL-03, OFFL-05 | HTTP: free VRAM >= floor after fill, KV capped (CUDA); profile reload raises hit rate; mismatch, loaded 0 | e2e | `cargo test -p crabinfer-server ... --test expert_offload_budget_e2e` (+ cuda under flock) | ❌ W0 | ⬜ pending |
| 14-08-T1 | 08 | 6 | OFFL-06 | Swap policy: hysteresis, budget, pinned-only, dwell, BW budget | unit | `... --lib expert_offload::adapt` | ❌ W0 | ⬜ pending |
| 14-08-T2 | 08 | 6 | OFFL-06, OFFL-07 | Prefetch accounting + parity; HTTP: swaps_total > 0 and hit rate up when on, 0 when off; prefetch counters; defaults off | unit + e2e | `... --lib expert_offload::prefetch && cargo test -p crabinfer-server ... --test expert_offload_adapt_e2e` | ❌ W0 | ⬜ pending |
| 14-10-T1 | 10 | 1 | OFFL-06, OFFL-07 | Replay tool self-test (LRU/LFU/Belady on synthetic routing dump) | script self-test | `python3 scripts/replay_cache_policy.py --self-test` | ❌ W0 | ⬜ pending |
| 14-10-T2 | 10 | 1 | OFFL-06, OFFL-07 | ab_bench --prompts-file / --metrics / --pre-start-cmd self-test | script self-test | `python3 scripts/ab_bench.py --self-test` | ❌ W0 | ⬜ pending |
| 14-09-T1 | 09 | 7 | OFFL-10 | Headline script lints; preflight runs; release build; model fetched (size verified) | script | `bash -n scripts/offload_headline.sh && scripts/offload_headline.sh preflight` | ❌ W0 | ⬜ pending |
| 14-09-T2 | 09 | 7 | OFFL-10 | Quiet-machine precondition (human confirm + preflight re-run) | checkpoint | `scripts/offload_headline.sh preflight` | ❌ W0 | ⬜ pending |
| 14-09-T3 | 09 | 7 | OFFL-06, 07, 10 | Qwen3-30B-A3B serves "Paris"; tok/s + budget documented; A/B verdicts; defaults per rule | manual-scripted (GPU, quiet) | `test -s docs/validation/offload-qwen3-30b-3060.md && grep -qi verdict docs/validation/offload-qwen3-30b-3060.md` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

Sampling continuity: every task has an `<automated>` command; there are no 3 consecutive tasks without one.

---

## Wave 0 Requirements

Each gap is created inside the plan named. The tests come first in each `tdd="true"` task.
- [ ] `crabinfer-core/src/serving/expert_offload/` scaffold (`mod.rs` shared types + module stubs): 14-01/02/03 Task 1 (identical, idempotent)
- [ ] `repack::pack_gptq_sym` (symmetric GPTQ packer for fixtures; `GptqLinear::from_float` is asymmetric and cannot be used): 14-02 T2
- [ ] Fork `moe_gemm_gguf` Q4_0 parity tests (RED before the fork patch): 14-03 T1
- [ ] `testing/offload_fixtures.rs`: built on 12-02's `write_tiny_qwen_moe(dir, &QwenMoeParams)` with `qwen3_moe_gptq_params()` (12-02's GPTQ fixture is symmetric: zero 8, v1 nibble 7; 14-04 asserts this instead of re-quantizing) / `qwen3_moe_skewed_params()` / `write_dense_twin`. Variants: **Skewed** (copies `.gptq` from the GPTQ params, top_k overridden to 2, 12-02's skew relabelled e to E-1-e, so the hot set is the high ids and id-order fill misses it) and **Large** (hidden/inner 512, 4 layers, for measurable VRAM deltas): 14-04 T1
- [ ] `crabinfer-server/tests/common/offload.rs` shared HTTP helpers + `expert_offload_e2e.rs`: 14-05 T2
- [ ] `crabinfer-server/tests/expert_offload_metrics_e2e.rs`: 14-06 T2
- [ ] `crabinfer-server/tests/expert_offload_budget_e2e.rs`: 14-07 T3
- [ ] `crabinfer-server/tests/expert_offload_adapt_e2e.rs`: 14-08 T2
- [ ] `crabinfer-core/examples/offload_probe.rs` + `docs/validation/offload-probe-3060.md`: 14-01 T3
- [ ] `scripts/replay_cache_policy.py` (+ `--self-test`), `scripts/ab_bench.py --prompts-file/--metrics`, `scripts/offload_prompts.jsonl`, `--pre-start-cmd`: 14-10 (Wave 1, no deps)
- [ ] `scripts/offload_headline.sh` (`preflight`, `fetch`, `static`, `ab-adapt`, `ab-prefetch`, `--self-test`): 14-09 T1
- [ ] Test-only hooks: `store.debug_syncs()` (one sync per layer), `OffloadConfig.prefill_tau_override`, `PinOptions.fail_chunks`. Gate them behind `cfg(any(test, feature = "test-fixtures"))` where possible.

External prerequisites (not Wave 0 of this phase; they block the named plans):
- Phase 12 seam (12-01), fixtures (12-02), Qwen3-MoE (12-04) and its GPTQ path (12-07) block 14-04.
- Phase 12 MoeStats step hook (12-06) and Phase 13 int8 engine wiring (13-06) block 14-06.
- Phase 13 server KV wiring (13-03) blocks 14-05 and 14-07; 13-09 (engine_loop.rs) blocks 14-08.
- Phase 13 `KvCacheSpec::bytes_per_block` (13-02) blocks 14-07.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Hardware probe numbers | OFFL-02 (spike) | needs the real 3060 + PCIe link | 14-01 T3: run `offload_probe` under flock; numbers go in `docs/validation/offload-probe-3060.md` |
| Qwen3-30B-A3B GPTQ-Int4 on 6 GB, tok/s documented | OFFL-10 | 17 GB download, 15 GiB pinned arena, needs a quiet machine (OOM risk) | 14-09: preflight, then the user confirms "quiet", then `offload_headline.sh static`; output must contain "Paris" |
| Default-on decision for swaps / prefetch | OFFL-06, OFFL-07 | real-model throughput A/B on the 3060 | 14-09 T3: `offload_headline.sh ab-adapt` / `ab-prefetch` (ABBA, noise arm, 3 rounds, prompts file); flip a default only if the median gain exceeds the noise band |

The CPU and CUDA e2e tests cover the observable effects of OFFL-06/07 (counters move when on, stay 0 when off) automatically. Only the default decision is manual.

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 60s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
