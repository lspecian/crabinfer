---
phase: 12
slug: batched-moe-arch-coverage
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-12-19
---

# Phase 12 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | cargo test (Rust); in-process HTTP via `build_state()` + tower oneshot (Phase 11); HF transformers goldens generated once with `uv run` (committed JSON, no Python in CI) |
| **Config file** | none (Cargo features `cpu-only`, `cuda`, `test-fixtures`) |
| **Quick run command** | `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib moe` |
| **Full suite command** | CPU: `cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --lib && cargo test -p crabinfer-server --no-default-features --features cpu-only`; CUDA (3060): `export PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86`, build with `--no-run` first, then `flock /tmp/crabinfer-gpu.lock cargo test -p crabinfer-core --no-default-features --features cuda,test-fixtures --lib && flock /tmp/crabinfer-gpu.lock cargo test -p crabinfer-server --no-default-features --features cuda` |
| **Estimated runtime** | quick ~60 s (incremental); full CPU ~4 min; full CUDA ~6 min; real-checkpoint gate (12-08) ~30-60 min including downloads |

---

## Sampling Rate

- **After every task commit:** Run the quick command (CPU, `moe` filter), plus that task's `<automated>` command
- **After every plan wave:** Run the full CPU suite plus the full CUDA suite under the GPU lock
- **Before `/gsd:verify-work`:** Full suites green, `scripts/moe_real_e2e.sh` exits 0, A/B JSON recorded
- **Max feedback latency:** 120 seconds for the quick loop

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 12-01-01 | 01 | 1 | MOE-01, MOE-02 | unit (router semantics, RoutePlan, host sync count) | `cargo test ... cpu-only,providers,test-fixtures --lib models::moe::tests` | ❌ W0 (moe.rs new) | ⬜ pending |
| 12-01-02 | 01 | 1 | MOE-01 | unit parity vs per-token oracle (T∈{1,2,7,64,2048}, all-to-one, empty expert, chunking, stats; one host sync per routing chunk) | `cargo test ... --lib models::moe::tests` | ❌ W0 | ⬜ pending |
| 12-01-03 | 01 | 1 | MOE-02 | unit (DeepSeek V2 HF-native never-renorm, V3 RouterConfig, MoeBlock == PerToken, clone_model independent stats) | `cargo test ... --lib -- deepseek tiny_moe models::moe` | ✅ deepseek.rs tests exist; new cases ❌ | ⬜ pending |
| 12-02-01 | 02 | 1 | MOE-02..06 (infra) | unit (fixture writers deterministic, default fixture unchanged, skew property, GPTQ fixture truly symmetric) | `cargo test ... --lib testing::` | ❌ W0 (tiny_qwen_moe.rs new) | ⬜ pending |
| 12-02-02 | 02 | 1 | MOE-02..05 (infra) | golden generation + hash sync + margins | `python3 scripts/moe_golden.py --self-test && cargo test ... --lib testing::golden && uv run ... scripts/moe_golden.py --check` | ❌ W0 (golden.rs, script, JSON) | ⬜ pending |
| 12-03-01 | 03 | 2 | MOE-01 | build (fork patch committed, only moe_wmma.cu) | `git -C ../candle log -1 --format=%H -- candle-kernels/src/moe/moe_wmma.cu` commit touches only that file + cuda build | ✅ fork file exists | ⬜ pending |
| 12-03-02 | 03 | 2 | MOE-01 | unit CUDA: FusedHalf == Grouped, kind asserted, 0 host syncs (counter + no-host-read source grep), offset-view guard, bf16 single upload (mem_get_info <= 1.1x) | `flock ... cargo test ... cuda,test-fixtures --lib moe_fused` | ❌ (moe_fused.rs stub from 12-01) | ⬜ pending |
| 12-04-01 | 04 | 2 | MOE-03 | unit (detection table, rejection of qwen3_5_moe / qwen3_next) | `cargo test ... --lib safetensors_loader::tests` | ✅ tests exist; new cases ❌ | ⬜ pending |
| 12-04-02 | 04 | 2 | MOE-03, MOE-04 | golden (CPU F32 prefill + 4 decode; CUDA margin-aware bf16 agreement); experts CPU-resident on CUDA; clone stats | `cargo test ... --lib qwen_moe` (+ CUDA under lock) | ❌ (qwen_moe.rs new) | ⬜ pending |
| 12-04-03 | 04 | 2 | MOE-03, MOE-04 | e2e HTTP (greedy == golden; unsupported arch rejected) | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test moe_arch_e2e` | ❌ W0 | ⬜ pending |
| 12-05-01 | 05 | 2 | MOE-02 | unit (yarn inv_freq/mscale, MLA-local softmax scale; attention.rs untouched) | `cargo test ... --lib -- deepseek::tests::yarn deepseek::tests::mla_softmax attention::tests` | ❌ | ⬜ pending |
| 12-05-02 | 05 | 2 | MOE-02 | golden (V2 yarn, V2 group, V3; prefill, two-chunk prefill, 4 decode; V padding; CUDA margin-aware bf16) | `cargo test ... --lib -- deepseek tiny_moe` + server `tiny_moe_e2e` + CUDA under lock | ❌ (golden JSON from 12-02) | ⬜ pending |
| 12-06-01 | 06 | 2 | MOE-06, MOE-07 | unit engine (poisoned seq errors + not registered via the single guarded-register helper, logits backstop, atomics incl. host_syncs) | `cargo test ... --lib engine_loop::tests::engine_` | ❌ | ⬜ pending |
| 12-06-02 | 06 | 2 | MOE-06, MOE-07 | e2e HTTP (nonfinite_not_cached, mixed batch, prefill distinct > k / decode == k, two_workers_isolated_stats; executor override in its own binary) | `cargo test -p crabinfer-server --no-default-features --features cpu-only --test moe_e2e && ... --test moe_e2e_env` | ❌ W0 | ⬜ pending |
| 12-07-01 | 07 | 3 | MOE-05 | unit CUDA (indexed W4A16 kernel == dequant f16/bf16; marlin numeric + offset; kernels placed after marlin_gemm_f16) | `flock ... cargo test ... cuda,test-fixtures --lib -- cuda_marlin cuda_moe_w4a16` | ❌ | ⬜ pending |
| 12-07-02 | 07 | 3 | MOE-05, MOE-03 | golden (sym Qwen3-MoE GPTQ vs dense twin CPU + CUDA; kind; host-read grep; VRAM no double; AWQ Grouped parity; activate_marlin skips executor experts; providers-gated ignored 30B-A3B key test) | `cargo test ... --lib -- qwen3_moe_gptq moe_w4a16` (+ CUDA under lock) | ❌ | ⬜ pending |
| 12-07-03 | 07 | 3 | MOE-05 | e2e HTTP (GPTQ fixture golden; indexed_w4a16 and host_syncs_total == 0 in /metrics on CUDA; skewed < unskewed on a prefill-only request) | `cargo test -p crabinfer-server ... --test moe_arch_e2e` (CPU + CUDA) | ✅ after 12-04 | ⬜ pending |
| 12-08-01 | 08 | 4 | MOE-01..04 | e2e CUDA server (default executor fused_half, host_syncs_total == 0, weights-VRAM gauge, margin-aware prefix agreement) | `flock ... cargo test -p crabinfer-server --no-default-features --features cuda --test moe_cuda_gate` | ❌ | ⬜ pending |
| 12-08-02 | 08 | 4 | MOE-01..07 | real checkpoints on 3060 (text teacher forcing, weights-only VRAM gate) + ab_bench A/B (batched vs per-token; concurrency arm or recorded limitation) | `bash scripts/moe_real_e2e.sh --dry-run && bash scripts/moe_real_e2e.sh` + ab_bench JSON | ❌ | ⬜ pending |
| 12-08-03 | 08 | 4 | MOE-02 | manual (H100 DeepSeek-V2-Lite), non-blocking | `bash -n scripts/h100-moe-validate.sh` | ❌ | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

Hard gates (from the coordinator; each maps to tests above):
- Batched MoE == per-token oracle: 12-01-02 (CPU), 12-03-02 (FusedHalf vs Grouped), 12-07-02 (IndexedW4A16 vs Grouped).
- At most one host sync per layer: `MoeStats::host_syncs` (12-01), source-level no-host-read greps of `run()` in moe_fused.rs/moe_w4a16.rs (12-03, 12-07), and `/metrics crabinfer_moe_host_syncs_total` == 0 for fused_half (12-08-01) and indexed_w4a16 (12-07-03).
- Tests assert which executor actually ran, with no silent fallback: `moe_executor_kinds()` / `MoeStats::calls()` in 12-01-02, 12-03-02, 12-04-02, 12-07-02; `/metrics crabinfer_moe_executor_calls_total{executor}` in 12-06-02, 12-07-03, 12-08-01; forced-but-unavailable executors error (12-03-02, 12-07-02).
- 3060 A/B with scripts/ab_bench.py against the per-token loop: 12-08-02.

---

## Wave 0 Requirements

Wave 0 is folded into the Wave 1 plans. Each W0 item is created by the first task that needs it.

- [ ] `crabinfer-core/src/serving/models/moe.rs`: contracts, oracle and the test module (12-01 T1/T2)
- [ ] `crabinfer-core/src/serving/models/moe_fused.rs`, `moe_w4a16.rs`: contract stubs (12-01 T1), filled by 12-03 and 12-07
- [ ] `crabinfer-core/src/serving/testing/tiny_qwen_moe.rs`: Qwen2-MoE, Qwen3-MoE, OLMoE, Qwen3-MoE GPTQ (+ dense twin) and skewed fixtures (12-02 T1). The GPTQ and skewed variants are also Phase 14 Wave 0 inputs
- [ ] `TinyMoeParams` in `testing/tiny_moe.rs`: v≠qk head, yarn, V2 group, V3 routing, poisoned trigger (12-02 T1)
- [ ] `scripts/moe_golden.py` (pinned transformers) + `testing/golden/*.json` + `testing/golden.rs` (12-02 T2)
- [ ] `crabinfer-server/tests/moe_arch_e2e.rs` (12-04 T3), `moe_e2e.rs` + `moe_e2e_env.rs` (12-06 T2), `moe_cuda_gate.rs` (12-08 T1)
- [ ] Host-sync counter (`MoeStats::host_syncs`) and executor-kind counters (12-01 T1/T2)

Preconditions that are not Wave 0 tasks but gate execution:
- 11-05 merged into v1.1-impl (`git merge-base --is-ancestor` for 7e840a8, ba3ef1c, 207506f): gates 12-01, 12-05 and 12-06
- Execution happens in worktree `/home/ubuntu/Development/crabinfer-wt-12` on branch `wt/12`; the coordinator merges into v1.1-impl
- The debugger's `RopeStyle` is committed at HEAD (`git grep -n "enum RopeStyle" HEAD`): gates 12-01, 12-04, 12-05 and 12-07

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| DeepSeek-V2-Lite-Chat real checkpoint greedy-agrees with HF (≥ 90%) | MOE-02 | 31.4 GB bf16 / 8.8 GB GPTQ do not fit the 6 GB 3060; needs the H100 box bundled with 11-07 | `bash scripts/h100-moe-validate.sh` on the H100; paste the summary line. Non-blocking: recorded as human_needed if deferred |
| OLMoE GPTQ agreement vs HF bf16 (optional reference) | MOE-04, MOE-05 | Needs a 13.8 GB reference download and ~14 GB of RAM | `OLMOE_REF=1 bash scripts/moe_real_e2e.sh`. Without it, MOE-05 evidence is the in-process GPTQ parity (12-07) plus serving and VRAM checks |
| AWQ on a real checkpoint | MOE-05 | AutoAWQ packing order unverified; only an in-process AWQ Grouped parity test exists (12-07). MOE-05 traceability: GPTQ verified end to end; AWQ verified in-process only (gap recorded) | none in Phase 12 |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references (set when 12-01/12-02 land)
- [x] No watch-mode flags
- [x] Feedback latency < 120s (quick loop)
- [ ] `nyquist_compliant: true` set in frontmatter (after Wave 1)

**Approval:** pending
