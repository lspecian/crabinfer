---
phase: 15
slug: speculative-drafting
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-12-19
revised: 2026-12-19
---

# Phase 15 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Rust `#[test]` / `#[tokio::test]` via cargo; in-process axum router harness (`build_state`, tower oneshot) from 11-01; engine-level `#[cfg(test)] step_once()` + `spec_invariants()` hooks (15-01); bash + python3 stdlib scripts |
| **Config file** | none (features: `cuda`, `providers`, `test-fixtures`) |
| **Env (rimini, mandatory)** | `env PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86` |
| **Feature rule** | always `--no-default-features --features cuda[,providers,test-fixtures]` (never `cpu-only`/default on this box); fixture tests run on `Device::Cpu` inside the CUDA build |
| **GPU lock** | wrap every cargo test/run and GPU process in `flock /tmp/crabinfer-gpu.lock` (durable path, shared with Phases 12/13) |
| **Quick run command** | `env PATH=/usr/local/cuda/bin:$PATH NVCC_CCBIN=/usr/bin/gcc-12 CUDA_COMPUTE_CAP=86 flock /tmp/crabinfer-gpu.lock cargo test -p crabinfer-core --no-default-features --features cuda,providers,test-fixtures --lib draft::` |
| **Full suite command** | same prefix + `sh -c 'cargo test -p crabinfer-core --no-default-features --features cuda,providers,test-fixtures --lib && cargo test -p crabinfer-server -p crabinfer-cli --no-default-features --features cuda'` |
| **Estimated runtime** | quick < 60 s incremental; full ~5-10 min incl. CUDA build (run at plan end only) |

---

## Sampling Rate

- **After every task commit:** quick run filtered to the touched module (`draft::`, `mtp`, `tiny_mimo`, `safetensors_loader`, or the touched `--test` file)
- **After every plan wave:** full suite (core lib + server + cli); test counts must not drop below the pre-phase baseline recorded in the 15-01 SUMMARY
- **Before `/gsd:verify-work`:**
  - full suite green
  - `scripts/verify_spec.sh` runs on the 3060 recorded with `run=<x> exit=0` lines (15-06)
  - 15-07 result recorded (pass, or blocked/shortfall)
  - 15-08 may be pending (non-blocking)
- **Max feedback latency:** 60 s for quick runs

---

## Hard Gates (must_haves that no plan may weaken)

| Gate | Proven by | Plans |
|------|-----------|-------|
| Verify is ONE target forward per step | `spec_single_target_forward_per_step` (CountingModel), `mtp_single_forward_per_step`, randomized-test forward count, `spec_single_forward_cuda` | 15-01, 15-03, 15-04, 15-06 |
| Greedy spec output == spec-off | Engine-level: `spec_model_greedy_equals_off`, `ngram_engine_greedy_equals_off`, `mtp_identity_accepts`, `equivalence_randomized` (250 cases incl. guided), `equivalence_staggered_arrivals` (chunked prefill co-scheduled with spec decode). HTTP: `draft_model_target_equals_draft`, `greedy_equivalence_http`, `guided_json_equivalence_http`. GPU: CUDA `spec_verify_graph_replay`, `verify_spec.sh` (the near-tie rule, top-2 gap < 1e-3, applies only to GPU real models) | 15-01, 15-09, 15-03, 15-04, 15-06, 15-07 |

## Requirement Status Rule

**DRAFT-03 stays Partial** in REQUIREMENTS.md until 15-07 passes (MiMo-7B GPTQ on the 3060: MTP accepted > 0 and greedy equality) or 15-08 runs on the H100 with the same result. The tiny_mimo fixture (15-02/15-03) proves the MTP math and wiring in CI, but on its own it does not complete DRAFT-03. Phase verification must report DRAFT-03 as Partial, with the 15-07/15-08 status.

---

## Per-Task Verification Map

Prefix every `cargo` command with the env + flock prefix above. `CORE` = `cargo test -p crabinfer-core --no-default-features --features cuda,providers,test-fixtures --lib`; `SRV` = `cargo test -p crabinfer-server --no-default-features --features cuda`.

| Task | Plan | Wave | Requirement | Behavior | Test Type | Automated Command | File Exists | Status |
|------|------|------|-------------|----------|-----------|-------------------|-------------|--------|
| 15-01-1 | 01 | 1 | DRAFT-01 | accept_greedy cases; expanded rows layout; RowsMeta upload; expanded == sequential logits (CPU F32); gate rules; SpecMode parse; metrics snapshot; FixedPolicy batch cap | unit | `CORE draft::` | ❌ W0 | ⬜ pending |
| 15-01-2 | 01 | 1 | DRAFT-01 | one target forward per step; greedy == off (draft==target and perturbed draft); lookahead failure -> k=0; preempt resets draft; chunked context-aware draft catch-up; truncate after reject; step_once + spec_invariants hooks; existing spec tests | engine integration | `CORE -- draft:: speculative engine_loop::tests` | ❌ W0 | ⬜ pending |
| 15-02-1 | 02 | 1 | DRAFT-03 | MiMo detected as Qwen2; MTP layer loads; trait defaults; qwen3_5 hybrid refused; forward_with_hidden == forward logits | unit | `CORE -- safetensors_loader detect_architecture mtp` | ❌ W0 | ⬜ pending |
| 15-02-2 | 02 | 1 | DRAFT-03 | tiny_mimo loads; identity MTP predicts target; MTP == hand reference (1e-4); concat order matters; pos-0 mask; extra KV layer write | unit | `CORE -- tiny_mimo mtp` | ❌ W0 | ⬜ pending |
| 15-09-1 | 09 | 2 | DRAFT-01 | --spec toml/CLI/env parse + default rule; draft KV budget from draft config (float dtype) | unit | `SRV` + `-p crabinfer-cli` | ❌ W0 | ⬜ pending |
| 15-09-2 | 09 | 2 | DRAFT-01, DRAFT-06 | HTTP: tiny_llama target==draft accepted>0, ratio>=0.9, == spec-off; vocab mismatch rejected; /metrics shape | e2e (HTTP) | `SRV --test spec_e2e` | ❌ W0 | ⬜ pending |
| 15-03-1 | 03 | 3 | DRAFT-02 | ngram history == all_tokens (lazy init, no dup prefill tokens); lazy rebuild after preempt; no-match offers 0; engine greedy == off; HTTP accepted{ngram}>0 on repetition | unit + e2e | `CORE draft::` then `SRV --test spec_e2e ngram` | ❌ W0 | ⬜ pending |
| 15-03-2 | 03 | 3 | DRAFT-03, DRAFT-06 | KV has num_layers+1; budget counts it (KvCacheSpec or clone); identity MTP >0.9 accept; single forward; pending == fresh prefill; prefix-hit pending == fresh (except H-1); catch-up when other source selected; preempt clears; depth 2; HTTP mtp_enabled 1 | engine + e2e | `CORE -- draft:: mtp` then `SRV --test spec_e2e` | ❌ W0 | ⬜ pending |
| 15-04-1 | 04 | 4 | DRAFT-04 | guided walk: all accepted / disallowed draft / masked argmax / shared stop suppression / FSM truncated at stop; guided eligible | unit | `CORE -- draft:: guided` | ❌ W0 | ⬜ pending |
| 15-04-2 | 04 | 4 | DRAFT-04 | randomized equivalence 50 seeds x k 1..5 incl. guided; staggered arrivals + chunked prefill (not ignored); noisy MTP + ngram; stop mid-accept; prefix + preempt (hit tokens > 0 with spec) | engine integration | `CORE -- draft::verify::equivalence_tests` | ❌ W0 | ⬜ pending |
| 15-04-3 | 04 | 4 | DRAFT-04 | HTTP: noisy MTP 5 prompts ==; guided JSON == and skipped{guided_unsupported}==0; ngram == | e2e (HTTP) | `SRV --test spec_equivalence_e2e` | ❌ W0 | ⬜ pending |
| 15-05-1 | 05 | 4 | DRAFT-05 | E(a,k); none when slower; switch after dwell+margin; first choice never a switch; no switch on noise; shadow; probe; per-request depth; batch cap; auto engine == off | unit | `CORE -- draft::selector draft::tests auto_mode` | ❌ W0 | ⬜ pending |
| 15-05-2 | 05 | 4 | DRAFT-05, DRAFT-06 | default auto; HTTP mid-request switch mtp -> ngram (switches{to="ngram"}>0, both offered rise in one request); auto harmless without sources; sampled -> skipped{sampling} | e2e (HTTP) | `SRV --test spec_adaptive_e2e` | ❌ W0 | ⬜ pending |
| 15-06-1 | 06 | 5 | DRAFT-01, DRAFT-04 | pad rows unit; CUDA verify graph replay (crabinfer_cuda_graph_replays_total rises), == eager off; R > max captured -> eager; single forward on CUDA; MTP eager | unit + CUDA | `CORE -- draft:: cuda_graphs spec_verify_graph spec_verify_rows_exceed_graphs spec_single_forward_cuda spec_mtp_eager_cuda` | ❌ W0 | ⬜ pending |
| 15-06-2 | 06 | 5 | DRAFT-06 | verify_spec.sh parsing self-test | script self-test | `bash -n scripts/verify_spec.sh && scripts/verify_spec.sh --self-test` | ❌ W0 | ⬜ pending |
| 15-06-3 | 06 | 5 | DRAFT-01/02/04 | 3060 real models: ngram, model (360M+135M), auto: equality / near-tie gaps, acceptance, graph replays, tok/s A/B | GPU script | `grep -cE '^run=(ngram\|model\|auto) exit=0$' docs/validation/spec-3060-v1.1.md` == 3, or a `blocked:` line | ❌ | ⬜ pending |
| 15-07-1 | 07 | 6 | DRAFT-03 | host-staged load same logits; FP16 untied lm_head; host embeddings + graph Unsupported; per-prefix GPTQ/FP; config EOS | unit | `CORE -- safetensors_loader weights_via_host embeddings_on_host per_prefix_quant lm_head_fp16` | ❌ W0 | ⬜ pending |
| 15-07-2 | 07 | 6 | DRAFT-03 | MiMo-7B GPTQ on 3060: MTP accepted>0, equality, tok/s; or blocked/shortfall record (DRAFT-03 then stays Partial) | GPU script | `test -f docs/validation/spec-mimo-3060-v1.1.md` | ❌ | ⬜ pending |
| 15-08-1 | 08 | 6 | DRAFT-03 | check_spec local run | script | `bash -n scripts/h100-validate.sh && scripts/h100-validate.sh --local --only spec` | ❌ | ⬜ pending |
| 15-08-2 | 08 | 6 | DRAFT-03 | H100 MiMo-7B-RL bf16 MTP results | manual (paid) | human checkpoint, non-blocking; `test -f docs/validation/h100-spec-v1.1.md` | ❌ | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

Gaps that must be created before (or as the first step of) the tasks that depend on them. Each is created inside the task that owns it (TDD: tests written first).

- [ ] `crabinfer-core/src/serving/draft/` module skeleton with contracts + `RowsMeta` helper (15-01 Task 1). Every later `draft::` filter depends on it.
- [ ] `CountingModel` test double, `#[cfg(test)] step_once()`, `spec_invariants()` (15-01 Task 2). Needed by every "one target forward" gate and by the equivalence tests.
- [ ] `crabinfer-server/tests/common/mod.rs` shared HTTP helpers + `spec_state` builder (15-09 Task 2). Used by spec_e2e, spec_equivalence_e2e and spec_adaptive_e2e.
- [ ] `ServerConfig.spec` + safetensors `--draft-model` (15-09 Task 1), so tests can build states with and without spec.
- [ ] `crabinfer-core/src/serving/testing/tiny_mimo.rs` with `BigramIdentity` and `AttnNoisy` variants + `rows_ctx` test helper (15-02 Task 2).
- [ ] MTP hand-reference helper in `models::mtp::tests` (15-02 Task 2).
- [ ] `ScriptedDraftSource` (`draft/scripted.rs`, cfg test/test-fixtures) (15-04 Task 2).
- [ ] `scripts/verify_spec.sh` with `--self-test` (15-06 Task 2).

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Real MiMo-7B MTP acceptance on H100 (bf16) | DRAFT-03 | paid Vast.ai rental, user-gated; bundled with 11-07 | user rents an H100 and runs `scripts/h100-validate.sh --only spec`; executor writes `docs/validation/h100-spec-v1.1.md` (15-08) |
| MiMo-7B GPTQ on 3060 | DRAFT-03 | needs a 6.2 GB download, plus preconditions owned by the debugger (Qwen2 correctness, Marlin server wiring) | automated by 15-07 when the preconditions hold; otherwise recorded as blocked, and DRAFT-03 stays Partial until 15-08 |
| GPU greedy near-tie divergences | DRAFT-04 | GEMM-M numerics are only observable on the device | `scripts/verify_spec.sh` reports the first divergence + top-2 gap; any gap >= 1e-3 fails and blocks the `--spec auto` default |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 60s (quick filters; full suites only at plan end)
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending execution
