---
phase: 11-foundations-debt-harness
plan: 06
requirements: [FOUND-05, FOUND-06]
key-files:
  created: [scripts/h100-validate.sh, docs/validation/3060-prevalidation-v1.1.md]
  modified: [crabinfer-core/src/serving/models/bert.rs, crabinfer-core/src/serving/engine_loop.rs, crabinfer-core/src/serving/safetensors_loader.rs]
metrics:
  completed: 2026-12-19
---

# Phase 11 Plan 06: v1.0 doc debt and H100 validation script Summary

VERIFICATION/VALIDATION debt closed (docs local only), `scripts/h100-validate.sh` built and run on the 3060: graph, bf16, embed PASS; marlin FAIL with real defects found.

## Commits
- 9cdb937 fix: real nomic-embed checkpoint loading (post-norm, fc11/fc12, emb_ln, RoPE sign, BF16 dtype, warn on fallback)
- 9504c7d fix: GPTQ v1 zero-point +1 and I32->U32 packed tensors
- d57698c feat: scripts/h100-validate.sh
- c03d85b docs: 3060 pre-validation report (empty commit; the report file itself is in d57698c's successor staging, see git log for docs/validation)

## Docs (not committed, .planning ignored)
- 01-VERIFICATION.md new: status human_needed, 16/17 (no direct marlin kernel numeric test; real-checkpoint Marlin broken).
- 04-VERIFICATION.md re-verified: passed 10/10 (memory_budget_e2e 2 pass; verify_kv_budget.sh W=1 2287 MiB/2378 blocks, W=3 1343 MiB/332 blocks, PASS).
- nyquist_compliant flipped true for 01.2, 06, 07, 08, 09, 10; evidence in each file. All named tests pass under `--features cuda,providers --lib` (server for 07). Missing names covered by equivalents: 01.2 test_kv_cache_auto_follows/test_forward_output_dtype -> engine_loop::test_kv_dtype_auto_follows_*, tiny_llama cuda_tests; 07 test_routing_policy_fallback -> test_routing_policy_{default_none,cli_override,env_override}.

## 3060 results (docs/validation/3060-prevalidation-v1.1.md)
| Check | Result | Numbers |
| graph | PASS | 6 captured, 47 replays, 186.6 vs eager 159.3 tok/s |
| bf16 | PASS | Serving dtype BF16, 4651 MiB |
| marlin | FAIL | 0 layers activated; see below |
| embed | PASS | dim 768, cos 0.658 vs 0.436 (margin 0.22) |

## Deviations
- [Rule 1] nomic loader did not load the real checkpoint and had inverted RoPE/BF16 bugs; fixed (9cdb937), silent hash fallback now warns.
- [Rule 1] GPTQ v1 zero offset and I32 packing fixed (9504c7d).
- bf16 local model is SmolLM2-135M (download size), not Qwen2.5-0.5B. ab_bench needs AB_RAM_TOL_MIB=4096 on this shared box.

## Residual debt (deferred-items.md)
Server never wires a Marlin backend; wiring it activates 168 layers but forward fails (F16/F32 boundary, graph capture poisons context); unquantized Qwen2.5-0.5B generates wrong text; GPTQ naive path + graphs yields 500. The H100 run (11-07) will FAIL marlin until fixed.

## Self-Check: PASSED
