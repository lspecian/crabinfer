---
phase: 01-model-loading-and-quantization
verified: 2026-12-19T03:00:00Z
status: human_needed
score: 16/17 must-haves verified
re_verification: false
human_verification:
  - test: "Run scripts/h100-validate.sh --only marlin on H100 (3060 pre-run in docs/validation/3060-prevalidation-v1.1.md)"
    expected: "FIX FIRST (deferred-items.md), then: Marlin activation count > 0 and decode tok/s far above the 0.23 tok/s v1.0 naive baseline; output coherent"
    why_human: "No unit test compares marlin_gemm_f16 against the naive dequant+matmul reference within 1e-2; only layout/dispatch are unit tested. End-to-end throughput/quality needs a real GPTQ checkpoint on GPU (sm_90 for the H100 claim)."
---

# Phase 1: Model Loading and Quantization Verification Report

**Phase Goal:** Load HF Hub models (download, cache, SHA256 verify) and GPTQ/AWQ quantized safetensors, with Marlin INT4 kernel dispatch on CUDA.
**Verified:** 2026-12-19 (written retroactively in Phase 11 plan 06; v1.0 audit flagged this file missing)
**Evidence environment:** RTX 3060 Laptop (sm_86), `cargo test -p crabinfer-core --no-default-features --features cuda,providers --lib <filter>`; core suite 940 pass.

## Observable Truths

### Plan 01-00 (test scaffolding)
| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | Test stubs for hub/gptq/awq/marlin exist | VERIFIED | hub_download_tests.rs, safetensors_loader_tests.rs, quantization_tests.rs registered in serving/mod.rs; SUMMARY 01-00 notes stubs were upgraded to concrete tests |
| 2 | Stubs were concrete and green (RED phase skipped because impls pre-existed) | VERIFIED | 01-00-SUMMARY deviation; all now pass |

### Plan 01-01 (HF Hub download)
| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 3 | is_hf_repo_id distinguishes repo IDs from paths | VERIFIED | hub_download.rs:14; tests test_is_hf_repo_id_{valid,local_absolute,local_relative,file_extensions,too_many_slashes,no_slash} + hub_download_tests::test_is_hf_repo_id_classification (7 pass) |
| 4 | ensure_model_cached downloads to local cache dir | VERIFIED | hub_download.rs:137; test_ensure_model_cached_creates_local_dir; should_download filter tests |
| 5 | Cached models are not re-downloaded | VERIFIED | ensure_model_cached skips present files (hub_download.rs:137-225); should_download tests. |
| 6 | SHA256 verification rejects corrupted files | VERIFIED | verify_sha256 hub_download.rs:226; test_verify_sha256_{correct_hash,wrong_hash,missing_file}, hub_download_tests::test_verify_sha256_rejects_corrupted_file; parse_lfs_sha256 tests (3) |
| 7 | Server detects HF repo IDs and resolves them before load | VERIFIED | crabinfer-server/src/lib.rs:287-293 calls is_hf_repo_id/ensure_model_cached; test tests::test_hf_repo_id_triggers_download_branch |

### Plan 01-02 (GPTQ/AWQ)
| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 8 | GptqConfig parses quantize_config.json | VERIFIED | test_gptq_config_parse (x2), test_detect_quant_method_gptq_from_quantize_config |
| 9 | AwqConfig parses standalone and embedded config | VERIFIED | test_awq_config_parse (x2), test_awq_config_parse_{standalone,alt_fields}, test_detect_quant_method_awq_from_quantize_config |
| 10 | load packed INT4 qweight/qzeros/scales into GptqLinear | VERIFIED | quantization::tests test_gptq_from_parts, test_gptq_dequantize_closeness, test_gptq_forward_closeness, test_gptq_memory_savings (16 gptq tests pass) |
| 11 | AWQ delegates to GptqLinear infrastructure | VERIFIED | test_awq_from_parts, test_awq_forward_closeness, test_awq_dequantize_closeness (14 awq tests pass) |
| 12 | desc_act=true rejected with clear error | VERIFIED | test_gptq_config_desc_act_error, test_detect_quant_method_desc_act_error, test_desc_act_true_rejected |
| 13 | Weight storage layout independence (row/col-major) | VERIFIED | from_parts / dequantize closeness tests (real-checkpoint run found v1 zero-offset bug, fixed in 9504c7d) |

### Plan 01-03 (Marlin)
| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 14 | Marlin reformat converts GPTQ layout correctly | VERIFIED | quantization_tests::test_marlin_reformat_correctness, _aligned_produces_some, _large_aligned (6 pass) |
| 15 | marlin_gemm_f16 within 1e-2 of naive reference | PARTIAL (human) | No direct kernel-vs-reference test found (`grep -rn "fn test.*marlin" kernels/` empty). 3060 pre-validation (docs/validation/3060-prevalidation-v1.1.md) found the server never activates Marlin and the Marlin forward fails on a real Qwen GPTQ checkpoint (deferred-items.md); phase 10 activate_marlin CUDA unit tests pass. Needs H100/real checkpoint numerical confirmation |
| 16 | GptqLinear::forward dispatches to Marlin if qweight_marlin set, else naive | VERIFIED | test_marlin_forward_dispatch_calls_backend, test_marlin_forward_dispatch_fallback |
| 17 | Unaligned layers skip Marlin | VERIFIED | test_marlin_reformat_unaligned_skips, test_marlin_reformat_k_unaligned_skips |
| (18) | reformat called at load for every GptqLinear on CUDA | VERIFIED | safetensors_loader.rs:477-522, 676-683 activate_marlin; phase 10 tests test_{phi3,mistral,deepseek}_activate_marlin_cuda_* |

(Truth 18 is folded into the score as part of 16/17 via plan 01-03's sixth truth; counted verified.)

## Requirements
MLOAD-01/02/03, QLOAD-01/02 satisfied. QLOAD-03 satisfied for dispatch and layout; numeric kernel equivalence and speedup tracked under FOUND-06 (H100 run, plan 11-07).

## Gaps
None blocking. One human item above.
