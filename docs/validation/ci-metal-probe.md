# CI Metal probe and CUDA compile check (phase 18-03)

Date: 2026-12-23
Branch: v1.2-impl (PR #2, draft)

## Hosted macOS runner
- Run: https://github.com/lspecian/crabinfer/actions/runs/51223056679 (macOS job succeeded)
- Label: `macos-26`, image `macos-26-arm64` version 20261215.0569.1
- Probe line from the hosted run:
  `METAL_PROBE usable=true device="Device { raw: <AppleParavirtDevice ...>" compute_ok=true max_abs_diff=0.0000000037252903`
- Local M4 Max probe line:
  `METAL_PROBE usable=true device="Device { raw: <AGXG16CDevice ...>" compute_ok=true max_abs_diff=0.0000000037252903`
- Local-only Metal tests (ignored, `metal_` prefix): 2 (`metal_matmul_softmax_matches_cpu_512`, plus the paged-attention check in `tests/metal_paged_attention.rs`). The CI count step reports the current number.
  CI prints the count and fails if it reaches 0. The advisory step runs them on the runner with `continue-on-error`.

## CUDA compile check
- Job `cuda-check`, container `nvidia/cuda:12.6.3-devel-ubuntu24.04`, `CUDA_COMPUTE_CAP=80`.
- `cargo check` for crabinfer-core (cuda,providers) and crabinfer-server (cuda) passed in 4m35s total job time.
- flash-attn is not checked in CI (30+ min of nvcc); run it manually when touching flash-attn code.

## Policy
Hosted Metal is not a required gate. `metal_` tests are local-only via `scripts/metal-local.sh`.
CUDA runtime validation stays owner-gated; CI only proves the CUDA code compiles.
