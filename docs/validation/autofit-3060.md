# Auto-fit on the RTX 3060 (17-07)

`crabinfer-server --serving --auto-fit` runs the planner (`crabinfer plan`, same
code) at load time and fills only the fields the user did not set. This page checks
the planner's predicted VRAM against the server process's real VRAM.

Hardware: RTX 3060 Laptop GPU 6 GB (sm_86), driver reports total 6144 MiB,
reserved 340 MiB (CUDA-visible total 5804-5806 MiB). Debug CUDA build of
`crabinfer-server` / `crabinfer` (disk was too tight for a release build; VRAM use
does not depend on the profile). Run under `flock /tmp/crabinfer-gpu.lock`, GPU idle
(18 MiB used) at start.

Command:

```
flock /tmp/crabinfer-gpu.lock bash scripts/verify_autofit.sh --bin target/debug/crabinfer-server \
  --cli target/debug/crabinfer --model Qwen/Qwen2.5-0.5B-Instruct --model Qwen/Qwen2.5-1.5B-Instruct \
  --doc docs/validation/autofit-3060.md --evidence-out docs/validation/autofit-3060.evidence.json
```

"Measured" is the server PID's `used_memory` from
`nvidia-smi --query-compute-apps` after one chat; "predicted" is
`crabinfer_autofit_predicted_vram_bytes` (the chosen row's `vram_need`).

## Chosen rows

| model | `crabinfer plan` recommended (idle GPU) | server auto-fit row | fields set |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | native weights, KV auto, ctx 32768, need 1894 MiB, headroom 3313 MiB | same | max_model_len, kv_cache_dtype, gpu_memory_utilization |
| Qwen2.5-1.5B-Instruct | native weights, KV auto, ctx 32768, need 4477 MiB, headroom 730 MiB | same | max_model_len, kv_cache_dtype, gpu_memory_utilization |

Both models top out at their native 32768 context (the planner clips the grid at
`max_position`). The default target context is min(max_position, 32768).

## Context overhead measurement (CUDA_CTX_OVERHEAD_BYTES)

Fixed `--gpu-memory-utilization`, `--max-model-len 4096`, no auto-fit. Residual =
per-process VRAM minus weights (server log "Model weights VRAM") minus the KV
blocks the server allocated (blocks x bytes_per_block):

| model | util | weights MiB | KV MiB | process idle MiB | residual idle | process after a 32-token chat | residual after chat |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.35 | 1280 | 223 | 1690 | 187 | 1736 | 233 |
| Qwen2.5-1.5B | 0.75 | 3488 | 268 | 3930 | 174 | 3976 | 220 |

17-01 measured 118 MiB for a bare context with cuBLAS/cuRAND; the rest is PTX
modules and CUDA graphs (6 batch sizes). The idle residual is the fixed
per-process overhead; per-request growth is what the activation reserve term
covers. `CUDA_CTX_OVERHEAD_BYTES` = 187 MiB rounded up to 16 MiB = **192 MiB**
(was a 300 MiB placeholder). SmolLM2-135M at util 0.12 did not start (KV budget
below the 16-block floor), so it gives no data point.

## Fix found during the check: CUDA-visible total

The first auto-fit run (before the fix) predicted 2002 MiB and measured 2184 MiB
on Qwen2.5-0.5B. The server log showed `KV budget: total=5.67GB` while the planner
used nvidia-smi's 6144 MiB. `--gpu-memory-utilization` applies to the CUDA total
(cudaMemGetInfo), which excludes the driver-reserved 340 MiB, so a fraction
computed against 6144 MiB shrank by 5.5% in the server. Near the top of the card,
that would leave KV smaller than planned. `HardwareInfo::detect` now subtracts
`nvidia-smi --query-gpu=memory.reserved` (ignored on drivers without the field).
After the fix both models land within 53 MiB.

## Not run

- Phase 14 offload headline model (Qwen3-30B-A3B-GPTQ-Int4): pending a quiet window
  (the GPU is shared; the 30B run must not happen while another executor uses it).
  The offload rows are unit-tested (planner `offload_rows_moe`) and CPU-tested
  through the server (`autofit_e2e`), but predicted-vs-measured for an offload row
  is not checked on the 3060 yet.

## Verdict

<!-- verdict:begin -->

- commit: `4e93c95a6d594252e8793035bb4a59f48e3178a8` (tree_clean: true)
- tolerance: max(15% of measured, 300 MiB)

| model | auto-fit row (server) | predicted MiB | measured MiB | diff MiB | tolerance MiB | result |
|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | weights native, KV auto, ctx 32768, offload none, VRAM 1.8 GiB, RAM - | 1894 | 1864 | +30 | 300 | PASS |
| `Qwen/Qwen2.5-1.5B-Instruct` | weights native, KV auto, ctx 32768, offload none, VRAM 4.4 GiB, RAM - | 4477 | 4424 | +53 | 664 | PASS |

AUTOFIT: PASS

<!-- verdict:end -->
