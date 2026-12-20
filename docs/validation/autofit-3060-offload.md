# Auto-fit on the RTX 3060: Qwen3-30B-A3B expert-offload row (17-07, OPS-06)

This is the 30B offload row of the 17-07 auto-fit check, run in the quiet-GPU window on 2026-12-20.
The dense rows (Qwen2.5-0.5B and 1.5B) are in `autofit-3060.md` (`AUTOFIT: PASS`). The script,
the tolerance and the measurement are unchanged: predicted is
`crabinfer_autofit_predicted_vram_bytes`, and measured is the server PID's compute-apps VRAM
after one 32-token chat.

- **Binary:** release CUDA build of 048ef6f (`target/release/crabinfer-server`, `crabinfer`).
  The evidence commit cfc0f71 differs from 048ef6f only in docs; `tree_clean` is true.
- **Preflight:** `scripts/offload_headline.sh preflight --lock-held` passed right before the
  server start, under the GPU lock. GPU at 18 MiB before and after.
- **Command:**

  ```
  flock /tmp/crabinfer-gpu.lock bash -c 'scripts/offload_headline.sh preflight --lock-held && \
    bash scripts/verify_autofit.sh --bin target/release/crabinfer-server --cli target/release/crabinfer \
      --model Qwen/Qwen3-30B-A3B-GPTQ-Int4 \
      --doc docs/validation/autofit-3060-offload.md --evidence-out docs/validation/autofit-3060-offload.evidence.json'
  ```

**Result: FAIL.** Predicted 5722 MiB, measured 4398 MiB, so the prediction is 1324 MiB over. The
tolerance is 660 MiB. The tolerance was not changed. The chat returned 200, there was no OOM, and
the chosen row was the planner's recommendation.

## Chosen row

`crabinfer plan` and the server agree: weights native, **KV k8v4**, ctx 16384, expert offload
(n_cpu_moe 0, 68 cache slots), VRAM need 5.6 GiB, RAM 15.2 GiB. `--max-model-len 16384
--kv-cache-dtype k8v4 --expert-offload --n-cpu-moe 0`, gpu_memory_utilization 0.95.

- No int8 or float KV row fits 16384 with offload. bf16 fits 8192 (37 slots).
- The planner ranks a larger context ahead of the KV type (17-02 `choose()`), so it picks k8v4 at
  16K over bf16 at 8K.
- k8v4 is the experimental KV mode (owner decision, KVQ-04 partial). The server logs its
  experimental warning, but auto-fit selects it without the user asking for it. This is a policy
  question for the owner and is not changed here.

## Why the prediction is high (diagnosed from a second start with the log kept)

The offload row's `vram_need` (planner/offload.rs) is
`ctx overhead + non_expert_bytes + KV + activations + floor + cache`. The table compares it with
what the server did:

| term | planner (MiB) | server, after one chat (MiB) | note |
|---|---|---|---|
| CUDA context overhead | 192 | ~190 | constant from 17-07 |
| non-expert weights | 1662 | ~1262 resident | The planner uses the file bytes, which include `embed_tokens` (593.5 MiB). The offload loader keeps that on the host (`embed_tokens F16 on host`). The server's weights gauge is 1694 MiB before `raw GPTQ qweight released 432.0 MiB`. |
| KV | 2544 | 2544 | 4096 blocks x 651,264 B (k8v4), the same in both |
| activations | 896 | reserved, not allocated | `offload prefill activation estimate 896.0 MiB ... reserving the estimate`. A short chat does not touch it. |
| floor | 256 | kept free | `floor 256.0 MiB` |
| expert cache | 172 (68 slots) | 446 (176 slots) | The server sizes the cache from the real free VRAM, which is larger because the non-expert weights are smaller than planned. |
| **total** | **5722** | **4398 measured** | the server reported 1374 MiB of free VRAM at the first request |

Two modelling differences account for the gap (+400 + 1152 - 274 ≈ 1278 of the 1324 MiB):

1. **Non-expert weights:** the planner charges the whole non-expert file size to VRAM. The
   loader's VRAM diet (`VramDiet`: embed_tokens on the host, raw GPTQ qweight released after the
   Marlin repack) puts about 400 MiB less on the GPU.
2. **Reserved terms:** the activation reserve (896 MiB) and the VRAM floor (256 MiB) are
   counted as need, but the server deliberately leaves them unallocated. The process VRAM
   after a short chat therefore never includes them.

The prediction errs on the safe side: the real process VRAM is lower, and the row still fits.
But it does not meet the OPS-06 accuracy criterion for offload rows. Fixing it means teaching
the planner the loader's VRAM diet and deciding whether offload `vram_need` means resident VRAM
or the peak budget. That is a planner design change, so it is reported here and not patched in
this run.

<!-- verdict:begin -->

- commit: `cfc0f7138f64fe020c721e989a849940398fe22e` (tree_clean: true)
- tolerance: max(15% of measured, 300 MiB)

| model | auto-fit row (server) | predicted MiB | measured MiB | diff MiB | tolerance MiB | result |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-GPTQ-Int4` | weights native, KV k8v4, ctx 16384, expert offload | 5722 | 4398 | +1324 | 660 | FAIL (|predicted - measured| 1324 MiB > tolerance 660 MiB) |

AUTOFIT: FAIL (Qwen/Qwen3-30B-A3B-GPTQ-Int4: |predicted - measured| 1324 MiB > tolerance 660 MiB)

<!-- verdict:end -->
