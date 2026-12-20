# Auto-fit on the RTX 3060: Qwen3-30B-A3B expert-offload row (17-07, OPS-06)

**Current result: PASS** (re-run on 2026-12-20 at 4cb3bfc, after the planner fix the owner
asked for). The first run (cfc0f71, earlier on 2026-12-20) failed. Its write-up and verdict are
kept unchanged under "History" below. The tolerance is the same in both runs:
max(15% of measured, 300 MiB).

## Re-run 2026-12-20 after the planner fix (4cb3bfc)

The owner made two decisions on 2026-12-20:

1. Fix the offload-row prediction now.
2. Auto-fit never picks k8v4, or any other experimental KV mode, on its own.

Commits: d83e6b3 (both fixes) and 4cb3bfc (a correction, explained below). Binary: release
CUDA build of 4cb3bfc (`target/release/crabinfer-server`, `crabinfer`, `--no-default-features
--features cuda`). The evidence commit is 4cb3bfc with `tree_clean` true.

### What the offload row's VRAM figure means now

`vram_need` of an offload row is the **resident process VRAM once serving**. That is the
quantity the check measures: the server PID's compute-apps VRAM after one 32-token chat. So
predicted and measured are the same kind of number. The terms are:

| term | source | 30B, bf16, ctx 8192 |
|---|---|---|
| CUDA context overhead | `CUDA_CTX_OVERHEAD_BYTES` (17-07 dense measurement) | 192 MiB |
| non-expert weights | `budget::offload_resident_non_expert`: stored non-expert bytes, minus `embed_tokens` (host RAM, `VramDiet`), plus the raw GPTQ qweights (see below), plus `OFFLOAD_WEIGHTS_OVERHEAD_BYTES` (128 MiB) | 1662.2 - 593.5 + 432.0 + 128 = 1628.7 MiB |
| prefill ring | `budget::offload_ring_bytes` (`ring::ring_parts`, the same layout the ring allocator uses) | 81.0 MiB (32 slots) |
| KV | `offload_kv_blocks` x `KvCacheSpec::bytes_per_block` | 3072 MiB (2048 x 1572864) |
| expert cache | `budget::plan_offload_cache` on the predicted free VRAM: the same call the server's `size_expert_cache` makes | 18 slots, 45.6 MiB |
| **vram_need** | | **5019 MiB** |
| kept free (`vram_reserved`) | `budget::offload_kept_free`: activations (`budget::offload_activations`, also called by the server) + floor + margin. These are headroom, not allocations. | 448 + 256 + 64 = 768 MiB |

The activation reserve and the floor are no longer counted as need. They are a separate row
field, and the row fits only if both still fit next to the need. Auto-fit's
`gpu_memory_utilization` adds them back.

**Raw GPTQ weights.** The loader frees them after the Marlin repack. But the bytes go back to the
CUDA memory pool, not to the device: the loader logs `Marlin VRAM delta Some(0)` and the
server's weights gauge stays at 1.654 GiB. The budget table shows 1613.0 MiB of non-expert
weights (ring excluded) on both starts, against 1500.6 MiB stored (1662.2 - 593.5 + 432.0). The
112.4 MiB difference comes from the F32 router and RoPE tables, the Marlin scales and allocator
rounding. That difference, rounded up to 16 MiB, is `OFFLOAD_WEIGHTS_OVERHEAD_BYTES`.

Later allocations (the KV pool and the cache) reuse an unpredictable part of the pooled raw
bytes: 204 MiB on this start and about 480 MiB on the 17-07 k8v4 start. The figure is therefore
an **upper bound**. Process VRAM can be lower, but it was never higher on either start.

### Auto-fit choice (KV policy)

`planner::choose` now takes only validated KV modes: float (fp16/bf16) and int8. If none fits
at a context, the planner picks a shorter context. An explicit `--kv k8v4` is still honoured.
Auto-fit fills only fields the user did not set, and `choose_for` admits experimental rows only
when the request names experimental modes alone. `crabinfer plan` still lists k8v4 rows. They
are marked `k8v4*`, explained in a table footer and flagged `kv_experimental` in JSON, and they
are never recommended.

On this machine (5788 MiB free), the int8 and bf16 offload rows do not fit at 16384, because
they cannot keep the 1216 MiB of headroom. The recommendation is therefore **bf16 KV, ctx 8192,
expert offload (n_cpu_moe 0)**, with 18 cache slots predicted. Auto-fit sets
`--max-model-len 8192 --kv-cache-dtype auto --expert-offload --n-cpu-moe 0`,
`max_num_seqs` 4 and gpu_memory_utilization 0.95. The 17-07 run chose k8v4 at 16384. The planner
now lists that row as experimental and predicts 49 slots for it (the server fit 176).

### Result

| row | predicted MiB | measured MiB | diff | tolerance | verdict |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-GPTQ-Int4, bf16, ctx 8192, offload (4cb3bfc) | 5019 | 4878 | +141 | 732 | **PASS** |
| Qwen2.5-0.5B-Instruct, KV auto, ctx 32768 (dense, no regression) | 1894 | 1864 | +30 | 300 | PASS |
| Qwen2.5-1.5B-Instruct, KV auto, ctx 32768 (dense, no regression) | 4477 | 4424 | +53 | 664 | PASS |

Every chat returned 200 and there was no OOM. The dense predictions and measurements are
identical to `autofit-3060.md` (4e93c95). The dense planner path is unchanged; only the KV
filter is new, and fp16/bf16 is chosen there anyway. The dense verdict is in
`autofit-3060-offload.evidence.json` under `rerun_dense_rows` and is not written into
`autofit-3060.md`.

Server vs planner on the 30B start: the planner predicted 18 cache slots and the server fit 49
(124.0 MiB), with 894.1 MiB free after the fill. The server measures free VRAM after the pool
has reused part of the raw GPTQ bytes, so the server's slot count is never below the
planner's. Both recorded starts are pinned in `planner::tests::offload_row_pins_server_budget_30b`:

- every logged term matches (KV blocks, activations 896/448 MiB, ring 81 MiB, floor, 1613 MiB of
  weights within 16 MiB);
- `plan_offload_cache` returns the server's 176 and 49 slots from the server's own free VRAM;
- the planner's slots are at most the server's;
- the need is at or above the measurement and within tolerance.

**Intermediate run at d83e6b3** (same day, same command; superseded). That commit modelled the
raw GPTQ bytes as returned to the device and charged a 240 MiB startup constant fitted to the
17-07 start instead. VRAM passed (predicted 5018, measured 4878, +140 MiB), but the planner
promised 144 cache slots where the server fit 49. The constant matched only the start it was
fitted to. 4cb3bfc replaces it with the pool mechanism above.

### Commands

```
# 30B (quiet-machine preflight under the GPU lock, then the check):
HEADLINE_OUT=<scratch> flock /tmp/crabinfer-gpu.lock bash -c 'scripts/offload_headline.sh preflight --lock-held && \
  bash scripts/verify_autofit.sh --bin target/release/crabinfer-server --cli target/release/crabinfer \
    --model Qwen/Qwen3-30B-A3B-GPTQ-Int4 --doc docs/validation/autofit-3060-offload.md \
    --evidence-out docs/validation/autofit-3060-offload.evidence.json'
# dense rows:
flock /tmp/crabinfer-gpu.lock bash scripts/verify_autofit.sh --bin target/release/crabinfer-server \
  --cli target/release/crabinfer --model Qwen/Qwen2.5-0.5B-Instruct --model Qwen/Qwen2.5-1.5B-Instruct \
  --doc <scratch> --evidence-out <scratch>
```

The preflight passed: no compiler running, no other GPU process, MemAvailable 28 GiB, no swap
traffic. A second 30B start with the log kept gave the server-side numbers above, with the same
measured 4878 MiB. After each run the GPU was back at 18 MiB and MemAvailable at baseline, so no
pinned memory was left.

## History: 17-07 run on cfc0f71 (FAIL)

This is the first run's write-up as it was. Its numbers are those of the old planner.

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

### Chosen row (17-07 run)

`crabinfer plan` and the server agree: weights native, **KV k8v4**, ctx 16384, expert offload
(n_cpu_moe 0, 68 cache slots), VRAM need 5.6 GiB, RAM 15.2 GiB. `--max-model-len 16384
--kv-cache-dtype k8v4 --expert-offload --n-cpu-moe 0`, gpu_memory_utilization 0.95.

- No int8 or float KV row fits 16384 with offload. bf16 fits 8192 (37 slots).
- The planner ranks a larger context ahead of the KV type (17-02 `choose()`), so it picks k8v4 at
  16K over bf16 at 8K.
- k8v4 is the experimental KV mode (owner decision, KVQ-04 partial). The server logs its
  experimental warning, but auto-fit selects it without the user asking for it. This is a policy
  question for the owner and is not changed here.

### Why the prediction was high (diagnosed from a second start with the log kept)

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

Verdict of that run (the verdict block below now holds the re-run):

- commit: `cfc0f7138f64fe020c721e989a849940398fe22e` (tree_clean: true)
- tolerance: max(15% of measured, 300 MiB)

| model | auto-fit row (server) | predicted MiB | measured MiB | diff MiB | tolerance MiB | result |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-GPTQ-Int4` | weights native, KV k8v4, ctx 16384, expert offload | 5722 | 4398 | +1324 | 660 | FAIL (|predicted - measured| 1324 MiB > tolerance 660 MiB) |

AUTOFIT: FAIL (Qwen/Qwen3-30B-A3B-GPTQ-Int4: |predicted - measured| 1324 MiB > tolerance 660 MiB)

<!-- verdict:begin -->

- commit: `4cb3bfcce9e753e5630ff132a89ca37c39f7225e` (tree_clean: true)
- tolerance: max(15% of measured, 300 MiB)

| model | auto-fit row (server) | predicted MiB | measured MiB | diff MiB | tolerance MiB | result |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-GPTQ-Int4` | weights native, KV auto, ctx 8192, expert offload | 5019 | 4878 | +141 | 732 | PASS |

AUTOFIT: PASS

<!-- verdict:end -->
