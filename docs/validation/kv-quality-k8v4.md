# KV quality gate: k8v4 KV results (RTX 3060)

This file records the k8v4 KV quality gate (KVQ-04, ROADMAP SC4) against the thresholds that
were frozen before any k8v4 measurement existed. It records numbers only and does not change
any threshold.

k8v4 is int8 K (per (token, head) absmax scale, with the 13-06b calibrated per-channel K
smoothing) and 4-bit V after a normalized block-diagonal Hadamard rotation (H32), with one f32
scale per 32-element group (13-08).

- **Date:** 2026-12-19
- **GPU:** RTX 3060 Laptop (sm_86, 6 GB). The GPU was shared, and every GPU run held
  `/tmp/crabinfer-gpu.lock`.
- **Thresholds:** `docs/validation/kv-quality-thresholds.json` version 1, frozen in
  **b7c928b** (13-05). `git log -- docs/validation/kv-quality-thresholds.json` lists only
  b7c928b, and `git diff b7c928b HEAD` on it and on `kv-quality.md` is empty.
- **Baseline:** `docs/validation/kv-quality-baseline.md` (fp16 reference and bf16 noise floor,
  625268a). The fp16 reference PPL and the bf16 noise floor measured in this run are
  bit-identical to the baseline in every cell.
- **Gate commit:** binaries built from **5b2686a** (`/tmp/crabinfer-kvq/k8v4/bin/commit`;
  every harness JSON has `git_commit` 5b2686a). The commit adds `--modes k8v4` to the harness;
  the k8v4 kernels are from 13-08 (1850553, 0dddd56).
- **Build:** release, `--no-default-features --features cuda,flash-attn` (`bin/features`), LTO
  off, codegen-units 16. **FA2: yes.** FA2 varlen ran in every cell (1536, 1536, 1200 and 2352
  calls).
- **Corpus:** sha256 prefix 97fc76e26ea50992 (every needle JSON and `corpus.sha256`).
- **Gate command** (run 1):

  ```
  KVQ_FEATURES=cuda,flash-attn KVQ_GPU_LOCK=/tmp/crabinfer-gpu.lock \
  CARGO_TARGET_DIR=/tmp/crabinfer-kvq/fa2-target CARGO_PROFILE_RELEASE_LTO=off \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CUDAFORGE_THREADS=2 \
  CANDLE_FLASH_ATTN_BUILD_DIR=/tmp/crabinfer-kvq/fa2-build \
  scripts/kv_quality_gate.sh --mode k8v4 --out-dir /tmp/crabinfer-kvq/k8v4
  ```

The gate was evaluated twice with the same binaries:

1. **Run 1:** the full gate. It reused the fp16 needle baselines cached by 13-05.
2. **Run 2:** the needle step again, with the SmolLM2 fp16 needle baselines re-measured at
   5b2686a (see "Why run 2"). Everything else was copied from run 1.

Both runs give `Verdict: FAIL`. Run 2 is the result of record because its needle baseline
matches the server that was measured.

## Effective thresholds per cell

The k8v4 limits from the frozen formula are the same in every cell, because every 3*NF term
is far below the plain limit (largest: 3 NF_kl = 0.0066 on smollm2-gguf):

| Tier | PPL rel delta | top-1 agreement | mean KL |
|---|---|---|---|
| strict | <= 0.03 | >= 0.95 | <= 0.03 |
| relaxed (ships with a warning) | <= 0.05 | >= 0.92 | <= 0.05 |

| Cell | NF_ppl | NF_disagree | NF_kl |
|---|---|---|---|
| smollm2-gguf / 8192 | 9.5e-5 | 0.02400 | 2.19e-3 |
| smollm2-st / 8192 | 8.2e-5 | 0.01046 | 6.34e-4 |
| qwen2.5-0.5b / 8192 | 3.0e-5 | 0.00000 | 2.77e-6 |
| qwen2.5-0.5b / 16384 | 1.1e-5 | 0.00013 | 7.00e-6 |

These equal the `limit` fields in both `gate-result.json` files.

The other criteria are the same in both tiers:

- **Needle:** in every informative cell (fp16 passes >= 6/9), k8v4 must pass every case that
  fp16 passes.
- **Chunked:** the chunked (`--max-num-batched-tokens 512`) and single-shot (8192) greedy
  outputs must share an identical prefix of **>= 16 of 64** tokens. Because chunked fails in
  both tiers, a relaxed-tier pass cannot rescue a cell whose chunked check fails.

The models are the valid gate models from the baseline. No cell is BLOCKED.

## Run 1 (full gate, cached fp16 needle baselines). Verdict: FAIL

- **Artifacts:** `/tmp/crabinfer-kvq/k8v4/` (`gate-result.json`, `harness-*.json`,
  `needle-*-k8v4.json`, `chunked-*-k8v4.json`, `logs/`).
- **Log:** `/tmp/crabinfer-kvq/k8v4-gate.log`.
- **Result:** `gate-result.json` holds `"verdict": "Verdict: FAIL"`, `"exit_code": 1`.

| Model | N | ppl_ref | ppl_k8v4 | PPL rel delta (strict 0.03) | top-1 (strict 0.95) | mean KL (strict 0.03) | p99 abs dlogit | needle fp16 / k8v4 | chunked prefix (>= 16) | Cell |
|---|---|---|---|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 4.4009 | 4.4127 | 0.00268 PASS | 0.95787 PASS | 0.00765 PASS | 2.088 | 0/9 / 8/9 (uninformative, stale baseline) | **7/64 FAIL** | **FAIL** |
| smollm2-st | 8192 | 4.3900 | 4.4023 | 0.00280 PASS | 0.96652 PASS | 0.00592 PASS | 1.920 | 0/9 / 8/9 (uninformative, stale baseline) | **11/64 FAIL** | **FAIL** |
| qwen2.5-0.5b | 8192 | 3.9145 | 3.9292 | 0.00375 PASS | 0.97028 PASS | 0.00749 PASS | 2.139 | 9/9 / 9/9 PASS | SKIPPED (info) | PASS |
| qwen2.5-0.5b | 16384 | 2.8961 | 2.9074 | 0.00392 PASS | 0.97481 PASS | 0.00620 PASS | 1.974 | 6/9 / 7/9 PASS | n/a | PASS |

- **K smoothing** (harness JSON `k_smooth.k8v4`):
  - Qwen: `source calib, alpha 0.75, calib_tokens 311, layers 24/24, max_factor 18.65`, the
    same planes as int8.
  - SmolLM2: `layers 0/32`, because it has no K bias.
- **Strict tier:** every PPL, top-1 and KL check passes it, with wide margins. The worst cell is
  smollm2-gguf top-1 at 0.958 against 0.95.
- **Chunked:** the SmolLM2 chunked checks fail. The Qwen chunked cell is SKIPPED, as in every
  earlier mode: a single-shot 7.7K prefill OOMs on 6 GB.

### Why run 2

- **The cached baselines are stale.** The SmolLM2 fp16 needle baselines in
  `/tmp/crabinfer-kvq/needle-smollm2-*-fp16.json` were measured by 13-05 with the old server
  chat template (Llama-3 instead of ChatML, a 13-05 deferred item). That made both SmolLM2
  needle cells uninformative (fp16 0/9).
- **The template changed since then.** Between b0b5714 and 5b2686a the server's template
  handling changed (ChatML is detected from the tokenizer). The k8v4 needle prompts are 7907
  tokens, against 7880 in the cached fp16 baseline, and k8v4 finds 8/9 needles.
- **Run 1 compares across templates.** It compares a k8v4 server against an fp16 baseline from
  a different prompt rendering. Run 2 re-measures the SmolLM2 fp16 baseline at 5b2686a.
- **The Qwen baseline is still valid.** Qwen prompt token counts are identical in both
  (7845), and Qwen's fp16 needle baseline was reused.

## Run 2 (refreshed SmolLM2 fp16 needle baseline). Verdict: FAIL (result of record)

- **Setup:** a fresh parent directory `/tmp/crabinfer-kvq/k8v4-run2/`, with:
  - copies of the shared corpus (same sha), the Qwen validity file and the Qwen fp16 needle
    baseline;
  - no SmolLM2 fp16 baselines, so the gate re-measured them;
  - run 1's binaries (5b2686a) in `k8v4/bin`;
  - run 1's harness and chunked JSONs. These come from the same binaries, and the harness is
    deterministic.
- **Command:** `KVQ_GPU_LOCK=/tmp/crabinfer-gpu.lock scripts/kv_quality_gate.sh --mode k8v4
  --skip-build --only needle --out-dir /tmp/crabinfer-kvq/k8v4-run2/k8v4`
- **Log:** `/tmp/crabinfer-kvq/k8v4-run2-gate.log`.
- **Result:** `/tmp/crabinfer-kvq/k8v4-run2/k8v4/gate-result.json` holds
  `"verdict": "Verdict: FAIL"`, `"exit_code": 1`.
- **Cell statuses:** smollm2-gguf FAIL, smollm2-st FAIL, qwen 8K PASS, qwen 16K PASS.

| Model | N | PPL / top-1 / KL | needle fp16 / k8v4 | fp16 passes missed by k8v4 | chunked prefix (>= 16) | Cell |
|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | as run 1 (strict PASS) | 9/9 / 8/9 **FAIL** | (7800, depth 10%, seed 1) | **7/64 FAIL** | **FAIL** |
| smollm2-st | 8192 | as run 1 (strict PASS) | 8/9 / 8/9 PASS | none (both miss depth 10%, seed 1) | **11/64 FAIL** | **FAIL** |
| qwen2.5-0.5b | 8192 | as run 1 (strict PASS) | 9/9 / 9/9 PASS | none | SKIPPED (info) | PASS |
| qwen2.5-0.5b | 16384 | as run 1 (strict PASS) | 6/9 / 7/9 PASS | none (k8v4 also passes depth 50%, seed 1) | n/a | PASS |

- **The gguf needle miss:** k8v4 replied `The secret passphrase is: 234567890` instead of
  654857. The safetensors k8v4 server gave the same wrong reply in the same case.
- **Re-measurement agrees with run 1.** The re-measured k8v4 needle results are identical to
  run 1 for every model (8/9, 8/9, 16/18), so the needle step is reproducible.

## Chunked failure: analysis

The criterion that decides the verdict is the chunked-vs-single-shot greedy check on both
SmolLM2 cells. The divergence points, from the gate's `logs/chunked-*/{a,b}.out`:

| Cell | first differing token | chunked arm: chose (top-1/top-2 margin) | single-shot arm: chose (margin) |
|---|---|---|---|
| smollm2-gguf | 7 | ' clear' vs ' the' (**0.001** nats) | ' the' vs ' clear' (0.239) |
| smollm2-st | 11 | ' build' vs ' properly' (**0.017**) | ' understand' vs ' complete' (0.139) |

The standalone check (`verify_kv_quant.sh --kv k8v4 --check chunked`, README prompt, 7608
tokens) diverged at token 6, again at a near tie: margins of 0.196 and 0.071 nats.

### Why the arms differ, and why this is not a kernel bug

- **Different read paths.** Single-shot prefill attends the fresh, unquantized K/V of the
  whole prompt. Chunked prefill attends the earlier chunks through the k8v4 cache (gather and
  dequantize). The two arms therefore differ by exactly the cache quantization error during
  prefill. With 4-bit V, that is a shift of about 0.2 nats in a top-1/top-2 gap, matching the
  harness's p99 abs dlogit of about 2.
- **The read path is faithful.**
  - The CUDA k8v4 gather is bit-identical to the CPU reference (13-08).
  - CUDA chunked prefill matches CPU to within 1.5e-5 in dlogit.
  - The harness, which prefills in 512-token chunks through the same gather path, measures
    the strict-tier PPL, top-1 and KL above.
- **This check rewards luck at near ties.** The same check gives:

  | KV mode | smollm2-gguf prefix | smollm2-st prefix | Source |
  |---|---|---|---|
  | fp16 | 64 | 64 | 13-05 |
  | bf16 (ungated) | **14** | 64 | 13-05 |
  | int8 | 64 | 45 | 13-06b |
  | k8v4 | 7 | 11 | this run |

  bf16 KV, whose relative rounding error (about 2^-9) is roughly 50x smaller than the 4-bit V error (about 0.097 RMS, table below), also
  lands below 16 on smollm2-gguf. The identical-prefix length is set by the first near-tie
  token the error reaches, not by the error size alone.

### The documented fallbacks (not implemented)

13-08 named two fallbacks: 16-element V groups and asymmetric 4-bit V. I estimated their effect
on the V quantization RMS error with the same quantizer arithmetic on H32-rotated data:
`s = absmax/7`, `q = clamp(rint(y/s), -8, 7)`, 4000 groups per distribution, in pure Python.

| Distribution (before H32) | current: sym g32 | sym g16 | asym g32 | asym g16 |
|---|---|---|---|---|
| Gaussian | 0.0970 | 0.88x | 0.81x | 0.67x |
| Laplace | 0.0946 | 0.88x | 0.81x | 0.68x |
| Gaussian + one 8x outlier channel | 0.0792 | 0.90x | 0.83x | 0.72x |
| Gaussian + non-zero channel means | 0.0986 | 0.88x | 0.75x | 0.63x |

What the estimate shows:

- **Byte cost.** Only two variants keep 108 B per token-head, and with it the 2.37x fp16 block
  ratio: sym g16 with f16 scales (0.88x error) and asym g32 with f16 scale plus zero-point
  (about 0.8x). Asym g16 (about 0.67x) needs 116 B, or 2.21x fp16 blocks, which is below the
  frozen >= 2.3x capacity bar.
- **Size of the gain.** A 12-33% error reduction is far smaller than the gap between bf16 and
  k8v4, and bf16 itself does not reach 16 on smollm2-gguf. A fallback could still pass by
  moving one near-tie, but that pass would be luck, not evidence of quality.
- **Decision.** Each fallback is a new cache layout: CPU reference, CUDA write, decode and
  gather, plane shapes and the KV hash tag. Given this evidence I did not implement one here.
  The needle miss on smollm2-gguf (run 2) has the same character: one case in which fp16 is
  correct and k8v4 is not.

## 3060 capacity and serving checks (SmolLM2-360M Q8_0 GGUF, `--dtype f32`, 5b2686a, cuda build)

`scripts/verify_kv_quant.sh --kv k8v4 --check blocks` (`--gpu-memory-utilization 0.5`): **PASS**

```
arm    blocks   bytes_per_block  allocated_bytes  budget_bytes     completion
fp16   2973     655360           1948385280       1948680192       HTTP 200, 38 chars
k8v4   7048     276480           1948631040       1948680192       HTTP 200, 38 chars
blocks ratio k8v4/fp16 = 2.3707 (required >= 2.3)
```

`--check vram` (equal block count, 1 GiB fp16 arm): **PASS**

```
arm    blocks   bytes_per_block  kv_bytes     used_MiB  completion
fp16   1638     655360           1073479680   1745      HTTP 200, 38 chars
k8v4   1638     276480           452874240    1137      HTTP 200, 38 chars
expected KV drop 591.9 MiB (57.8% of fp16 KV); measured 608.0 MiB = 102.7% of expected (required >= 85%)
```

`--check chunked`: **FAIL** (prefix 6/64 < 16, near tie at token 6, as analyzed above)

```
A    512             7608           64                 798799e9a096ed14   6/64 (max_tokens 64)
B    8192            7608           64                 560e4c87a2e379d1   6/64 (max_tokens 64)
```

### k8v4 vs int8 (same budget, same binary)

`verify_kv_quant.sh --kv int8 --check blocks` at 5b2686a gives int8 5597 blocks
(348160 B per block, ratio 1.8826 over fp16) at the same budget as above.

| Mode | bytes per token-head (D = 64) | bytes per block (SmolLM2) | blocks at 1.95 GB | vs fp16 | vs int8 |
|---|---|---|---|---|---|
| fp16 | 256 | 655360 | 2973 | 1.00x | |
| int8 | 136 (64 + 4 + 64 + 4) | 348160 | 5597 | 1.88x | 1.00x |
| k8v4 | 108 (64 + 4 + 32 + 2 x 4) | 276480 | 7048 | 2.37x | **1.26x blocks, 0.794x bytes (20.6% fewer)** |

### Decode throughput (informational, ungated)

`scripts/ab_bench.py` ran on SmolLM2-360M Q8_0 GGUF, F32 activations, CUDA graphs on, one
request at a time, 128 tokens, 2 rounds x 5 requests, ABBA order. There was no noise arm.

| Arms | A median tok/s | B median tok/s | delta |
|---|---|---|---|
| fp16 vs k8v4 | 210.5 | 180.6 | -14.2% |
| int8 vs k8v4 | 195.2 | 180.5 | -7.6% |

At these short contexts k8v4 decode is slower than fp16 (about 14%) and int8 (about 8%). The
extra cost is the nibble unpack, the per-group scales and the H32 epilogue. The capacity gain
is the point of k8v4. Long-context throughput was not measured.

## Verdict

Run 2 (binaries 5b2686a, refreshed SmolLM2 fp16 needle baseline) against thresholds b7c928b,
copied from `/tmp/crabinfer-kvq/k8v4-run2/k8v4/gate-result.json`. Run 1
(`/tmp/crabinfer-kvq/k8v4/gate-result.json`) gives the same verdict and exit code.

Verdict: FAIL

**SC4 / KVQ-04 is not met.**

- **What works:** `--kv k8v4` serves requests (server e2e, 3060) with 2.37x the fp16 KV
  blocks. On every cell, including 16K, it stays within the **strict** PPL, top-1 and KL
  limits. Needle retrieval holds on Qwen at 8K and 16K.
- **What fails:** the frozen chunked-vs-single-shot criterion (>= 16 identical greedy tokens)
  fails on both SmolLM2 cells. With a needle baseline measured on the current server, the
  smollm2-gguf needle cell also fails (one case).
- **Why there is no relaxed verdict:** chunked and needle are tier-independent, so the result
  is FAIL, not PASS-RELAXED. No startup warning was added, because the plan wires one only for
  PASS-RELAXED.

### Gap and options (decision needed)

1. **Fallback layout.**
   - Asymmetric 4-bit V with f16 scale and zero-point at 32-element groups keeps 108 B per
     token-head and cuts V error to about 0.8x.
   - 16-element groups with f16 scales: about 0.88x.
   - Either is a new cache layout across the CPU reference, CUDA kernels and hash tag. The
     measured sensitivity of the chunked check (bf16 KV fails it on smollm2-gguf) makes a pass
     unlikely to be evidence of quality.
2. **Thresholds version 2.** A new frozen thresholds version could, for example, judge the
   chunked criterion by a logit or KL distance instead of an identical greedy prefix, or score
   it over several prompts. That has to be decided and frozen before any re-measurement, and
   earlier verdicts would stay attached to version 1. **This doc does not do that.**
3. **Ship k8v4 as experimental.** Keep `--kv k8v4` available with the gap documented, and keep
   int8 as the recommended quantized mode.

## Caveats

- **Qwen chunked cell:** SKIPPED, as for every mode (a single-shot 7.7K prefill OOMs on
  6 GB). The chunked criterion rests on the two SmolLM2 cells.
- **SmolLM2 has no K bias**, so its k8v4 K path has no smoothing planes. Its K error is plain
  int8 (identical to the int8 run), and its V error is the 4-bit V.
- **int8 record template:** the int8 record (`kv-quality-int8.md`, b0b5714) compared int8 and
  fp16 needles under the same, old chat template, so it is internally consistent. Its
  SmolLM2 needle cells were uninformative for that reason.
- **Fallback estimates:** synthetic. They model the quantizer on H32-rotated random data, not
  real V activations.
- **Scope:** three small models on one 6 GB GPU.

## Raw outputs

| Item | Path |
|---|---|
| Run 2 (of record) gate result | `/tmp/crabinfer-kvq/k8v4-run2/k8v4/gate-result.json` |
| Run 2 log | `/tmp/crabinfer-kvq/k8v4-run2-gate.log` |
| Run 2 needle JSON (k8v4 and refreshed SmolLM2 fp16) | `/tmp/crabinfer-kvq/k8v4-run2/{needle-*-fp16.json,k8v4/needle-*-k8v4.json}` |
| Run 1 gate result | `/tmp/crabinfer-kvq/k8v4/gate-result.json` |
| Run 1 log | `/tmp/crabinfer-kvq/k8v4-gate.log` |
| Run 1 harness / needle / chunked JSON | `/tmp/crabinfer-kvq/k8v4/{harness,needle,chunked}-*.json` |
| 3060 checks, ab_bench | `/tmp/crabinfer-kvq/k8v4-verify/{blocks,vram,chunked,blocks-int8,ab-*}.log` |

These paths are in `/tmp` and are not durable. The tables above are the durable record.

## Decision (2026-12-19)

The project owner chose to ship `--kv k8v4` as **experimental** rather than add a new cache
layout or re-freeze thresholds. Reasons: k8v4 passes the strict PPL / top-1 / KL limits in every
cell (16K included) and gives 2.37x fp16 KV blocks; the only failing gated checks are the v1
chunked-vs-single-shot prefix check (bf16 KV also fails it: 14 vs >= 16) and one smollm2-gguf
needle case. The server logs a startup warning for `--kv k8v4`, and `--help` marks it
experimental. `--kv int8` remains the validated quantized KV mode (kv-quality-int8.md).
KVQ-04 is recorded as partial: implemented and serving, gate not passed.
