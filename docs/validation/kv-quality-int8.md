# KV quality gate: int8 KV results (RTX 3060)

This file records the int8 KV quality gate (KVQ-02, ROADMAP SC3) against the thresholds that
were frozen before any int8 measurement existed. It records numbers only and does not change
any threshold.

- **Date:** 2026-12-19
- **GPU:** RTX 3060 Laptop (sm_86, 6 GB). The GPU was shared, and every GPU run held
  `/tmp/crabinfer-gpu.lock`.
- **Thresholds:** `docs/validation/kv-quality-thresholds.json` version 1, frozen in
  **b7c928b** (13-05). `git log -- docs/validation/kv-quality.md
  docs/validation/kv-quality-thresholds.json` lists only b7c928b, and
  `git diff b7c928b HEAD` on both files is empty.
- **Baseline:** `docs/validation/kv-quality-baseline.md` (fp16 reference and bf16 noise floor,
  625268a).
- **Build:** release, `--no-default-features --features cuda,flash-attn` (recorded in
  `bin/features`), LTO off, codegen-units 16. **FA2: yes.** FA2 varlen ran in every cell.
- **Corpus:** sha256 prefix 97fc76e26ea50992. All three sources agree: every needle JSON,
  both runs' `corpus.sha256`, and the cached fp16 needle baselines.
- **Gate command** (both runs):

  ```
  KVQ_FEATURES=cuda,flash-attn KVQ_GPU_LOCK=/tmp/crabinfer-gpu.lock \
  CARGO_TARGET_DIR=/tmp/crabinfer-kvq/fa2-target CARGO_PROFILE_RELEASE_LTO=off \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CUDAFORGE_THREADS=2 \
  CANDLE_FLASH_ATTN_BUILD_DIR=/tmp/crabinfer-kvq/fa2-build \
  scripts/kv_quality_gate.sh --mode int8 --out-dir <out>
  ```

The gate ran twice:

1. **13-06 (FAIL):** int8 without smoothing, binaries from 8a33738.
2. **13-06b (PASS):** int8 with static per-channel K smoothing, binaries from b0b5714.

The second run is the result of record. Both are documented below.

## Effective thresholds per cell

The limits come from the frozen formula and the bf16-vs-fp16 noise floor measured in the same
run. The noise floor is bit-identical to the 13-05 baseline:

- PPL: `|delta| <= min(0.01, max(0.005, 3 NF_ppl))`
- top-1: `>= max(0.97, min(0.98, 1 - 3 NF_disagree))`
- KL: `<= min(0.02, max(0.01, 3 NF_kl))`

| Cell | NF_ppl | NF_disagree | NF_kl | PPL limit | top-1 limit | KL limit |
|---|---|---|---|---|---|---|
| smollm2-gguf / 8192 | 9.5e-5 | 0.02400 | 2.19e-3 | 0.005 | 0.97 (hard floor) | 0.01 |
| smollm2-st / 8192 | 8.2e-5 | 0.01046 | 6.34e-4 | 0.005 | 0.97 (hard floor) | 0.01 |
| qwen2.5-0.5b / 8192 | 3.0e-5 | 0.00000 | 2.77e-6 | 0.005 | 0.98 | 0.01 |
| qwen2.5-0.5b / 16384 | 1.1e-5 | 0.00013 | 7.00e-6 | 0.005 | 0.98 | 0.01 |

I recomputed these from the harness JSON (`modes.bf16`) and the thresholds JSON. They equal
the `limit` fields that the evaluator wrote into both `gate-result.json` files.

Other gated criteria:

- **Needle:** in every informative cell (fp16 passes >= 6/9), int8 must pass every case that
  fp16 passes.
- **Chunked:** the chunked and single-shot outputs must share an identical prefix of >= 32 of
  64 tokens.

The models are the valid gate models from the baseline: SmolLM2-360M Q8_0 GGUF (F32
activations), SmolLM2-360M safetensors (BF16, FA2) and Qwen2.5-0.5B-Instruct (BF16, FA2,
valid at 16K). No cell is BLOCKED.

## Run 1: 13-06, no smoothing. Verdict: FAIL

- **Binaries:** 8a33738 (`/tmp/crabinfer-kvq/int8/bin/commit`; every harness JSON has
  `git_commit` 8a33738).
- **Artifacts:** `/tmp/crabinfer-kvq/int8/` (`gate-result.json`, `harness-*.json`,
  `needle-*-int8.json`, `chunked-*-int8.json`).
- **Log:** `/tmp/crabinfer-kvq/int8-gate.log`.
- **Result:** `gate-result.json` holds `"verdict": "Verdict: FAIL"`, `"exit_code": 1`.

| Model | N | ppl_ref | ppl_int8 | PPL rel delta (limit) | top-1 (limit) | mean KL (limit) | p99 abs dlogit | needle fp16 / int8 | chunked prefix (>= 32) | Cell |
|---|---|---|---|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 4.4009 | 4.4049 | 0.00092 (0.005) PASS | 0.97405 (0.97) PASS | 0.00275 (0.01) PASS | 1.124 | 0/9 / 0/9 (uninformative) | 64/64 PASS | PASS |
| smollm2-st | 8192 | 4.3900 | 4.3950 | 0.00114 (0.005) PASS | 0.98200 (0.97) PASS | 0.00125 (0.01) PASS | 0.814 | 0/9 / 0/9 (uninformative) | 45/64 PASS | PASS |
| qwen2.5-0.5b | 8192 | 3.9145 | 3.9944 | **0.02041** (0.005) FAIL | **0.94601** (0.98) FAIL | **0.02361** (0.01) FAIL | 5.300 | 9/9 / 9/9 PASS | SKIPPED (info) | **FAIL** |
| qwen2.5-0.5b | 16384 | 2.8961 | 2.9429 | **0.01615** (0.005) FAIL | **0.95964** (0.98) FAIL | **0.01769** (0.01) FAIL | 5.180 | 6/9 / 9/9 PASS | n/a | **FAIL** |

FA2 varlen calls per harness run: 1536, 1536, 1152 and 2304.

### Cause

The failure comes from the int8 scheme, not from a kernel bug. 13-06-SUMMARY has the full
evidence; in short:

- **The kernels are faithful.**
  - CUDA int8 codes and scales are byte-identical to the CPU reference.
  - int8 decode matches float attention over the dequantized cache to within 1e-5.
  - SmolLM2 has no K bias, and it passes every cell with a wide margin.
- **Qwen2.5 has extreme outlier channels in `k_proj.bias`.** Examples:
  - layer 1, head 1, channel 63: 147, against a channel median of about 1.35 (about 109x);
  - layer 0, channels 62 and 63: about 130.
  - These channels sit in the slowly rotating RoPE dimensions (56-63), so they survive RoPE.
- **One symmetric scale per (token, head) cannot absorb them.** The quantization step becomes
  about 147/127, roughly 1.16. Every ordinary channel of that head, with magnitude around 1,
  then gets an error of up to about 0.58. The Qwen p99 dlogit was 5.3, against a noise floor
  of 0.29.
- **Needle retrieval was unaffected.** Qwen passed 9/9 at 7.8K and 9/9 at 15.8K, where fp16
  passed 6/9.

## Fix: static per-channel K smoothing (13-06b)

How the smoothing works:

- **Write:** K channel `c` of KV head `h` is stored as `k[c] / s[h, c]`, after RoPE. It is
  then quantized with the existing per-(token, head) absmax int8 scale.
- **Read:** every read multiplies the channel back, so the factor cancels exactly.
  - Gather computes `(q * ks) * s`.
  - Decode folds `s` into the query once per block.
- **Unchanged:** V, the queries and fresh-prefill attention.
- **Deriving `s`:**
  - Formula: `s = clamp(max(1, m / median(m))^alpha, 1, 1024)`.
  - `m` is the max of abs(post-RoPE K) per (layer, head, channel). It is measured during a
    311-token warmup calibration prefill at engine start.
  - The default is `source=calib`, alpha 0.75.
  - Planes exist only for layers that have a `k_proj.bias`. SmolLM2 therefore gets no planes,
    and its numbers are bit-identical to run 1.
- **Commits:**
  - 5ee82f9: bias-derived smoothing.
  - **b0b5714**: warmup calibration, the default. The gate ran at this commit.
  - d9225db, 0dcb774, 085663c, e222f07: GPTQ/AWQ bias plumbing and test-only changes. None of
    them changes the behavior of any gate model.

### Source / alpha sweep (Qwen2.5-0.5B, N = 8192, same harness and corpus)

Artifacts: `/tmp/crabinfer-kvq/sweep/qwen-8192-*.json`. I checked each row against its JSON.

| Source | alpha | PPL rel delta (<= 0.005) | top-1 (>= 0.98) | mean KL (<= 0.01) | p99 abs dlogit | max factor | all three |
|---|---|---|---|---|---|---|---|
| none (= run 1) | 0 | 0.02041 | 0.94601 | 0.02361 | 5.300 | 1 | no |
| bias | 0.35 | 0.00308 | 0.97573 | 0.00423 | 1.878 | 7.2 | no (top-1) |
| bias | 0.5 | 0.00147 | 0.97879 | 0.00305 | 1.517 | 16.8 | no (top-1) |
| bias | 0.65 | 0.00394 | 0.97614 | 0.00372 | 1.615 | 39.0 | no (top-1) |
| bias | 1.0 | 0.01023 | 0.95633 | 0.01230 | 2.714 | 280.9 | no |
| calib | 0.5 | 0.00315 | 0.97949 | 0.00309 | 1.546 | 7.0 | no (top-1) |
| **calib** | **0.75** | **-0.00043** | **0.98451** | **0.00190** | 1.161 | 18.6 | **yes (chosen)** |
| calib | 1.0 | 0.00221 | 0.98479 | 0.00191 | 1.145 | 49.5 | yes |

Notes on the sweep:

- The alpha 0 row reproduces run 1 exactly, which confirms that the harness is deterministic.
- The sweep was a development tool, not a gate run. Its JSON `git_commit` fields are a23f86d
  for the bias rows and 5ee82f9 for the calib rows, which was HEAD at build time; those
  builds came from a tree with uncommitted changes. The gate of record (run 2) was built from
  the committed b0b5714.
- Two more sweep logs, `qwen-8192-a0.25.log` and `qwen-8192-a0.75.log` (bias source), were
  stopped mid-run and have no JSON. They are not used.
- The thresholds were the same during the sweep and were not tuned. Choosing a smoothing
  configuration with the gate's own metric on the gate's own corpus is a form of selection.
  The independent evidence that the selection did not overfit:
  - the 16K cell was not part of the sweep and passes with a similar margin;
  - the needle was not swept either, and passed.

## Run 2: 13-06b, calibrated K smoothing. Verdict: PASS

- **Binaries:** b0b5714 (`/tmp/crabinfer-kvq/int8-06b/bin/commit`; every harness JSON has
  `git_commit` b0b5714).
- **Artifacts:** `/tmp/crabinfer-kvq/int8-06b/`.
- **Log:** `/tmp/crabinfer-kvq/int8-06b-gate.log`.
- **Result:** `gate-result.json` holds `"verdict": "Verdict: PASS"`, `"exit_code": 0`.
- **K smoothing per the harness JSON:**
  - Qwen: `source calib, alpha 0.75, calib_tokens 311, layers 24/24, max_factor 18.65`.
  - SmolLM2: `layers 0/32`.
  - The needle server logged the same planes for Qwen.

| Model | N | ppl_ref | ppl_int8 | PPL rel delta (limit) | top-1 (limit) | mean KL (limit) | p99 abs dlogit | needle fp16 / int8 | chunked prefix (>= 32) | Cell |
|---|---|---|---|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 4.4009 | 4.4049 | 0.00092 (0.005) PASS | 0.97405 (0.97) PASS | 0.00275 (0.01) PASS | 1.124 | 0/9 / 0/9 (uninformative) | 64/64 PASS | PASS |
| smollm2-st | 8192 | 4.3900 | 4.3950 | 0.00114 (0.005) PASS | 0.98200 (0.97) PASS | 0.00125 (0.01) PASS | 0.814 | 0/9 / 0/9 (uninformative) | 45/64 PASS | PASS |
| qwen2.5-0.5b | 8192 | 3.9145 | 3.9128 | -0.00043 (0.005) PASS | 0.98451 (0.98) PASS | 0.00190 (0.01) PASS | 1.161 | 9/9 / 9/9 PASS | SKIPPED (info) | PASS |
| qwen2.5-0.5b | 16384 | 2.8961 | 2.8961 | -0.00001 (0.005) PASS | 0.98763 (0.98) PASS | 0.00156 (0.01) PASS | 1.102 | 6/9 / 8/9 PASS | n/a | PASS |

Per-cell detail:

- **Qwen 16K needle:**
  - fp16 misses all three seed-1 cases (depths 10/50/90%).
  - int8 misses only seed 1 at depth 10%.
  - int8 passes every case fp16 passes, which is the gated rule.
- **SmolLM2:** the numbers are identical to run 1, because there are no planes.
- **Chunked check:**
  - smollm2-gguf: the text is identical.
  - smollm2-st: the outputs diverge at token 45 of 64. The required prefix is 32.
  - Qwen: SKIPPED as in 13-05/13-06, because a single-shot 7.7K prefill OOMs on 6 GB (logits
    for every prompt token: 7.7K x 151936 x 4 B = 4.7 GB). Its row is informational and
    ungated.
- **FA2 varlen calls:** 1536, 1536, 1200 and 2352. The extra 48 over run 1 in each Qwen cell
  are the warmup calibration prefill: two non-fresh 128-token chunks x 24 layers.
- **Needle informativeness:** both Qwen cells are informative, so the "no informative cell ->
  FAIL" rule does not apply. The SmolLM2 needle cells are uninformative because the server
  uses the wrong chat template for SmolLM2 (13-05 deferred item).

## Verdict

Run 2 (b0b5714) against thresholds b7c928b, copied from
`/tmp/crabinfer-kvq/int8-06b/gate-result.json`:

Verdict: PASS

It is a plain PASS, not "PASS (8K only)", because the valid 16K cell (Qwen2.5-0.5B, N = 16384)
passes. **SC3 is met**: at 8K and 16K, the PPL delta, top-1 agreement, mean KL and needle
retrieval are all within the frozen thresholds. The chunked-vs-unchunked criterion rests on
the two SmolLM2 cells, as the 13-05 baseline documented.

The earlier run 1 (8a33738) was `Verdict: FAIL`, and I have kept it in this record. No
threshold was edited between run 1 and run 2, or since.

## Re-run at HEAD 048ef6f (2026-12-20, quiet-GPU window). Verdict: FAIL (chunked only)

This is a re-run of the same gate on the v1.1 HEAD. It does not replace the result of record
above (run 2, b0b5714, `Verdict: PASS`). The thresholds are the same frozen file:
`git diff b7c928b HEAD` on `kv-quality-thresholds.json` and `kv-quality.md` is empty.

- **Binaries:** built by the gate from 048ef6f (`bin/commit`), `cuda,flash-attn`, LTO off,
  codegen-units 16. FA2 varlen ran in every cell (1536, 1536, 1200, 2352 calls, the same as run 2).
- **Corpus:** the same file (`KVQ_CORPUS=/tmp/crabinfer-kvq/corpus.txt`), sha prefix 97fc76e26ea50992.
- **fp16 baseline recomputed:** the out dir's parent was a new, empty directory
  (`/tmp/crabinfer-kvq-head`), so the gate re-ran the validity check and every fp16 needle
  baseline at HEAD. It did not reuse the cached 13-05 `needle-*-fp16.json`.
- **Command:** the same as the gate command above, with `KVQ_CORPUS=/tmp/crabinfer-kvq/corpus.txt`
  and `--out-dir /tmp/crabinfer-kvq-head/int8`. The machine was quiet, and the GPU lock was held.

| Model | N | PPL rel delta (limit) | top-1 (limit) | mean KL (limit) | needle fp16 / int8 | chunked prefix (>= 32) | Cell |
|---|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 0.00092 (0.005) PASS | 0.97405 (0.97) PASS | 0.00275 (0.01) PASS | 9/9 / 9/9 PASS | **11/64 FAIL** | FAIL |
| smollm2-st | 8192 | 0.00114 (0.005) PASS | 0.98200 (0.97) PASS | 0.00125 (0.01) PASS | 8/9 / 8/9 PASS | **1/64 FAIL** | FAIL |
| qwen2.5-0.5b | 8192 | -0.00043 (0.005) PASS | 0.98451 (0.98) PASS | 0.00190 (0.01) PASS | 9/9 / 9/9 PASS | SKIPPED (info) | PASS |
| qwen2.5-0.5b | 16384 | -0.00001 (0.005) PASS | 0.98763 (0.98) PASS | 0.00156 (0.01) PASS | 6/9 / 8/9 PASS | n/a | PASS |

`Verdict: FAIL` (gate exit 1). The only failing criterion is chunked vs single-shot greedy on
the two SmolLM2 cells. The re-run reproduces every other result:

- **Harness:** every harness number (PPL, top-1, KL, p99, and the bf16 noise floor) is
  identical to run 2 to the printed precision. The int8 KV path and K smoothing did not change.
- **Needle:** passes. The SmolLM2 needle cells are informative now (fp16 9/9 and 8/9, against
  0/9 in run 2).
- **Validity:** Qwen2.5-0.5B is VALID (" Paris.", PPL at 2048 = 10.70).

**Why chunked fails now and passed at b0b5714:**

- **The chat template changed.** ad080aa ("pick the chat template from the model's own
  chat_template") is not an ancestor of b0b5714. At b0b5714, SmolLM2 was rendered with the
  Llama-3 template, the wrong-template defect that this record already noted for the needle.
  At HEAD it gets ChatML, which is correct. The same request JSON from run 2 tokenizes to 7715
  prompt tokens at HEAD, against 7761 at b0b5714, so the gate now measures a different (and
  correct) prompt.
- **The prompt hits near-ties.** With ChatML, the summary prompt's greedy path is close to a
  tie early on. The two arms diverge where the top-2 logprob gap is tiny:
  - smollm2-st, token 2: chunked picks ' doc' (-1.403) over ' provided' (-1.495); single-shot
    picks ' provided' (-1.433) over ' doc' (-1.522).
  - smollm2-gguf, token 12: ' properly' (-2.856) vs ' build' (-2.884) chunked, and ' build'
    (-2.749) vs ' properly' (-2.876) single-shot.
- **This is the documented chunked numerics, at int8 scale.** Single-shot prefill attends to the
  unrounded fresh K/V. Chunked prefill reads the context from the cache, which here is int8 (see
  "Known numerics" in kv-quality.md). Chunking itself is exact at HEAD: with `--mode fp16` the
  same two pairs are 64/64 identical (`/tmp/crabinfer-kvq-diag/fp16`).
- **The failure is deterministic.** A second int8 chunked-only run gave the same 1/64 and
  11/64 (`/tmp/crabinfer-kvq-diag/int8`). Replaying run 2's exact request on the HEAD binary,
  with the new template, also gives prefix 1.

**Status:** KVQ-02 at HEAD does not meet the frozen chunked criterion on SmolLM2. The thresholds
were not changed, and the result of record still stands for the b0b5714 code. Closing this needs
a decision from the owner, for example one of these:

- make single-shot prefill under a quantized cache attend to the quantize/dequantize-rounded
  K/V, so both arms see the same context (a kernel/attention change, not done here);
- re-baseline the chunked prompt under the corrected template, which would be a change to the
  method and needs a new freeze.

Artifacts: `/tmp/crabinfer-kvq-head/int8/gate-result.json`, `/tmp/crabinfer-kvq-head/int8-gate.log`,
`/tmp/crabinfer-kvq-head/needle-*-fp16.json` (fresh fp16 baselines),
`/tmp/crabinfer-kvq-head/int8/logs/chunked-*-int8/{a,b}.out` (both arms with logprobs).

## Decision on the HEAD re-run (2026-12-20)

The project owner chose to keep Run 2's PASS as the result of record for KVQ-02.
The re-run at 048ef6f reproduced every harness number (PPL, top-1, KL) and the needle cells exactly.
Only the chunked sub-check failed (1/64 and 11/64 matching greedy tokens against the frozen 32).
That sub-check moved because ad080aa corrected SmolLM2's chat template, which changed the test prompt (7761 to 7715 tokens) onto near-ties (top-2 margins of 0.03-0.09 nats).
A prompt processed in one pass attends to the unrounded K/V, while chunked prefill reads the int8 cache, so greedy output can differ on near-ties; fp16 matches 64/64, so chunking itself is exact.
This is recorded as a known limit of quantized KV, not a regression. The frozen thresholds (b7c928b) are unchanged and the chunked prompt was not re-frozen.

## Not measured / caveats

- **ab_bench throughput (informational, ungated):** not run. The GPU was shared and busy, and
  this record was produced from the recorded gate artifacts instead of a rerun. The capacity
  side of the trade is measured in 13-06-SUMMARY: 1.88x KV blocks at an equal budget, and a
  KV VRAM drop of 100% of the predicted amount at an equal block count. Decode throughput,
  int8 vs fp16, is still undocumented.
- **fp16 needle baseline:** both runs reused the fp16 needle results cached in 13-05
  (`/tmp/crabinfer-kvq/needle-*-fp16.json`, with the same corpus sha) and did not rerun fp16.
  The fp16 reference PPLs from both int8 runs are bit-identical to the 13-05 baseline in every
  cell, which shows that the fp16 attention path was unchanged.
- **Pinned worktree:** 13-07 planned a separate pinned worktree. The gate of record was instead
  run by 13-06b from wt/13 at b0b5714. The commit is recorded in `bin/commit` and in every
  harness JSON, so the results were not produced from a tree being edited by 13-08.
- **Per-cell `status` field in `gate-result.json`:** this field is initialized to `"PASS"` and
  is only ever overwritten with `"BLOCKED"`. In the run 1 JSON the failing Qwen cells
  therefore still show `"status": "PASS"`. The verdict is computed separately from the
  per-check `pass` flags and is correct (FAIL). Read the `checks[].pass` fields, not
  `status`. Fixing the field is a script change and is out of scope here.
- **Scope of the evidence:** three small models on one GPU.
  - Models with a K bias that are not Qwen2.5 would get calibrated planes, but none was
    measured.
  - MTP layers are not reached by the calibration forward (13-06b deferred item).

## Raw outputs

| Item | Path |
|---|---|
| Run 2 (of record) gate result | `/tmp/crabinfer-kvq/int8-06b/gate-result.json` |
| Run 2 log | `/tmp/crabinfer-kvq/int8-06b-gate.log` |
| Run 2 harness / needle / chunked JSON | `/tmp/crabinfer-kvq/int8-06b/{harness,needle,chunked}-*.json` |
| Run 1 (FAIL) gate result | `/tmp/crabinfer-kvq/int8/gate-result.json` |
| Run 1 log | `/tmp/crabinfer-kvq/int8-gate.log` |
| Smoothing sweep | `/tmp/crabinfer-kvq/sweep/qwen-8192-*.json` |
| fp16 needle baselines, corpus | `/tmp/crabinfer-kvq/needle-*-fp16.json`, `/tmp/crabinfer-kvq/corpus.txt` |

These paths are in `/tmp` and are not durable. The tables above are the durable record.
