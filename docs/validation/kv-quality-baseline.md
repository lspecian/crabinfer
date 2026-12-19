# KV quality gate: fp16 baseline and noise floor (RTX 3060)

Measured before any int8/k8v4 KV path existed. The method and the frozen thresholds are in
`kv-quality.md` and `kv-quality-thresholds.json` (version 1, frozen in commit b7c928b).
This file records numbers only. It does not change any threshold.

- **Date:** 2026-12-19
- **GPU:** RTX 3060 Laptop (sm_86, 6 GB), shared with other agents (every run held
  `/tmp/crabinfer-gpu.lock`)
- **Build:** `--no-default-features --features cuda,flash-attn` (release, LTO off,
  codegen-units 16). FA2 varlen ran for every prefill chunk in every cell: the harness
  counted 32 layers x 16 chunks x 3 modes = 1536 calls for SmolLM2, and 24 x 16 x 3 = 1152
  (8K) / 2304 (16K) for Qwen.
- **Commits:**
  - noise-floor harness and needle: 20bc68a (`/tmp/crabinfer-kvq/bf16`)
  - fp16 self-check and fp16 chunked: 6d52c01 (`/tmp/crabinfer-kvq/fp16`)
  - The harness numbers are bit-identical between the two runs.
- **Corpus:** 3.35 MB, sha256 prefix 97fc76e26ea50992 (`/tmp/crabinfer-kvq/corpus.txt`,
  shared by the fp16 needle baseline and every later mode run).
- **Runner self-test:** `kv_quality_gate.sh --mode bf16` printed `Verdict: PASS` and exited 0.
  `--mode fp16` also printed `Verdict: PASS` and exited 0, with fp16 against itself giving
  KL 0, agreement 1 and dlogit 0.

## Models and validity

| Model | Path | Activations | Cells | Validity |
|---|---|---|---|---|
| SmolLM2-360M-Instruct Q8_0 GGUF (`smollm2-gguf`) | `~/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf` | F32, eager decode | N=8192 | n/a (8K model) |
| SmolLM2-360M-Instruct safetensors (`smollm2-st`) | `~/.crabinfer/models/smollm2-360m-instruct-st` | BF16 (FA2) | N=8192 | n/a (8K model) |
| Qwen2.5-0.5B-Instruct (`qwen2.5-0.5b`) | `~/.crabinfer/models/qwen2.5-0.5b-instruct` | BF16 (FA2) | N=8192, 16384 | **VALID** |

Qwen2.5-0.5B validity (fp16 KV):

- Greedy completion of "The capital of France is" gave " Paris. It is the largest city in
  Europe and the third large", which contains "Paris".
- Harness fp16 PPL at N=2048 was 10.70, below the limit of 40.
- **The 16K model is Qwen2.5-0.5B-Instruct.** The 16K cell is not BLOCKED, and Qwen3-0.6B
  was not needed.

## Harness: fp16 reference and noise floor (bf16 KV vs fp16 KV)

N tokens, chunked prefill C=512 over [0, N-256), then a 256-step decode tail. Scored
positions are those >= 1024.

| Cell | scored | ppl_ref (fp16) | NF_ppl (abs rel delta) | top-1 (bf16) | NF_disagree | NF_kl (nats) | p99 abs dlogit (info) | elapsed (2 modes) |
|---|---|---|---|---|---|---|---|---|
| smollm2-gguf / 8192 | 7168 | 4.4009 | 9.5e-5 | 0.97600 | 0.02400 | 2.19e-3 | 1.006 | 103 s |
| smollm2-st / 8192 | 7168 | 4.3900 | 8.2e-5 | 0.98954 | 0.01046 | 6.34e-4 | 0.583 | 107 s |
| qwen2.5-0.5b / 8192 | 7168 | 3.9145 | 3.0e-5 | 1.00000 | 0.00000 | 2.77e-6 | 0.285 | 84 s |
| qwen2.5-0.5b / 16384 | 15360 | 2.8961 | 1.1e-5 | 0.99987 | 0.00013 | 7.00e-6 | 0.260 | 162 s |

Reading the noise floor:

- **GGUF has the largest noise floor.** The q8_1 re-quantization of activations in every
  GGUF matmul amplifies the small K/V rounding differences, so 2.4% of argmaxes flip. The
  PPL change is still negligible (1e-4). This matches the amplification described in the
  "Known numerics" section of kv-quality.md.
- **Qwen's noise floor is essentially zero.** With BF16 activations, K/V are produced in
  bf16, and bf16 converts to fp16 exactly (fewer mantissa bits) except near the edges of
  fp16's range. The two caches therefore hold nearly the same values. For BF16-activation
  cells the "3*NF" terms do nothing and the absolute limits apply.
- **SmolLM2-st sits in between** (1% disagreement). Decode casts the query to the cache
  dtype (attention.rs), so the fp16 and bf16 decode kernels differ in output rounding.

## Effective thresholds per cell (frozen formulas applied to this noise floor)

Each entry is PPL rel delta max / top-1 min / mean KL max. The gate always recomputes these
from the noise floor measured in its own run. They are listed here so they can be checked
by hand.

| Cell | int8 | k8v4 strict | k8v4 relaxed |
|---|---|---|---|
| smollm2-gguf / 8192 | 0.5% / 97.0% / 0.01 | 3% / 95% / 0.03 | 5% / 92% / 0.05 |
| smollm2-st / 8192 | 0.5% / 97.0% / 0.01 | 3% / 95% / 0.03 | 5% / 92% / 0.05 |
| qwen2.5-0.5b / 8192 | 0.5% / 98.0% / 0.01 | 3% / 95% / 0.03 | 5% / 92% / 0.05 |
| qwen2.5-0.5b / 16384 | 0.5% / 98.0% / 0.01 | 3% / 95% / 0.03 | 5% / 92% / 0.05 |

For both SmolLM2 cells, the int8 top-1 limit is the 97% hard floor: min(98%, 100% - 3*NF)
is 92.8% for GGUF and 96.9% for safetensors, and both are raised to 97%. No other 3*NF term
exceeds its absolute limit.

## fp16 needle baseline (server, `--kv-cache-dtype fp16`, prefix cache off)

| Cell | Length (prompt tokens) | fp16 pass | Informative (>= 6/9) | bf16 pass |
|---|---|---|---|---|
| smollm2-gguf | 7.8K (7778-7907) | 0/9 | no | 0/9 |
| smollm2-st | 7.8K | 0/9 | no | 0/9 |
| qwen2.5-0.5b | 7.8K (7791-7845) | 9/9 | **yes** | 9/9 |
| qwen2.5-0.5b | 15.8K (15778-15911) | 6/9 | **yes** (exactly at the bar) | 6/9 |

- **Qwen.** At 15.8K, all three seed-1 cases fail with the same distractor replies
  ("1234567890", a metrics dump) at every depth. That haystack contains passphrase-like
  text. Seeds 2 and 3 pass at all depths.
- **SmolLM2 cells are uninformative because of a server bug, not the model.** The server
  maps model_type `llama` to the Llama-3 chat template. SmolLM2 uses ChatML, so the
  model never sees an assistant turn: it continues the user text ("\nWhat is the ..."),
  even at 500 tokens. The same GGUF model with a hand-built ChatML prompt via
  `/v1/completions` returns the passphrase at 548, 2051 and 7472 prompt tokens. Once the
  template is fixed, delete `/tmp/crabinfer-kvq/needle-smollm2-*-fp16.json` and rerun, and
  these cells should become informative.
- The needle criterion is therefore carried by the two Qwen cells (8K and 16K).

## fp16 chunked vs unchunked (server, greedy 64 tokens, prefix cache off)

Arm A uses `--max-num-batched-tokens 512` and arm B uses 8192, with a 7761-token prompt
(last 512-chunk = 81 tokens).

| Model | KV | Identical prefix | Threshold | Result |
|---|---|---|---|---|
| smollm2-gguf | fp16 | 64/64 | 32 | PASS |
| smollm2-st | fp16 | 64/64 | 32 | PASS |
| qwen2.5-0.5b | fp16 | SKIPPED | 32 | not measurable on 6 GB |
| smollm2-gguf | bf16 (info) | 14/64 | (not gated) | diverges (known half-precision-cache effect) |
| smollm2-st | bf16 (info) | 64/64 | (not gated) | identical |

- **Why Qwen is skipped.** The single-shot arm cannot run on this GPU. The engine
  computes logits for every prompt token, which is 7.7K x 151936 x 4 B = 4.7 GB.
  - With `--max-num-batched-tokens 8192`, the activation reserve (5.2 GB) starves the KV
    budget to the 16-block floor (256 tokens). The request then hangs until the 120 s
    timeout, and the server returns HTTP 200 with 0 tokens.
  - With `--kv-cache-memory-bytes` pinned, a 4.8K prompt works but a 7.7K prompt OOMs in
    the forward pass.
  - The gate records the cell as SKIPPED (informational). The chunked criterion is
    carried by the two SmolLM2 cells.
- **Warning for int8 on GGUF.** bf16 KV on GGUF already diverges after 14 tokens. Any KV
  rounding that chunked prefill reads back while single-shot does not is amplified by
  q8_1. int8 rounding is coarser than bf16, so the int8 chunked check (32 identical
  tokens) on `smollm2-gguf` is the cell most likely to fail.

## Raw outputs

The JSON files are under `/tmp/crabinfer-kvq/{bf16,fp16}/` (`harness-*.json`,
`needle-*.json`, `chunked-*.json`, `gate-result.json`, `logs/`). The fp16 needle baselines
are in `/tmp/crabinfer-kvq/needle-*-fp16.json` and the validity result is in
`/tmp/crabinfer-kvq/validity-qwen2.5-0.5b.json`. Reproduce with:

```
KVQ_FEATURES=cuda,flash-attn KVQ_GPU_LOCK=/tmp/crabinfer-gpu.lock \
  scripts/kv_quality_gate.sh --mode bf16 --out-dir /tmp/crabinfer-kvq/bf16
```
