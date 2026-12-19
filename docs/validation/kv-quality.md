# KV cache quantization quality gate (KVQ-02, KVQ-04)

Status: **frozen**. This document and `kv-quality-thresholds.json` were committed before any
int8 or k8v4 measurement existed (phase 13, plan 13-05). Do not edit the thresholds after
the first gated run. A change needs a new version of the JSON (`"version": 2`) plus a written
reason here, and earlier verdicts stay attached to the version they were measured with.

## Purpose

`--kv int8` (KVQ-02) and `--kv k8v4` (KVQ-04) may only ship if they stay within documented
quality limits of the fp16 KV cache on the same model. Small models (0.36-0.5B parameters,
head size 64, 2-5 KV heads) are more sensitive than the 7B+ models behind published numbers,
so every limit is checked against a noise floor measured in the same run (research Pitfall 8).

Tooling:

| Piece | Role |
|---|---|
| `crabinfer-core/examples/kv_quality.rs` | teacher-forced lockstep harness (PPL, top-1, KL, p99 dlogit) |
| `scripts/kv_needle.py` | needle-in-a-haystack through the real HTTP server |
| `scripts/kv_quality_gate.sh` | builds once, runs harness + needle + chunked check, evaluates against `kv-quality-thresholds.json`, prints the verdict |
| `docs/validation/kv-quality-baseline.md` | fp16 baseline, noise floor and model validity on the RTX 3060 |

## Method

### Teacher-forced lockstep harness

- **Same model, same inputs, several KV caches.** The model is loaded once. One paged KV
  cache is allocated per mode (the fp16 reference and each candidate), sized for N tokens.
  Every forward step builds its inputs once and runs them against each cache in turn, so
  the reference and the candidates see identical tokens, positions, block tables and chunk
  boundaries. Only the KV storage differs.
- **Corpus.** `git ls-files '*.rs' '*.md' ':!:.planning'`, sorted, concatenated in that order
  (UTF-8, files separated by a newline). It is deterministic, needs no download, is
  Apache-2.0, and is code-heavy like agent workloads. It is tokenized with the model's own
  tokenizer and truncated to N + 1 tokens (N inputs plus the target of the last input).
- **Lengths.** N = 8192 for every gate model. N = 16384 in addition on the 16K model, if it
  is valid (see Models).
- **Chunked prefill.** Positions [0, N - 256) are fed as chunked prefill with C = 512 tokens
  per chunk. Every chunk after the first attends to the cached context, which exercises the
  13-01 gather path (and FA2 varlen when it is built and the dtypes allow it). With N = 8192
  the last prefill chunk is 256 tokens, well above the 16-token cuBLAS dispatch threshold
  (see Known numerics).
- **Decode tail.** The last M = 256 positions are fed one token at a time
  (teacher-forced single-token decode), which exercises `paged_attention_v1_*`.
- **Scored positions.** Positions p >= 1024 (0-based) are scored. The logits at p are
  scored against corpus token p + 1. With N = 8192 that is 7168 scored positions, of which
  256 come from the decode tail.

### Metrics (per mode, against the reference)

| Metric | Definition |
|---|---|
| PPL | exp(mean NLL of the target token over scored positions) |
| PPL rel delta | ppl_mode / ppl_ref - 1 (signed; the gate compares the absolute value) |
| top-1 agreement | fraction of scored positions where argmax(mode logits) == argmax(ref logits) |
| mean KL | mean over scored positions of KL(ref ‖ mode) = Σ_v p_ref(v) (log p_ref(v) - log p_mode(v)), in nats per token |
| p99 abs dlogit | 99th percentile over scored positions of max_v abs(logit_mode(v) - logit_ref(v)). **Informational only, not gated** |

### Needle in a haystack (HTTP server)

- Filler comes from the same corpus. The sentence `The secret passphrase is NNNNNN.`
  (NNNNNN a 6-digit number drawn from the seed) is inserted at depths 10 %, 50 % and 90 % of
  the filler, at a line boundary.
- Seeds 1, 2, 3. Lengths: about 7.8K and about 15.8K prompt tokens (as counted by the
  server, chat template included). That gives 9 cases per (model, length) cell and 18 per
  mode on the 16K model. 8K models run only the 7.8K length.
- The request is a `/v1/chat/completions` user message (filler with the needle, then the
  question "What is the secret passphrase? Reply with the number only."), temperature 0,
  max_tokens 16. A case passes iff the reply contains NNNNNN.

### Chunked vs unchunked (HTTP server)

- The same ~7.6-7.9K-token prompt is sent to two server instances in the mode under test,
  one with `--max-num-batched-tokens 512` (chunked prefill) and one with
  `--max-num-batched-tokens` >= the prompt length (single-shot prefill). Prefix caching is
  disabled so neither arm sees a prefix hit. Greedy, max_tokens 64, logprobs on.
- The prompt is sized so the last chunk of the 512 arm has at least 17 tokens.
- The check compares the first K generated tokens of both arms (K from the table below).
  If an arm stops at EOS before K tokens, the comparison covers the tokens generated, and
  both arms must stop at the same position.

### Reference and noise floor

- **Reference** = fp16 KV (`--kv-cache-dtype fp16`, KV mode `fp16` in the harness), with the
  model's normal activation dtype for that cell.
- **Noise floor (NF)** = the same metrics for bf16 KV against fp16 KV, measured in the same
  harness run as the candidate (the gate always runs modes `bf16,<candidate>`). Per cell:
  - NF_ppl = abs(ppl_bf16 / ppl_fp16 - 1)
  - NF_disagree = 1 - top1_agreement(bf16)
  - NF_kl = mean_kl(bf16)
- The baseline doc records NF for every cell before int8 exists. The gate uses the NF of its
  own run, not the baseline numbers.

## Thresholds (frozen)

"3*NF" means 3 times the noise-floor value of the same metric in the same cell.

| metric | int8 | k8v4 strict | k8v4 relaxed (ships with warning) |
|---|---|---|---|
| PPL rel delta | <= max(0.5%, 3*NF), and never > 1.0% | <= max(3%, 3*NF) | <= 5% |
| top-1 agreement | >= min(98%, 100% - 3*NF_disagree), and never < 97% | >= 95% | >= 92% |
| mean KL | <= max(0.01, 3*NF), and never > 0.02 | <= max(0.03, 3*NF) | <= 0.05 |
| needle | passes every case fp16 passes | same | same |
| chunked vs unchunked greedy | first 32 of 64 tokens identical | first 16 identical | first 16 identical |

Rules:

- **Every metric must pass at every valid (model, N) cell.** There is no averaging across
  cells.
- **int8 has no relaxed tier.** An int8 failure is a FAIL.
- **k8v4 relaxed** applies only if strict fails. It ships only with a startup warning that
  says k8v4 is measurably less precise, and it gets the PASS-RELAXED verdict.
- **Needle informativeness.** A (model, length) needle cell counts only if fp16 passes at
  least 6 of its 9 cases. In an informative cell the mode must pass every case fp16 passes
  (extra passes are fine). If no needle cell is informative for a mode's gate, the needle
  criterion FAILS: that means a better model is needed, not a waived criterion.
- **Chunked check per mode.** Each mode is judged on its own chunked-vs-unchunked pair
  against its own token count. The fp16 result (threshold 32) is recorded in the baseline
  for context and does not change another mode's verdict.
- **bf16 is a runner self-test, not a shipped gate mode.** `kv_quality_gate.sh --mode bf16`
  evaluates bf16 with the int8 thresholds (harness and needle), which it must pass
  trivially. Its chunked check is reported but not gated, because a half-precision cache
  makes every chunked run differ from single-shot (Known numerics).

## Models

Validity is checked with fp16 KV only, before any int8 run.

1. **SmolLM2-360M-Instruct Q8_0 GGUF**, local at
   `~/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf`. F32 activations,
   8K context, eager decode. Covers the GGUF/F32 path. Cell: N = 8192.
2. **SmolLM2-360M-Instruct safetensors, `--dtype bf16`** (HuggingFaceTB/SmolLM2-360M-Instruct).
   Covers the bf16 activation path, including FA2 when the gate is built with flash-attn.
   Cell: N = 8192.
3. **16K model.**
   - First choice: Qwen2.5-0.5B-Instruct, bf16 activations. It is expected to be valid after
     the RopeStyle fix (2097951).
   - Validity check: greedy fp16 completion of "The capital of France is" contains "Paris",
     AND harness fp16 PPL at N = 2048 is < 40.
   - If Qwen2.5-0.5B fails, try Qwen3-0.6B under the same check (only if the loader supports
     qwen3).
   - Otherwise the 16K cell is recorded as BLOCKED with the reason.
   - Cells: N = 8192 and N = 16384.

## Verdict vocabulary (frozen)

| Verdict | Meaning | gate exit code |
|---|---|---|
| `Verdict: PASS` | every valid cell passes, 8K and 16K | 0 |
| `Verdict: PASS (8K only), SC3 partial` | int8: every 8K cell passes, the 16K cell is BLOCKED. Recorded as a gap against SC3 / KVQ-02, never as plain PASS | 2 |
| `Verdict: PASS (8K only), SC4 partial` | k8v4: the same, as a gap against SC4 / KVQ-04 | 2 |
| `Verdict: PASS-RELAXED` | k8v4 only: passes the relaxed tier, not strict | 4 |
| `Verdict: FAIL` | anything else | 1 |

For the fp16/bf16 runner self-tests, the gate uses the int8 vocabulary.

## Known numerics (not failures)

From `.planning/debug/gguf-small-final-chunk-drift.md`:

- On GGUF models, a last prefill chunk or prefix-hit suffix of 16 tokens or fewer drifts by
  0.2-0.5 logits from single-shot, because cuBLAS uses a different SGEMM kernel for M <= 16
  (and candle's QMatMul uses mmvq for M <= 8). The q8_1 activation quantization amplifies
  this. Chunks of 17+ tokens are bit-exact with an F32 cache. The harness is lockstep (the
  same chunks for all modes) and the chunked check sizes its prompt so the last chunk is
  >= 17 tokens.
- With a BF16 (or any half-precision) KV cache, every chunked or prefix-hit run differs from
  single-shot by about 0.24-0.34 logits, because single-shot attends to the unrounded fresh
  K/V while chunked prefill reads the rounded cached context. This is expected and matches
  vLLM. It is why the chunked criterion is a token-prefix rule and not a logit tolerance.
