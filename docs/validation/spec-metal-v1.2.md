# Speculative drafting on Metal (v1.2, Phase 22-03, MSPEC-01)

- **Date:** 2026-12-23
- **Commits:**
  - Engine suites ran at 2eb8fb7.
  - Server run (a) ran at 2eb8fb7, with the verify_spec.sh changes in the working tree. They were committed unchanged as 1cd68e8.
  - Runs (b) and (c) ran at 1cd68e8.
  - The server binary is identical across all three runs: no Rust change after 2eb8fb7.
- **Branch:** v1.2-p22
- **candle pin:** lspecian/candle rev 91dc258305bed5fc26ea3ab1e61afed4532324e4
- **Machine:** Apple M4 Max, macOS 27.2.1 (26B131)
- **Model:** SmolLM2-360M-Instruct Q8_0 GGUF, sha256 `c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b`
  - verify_spec.sh word-splits `--model`, so the model directory (which contains a space) was symlinked to a scratch path without one: `$S/smollm2-360m-q8 -> ~/Library/Application Support/CrabInfer/models/smollm2-360m-q8`.
- **GPU contention:** before each `--ab` run, `pgrep -fl 'crabinfer-server|kv_quality|cargo test|cargo bench'` was empty, so no other GPU job was running. The host load average was still elevated from earlier builds (see each run's `load=` line).

**MSPEC-01 verdict: PASS.**
- Engine suites on Metal F32: 142/142 passed, with spec-on == spec-off exactly.
- Real server at `--dtype f32 --spec ngram`: 8/8 EQUAL with no near-ties. N-gram acceptance was **0.300 (108/360)**.

## Precondition: F32 verify-vs-decode drift (step 0)
`CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --locked --lib -- --ignored metal_f32_verify_vs_decode_logit_drift --nocapture`

The probe ran on the tiny_llama fixture (head 16) at F32, after a 21-token prefill. It compares the max |logit| difference against R sequential 1-row decodes, with deep KV copies.

| comparison | Metal | CPU (reference) |
|---|---|---|
| verify R=2 / 4 / 6 / 8 | 2.86e-6 / 3.81e-6 / 3.81e-6 / 3.81e-6 | 3.34e-6 / 3.40e-6 / 3.40e-6 / 3.58e-6 |
| one decode row in a mixed batch (prefill chunk 8 / 24) vs that row alone | 2.62e-6 / 2.62e-6 | 1.91e-6 / 1.91e-6 |
| R=8 K/V written, layer 0 / layer 1 | 1.43e-6 / 1.67e-6 | 2.38e-6 / 1.91e-6 |
| plain F32 matmul, rows at M=R vs M=1 (unit-scale random) | 2.9e-6 .. 1.5e-5 | 3.8e-6 .. 1.5e-5 |

**The drift is not exactly zero.** The F32 matmul result depends on the row count M: candle uses Gemv at M=1 and a GEMM at M>1 on Metal, and the CPU gemm shows the same effect. Layer 0's K/V already differ, and up to that point the only M-dependent op is the projection matmul.

**Why it is accepted (orchestrator decision, option 1):**
- The CPU drifts by the same 3-4e-6 and already passes the draft:: suites with exact equality.
- The precondition was therefore set to drift < 1e-4, the CUDA F32 figure. The probe asserts this and prints `exact=false`.
- Spec-on == spec-off can then only differ at a near-tie whose top-2 gap is about 4e-6 or less. That is 250x below GAP_TOL (1e-3).
- The engine suites still require exact same-device token equality. Cross-device and server comparisons keep the 1e-3 near-tie rule.

**Harness note:** candle's Metal `Tensor::copy()` is shallow. `MetalStorage::try_clone` returns `self.clone()`, so in-place KV writes into a "copy" alias the original. The probe deep-copies through the host instead. The issue is recorded in the phase's deferred-items.md (item 2).

## Engine suites on Metal (Task 1)
`bash scripts/metal-spec-suite.sh`, which runs `CRABINFER_TEST_DEVICE=metal CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --locked --lib -- draft:: safetensors_loader:: --test-threads=1`.

| run | result |
|---|---|
| **F32 (gate)** | `test result: ok. 142 passed; 0 failed; 3 ignored`. Prints `metal-spec-suite F32: PASS`. Two runs, 184.8 s and 37.2 s. |
| F16 (informational, `CRABINFER_TEST_DTYPE=f16`) | 141 passed, **1 failed**: `draft::verify::equivalence_tests::equivalence_prefix_preempt` panics with "no reference logprobs for this `want`". See below. Same result in both runs. |

- **F32 coverage:** this includes equivalence_randomized, equivalence_staggered_arrivals, ngram_engine_greedy_equals_off, spec_model_greedy_equals_off, the tiny_mimo MTP tests (identity, pending == fresh prefill, prefix hit, preempt, depth 2), auto switching, and the one-target-forward-per-step gates.
- **The 3 ignored tests** are the named metal_ tests below, which run through metal-local.sh.
- **No skips.** `cuda_graph_tests` is not compiled without the cuda feature, and the CUDA real-model probes are `#[ignore]`.
- **No Metal bug needed fixing.**
- **F16 failure (informational).** At F16 the spec and spec-off streams of `equivalence_prefix_preempt` differ. `assert_equiv`'s GPU tolerance path then looks up reference top-k logprobs, which this test does not record. Its near-tie policy was written for CUDA BF16 only, so this is a harness gap, not a gate failure.

Named local-only tests (`--ignored`, with `metal-local.sh` running both them and the suite):
- `metal_ngram_engine_greedy_equals_off`:
  - Metal spec == Metal off exactly, with one target forward per step.
  - ngram offered=35, accepted=3, verify=7.
  - Metal spec vs the CPU spec-off reference: **near_ties=0**.
- `metal_mtp_identity_accepts`: spec == off, MTP offered=32, accepted=32, verify=16.
- `metal_f32_verify_vs_decode_logit_drift`: see the table above.

`bash scripts/metal-local.sh` is green: 30 lib metal_ tests plus the integration binaries, then `metal-spec-suite F32: PASS`.

## Real server (Task 2)
Release `crabinfer-server`, ports 18270 and 18271. Each command was preceded by `S=$TMPDIR-scratch` and `M=$S/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf`.

```
# (a) F32, ngram
AB_RAM_TOL_MIB=4096 scripts/verify_spec.sh --bin target/release/crabinfer-server --model $M --spec ngram \
  --extra-args "--dtype f32 --max-model-len 4096" --max-tokens 128 --ab --ab-prompts all --port 18270 --out $S/spec-metal-ngram
# (b) F32, auto (the Metal default)
AB_RAM_TOL_MIB=4096 scripts/verify_spec.sh --bin target/release/crabinfer-server --model $M --spec auto \
  --extra-args "--dtype f32 --max-model-len 4096" --max-tokens 128 --ab --ab-prompts all --port 18270 --out $S/spec-metal-auto
# (c) F16 default dtype, ngram (informational)
AB_RAM_TOL_MIB=4096 scripts/verify_spec.sh --bin target/release/crabinfer-server --model $M --spec ngram \
  --extra-args "--max-model-len 4096" --max-tokens 128 --ab --ab-prompts all --port 18270 --out $S/spec-metal-f16
```

All three exited 0 with `RESULT: PASS`. No server was left running afterwards (`pgrep -fl "[c]rabinfer-server"` was empty).

Server logs:
- (a) and (b): `Serving dtype: F32` and `KV cache: mode none, data dtype F32`.
- (c): `Serving dtype: F16` and `data dtype F16`.

### (a) F32 `--spec ngram`: the MSPEC-01 gate
```
commit=2eb8fb7 load=13.76 24.78 27.23 gpu_util=n/a
wall: off(logprobs)=3.58s spec=3.32s (sequential, prefill included)
prompt=0 EQUAL tokens=26
prompt=1 EQUAL tokens=128
prompt=2 EQUAL tokens=128
prompt=3 EQUAL tokens=21
prompt=4 EQUAL tokens=128
prompt=5 EQUAL tokens=128
prompt=6 EQUAL tokens=128
prompt=7 EQUAL tokens=128
draft_tokens_offered.ngram=360
draft_tokens_accepted.ngram=108
emitted_tokens.ngram=197
drafts.ngram=90
skipped.batch_cap=0 skipped.guided_unsupported=0 skipped.logprobs=0 skipped.lookahead_alloc=0 skipped.sampling=0
verify_steps=90 verify_seconds=0.893256 graph_replays=0
acceptance.ngram=0.300
-- ab_bench: A = --spec ngram, B = --spec off  load=11.86 23.83 26.85 gpu_util=n/a
arm A: median 275.7 tok/s  (req min 183.2 max 374.6; round medians 268.7, 279.4)
arm B: median 283.4 tok/s  (req min 260.1 max 292.9; round medians 277.2, 291.6)
arm A': median 294.7 tok/s  (req min 179.8 max 376.8; round medians 309.7, 279.7)
A vs B: delta +2.8%  (A-vs-A' noise 10.9%)  -> within noise
```
- Equality: **8/8 EQUAL, no near-ties.**
- **Acceptance rate 108/360 = 0.300.**
- Tokens per verify step: emitted/verify = 197/90 = 2.19, counting the bonus token.
- 90 verify steps. 0 skipped for every reason.
- Spec vs off: 275.7 vs 283.4 tok/s, noise 10.9%, verdict "within noise".

### (b) F32 `--spec auto`
```
commit=1cd68e8 load=8.48 21.66 25.94 gpu_util=n/a
prompt=0..7 EQUAL (tokens 26, 128, 128, 21, 128, 128, 128, 128)
draft_tokens_offered.ngram=95 draft_tokens_accepted.ngram=67 emitted_tokens.ngram=89 drafts.ngram=22
switches_to.none=3 switches_to.ngram=5 verify_steps=22 (all skipped.*=0, mtp/model 0)
acceptance.ngram=0.705
-- ab_bench: A = --spec auto, B = --spec off  load=7.72 20.86 25.58 gpu_util=n/a
arm A: median 286.3 tok/s   arm B: median 282.9 tok/s   arm A': median 288.7 tok/s
A vs B: delta -1.2%  (A-vs-A' noise 4.4%)  -> within noise
```
- 8/8 EQUAL.
- Acceptance 67/95 = **0.705**. Auto switches n-gram off on low-acceptance text: 5 switches to ngram, 3 to none.
- 89/22 = 4.05 tokens per verify step.
- 286.3 vs 282.9 tok/s, "within noise" (noise 4.4%).

### (c) F16 (default dtype) `--spec ngram`, informational
```
commit=1cd68e8 load=7.03 19.86 25.11 gpu_util=n/a
prompt=0..7 EQUAL (tokens 26, 128, 128, 21, 128, 128, 128, 128)
draft_tokens_offered.ngram=360 draft_tokens_accepted.ngram=108 emitted_tokens.ngram=197 drafts.ngram=90
verify_steps=90 (all skipped.*=0)  acceptance.ngram=0.300
-- ab_bench: A = --spec ngram, B = --spec off  load=5.69 18.94 24.69 gpu_util=n/a
arm A: median 289.9 tok/s   arm B: median 275.8 tok/s   arm A': median 288.7 tok/s
A vs B: delta -4.9%  (A-vs-A' noise 11.8%)  -> within noise
```
- 8/8 EQUAL at F16 as well, so no near-ties needed reporting.
- Acceptance 0.300, the same counts as F32.
- 289.9 vs 275.8 tok/s, "within noise" (noise 11.8%).

ab_bench reports `delta = (B - A) / A`, so a negative delta means spec (A) was faster. Every A/B is within the A-vs-A' noise, so none shows a throughput difference.

Observation: `crabinfer_cuda_graphs_enabled` reads 1 on Metal, while replays and captures stay 0. The gauge appears to mirror the config flag rather than whether graphs actually run. It is cosmetic and out of scope.

## Comparison with the 3060 v1.1 n-gram result
| run | equality | ngram acceptance | tokens/verify | spec vs off tok/s | verdict |
|---|---|---|---|---|---|
| RTX 3060, CUDA, v1.1 (server default dtype, max_tokens 64) | 8/8 EQUAL | 0.812 (151/186) | 205/62 = 3.31 | 179.1 vs 172.8 | within noise (6.6%) |
| M4 Max, Metal, F32 (a), max_tokens 128 | 8/8 EQUAL | 0.300 (108/360) | 197/90 = 2.19 | 275.7 vs 283.4 | within noise (10.9%) |
| M4 Max, Metal, auto (b), max_tokens 128 | 8/8 EQUAL | 0.705 (67/95) | 89/22 = 4.05 | 286.3 vs 282.9 | within noise (4.4%) |

The runs are not directly comparable:
- The 3060 run used max_tokens 64 and the server default dtype. Here it is 128, and the longer free-text tails are where n-gram drafts get rejected, which lowers fixed-ngram acceptance.
- On both machines, n-gram speculation neither helps nor hurts SmolLM2-360M throughput measurably on this prompt mix.
