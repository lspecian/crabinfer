# int8 KV cache on Metal (Phase 22, MKV-01 / MKV-02)

`--kv int8` on Apple GPUs: kernel evidence (22-01), engine-level parity against the
CPU int8 oracle and a real-server smoke (22-02). The quality gate is 22-04: MKV-02 PASS (rule of 2026-12-20) after the F16 re-gate, see the last section.

| | |
|---|---|
| Date | 2026-12-23 |
| Branch / commit | `v1.2-p22`; kernels at 4140363 (22-01), engine wiring 4d8f8d9, engine tests 8a5cbb7, smoke run on 8a5cbb7 + the smoke script |
| candle pin | `lspecian/candle` rev `91dc258305bed5fc26ea3ab1e61afed4532324e4` |
| Machine | Apple M4 Max, 128 GB unified memory, macOS 27.2.1; Metal working set 107.52 GiB (`recommendedMaxWorkingSetSize` 115448725504 bytes, from `crabinfer_gpu_working_set_bytes`) |
| Model | SmolLM2-360M-Instruct Q8_0 GGUF (llama arch, head 64, 5 KV heads, 32 layers), sha256 `c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b` |
| GPU state | Shared with other executors (possible MoE runs in the main checkout). Every timing below is contended. |

## What changed in 22-02

- `engine_loop::kv_quant_device_rule(mode, KvDeviceKind)`: int8 is allowed on CPU, CUDA and
  Metal; k8v4 on CPU and CUDA only. On Metal, k8v4 fails at startup with
  `--kv k8v4 is not implemented on Metal (only int8 KV has Metal kernels); use --kv int8 or a float KV mode`.
- int8 stays opt-in. `--kv auto` and `--kv fp16` resolve to float KV (`KvQuantMode::None`),
  and the Metal auto serving dtype stays F16. Unit tests `kv_quant_device_rule_table` and
  `kv_quant_stays_opt_in_on_metal_defaults` check this, and smoke check 4 checks it on the real server.

## Server smoke (`scripts/metal-kv-int8-smoke.sh`)

Commands:

```
cargo build --release -p crabinfer-server --locked
set -o pipefail
bash scripts/metal-kv-int8-smoke.sh --bin target/release/crabinfer-server 2>&1 | tee "$TMPDIR/kv-int8-smoke.log"
! grep -q 'result=FAIL' "$TMPDIR/kv-int8-smoke.log"
```

The script starts one server at a time on port 18170 (`--port` changes it) and always kills it.
At the end it checks with `pgrep` that no server is left running. Each server is
`crabinfer-server --serving --model <gguf> --port 18170 <flags>`.

Check lines (second full run, release build):

```
check=int8_f32 result=PASS ratio=1.88x gauge=int8 bytes_per_block=348160 paris=yes long_http=200 long_prompt_tokens=699 concurrent_ok=4/4
check=int8_f16_default result=PASS f16_auto_log=2 ratio=1.88x paris=yes
check=blocks_ratio result=PASS pin_bytes=268435456 fp16_blocks=409 int8_blocks=771 ratio=1.885x gpu_allocated_le_working_set=1
check=default_is_float result=PASS default: core_mode=none budget_kv_mode=fp16 gauge=fp16; auto: core_mode=none budget_kv_mode=fp16 gauge=fp16;
check=k8v4_refused result=PASS exit=1 seconds=0 message="Failed to start serving engine (llama): --kv k8v4 is not implemented on Metal (only int8 KV has Metal kernels); use --kv int8 or a float KV mode"
check=int8_vs_fp16_answer result=INFO identical=4/4
summary: fails=0
```

The first full run also had 0 FAILs. In that run the long prompt was 909 tokens, and the
script was then trimmed to the planned ~700.

### Details

1. **int8_f32** (`--kv int8 --dtype f32 --max-num-batched-tokens 256`):
   - Startup: `KV cache: mode int8, data dtype U8, 348160 bytes/block (1.88x vs fp16)`.
   - `KV budget: source=metal-working-set total=107.52GB fraction=0.90 used_now=0.54GB reserve=0.27GB kv=10.62GB workers=1 blocks_per_worker=32768 bytes_per_block=348160 kv_mode=int8`
     (the pool is capped at 32768 blocks).
   - `/metrics`: `crabinfer_kv_cache_dtype{dtype="int8"} 1` and `crabinfer_kv_bytes_per_block 348160`.
   - Greedy `/v1/completions` "The capital of France is" (16 tokens, temperature 0) returned `" Paris.\n\nParis is the capital of France.\n\nParis is the"`.
   - A 699-token prompt (`usage.prompt_tokens`) at a 256-token step budget, so the prefill ran in
     3 chunks over the int8 context through `gather_kv_quant`, returned HTTP 200 with non-empty
     text. SmolLM2-360M only repeats the notes back; this check is about serving, not quality.
   - 4 concurrent completions: 4/4 HTTP 200 with a finish reason.
2. **int8_f16_default** (`--kv int8`, no `--dtype`): `Auto-selecting serving dtype: F16` is in the
   log, KV is int8 (1.88x), and the answer is the same Paris text.
3. **blocks_ratio** (`--kv-cache-memory-bytes 268435456 --dtype f32`):

   | `--kv` | bytes/block | blocks_per_worker | `crabinfer_gpu_allocated_bytes` |
   |---|---|---|---|
   | fp16 | 655360 | 409 | 854163456 |
   | int8 | 348160 | 771 | 866811904 |

   The int8/fp16 ratio is **1.885x**. Both allocations are far below the 115448725504-byte working set.
   bytes/block: fp16 is 32 layers x 2 (K,V) x 5 heads x 64 dims x 16 tokens x 2 B = 655360.
   int8 is 32 x 5 x 16 x (2 x 64 B codes + 2 x 4 B f32 scales) = 348160.
4. **default_is_float**: with no `--kv` and with `--kv auto`, the log shows `KV cache: mode none, data dtype F16, 655360 bytes/block (1.00x vs fp16)` and `kv_mode=fp16`, and the gauge is `dtype="fp16"`.
5. **k8v4_refused**: `--kv k8v4 --dtype f32` exits 1 in under a second with the message above, which names Metal and `--kv int8`. The server lib is unchanged; the message comes from the core `build_engine` error.
6. **int8_vs_fp16_answer** (informational, `--dtype f32`, pinned budget):

   | prompt | fp16 KV | int8 KV |
   |---|---|---|
   | The capital of France is | " Paris.\n\nParis is the capital of France.\n\nParis is the" | same |
   | 1, 2, 3, 4, | " 5, 6, 7, 8, 9, " | same |
   | The largest planet in the solar system is | " Jupiter, with a diameter of approximately 142,984 kilometers" | same |
   | Water boils at a temperature of | " 212 degrees Fahrenheit, which is the boiling point of water." | same |

   All 4 are identical. That is not a quality claim, because int8 is lossy; see 22-04.

## Engine level (22-02, `tiny_llama.rs::int8_metal_tests`)

Command: `CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --locked --lib -- --ignored int8_metal_tests --test-threads=1 --nocapture`.
Result: 6 passed in 28.3 s (contended). Every test holds `int8::lock()`.

- **metal_tiny_llama_int8_matches_cpu_int8**: prefill + 4 decode steps in F32, Metal int8 vs CPU int8, max |dlogit|:

  | fixture | plain | K-bias smoothing |
  |---|---|---|
  | head 16 (4q/2kv), uses 22-01's H16 | 4.29e-6 | 8.58e-6 |
  | head 64 (4q/2kv) | 1.03e-5 | 1.24e-5 |
  | head 256, 16q/2kv (GQA 8) | 3.23e-3 | 2.23e-3 |

  All are within the 1e-2 bound. The head-256 fixture has hidden size 4096 and so much larger
  logits. Its error is consistent with an occasional one-code difference in a quantized K/V
  entry, caused by projection-matmul differences between the GPU and the CPU before quantization.
  The quantizer itself is bit-exact (22-01).
- **metal_tiny_llama_int8_chunked_matches_single_shot**: 70 tokens in chunks of 16 vs a single
  shot. Last-position cosine is 0.999926 and the minimum is 0.999698. `KV_QUANT_MULTI_ROW_CALLS`
  stayed flat for the single shot and rose by 8 for the chunked run, so the int8 context gather
  ran on Metal. Chunked Metal vs chunked CPU int8 max |dlogit| is 7.87e-6.
- **metal_int8_engine_greedy_matches_cpu** (F32, greedy). Same-device comparisons are exact.
  Cross-device comparisons use the near-tie rule: a divergence is exempt only if the CPU top-2
  logit gap is below 1e-3.
  - (a) 5 prompts of 3/12/21/33/40 tokens, step budget 32 (chunked prefill), 24 tokens each, head 16 and head 64: Metal == CPU, near_ties=0.
  - (b) Prefix-cache hit (48 shared tokens, 2 sequential prompts): `prefix_cache_hit_tokens` = 48, Metal hot == Metal cold, Metal == CPU, near_ties=0.
  - (c) Recompute preemption, 5 prompts of 24..32 tokens with 40 new tokens: an 8-block pool (24 needed) had **24 preemptions**. Small pool == large pool (0 preemptions) on Metal, and Metal == CPU, near_ties=0.
  - **Total near_ties=0.**
- **metal_int8_engine_f16_default_deterministic** (`ServingDType::Auto` -> F16, int8 KV):
  10 batches on one engine were identical, with no Error and 0 non-finite logits. The first 4
  tokens agreed with CPU int8 F32 in 20/20 positions.
- **metal_int8_with_ngram_draft**: int8 + `SpecMode::Fixed(Ngram)` == int8 without drafting.
  There were 3 verify steps and 6 quant multi-row calls (>= 3 x 2 layers), so the verify rows
  went through `paged_attention_quant`.
- **metal_engine_k8v4_refused**: `EngineHandle::start` on Metal with `KVCacheDType::K8V4` (head 64) errors with the Metal / `--kv int8` message.

The whole Metal suite (`CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --locked --tests -- --ignored metal_`)
is green: 27 lib metal tests (22-01's 11 `metal_int8_*`, the 10 metal_engine tests, the 6 above)
plus the `metal_gather_kv`, `metal_paged_attention` and `metal_probe` integration binaries.

## Kernel evidence (22-01, recorded in 22-01-SUMMARY)

- Write, gather and copy_blocks are bit-exact against `kv_quant_ref.rs` in F32 and F16, for
  D 16/64/128/256 with smoothing off and on. There are **0 code mismatches and 0 scale bit
  differences**, including NaN/Inf, values above 65504, ties to even and subnormals. The
  subnormal cases needed an emulated gradual-underflow path, because Apple GPUs flush
  subnormal operands.
- Decode attention max diff vs CPU is **F32 1.30e-5 and F16 1.24e-4** over 144 cases (tolerances 2e-3 / 2e-2). At ctx 9000 it is F32 1.25e-5 and F16 1.22e-4. There is no context ceiling. Results are bit-identical run to run under concurrent GPU load.
- **Performance (contended GPU, informational):** (32 heads, 8 KV heads, D 128), 1 sequence,
  ctx 8192, F16: **int8 decode 2.56 ms vs float V2 1.54 ms, about 1.66x slower.**
  - The cause: the int8 decode kernel is a single pass with one threadgroup per head (32
    threadgroups) and does not partition the context. Float V2 splits ctx 8192 into 16
    partitions and so occupies the GPU far better.
  - Fix: a partitioned (V2-style) int8 decode kernel, recorded as a follow-up in
    `.planning/phases/22-metal-int8-kv-spec/deferred-items.md`.
  - Correctness does not depend on it. int8's benefit on Metal today is capacity (1.885x the
    blocks for the same budget), not decode speed at long context.

## Quality gate (22-04)

**Current result: `MKV-02: PASS (rule of 2026-12-20)`, from the F16 re-gate below.** The first run,
at BF16 activations, did not meet MKV-02. It is kept as history after the re-gate.

### Re-gate at F16 activations (after the MTL-03 loader fix)

**Decision (owner, 2026-12-23): option 2.** Phase 20 (MTL-03) already decided that Metal serves
F16 and refuses BF16. The loader kept BF16-on-disk weights as BF16 anyway, while the engine
logged `Serving dtype: F16`, so this was a Phase 20 bug, not a new policy.

**Fix (c2e20d5).** On Metal, `safetensors_loader::load_tensor` now casts a BF16 weight requested
as F16 to F16. The cast runs on the host copy and is exact inside the F16 range. A weight that
overflows F16 is an error naming `--dtype f32`. CPU and CUDA keep the old rule (no BF16<->F16
cross-cast). QKV biases follow the projection compute dtype, so they become F16 too. The 5e6e33a
BF16 widening in the Metal int8 wrappers stays as a defensive path.

New tests (the full Metal suite passes, `--ignored metal_`: 33 tests):
- `metal_bf16_checkpoint_serves_f16`: a BF16 checkpoint (k-bias fixture) served at F16 gives logits
  bit-identical to the same values stored as F16, with fp16 and int8 KV, and different from real
  BF16 compute (5248 differing logits).
- `metal_load_tensor_casts_bf16_to_f16`: the cast, the F16->BF16 no-op, and the overflow refusal.

**F16 sanity (before the re-gate).** fp16-KV reference PPL at N = 2048 on Metal:

| Model | F16 (new) | F32 | BF16 (old) |
|---|---|---|---|
| Qwen2.5-0.5B | 10.7124 | 10.7113 | 10.727 |
| SmolLM2-360M-st | 8.6731 | 8.6738 | 8.655 |

- No inf or NaN; the largest weight magnitude is 214 (Qwen) and 7.47 (SmolLM2).
- The server (no `--dtype`, so auto F16) answers " Paris. ..." for both models, with fp16 KV and with int8 KV.
- Both servers log `Serving dtype: F16`, and there are 0 "skipping cross-cast" lines (224 and 168 before the fix).

**Noise floor.** As before, the bf16-vs-fp16 noise floor is measured by the CPU harness at the Metal
activation dtype. The CPU path is unchanged by the fix and would still compute a BF16 checkpoint
in BF16, which is unhealthy at long context (deferred item 3). So the CPU NF for the two
safetensors models ran on F16 copies of the checkpoints: an exact BF16->F16 conversion, through
the new `KVQ_NF_MODEL_<NAME>` override (6181fd0). The CPU F16 references are healthy: their
PPL is within 0.4% of Metal (table). The GGUF NF (F32) is reused from the first run. Every cell
passes the plain limits as well, so the NF decides no cell.

Commands (binaries 6181fd0, features `metal`, corpus 97fc76e26ea50992; fresh validity and fp16
needle baselines in the new parent dir `~/.crabinfer/kvq-metal-f16`):

```
export KVQ_MODEL_SMOLLM2_GGUF=".../SmolLM2-360M-Instruct-Q8_0.gguf" KVQ_CORPUS="$HOME/.crabinfer/kvq-metal/corpus.txt" \
       KVQ_NF_MODEL_SMOLLM2_ST=$HOME/.crabinfer/models/smollm2-360m-instruct-st-f16 \
       KVQ_NF_MODEL_QWEN2_5_0_5B=$HOME/.crabinfer/models/qwen2.5-0.5b-instruct-f16
# (validity ran in a first full invocation, which was stopped when another session's Metal
#  tests started; the CPU NF cells were then run with the gate's harness binary into the out dir,
#  with the gate's .meta, and reused)
KVQ_DEVICE=metal scripts/kv_quality_gate.sh --mode int8 --skip-build --only needle,chunked --out-dir ~/.crabinfer/kvq-metal-f16/int8
KVQ_DEVICE=metal scripts/kv_quality_gate.sh --mode fp16 --skip-build --only chunked --port 18096 --out-dir ~/.crabinfer/kvq-metal-f16/fp16
KVQ_DEVICE=metal KVQ_NF_SOURCE=cpu scripts/kv_quality_gate.sh --mode int8 --skip-build --only harness --out-dir ~/.crabinfer/kvq-metal-f16/int8
```

The last invocation evaluates every artifact in the out dir (harness, needle, chunked). Its
`gate-result.json` is the result of record.

| Cell | NF source | CPU fp16 ref PPL (Metal) | NF_ppl | NF_disagree | NF_kl | PPL limit | top-1 limit | KL limit |
|---|---|---|---|---|---|---|---|---|
| smollm2-gguf / 8192 | cpu bf16 vs fp16, F32, commit 246254e, GGUF | 4.3980 (4.3898) | 2.10e-04 | 0.02134 | 2.14e-03 | 0.005 | 0.97 | 0.01 |
| smollm2-st / 8192 | cpu bf16 vs fp16, F16, commit 6181fd0, smollm2-360m-instruct-st-f16 | 4.3988 (4.3876) | 2.33e-04 | 0.01158 | 6.77e-04 | 0.005 | 0.97 | 0.01 |
| qwen2.5-0.5b / 8192 | cpu bf16 vs fp16, F16, commit 6181fd0, qwen2.5-0.5b-instruct-f16 | 3.9205 (3.9129) | 5.89e-04 | 0.01297 | 8.77e-04 | 0.005 | 0.97 | 0.01 |
| qwen2.5-0.5b / 16384 | cpu bf16 vs fp16, F16, commit 6181fd0, qwen2.5-0.5b-instruct-f16 | 2.9054 (2.8945) | 9.11e-06 | 0.00924 | 6.82e-04 | 0.005 | 0.97227 | 0.01 |

| Model | N | ppl_ref | ppl_int8 | PPL rel delta (limit) | top-1 (limit) | mean KL (limit) | p99 dlogit | needle fp16 / int8 | chunked int8 (>= 32) | chunked fp16 control | Cell (gate) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 4.3898 | 4.3966 | 0.00155 (0.005) PASS | 0.98912 (0.97) PASS | 0.00045 (0.01) PASS | 0.547 | 9/9 / 9/9 PASS | 11/64 FAIL | 64/64 PASS | FAIL (chunked only) |
| smollm2-st | 8192 | 4.3876 | 4.3906 | 0.00069 (0.005) PASS | 0.99051 (0.97) PASS | 0.00045 (0.01) PASS | 0.542 | 8/9 / 9/9 PASS | 11/64 FAIL | 64/64 PASS | FAIL (chunked only) |
| qwen2.5-0.5b | 8192 | 3.9129 | 3.9135 | 0.00016 (0.005) PASS | 0.98717 (0.97) PASS | 0.00110 (0.01) PASS | 1.001 | 9/9 / 9/9 PASS | 29/64 FAIL | 64/64 PASS | FAIL (chunked only) |
| qwen2.5-0.5b | 16384 | 2.8945 | 2.8957 | 0.00042 (0.005) PASS | 0.98965 (0.97227) PASS | 0.00090 (0.01) PASS | 0.923 | 6/9 / 6/9 PASS | n/a | n/a | PASS |

- Validity: Qwen2.5-0.5B is VALID (" Paris. It is the largest city in Europe...", fp16 PPL at 2048 = 10.712).
- Needle: every cell is informative, and int8 passes every case fp16 passes (no misses).
- Qwen top-1 at 8K is now 0.98717, against the BF16 run's 0.97796 and the 3060's 0.98451. It is
  above the plain 0.98 limit as well as the effective 0.97.
- K smoothing (server log): Qwen `KV K smoothing: 24/24 layers (source Calib, alpha 0.75, max factor 18.7)`
  (harness max_factor 18.68); SmolLM2 (both) `0/32 layers (source Calib, alpha 0.75, max factor 1.0)`.
  No `CRABINFER_KV_SMOOTH*` was set.

**Chunked, under the 2026-12-20 rule.** Every int8 failure has its fp16 control at 64/64 on the
same model, so chunking itself is exact on Metal at F16:

| Model | int8 prefix | first divergence | single-shot top-2 (gap, nats) | chunked top-2 (gap) | fp16 control | vs 3060 range 0.03-0.09 |
|---|---|---|---|---|---|---|
| smollm2-gguf | 11/64 | token 11 | ' understand' -2.8384 / ' properly' -2.8590 (0.021) | ' build' -2.8274 / ' properly' -2.8697 (0.042) | 64/64 | below (3060 also gave 11/64) |
| smollm2-st | 11/64 | token 11 | ' build' -2.8327 / ' understand' -2.8606 (0.028) | ' understand' -2.8179 / ' properly' -2.8717 (0.054) | 64/64 | just below |
| qwen2.5-0.5b | 29/64 | token 29 | ' Swift' -1.5432 / ' development' -1.6395 (0.096) | ' development' -1.6385 / ' Swift' -1.6512 (0.013) | 64/64 | just above |

All three are recorded as the documented known limit of quantized KV. Two gaps fall slightly
below the 3060's range and one slightly above; the rule records them regardless. These are
near-ties of 0.02-0.10 nats where single-shot prefill attends to the unrounded K/V and chunked
prefill reads the int8 cache.

**Gate verdicts (verbatim):**

```
# int8 gate, evaluation of record (--only harness over the full out dir), binaries 6181fd0
Verdict: FAIL
exit=1
# fp16 chunked control (--only chunked; the FAIL covers the not-run harness rows; chunked 64/64 on all three)
Verdict: FAIL
exit=1
```

The gate's FAIL is the chunked criterion only (gated, frozen at >= 32). That is the same
situation as the 3060 HEAD re-run, which the owner accepted on 2026-12-20. All other checks pass.

MKV-02: PASS (rule of 2026-12-20)

**Comparison with the 3060 int8 record (same corpus):**

| Model | N | PPL delta 3060 / Metal F16 | top-1 3060 / Metal F16 | KL 3060 / Metal F16 | needle int8 3060 / Metal | chunked int8 3060 / Metal |
|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 0.00092 / 0.00155 | 0.97405 / 0.98912 | 0.00275 / 0.00045 | 9/9 / 9/9 | 11/64 / 11/64 |
| smollm2-st | 8192 | 0.00114 / 0.00069 | 0.98200 / 0.99051 | 0.00125 / 0.00045 | 8/9 / 9/9 | 1/64 / 11/64 |
| qwen2.5-0.5b | 8192 | -0.00043 / 0.00016 | 0.98451 / 0.98717 | 0.00190 / 0.00110 | 9/9 / 9/9 | SKIPPED / 29/64 |
| qwen2.5-0.5b | 16384 | -0.00001 / 0.00042 | 0.98763 / 0.98965 | 0.00156 / 0.00090 | 8/9 / 6/9 (fp16 6/9) | n/a |

The 3060 ran BF16 activations with FA2; Metal now runs F16. Decode throughput (GGUF F32, about
8x slower with int8 at 8K) and the opt-in confirmation are unchanged, see below.

Artifacts: `~/.crabinfer/kvq-metal-f16/{int8,fp16}/gate-result.json`, `int8-gate.log`,
`int8-gate-needle-chunked.log`, `fp16-gate.log`, `f16check` (in `~/.crabinfer/kvq-metal/`).

### History: first gate at BF16 activations (02b1162, superseded)


**Result: MKV-02 is not met.** One gated harness check fails: Qwen2.5-0.5B at N = 8192, top-1
agreement 0.97796 against the frozen 0.98. Every other validity, harness and needle check passes.
The failure comes with BF16 activations on Metal. At F32 activations the same cell passes on
Metal (0.98856) and on the CPU (0.98730, the same int8 scheme with bit-exact codes). The decision
is the owner's (see "Owner decision needed" below).

| | |
|---|---|
| Date | 2026-12-23 |
| Gate binaries | d618422 (`bin/commit`), features `metal` (`bin/features`), release, LTO off, codegen-units 16. Every harness JSON records `git_commit` d618422. |
| Fixes made during 22-04 | 5e6e33a (Metal int8 accepts BF16 activations, see below), d618422 (NF reuse across Metal-only rebuilds). The kernels, quantization scheme, smoothing and thresholds are unchanged. |
| Thresholds | `docs/validation/kv-quality-thresholds.json` version 1, frozen in b7c928b. `git diff 6e2634a -- docs/validation/kv-quality.md docs/validation/kv-quality-thresholds.json` is empty. |
| Corpus | `~/.crabinfer/kvq-metal/corpus.txt`, sha256 prefix **97fc76e26ea50992**. It was rebuilt by `kv_needle.py --write-corpus` from a detached worktree at **20bc68a** (the first candidate), and it matches the 13-05 corpus. Every 3060 comparison below is on the same corpus. |
| Models | SmolLM2-360M-Instruct Q8_0 GGUF (`Application Support/CrabInfer/models/smollm2-360m-q8`); SmolLM2-360M-Instruct safetensors (HF `HuggingFaceTB/SmolLM2-360M-Instruct`, revision a10cc1512eabd3dde888204e902eca88bddb4951); Qwen2.5-0.5B-Instruct (HF `Qwen/Qwen2.5-0.5B-Instruct`, revision 7ae557604adf67be50417f59c2c2f167def9a775). |
| Machine | Apple M4 Max, 128 GB, macOS 27.2.1. No other GPU job ran during the gate. The CPU was shared with the background CPU noise-floor runs and, at times, a cargo build from another executor. Timings are labelled. |

Commands (from the worktree root):

```
export KVQ_MODEL_SMOLLM2_GGUF="/Users/lspecian/Library/Application Support/CrabInfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf" \
       KVQ_CORPUS="$HOME/.crabinfer/kvq-metal/corpus.txt" CARGO_PROFILE_RELEASE_LTO=off
KVQ_DEVICE=metal KVQ_NF_SOURCE=cpu scripts/kv_quality_gate.sh --mode int8 --out-dir $HOME/.crabinfer/kvq-metal/int8
KVQ_DEVICE=metal scripts/kv_quality_gate.sh --mode fp16 --only chunked --port 18096 --out-dir $HOME/.crabinfer/kvq-metal/fp16
```

#### Activation dtype on Metal: BF16, not F16

The plan assumed that the safetensors models run at F16 on Metal. They run at **BF16**. Both
checkpoints are BF16 on disk, and `safetensors_loader::load_tensor` keeps a BF16 tensor as BF16
when F16 is requested ("already BF16 on disk; skipping cross-cast to F16", 224 lines for SmolLM2
and 168 for Qwen in the needle server logs). The server still logs `Serving dtype: F16`
(deferred-items.md item 4). The 3060 ran these models at BF16 too, so the activation dtype matches
the record of record. The harness and the CPU NF were invoked with `--dtype f16` and got the same
BF16 weights.

**Bug found and fixed (5e6e33a).** The Metal int8 kernels were F32/F16 only. With a BF16 checkpoint,
`--kv int8` started normally and then failed every forward pass with
`reshape_and_cache_quant: unsupported dtype BF16 on Metal (F32/F16 only)`, which the server returned as HTTP 500.
22-02's smoke used only the GGUF model, so it did not catch this. The first gate run (246254e) hit
it in the harness, needle and chunked steps for SmolLM2-st and Qwen. That run was stopped and is
kept as `~/.crabinfer/kvq-metal/int8-run1-aborted{,.log}`.

The fix lives in the Metal wrappers (`metal_kv_quant.rs`), and the shaders are unchanged:
- a BF16 key/value is widened to F32 before the write (exact), so the codes and scales equal the
  CPU reference over the same BF16 values;
- a BF16 gather dequantizes in F32 and then rounds;
- a BF16 decode runs the F32 kernel and rounds into the output.

New test `metal_int8_bf16_activations`: 0 code and 0 scale mismatches, gather bit-exact, decode max
diff 9.8e-4 (bound 2e-2). The whole `metal_int8_` suite (15 tests) passes.

#### Noise floor (CPU harness, `KVQ_NF_SOURCE=cpu`)

BF16 KV is refused on Metal, so for each cell the gate ran
`kv_quality --device cpu --dtype <same as Metal> --ref fp16 --modes bf16 --n N --corpus <same>`
and merged its `modes.bf16` into the Metal harness JSON before evaluation. The formula is
unchanged. `gate-result.json` records `device` and `noise_floor_source` per cell.

| Cell | NF source (from gate-result.json) | CPU fp16 ref PPL (Metal ref) | NF_ppl | NF_disagree | NF_kl | PPL limit | top-1 limit | KL limit |
|---|---|---|---|---|---|---|---|---|
| smollm2-gguf / 8192 | cpu harness bf16 vs fp16, dtype f32, N 8192, corpus 97fc76e26ea50992, commit 246254e, file harness-nf-smollm2-gguf-8192.json | 4.3980 (4.3898) | 2.10e-04 | 0.02134 | 2.14e-03 | 0.005 | 0.97 | 0.01 |
| smollm2-st / 8192 | cpu harness bf16 vs fp16, dtype f16, N 8192, corpus 97fc76e26ea50992, commit d618422, file harness-nf-smollm2-st-8192.json | 246.2053 (4.3879) | 2.25e-03 | 0.03334 | 1.88e-03 | 0.0067496 | 0.97 | 0.01 |
| qwen2.5-0.5b / 8192 | cpu harness bf16 vs fp16, dtype f16, N 8192, corpus 97fc76e26ea50992, commit d618422, file harness-nf-qwen2.5-0.5b-8192.json | 4.0900 (3.9158) | 8.21e-06 | 0.00000 | 5.30e-06 | 0.005 | 0.98 | 0.01 |
| qwen2.5-0.5b / 16384 | cpu harness bf16 vs fp16, dtype f16, N 16384, corpus 97fc76e26ea50992, commit d618422, file harness-nf-qwen2.5-0.5b-16384.json | 3.0317 (2.8964) | 1.68e-05 | 0.00007 | 1.12e-05 | 0.005 | 0.98 | 0.01 |

**Caveat: the CPU BF16 reference is unhealthy for the BF16 checkpoints.** The CPU fp16 reference PPL
for SmolLM2-st at 8K is 246.2, against 4.388 on Metal and 4.390 on the 3060. Qwen is 4.090 at 8K (Metal 3.916, 3060 3.915) and 3.032 at 16K (Metal 2.896). At N = 2048 SmolLM2-st gives CPU BF16 9.53, CPU F32 8.67 and Metal BF16 8.66,
so the CPU BF16 path drifts with context (deferred-items.md item 3). The F32 GGUF cell is healthy
(4.398 vs 4.390). With F32 activations the CPU is healthy for SmolLM2-st (ref 4.3882) and gives NF_ppl 1.9e-4, NF_disagree 0.00446 and NF_kl 5.4e-5. CPU-F32 int8 on the same cell gives 0.00014 / 0.98912 / 0.00046.

The NF does not decide any cell: every cell except Qwen 8K passes the plain limits, and an NF can
only loosen them. Qwen 8K's CPU NF_disagree is 0, so its top-1 limit is the plain 0.98. That is the
same limit the 3060 NF gave (0.00000) and the same as a CPU-F32 NF would give (NF_disagree 0.00335,
limit min(0.98, 0.98995) = 0.98).

#### Per-cell results (Metal int8, gate-result.json)

| Model | N | ppl_ref (fp16) | ppl_int8 | PPL rel delta (limit) | top-1 (limit) | mean KL (limit) | p99 abs dlogit | needle fp16 / int8 | chunked prefix int8 (>= 32) | chunked fp16 control | Cell |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 4.3898 | 4.3966 | 0.00155 (0.005) PASS | 0.98912 (0.97) PASS | 0.00045 (0.01) PASS | 0.547 | 9/9 / 9/9 PASS | 11 (lens 64/64) FAIL | 64 (lens 64/64) PASS | FAIL |
| smollm2-st | 8192 | 4.3879 | 4.3932 | 0.00120 (0.0067496) PASS | 0.98172 (0.97) PASS | 0.00137 (0.01) PASS | 0.915 | 8/9 / 9/9 PASS | 1 (lens 64/64) FAIL | 1 (lens 64/64) FAIL | FAIL |
| qwen2.5-0.5b | 8192 | 3.9158 | 3.9224 | 0.00168 (0.005) PASS | 0.97796 (0.98) **FAIL** | 0.00332 (0.01) PASS | 1.599 | 9/9 / 9/9 PASS | 13 (lens 64/64) FAIL | 64 (lens 64/64) PASS | FAIL |
| qwen2.5-0.5b | 16384 | 2.8964 | 2.8992 | 0.00096 (0.005) PASS | 0.98379 (0.98) PASS | 0.00286 (0.01) PASS | 1.453 | 7/9 / 9/9 PASS | n/a | n/a | PASS |

- Needle: fp16 misses SmolLM2-st 7.8K seed 1 at depth 10%, and Qwen 15.8K seed 1 at depths 10% and 90%. int8 passes all 9 in every cell, so it passes every case fp16 passes. All 4 cells are informative.
- Validity: Qwen2.5-0.5B is VALID (greedy " Paris. It is the largest city...", fp16 PPL at 2048 = 10.727; the 3060 gave 10.70).
- K smoothing (server `KV K smoothing:` log lines, needle and chunked servers, and the harness):
  - smollm2-gguf: `KV K smoothing: 0/32 layers (source Calib, alpha 0.75, max factor 1.0)`
  - smollm2-st: `KV K smoothing: 0/32 layers (source Calib, alpha 0.75, max factor 1.0)`
  - qwen2.5-0.5b: `KV K smoothing: 24/24 layers (source Calib, alpha 0.75, max factor 18.6)`. Harness: 311 calibration tokens, max_factor 18.60. The 3060 gave 18.65.
  - No `CRABINFER_KV_SMOOTH*` variable was set.

#### Chunked vs single-shot (2026-12-20 rule)

The first divergent token and the top-2 logprob gap there come from the arms' logprobs (`logs/chunked-<model>-<kv>/{a,b}.out`):

| Model | int8 prefix | first divergence | single-shot top-2 (gap, nats) | chunked top-2 (gap) | fp16 control | classification |
|---|---|---|---|---|---|---|
| smollm2-gguf | 11/64 | token 11 | ' understand' -2.8384 / ' properly' -2.8590 (**0.021**) | ' build' -2.8274 / ' properly' -2.8697 (0.042) | 64/64 | known limit. The 3060 gave the same 11/64. The gap is **below** the 3060 range of 0.03-0.09. |
| smollm2-st | 1/64 | token 1 | ' doc' -1.4156 / ' provided' -1.4640 (0.048) | ' provided' -1.3917 / ' doc' -1.4814 (0.090) | **1/64 (fails)** | cannot be classified as the known limit, because the fp16 control fails on the same model (see below). The 3060 gave 1/64 at token 2, ' doc' vs ' provided'. |
| qwen2.5-0.5b | 13/64 | token 13 | ' project' -0.9376 / ' SDK' -1.0877 (**0.150**) | ' SDK' -0.9507 / ' project' -1.0321 (0.081) | 64/64 | known limit, gap **above** the 3060 range. The 3060 skipped this check (6 GB OOM); it runs on Metal. |

**fp16 control on SmolLM2-st (BF16 activations) fails.** fp16 KV, chunked (512) vs single-shot,
diverges at token 1. The single-shot top-2 is ' doc' -1.3743 / ' provided' -1.4814 (gap 0.107); chunked
is ' provided' -1.4389 / ' doc' -1.4833 (gap 0.044). It is deterministic: the run-1 binaries, the d618422
binaries and a direct replay all give 1/64. Diagnosis, same request, same server binary:
- `--dtype f32` (weights widened exactly, F32 activations) with fp16 KV: **64/64 identical**;
- `--dtype f32` with int8 KV: divergence at token 11, single-shot gap 0.0037 nats (' build' / ' understand'), the known-limit pattern.

So chunking is exact on Metal at F32. At BF16 the tiled-SDPA and matmul results depend on the
batch/tile shape, and that flips a near-tie with no quantization involved (deferred-items.md item 6).
Under the plan's rule ("a chunked failure with the fp16 control also failing is a Metal chunking bug"),
the smollm2-st chunked failure is not covered by the known-limit rule.

#### Qwen 8K top-1: int8 itself or Metal?

The plan's rule (a): rerun the failing cell's int8 mode on the CPU with the same scheme (bit-exact codes, 22-01).

| Qwen2.5-0.5B, N 8192 | activations | fp16 ref PPL | PPL rel delta | top-1 | mean KL | p99 dlogit |
|---|---|---|---|---|---|---|
| Metal int8 (gate cell) | BF16 | 3.9158 | 0.00168 | **0.97796** | 0.00332 | 1.599 |
| CPU int8 | BF16 (CPU BF16 path, unhealthy reference) | 4.0900 | 0.00040 | 0.97559 | 0.00422 | 1.684 |
| Metal int8 | F32 | 3.9128 | 0.00037 | 0.98856 | 0.00100 | 0.946 |
| CPU int8 | F32 | 3.9129 | 0.00008 | 0.98730 | 0.00099 | 0.940 |
| 3060 int8, record of record (FA2) | BF16 | 3.9145 | -0.00043 | 0.98451 | 0.00190 | 1.161 |

Qwen 16K at F32 on Metal: PPL delta 0.00066, top-1 0.99121, KL 0.00081.

Reading: the int8 scheme passes this cell at F32 on both devices, and Metal matches the CPU there
(0.98856 vs 0.98730). At BF16 the Metal result is worse than the 3060 (0.97796 vs 0.98451). The CPU
cannot serve as a BF16 referee, because its BF16 path is itself off (PPL 4.09). The shortfall
appears when int8 KV meets BF16 compute on Metal: the BF16 dequantized gather, and BF16 SDPA and
softmax over a perturbed cache. The int8 codes are not the cause. They are bit-exact with the CPU
in BF16 too (`metal_int8_bf16_activations`).

#### Gate verdicts (verbatim)

```
# int8 gate (KVQ_DEVICE=metal KVQ_NF_SOURCE=cpu --mode int8), binaries d618422
Verdict: FAIL
exit=1
# fp16 chunked control (KVQ_DEVICE=metal --mode fp16 --only chunked), binaries d618422
# (FAIL here also covers the "harness missing" rows, since --only chunked runs no harness;
#  the control's chunked checks: smollm2-gguf 64/64 PASS, smollm2-st 1/64 FAIL, qwen2.5-0.5b 64/64 PASS)
Verdict: FAIL
exit=1
```

BF16 run result (superseded by the F16 re-gate above): MKV-02 NOT MET (Qwen2.5-0.5B N=8192 top-1 agreement 0.97796 < 0.98 with BF16 activations on Metal; smollm2-st chunked fails with its fp16 control also failing; rule of 2026-12-20 not satisfiable as written)

#### Owner decision (taken 2026-12-23: option 2)

Options considered at the time:
1. **Scope Metal int8 to F32/F16 activations.** Refuse `--kv int8` with a BF16 checkpoint on
   Metal, or widen such checkpoints to F32 when int8 is requested. At F32 the Qwen cells pass (8K
   0.98856, 16K 0.99121), and SmolLM2-st fp16 chunking is exact. This needs a re-gate at that
   configuration, and that is a method change from the 3060 (which used BF16).
2. **Cross-cast BF16 checkpoints to F16 on Metal** (the server already claims F16). This is a
   loader change, deferred item 4. Then re-gate at real F16 activations.
3. **Investigate Metal BF16 numerics** (SDPA and softmax in BF16, the BF16 gather) and re-gate
   at BF16 unchanged.
4. Accept the result as measured, with Metal int8 documented as below the bar for BF16 checkpoints.

#### Comparison with the 3060 int8 record (same corpus, 97fc76e26ea50992)

| Model | N | PPL delta 3060 / Metal | top-1 3060 / Metal | KL 3060 / Metal | needle int8 3060 / Metal | chunked int8 3060 (HEAD re-run) / Metal |
|---|---|---|---|---|---|---|
| smollm2-gguf | 8192 | 0.00092 / 0.00155 | 0.97405 / 0.98912 | 0.00275 / 0.00045 | 9/9 / 9/9 | 11/64 / 11/64 |
| smollm2-st | 8192 | 0.00114 / 0.00120 | 0.98200 / 0.98172 | 0.00125 / 0.00137 | 8/9 / 9/9 | 1/64 / 1/64 |
| qwen2.5-0.5b | 8192 | -0.00043 / 0.00168 | 0.98451 / **0.97796** | 0.00190 / 0.00332 | 9/9 / 9/9 | SKIPPED / 13/64 |
| qwen2.5-0.5b | 16384 | -0.00001 / 0.00096 | 0.98763 / 0.98379 | 0.00156 / 0.00286 | 8/9 / 9/9 | n/a |

The 3060 needle and chunked columns are from the 048ef6f HEAD re-run, which has the same chat
template as this branch. Harness numbers are identical between the 3060 run 2 and the re-run.

#### Decode throughput, int8 vs fp16 KV at 8K (informational)

SmolLM2-360M Q8_0, `--dtype f32`, the 7781-token chunked prompt, single-shot prefill, one request
each with `max_tokens` 1 and 129 (`ignore_eos`). The GPU was otherwise idle. The CPU was shared with
the CPU NF harness runs and another executor's cargo build.

| KV | t(1 token) | t(129 tokens) | decode tok/s = 128 / delta |
|---|---|---|---|
| fp16 | 11.98 s | 12.52 s | ~234 |
| int8 | 11.12 s | 15.60 s | ~29 |

int8 decode at 8K is about 8x slower than fp16 on this 15-head model. The single-pass int8 kernel
launches one threadgroup per head (15), while float V2 partitions the context. That is
deferred-items.md items 1 and 5. On Metal, int8 currently buys capacity (1.885x blocks, 22-02), not
speed.

#### int8 stays opt-in

22-02 smoke `check=default_is_float result=PASS default: core_mode=none budget_kv_mode=fp16 gauge=fp16; auto: core_mode=none budget_kv_mode=fp16 gauge=fp16;`
(server log `KV cache: mode none, data dtype F16, 655360 bytes/block (1.00x vs fp16)` with no `--kv` and with `--kv auto`).
22-04 changes no default.

#### Artifacts (not durable; the tables above are the record)

| Item | Path |
|---|---|
| int8 gate result, log | `~/.crabinfer/kvq-metal/int8/gate-result.json`, `~/.crabinfer/kvq-metal/int8-gate.log` |
| Metal harness / CPU NF / merged | `~/.crabinfer/kvq-metal/int8/harness-<m>-<n>.metal.json`, `harness-nf-<m>-<n>.json`, `harness-<m>-<n>.json` |
| fp16 chunked control | `~/.crabinfer/kvq-metal/fp16/gate-result.json`, `~/.crabinfer/kvq-metal/fp16-gate.log` (first run at 246254e: `fp16-run1-246254e*`) |
| Aborted run 1 (BF16 bug) | `~/.crabinfer/kvq-metal/int8-run1-aborted{,.log}` |
| Diagnostics (F32/CPU reruns, chunked replays, timing) | `~/.crabinfer/kvq-metal/diag/` |
| fp16 needle baselines, validity | `~/.crabinfer/kvq-metal/needle-*-fp16.json`, `validity-qwen2.5-0.5b.json` (measured by the 246254e binaries; the float path is unchanged by 5e6e33a/d618422) |

