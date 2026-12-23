# int8 KV cache on Metal (Phase 22, MKV-01 / MKV-02)

`--kv int8` on Apple GPUs: kernel evidence (22-01), engine-level parity against the
CPU int8 oracle and a real-server smoke (22-02). The quality gate is 22-04.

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

_To be filled by 22-04._
