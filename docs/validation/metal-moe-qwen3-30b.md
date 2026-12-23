# Metal MoE: Qwen3-30B-A3B gate (Phase 21, MMOE-01..03)

Date: 2026-12-23
Branch: v1.2-impl
crabinfer commit: `25cdcae` (gate script and reference test), on top of `40d83d2`. The gate ran on this commit with a clean tree (`git_sha=25cdcae`, no `-dirty`). `53d9678` later fixed two reporting artifacts in the script only (see Method).
candle pin: `cc239bac21d30d26ca300a145390cce8b8d8f592` (lspecian/candle `v1.2-rebase`; Metal Q4_0/Q4_1/Q4_K dequant scale computed in float)
Machine: Apple M4 Max, 128 GB unified memory, macOS 27.2.1 (26B131).

**Gate model:** the official `Qwen/Qwen3-30B-A3B-GGUF` file `Qwen3-30B-A3B-Q4_K_M.gguf`.
- Size: 18,556,685,824 bytes, with no partial sibling files.
- sha256: `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`, equal to the Hugging Face LFS oid (`sha256_verified=yes`).
- `general.architecture=qwen3moe`, 48 blocks, `rope.freq_base=1e6`, `context_length=40960`.
- tokenizer.json from `Qwen/Qwen3-30B-A3B` sits next to the model: 151,669 entries.
- Tensor types: attention and gate/up experts are Q4_K; `attn_v`, `ffn_down_exps` and `output` are Q6_K; the router is F32.

## Summary
| Roadmap criterion | Requirement | Result |
|---|---|---|
| 1. MoE routing on the GPU, no per-layer host readback | MMOE-01 | **met**: `/metrics` `crabinfer_moe_host_syncs_total 0` on the IndexedGguf server after 2,759 MoE steps. The Grouped control shows 48.00 syncs per MoE step. The 21-03 tests assert zero syncs and a layer-invariant host-wait count. |
| 2. Qwen3-30B-A3B Q4 output matches the reference executor on Metal | MMOE-02 | **met**: IndexedGguf vs Grouped agree on **192/192** greedy tokens with 0 near ties. Text is byte-identical to llama.cpp `llama-simple` for all 3 prompts (64/64 tokens each). |
| 3. >= 40 tok/s single request on the M4 Max | MMOE-03 | **met**: **68.19 tok/s** median at short context (runs 67.19, 68.30, 68.19), cross-checked by ITL with no mismatch, uncontended. 1k context gives 55.47 and 4k gives 44.71. |
| 4. Phase 23 gate | | **PASS** (last line) |

## Method
- Command: `MODE=gate MODEL=<gate gguf> EXPECTED_BYTES=18556685824 bash scripts/metal-moe-gate.sh`.
  - Defaults: `RUNS=3`, `GEN_TOKENS=256`, `MAX_MODEL_LEN=8192`, `LOAD_MAX=8`, `LOAD_ABORT=12`, `QUIET_WAIT=3600`.
  - `CANDLE_METAL_COMPUTE_PER_BUFFER` was left at the default, because 21-04 recommended no value.
  - `MLX_VENV` was set, which enabled the optional MLX arm.
  - Logs: `scratchpad/p21-05/gate1/`. Full console output: `scratchpad/p21-05-gate.txt`.
- The arms run in order, so this script never has two GPU users at once:
  - prepare;
  - pre-gate regression;
  - Arm R: in-process reference;
  - Arm A: IndexedGguf server;
  - Arm B: Grouped server;
  - Arm C: llama.cpp, while our server is stopped;
  - MLX.
- **Quiet machine.** Before every arm and every timed run, the script waits for two conditions:
  - pgrep finds no other heavy job: cargo test/build/bench/run, rustc, `metal-*`, crabinfer servers or test binaries, verify_spec, llama.cpp, mlx_lm, kv_quality or xcodebuild;
  - the 1-minute load average is below 8.

  It polls every 30 s for up to 60 min. During each timed run it samples the load average once per second. A run whose load rose above 12 is discarded and retried. OrbStack, Chrome and VS Code CPU is recorded with each run. Nothing outside the script was killed or signalled.
- **Background during the gate:**
  - OrbStack ran at 120-690% CPU (ps decaying average) the whole time; it was not paused.
  - Chrome was at 5-24%, and the VS Code helpers at 23-170%.
  - Other sessions' `cargo test` jobs ran on and off, including Phase 22's `draft::` tests in `.claude/worktrees/p22`. The pre-gate quiet check waited 3,240 s for them, and later checks waited 60-1,200 s.
- **Timing:**
  - Requests use `/v1/chat/completions` with `stream: true` and temperature 0.
  - decode tok/s = (n-1) / (t_last - t_first) over the SSE content deltas.
  - Cross-check: the `crabinfer_inter_token_latency_seconds` `_count/_sum` delta per request. More than 10% apart sets `timing_mismatch=1`. Every run here agrees within 0.01 tok/s.
  - One discarded 32-token warm-up comes first, then 3 clean runs per context. The median is reported.
  - Prompt lengths are confirmed with `/v1/tokenize`.
- **Fix after the run (`53d9678`, reporting only).**
  - The run printed `tokens=65/65` for the llama.cpp comparison. Both texts carried a trailing newline (`jq -r` on our side, llama-simple's own on theirs), and the re-tokenized newline was counted as a token.
  - Re-tokenizing the saved texts without it gives 64/64 per prompt, and the texts are byte-identical.
  - The same commit removes a cosmetic `Broken pipe` message from `own_pids`.

## Pre-gate regression (same run)
- `cargo test --workspace --locked`: 1937 passed, 0 failed, 67 ignored.
- `bash scripts/metal-local.sh`: 27 passed, 0 failed. `real_qwen3moe_30b_indexed_vs_grouped` is not among them: the 30B test is in module `gate_real`, so its path never matches the `metal_` filter.
- `bash scripts/check-candle-pin.sh`: OK.

## MMOE-01: routing on the GPU, no host readback
**Model-level tests (21-03, fixtures).**
- `metal_moe_engine_zero_host_syncs` asserts `host_syncs_total == 0` over 33 engine steps, with every layer on IndexedGguf. This includes a 256-token step that crosses the 1024-slot Metal routing chunk.
- The Grouped control of the same test syncs every step.
- `metal_moe_forward_waits_layer_invariant` counts host waits per decode step, including the logits readback, with candle `MetalDevice::host_wait_count()` (21-02):
  - IndexedGguf: 1 wait at both 2 and 4 layers.
  - Grouped: 5 waits at 2 layers and 9 at 4 (1 + 2 per layer).
- The 21-02 counter was feasible, so there is no limitation to record.

**Real model (this gate).**
| Arm | Layers | `crabinfer_moe_host_syncs_total` | MoE steps | Syncs per MoE step | nonfinite |
|---|---|---|---|---|---|
| A: IndexedGguf (Auto) | 48/48 IndexedGguf, 0 Grouped | **0** | 2,759 | 0 | 0 |
| B: Grouped (`CRABINFER_MOE_EXECUTOR=grouped`) | 48/48 Grouped | 12,912 | 12,144 over 253 measured steps | **48.00** | 0 |

- Arm A: `executor_calls{indexed_gguf}` = 132,432, which is 2,759 x 48.
- Arm A: `crabinfer_gpu_allocated_bytes` = 71,197,704,192 after the runs. This is the KV pool sized from the working set plus the weights.
- In-process (Arm R): the IndexedGguf model records 0 host syncs over 3 x 64 tokens, and the Grouped model records 9,216.

## MMOE-02: output matches the reference
**Fixture sweep (21-03, `metal_indexed_gguf_matches_grouped`).** Worst max-abs diff per weight mix, IndexedGguf against each reference (pin `cc239bac`):

| Mix | vs Grouped (Metal) | vs CPU dequantized | vs CPU quantized (report only) | T <= 8 vs CPU dequantized |
|---|---|---|---|---|
| Q4K/Q4K/Q6K, E=16 | 2.3e-4 | 3.0e-4 | 1.5e-2 | <= 6.0e-7 |
| Q4K/Q4K/Q4K, E=16 | 2.0e-4 | 3.1e-4 | 1.4e-2 | <= 5.7e-7 |
| Q8_0 x3, E=16 | 2.3e-4 | 3.2e-4 | 8.2e-3 | <= 4.8e-7 |
| F32 x3, E=16 | 2.9e-4 (T >= 9) | 2.9e-4 (T >= 9) | = dequantized | <= 8.3e-7 |
| Q4K/Q4K/Q6K, E=128 k=8 | 9.2e-5 | 1.5e-4 | 6.1e-3 | <= 1.9e-7 |

**CPU is not a valid reference for quantized-weight comparisons.**
- candle's CPU `QMatMul` quantizes the activations to Q8_0/Q8K before every quantized dot product: attention, lm_head and experts. The Metal kernels keep F32 activations.
- So a CPU arm over quantized weights runs different arithmetic, not just different rounding. On the 21-03 fixtures it reached 3e-3 to 1.5e-2 max abs diff, and greedy streams diverged at top-2 gaps of 0.008-0.079.
- Any CPU-vs-Metal comparison must use F32 weights (the AllF32 fixture) or Grouped over dequantized-as-F32 QTensors. 21-03 does exactly that.
- The quantized CPU column above is a sanity check with a 5e-2 bound, not a reference.
- On the real model, the reference is Grouped on Metal over the same QTensors.

**Real model, in process (Arm R: `gguf_real::gate_real::real_qwen3moe_30b_indexed_vs_grouped`).**
- Setup:
  - The model is loaded twice on Metal through `SafetensorsQwenMoeModel::from_gguf_with_choice`, once with `Force(IndexedGguf)` and once with `Force(Grouped)`. Both loads together took 12.3 s, and the test ran in 33.7 s.
  - Activations are F32 and the KV cache is F32, fresh for each prompt.
  - Raw prompts, no chat template; the ids match llama-tokenize.
  - Decoding is greedy, 64 steps per prompt, in lockstep. Both arms get the same token, and a prompt stops at its first argmax divergence.
- Result:

| Key | Value |
|---|---|
| `agree_ab_tokens` | **192/192** |
| `near_ties` (divergence with top-2 gap < 0.01) | 0 |
| `first_div` | none, none, none |
| `max_abs_dlogprob` (reference argmax token, any step) | 1.622e-1 |
| `min_top2_gap` (reference, any step) | 0.0319 nats |

- The largest |Δlogprob| of 0.16 nats did not flip any argmax.
  - IndexedGguf (`indexed_moe_forward`) and Grouped (per-expert `QMatMul` slices) run different Metal kernels over the same Q4_K/Q6_K blocks, so they differ at the ulp level. With top-k routing, a near-tied router logit can then pick a different expert at one layer.
  - That is the likely, but not proven, source of the larger single-step deltas. The test does not log per-step router picks.
  - Every one of the 192 steps still has the same argmax.

**Real model vs llama.cpp (Arm C).**
- Method: `llama-simple -m <gguf> -n 64 "<prompt>"` (Homebrew llama.cpp, build `1579b0254`), compared with our raw `/v1/completions` greedy output at 64 tokens.

| Prompt | crabinfer text (start) | First divergence |
|---|---|---|
| "Write a short story about a lighthouse keeper." | " The story should be written in the third person, past tense, and include a plot twist. ..." | **none**: 272/272 chars, 64/64 tokens (byte-identical) |
| "Explain how a hash map works, step by step." | " Also, explain the concept of collision in hash maps and how it is resolved. ..." | **none**: 308/308 chars, 64/64 tokens |
| "The capital of France is" | " Paris. The capital of Italy is Rome. The capital of Spain is Madrid. ..." | **none**: 298/298 chars, 64/64 tokens |

- The in-process Arm R texts equal the server texts (same tokens).

## MMOE-03: decode speed
All numbers are tok/s for a single request, greedy, 256 generated tokens, on the M4 Max.

| Context (prompt tokens) | CrabInfer median | Runs | ITL cross-check | TTFT (median) | Grouped control | llama.cpp | MLX | candle `quantized_qwen3_moe` |
|---|---|---|---|---|---|---|---|---|
| short (18) | **68.19** | 67.19, 68.30, 68.19 | 68.19 | 45 ms | 12.07 (1 run) | **133.51** (llama-bench tg128, ±1.86) | **132.72** (4bit-DWQ, 256 tok) | 81-83 (21-RESEARCH, Coder) |
| 1k (963) | 55.47 | 52.78, 55.47, 57.12 | 55.47 | 147 ms | - | - | - | 43.0 (21-RESEARCH) |
| 4k (3,978) | 44.71 | 42.13, 47.53, 44.71 | 44.71 | 9.5 s | - | - | - | - |

**Per-run conditions** (1-minute load average at start, end and maximum, plus OrbStack CPU):

| Run | tok/s | load start / end / max | OrbStack % | Status |
|---|---|---|---|---|
| short 1 | 67.19 | 4.85 / 4.86 / 4.86 | 187 | clean |
| short 2 | 68.30 | 4.86 / 4.79 / 4.86 | 139 | clean |
| short 3 | 68.19 | 4.79 / 4.79 / 4.79 | 146 | clean |
| 1k 1 | 52.78 | 4.79 / 6.41 / 6.41 | 216 | clean |
| 1k 2 | 55.47 | 6.41 / 6.30 / 6.41 | 176 | clean |
| 1k 3 | 57.12 | 6.30 / 5.96 / 6.30 | 147 | clean |
| 4k 1 | 42.13 | 5.96 / 5.89 / 6.13 | 122 | clean |
| 4k try 2 | 23.16 | 6.08 / 13.83 / 13.83 | 570 | **discarded** (load > 12 mid-run) |
| 4k 2 (try 3) | 47.53 | 4.83 / 5.36 / 5.36 | 120 | clean, after a 1,200 s quiet wait |
| 4k 3 (try 4) | 44.71 | 5.36 / 5.33 / 5.36 | 684 | clean |
| llama-bench | 133.51 | 4.86 / 4.88 | 247 | reference |

- `contended=0` and `timing_mismatch=0`.
- The 4k TTFT varies (14.0 s, 9.5 s, 0.6 s) because later runs hit the prefix cache. Decode tok/s does not depend on it.
- References:
  - llama.cpp `llama-bench -p 512 -n 128 -r 3 -ngl 99` on the same GGUF: tg128 133.51, pp512 1668.18.
  - MLX 0.33 / mlx-lm 0.32.2 `mlx_lm.generate --max-tokens 256 --temp 0` on mlx-community/Qwen3-30B-A3B-4bit-DWQ, with the chat template: 132.72 tok/s decode, 17.26 GB peak.
  - Both are faster than the 114.8 / 120.3 that 21-RESEARCH measured. The Homebrew llama.cpp is a newer build, and the machine was quieter.
- **Coder dev numbers (Qwen3-Coder-30B-A3B Q4_K_M, same architecture):**
  - 21-01b: 30.87 tok/s short and 19.7 at 1k. That was before the 21-02 pin, under load 15-30, and later shown to be load-driven.
  - 21-04: best quiet medians 70.81 short and 59.66 at 1k at HEAD `40d83d2`. Uncontended invocations spanned 51-71.
  - The gate model's 68.19 short and 55.47 at 1k sit in that range.
- Gap: CrabInfer serves at about 51% of llama.cpp / MLX decode on this machine. The 40 tok/s gate is met with 70% headroom. 21-01b/21-02 profiling attributes the rest to per-step Metal buffer creation and host-side dispatch; see "Known gaps".

## Fork changes in Phase 21
| Pin | What |
|---|---|
| `38147e97` (21-02; crabinfer `9270020`, `db2d7f5`, `ca41e8d`) | Metal `arg_sort` correct for any last-dim size (it was silently wrong above 1024), `quantized_qwen3_moe` `clear_kv_cache`, `MetalDevice::host_wait_count()`, batched residency removals and the pool-miss counter |
| `cc239bac` (21-03; crabinfer `1b38a88`, `40d83d2`) | Metal Q4_0/Q4_1/Q4_K `mul_mm` dequant scale computed in float (d/16 was subnormal in half), with the fork regression `metal_q4_mm_precision` |

- `crabinfer run` (engine.rs, candle `quantized_qwen3_moe`) on Metal: 21-03 (`3a1cd4f`) added `Model::Qwen3Moe(m) => m.clear_kv_cache()`. Two separate `crabinfer run` processes on the Coder Q4_K_M now exit 0 with identical text.
- That engine.rs path matches llama-simple for 53 chars. The serving path matches all 151 chars on the Coder and all 64 tokens on the gate model.

## Known gaps
- **Context scaling.** Decode falls from 68.2 at short context to 55.5 at 1k and 44.7 at 4k. Paged attention at head 128 is correct but untuned (Phase 20 deferred item 2 covers head 256). 4k is still above 40.
- **Deferred item 2 (paged attention register pressure / untuned V1/V2)** stays open, with the 1k and 4k numbers above attached.
- **No CPU path for qwen3moe MoE in candle's engine.rs loader.** candle's `moe_gemm_gguf` is CUDA-only, so `crabinfer run --cpu` on a qwen3moe MoE GGUF is unsupported. The serving loader's Grouped executor does run on CPU. It is the 21-03 dequantized reference, not a quantized one (see MMOE-02).
- **Out of scope, unchanged:**
  - Phase 20 item 7, the per-call FP32 -> F16 norm-weight cast in `rms_norm_mixed`, applies to F16 safetensors forwards. GGUF serving runs F32 activations, so it is not on this path.
  - Phase 19 item 11, decode-time `repeat_kv` copies, belongs to candle's quantized model forwards (engine.rs). The serving path uses paged attention and makes no `repeat_kv` copies.
  - Neither item affects the 40 tok/s gate (21-RESEARCH, "Deferred items 7 and 11").
- **Label only:** the server logs this file as `Q2_K`. `gguf_file_type_name` (crabinfer-server/src/lib.rs) numbers `general.file_type` 10-18 differently from llama.cpp's `LLAMA_FTYPE`, where 15 = Q4_K_M. The weights load and run as Q4_K/Q6_K. This is logged in `.planning/phases/21-metal-moe/deferred-items.md`.
- The served model id is `Qwen3 30B Gptq Fp16`. That is the file's own `general.name` from Qwen's official GGUF, not a crabinfer bug.

Phase 23 gate: PASS (criteria 2 and 3 met)
