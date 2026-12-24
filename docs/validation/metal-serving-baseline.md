# Metal serving baseline (Phase 20, MTL-01..04)

Date: 2026-12-23
Branch: v1.2-impl (PR #2, draft)
crabinfer commit: the commit that adds this file (smoke script `337e7e9`, on top of `346df33`, the Phase 19 merge)
candle pin: `91dc258305bed5fc26ea3ab1e61afed4532324e4` (lspecian/candle; keeps GGUF token embeddings quantized)
Machine: Apple M4 Max, 128 GB unified memory, macOS 27.2.1 (26B131). `recommendedMaxWorkingSetSize` = 115448725504 bytes (107.52 GiB).

Evidence comes from three places:
- The local-only GPU tests (`scripts/metal-local.sh`, `metal_*`, `#[ignore = "metal-gpu: ..."]`) from 20-01..20-04.
- The CPU unit tests that run in CI.
- `scripts/metal-serve-smoke.sh`, which drives the real `crabinfer serve --serving` release binary on Metal.

Reproduce the smoke with `bash scripts/metal-serve-smoke.sh` (it builds the release CLI unless `SKIP_BUILD=1`). The default port is 18480.

## Summary
| Roadmap criterion | Requirement | Status |
|---|---|---|
| 1. A small model is served correctly on Metal, with F16 as the default | MTL-01 | verified (real server + engine parity) |
| 2. The KV pool is sized from the working set, and a large model does not overcommit unified memory | MTL-02 | **partial (owner-deferred)**: unit tests plus the SmolLM2 tight-budget and too-low runs prove the working-set sizing; the 70B no-overcommit run is pending (command below) |
| 3. Long chunked prompts on Metal (V2 > 512, native gather_kv) | MTL-03 | verified (kernel + engine parity + real-server long prompt) |
| 4. Host-tier and expert-offload refusals, recompute preemption | MTL-04 | verified (real-server refusals + preemption test) |

## MTL-01: serve on Metal, F16 default
Smoke (SmolLM2-360M-Instruct Q8_0 GGUF, llama arch, head 64). The flags were `--max-num-seqs 8 --max-model-len 4096 --max-num-batched-tokens 256`, and every request was greedy (`temperature 0`).

| Request | Metal | CPU (`--cpu`) |
|---|---|---|
| chat "What is the capital of France? Answer with one word." (max_tokens 16) | `Paris` (3 runs, identical) | `Paris` |
| completion "1, 2, 3, 4," (max_tokens 8) | ` 5, 6, 7` | ` 5, 6, 7` |
| 4 concurrent chats (Italy / primary color / 2+2 / hello in Spanish) | all HTTP 200: "The capital of Italy is Rome...", "The primary colors are red, blue, and yellow...", "...is 4...", "Hola!" | n/a |

Server log (Metal run):
```
Serving engine device: Metal(MetalDevice(DeviceId(1)))
Auto-selecting serving dtype: F16 (Metal: kernels support F32/F16; F16 is the Metal default)
KV budget: source=metal-working-set total=107.52GB fraction=0.90 used_now=0.54GB reserve=0.26GB kv=1.25GB workers=1 blocks_per_worker=2048 bytes_per_block=655360 kv_mode=fp16
Kernel backend: Metal
```

**Dtype note.** GGUF serving runs F32 activations, because candle's quantized matmul works in F32. The KV cache is F16, which the log shows as `kv_mode=fp16`. Full F16 compute is proven by 20-04 on safetensors fixtures.

Engine-level parity (20-04, local GPU tests):

| Test | Result |
|---|---|
| `metal_forward_matches_cpu_heads` (40-token prefill + 4 decode steps) | F32 max abs diff vs CPU: hs64 1.24e-5, hs128 1.88e-5, hs256 3.16e-5, hs256 GQA 8 4.99e-5. F16: min cosine vs CPU F32 >= 0.999996, argmax mismatches 0/44 for every spec |
| `metal_engine_greedy_matches_cpu` | 5 prompts (3..40 tokens), chunked with a step budget of 64: Metal F32 output is token-identical to CPU for hs64 and hs256 GQA 8 |
| `metal_engine_default_dtype_f16_deterministic` | `resolve_serving_dtype(Auto, metal)` = F16; 20 batches identical, no Error, no non-finite rows |
| `metal_resolve_serving_dtype_auto_is_f16` (20-02) | pass |
| `metal_serving_dtype_policy` (CPU, CI) | Auto/F16 -> F16, F32 -> F32, BF16 -> error |

20-04 fixed a bug here. F16 safetensors forwards on Metal failed with `rmsnorm is not implemented for F16 F32`. They now go through `rms_norm_mixed` (`8da1daf`).

## MTL-02: KV sized from the GPU working set
`/metrics` on the Metal smoke run, read after all the requests above:

| Metric | Value |
|---|---|
| `crabinfer_gpu_working_set_bytes` | 115448725504 (107.520 GiB) |
| `crabinfer_model_weights_vram_bytes` | 0.537 GiB |
| `crabinfer_kv_budget_bytes` / `crabinfer_kv_allocated_bytes` | 1.250 / 1.250 GiB |
| `crabinfer_kv_cache_blocks_total` | 2048 (demand cap: 8 seqs x 4096 / 16) |
| `crabinfer_gpu_allocated_bytes` | 2.546 GiB (<= working set) |
| `crabinfer_preemptions_total` | 0 |

Memory-pressure runs (SmolLM2). In both, W = 0.537 GiB of weights and WS = 107.52 GiB:

| Run | `--gpu-memory-utilization` | Result |
|---|---|---|
| Tight: (W + 512 MiB) / WS, no seqs/len overrides | 0.0097 | Starts. `KV budget: source=metal-working-set total=107.52GB fraction=0.01 used_now=0.54GB reserve=0.31GB kv=0.20GB workers=1 blocks_per_worker=323 ... kv_mode=fp16`. The pool has 323 blocks (vs 2048). The chat still answers `Paris`. After the request `crabinfer_gpu_allocated_bytes` = 0.796 GiB, under WS x U = 1.043 GiB |
| Too low: W / WS / 2 | 0.0025 | Exit 1 after the load: `model needs 0.5 GiB of GPU memory but the Metal working-set budget is 0.3 GiB (recommendedMaxWorkingSetSize 107.5 GiB x --gpu-memory-utilization 0.0025); use a smaller quantization or model` |

Config validation accepted both small utilizations. The `fraction=` field in the KV budget log is printed with 2 decimals, so it shows 0.01 for 0.0097. This is cosmetic.

Unit and GPU tests (20-02):
- `metal_memory_reports_working_set` (GPU): working_set 107.52 GiB; `MemoryBudget::from_device(...).source == MetalWorkingSet`.
- `metal_budget_pure`: 96 GiB / 40 GiB / 0.9 / 1 GiB -> 45.4 GiB.
- `kv_blocks_for_caps_metal_working_set`: 252 blocks = 4 x ceil(1000/16).
- `metal_weights_guard_refuses_oversize_model`.
- `metrics_exposes_gpu_memory_gauges`.

**Large model: pending owner-gated run.** The 70B run is deferred under the standing owner rule that 30B+ runs happen only on a quiet machine. Run it later with:
```
LARGE=1 SKIP_BUILD=1 MODEL="/Users/lspecian/Library/Application Support/CrabInfer/models/llama31-70b-q4km/Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf" bash scripts/metal-serve-smoke.sh
```
It passes when all of these hold:
- The server starts on Metal.
- The `KV budget` line shows `source=metal-working-set`, with used_now about equal to the weights.
- `crabinfer_gpu_allocated_bytes` after a request is <= the working set.
- `vm.swapusage` used grows by at most 1 GiB.
- `memory_pressure` is not critical.
- The `--gpu-memory-utilization 0.3` restart is refused, naming both sizes.

Machine state at the time of the deferral: `memory_pressure` reported 74% free, and swap used was 0.00M.

Memory notes (from 20-02):
- **The engine-side profile path is not demand-capped.** That path is taken when `num_kv_cache_blocks` is unset, i.e. by direct core users of `build_engine`. It is working-set based on Metal, but it does not subtract the live allocation and it is clamped only at 65536 blocks. The server always passes a capped block count.
- **The 70B demand cap is large.** The 70B GGUF's default `max_model_len` is 131072, so its demand cap (64 x 8192 blocks) is above the 65536 per-worker clamp, and the budget decides the pool size. The knobs are `--max-model-len` and `--max-num-seqs`.
- **Allocation beyond weights and KV.** The Metal run allocated about 0.76 GiB on top of weights and KV, against a 0.26 GiB activation reserve. That run used 256-token chunks and a 752-token prompt. The tight run, which had no long prompt, allocated about 0.06 GiB extra.

## MTL-03: long chunked prompts on Metal
- Real server: a 752-token chat prompt that ends in "What is the capital of France?" returned HTTP 200 and `The capital of France is Paris.`. With `--max-num-batched-tokens 256`, the prefill is chunked, so later chunks gather the cached KV through the native Metal `gather_kv`. The context is over 512, so the decode goes through V2.
- `metal_paged_attention_matches_cpu_heads` (20-01): heads 64/128/256 x F32/F16 x 4 configs. F32 max |diff| is 2.4e-7..1.7e-6 and F16 is <= 4.9e-4. Each config ran 3 times and gave bit-identical output.
- `metal_gather_kv_matches_cpu` (20-01): bit-exact K/V on a permuted block table.
- `metal_chunked_prefill_matches_single_and_cpu` (20-04), 100 tokens in chunks of 32. Chunked vs single on Metal differs by 0. Metal vs CPU is 1.48e-5 at hs64 and 6.30e-5 at hs256 GQA 8. `GATHER_FALLBACK_CALLS` stayed unchanged, so the host-readback fallback never ran.
- `metal_engine_long_context_v2` (20-04): two prompts of 600 and 700 tokens decode together in V2 (`V2_MAX_NUM_SEQS` = 2). The output is token-identical to CPU, with 0 preemptions.
- `metal_paged_attention_v2_reduce_stress` (20-04): 300 iterations each of `(520, 4) [9000]` hs64 and `(4, 2) [600, 700]` hs128, with 0 failures. The worst |diff| was 1.17e-5.

**The 18-04 V2 bug is fixed.** It needed two or more sequences. Before the fix, V2 with 3 sequences at hs64 F32 had max |diff| 1.02 vs CPU on the 20-01 harness, and 18-04 measured 0.58 / 0.95 and nondeterministic output. After `f0fad6c` (20-01: `num_heads` and `max_num_partitions` in the V2 indexing) it is 7.7e-7, deterministic. 20-04 then fixed a second V2 issue, a reduce race on `scratch[0]` (`9619412`, one `threadgroup_barrier`). Under delay injection the unfixed shader showed 0.52 in 5 of 5 runs, and the fixed one 1.17e-5.

## MTL-04: refusals and recompute preemption
Real server (`crabinfer serve --serving` on Metal, SmolLM2). Each run exited 1 in under a second, right after `Serving engine device: Metal` and before `Loading paged-attention model`:

| Flag | Message (verbatim, after `Server error: `) |
|---|---|
| `--expert-offload` | `--expert-offload is not supported on Metal: Apple Silicon GPUs share unified memory with the CPU, so the experts are already resident in memory the GPU reads directly; remove --expert-offload (pick a smaller quantization if the model does not fit)` |
| `--host-kv-cache-mib 512` | `the host KV tier (--host-kv-cache-mib / --swap-space) is not supported on Metal: KV blocks already live in unified memory; when the KV pool is full, sequences are preempted and recomputed instead. Remove the flag or pass --host-kv-cache-mib 0` |
| `--swap-space 4` | same as `--host-kv-cache-mib 512` |
| `--dtype bf16` | `Dtype resolution failed: --dtype bf16 is not supported on Metal: the Metal paged-attention kernels are F32/F16 only; use --dtype f16 (the Metal default) or --dtype f32` |
| `--host-kv-cache-mib 0` (positive control) | starts and serves |

Preemption (20-03):
- `metal_preemption_recomputes` (GPU) ran 5 prompts on an 8-block pool (24 blocks needed). There were 24 preemptions, and the F32 greedy output is token-identical to a 64-block pool and to the CPU reference. `host_kv_enabled == false`.
- `preemption_recomputes_cpu` (CI) gives the same result on CPU.
- `metal_engine_rejects_host_kv` (GPU): a core `EngineHandle::start` on Metal with host_kv set fails with "not supported on Metal".
- `/metrics` exposes `crabinfer_preemptions_total`; it was 0 in the smoke run, where the pool was not full.

## Out of scope and where it goes
- int8 KV and speculative drafting on Metal: Phase 22.
- Metal MoE: Phase 21.
- Head-256 performance (register pressure in the paged-attention kernel) and pipeline warm-up at load: follow-ups.
- Per-call FP32 -> F16 norm-weight cast on Metal (deferred item 7): Phase 21.
- `crabinfer plan` / `--auto-fit` on Metal: not covered.
- candle-side findings, recorded only: F16 `softmax_last_dim` gives non-finite values under `MTL_SHADER_VALIDATION=1`, and `to_cpu` of an empty tensor issues a 0-byte copy. See `.planning/phases/20-metal-serving-baseline/deferred-items.md` items 5 and 6.
- CUDA: compile-checked only (cuda-check job).

## Local verification
| Check | Result |
|---|---|
| `bash scripts/metal-serve-smoke.sh` (small mode) | `result=PASS` |
| `cargo test --workspace --locked` | green |
| `bash scripts/metal-local.sh` | green, 16 metal tests |
| `cargo check --workspace --locked --no-default-features --features cpu-only,providers` | green |
| `bash scripts/check-candle-pin.sh` | `candle pin OK: 91dc258305bed5fc26ea3ab1e61afed4532324e4` (both lockfiles) |
| Tauri `examples/tauri-demo/src-tauri` `cargo check --locked` | green |
| `./build.sh` then `scripts/ios-swift-test.sh --skip-build` | `IOS_SWIFT_TEST result=pass backend=Metal sim="iPhone 17 27.2"` |

## CI
- First push, run https://github.com/lspecian/crabinfer/actions/runs/51280746383 on `60f307e`:
  - macOS, tauri-demo and cuda-check: success.
  - Linux: failure. `crabinfer-core/tests/ios_engine_e2e.rs` from Phase 19 calls Darwin-only `libc::proc_pid_rusage` / `rusage_info_v4`, so the test target did not build on Linux.
  - Fixed in `5b4e515` by compiling that file only on macOS/iOS.
- Run https://github.com/lspecian/crabinfer/actions/runs/51282575197 on `5b4e515`: all jobs success.
  - Build & Test (macOS-ARM64, Metal build): success. The hosted probe reported `usable=true` (AppleParavirtDevice, compute_ok=true).
  - Metal GPU tests (advisory, paravirtual GPU): 16 passed, 0 failed:
    - core lib: the 10 in-crate `metal_*` tests, including the `metal_engine` parity, preemption and working-set tests;
    - `metal_paged_attention`: 4 tests, including the V2 reduce stress test;
    - `metal_gather_kv`: 1 test;
    - `metal_probe`: 1 test.
  - Build & Test (Linux-x64, CPU): success.
  - CUDA compile check (no GPU): success. It compiles the new quantized-embedding code at candle `91dc2583`.
  - Check Tauri Demo App: success.
