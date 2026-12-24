# Candle fork rebase onto upstream 0.11.1 (phase 18-04, FORK-01)

Date: 2026-12-23
Branch: v1.2-impl (PR #2, draft)

## Pins
| | SHA | Notes |
|---|---|---|
| Upstream base | `e3e84bdd` (huggingface/candle `main`, "Cache the default CPU thread-count detection (#4067)") | Cargo version `0.11.1`; contains the 0.11.1 bump `59f8e903` (no 0.11.1 tag exists upstream) |
| New pin | `b332035e6a50d2134c9a3de75627b9c39ecf7c96` | lspecian/candle branch `v1.2-rebase` (new branch) |
| Old pin | `f1bc1bbab325d39ea76331fcd761e78ed70b90fb` | tag `crabinfer-v1.1-base` on lspecian/candle; `ios-metal-fix` untouched |

The rebase was done in a fresh scratch clone. `/Users/lspecian/Development/candle` was not touched (status identical before and after).

## Fork commits on v1.2-rebase
The 13 fork commits (merge base `2bd0256a`) were squashed into 4 topic commits (tree identical to `f1bc1bba` before the rebase), then rebased:

| Commit | Topic | Conflicts and resolution |
|---|---|---|
| `b471cc4c` | metal: precompiled metallib (`set_metallib_dir`), `safe_log!`, XPC compile retry, exact-size buffer reuse in `new_buffer_with_data`, `release_unused_buffers`, `current_allocated_size` | `candle-core/src/metal_backend/device.rs`: kept upstream's `command_encoder() -> CommandsGuard` (no flush-time pool sweep any more) and residency-set API, re-added the fork methods. `release_unused_buffers` now waits for in-flight GPU work before sweeping the pool, because upstream only drops pooled buffers (and their residency-set entries) after a wait. `candle-metal-kernels/src/metal/device.rs`: merged imports, kept the fork's `new_library_with_url` and upstream's `new_command_queue`. Added `Source::Gemv => "gemv.metallib"` for upstream's new Gemv source. |
| `2ca8db54` | quantized: zeroed CUDA weight padding tail (`alloc_padded_weights`), Cow-owned regression test | `quantized/mod.rs`: took upstream's own as_t_slice/Cow fix, dropped the fork's code hunk. `quantized/cuda.rs`: re-applied `alloc_padded_weights` in place of upstream's `alloc_zeros` in `load_quantized` (same result, only the tail is memset). `tests/quantized_tests.rs`: kept upstream's tests and appended the fork's CUDA-only regression test. |
| `d5e2224a` | cuda: I32/I16 fill/cast/unary/binary kernels, MoE barrier, Q4_0 gguf MoE, WMMA f16 fix, light expert offsets | Auto-merged. Checked for duplicate kernel symbols against upstream (none new) and that `CudaFunc` is still public. Compile-checked only (see CUDA below). |
| `b332035e` | cpu: parallel column-split gemv for m == 1 | Auto-merged into upstream's restructured matmul (after its batch-fold). `row_vector_matmul_parallel_split` passes. |

Fork tests in the clone (M4 Max): `cargo test -p candle-core --features metal --test matmul_tests --test quantized_tests` green; `tensor_tests` green except `meshgrid_with_empty_axis_metal`, which also fails on pure upstream `e3e84bdd`. `cargo test -p candle-core --no-default-features` green (19 suites).

## crabinfer changes
- `a78a6a5` build: the 5 `rev` values in root `[workspace.dependencies]`, both lockfiles, and `tokenizers` 0.21 -> 0.23 in crabinfer-core and crabinfer-server (matches candle-core 0.11's own dependency, compiled with no API edits; 0.22 remains via outlines-core). cudarc moved with candle (0.19.x); no crabinfer edits needed.
- `b691f99` fix(core): `metal_dispatch.rs` ported to `CommandsGuard`. The guard is kept alive for the whole dispatch; `set_buffer` (removed upstream) became `set_input_buffer` / `set_output_buffer`, so upstream's hazard tracking inserts barriers (KV caches are outputs of `reshape_and_cache` and `copy_blocks`; V2 pass 1 writes `tmp_output`, `exp_sums`, `max_logits`, the reduce reads them). The V2 pass-1 guard is dropped before the reduce takes the encoder (re-locking the Commands mutex would deadlock). `release_unused_buffers` / `current_allocated_size` call sites in engine.rs and stress.rs compile unchanged.
- `c2f74f8` fix(core): cudarc 0.19.10 binds `CUgraphInstantiate_flags` as a newtype struct; `cuda_graphs.rs` reads the flag through `.0` instead of `as u64` (found by the cuda-check job on the first push).
- `5881c55` test(core): `tests/metal_paged_attention.rs` (local-only, `metal-gpu`): Metal vs CPU for reshape_and_cache, copy_blocks, V1 (4 heads / 2 KV heads, 2 sequences) and single-head V2, f32 and f16, 3 repeats must be identical.

## Local verification (M4 Max, macOS, Metal)
| Check | Result |
|---|---|
| `cargo test --workspace --locked` | green (crabinfer-core lib 1463 passed, 5 ignored; all server/cli suites pass) |
| `cargo check --workspace --locked --no-default-features --features cpu-only,providers` | green |
| `scripts/metal-local.sh` | green: `metal_matmul_softmax_matches_cpu_512`, `metal_paged_attention_matches_cpu` (20/20 repeat runs green) |
| Tauri `cargo test --locked --test stream_e2e -- --ignored` | green: `load_and_stream_qwen3_metal`, `load_and_stream_smollm2_cpu` |
| `scripts/check-candle-pin.sh` | `candle pin OK: b332035e...` for both lockfiles |

CLI smoke, release build, `--temperature 0`, Metal:

| Model / run | Before (f1bc1bba) | After (b332035e) |
|---|---|---|
| Qwen3-0.6B Q4_K_M, 64 tokens, 3 runs | 195 / 226 / 225 tok/s, peak ~1170 MB | 240 / 269 / 265 tok/s, peak ~1317 MB |
| Qwen3-0.6B Q4_K_M, 256 tokens | 217.7 tok/s | 266.9 tok/s |
| SmolLM2-360M Q8_0, 32 tokens | 203.6 tok/s | 231.6 tok/s |

Generated text is coherent and byte-identical before and after, and identical across the 3 repeated runs (determinism check for the new concurrent Metal dispatch). Peak memory reported by the CLI rose by about 150 MB (tracked for Phase 20).

## Pre-existing Metal V2 paged-attention bug (found, not fixed)
`paged_attention_v2_reduce` indexes its buffers without `num_heads`, and pass 1 computes partitions per sequence instead of using `max_num_partitions`. With more than one sequence or head, the V2 result is wrong on both pins (max |diff| vs CPU: 0.58 old, 0.95 new; nondeterministic on the new pin because rows collide). Single-head V2 was wrong on the old pin (0.52) and is correct on the new one, which is consistent with the new barrier between pass 1 and the reduce. Serving on Metal uses V2 when `max_context_len > 512`. Phase 20 input.

## CI
- Run https://github.com/lspecian/crabinfer/actions/runs/51239771715 on `c2f74f8` (pin `b332035e`): all jobs success.
  - Build & Test (macOS-ARM64, `macos-26`, Metal build): success. Core 1463 passed. Hosted probe `usable=true device=AppleParavirtDevice compute_ok=true`; 2 local-only Metal tests counted, and the advisory step ran `metal_paged_attention_matches_cpu` green on the paravirtual GPU.
  - Build & Test (Linux-x64, CPU): success.
  - CUDA compile check (`nvidia/cuda:12.6.3-devel-ubuntu24.04`, `CUDA_COMPUTE_CAP=80`): success. candle-kernels (fork + upstream `.cu`) compiled with nvcc; crabinfer-core (cuda,providers) and crabinfer-server (cuda) checked.
  - Check Tauri Demo App: success (on the second rerun; the first two attempts were cancelled while queued for a hosted macOS runner).
- The first push (`5881c55`, run 51237944053) failed cuda-check in crabinfer's `cuda_graphs.rs` (cudarc 0.19.10 newtype flag), fixed in `c2f74f8`.

## CUDA
CUDA runtime unvalidated after rebase; owner-gated (rimini paused). The `cuda-check` job only proves that the fork's CUDA kernel commit and the padding helper still compile against upstream's new CUDA code (mmq/mmvq/moe_align).

## Open items for the owner
- The owner's 2 uncommitted edits in /Users/lspecian/Development/candle (`quantized_llama.rs`, `quantized_qwen3_moe.rs`) are not in any pin. Owner decision.
- Upstream `cfcbd718` (metal: routed quantized MoE projections, #4068) is now in the pin. Phase 21 input.

## Follow-up pin: d6bfeb0b (Metal upload-reuse race)
lspecian/candle `d6bfeb0bc4b5ba0d27f41bcec59a503c51a249dc` (one commit on top of `b332035e`, v1.2-rebase) fixes a race added by `b471cc4c`. `new_buffer_with_data` refilled any exact-size pooled buffer with `strong_count == 1` from the CPU at once, but `Arc` counts only track CPU references. A tensor dropped while a queued or in-flight kernel still read it let the next same-size `Tensor::from_vec` / `to_device` overwrite its data (20-01 saw zeros in `gather_kv`). Now the candidate is claimed first, then reused only if the new `Commands::is_idle()` reports no pending GPU work. Otherwise the upload allocates fresh, as upstream does. Reuse while idle (model reload after a waited readback, the iOS jetsam case) is kept.

- Fork test `candle-core/tests/metal_upload_reuse.rs`: the pending-read case fails on `b332035e` and passes on `d6bfeb0b`. Idle reuse is checked by buffer address. `clamp_metal` failed once on `b332035e` and passed every run after the fix. Fork `--features metal` suites: 371 passed. These 3 fail on both pins: `meshgrid_with_empty_axis_metal` (known), `conv2d_grad_noncontiguous_kernel_metal`, `index_select_strided_ids_grad_metal` ("Metal index_select requires contiguous ids"). candle-nn metal: 86 passed.
- crabinfer: `gather_kv` uploads its token map with `Tensor::from_vec` again, and `tests/metal_gather_kv.rs` drops its uploads while `reshape_and_cache` is pending. That test fails on `b332035e` and passes on `d6bfeb0b`.
- `cargo test --workspace --locked`: 1867 passed, 0 failed. `scripts/check-candle-pin.sh`: OK. `scripts/metal-local.sh`: green in 27 of 29 runs. The 2 failing runs stopped in `metal_paged_attention.rs`: one was `metal_paged_attention_v1_threadgroup_guard` at `(520, 4) [9000]` (the V2 path) with max |diff| 0.508, and the other's log was not kept. When that test ran alone, it failed 1 of 60 times on `d6bfeb0b` and 0 of 60 on `b332035e`. That gap is too small to blame either pin. The test keeps all its uploads alive, so the upload path changed here is not involved. A GPU job from another executor was running at the same time. Open for 20-04.
- CLI smoke, Qwen3-0.6B Q4_K_M, `--temperature 0`, Metal (another GPU job was running at the same time): 64 tokens: 272.8 / 278.5 / 285.2 / 270.8 / 266.0 tok/s, peak 1323-1326 MB. 256 tokens: 264.9 / 269.6 / 274.2 tok/s, peak 1324-1326 MB. The `b332035e` binary in the same session: 64 tokens 265.3 / 279.2 tok/s, 256 tokens 270.3 / 271.6 tok/s, peak 1321-1327 MB. Throughput and peak memory are unchanged against 18-04's ~265 tok/s and ~1317 MB. The generated text is byte-identical across pins and runs.
- Rollback: `git revert 9972715 768c459` restores the `b332035e` pin and the fresh-`MTLBuffer` token map.

## Follow-up pin: 38147e97 (Metal arg_sort above 1024; qwen3moe clear_kv_cache; host-wait counter)
lspecian/candle `38147e97a12040ce12dbfe2ff4a37408170e1a77` is 5 commits on top of `91dc258305bed5fc26ea3ab1e61afed4532324e4` (v1.2-rebase, pushed fast-forward twice; the intermediate pin `1fac4a42` lasted one crabinfer commit). Phase 21-02.

| Fork commit | Change |
|---|---|
| `a89dd999` | metal: arg_sort correct for any last-dim size |
| `1925558c` | transformers: `GGUFQWenMoE::clear_kv_cache` |
| `c3ce75e8` | metal: count host waits (`MetalDevice::host_wait_count`) |
| `1fac4a42` | metal: keep pooled buffers across readbacks (`CANDLE_METAL_POOL_RETAIN_BYTES`); batch residency removals; `MetalDevice::fresh_allocation_count` |
| `38147e97` | metal: drop the readback retention budget again; keep the batched removals and the miss counter |

**Bugs.**
- The Metal `arg_sort_last_dim` / `sort_last_dim` (`call_arg_sort`) runs one threadgroup of `ncols_pad` threads per row, and Apple caps threadgroups at 1024 threads. For last dims above 1024 it returned a wrong order with no error.
  - On `91dc2583`, all 84 n > 1024 cases of the new test failed: n in {1025, 1500, 2048, 4097, 8192, 16384, 65536} x rows {1, 3} x asc/desc x {f32 with duplicates, u32 in [0, 128), f16}.
  - The indices were not even permutations.
  - All n <= 1024 cases passed.
- The multi-block `call_mlx_arg_sort` (unused before this pin) had two bugs of its own:
  - The merge kernel was always the `float32` instantiation, so it gave wrong orders for u32/f16/bf16/u8/i64.
  - The final index copy used the value dtype's `copy2d` kernel instead of u32, which left half the index bytes unwritten for f16/bf16.

  With the dispatch fix but the old helper, u32 at n = 4097 already sorted wrongly.
- `GGUFQWenMoE` had no `clear_kv_cache`, so a second prompt at offset 0 attended over the stale cache (`broadcast_add` shape mismatch). 19-02c deferred item 12.

**Fixes.**
- Sort dispatch (`candle-core/src/sort.rs`):

  | Last dim (padded) | Dtype | Path |
  |---|---|---|
  | <= 1024 | any with a bitonic kernel | Bitonic `call_arg_sort`, unchanged and byte-identical. Routers with E = 128/256 and Phase 22's sorts stay on this path. |
  | > 1024 | U8, U32, I64, F16, BF16, F32 | `call_mlx_arg_sort`, a multi-block merge sort (ascending). Descending is the ascending sort with each row's index order reversed (`index_select`, in `Tensor::arg_sort_last_dim`), so ties and NaN placement are the reverse of ascending. |
  | > 1024 | F64, I16, I32 and others | `bail!("Metal arg_sort: last dim {n} > 1024 is not supported for {dtype:?}")` |

  `call_mlx_arg_sort` now:
  - uses the value dtype in the merge kernel name;
  - always copies the indices with `copy2d` u32;
  - errors when the block count would not fit one partition threadgroup (more than 1023 blocks, i.e. n above about 4.19M).
- `clear_kv_cache`: `GGUFQWenMoE` -> layer -> attention -> `ConcatKvCache::reset()`.
- Wait counter:
  - `Commands` has a relaxed `AtomicU64`. It is incremented on every call of `flush_and_wait` (so `wait_until_completed` / `synchronize`) and of `flush_and_wait_current`. These are the only paths that block the CPU on GPU completion; all of them go through `ensure_completed`.
  - It counts calls, whether or not work was pending.
  - API: `MetalDevice::host_wait_count() -> u64` (per device / command queue) and `Commands::host_wait_count()`.
  - Because it is per device, tests do not need `--test-threads=1` unless they share a device.
- Pool: `drop_unused_buffers` removes swept buffers from the residency set in one commit instead of one per buffer. `MetalDevice::fresh_allocation_count()` counts pool misses. The pool policy itself (every readback sweeps unused buffers) is the same as on `91dc2583`. A retention budget (`1fac4a42`) was tried and removed; see the 21-02 SUMMARY.

**Fork tests (M4 Max, `--features metal`).**
- `tests/metal_sort.rs`: 3 passed. It covers the matrix above, offset (narrowed) inputs, and checks that F64/I32/I16 above 1024 error.
- `tests/metal_host_waits.rs`: 1 passed. Enqueue-only work (matmul, unary chain, argsort, an upload) leaves the count unchanged; `to_vec1` and `synchronize` each raise it.
- `tests/metal_pool_reuse.rs`: 1 passed. Pool-miss counter: reuse between readbacks, and a miss after a readback or `synchronize`.
- `candle-transformers --test quantized_embedding quantized_qwen3_moe_clear_kv_cache_cpu`: passes. On CPU, with a dense `expert_count = 0` tiny GGUF in a `Cursor`, it runs forward, one more token, clear, then forward again, and the logits are equal. Without the reset it fails.
- Suites:
  - `cargo test -p candle-core --features metal`: 376 passed. Only the 3 known failures remain: `meshgrid_with_empty_axis_metal`, `conv2d_grad_noncontiguous_kernel_metal`, `index_select_strided_ids_grad_metal`.
  - `--test metal_indexed_moe`: 5 passed.
  - candle-metal-kernels: 61 passed, including `mlx_sort`.
  - candle-nn metal: 86 passed.
  - candle-transformers `quantized_qwen3_moe`: 1 passed; `--features metal --test metal_moe --test quantized_embedding`: 6 passed.
  - `cargo check -p candle-core --no-default-features`: OK.

  The candle-nn and kernels results are from `1fac4a42`; `38147e97` only changes `metal_backend/device.rs` and one candle-core test.

**crabinfer.**
- `9270020` and `ca41e8d` build: each changes only the 5 `rev` lines and the candle source lines of both lockfiles. `cargo update -p candle-core` also reshuffled `windows-sys` picks, so the lockfile candle lines were rewritten in place instead. `cargo metadata --locked` is OK for both lockfiles.
- `db2d7f5` test: `crabinfer-core/tests/metal_moe_sort.rs`, both tests local-only:
  - `metal_sort_over_1024_matches_cpu`: u32 routing ids of length T*8 (T in {129, 300, 1024}) ascending; f32 `[3, 1025]` / `[3, 4096]` descending.
  - `metal_wait_counter_counts_readbacks`.
- `scripts/check-candle-pin.sh`: `candle pin OK: 38147e97...` for both lockfiles.
- Test results on `38147e97`:
  - `cargo test --workspace --locked`: 45 binaries, 1933 passed, 0 failed, 58 ignored.
  - `--test metal_moe_sort -- --ignored`: 2 passed.
  - `scripts/metal-local.sh`: green, 11/11 lib tests plus all integration tests.
  - `cargo build --release --locked -p crabinfer-cli`: OK.
- On `1fac4a42`, `metal-local.sh` failed `metal_engine_default_dtype_f16_deterministic` with `Overloaded` at `metal_engine.rs:155`.
  - This is the known admission race (20-VERIFICATION, deferred item 8): `in_flight` is released one step after the terminal token.
  - It also failed with `CANDLE_METAL_POOL_RETAIN_BYTES=0`, i.e. with the old allocator behaviour. The machine load average was 75-100.
  - No determinism assertion fired.
- Decode tok/s, Qwen3-Coder-30B-A3B Q4_K_M, `scripts/metal-moe-gate.sh` MODE=bench:
  - The binaries are line-table release builds of `91dc2583` (21-01b's profile binary) and `38147e97`, run interleaved.
  - All runs had other projects' `cargo test`/`build` running at some point and are labelled `contended=1`.
  - Results:

    | Binary | Short medians (3 runs each) | 1k medians |
    |---|---|---|
    | `91dc2583` | 53.42 / 42.86 / 58.36 | 50.97 / 36.70 / 49.63 |
    | `38147e97` | 49.53 / 55.01 | 33.29 / 47.65 |

    A third `38147e97` bench hit Metal out-of-memory while another executor's 7B f32 server was loading, and is discarded.
  - The difference is within the run-to-run noise (single runs ranged 18-72 tok/s).
  - Every run: 48/48 IndexedGguf, `host_syncs_total=0`, `nonfinite=0`, `llama_prefix_match_chars=151`.
- Rollback: `git revert ca41e8d db2d7f5 9270020` restores the `91dc2583` pin.

## Follow-up pin: cc239bac (Metal Q4_0/Q4_1/Q4_K dequant scale in float)
lspecian/candle `cc239bac21d30d26ca300a145390cce8b8d8f592` is one commit on top of `38147e97` (v1.2-rebase, pushed fast-forward). Phase 21-03.

**Bug.** The Metal `mul_mm` dequant routines (`dequantize_q4_0`, `dequantize_q4_1`, `dequantize_q4_K` in `candle-metal-kernels/src/metal_src/quantized.metal`) computed the high-nibble scale as `xb->d / 16.h`, in half. For typical Q4_K super-block scales (`d` around 1e-4), `d / 16` is below half's smallest normal (6.1e-5), so the high-nibble values lost about 1% precision. Only the matrix-matrix kernels use these routines: standard `QMatMul` over more than one row (prefill) and the routed `mul_mm` behind `indexed_moe_forward` above 8 tokens. The matrix-vector kernels (decode) were exact.
- Found by 21-03's `metal_indexed_gguf_matches_grouped`. IndexedGguf vs the dequantized F32 CPU reference reached 3.7e-3 for Q4_K mixes at T >= 9, against 3e-4 for Q8_0.
- A scratch check of one `QMatMul` ([768, 256], weights 0.1, 16 and 64 rows): Q4_K error was 4.2e-3 and 7.0e-3 before and 4.5e-4 and 5.2e-4 after. Q8_0, Q6_K and F32 stayed at 4-6e-4 throughout, which is the half staging of activations and weights in threadgroup memory, matching an F16-rounding emulation.

**Fix.** `(float)xb->d / 16.f`, as `dequantize_q5_K` already did. Q4_0/Q4_1 get the same change; their `d` is normally large enough, but the pattern is identical.

**Fork test.** `candle-core/tests/metal_q4_mm_precision.rs` compares Metal `QMatMul` against CPU dequantized F32 for Q4_0, Q4_1, Q4_K, Q8_0 and Q6_K, at 1/16/64 rows and weight scales 0.1 and 0.02. The bound is relative error <= 1e-3.
- Before the fix, Q4_K failed with 2.3e-3.
- After the fix the worst case is 2.6e-4.
- The same run passes `--test quantized_tests` (83 passed, 1 ignored) and `--test metal_indexed_moe` (5 passed).

**crabinfer.**
- `bash scripts/check-candle-pin.sh`: OK. The lockfile candle source lines were rewritten in place.
- 21-03 Metal tests: see `.planning` 21-03-SUMMARY (sweep worst 3.2e-4 quantized).
- Real model (Qwen3-Coder-30B-A3B Q4_K_M, `metal-moe-gate.sh` MODE=bench, RUNS=1, contended=1):
  - 48/48 IndexedGguf, `host_syncs_total=0`, `nonfinite=0`;
  - `llama_prefix_match_chars=151`, unchanged from `38147e97`.
- Numerics change only for Q4_0/Q4_1/Q4_K matrix-matrix matmuls on Metal: prefill, and IndexedGguf MoE above 8 tokens. Decode is unchanged.
- Rollback: `git revert` the `build: bump candle pin to cc239bac` commit (`1b38a88`) restores `38147e97`.

## Rollback
`git revert c2f74f8 5881c55 b691f99 a78a6a5` (newest first) restores the `f1bc1bba` pin. `b691f99` (Metal port) does not compile against the old candle and `c2f74f8` targets cudarc 0.19.10's bindings, so they have to be reverted together with `a78a6a5`; the test commit `5881c55` depends on the port. Tag `crabinfer-v1.1-base` keeps `f1bc1bba` reachable on lspecian/candle.
