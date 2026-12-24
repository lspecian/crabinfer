# Qwen4-35B-A3B on the Mac: Phase 23 gate (QWN4-01..07)

Date: 2026-12-24
Branch: v1.2-p23 (worktree `.claude/worktrees/p23`)
crabinfer commit: `f68b060` (gate script `scripts/qwen4-gate.sh`, on top of the last Phase 23 code commit `1ff5489`). The gate ran on this commit with a clean tree (`git_sha=f68b060`, no `-dirty`).
candle pin: `cc239bac21d30d26ca300a145390cce8b8d8f592` (lspecian/candle `v1.2-rebase`; `scripts/check-candle-pin.sh` OK). The fork was not changed in Phase 23.
Machine: Apple M4 Max, 128 GB unified memory, macOS 27.2.1 (26B131).
Reference of record: Homebrew llama.cpp `version: 1.1.1 (build 12977, commit 1579b0254)` (`llama_build_match=yes` against `golden/qwen4/README.md`). No MLX arm (orchestrator decision; see the spike record).

**Gate model:** bartowski `Qwen4-35B-A3B-Q4_K_M.gguf`.
- Size 37,308,182,816 bytes, sha256 `e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7`, equal to the Hugging Face LFS oid (`sha256_verified=yes`).
- `general.architecture=qwen4exp`, `block_count=41` (40 trunk layers + the MTP block `blk.40`, which is ignored), `nextn_predict_layers=1`, `context_length=1048576`.
- mmproj: `mmproj-Qwen4-35B-A3B-f16.gguf`, 899,283,168 bytes, sha256 `96366d806953a079b225b2357bda77c5bed90712d0147e2815f6747667c7bbad` (= LFS oid).
- tokenizer.json: `Qwen/Qwen4-35B-A3B` `tokenizer-compat/tokenizer.json`, 13,305,274 bytes, sha256 = LFS oid `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`.

## Summary

| Roadmap criterion | Requirement | Result |
|---|---|---|
| 1. Spike recorded, go/no-go made | QWN4-01 | **met**: [qwen4-35b-a3b-spike.md](qwen4-35b-a3b-spike.md) records the `qwen4exp` arch, tensor layout, tokenizer and template rules and the llama.cpp b12977 runs on this machine; it ends `Decision: GO` (bartowski Q4_K_M GGUF on Metal). |
| 2. Quantized GGUF loads on Metal; greedy output agrees with the reference (per-layer, then top-1) | QWN4-02, QWN4-03 | **met**: loads in 4.67 s in process (6.2 s serve start to /ready), 22.29 GB on the GPU, PLE table host-resident. 10 llama-eval-callback nodes agree to a worst relative sum diff of **9.3e-5** (edge 2.8e-3, print rounding). Greedy vs llama-simple: p0 and p2 byte-identical over 64 tokens; p1 and the 2,704-token QSA-active prompt first diverge at near ties (top-2 gap 0.0394 and 0.0573 nats, < 0.1); teacher-forced 61/64 and 30/32. |
| 3. Chat through `serve` and the CLI, recurrent state per sequence; prefix cache, speculation and int8 KV off | QWN4-04, QWN4-05 | **met**: thinking off answers "The capital of France is Paris."; thinking high returns `reasoning_content` plus "17 × 23 = **391**". `/metrics` `crabinfer_hybrid_recurrent 1`, `crabinfer_prefix_cache_enabled 0`, `crabinfer_spec_enabled 0`. `--spec ngram` and `--kv int8` are refused before any load. Shared prefix across a restart is equal with 0 prefix hits; concurrent vs sequential diverges only at a recorded near tie. `crabinfer run` and `crabinfer chat` pass. |
| 4. Image + prompt through `serve` (OpenAI image parts) and the CLI; the answer matches the reference description | QWN4-07 | **met**: shapes.png and mathv-1327.jpg answers match the llama.cpp descriptions (quoted below). Prompt tokens equal the reference (221 and 185). `crabinfer run --image` output is byte-identical to serve. A 2,950-token image prompt (QSA selection active) answers correctly on both Metal decode paths. |
| 5. Scripted manual run records load time, tok/s and reference agreement into docs/validation | QWN4-06 | **met**: this record, from `MODE=gate bash scripts/qwen4-gate.sh` (summary block below). tok/s has no target in Phase 23: short **42.64**, ~1k **39.06**, ~4k **37.62** tok/s (median of 3, quiet checks passed, ITL cross-check exact). |
| Phase 23 gate | | **PASS** (last line) |

## Method
- Command: `OUT=<scratch>/p23-14/gate MODE=gate bash scripts/qwen4-gate.sh` (full console output in `scratchpad/p23-14-gate.txt`, per-arm logs in `scratchpad/p23-14/gate/`). Defaults: `RUNS=3`, `GEN_TOKENS=256`, `MAX_MODEL_LEN=8192`, `LOAD_MAX=8`, `LOAD_ABORT=12`, `QUIET_WAIT=3600` (timed arms), `CHECK_WAIT=300` (correctness arms), `PORT=18494` (OrbStack holds 18080), smoke on 18490.
- Arms, strictly sequential (the script never has two GPU users at once):
  1. **prepare**: `MODE=verify scripts/qwen4-model.sh` (sizes and sha256 of the GGUF, mmproj and tokenizer), `MODE=check scripts/qwen4-ref.sh` (references present, llama.cpp build matches), GGUF header, release build, `cargo test --no-run` of the real-model test binary.
  2. **pre-gate regression**: cpu-only core lib, server lib, `scripts/metal-local.sh`, candle pin.
  3. **Arm R** (agreement, in process): `CRABINFER_TEST_MODEL=<gguf> CRABINFER_TEST_MMPROJ=<mmproj> CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --locked --lib real_qwen4 -- --ignored --nocapture --test-threads=1` (the 23-07 tests plus the 23-03 header and 23-11 mmproj tests).
  4. **Arm S** (serve): `crabinfer serve --model <gguf> --max-model-len 8192` (no `--serving`, no other model flags; qwen4exp selects the serving engine and loads the sibling mmproj by itself). Load time, RSS, `/v1/tokenize` ids, `/metrics`, decode tok/s at three contexts.
  5. **Arm C** (chat, images, refusals): `MODE=all scripts/qwen4-smoke.sh` (23-10 / 23-10b / 23-13).
  6. **Arm L** (llama.cpp context, our server stopped): `llama-bench -m <gguf> -p 512 -n 128 -r 3` and `-p 0 -n 128 -d 1024,4096 -r 3`.
  7. verdict: PASS iff prepare, pre-gate, `ref_layers`, `ref_greedy`, all real tests, `tokenizer_check`, the three `/metrics` values, `smoke` and `smoke_image` pass and all three tok/s medians are recorded (any value).
- **Quiet machine** (logic copied from `scripts/metal-moe-gate.sh`): before every arm and every timed run the script waits until pgrep finds no foreign heavy job (cargo test/build/bench/run, rustc, `metal-*`, crabinfer servers or test binaries, llama.cpp tools, mlx_lm, kv_quality, xcodebuild) and the 1-minute load average is below 8. During each timed run it samples the load every second; a run whose load rose above 12 is discarded and retried. OrbStack, Chrome and VS Code CPU is recorded with each run. Nothing outside the script was killed or signalled; the script stops only the servers it started. The real-model lock `/private/tmp/claude-501/qwen4-real.lock` was held from Arm R through Arm L.
- **Background during the gate:** another project's `cargo build` / `cargo test --release` jobs (signal-api) and OrbStack (150-705% CPU, ps decaying average) ran throughout. The timed checks waited 30-720 s for quiet windows; the 1k run 3 waited 720 s. Every timed run of Arm S passed its quiet check and none was discarded (`tok_s_*_basis=quiet`). `contended=0` for the gate's own timed runs. The smoke's internal timing points (not the gate's numbers) saw load up to 9.2 and report `smoke_contended=1`.
- **Timing:** streamed `/v1/chat/completions`, temperature 0, thinking off (`chat_template_kwargs.enable_thinking=false`), 256 generated tokens. decode tok/s = (n-1) / (t_last - t_first) over the SSE content deltas; cross-checked against the `crabinfer_inter_token_latency_seconds` `_sum/_count` delta per request (more than 10% apart sets `timing_mismatch=1`; every run agreed to 0.02 tok/s). One discarded 32-token warm-up first.
- **Prompts:** short = "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. Use many paragraphs." (the 23-10 smoke prompt, 46 tokens). ~1k = the leading part of `golden/qwen4/long_prompt.txt`, ~4k = `long_prompt.txt` twice, each cut at a sentence or paragraph boundary by binary search on `/v1/tokenize` until the chat count was in 950-1,050 (991) and 3,900-4,100 (3,988), plus "Continue the text above in several long paragraphs." The 4k prompt is past the 2,051-token dense QSA bound, so QSA selection is active in every decode step.

## Summary block (`scripts/qwen4-gate.sh`)

```
mode=gate
git_sha=f68b060
git_branch=v1.2-p23
candle_rev=cc239bac21d30d26ca300a145390cce8b8d8f592
candle_pin=ok
machine=Apple M4 Max, 128 GB
macos=27.2.1 (26B131)
loadavg_1m_start=10.89
gen_tokens=256
max_model_len=8192
runs=3
load_max=8
load_abort=12
gguf_bytes=37308182816
gguf_sha256=e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7
mmproj_bytes=899283168
mmproj_sha256=96366d806953a079b225b2357bda77c5bed90712d0147e2815f6747667c7bbad
tokenizer_sha256=acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
sha256_verified=yes
ref_check=ok
llama_build=version: 1.1.1 (build 12977, commit 1579b0254)
llama_build_match=yes
long_tokens=2704
gguf_arch=qwen4exp
block_count=41
nextn_predict_layers=1
context_length=1048576
build=ok
test_build=ok
prepare=PASS
pregate=pass (core cpu-only: 1600 passed, 0 failed, 9 ignored; server: 260 passed, 0 failed, 1 ignored; metal-local: 345 passed, 1 failed)
ref_tests=ok. 7 passed; 0 failed; 0 ignored; 0 measured; 1645 filtered out (rc=0, none failed)
ref_wall_s=267
ref_layers=PASS
ref_layers_max_rel_sum=9.291e-5
ref_layers_max_rel_edge=2.849e-3
ref_layers_top1=11751 (" Paris") gap=0.6810
ref_greedy=PASS
first_div=p0:none,p1:9,p2:none,long:8
gap_at_div=p0:-,p1:0.0394,p2:-,long:0.0573
near_ties=2 (p1@9 gap 0.0394, long@8 gap 0.0573)
min_top2_gap=p0:0.0205@1
min_top2_gap_per_prompt=p0:0.0205@1,p1:0.0394@9,p2:0.0404@5,long:0.0573@8
ref_tf_agree=p0:64/64,p1:61/64,p2:64/64,long:30/32
ref_long_ref_rank=3:0.0916
ref_long_qsa_calls=320 (decode 310, full top-k 310)
qwen4_load_s_inproc=4.67
qwen4_gpu_alloc_bytes=22293266432
qwen4_gpu_alloc_now_bytes=23632478208
qwen4_rss_delta_mb=22507
qwen4_moe_executor=[IndexedGguf]
ref_mmproj_f32=real_qwen4_mmproj_encode F32: load 7.49s; encode (preprocess + ViT + readback) ["235ms", "194ms", "194ms"]
ref_mmproj_f16=real_qwen4_mmproj_encode F16: load 10.62s; encode (preprocess + ViT + readback) ["206ms", "177ms", "176ms"]
ref_mmproj_f16_vs_f32=F16 vs F32: max abs diff 0.0757 (peak 1.711), cosine 0.999804
ref_mmproj_4mp=real_qwen4_mmproj_encode_4mp F16: 4000x3000 -> 1760x2336, 4015 tokens; preprocess 2011ms, total 14.68s
load_s=6.2
rss_mb=24072
gpu_allocated_bytes=26764722176
vision=true
tokenizer_check=ok
hybrid_recurrent=1
prefix_cache_enabled=0
spec_enabled=0
prompt_tokens_short_tokenize=45
prompt_tokens_1k=991
prompt_tokens_4k=3988
tok_s_short_median=42.64
tok_s_short_runs=42.64,42.66,42.59
tok_s_short_basis=quiet
itl_tok_s_short=42.64
ttft_ms_short=224.8
prompt_tokens_short=46
tok_s_1k_median=39.06
tok_s_1k_runs=39.06,37.3,41.51
tok_s_1k_basis=quiet
itl_tok_s_1k=39.06
ttft_ms_1k=3130.4
prompt_tokens_1k_usage=992
tok_s_4k_median=37.62
tok_s_4k_runs=37.05,37.72,37.62
tok_s_4k_basis=quiet
itl_tok_s_4k=37.62
ttft_ms_4k=12934.2
prompt_tokens_4k_usage=3989
pp_tok_s_4k=308.4
timing_mismatch=0
gpu_allocated_bytes_after=26914668544
rss_mb_after=11236
smoke=PASS
smoke_image=PASS
refuse_spec=ok
refuse_int8=ok
smoke_crabinfer_hybrid_recurrent=1
smoke_crabinfer_prefix_cache_enabled=0
smoke_crabinfer_spec_enabled=0
chat_off=ok
chat_high=ok
concurrent_equal=near_tie (first divergence at a top-2 gap < 0.1)
concurrent_div_p1=step 13: sequential ' are' (top-2 gap 0.0311, concurrent rank 2), concurrent ' (' -> near_tie
concurrent_div_p2=none
shared_prefix_equal=ok
smoke_prefix_cache_hits_total=0->0
smoke_prefix_cache_hits_total_restart=0
cli_run=ok
cli_chat=ok
legacy_run=ok
img_load_s=4.72
img_vision=true
smoke_gpu_allocated_bytes_vision=34817785856
img_shapes=ok
img_shapes_prompt_tokens=221
img_shapes_ttft_ms=866.0
img_shapes_gen=156 tokens, 42.22 tok/s, finish stop
img_math=ok
img_math_prompt_tokens=185
img_math_ttft_ms=723.9
img_math_gen=300 tokens, 35.64 tok/s, finish stop
img_http_400=ok
img_long_gpu=ok
img_long_gpu_prompt_tokens=2950
img_long_gpu_ttft_ms=16294.0
img_long_gpu_gen=58 tokens, 33.66 tok/s, finish stop
img_long_host=ok
img_long_host_prompt_tokens=2950
img_long_host_ttft_ms=15046.3
img_long_host_gen=51 tokens, 7.16 tok/s, finish stop
cli_image=ok
smoke_refuse_spec_msg=speculative decoding is not supported for qwen4exp: draft rollback needs recurrent-state snapshots (QWN4-09); remove --spec/--draft-model
smoke_refuse_int8_msg=quantized KV (--kv int8) is not supported for qwen4exp (hybrid recurrent model; not validated, QWN4-05); use --kv auto
smoke_tok_s=short 41.19, 2k 38.62, 4k 37.49 (smoke, one run each)
smoke_contended=1
smoke_rc=0
llama_bench_tg128=51.96
llama_bench_pp512=714.92
llama_bench_tg128_d1024=51.30
llama_bench_tg128_d4096=50.50
llama_bench_load=7.75->6.32 (quiet=1)
ratio_vs_llama=0.821
ratio_vs_llama_1k=0.761
ratio_vs_llama_4k=0.745
ratio_prefill_vs_pp512=0.431
loadavg_1m_end=6.32
contended=0
verdict=PASS
Phase 23 gate: PASS
```

Left out of the block above: `model=`, `out=`, `bg_start=orbstack_cpu=257 chrome_cpu=7 vscode_cpu=3`, `prepare_result=PASS`, `loadavg_1m_arm_r=7.81`, `loadavg_1m_arm_c=7.01` and the nine `run=` lines, which are in the per-run table under Throughput. The summary has no `warning=` or `failure=` lines. `metal-local: 345 passed, 1 failed` is the informational F16 spec suite (see Pre-gate); `metal-local.sh` exits 0.

## Pre-gate regression (same run)
- cpu-only core lib (`--no-default-features --features cpu-only,providers,test-fixtures --lib`): 1600 passed, 0 failed, 9 ignored.
- crabinfer-server lib: 260 passed, 0 failed, 1 ignored (the real-tokenizer template test).
- `bash scripts/metal-local.sh`: exit 0. In-crate `metal_*`: 52 passed (including the Qwen4 fixture, GDN, QSA, multimodal and qmatmul-offset tests); integration Metal tests passed; metal-spec-suite F32: 143 passed (PASS). The F16 suite is informational and had 1 failure, `draft::verify::equivalence_tests::equivalence_prefix_preempt`, the same pre-existing failure 23-05, 23-06, 23-07, 23-08, 23-10b and 23-12 recorded. It is speculative decoding on F16, unrelated to Qwen4 (which refuses speculation).
- `bash scripts/check-candle-pin.sh`: OK (`cc239bac`).

## Load and memory
| | Value | Source |
|---|---|---|
| In-process load (`real_qwen4_load`, warm page cache) | **4.67 s** (23-07: 6.39-8.86 s, 23-10b: 5.23 s) | Arm R |
| GPU allocated after the in-process load | **22,293,266,432 B** (22.3 GB, same as 23-07) | Arm R |
| GPU after all in-process tests (KV for 3,072 tokens, 2 state slots, scratch) | 23,632,478,208 B | Arm R |
| RSS delta of the in-process load | 22,507 MB (includes Metal buffers; unified memory) | Arm R |
| `serve` start to `/ready` (`--max-model-len 8192`, mmproj auto-loaded) | **6.2 s** (smoke serve at 32k: 5.24 s; image server: 4.72 s; restart 4.69 s) | Arm S / C |
| Weights on the GPU (server log, measured) | 22.43 GiB, including the F32 vision tower | Arm S log |
| Host-resident PLE table | 13.11 GiB mmap (`per_layer_token_embd`, Q5_0, rows gathered on the host; not counted as GPU weights) | Arm S log |
| Vision tower | F32, loaded in 0.52 s; +1.79 GB GPU vs text-only (34.82 GB vs 33.03 GB at 32k in 23-10/23-13). `CRABINFER_QWEN4_VISION_DTYPE=f16` halves it (cosine 0.9998 vs F32); `--mmproj none` skips it | Arm S log, 23-13 |
| State reserve | 16 slots x 76.7 MB = 1,226.6 MB at `max_model_len 8192` (108.1 MB/slot at 32k: 1.73 GB) | Arm S log |
| `crabinfer_gpu_allocated_bytes`, serve at 8k after load / after the timed runs | 26,764,722,176 / 26,914,668,544 B | Arm S |
| `crabinfer_gpu_allocated_bytes`, serve at 32k (smoke) | 34,817,785,856 B | Arm C |
| Server RSS after load / after the timed runs | 24,072 MB / 11,236 MB (the drop is macOS reclaiming mmapped file pages; GPU allocation did not drop) | Arm S |
| CLI peak (`crabinfer run`, 1 slot, 4k context) | 23,112 MB (text), 23,121 MB (with an image) | Arm C |

The MoE executor resolved to IndexedGguf on every layer (`qwen4_moe_executor=[IndexedGguf]`). The GDN scan runs on the ported Metal kernel (23-06); QSA decode past 2,051 tokens runs on the masked paged kernel (23-10b).

## Agreement with llama.cpp (QWN4-03)
**Per layer** (`real_qwen4_layers_vs_llamacpp`): prompt "The capital of France is" (ids `[760, 6511, 314, 9338, 369]`), prefill through `forward_rows([4])`, against `llama-eval-callback -n 1 -c 256` (b12977, `golden/qwen4/evalcb_summary.json`). Gate: relative sum diff < 5e-2 and max edge |d| < 5e-2 · max|ref edge|.

| node (graph order) | sum ours | sum llama.cpp | rel sum | edge max\|d\| | rel edge |
|---|---|---|---|---|---|
| model.input_embed | -0.943430 | -0.943430 | 2.88e-7 | 4.99e-5 | 2.85e-3 |
| ple_embd | 11.869263 | 11.869263 | 2.57e-8 | 5.00e-5 | 1.05e-4 |
| linear_attn_out-0 (GDN) | 54.849639 | 54.844543 | 9.29e-5 | 1.93e-4 | 3.16e-4 |
| l_last-0 | 19.200442 | 19.200865 | 2.20e-5 | 6.14e-5 | 3.89e-4 |
| l_last-1 (PLE layer) | 20.658375 | 20.657049 | 6.42e-5 | 7.12e-5 | 4.51e-4 |
| attn_output-3 (gated attention) | -18.341135 | -18.340483 | 3.56e-5 | 1.53e-4 | 2.82e-4 |
| l_last-3 | 42.308005 | 42.305634 | 5.60e-5 | 6.30e-5 | 2.02e-4 |
| l_last-39 | 391.839215 | 391.863434 | 6.18e-5 | 2.30e-3 | 6.73e-4 |
| result_norm | 145.827111 | 145.834732 | 5.23e-5 | 1.69e-3 | 4.22e-4 |
| result_output (logits) | -271571.159584 | -271559.187500 | 4.41e-5 | 8.99e-4 | 1.42e-4 |

- Worst: rel sum **9.3e-5**, rel edge **2.8e-3**. The 2.8e-3 is on `model.input_embed`, whose values are at most 0.0175 while the reference prints 4 decimals (print rounding). Every other node is below 7e-4.
- Our top-1 is " Paris" (11751) with a top-2 gap of 0.681 nats.
- These are the same numbers as 23-07 and 23-10b to the printed digit. The thresholds are about 50x above the observed maxima; 23-07 noted they could be tightened to 5e-3. They were not changed.

**Greedy** (`real_qwen4_greedy_vs_llamacpp`): raw prompts, no template, no BOS, 64 greedy tokens against `llama-simple -n 64` (b12977). Our tokenizer.json ids equal llama-tokenize's for all prompts (asserted in the test, and again through `/v1/tokenize` in Arm S). Agreement is judged on text (our decoded prefix must stay a prefix of llama.cpp's continuation); a first divergence passes only at a near tie (top-2 gap < 0.1 nats, the 23-07 rule). Teacher-forced: llama.cpp's continuation fed back, counting how often our top-1 is llama.cpp's token (informational).

| prompt | first divergence | top-2 gap at divergence | llama.cpp's token (our rank:gap) | agreed tokens | teacher-forced | min top-2 gap (step) |
|---|---|---|---|---|---|---|
| p0 "Write a short story about a lighthouse keeper." | none | - | - | 64/64 | 64/64 | 0.0205 (1) |
| p1 "Explain how a hash map works, step by step." | 9 | **0.0394** | 2:0.0394 | 9/64 | 61/64 (misses 9: 0.039, 13: 0.006, 17: 0.178) | 0.0394 (9) |
| p2 "The capital of France is" | none | - | - | 64/64 | 64/64 | 0.0404 (5) |
| long (2,704 tokens, QSA active) | 8 | **0.0573** | 3:0.0916 | 8/32 | 30/32 (misses 8: 0.092, 24: 0.060) | 0.0573 (8) |

- p1 at step 9: we continue "maps keys to values", llama.cpp "stores key-value pairs"; llama.cpp's token is our second choice.
- **Long context / QSA** (`real_qwen4_long_context_vs_llamacpp`): 2,704 tokens (676 complete 4-token blocks, more than the 512-block top-k), ids sha256 equal to llama-tokenize's. QSA ran 320 times (10 attention layers x 32 forwards); all 310 decode calls selected a full 512-block top-k. First divergence at step 8 (gap 0.0573): we continue "the last inspection", llama.cpp "the maintenance behind it". llama.cpp's token is our third choice there, 0.092 nats below our top-1, which is the one caveat on the near-tie rule (23-07). The teacher-forced pass tracks llama.cpp at every non-tie step.
- These are bit-identical to 23-07 (before the Metal QSA decode kernel), 23-10b (after it) and 23-12 (after M-RoPE): the image work and the QSA decode kernel did not move any text-only number.
- Mutation evidence from the fixture work: a wrong PLE cut rule fails `qwen4_ple_rows_match_llamacpp` (23-03); the GDN L2-norm epsilon bug was found by the node comparison (23-04); 1-D instead of 3-D positions on image rows, indexer queries or pooled keys fail the multimodal logprob gate (23-12). On the tiny fixtures CrabInfer matches llama.cpp's 16 greedy ids exactly on CPU and Metal, dense and QSA (23-04/23-05/23-06), and llama-mtmd-cli's 8 ids with images (23-12).

## Throughput (record only)
**No target in Phase 23** (orchestrator decision). The levers, in order, are listed in 23-RESEARCH "Performance budget": a fused HC mix/combine kernel, the GDN conv folded into the scan kernel, the 21-02 buffer pool, paged-attention tuning. Bytes read per token are about 3.17 GB (1.8x Qwen3-30B-A3B); the 546 GB/s ceiling is about 172 tok/s.

| Context (prompt tokens) | CrabInfer median | Runs | ITL cross-check | TTFT (median) | llama.cpp, this gate (Arm L) | llama.cpp, recheck after the gate | llama.cpp, spike (load ~5) |
|---|---|---|---|---|---|---|---|
| short (46) | **42.64** | 42.64, 42.66, 42.59 | 42.64 | 225 ms | 51.96 (tg128) | 61.37 | 78.18 |
| ~1k (991 / 992) | **39.06** | 39.06, 37.30, 41.51 | 39.06 | 3.13 s | 51.30 (tg128 @ d1024) | - | 76.17 |
| ~4k (3,988 / 3,989; QSA active) | **37.62** | 37.05, 37.72, 37.62 | 37.62 | 12.93 s | 50.50 (tg128 @ d4096) | 59.78 | 72.97 |
| prefill | 308 tok/s (4k TTFT) | | | | 714.92 (pp512) | 921.72 | 1363.62 |

**Per-run conditions** (1-minute load average start / end / max during the run, OrbStack CPU):

| Run | tok/s | TTFT | load start / end / max | OrbStack % | Status |
|---|---|---|---|---|---|
| short 1 | 42.64 | 672.6 ms | 7.92 / 7.61 / 7.92 | 255 | clean (after a 60 s quiet wait) |
| short 2 | 42.66 | 224.8 ms | 7.61 / 7.20 / 7.61 | 222 | clean |
| short 3 | 42.59 | 215.9 ms | 7.20 / 7.19 / 7.20 | 250 | clean |
| 1k 1 | 39.06 | 2,734.7 ms | 7.19 / 6.71 / 7.19 | 207 | clean |
| 1k 2 | 37.30 | 4,678.1 ms | 5.52 / 7.46 / 7.46 | 235 | clean |
| 1k 3 | 41.51 | 3,130.4 ms | 7.45 / 7.37 / 7.49 | 577 | clean (after a 720 s quiet wait) |
| 4k 1 | 37.05 | 12,934.2 ms | 7.37 / 6.58 / 7.37 | 504 | clean |
| 4k 2 | 37.72 | 12,634.0 ms | 6.58 / 6.50 / 7.42 | 151 | clean |
| 4k 3 | 37.62 | 13,605.0 ms | 6.50 / 7.01 / 7.01 | 154 | clean |
| llama-bench (Arm L) | tg128 51.96 (samples 57.8, 47.5, 50.6); pp512 714.9 (855.8, 693.9, 595.1); d1024 51.30; d4096 50.50 | | 7.75 / 6.32 | 670 | quiet check passed |

- `timing_mismatch=0`: SSE and ITL agree to 0.02 tok/s in every run. `contended=0` for these runs (load stayed under 8; the 12 discard limit was never reached).
- **4k stays at 0.88x of short.** Before 23-10b the 4k point was 6.25-6.98 tok/s (the host-gather QSA path); the masked paged decode kernel took it to 30.33 (same build A/B at load ~5) and later runs keep it within about 10% of short. On this gate the image smoke's host-path A/B (`CRABINFER_QWEN4_QSA=host`) still shows the old cost: 7.16 tok/s vs 33.66 on the default GPU path for the same 2,950-token image prompt.
- **The llama.cpp numbers measured today are lower than the spike's** and they vary within a run (tg128 samples 57.8 -> 47.5; pp512 856 -> 595). A manual recheck under the lock after the gate (load 5.1 -> 6.5, OrbStack 705%) gave tg128 61.37, pp512 921.72 and d4096 59.78. Same binary as the spike (Homebrew llama.cpp 1.1.1 / ggml 1.2.0, installed 2026-12-16). OrbStack's VM was at 500-700% CPU during both llama.cpp runs, against 150-580% during ours; I read the gap as memory-bandwidth contention, but did not prove it. So:
  - against the gate-run llama-bench: `ratio_vs_llama` 0.821 short, 0.761 at 1k, 0.745 at 4k;
  - against the spike's reference numbers (load ~5): **0.545** short (42.64 / 78.18), 0.513 at 1k, 0.516 at 4k. The spike ratio is the conservative one and the one to quote. It is in line with Phase 21's 51% on Qwen3-30B-A3B and above the research estimate of 25-40 tok/s before kernel fusion.
- **Prefill is the largest gap.** 4k TTFT is 12.6-13.6 s (308 tok/s); 1k TTFT is 2.7-4.7 s (about 320 tok/s). llama.cpp's pp512 is 715-1,364 tok/s depending on the day. Prefill chunks past the 2,051-token bound still use the host QSA path (one readback per chunk per attention layer plus a mask upload, 23-10b), and the dense part of prefill runs the per-sequence stateful blocks without fusion.
- Earlier, contended numbers for comparison (same prompts as the smoke): 23-10 32.7 / 31.5 / 6.25 tok/s (short / 1.9k / 4k), 23-10b final 26.1 / 28.8 / 25.9 (load 12-24), 23-12 38.4 / 36.1 / 31.5, 23-13 37.7 / 36.5 / 32.4. The smoke inside this gate: 41.19 / 38.62 / 37.49 (one run each, `smoke_contended=1`).

## Serving gates (QWN4-04, QWN4-05)
`/metrics` on the gate server (Arm S) and the smoke server: `crabinfer_hybrid_recurrent 1`, `crabinfer_prefix_cache_enabled 0`, `crabinfer_spec_enabled 0`.

Startup log of `crabinfer serve --model <gguf> --max-model-len 8192` (one line per forced decision):
- `qwen4exp needs the serving engine; --serving implied`
- `qwen4exp: speculative decoding off (--spec auto resolves to none; draft rollback needs recurrent-state snapshots, QWN4-09)`
- `qwen4exp: prefix cache disabled (recurrent state is not cached with KV blocks, QWN4-09)`
- `qwen4exp: max_num_seqs 64 clamped to 16 recurrent state slots (CRABINFER_QWEN4_STATE_SLOTS)`
- `qwen4exp: weights on the GPU 22.43 GiB (measured), host-resident PLE table 13.11 GiB (mmap, host RAM; not counted as GPU weights)`
- `qwen4 state: 16 slots x 76.7 MB = 1226.6 MB reserved (max_model_len 8192, 16 slots configured)`

Refusals (the server exits non-zero before the weight load; messages verbatim from this gate):
- `--spec ngram`: "speculative decoding is not supported for qwen4exp: draft rollback needs recurrent-state snapshots (QWN4-09); remove --spec/--draft-model"
- `--kv int8`: "quantized KV (--kv int8) is not supported for qwen4exp (hybrid recurrent model; not validated, QWN4-05); use --kv auto"
- Also refused (23-08 `hybrid_gate_` tests, not re-run here): `--draft-model`, `--kv k8v4`, `--swap-space` / `--host-kv-cache-mib` ("... are not supported for qwen4exp ... preemption recomputes for hybrid models"), TP/PP > 1. `--workers > 1` is forced to 1 with a warning.

Per-sequence state:
- **Shared prefix** (Pitfall 4): two requests with a 105-token common system prompt, then a restart and the second request alone: same text ("A member may borrow up to eight books at once, and they can keep them for three weeks."), `crabinfer_prefix_cache_hits_total` 0 -> 0 and 0 after the restart.
- **Concurrent vs sequential:** `concurrent_equal=near_tie`. Prompt 1 diverges at step 13, where the sequential run's top-2 gap is 0.0311 (sequential ' are', concurrent ' (' which is the sequential rank 2); prompt 2 is identical. This is deterministic and the same as 23-10, 23-10b, 23-12 and 23-13. The gate rule (23-10b, owner-approved policy change) is the 23-07 near-tie rule: a first divergence passes only at a top-2 gap < 0.1. The likely cause, from reading the code and not bisected: candle's Metal `QMatMul::fwd` uses the mv kernel for one row and the mm kernel for two or more rows, which reduce in a different order, so a two-sequence decode batch shifts logits by about 0.03-0.06 nats. Sequential runs are deterministic; four identical concurrent requests agree with each other. Engine fixture tests (23-08, 23-12) prove state isolation under concurrency, recompute preemption (24-29 preemptions, re-attach of images after each), slot reuse and a shared prefix.
- Concurrency cap: `max_num_seqs` is clamped to the 16 state slots; a 17th concurrent request gets HTTP 503.

## Chat (QWN4-04)
Through `crabinfer serve` (`/v1/chat/completions`, temperature 0):
- **Thinking off** (`chat_template_kwargs.enable_thinking=false`, golden `chat_off.req.json`): "The capital of France is Paris." (equal to llama-server's `chat_off.json`).
- **Thinking high** (`reasoning_effort=high`, golden `chat_high.req.json`; 35 prompt tokens, 135 completion tokens, finish stop):
  - `reasoning_content` (189 chars): "The user asks a simple multiplication: 17 × 23. Let me compute: 17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391. They said "Show the result." So just give the answer, maybe with brief working."
  - `content`: "17 × 23 = **391** Quick breakdown: - 17 × 20 = 340 - 17 × 3 = 51 - 340 + 51 = **391**" (llama-server `chat_high.json` also has 135 tokens and "17 × 23 = **391**").
- Accepted efforts: xhigh, high (default), low, off, none = off; `medium` maps to high (owner policy, 23-10). Precedence: `reasoning_effort` > `chat_template_kwargs.reasoning_effort` > `enable_thinking`; conflicting settings never error. The template renders identically to transformers on 7 golden cases, string for string and id for id (23-09).

Through the CLI (in-process serving engine, no HTTP):
- `crabinfer run --model <gguf> --prompt "The capital of France is" --max-tokens 16 --temperature 0`: " Paris. The capital of France is not London. Therefore, the capital of France" (16 tokens, 43.6 tok/s, TTFT 109 ms, peak 23,112 MB). This is the start of llama-simple's p2 continuation.
- `crabinfer chat --reasoning-effort off`: "What is 2+2? Answer with a number." -> "4", no `[thinking]` block.
- Regression: `crabinfer run` on SmolLM2-360M still goes through engine.rs (" Paris. Paris is the capital of").

## Images (QWN4-07)
`crabinfer serve` accepts OpenAI `image_url` parts with `data:image/(png|jpeg|jpg|webp);base64,` URLs (http(s) URLs are a 400, `img_http_400=ok`). The mmproj next to the model loads automatically (`--mmproj PATH|none`). Images above `--max-image-pixels` (default **4,194,304** px) are downscaled preserving aspect (`smart_resize`, Pillow-compatible bicubic, min 65,536 px). Thinking off, temperature 0, image part first, then "Describe this image.".

**shapes.png** (`docs/validation/assets/qwen4/shapes.png`, 512x384, 192 image tokens): prompt tokens **221** (llama-server: 221), TTFT **866 ms** including the ViT (llama-server: 0.65 s; spike image prefill 340 t/s), 156 tokens at 42.22 tok/s, finish stop. Identical text to 23-13.

> This image is a simple, bold graphic composition featuring three primary colors against a solid blue background.
> - **Background:** The entire canvas is a uniform, vibrant blue.
> - **Shapes:** There are two distinct geometric shapes placed side-by-side in the center of the frame.
>     - On the left is a solid red circle.
>     - On the right is a solid yellow square.
>
> The style is minimalist and flat, with no gradients, shadows, or textures. ...

llama.cpp reference (`golden/qwen4/img_shapes.json`):

> This image is a simple, bold graphic composition featuring three distinct geometric shapes against a solid background.
> - **Background**: The entire canvas is a uniform, vibrant blue.
> - **Red Circle**: On the left side of the image, there is a large, solid red circle. ...
> - **Yellow Square**: To the right of the red circle, there is a solid yellow square. ...

Match: blue background, red circle on the left, yellow square on the right; the opening sentence and the Background bullet are nearly word for word the same. `crabinfer run --image shapes.png --prompt "Describe this image." --reasoning-effort off` prints byte-identical text ("image attached: ... 512x384 -> 192 tokens", 157 tokens, 38.6 tok/s, TTFT 883 ms, prompt 221, peak 23,121 MB).

**mathv-1327.jpg** (Qwen demo image, 401x393, not committed): prompt tokens **185** (reference 185), TTFT 724 ms, 300 tokens at 35.64 tok/s, finish stop.

> This image is a minimalist black-and-white line drawing composed of geometric shapes arranged in an abstract, overlapping composition. ...
> - **A square**: Positioned near the center of the image, drawn with clean, thin black lines. ...
> - **Four circles**: Varying in size, they overlap and intersect with the square and with each other: one large circle is located in the upper right ... another large circle is in the lower left ... a medium-sized circle sits above and to the left of the square, touching its top-left corner ... a small circle is in the lower right ...
>
> The circles appear to be tangent or intersecting with the square's corners ...

llama.cpp reference: "a minimalist black-and-white line drawing ... **A square**: Positioned near the center ... **Four circles** ... upper right ... lower left ... upper left ... lower right ... tangent or intersecting at the corners of the square". Match; the reference calls the lower-left circle "medium-large".

**Long image prompt** (shapes.png + the 2,704-token story + "Ignore the story above. Describe the image instead...", 2,950 tokens, past the dense QSA bound, so QSA has to select the image blocks at the start of the prompt):
- default GPU decode path: "The image features a solid royal blue background. On the left side, there is a large, bright red circle. To its right, there is a bright yellow square. ..." (TTFT 16.3 s, 33.66 tok/s);
- `CRABINFER_QWEN4_QSA=host` A/B path: "... To the right of the circle, there is a bright yellow square. ..." (TTFT 15.0 s, 7.16 tok/s).

Vision tower (Arm R, `real_qwen4_mmproj_encode`, debug test build): F32 load 7.49 s, encode of shapes.png 194-235 ms; F16 load 10.62 s, encode 176-206 ms; F16 vs F32 cosine 0.999804. At the 4 MP cap a 4000x3000 image becomes 1760x2336 = 4,015 tokens and takes **14.68 s** to encode (F16, debug build, preprocess 2.0 s), before about 13 s of LM prefill at the current rate.

## Deviations (23-14)
1. **Timed requests are streamed chat completions with thinking off, not raw completions.** `/v1/completions` does not stream (it ignores `stream: true`), so SSE timing is not possible there; this is the same choice 23-10 made. The short prompt is the 23-10 story prompt instead of "The capital of France is": with thinking off that question is answered in about 8 tokens and would not give 256 decode tokens. The raw "The capital of France is" completion is still checked through `crabinfer run` and the tokenizer check.
2. **Server flags:** `--host 127.0.0.1 --port 18494` are passed (OrbStack holds the default 18080); there is still no `--serving` and no other model flag.
3. **Correctness arms wait at most `CHECK_WAIT=300` s for a quiet machine** and only record the load (correctness does not depend on it); timed arms wait up to `QUIET_WAIT=3600` s. After a timed check gives up, later ones wait at most `CONTENDED_WAIT=120` s, and if fewer than `RUNS` runs stay under `LOAD_ABORT` the median is taken over all runs and labelled `tok_s_<ctx>_basis=contended`. Neither fallback was needed on this run.
4. **Prompt cut points:** the 1k and 4k prompts are cut at sentence or paragraph boundaries (paragraphs alone are about 130 tokens, too coarse for the ±50-token ranges).
5. **Arm R includes the 23-03 header and 23-11 mmproj tests** (7 tests; the `real_qwen4` filter matches them) and passes `CRABINFER_TEST_MMPROJ`.
6. **Arm L adds `tg128 @ d1024`** next to the planned pp512, tg128 and `@ d4096`, and a manual llama-bench recheck was run after the gate under the lock (above), because the gate-run llama.cpp numbers were well below the spike's.
7. **`OUT` default** is `$HOME/.crabinfer/qwen4-gate/<timestamp>/` rather than a session scratchpad path; the gate run set `OUT` explicitly. `SKIP_PREGATE=1` / `SKIP_ARMS=R,S,C,L` exist for development and make the verdict FAIL.
8. The 21-05 jq trailing-newline fix (`53d9678`) has no counterpart here: this script compares no raw completion text (agreement is done in process by the Arm R tests, and the smoke compares token ids from logprobs).

## Known gaps
- **Prefill past the dense bound** uses the host QSA path (one readback per chunk per attention layer plus a mask upload). 4k TTFT is 12.6-13.6 s, about 308 tok/s, against llama.cpp's 715-1,364 tok/s pp512. A device-side prefill selection is the next QSA step.
- **4 MP default image cap** (owner decision pending): a 4 MP image is 4,015 tokens, a 14.7 s ViT encode in a debug test build (release not measured on the 35B) and about 13 s more of prefill. The code default stays 4,194,304 px; `--max-image-pixels` lowers it.
- **F32 vision tower by default:** +1.79 GB GPU. `CRABINFER_QWEN4_VISION_DTYPE=f16` halves it; `--mmproj none` skips it for text-only use.
- **Metal quantized matmul offset bug in candle `cc239bac`:** `QMetalStorage::fwd` (the multi-row mm path) builds `Layout::contiguous(dims)` and passes its start offset (always 0), so a narrowed input view reads the wrong rows. Fixed in crabinfer (`MaybeQuantizedLinear` makes a Metal QTensor input with a non-zero start offset contiguous, all models, 23-08, test `metal_quantized_linear_narrowed_rows`). **The candle-side fix is still owed**: use `layout.start_offset()` in `candle-core/src/quantized/metal.rs::fwd`. Direct `QMatMul` calls that bypass `MaybeQuantizedLinear` remain exposed; the qwen4 path was audited (23-08).
- **Batch-shape numerics:** 1-row (mv) and multi-row (mm) quantized matmuls differ by about 0.03-0.06 nats, enough to flip near ties between concurrent and sequential runs (gated by the near-tie rule above).
- **Masked QSA decode kernel** is instantiated for head sizes 16 and 256 only (the real model uses 256; a head-64 fixture forces the host path).
- `/v1/responses` and `/v1/messages` render qwen4 at the default effort and do not split reasoning; they answer 400 for image parts on a vision model. The template's native tool-call format is not rendered (the server keeps its own tool prompt).
- Image decoding and preprocessing run inside the async handler (a few hundred ms per 4 MP image in release).
- HF repo ids skip the qwen4exp auto-selection (the resolved snapshot is a directory, not a GGUF file).
- The informational F16 spec-suite failure `equivalence_prefix_preempt` predates Phase 23.

## Open items (out of Phase 23 scope)
- **QWN4-08**: Qwen4 from BF16/FP8 safetensors through the serving engine (BF16 is about 113 GB; GGUF first).
- **QWN4-09**: prefix cache and speculative rollback for hybrid models with recurrent-state snapshots (needs a design first).
- **MTP drafting**: the file carries an MTP block (`blk.40`, `nextn_predict_layers=1`) that is ignored today, as llama.cpp does without a draft model. It depends on QWN4-09.
- **Kernel fusion and throughput** (23-RESEARCH "Performance budget"): fused HC mix/combine, the GDN conv and L2 norm inside the scan kernel, the 21-02 buffer pool, paged-attention tuning, batched GDN decode across sequences (one dispatch per layer), device-side QSA prefill.

Phase 23 gate: PASS
