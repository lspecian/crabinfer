# OFFL-10 headline: Qwen3-30B-A3B-GPTQ-Int4 on the RTX 3060 Laptop 6 GB

Plan 14-09. `crabinfer-server --expert-offload` serves **Qwen/Qwen3-30B-A3B-GPTQ-Int4** (30.5B total / 3.3B active, 48 MoE layers x 128 experts, top-8) on a 6 GB laptop GPU and 30 GiB of RAM. Every routed expert lives in a pinned 15.19 GiB host arena. The hottest experts are cached in the VRAM left after everything else is allocated, and misses run on 7 CPU cores.

**Result:** coherent output ("The capital of France is" -> " Paris. ..."), at **16.6 tok/s decode at batch 1** and **28.0 tok/s aggregate at batch 4** (7.3 tok/s per stream). That is inside the research estimate of 12-25 tok/s and above the 8 tok/s floor. Prompt throughput is **64 tok/s on a ~2K prompt**, which is far below the 220-850 tok/s estimate (see "Known limits").

Adaptive swaps (OFFL-06) and next-layer prefetch (OFFL-07) both **stay off by default**. Neither one moved decode tok/s outside the A-vs-A' noise band, even though adaptive swaps raised the hit rate by 8 points.

Raw data: `/tmp/crabinfer-offload-headline/` on the test host. Each run directory holds `summary.json`, `measure.json`, `server.log`, `sampler.csv` and `fragment.md`, and `ab-*/ab.json` holds the A/B results. The script is `scripts/offload_headline.sh`.

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB (5804 MiB usable after the CUDA context), driver 580.178.04 |
| PCIe | gen3 x8 under load (the slot can do gen3 x16; the laptop wires x8). Idle reads gen1 x8 |
| CPU | AMD Ryzen 9 5900HX, 8 cores / 16 threads, AVX2+FMA. The CPU expert pool uses 7 workers, one per physical core |
| RAM | 30.77 GiB (DDR4-3200 dual channel), 8 GiB swap file, THP `madvise` |
| IOMMU | AMD-Vi (ivhd0) present, default (lazy) mode |
| Kernel | Linux 7.0.0-44-generic |
| RLIMIT_MEMLOCK | 3.85 GiB. This is logged only: the NVIDIA 580 driver does not enforce it for `cuMemHostRegister`, so all 15.19 GiB pinned (`crabinfer_expert_arena_pinned_bytes` = 16,307,453,952; pageable 0) |
| Model | `Qwen/Qwen3-30B-A3B-GPTQ-Int4` @ `9b534e4318b7ebc3c961a839f13eb18b1833f441`, single `model.safetensors` of 16,933,256,392 bytes (sha256 verified), served from the local snapshot dir |
| Build | `cargo build --release -p crabinfer-server --no-default-features --features cuda` (FA2 not compiled in, so prefill uses tiled SDPA) |
| Commits | static rows: `035dd9d`; A/B rows: `80a8b4e` (branch wt/14). The commits in between only change arena pinning and the preflight, not the steady-state path |

The quiet-machine preflight passed before every server start. It checks: no cargo/rustc/ld/nvcc, no other GPU compute processes, MemAvailable >= 22 GiB (it was 27-28 GiB), swap activity < 10 MiB per 10 s, and the GPU lock is free. The user approved the quiet window ("when my agents finish"). The orchestrator then stopped all other agents for the whole run.

## Exact flags

Base arm (batch 1):

```
crabinfer-server --model <snapshot dir> --serving --expert-offload --expert-cache-mib auto \
  --offload-max-batch 1 --max-model-len 8192 --kv int8 --request-timeout-secs 1800 \
  --expert-profile <copy of the seed profile> --expert-profile-save-secs 0 --port 18490
```

Flag notes:
- **Batch 4:** the same flags with `--offload-max-batch 4`. It keeps 8192 tokens of context, because int8 KV passed its 13-06b gate.
- **KV:** int8 KV held "Paris" on Qwen3, so the fp16 fallback was not needed.
- **Request timeout:** `--request-timeout-secs 1800` is needed now that timeouts return 504. The default of 120 s would cut long 30B requests.
- **Warm pass:** this pass wrote the seed expert profile (2183 decode tokens) and the real-model routing trace. It adds `--dump-routing` to the base flags.
- **A/B arms:** every A/B arm starts from a fresh copy of that seed profile.

## Startup budget (batch 1, from the server log)

```
expert offload VRAM budget:
  total VRAM                       5804.3 MiB
  context                                8192  tokens x max_batch 1
  non-expert weights               1613.0 MiB
  attention (GPTQ, Marlin)          448.9 MiB  (included above)
  lm_head                           593.5 MiB  (included above)
  embed_tokens (host)               593.5 MiB  host RAM, not VRAM
  KV                                396.0 MiB  512 blocks x 811008 bytes_per_block
  activations                       448.0 MiB  reserved
  ring                               81.0 MiB  prefill transient ring
  floor                             256.0 MiB  256 MiB + reserve 0 MiB
  margin                             64.0 MiB
  expert cache budget              3198.1 MiB
  expert cache                     3197.0 MiB  1263 slots
  free after fill                   766.1 MiB
```

| Budget item | batch 1 | batch 4 |
|---|---|---|
| KV (int8) | 512 blocks x 811,008 B = 396 MiB | 2048 blocks x 811,008 B = 1584 MiB |
| activations reserved | 448 MiB (SDPA peak at 8K, see below) | 448 MiB |
| expert cache | **1263 slots, 3197 MiB** (26.3 per layer, 20.6% of 6144) | **656 slots, 1660 MiB** (13.7 per layer) |
| VRAM used in steady decode / peak (nvidia-smi) | 5059 / 5379 MiB | 5059 / 5059 MiB |
| free VRAM after fill (measured) | 1105 MiB | 1105 MiB |

| RAM item | GiB |
|---|---|
| Q4_0 expert arena (pinned) | 15.19 |
| Peak server RSS | 16.98 (batch 1), 16.02 (batch 4) |
| Lowest MemAvailable while serving | 12.1 |
| MemAvailable before / after each server | 27-28 / back within 0.2 (static rows; see the A/B note on swap-in) |

At batch 4, the 4x KV takes 1.2 GiB from the expert cache, which halves it.

## Results

| row | decode tok/s | prompt tok/s (~2K) | TTFT (32-tok prompt) | hit rate, decode (A/B arm A) | hit rate, window | request hit rate (mean) | H2D GB/s (probe) | PCIe GB/s (window avg) | tau | overlap | pinned GiB | load s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static, batch 1 | **16.56** (3 x 256 tok: 16.69 / 15.66 / 16.56) | **64** (1938 tok in 30 s) | 0.58 s | 0.564 | 0.300 | 0.455 | 6.59 | 0.377 | 7 | 91% | 15.20 | 29 |
| static, batch 4 (4 concurrent) | **28.0 aggregate** (27.6 / 28.5), 7.3 per stream | n/a | 0.73 s (2.0 s for the first round's queued requests) | n/a | 0.377 | 0.353 | 6.57 | 0.064 | 8 | 99% | 15.19 | 516 (pin stall, see below) |

How the columns were measured:
- **Decode tok/s:** completion tokens over the decode time of a streamed response (first chunk to last chunk). The batch-4 aggregate is the total completion tokens over the wall time of the round.
- **Hit rate, window:** taken over the whole measured window. It includes the 2K prefill, whose misses are streamed through the ring or run on the CPU, so it is lower than the decode hit rate. The decode-only number is the A/B arm A rate: short prompts, 6 x 128 tokens per start, 3 starts.
- **Overlap:** the share of offloaded MoE layer calls whose GPU hits were still running when the CPU misses started (`layers_overlapped / (steps x 48)`). This is the 14-06 overlap re-measured in a release build.
- **Tau:** prefill streaming threshold from the startup probe (expert H2D 403 us / CPU row 58 us). Release gives 7-8, against 9 predicted by 14-01. Debug builds gave 1.
- **Startup probe:** pinned H2D runs at 6.57-6.60 GB/s, against 6.70 in the 14-01 probe.
- **Load time:** 26-29 s with a warm page cache. That breaks down as about 12 s of repack, 6-12 s of pinning, and about 3 s of cache fill. The 516 s batch-4 load was a kernel pinning stall, fixed for the A/B runs (see "Defects found and fixed").

**CPU experts per token:** 44.6 over the batch-1 window (prefill included).
- In decode, misses are about 384 x (1 - 0.564) = 167 experts per token on the CPU. At the probe's 377 us per 5-expert layer call, that is about 12.6 ms per token, which is most of the 60 ms token time. GPU work and launches make up the rest.
- The CPU runs at the probe's 35 GB/s layer-like rate.

**Replay of the real-model trace** (`scripts/replay_cache_policy.py`, 1537 measured decode steps, 8.45 distinct experts per layer per step):

| policy | 18 slots/layer | 26 (measured config) | 34 | 42 |
|---|---|---|---|---|
| static profile | 42.1% | 54.8% | 64.8% | 72.5% |
| LRU | 62.2% | 73.1% | 81.3% | 87.3% |
| adapt, budget 8 | 57.2% | 69.8% | 79.0% | 85.5% |
| prefetch oracle p1 | 54.0% | 66.2% | 75.0% | 81.4% |

The live static hit rate (56.4%) matches the replay's 54.8% at 26 slots. The replay predicts that adaptive swaps would add 8-15 points; the live run added 8.

## A/B verdicts (ab_bench ABBA, A-vs-A' noise arm, 3 rounds x 6 requests x 128 tokens, prompts file, preflight before every start)

Noise band = max(|A' - A|, round spread of A, round spread of A') / A. Round 2 ran slower for every arm (about 15.1 vs 16.5 tok/s), and that sets the band.

| A/B | arm A median | arm B median | A' median | delta B vs A | noise band | hit rate A -> B | swaps / prefetch used | PCIe bytes A -> B | verdict | default |
|---|---|---|---|---|---|---|---|---|---|---|
| `--expert-adapt on` (OFFL-06) | 15.98 | 16.10 | 15.93 | +0.8% | 8.7% | 0.564 -> 0.644 | 14,971 swaps | 15.9 -> 55.9 GB | **within noise** | **off** (unchanged) |
| `--expert-prefetch on` (OFFL-07) | 15.96 | 14.34 | 16.04 | **-10.2%** | 9.0% | 0.565 -> 0.644 | 98,261 issued / 92,603 used (94%) | 15.9 -> 276.9 GB | **B slower** | **off** (unchanged) |
| both vs better single | not run | | | | | | | | neither feature gained, so the plan's "only if both show a gain" condition was not met | |

**Flip rule (plan 14-09):** a default goes on only if the median decode delta is positive, larger than the noise band, and every baseline check passes. Neither feature met it, so `crabinfer-server/src/config.rs` and the `defaults_off` test are unchanged.

Why adaptive swaps do not pay here:
- The 8-point hit-rate gain is real: it matches the replay.
- Each swap is a 2.65 MB H2D at about 400 us on the x8 link. The 14,971 swaps added 40 GB of PCIe traffic over the run.
- On decode, the saved CPU work (about 30 fewer misses per token, roughly 2 ms) is about what the swap copies and their sync points cost.

Why prefetch is slower:
- The predictor is accurate: 94% of prefetched experts were used, and the hit rate rose to 0.644.
- But it issues about 36 expert copies per token, 17x the PCIe bytes of the static arm. That is 14 ms of H2D per 60 ms token on a 6.6 GB/s x8 link.
- The copies compete with the per-layer staging and sync. The 14-01 probe already put the PCIe budget at 0.89 experts per layer window, with a suggested prefetch of 0 experts per layer on this link.
- A wider link (x16, gen4) or a prefetch budget capped at about 1 expert per layer could change this; both are v1.2 candidates.

Baseline checks:
- **VRAM and the pinned gauge:** returned to baseline after every server exit, in every arm.
- **Prefetch A/B:** passed every baseline check (VRAM, MemAvailable, pinned).
- **MemAvailable:** in round 2 of the adapt A/B it ended 1.1 GiB below the first baseline in arms B and A', and ab_bench flagged both as `LEAK`. This is not a server leak:
  - it also hit A', which runs the same code as A;
  - system swap use fell from 3.4 GB to 2.3 GB over the same window, because other processes' swapped-out pages were paging back in;
  - after the run, MemAvailable was back at 27.6 GiB, with 2.2 GB of anonymous memory system-wide and no server running.
- `--ram-tol-mib 512` was kept as planned and not raised. The adapt verdict does not depend on these checks: it is "within noise" either way.

## Defects found and fixed during the run

1. **Long prompts OOMed the 6 GB GPU (prefill)** (`035dd9d`).
   - **Symptom:** the first static run failed its 1938-token prefill with `CUDA_ERROR_OUT_OF_MEMORY` after three decode requests. A 4K prompt over a prefix-cache hit also failed. VRAM grew about 100 MiB per 1K tokens of context.
   - **Cause:** tiled SDPA made a fresh `[32 heads, kv_n, 128]` K/V copy (`narrow().contiguous()`) on every 256-row tile. The stream-ordered pool could not reuse those growing allocations within a layer, and the expert cache leaves only about 1 GiB free.
   - **Fix, part 1:** tiles read narrowed views instead of copies. The GEMM inputs are the same values with the same M/N/K, and the CPU tests show tiled matches untiled within 1e-5.
   - **Fix, part 2:** the tile height shrinks with context, so one F32 score tile stays at or below 32 MiB.
   - **Fix, part 3:** under `--expert-offload`, `--max-num-batched-tokens` is clamped to 512. Prompt tok/s is the same, because offloaded prefill is bound by the CPU misses (63.9 vs 64.0 tok/s at 2K).
   - **Fix, part 4:** the offload activation reserve covers the SDPA peak at `max_model_len` (448 MiB at 8K). That costs 24 slots against the first run: 1263 vs 1287.
   - **After the fix:** a 7117-token prompt passes, with a peak of 5635 of 6144 MiB.
2. **Arena pinning stalled for minutes** (`80a8b4e`).
   - **Symptom:** on this kernel every `cuMemHostRegister` migrated the chunk's pages before the long-term pin. `nr_isolated_anon` equalled the chunk size. With 1 GiB chunks this tripped the kernel's too-many-isolated reclaim throttle: the batch-4 load spent 488 s on one chunk, and one A/B start was still stuck after 9 min (thread in `reclaim_throttle`). The stuck A/B was aborted and rerun.
   - **Fix:** the server now pins 128 MiB chunks (`CRABINFER_EXPERT_PIN_CHUNK_MIB` overrides this). When the whole arena fits the pin budget, each chunk is registered as soon as its experts are written. After the fix: 15.19 GiB in 123 chunks in 10-12 s on every A/B start, with a peak of 126 MiB isolated.
3. **Preflight swap row** (`daf52bd`). One 16 MiB swap-in burst, from other processes after the previous 17 GiB server exited, aborted an A/B before its first start. The row now samples up to four 10 s windows and passes on the first quiet one, so sustained swapping still fails.
4. **Request timeout and overlap capture** (`398cd8f`). Every arm now passes `--request-timeout-secs 1800`, and the summaries record the overlap fraction.

## Comparison with the research estimate

| | research (LOW confidence) | measured |
|---|---|---|
| expert cache | 1,050-1,300 slots | 1263 slots (batch 1), 656 (batch 4) |
| RAM | 16.7-17.4 GiB | 17.0 GiB peak RSS |
| decode, batch 1 | 12-25 tok/s, floor 8 | **16.6 tok/s** |
| hit rate, static | about 0.45 | 0.564 decode, 0.455 request mean |
| prefill | 220 tok/s (512-token chunks) to 850 (2048) | **64 tok/s** |
| llama.cpp reference | `--n-cpu-moe` on 6-8 GB laptops: 35B-A3B at about 28-40 tok/s (secondary sources); CPU-only 30B-A3B on DDR4-2400: about 10.6 tok/s | 16.6 tok/s: above CPU-only, below the llama.cpp laptop figures (different models and GPUs; not measured on this host) |

## Known limits and v1.2 candidates (deferred)

- **Prefill is about 13x below the research estimate.** Tau is 7, so misses with 7 or more tokens per chunk are streamed through the 32-slot ring, and the rest run on the CPU at about 58 us per row. At 512-token chunks (32 tokens per expert on average), the CPU miss work and the ring copies, serialized per layer, dominate.
  - Measured: 1938 tokens in 30 s, which is about 156 ms per MoE layer per 512-token chunk.
  - **Candidate: PCIe miss-split for prefill.** Stream more experts and use a larger ring, since PCIe is idle at 0.38 GB/s average.
  - **Candidate: FA2.** Building with `--features flash-attn` would shrink the attention transients and let the chunk grow again.
- **Eager launches.** Decode runs about 60 ms per token, of which about 12.6 ms is CPU misses. The remainder is GPU work plus per-layer launches and syncs (one pinned sync per MoE layer, 91% of layers overlapped). Segmented CUDA graphs are the v1.2 candidate.
- **x8 link.** Measured pinned H2D is 6.6 GB/s, which caps swaps and prefetch: one expert copy takes about 400 us, against about 1.2 ms of token time per layer.
- **Batch > 4.** The hit rate collapses: at batch 4 the cache halves (KV x4) and the per-request hit rate falls to 0.35. `--offload-max-batch` caps the batch at 4 by default.
- **Kernel pinning behavior.** 128 MiB chunks avoid the throttle on this host, but `cuMemHostRegister` still migrates every page it pins (about 5 GB/s). Pinning cost is part of load time.
