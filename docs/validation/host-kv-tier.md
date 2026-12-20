# Host KV tier on the RTX 3060 (v1.1, plan 16-07)

- Date: 2026-12-20
- Commits: the script is at `e6eaf56` (wt/16). The server was built from the same tree (16-05 and 16-06 wiring on top of 16-01..16-04, 16-09..16-11).
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, driver 580.178.04, sm_86. PCIe link: max gen3 x16; nvidia-smi read gen1 x8 at idle. The laptop wires x8 (see offload-qwen3-30b-3060.md).
- Host: 30 GiB RAM (`free -g`: total 30, available 26 at the start), load average about 0.9. Shared with other agents. Every GPU run held `flock /tmp/crabinfer-gpu.lock`.
- Build: release `cargo build --release -p crabinfer-server --no-default-features --features cuda` (`NVCC_CCBIN=gcc-12`, `CUDA_COMPUTE_CAP=86`).
- Command: `flock /tmp/crabinfer-gpu.lock scripts/verify_host_kv.sh --check all --server-bin target/release/crabinfer-server`.

## Model and flags

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (safetensors, BF16, 3.1 GB), downloaded to `~/.crabinfer/models/qwen2.5-1.5b-instruct`. No fallback was needed. Weights take 3.375 GiB of VRAM. KV: 28 layers × 2 KV heads × 128, so 458,752 B/block in bf16 and 236,544 B/block in int8 (data plus scales).
- **Pool:** `--kv-cache-memory-bytes` = 256 × bytes_per_block, about 4096 tokens. It is computed from `crabinfer_kv_bytes_per_block` on a short probe start: 117,440,512 B for bf16 and 60,555,264 B for int8. Also `--max-model-len 4096`.
- **Tier:** ON is `--host-kv-cache-mib 2048`, OFF is `--host-kv-cache-mib 0`, REF is `--disable-prefix-cache`. The free-RAM floor is the default 4096 MiB. The tier uses pinned 64 MiB chunks; the startup probe measured H2D at **6.69 GB/s**.
- **Prompts:** five distinct same-length A_i of 1941-1950 tokens, plus B_i and C_i of about 1800 tokens. Each prompt starts with a seed-specific line, so the prompts diverge in their first block.
- **Timing:** TTFT is the wall time of a `/v1/completions` request with `max_tokens 1`, measured after one warm-up request.

## Results at a glance

| Check | Result | Key numbers |
|---|---|---|
| restore (bf16 KV) | **FAIL** (only the text-equality clause) | median TTFT: cold 468.0 ms, restored 85.5 ms (**0.183×**). Restored 1744 tokens on every rep. OFF restored 0. Restored text == GPU-prefix-hit text, but != cold text |
| int8 (`--kv int8`) | **FAIL** (only the text-equality clause) | median TTFT: cold 473.7 ms, restored 77.5 ms (**0.164×**). Restored 1744 tokens on every rep. OFF 0. Restored == GPU-hit, != cold |
| pin | **PASS** | pin_events 1, pinned_tokens 1056 (66 blocks of a 1077-token chat prompt), third conversation's hit delta 1056 (32 of it restored from the host) |
| baseline | **PASS** | pinned bytes 0 at start, 66,977,792 with blocks held. After exit: MemAvailable 27,401 → 27,289 MiB (−112, tolerance 256), GPU used 18 → 18 MiB |
| offload | **PASS** (2026-12-20, quiet window) | Qwen3-30B-A3B-GPTQ-Int4: expert_arena 16,307,453,952 B and host_kv 66,502,656 B in one accountant, auto budget 2816 MiB, available 11.97 GB ≥ floor 4.29 GB. VRAM and RAM back to baseline after exit |
| supplementary: restore, SmolLM2-360M safetensors, `--dtype f32` | **PASS** (every clause) | median TTFT: cold 612.3 ms, restored 123.7 ms (0.202×). Restored == cold == no-cache text. Restore bandwidth 3.01 GB/s (0.450 of the probe) |

## restore (default KV dtype, bf16)

Per repetition. "gpu" is A_i sent again right after its cold run, which is a GPU-resident prefix hit. "restored" is A_i after B_i and C_i evicted it.

| A_i | prompt tok | TTFT cold | TTFT gpu | TTFT restored | restored tok | h2d bytes | d2h bytes | restore time | bw (h2d+d2h) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1941 | 449.1 ms | 36.8 ms | 86.9 ms | 1744 | 50,003,968 | 50,003,968 | 50.13 ms | 2.00 GB/s |
| 2 | 1943 | 485.9 ms | 35.1 ms | 84.8 ms | 1744 | 50,003,968 | 50,003,968 | 49.77 ms | 2.01 GB/s |
| 3 | 1946 | 465.4 ms | 34.8 ms | 85.5 ms | 1744 | 50,003,968 | 50,003,968 | 50.72 ms | 1.97 GB/s |
| 4 | 1948 | 485.7 ms | 35.1 ms | 85.4 ms | 1744 | 50,003,968 | 50,003,968 | 50.28 ms | 1.99 GB/s |
| 5 | 1950 | 468.0 ms | 35.5 ms | 85.5 ms | 1744 | 50,003,968 | 50,003,968 | 49.92 ms | 2.00 GB/s |
| **median** | | **468.0 ms** | 35.1 ms | **85.5 ms** | | | | | **2.00 GB/s** |

- OFF arm (`--host-kv-cache-mib 0`): restored 0 on all 5 reps. Median TTFT for the "restored" request was 418.0 ms (a full recompute).
- Restored TTFT / cold TTFT = **0.183**. The threshold is ≤ 0.5.
- Each restore copies 109 blocks, about 50 MB in each direction. The d2h bytes are demotions of the B/C blocks evicted to admit A_i; they run on the same stream inside the measured TTFT.
- Bandwidth source: `restore_bw_source=ttft_diff`. `crabinfer_host_kv_restore_seconds_total` is enqueue time (unsynced), so it is not used.
- While the tier held blocks: pinned host bytes 937,689,088, equal to the tier capacity. 1936 blocks demoted, 0 skips on every reason.
- **Text check (max_tokens 32, A1):**
  - restored: `' The box in record 1-42 is silver. \n\nThis can be determined by looking at the records provided, specifically Record 1-42,'`
  - GPU-resident prefix hit (same server, A1 sent twice): **identical to restored**
  - cold: `' The box in record 1-42 is silver. \n\nThis can be determined by looking at the records provided, which list the labels of the boxes and'`
  - `--disable-prefix-cache`: identical to cold
  - The first difference is at character 96, about token 21.

**Finding (gap):** the host tier itself is exact. A restored prefix gives the same text as the GPU-resident prefix hit: the KV bytes are copied verbatim and the suffix compute is the same. The failing equality is a property of prefix reuse in bf16, not of the host tier. Prefill over the full prompt and decode-shaped attention over cached KV round differently in bf16. On a near-tie, greedy picks a different token after about 21 tokens.

The supplementary f32 run (SmolLM2-360M safetensors, `--dtype f32`, same script) passes every clause, including restored == cold == no-cache. The plan's clause "restored text equals the cold text" therefore holds in f32 but not in bf16 on this model. The threshold was not changed. The criterion is recorded as a FAIL with this diagnosis.

## int8 (`--kv int8`, REF also int8)

| A_i | TTFT cold | TTFT gpu | TTFT restored | restored tok | h2d bytes | d2h bytes | restore time | bw |
|---|---|---|---|---|---|---|---|---|
| 1 | 451.1 ms | 36.7 ms | 77.0 ms | 1744 | 25,783,296 | 25,783,296 | 40.36 ms | 1.28 GB/s |
| 2 | 500.8 ms | 35.3 ms | 100.9 ms | 1744 | 25,783,296 | 25,783,296 | 65.58 ms | 0.79 GB/s |
| 3 | 473.2 ms | 35.0 ms | 100.2 ms | 1744 | 25,783,296 | 25,783,296 | 65.13 ms | 0.79 GB/s |
| 4 | 473.7 ms | 35.4 ms | 77.2 ms | 1744 | 25,783,296 | 25,783,296 | 41.79 ms | 1.23 GB/s |
| 5 | 496.6 ms | 35.5 ms | 77.5 ms | 1744 | 25,783,296 | 25,783,296 | 42.04 ms | 1.23 GB/s |
| **median** | **473.7 ms** | 35.4 ms | **77.5 ms** | | | | | **1.23 GB/s** |

- The int8 slot is 236,544 B: 28 layers × 4 planes (k, v, k_scale, v_scale). Pinned host bytes while holding blocks: 468,615,168. OFF restored 0 on every rep.
- Ratio restored/cold = **0.164**.
- Text: restored = GPU-hit = `' The box in record 1-42 is silver.'` (EOS after 34 characters). Cold = REF = the bf16 cold text above. This is the same prefix-reuse numerics finding as bf16, here flipping the EOS argmax.
- Per-plane copies are smaller in int8, so bandwidth is lower: 1.23 GB/s, 0.183 of the probe. The 16-08 decision uses the default-dtype check, per the plan.

## pin

- System prompt: 1077 prompt tokens, chat template included.
- Two conversations, then a B/C flood, then a third conversation.

| pin_events | pinned_tokens | third-conversation prefix-hit delta | of which host-restored |
|---|---|---|---|
| 1 | 1056 (66 blocks; bound 32768) | 1056 | 32 |

The third conversation starts after the full pinned prefix. 64 blocks were still GPU-resident as soft pins, within gpu_max_fraction 0.25 of the 256-block pool. The last 2 blocks came from the host's hard pin.

## baseline

| | before | live (tier holding blocks) | after exit |
|---|---|---|---|
| crabinfer_pinned_host_bytes | 0 (at start) | 66,977,792 (= capacity) | n/a |
| MemAvailable MiB | 27,401 | 26,937 | 27,289 (−112, tolerance 256) |
| GPU memory.used MiB | 18 | n/a | 18 (tolerance 64) |

## offload

**PASS** (3060 run 2026-12-20, release build of 048ef6f, quiet-GPU window).

The check starts Qwen3-30B-A3B-GPTQ-Int4 with `--expert-offload --host-kv-cache-mib auto`, which pins about 15 GiB of host RAM. The owner decided that this model runs only when no other agents or builds are running. The script therefore requires `--allow-offload` (the quiet-window confirmation) on top of its own quiet-machine preflight: MemAvailable ≥ 22 GiB, no cargo/rustc/nvcc/ld, no other GPU apps.

Command:

```
flock /tmp/crabinfer-gpu.lock bash -c 'scripts/offload_headline.sh preflight --lock-held && \
  scripts/verify_host_kv.sh --check offload --allow-offload --server-bin target/release/crabinfer-server'
```

- Preflight: PREFLIGHT PASS. No build processes, no GPU compute apps, MemAvailable 27.56 GiB, swap activity 4 KiB in 10 s, lock held.
- Server flags: `--expert-offload --expert-cache-mib auto --offload-max-batch 1 --max-model-len 8192 --kv int8 --host-kv-cache-mib auto`. The 3 short chats with a shared system prompt all returned 200.
- Host KV tier log: H2D probe 6.69 GB/s; namespace a980321ea2fd08f6 (kv int8, U8), budget 2816.0 MiB, slot 811,008 B (48 layers x 4 planes), 64 MiB pinned chunks.

| /metrics while serving | value |
|---|---|
| `crabinfer_host_ram_reserved_bytes{consumer="expert_arena"}` | 16,307,453,952 (15.19 GiB) |
| `crabinfer_host_ram_reserved_bytes{consumer="host_kv"}` | 66,502,656 (one 64 MiB chunk in use) |
| `crabinfer_host_kv_budget_bytes` | 2,952,790,016 (2816 MiB) |
| `crabinfer_host_ram_available_bytes` | 11,973,308,416 |
| `crabinfer_host_ram_floor_bytes` | 4,294,967,296 |

PASS clauses: the arena is > 0, available stays ≥ the floor with both consumers live, and the auto budget is > 0 with host_kv > 0. The auto budget (2.75 GiB) was sized after the arena was reserved.

After exit, GPU memory.used went back to 18 MiB (it was 18 MiB before). MemAvailable went from 28.92 to 29.12 GB, so the pinned arena and the host KV chunks were released. No server process was left.

The CPU HTTP test `hkv03_offload_shared` proves the shared accounting. In one scrape, expert_arena = 2,654,208 B and host_kv = 67,092,480 B. The auto budget is sized from available RAM after the arena, which is exactly 2,654,208 B lower.

## Verdicts

| Criterion | Verdict | Evidence |
|---|---|---|
| SC1: an evicted prefix is restored on a later hit, with host-tier restored tokens in /metrics and reduced prefill time | **PASS** for restore and timing; **FAIL** for the plan's extra text-equality clause in bf16/int8 (gap above, a prefix-reuse numerics finding; f32 passes) | restore and int8 checks: 1744 restored tokens per rep, TTFT 0.183× / 0.164× of cold, OFF 0. CPU `hkv01_restore_after_eviction`: identical text in f32 |
| SC2: different cache salts, models or KV dtypes never receive each other's host blocks | **PASS** (salt measured over HTTP; model and dtype structural) | `hkv02_salt_isolation` (s2 restores 0, s1 restores 144). `hkv02_namespace_differs_by_kv_mode` (none/F32 vs int8/U8 namespaces differ). 16-02 namespace unit tests. The bf16 namespace 1923bf8e… and the int8 namespace 8ac9269e… differ on the 3060 too. Model isolation uses the same namespace with a real fingerprint (16-05) and cannot be measured separately on one server |
| SC3: the host KV tier and the expert arena use one RAM accountant that respects a free-RAM floor | **PASS** (CPU HTTP and the 3060 Qwen3-30B offload run, 2026-12-20) | `hkv03_offload_shared`, `hkv03_floor_skips` (skipped{floor} > 0, every request 200), `hkv03_limit_cap`, `hkv03_reserved_matches_capacity`. The 3060 baseline check reads the 4096 MiB floor |
| SC4: a new conversation or sub-agent starts after the auto-pinned system prompt, with bounded pinned size | **PASS** | pin check (1056 pinned, hit 1056). CPU `hkv04_*` (7 tests: messages sub-agent, bound exactly 32, ≤ 2 entries, per-salt) |
| HKV-01 | PASS for demote and restore; same text-equality gap as SC1 | restore / int8 checks; `cuda_hkv01_pinned_bytes` (pinned gauge 0 → 8 MiB → 0 through the server) |
| HKV-02 | PASS | as SC2 |
| HKV-03 | PASS (CPU HTTP and the 3060 30B offload run) | as SC3 |
| HKV-04 | PASS | as SC4 |
| HKV-05 | PASS | `hkv05_metric_series` (every series with its TYPE, hit_rate = hits/lookups, no duplicate TYPE lines); the script reads restored tokens, copy bytes, skips, capacity and pinned bytes from /metrics on the 3060 |

## 16-08 decision

Restore bandwidth on the default-dtype (bf16) check: median_i(bytes_i / (TTFT_restored_i − TTFT_gpu_i)) = 2.00 GB/s. The startup H2D probe measured 6.69 GB/s, so ratio = 0.298. The threshold is 0.25.

16-08: NOT REQUIRED (ratio 0.298 >= 0.25)

Notes:
- This median counts both directions (h2d + d2h) in the same window, as the plan specifies. The int8 ratio (0.183) and the SmolLM2 f32 ratio (0.450) are given for information only.
- The int8 restore moves 236 KB slots as 112 per-plane copies (28 layers × 4 planes) per block. That is the path a pack kernel would help most.
