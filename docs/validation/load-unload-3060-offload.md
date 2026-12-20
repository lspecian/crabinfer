# Load/unload on the RTX 3060: Qwen3-30B-A3B expert offload (17-05 optional row, OPS-02)

These are the 30B offload rows of the 17-05 load/unload loop. They ran in the quiet-GPU window on
2026-12-20 and complete the out-of-process check in `load-unload-3060.md` (dense, Qwen2.5-0.5B,
`VERDICT: PASS (gate A)` at d866fd9). The script and the gate rules are the same.

- **Hardware:** RTX 3060 Laptop 6 GB (sm_86), 30 GiB RAM.
- **Binary:** release CUDA build (`--no-default-features --features cuda`, fat LTO) of 048ef6f.
  No source changed after that: the evidence commit 5a44075 differs from 048ef6f only in docs,
  and `tree_clean` is true.
- **Preflight:** `scripts/offload_headline.sh preflight --lock-held` passed right before the
  server start, under the GPU lock.
- **Command:**

  ```
  flock /tmp/crabinfer-gpu.lock bash -c 'scripts/offload_headline.sh preflight --lock-held && \
    python3 -I scripts/verify_load_unload.py --bin target/release/crabinfer-server \
      --model ~/.cache/crabinfer/models--Qwen--Qwen3-30B-A3B-GPTQ-Int4/snapshots/9b534e43... \
      --cycles 3 --expect-gate A \
      --extra-args "--expert-offload --expert-cache-mib auto --offload-max-batch 1 --max-model-len 8192 --kv int8 --request-timeout-secs 1800" \
      --doc docs/validation/load-unload-3060-offload.md \
      --evidence-out docs/validation/load-unload-3060-offload.evidence.json'
  ```

What each cycle exercised (server log):

- **Load:** every load pinned the whole 15.19 GiB expert arena (`pinned 15.19 GiB, pageable 0.00 GiB`)
  and streamed 6144 experts. Model ready took 26.7-29.6 s. While loaded, the PID used 4986 MiB of
  VRAM and RssAnon was 16.6 GiB.
- **Unload:** the slot logged `unloaded in 1.34-1.37 s (engines_live 0, cuda_context_active
  Some(false), pinned 0 B, gate context_inactive ok=true)`. RssAnon went back to 247-251 MiB and
  the PID was absent from compute-apps.
- **Idle cycle:** the chat auto-loaded the model, and the idle unload came 5.0 s after the chat
  returned (idle 3 s plus the 1.35 s teardown, inside the script's idle + 3 s window).
- **After exit:** GPU memory.used was 18 MiB, the same as B0. MemAvailable was 28,262 MiB
  against 28,416 MiB at B0 (-154, tolerance 256). No server was left running.

<!-- verdict:begin -->

Written by `scripts/verify_load_unload.py` at 2026-12-20T03:00:02.244828+00:00.

- commit: `5a44075ed3def8b1266404b402ffdc550c6f7176` (tree_clean: true)
- model: `/home/ubuntu/.cache/crabinfer/models--Qwen--Qwen3-30B-A3B-GPTQ-Int4/snapshots/9b534e4318b7ebc3c961a839f13eb18b1833f441`; gate: A (`context_inactive`)
- B0: memory.used 18 MiB, MemAvailable 28416 MiB; pinned after start 0 B; R1 (RssAnon, cycle 1) 247 MiB; RssAnon slope (cycles 2..N) 0.20 MiB/cycle; MemAvailable tol 256 MiB (cycles vs cycle 1; after exit vs B0: 28262 MiB)
- lazy start: {"pid": 3755333, "ctx_active": 0.0, "listed_in_compute_apps": false, "proc_vram_mib": null, "model_loads_total": 0.0, "pinned_bytes": 0, "rss_anon_mib": 190.6953125}

| cycle | load s | teardown s | PID VRAM loaded MiB | PID VRAM after MiB | memory.used MiB | ctx | pinned B | RssAnon MiB | MemAvailable MiB | gate_ok |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32.73 | 1.365 | 4986 | absent | 18 | false | 0 | 247 | 27991 | true |
| 2 | 28.39 | 1.339 | 4986 | absent | 18 | false | 0 | 248 | 27841 | true |
| 3 | 27.98 | 1.350 | 4986 | absent | 18 | false | 0 | 249 | 27976 | true |
| idle (5.0 s) | - | - | 5006 | absent | 18 | false | 0 | 251 | 28120 | - |

VERDICT: PASS (gate A)

<!-- verdict:end -->
