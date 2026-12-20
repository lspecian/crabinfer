# DeepSeek-V2-Lite-Chat on the H100 (12-08 Task 3, MOE-02)

- Date: 2026-12-20
- Commit: 7187e93 (v1.1-impl), candle fork f1bc1bba
- Hardware: 1x NVIDIA H100 NVL 94 GB, driver 570.133.07, CUDA 12.8 (Vast.ai rental)
- Script: `scripts/h100-moe-validate.sh --skip-build`, run with `TORCH_VERSION=2.11.0+cu128 UV_PYTHON=3.12`
  (torch 2.16.0 wheels are cu132-only and need driver >= 580; transformers 5.27.1 needs Python >= 3.11).
  These overrides only affect the HF reference environment. No gate or threshold changed.
- Model: deepseek-ai/DeepSeek-V2-Lite-Chat, bf16, served with `--serving` and the default dtype (auto = BF16)

## Verdict: PASS

| Gate | Required | Measured |
|---|---|---|
| Greedy agreement with HF transformers 5.27.1 (bf16, 3 prompts x 32 positions, teacher forcing) | >= 90% | **95/96 = 99.0%** (0 positions skipped; the 1 mismatch is low-margin) |
| MoE executor | fused_half > 0, grouped = per_token = 0 | fused_half 5824, grouped 0, per_token 0 |
| `crabinfer_moe_host_syncs_total` | 0 | 0 |
| `crabinfer_moe_nonfinite_total` | 0 | 0 |

Other numbers: weights 30.25 GiB in VRAM, 6 distinct experts per step (top_k 6), decode 57.96 tok/s.
Startup log: YaRN factor 40, softmax_scale 0.114721; router top_k 6, Softmax scoring, Greedy grouping, norm_topk_prob false.

Raw outputs (golden.json, result.json, summary.json, logs) were copied off the rental box to a temporary directory on rimini; the tables above are the durable record.
