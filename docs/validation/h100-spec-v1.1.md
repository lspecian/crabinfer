# CrabInfer runtime validation (h100 profile)

- Date: 2026-12-20T11:37:12Z
- Commit: 7187e93 (v1.1-impl; built from a git archive on the box, so the script could not read it), candle fork f1bc1bba
- GPU: NVIDIA H100 NVL, 95830 MiB
- Driver: 570.133.07, CUDA: 12.8
- Models: graph=`Qwen/Qwen3-8B`, bf16=`Qwen/Qwen3-8B`, marlin=`JunHowie/Qwen3-8B-GPTQ-Int4`, embed=`nomic-ai/nomic-embed-text-v1.5`, spec=`XiaomiMiMo/MiMo-7B-RL@732bc55e9159c2f11dd049a700af0a3dbf916668`
- Raw logs: `/root/res/spec`

| Check | Result | Numbers |
|-------|--------|---------|
| spec | PASS | mtp PASS: acc 0.785 (448/571), eq 8/8+0tie, 125.9 vs 94.2 tok/s 1.34x; auto PASS: acc 0.773 (423/547), eq 8/8+0tie, 126.9 vs 94.2 tok/s 1.35x |

## spec

- model: `XiaomiMiMo/MiMo-7B-RL@732bc55e9159c2f11dd049a700af0a3dbf916668` -> `/root/.cache/crabinfer-validate/models/XiaomiMiMo--MiMo-7B-RL@732bc55e9159c2f11dd049a700af0a3dbf916668`
- server extra args: `--chat-template chatml`; max_tokens=128; A/B prompts=all, rounds=2 x 5 requests
- 3060 baseline: acceptance 0.822, 1.80 tokens/verify step, 1.14x tok/s (docs/validation/spec-mimo-3060-v1.1.md)

### --spec mtp: PASS

- verify_spec exit=0 (log: spec.mtp.log, artifacts: spec.mtp/)
- drafts (mtp): accepted/offered = 448/571 = **0.785**; all sources mtp:448/571; verify steps 571, 1.78 tokens/step; mtp_enabled=1; graph replays 0
- equality vs --spec off: 8/8 EQUAL, 0 near-tie (0 exact gap 0), 0 FAIL (gap >= GAP_TOL)
- tok/s A/B: spec 125.9 vs off 94.2 = **1.34x** (ab_bench verdict with B = --spec off: B_slower, A-vs-A' noise 4.5%)
- peak GPU memory during the run: 85469 MiB

```
prompt=0 EQUAL tokens=128
prompt=1 EQUAL tokens=128
prompt=2 EQUAL tokens=128
prompt=3 EQUAL tokens=128
prompt=4 EQUAL tokens=128
prompt=5 EQUAL tokens=128
prompt=6 EQUAL tokens=128
prompt=7 EQUAL tokens=128
```

### --spec auto: PASS

- verify_spec exit=0 (log: spec.auto.log, artifacts: spec.auto/)
- drafts (mtp): accepted/offered = 423/547 = **0.773**; all sources ngram:31/114,mtp:423/547; verify steps 570, 1.78 tokens/step; mtp_enabled=1; graph replays 0
- equality vs --spec off: 8/8 EQUAL, 0 near-tie (0 exact gap 0), 0 FAIL (gap >= GAP_TOL)
- tok/s A/B: spec 126.9 vs off 94.2 = **1.35x** (ab_bench verdict with B = --spec off: B_slower, A-vs-A' noise 3.9%)
- peak GPU memory during the run: 85469 MiB

```
prompt=0 EQUAL tokens=128
prompt=1 EQUAL tokens=128
prompt=2 EQUAL tokens=128
prompt=3 EQUAL tokens=128
prompt=4 EQUAL tokens=128
prompt=5 EQUAL tokens=128
prompt=6 EQUAL tokens=128
prompt=7 EQUAL tokens=128
```

