# MiMo-7B GPTQ MTP drafting on the RTX 3060 (v1.1, plan 15-07)

**Status: PASS.** MiMo-7B-Base GPTQ serves on the 6 GB RTX 3060 with `--spec mtp`.
- Real-model MTP acceptance is **0.822** (213/259).
- Greedy output matches `--spec off` on 5/8 prompts. The other 3 prompts diverge only at **exact top-2 ties** (gap 0.000000, BF16 logits), which the 15-06 policy accepts as near-ties.
- `--spec mtp` decodes at **1.14x** the tok/s of `--spec off` (noise 0.1%).

- Date: 2026-12-19
- Commits (wt/15):
  - `3c5a764`: loader options.
  - `65e5a73`: host-side INT4 reinterpret and park-first Marlin repack.
  - The verify_spec runs used a release binary built from the `65e5a73` tree. The mtp run's `commit=3c5a764` header is the git HEAD at run time; the tree was already the `65e5a73` content, committed during the run.
  - `--half-lm-head` became an explicit flag after these runs (see "lm_head precision" below). The runs used the half head, which that flag now selects.
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, driver 580.178.04, sm_86. Host has 30 GB RAM and is shared with other agents. Every GPU run held `flock /tmp/crabinfer-gpu.lock`.
- Build: release `crabinfer-server --no-default-features --features cuda`, `NVCC_CCBIN=gcc-12`, `CUDA_COMPUTE_CAP=86`.
- Model: `Siddharth63/MiMo-7B-Base-4bit-Autoround-GPTQ-sym` at commit `81c8e4fb88638793c550f1976d705ddd81e4a4ea`. 6.23 GB on disk; the LFS SHA-256 of both shards and tokenizer.json was verified.

## Checkpoint layout (checked against RESEARCH)

| Item | RESEARCH | Actual |
|---|---|---|
| `num_nextn_predict_layers` | 1 | 1 |
| `desc_act` | false | false (sym, group 128, AutoRound 0.5.1 `gptq` export, v1 zeros: +1 normalized for 252 layers) |
| MTP layer | FP16 `model.mtp_layers.0.*` | **BF16**, 16 tensors, all `.weight`/`.bias` (no `.qweight`). `input_proj` [4096, 8192] |
| lm_head / embed_tokens | FP16 | **BF16** [151680, 4096] each, untied |
| decoder layers | GPTQ INT4 | GPTQ INT4 (I32 qweight/qzeros, F16 scales, I32 g_idx ignored), 36 layers, q/k/v bias F16 |
| EOS | `<|im_end|>` 151645 for chat | config.json and generation_config.json both say **151643** (`<|endoftext|>`, base model). The server now reads it from config (151643). |
| chat template | | `model_type: mimo` maps to the `llama` template in `chat_template_arch`. Runs pass `--chat-template chatml`; the template detection is owned by another agent and was not changed here. |

## Server command

```
crabinfer-server --serving --model <snapshot> \
  --weights-via-host --embeddings-on-host --half-lm-head \
  --enforce-eager --max-model-len 2048 --gpu-memory-utilization 0.95 \
  --max-num-batched-tokens 128 --chat-template chatml --spec mtp
```

`--max-num-batched-tokens 128` is required on 6 GB.
- The activation reserve counts F32 logits for every batched token (`gpu_memory.rs` `estimate_activation_memory`). At the default 2048 that is 2048 x 151680 x 4 B = 1.24 GB, and the reserve came to 1.61 GB in total.
- After the weights there is 0.59 GB left under the 0.95 fraction, so KV fell to the 16-block floor (256 tokens).
- At 128 the reserve is 0.33 GB and KV gets 108 blocks.
- The prefill-logits change in progress elsewhere (lm_head on the last token only) should shrink this reserve, but it was not part of these runs.

## VRAM

| Stage | MiB | Note |
|---|---|---|
| Baseline (idle GPU) | 18 | |
| CUDA context + PTX | 145 | |
| First attempt, plan flags, before the 15-07 Task 2 fixes | **OOM at 5777** during layer construction | I32 qweight/qzeros uploaded, then round-tripped device→host→device per tensor (`packed_to_u32`) |
| Model built (lm_head BF16 + 36 GPTQ layers + MTP BF16), before Marlin | 4977 | RESEARCH estimate: about 4.98 GB |
| After Marlin, parking qweight *after* the tile upload | 5713 | +736 MiB over 252 repacks (fragmentation) |
| **After load, park-first repack** (final) | **4977** (used_now 4.80 GB) | Marlin 252 layers; MTP layer loaded |
| After load + 108 KV blocks (`--max-num-batched-tokens 128`) | 5169 | KV: 2,424,832 B/block (37 layers incl. MTP), 1728 tokens |
| **During generation** (`--spec mtp`) | **5189** | peak of the whole run |
| Host RSS (max) | 18.0 GB | Staged checkpoint during load. After load, the FP32 embedding table (2.48 GB) and parked INT4 qweights (~3.0 GB) stay on the host. |

FP32 lm_head (no `--half-lm-head`, all other flags the same): see "lm_head precision".

## MTP acceptance and equality (`scripts/verify_spec.sh --spec mtp --ab`)

```
run=mtp RESULT: PASS   (8 prompts, 64 max tokens, gap tol 1e-3)
prompt=0 EQUAL tokens=27
prompt=1 EQUAL tokens=64
prompt=2 EQUAL tokens=64
prompt=3 EQUAL tokens=64
prompt=4 first_divergence=char:189/token:37 gap=0.000000 NEAR-TIE spec_took_top2=True token_map=exact off_tok=' and' alt='.'
prompt=5 first_divergence=char:81/token:19 gap=0.000000 NEAR-TIE spec_took_top2=True token_map=exact off_tok=' village' alt=' town'
prompt=6 first_divergence=char:77/token:16 gap=0.000000 NEAR-TIE spec_took_top2=False token_map=exact off_tok=' supply' alt=' supply'
prompt=7 EQUAL tokens=64
draft_tokens_offered.mtp=259 draft_tokens_accepted.mtp=213 emitted_tokens.mtp=467 drafts.mtp=259
verify_steps=259 verify_seconds=40.98 graph_replays=0 mtp_enabled=1 skipped.*=0
acceptance.mtp=0.822
```

- **Acceptance:** 213/259 = **0.822** at MTP depth 1. That is **1.80 tokens per verify step**: 467 emitted over 259 steps.
- **Pitfall 5 check:** acceptance on greedy prose is well above the 30% threshold that would point to a hidden-tap, concat-order or norm bug. The MTP math from 15-02 holds on the real checkpoint.
- **Equality:** 5/8 EQUAL. All 3 divergences are exact top-2 ties in the spec-off logprobs: the top two logprobs are identical (`-0.91938`/`-0.91938`, `-1.44744`/`-1.44744`, `-0.7865`/`-0.7865`), and spec emitted the other tied token.
  - Prompt 6 prints `spec_took_top2=False` only because the tied pair sorts with `' available'` first. Spec took `' available'`, the other member of the tie.
  - Across the 475 spec-off positions, 10 (2.1%) have an exact top-2 tie.
  - Cause: the lm_head is BF16, so logits carry an 8-bit mantissa (resolution 0.125 at |logit| 16-32). Verify (GEMM, M = 2 rows) and decode (GEMV, M = 1) round the last bits differently, so an exact tie can break either way. No divergence had a non-zero gap.

`--spec auto` (same flags):

```
run=auto RESULT: PASS
EQUAL on prompts 0,1,2,3,7; prompts 4,5,6: the same three exact ties (gap 0.000000)
draft_tokens_offered.ngram=25 accepted.ngram=10 (0.400)   draft_tokens_offered.mtp=251 accepted.mtp=206 (0.821)
emitted.mtp=452 emitted.ngram=15 verify_steps=256 switches_to.ngram=1 switches_to.mtp=1 mtp_enabled=1
```

The selector starts on MTP, probes n-gram once on a repetitive prompt, and returns to MTP.

## Throughput A/B (`ab_bench`, arm A = spec, arm B = `--spec off`, noise arm A')

The default ab_bench prompt is "Explain the theory of relativity in simple terms.", with 64 max tokens, 2 rounds x 5 requests, interleaved order A0,B0,A'0,A'1,B1,A1. Load average during the runs was 1.3-4.5.

| A | tok/s A | tok/s B (off) | A' (noise) | delta (B-A)/A | noise | verdict |
|---|---|---|---|---|---|---|
| `--spec mtp` | 9.9 | 8.7 | 9.9 | -12.0% | 0.1% | **spec 1.14x faster**, well outside noise |
| `--spec auto` | 9.9 | 8.7 | 9.9 | -12.0% | 0.3% | **spec 1.14x faster** |

Verify cost: 40.98 s / 259 steps = 158 ms per 2-row verify step. Plain decode at 8.7 tok/s is 115 ms per token. One verify step emits 1.80 tokens, i.e. 88 ms per token on the verify alone. The end-to-end gain (1.14x) is below that 1.31x because the MTP draft forward (one MTP layer plus a full 151680-row lm_head) and prefill/catch-up are not free.

**Against RESEARCH** (LOW confidence estimate of about 1.3-1.4x at about 90% acceptance, depth 1): measured acceptance is 82% and the speedup is 1.14x.
- At 82% the ideal tokens per step is 1.82 (measured 1.80), so the shortfall is cost, not acceptance.
- The draft step (MTP layer + BF16 lm_head read + host-embedding round trip) costs more than RESEARCH's 35% of a decode.

Absolute speed is low: 8.7 tok/s for a 7B INT4 model, against 52 tok/s for Qwen2.5-0.5B GPTQ in 15-06. Contributing causes:
- eager execution (GPTQ is not capture-safe, and host embeddings disable graphs);
- an FP32 residual stream for GPTQ (DTYPE-04);
- a host sync per step for the embedding gather.

The A/B compares like with like, but on a faster stack the MTP fraction of step time changes. 15-08 should re-measure.

## lm_head precision (`--half-lm-head`)

The half (BF16) untied head saves 1.24 GB and is what makes MiMo fit on 6 GB. It is opt-in (`--half-lm-head`) because it changes DTYPE-04 behaviour: logits come out BF16, and exact ties appear in about 2% of greedy positions. The default keeps the FP32 head.

FP32-head attempt on the 3060 (same flags minus `--half-lm-head`, final binary):
- **CUDA_ERROR_OUT_OF_MEMORY at 5777 MiB peak.** It fails right after `Qwen2 model loaded`, while the MTP layer loads.
- The FP32 head is 151680 x 4096 x 4 B = 2.48 GB, versus 1.24 GB in BF16, so the total would be about 4977 + 1242 = 6219 MiB, which is more than the 6144 MiB card.
- So on the 3060, MiMo needs the half head. A tie-free equality check needs a bigger GPU: 15-08 on the H100 can run without `--half-lm-head` (and without `--embeddings-on-host`).

Re-check with the final binary (`--half-lm-head` explicit):
- The probe output is identical to the earlier runs (" Paris. It is the largest city in France...", fibonacci code), MTP 69/73 accepted, 5169 MiB after load, 5189 MiB serving.

## DRAFT-03 status (per the plan's rule)

DRAFT-03 needs "accepted > 0 and equality on MiMo-7B on the 3060". Measured: accepted 213 > 0 (0.822). Equality: 5/8 exact, and 3/8 diverge only at exact (gap 0) ties, documented above under the 15-06 near-tie policy.

Recommendation to the orchestrator: DRAFT-03 can move to Complete on this evidence. The orchestrator owns REQUIREMENTS.md, and this plan did not edit it. If a tie-free check is wanted, 15-08 can repeat the run on the H100 with the FP32 head (no `--half-lm-head`), where MiMo fits with room to spare.

## Checkpoint on disk

`/home/ubuntu/.cache/crabinfer/models--Siddharth63--MiMo-7B-Base-4bit-Autoround-GPTQ-sym/snapshots/81c8e4fb88638793c550f1976d705ddd81e4a4ea` (6.23 GB, plain files, single cache location). See the 15-07 SUMMARY for whether it was kept.
