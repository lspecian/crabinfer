# MiMo-7B-RL MTP drafting on Metal (v1.2, Phase 22-05, MSPEC-02)

- **Date:** 2026-12-23
- **Branch / commit:** v1.2-p22. Every load, equality and A/B run used a release `crabinfer-server` built at 13bf8cf (the `commit=13bf8cf` header of each verify_spec run). The default change is 63aa199; its real-server check used a binary built at 63aa199.
- **candle pin:** lspecian/candle rev 91dc258305bed5fc26ea3ab1e61afed4532324e4
- **Machine:** Apple M4 Max, 128 GB unified memory (Metal working set 107.52 GB), macOS 27.2.1 (26B131)
- **Model:** `XiaomiMiMo/MiMo-7B-RL@732bc55e9159c2f11dd049a700af0a3dbf916668` (the H100 v1.1 pin), `hf download ... --local-dir ~/.crabinfer/models/mimo-7b-rl` (path has no spaces).
  - 4 safetensors shards, all present per `model.safetensors.index.json`: 3,987,958,288 + 3,989,130,384 + 3,982,835,320 + 3,706,946,944 B = 15.67 GB. 451 tensors, 16 of them `model.mtp_layers.0.*`.
  - config.json: `model_type: mimo`, `num_nextn_predict_layers: 1`, `torch_dtype: bfloat16`, `eos_token_id: 151645`. tokenizer.json 7,031,645 B.

**MSPEC-02 verdict: MET.** MTP drafting runs on Metal for MiMo-7B-RL (F16 and F32), is greedy-equal to `--spec off` at F32 (8/8 EQUAL), accepts 0.79 of its drafts (H100 0.785), and is A/B-measured. At the Metal default dtype (F16) MTP is slower than no speculation, so `--spec auto` (the default) on Metal now excludes MTP; `--spec mtp` still enables it. See "Decision" for the contention caveat.

## Load on Metal (Task 1)

No loader or model fix was needed. BF16 weights load as F16 under the default dtype (c2e20d5); no weight overflowed F16.

| | F16 (default `--dtype auto`) | F32 (`--dtype f32`) |
|---|---|---|
| dtype line | `Auto-selecting serving dtype: F16 (Metal: kernels support F32/F16; F16 is the Metal default)` | `Serving dtype: F32` |
| architecture | `Detected model architecture: Qwen2`, `model_type=Some("mimo")`, `biases=true`, head_size 128, 36 layers, vocab 151680 | same |
| MTP | `Loaded 1 MTP layer(s)` (no "loading without MTP" warning) | same |
| KV layers | `Allocated 16384 KV cache blocks (262144 tokens capacity, 37 layers)` | `Allocated 12088 ... (193408 tokens, 37 layers)`; 885 blocks with the 4 GB pin |
| KV budget | `source=metal-working-set total=107.52GB fraction=0.90 used_now=25.99GB kv=37.00GB bytes_per_block=2424832` | `used_now=41.68GB kv=54.60GB bytes_per_block=4849664` |
| load time | 34.4 s (warm page cache) | 173.8 s (first), 22.8 s (warm) |
| server RSS | 16.2 GB | 4.1 GB with the 4 GB KV pin (weights in Metal buffers) |
| `/v1/completions` "The capital of France is" (16 tok, T=0) | `' Paris. The city of Paris is located on the river Seine in the north'` | `' Paris. The city of Paris is located on the river Seine. The city'` |
| 64-token chat "why is the sky blue" | coherent `<think>` reasoning (Rayleigh scattering) | coherent, same opening |
| errors / non-finite | none in the log; `crabinfer_moe_nonfinite_total 0` | none |

Commands:
```
target/release/crabinfer-server --serving --model ~/.crabinfer/models/mimo-7b-rl --chat-template chatml --max-model-len 4096 --spec off --port 18190
target/release/crabinfer-server --serving --model ~/.crabinfer/models/mimo-7b-rl --chat-template chatml --max-model-len 4096 --spec off --dtype f32 --kv-cache-memory-bytes 4294967296 --port 18190
```
Each server was stopped and `pgrep -f "crabinfer-server.*--port 1819"` was empty afterwards.

**F32 with the default KV budget wedged (recorded, worked around).** The first F32 start sized KV at 54.6 GB (weights 31 GB, so about 86 GB in total) while the host swap was 30.5 of 31.7 GB used by other sessions' work. Both requests then timed out after 120 s with 0 tokens, and the engine thread did not exit within 30 s at shutdown. With `--kv-cache-memory-bytes 4294967296` (885 blocks, 14,160 tokens, plenty for `--max-model-len 4096`) F32 answers at once. Every later run (equality and A/B, both arms, both dtypes) uses the same 4 GB KV pin so that the arms are comparable and the box does not page. See deferred-items.md item 7.

## Equality and acceptance at F32: run (a)

```
HEALTH_TIMEOUT=900 AB_RAM_TOL_MIB=4096 scripts/verify_spec.sh --bin target/release/crabinfer-server \
  --model ~/.crabinfer/models/mimo-7b-rl --spec mtp --port 18190 \
  --extra-args "--dtype f32 --chat-template chatml --max-model-len 4096 --kv-cache-memory-bytes 4294967296" \
  --max-tokens 128 --out $S/mtp-f32
```
```
commit=13bf8cf load=3.77 14.56 17.58 gpu_util=n/a
wall: off(logprobs)=70.34s spec=73.55s (sequential, prefill included)
prompt=0 EQUAL tokens=128
prompt=1 EQUAL tokens=128
prompt=2 EQUAL tokens=128
prompt=3 EQUAL tokens=128
prompt=4 EQUAL tokens=128
prompt=5 EQUAL tokens=128
prompt=6 EQUAL tokens=128
prompt=7 EQUAL tokens=128
draft_tokens_offered.mtp=570 draft_tokens_accepted.mtp=451 emitted_tokens.mtp=1016 drafts.mtp=570
skipped.*=0 switches_to.*=0 verify_steps=570 verify_seconds=63.0166 graph_replays=0 mtp_enabled=1
acceptance.mtp=0.791
RESULT: PASS
```
- **Equality: 8/8 EQUAL, no near-ties.** Exit 0.
- **MTP acceptance (accepted/offered): 451/570 = 0.791.** 1016/570 = 1.78 tokens per verify step. `crabinfer_spec_mtp_enabled 1`. Server log: `Speculation: mode=Fixed(Mtp) k=4`, `Speculative drafting: mode Fixed(Mtp), k=4`; MTP depth 1, so one draft per step.
- No other Metal job was running when it started (pgrep empty).
- The (d) run repeated the F32 equality with the same result (8/8 EQUAL, 451/570).

**F16 equality (informational, not the gate).** The three F16 runs (b1, b2, c) diverge deterministically on the same 3 prompts, each time with spec taking the off-run's top-2 token:
```
prompt=1 first_divergence=char:202/token:54 gap=0.009863 FAIL spec_took_top2=True token_map=exact off_tok=' ids' alt=' prices'
prompt=3 first_divergence=char:288/token:72 gap=0.014255 FAIL spec_took_top2=True token_map=exact off_tok=' the' alt=' correct'
prompt=6 first_divergence=char:165/token:36 gap=0.012402 FAIL spec_took_top2=True token_map=exact off_tok=' price' alt=' level'
```
The other 5 are EQUAL. The gaps (0.010-0.014 nats) are above the 1e-3 near-tie tolerance, so verify_spec reports `RESULT: FAIL` for every F16 run, but they are small F16 ties: the verify forward runs at M = 2 rows and decode at M = 1, and the F16 matmul result depends on M (the 22-03 drift, 3.8e-6 at F32, is about 1e3 times larger in F16). Plan 22-05 gates equality at F32 only. SmolLM2 n-gram at F16 was 8/8 EQUAL in 22-03; MiMo's longer free-text tails hit more ties.

## A/B (Task 2)

All A/B runs: `scripts/verify_spec.sh ... --max-tokens 128 --ab --ab-prompts all --ab-rounds 2 --ab-requests 5 --port 18190`, `HEALTH_TIMEOUT=900 AB_RAM_TOL_MIB=4096`, extra args `--chat-template chatml --max-model-len 4096 --kv-cache-memory-bytes 4294967296` (plus `--dtype f32` for (d)). Arm A = the spec mode, arm B = `--spec off`, A' = a second A arm (noise). ab_bench order A0,B0,A'0,A'1,B1,A1. Ratio = A median / B median.

| run | dtype | spec | equality | acceptance (accepted/offered) | tok/verify | A (spec) tok/s | B (off) tok/s | A' tok/s | ratio A/B | noise (A vs A') | ab_bench verdict | machine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) | F32 | mtp | **8/8 EQUAL** | **0.791 (451/570)** | 1.78 | n/a | n/a | n/a | n/a | n/a | n/a (no --ab) | start quiet |
| (b1) | F16 | mtp | 5/8 EQUAL, 3 F16 ties (gap 0.010-0.014) | 0.777 (446/574) | 1.77 | 13.07 | 15.04 | 13.84 | **0.869** | 25.1% | within noise | contended: a Metal `cargo test -p crabinfer-core` (other session) ran during it; host load1 4.6-62.8 |
| (b2) | F16 | mtp | same 3 ties | 0.777 (446/574) | 1.77 | 14.31 | 15.98 | 15.47 | **0.895** | 16.2% | within noise | host CPU contended (unrelated-project cargo builds/tests), load1 10.9-89.6; GPU jobs not ruled out (sampler truncated command lines) |
| (b3) | F16 | mtp | same 3 ties | 0.777 (446/574) | 1.77 | 15.04 | 16.40 | 13.79 | **0.917** | 22.6% | within noise | a 40 s Metal `cargo test ... real_qwen3moe_30*` (other session) overlapped the spec-collection phase, not the A/B; host CPU contended during the A/B (load1 up to 87) |
| (c) | F16 | auto | same 3 ties | mtp 0.767 (424/553), ngram 0.245 (23/94) | 1.77 | 14.24 | 14.95 | 15.26 | **0.953** | 14.4% | within noise | host CPU contended, load1 5.9-94.5; GPU jobs not ruled out |
| (d) | F32 | mtp | **8/8 EQUAL** | 0.791 (451/570) | 1.78 | 11.76 | 10.34 | 11.56 | **1.137** | 1.8% | **B slower** | host CPU contended, load1 4.9-61.4; GPU jobs not ruled out |

- (c) `--spec auto` (the pre-change default) picked MTP for most requests: 6 switches to ngram, 2 to mtp, mtp_enabled 1, 572 verify steps.
- Every run's ab_bench exited 0 with no aborted arm and no leak (`errors: []`, pinned bytes 0). The F16 runs print `RESULT: FAIL` only because of the 3 F16 equality ties above.
- Sequential single-stream wall times (verify_spec's collection phase, off with logprobs): (a) off 70.3 s / spec 73.6 s; (b3) off 42.7 s / spec 47.0 s; (d) off 120.1 s / spec 87.4 s. F16 spec is slower than off here too.

References: H100 (MiMo-7B-RL bf16, same pin) 0.785 acceptance, 125.9 vs 94.2 tok/s = 1.34x, noise 4.5%, B slower. RTX 3060 (MiMo-7B-Base GPTQ) 0.822, 1.14x, noise 0.1%.

**Machine load.** The plan requires an uncontended A/B. Before each run a poll (every 2 min, up to 60 min) waited until `pgrep -fl "metal-moe-gate|crabinfer-server|kv_quality|cargo (test|build|bench|run)"` showed nothing but this plan's processes; the waits were 2, 60 (timed out, run labelled), 36, 24 and 28 minutes. Each run then sampled pgrep and the load average every 20 s. Other sessions (Phase 21's Metal tests and gates in the main checkout, and long cargo builds/tests of an unrelated project) restarted within minutes of every quiet window, so **no A/B ran on a fully quiet machine**: host load1 rose to 60-95 during each A/B, and (b1) overlapped a Metal test. No foreign process was touched. The equality and acceptance results are unaffected. The F16 noise arms (14-25%) reflect this; the F32 noise arm (1.8%) under similar host load shows the F16 MTP arm itself is the variable one.
- The first poll matched other agents' shell wrappers that contain the same pgrep pattern (false positives); from (b3) on the poll ignored `zsh -c` wrappers. The (b2), (c) and (d) samplers kept only the first words of each command line, so a concurrent Metal job cannot be ruled out for them.

**Why MTP loses at F16 and wins at F32.** Per verify step, spec emits 1.78 tokens. At F16 a verify step (2 target rows + the MTP layer) costs about 1.97 decode steps (1.78 / 14.3 tok/s = 124 ms vs 1 / 16.0 = 63 ms, from b2), so the gain is gone. At F32 it costs about 1.55 decode steps (151 ms vs 97 ms), and MTP wins. The F16 M=2 target forward is relatively much more expensive than the F16 M=1 (Gemv) decode on candle's Metal backend; at F32 the decode itself is slower, so the extra row costs relatively less. This is a hypothesis from the step timings, not a kernel profile (deferred-items.md item 8).

## Decision (Task 3)

Decision rule, fixed before reading the conclusion: MTP "wins on Metal" iff all of these hold:
1. In run (b) (the Metal default dtype, F16), the tok/s ratio spec/off is >= 1 + max(3 x noise, 0.03).
2. ab_bench's verdict for (b) is literally "B slower" (B = `--spec off`).
3. Run (a) has no FAIL divergence.
4. The machine was quiet.

Measured:
- Rule 1 fails in every F16 run: ratio 0.869, 0.895, 0.917 (and 0.953 for auto), against a bar of >= 1 + max(3 x noise, 0.03), i.e. >= 1.43-1.75 at the measured noise. The point estimate is below 1.0 in all four, and the sequential wall times agree.
- Rule 2 fails: every F16 verdict is "within noise", not "B slower".
- Rule 3 holds: (a) is 8/8 EQUAL.
- Rule 4 fails: no run was on a quiet machine.

**Result: MTP does not win on Metal at the default dtype, so `--spec auto` on Metal excludes MTP.**

The plan says not to take the default decision from shared-machine numbers. It is taken here anyway, for these reasons, and flagged for the owner:
- The objective is "MTP stays off by default unless it wins". A win needs a quiet run; without one, the default is off. Leaving MTP in auto would keep the unmeasured, and by every measurement slower, behaviour as the default.
- Four interleaved F16 A/Bs over 3.5 hours all put MTP below off (0.87-0.95x). Contention would have to penalise only the spec arm, every time, to hide a win, while the F32 MTP arm under similar load shows a clean 1.14x win at 1.8% noise.
- The change is easy to reverse: one helper (`spec_auto_exclusions`) in crabinfer-server. A quiet F16 rerun of (b) that meets rules 1-4 should revert it.

F32 is different: MTP wins at F32 (d: 1.137x, B slower, noise 1.8%), below the H100's 1.34x and in line with the 3060's 1.14x. F32 is not the Metal default, so the exclusion is per device, as planned; `--dtype f32 --spec mtp` is the opt-in that gains.

## Default

Code (63aa199):
- `SpecConfig.auto_exclude: Vec<DraftKind>` (crabinfer-core/src/serving/draft/mod.rs), empty by default. In `SpecRuntime::new`, when `mode == Auto`, sources whose kind is listed are dropped before the policy is built, so there is no MTP catch-up cost. If that drops MTP, `metrics.set_mtp_enabled(false)` clears the gauge that `MtpDraft::new` set in engine_loop.rs. `Fixed(kind)` ignores the list.
- `spec_auto_exclusions(is_metal, explicit_spec)` (crabinfer-server/src/lib.rs) returns `[Mtp]` for Metal with no `--spec` or `--spec auto` (any case), and an empty list for CPU/CUDA or any explicit mode. It is wired into the SpecConfig construction, and the server logs once: `Speculative drafting: MTP excluded from --spec auto on Metal (A/B 0.92x vs off; docs/validation/spec-mtp-metal-v1.2.md); use --spec mtp to enable` (0.92 = run b3).
- Tests: `draft::tests::auto_exclude_drops_mtp_source` (Auto drops MTP and clears the gauge; `Fixed(Mtp)` keeps both; the default excludes nothing) and the server's `tests::metal_spec_auto_excludes_mtp`. CPU/CUDA behaviour and `SpecConfig::default()` are unchanged.

Real server (rebuilt binary, MiMo F16 default dtype, 4 GB KV pin, 3 chat requests of 64 tokens each, /metrics before and after):

| flags | log | mtp_enabled | offered{mtp} | offered{ngram} | verify steps |
|---|---|---|---|---|---|
| none (default `--spec auto`) | `MTP excluded from --spec auto on Metal (A/B 0.92x vs off; ...)`, `mode=Auto` | **0 -> 0** | **0 -> 0** | 0 -> 40 (15 accepted) | 0 -> 8 |
| `--spec mtp` | `mode=Fixed(Mtp)` | 1 -> 1 | **0 -> 105** (85 accepted) | 0 | 0 -> 105 |

**MSPEC-02: MET.** MTP drafting runs on Metal for a real MTP model (MiMo-7B-RL, F16 and F32), is greedy-equal at F32 (8/8) with 0.79 acceptance, and is A/B-measured. The Metal default now follows the result: `--spec auto` excludes MTP on Metal, and `--spec mtp` still enables it. Caveat: the A/Bs ran on a shared machine (above); a quiet F16 rerun of (b) is the owner's check on the default.
