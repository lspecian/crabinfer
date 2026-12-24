# Qwen4-35B-A3B on the Mac: feasibility spike (Phase 23, QWN4-01)

Date: 2026-12-23
Branch: v1.2-impl (record committed from `v1.2-p23-b`, based on `50947ae`)
candle pin: `cc239bac` (lspecian/candle `v1.2-rebase`)
Machine: Apple M4 Max, 128 GB unified memory, macOS 27.2.1 (26B131).
Reference of record: Homebrew llama.cpp `version: 1.1.1 (build 12977, commit 1579b0254)`, which supports `qwen4exp` (PR #33626, merged 2026-12-03).

## 1. Summary
- A quantized Qwen4-35B-A3B GGUF exists that candle can read: bartowski `Qwen4-35B-A3B-Q4_K_M.gguf`, 37,308,182,816 bytes, one file.
- The GGUF architecture is **`qwen4exp`**. It is a new hybrid: Gated DeltaNet (30 layers), gated full attention with a QSA block indexer (10 layers), 4-stream hyper-connections in place of every norm, an n-gram per-layer embedding (PLE) on layer 1, and a 256x8 MoE with a shared expert. The vision tower is a Qwen3-VL ViT.
- llama.cpp on this machine loads and runs it: text, chat with thinking on and off, and images. It measured 78.18 tok/s tg128 on this file.
- Every component has an exact, readable reference (llama.cpp `qwen4exp.cpp`, transformers 5.27.1 `modular_qwen4_exp.py`). Only the gated delta-rule scan needs a new Metal kernel; llama.cpp has one (MIT) to port.
- **Recommendation: GO** on the GGUF path.

Machine conditions: other agents were active. The 1-minute load average was 5.1-5.7 during the timed llama.cpp runs and 7-15 earlier, with npm jobs visible. These are **not** quiet-machine numbers. The first `llama-simple` run overlapped the spike's own sha256 job.

## 2. Files on Hugging Face
Checked 2026-12-23 through the public HF API.

| Repo | Quant files | Notes |
|---|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF` (most downloaded) | BF16, Q8_0, UD-IQ1..UD-Q8_K_XL; each quant is 2 files, file 2 holds only the PLE table | UD-Q4_K_M = 23.66 + 11.52 GB. Experts **IQ4_XS**, table **IQ4_NL**. MTP built in; `MTP/`, `engram/` and `mmproj-{BF16,F16,F32}` sidecars |
| `ggml-org/Qwen4-35B-A3B-GGUF` | Q2_K, Q4_K_M, Q8_0, each 3 files (file 1 is metadata only, 10.9 MB) | Q4_K_M = 32.9 GB; table **IQ4_NL**; hyper-connections BF16; no MTP block |
| `bartowski/Qwen4-35B-A3B-GGUF` | single-file IQ1_M..Q6_K; Q6_K_L/Q8_0/bf16 split | **Q4_K_M = 37,308,182,816 B**, table **Q5_0**; `mmproj-Qwen4-35B-A3B-f16.gguf` 899,283,168 B |
| `lmstudio-community/Qwen4-35B-A3B-GGUF` | Q4_K_M (36.08 GB), Q6_K, Q8_0 | all K-quants; table Q5_0 |
| `Qwen/Qwen4-35B-A3B` | BF16 safetensors, `tokenizer-compat/` | official; `tokenizer-compat/tokenizer.json` is the HF-tokenizers form of the tiktoken encoder |
| `mlx-community/Qwen4-35B-A3B-8bit` | mlx-vlm layout, 8-bit affine | in the local HF cache (60 GB); needs mlx-vlm `main` |

**Why bartowski Q4_K_M.** Its 912 tensors use only types that candle `GgmlDType` reads at `cc239bac` (F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K). The unsloth UD-* and ggml-org quants use IQ4_XS and IQ4_NL, which candle cannot read at `cc239bac`. It is one file, imatrix-calibrated, its experts are Q4_K/Q6_K (the types the Phase 21 IndexedGguf Metal executor already runs), and llama.cpp runs the identical file, so the reference is exact on the weights.

Gate model files, in `~/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/` (checked by `MODE=verify bash scripts/qwen4-model.sh`, which prints `sha256_verified=yes`):

| File | Bytes | sha256 (equals the HF LFS oid) | Source |
|---|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M.gguf` | 37,308,182,816 | `e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7` | bartowski |
| `mmproj-Qwen4-35B-A3B-f16.gguf` | 899,283,168 | `96366d806953a079b225b2357bda77c5bed90712d0147e2815f6747667c7bbad` | bartowski |
| `tokenizer.json` | 13,305,274 | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` | `Qwen/Qwen4-35B-A3B` `tokenizer-compat/tokenizer.json`; byte-identical to the `mlx-community/Qwen4-35B-A3B-8bit` snapshot copy, which was the copy placed |

`MODE=fetch bash scripts/qwen4-model.sh` downloads any missing file from the public repos (no token) and then verifies.

## 3. GGUF metadata and tensor layout
Header parsed byte for byte with an own parser (bartowski Q4_K_M; the same keys in unsloth and ggml-org):

```
general.architecture = 'qwen4exp'          # not qwen4_moe, not qwen35moe
qwen4exp.block_count = 41                  # 40 trunk + 1 MTP (blk.40); ggml-org Q4_K_M has 40
qwen4exp.nextn_predict_layers = 1
qwen4exp.embedding_length = 2048
qwen4exp.context_length = 1048576
qwen4exp.attention.head_count = 16 ; head_count_kv = 2 ; key_length = value_length = 256
qwen4exp.rope.dimension_count = 64 ; rope.dimension_sections = [11, 11, 10, 0] ; rope.freq_base = 1e7
qwen4exp.attention.layer_norm_rms_epsilon = 1e-6
qwen4exp.expert_count = 256 ; expert_used_count = 8
qwen4exp.expert_feed_forward_length = 512 ; expert_shared_feed_forward_length = 512
qwen4exp.ssm.conv_kernel = 4 ; ssm.state_size = 128 ; ssm.group_count = 16 ; ssm.time_step_rank = 32 ; ssm.inner_size = 4096
qwen4exp.attention.recurrent_layers = [T,T,T,F, ...]   # 41 bools; F on every 4th layer and on the MTP layer
qwen4exp.full_attention_interval = 4
qwen4exp.hyper_connection.count = 4 ; hyper_connection.low_rank = 256
qwen4exp.attention.indexer.head_count = 4 ; indexer.key_length = 128 ; indexer.top_k = 2048
qwen4exp.attention.compress_ratios = [0,0,0,4, ...]    # 4 on attention layers and MTP
qwen4exp.ple.layers = [1]                  # 0-based (HF ple_layer_ids [2] is 1-based)
qwen4exp.ple.ngram_size = 3 ; ple.heads_per_ngram = 8 ; ple.conv_kernel = 4
qwen4exp.ple.eos_token_id = 248044         # <|endoftext|>, the n-gram reset token
qwen4exp.ple.image_token_id = 248056       # <|image_pad|>
qwen4exp.embedding_length_per_layer_input = 128
qwen4exp.ple.layer_multipliers = [23703573157769, 20109073645365, 8052911324071]    # u64 (GGUF type 10)
qwen4exp.ple.head_offsets = [0, 10000019, 20000098, ...] (16)                       # u64
qwen4exp.ple.head_vocab_sizes = [10000019, 10000079, ...] (16 primes)                # u64
tokenizer.ggml.model = 'gpt2' ; tokenizer.ggml.pre = 'qwen4' ; 248320 tokens ; 247587 merges
tokenizer.ggml.eos_token_id = 248046 (<|im_end|>) ; padding_token_id = 248044 ; add_bos_token = False
tokenizer.chat_template = 11670 chars (the official tokenizer-compat/chat_template.jinja with LF line endings)
```

The three PLE arrays are u64 and must stay u64; a round trip through f32 or f64 corrupts them. `general.size_label` is `35B-A3B` (bartowski) or `256x23B` (unsloth, ggml-org). The total is 56.38B parameters: 35B body, 20.5B PLE table, plus MTP.

GGUF dims are `[ne0 = in, ne1 = out]`.

Global tensors:

| Tensor | Type | Dims | Role |
|---|---|---|---|
| `token_embd.weight` | Q8_0 | [2048, 248320] | embeddings (untied) |
| `output.weight` | Q8_0 | [2048, 248320] | lm_head |
| `output_hc_norm.weight` | F32 | [8192] | final mixer grouped-RMSNorm gamma (1+w already folded) |
| `output_hc_down.weight` / `output_hc_up.weight` | BF16 | [8192, 256] / [256, 8192] | final mixer (no inject) |
| `per_layer_token_embd.weight` | Q5_0 | [128, 160003584] | PLE n-gram table: 20.48B values, 14.08 GB at Q5_0 |

Every block `blk.N` (N = 0..39, and MTP `blk.40`):

| Tensor | Type | Dims | Role |
|---|---|---|---|
| `hc_attn_norm` / `hc_ffn_norm` | F32 | [8192] | grouped RMSNorm over 4 streams x 2048 (1+w folded) |
| `hc_attn_down_inject` / `hc_ffn_down_inject` | Q8_0 | [8192, 260] | fused `[down(256) | inject(4)]` |
| `hc_attn_up` / `hc_ffn_up` | Q8_0 | [256, 8192] | mixer up-projection |
| `ffn_gate_inp` | F32 | [2048, 256] | router |
| `ffn_{gate,up}_exps` / `ffn_down_exps` | Q4_K / Q6_K / Q8_0 | [2048, 512, 256] / [512, 2048, 256] | 256 stacked experts |
| `ffn_{gate,up,down}_shexp` | Q8_0 | [2048, 512] / [512, 2048] | shared expert |
| `ffn_gate_inp_shexp` | F32 | [2048] | shared-expert sigmoid gate |

Linear-attention (Gated DeltaNet) blocks, 30 of them (N mod 4 != 3):

| Tensor | Type | Dims | Role |
|---|---|---|---|
| `attn_qkv_gate` | Q8_0 | [2048, 12288] | fused `[qkv (8192 = q 2048 | k 2048 | v 4096) | z (4096)]` |
| `ssm_beta_alpha` | F32 | [2048, 64] | fused `[beta(32) | alpha(32)]` |
| `ssm_conv1d` | F32 | [4, 8192] | causal depthwise conv over the q/k/v channels |
| `ssm_a` | F32 | [32] | stored as `-exp(A_log)`: all negative (min -237, max -0.005) |
| `ssm_dt.bias` | F32 | [32] | dt bias |
| `ssm_norm` | F32 | [128] | gated RMSNorm gamma, **plain** (not 1+w; mean 0.95) |
| `ssm_out` | Q8_0 | [4096, 2048] | out projection |

Attention blocks, 10 of them (N mod 4 == 3), plus `blk.40`:

| Tensor | Type | Dims | Role |
|---|---|---|---|
| `attn_q` | Q8_0 | [2048, 8192] | per head `[q(256) | gate(256)]`, 16 heads |
| `attn_k`, `attn_v` | Q8_0 | [2048, 512] | 2 KV heads x 256 |
| `attn_q_norm`, `attn_k_norm` | F32 | [256] | per-head RMSNorm (1+w folded) |
| `attn_output` | Q8_0 | [4096, 2048] | o_proj |
| `indexer.q_proj` / `indexer.k_proj` | BF16 | [2048, 512] / [2048, 128] | QSA indexer: 4 query heads, 1 key head, 128 each |
| `indexer.q_norm` / `indexer.k_norm` | F32 | [128] | (1+w folded) |

PLE block (`blk.1` only): `ple_key` Q8_0 [2048, 8192]; `ple_value` Q8_0 [2048, 2048]; `ple_norm_key` / `ple_norm_query` / `ple_norm_conv` F32 [8192] (1+w folded); `ple_conv1d` F16 [4, 8192].

MTP (`blk.40`, Q4_0): an attention block plus `nextn.{eh_proj, enorm, hnorm, hc_head_down, hc_head_norm, hc_head_up}`. It is ignored in this phase; llama.cpp also reports it "unused -- ignoring" without a draft model.

**There are no `attn_norm`, `ffn_norm` or `output_norm` tensors.** The hyper-connection grouped RMSNorms replace every layer norm, and the final mixer is the output norm.

Type histogram (912 tensors): Q8_0 386, F32 365, Q4_K 100, BF16 24, Q6_K 18, Q4_0 17 (MTP), Q5_0 1, F16 1. For comparison, unsloth UD-Q4_K_M has 16 IQ4_XS tensors and an IQ4_NL table; ggml-org Q4_K_M has an IQ4_NL table.

Conventions read from the bytes and the converter: `(1+w)` is already folded into every RMSNorm gamma except `ssm_norm`; `ssm_a` is already `-exp(A_log)`; the GDN V heads are **tiled** in the GGUF (v-head j uses k-head j mod 16), not interleaved as in HF.

## 4. Component map
| Component | Semantics (HF `modular_qwen4_exp.py` and llama.cpp `qwen4exp.cpp` agree) | crabinfer/candle has | To build | New Metal kernel |
|---|---|---|---|---|
| Residual streams | `res = repeat(embed, 4)` -> [T, 4, 2048]; every block runs mix -> block -> combine, twice (attention/GDN, then MoE) | nothing | HC mix/combine | no |
| HC mix | per-stream RMSNorm x gamma; `[lo | inj] = W_down_inject . xn / 4`; `mixed = mean_s(xn_s * sigmoid(W_up . silu(lo)))` | RmsNorm, QMatMul, silu, sigmoid | yes | no |
| HC combine | `res += 2 * sigmoid(inj)[s] * block_out` per stream | — | yes | no |
| Final mixer | the same mix with `output_hc_*`, no inject, then `output.weight` | — | yes | no |
| Gated DeltaNet (30 layers) | fused in-proj; causal conv k=4 + SiLU; L2-norm q/k; `g = softplus(alpha + dt_bias) * ssm_a`; `beta = sigmoid(beta)`; delta-rule scan with f32 state 32 x 128 x 128; `rmsnorm(o) * ssm_norm * sigmoid(z)` (sigmoid, not Qwen3.5's silu); out-proj | nothing wired | layer + per-sequence state | **yes**: the recurrent scan. Port ggml `kernel_gated_delta_net_impl` (`gated_delta_net.metal`, MIT, 326 lines) |
| Full attention (10 layers) | `[q | gate]` per head; q/k norm; NeoX RoPE on the first 64 of 256 dims, theta 1e7; GQA 16/2; scale 1/16; `out * sigmoid(gate)` | Phase 20 head-256 Metal paged attention, candle `sdpa` hs256 | gated-q split, partial RoPE, layer-to-KV map | no |
| QSA indexer | 4 indexer query heads x 128; pooled key per complete 4-token block; score = `sum_h relu(q_h . k_pool) / sqrt(128)`; keep the top 512 complete blocks plus the incomplete tail | candle `arg_sort_last_dim`, `sdpa` with mask | pooled-key store, score, top-k, gathered/masked attention | no for correctness |
| PLE / n-gram (layer 1) | host n-gram hash (u64 wrapping mul/XOR) -> 16 rows of 128 from the table; gated lookup; dilated conv (K=4, dilation 3) with state; added to `res` before layer 1's HC mix | host embedding precedent (`--embeddings-on-host`) | yes; the 14 GB table is read by mmap row gather + host dequant, never loaded as a QTensor | no |
| MoE + shared expert | softmax router, top-8, renormalized; `+ sigmoid(w_shexp_gate . x) * SwiGLU_shexp(x)` | IndexedGguf executor (Phase 21), `RouterConfig::softmax_greedy` | shared expert in the GGUF MoE block | no |
| Vision | Qwen3-VL ViT: patch 16, temporal 2, 27 blocks, hidden 1152, 2-D RoPE, `qwen3vl_merger` to 2048, no deepstack | candle-transformers `qwen3_vl/vision.rs`, `image` crate, `ContentPart::ImageUrl` parsing | mmproj name map, preprocessing, placeholder expansion, 3-D M-RoPE positions, request plumbing | no |
| Tokenizer | GPT-2 BPE, `ignore_merges=true`, 248320 vocab | `tokenizers` 0.23 | ship `tokenizer.json` next to the GGUF (done) | — |
| Chat template | see section 5 | ChatML families; no Jinja renderer | a `qwen4` family | — |

**QSA is exact-dense for context <= 2051 tokens.** The indexer keeps the top 512 complete 4-token blocks plus the incomplete tail block, so with 512 or fewer complete blocks every token is selected, and the result is identical to dense causal attention. Text decode can be proven on the existing head-256 paged attention before the indexer exists; the selection path is still needed for real chat, because thinking mode (the default) often runs past 2k tokens.

Only the GDN scan needs a new Metal kernel. The HC mix/combine, conv update and QSA selection run with candle ops first; fused kernels are optimizations.

## 5. Tokenizer and chat template
Rendered on this machine with transformers 5.27.1 over the official compat tokenizer.

- Special ids: `<|im_start|>` 248045, `<|im_end|>` 248046 (EOS, stop), `<|endoftext|>` 248044 (pad and the PLE reset token), `<think>` 248068, `</think>` 248069, `<|vision_start|>` 248053, `<|image_pad|>` 248056, `<|vision_end|>` 248054.
- The 7 rendered cases with their token ids are in `crabinfer-core/src/serving/testing/golden/qwen4/template_golden.txt`: `default_user`, `effort_off`, `enable_thinking_false`, `effort_low_with_system`, `multi_turn`, `multi_turn_off`, `image_off`. The official template is `golden/qwen4/chat_template.jinja`.
- Default render (reasoning high), user "Hello":
  `<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>` (23 ids). The system prefix matches the official README-tokenizer example exactly.
- `reasoning_effort="off"` and `enable_thinking=False` render the same: the system line reads `off.` and the generation prompt ends `<think></think>` (ids `..., 248068, 248069`).
- `<think>` has **no trailing newline**, unlike Qwen3's `<think>\n`.
- A user system message is a **second** system turn after the reasoning-effort turn; it is not merged into it.
- Multi-turn: earlier assistant turns render as `<think>{reasoning}</think>{content}<|im_end|>` (empty `<think></think>` when thinking is off).
- Image part: `<|vision_start|><|image_pad|><|vision_end|>` before the text. The processor expands `<|image_pad|>` to `grid_t * grid_h * grid_w / 4` pads.
- Raw prompt ids (no BOS): "The capital of France is" -> `[760, 6511, 314, 9338, 369]`; the lighthouse and hash-map prompts are in `golden/qwen4/prompts.json`.
- Known, bounded mismatch (official README-tokenizer): the reference Python encoder never turns user text into control tokens, while a flat string re-tokenized by HF tokenizers turns a literal `<think>` in user content into 248068. It does not affect the gate prompts.

**Thinking-settings conflict.** llama-server passes `enable_thinking=true` by default, and the Qwen4 template **raises** "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off" when both are set. crabinfer's `qwen4` family resolves the precedence itself and never errors: an explicit `reasoning_effort` wins; `enable_thinking=false` maps to off; the default is high; no combination produces an error.

## 6. Reference runs (llama.cpp on this M4 Max)
llama.cpp: `version: 1.1.1 (build 12977, commit 1579b0254)`, Homebrew, Metal (`BLAS,MTL`), 2026-12-23 about 20:57-21:01. The bartowski file was quantized with b12969. Files: the GGUF and mmproj of section 2, sha256 equal to the HF oids.

**Load.**
- `arch = qwen4exp` recognised; `blk.40` (MTP) reported unused and ignored.
- `per_layer_token_embd.weight (13428 MiB) lazy read enabled`, kept in a `CPU_Mapped` buffer with row prefetch. GPU buffers: 523 MiB + 20,638 MiB. This is the host-table design planned for crabinfer.
- Load time 1.4-2.0 s warm (page cache).

**Tokenizer agreement.** `llama-tokenize --ids` equals the HF `tokenizers` ids for all three gate prompts.

**Greedy raw completions** (`llama-simple -n 64`, no chat template). Texts: `golden/qwen4/simple_p{0,1,2}.txt`; prompts and ids: `golden/qwen4/prompts.json`.

| Ref | Prompt | Text (start) | Decode |
|---|---|---|---|
| p0 | "Write a short story about a lighthouse keeper." | " This question requires the student to create a narrative about a lighthouse keeper. The story should include elements of solitude, duty, ..." | 40.92 t/s (overlapped the sha256 job) |
| p1 | "Explain how a hash map works, step by step." | " A hash map is a data structure that stores key-value pairs and allows for efficient data retrieval. It works through the following steps: 1. **Hash Function**: ..." | 73.79 t/s |
| p2 | "The capital of France is" | " Paris. The capital of France is not London. Therefore, the capital of France is not London. This is a valid deductive argument. ..." | 60.75 t/s |

**Throughput** (`llama-bench -p 512 -n 128 -r 3`; reported size 34.74 GiB, 56.38 B params, 12 threads):

| Test | t/s |
|---|---|
| pp512 | 1363.62 ± 2.45 |
| tg128 | **78.18 ± 1.31** |
| tg128 @ d1024 | 76.17 ± 0.30 |
| tg128 @ d4096 (QSA selection active) | 72.97 ± 1.58 |

For comparison, Qwen3-30B-A3B tg128 was 133.5 t/s under quieter conditions (Phase 21). Qwen4 reads about 1.8x the bytes per token. Context scaling is almost flat, because only 10 layers hold KV and QSA caps attention at about 2k keys.

**Chat and images** (`llama-server --jinja --mmproj ... --temp 0`, OpenAI `/v1/chat/completions`; the request shape crabinfer will accept). Requests and responses: `golden/qwen4/*.req.json` and `*.json`.

| Request | Result | Decode |
|---|---|---|
| "What is the capital of France? Answer in one sentence.", `chat_template_kwargs.enable_thinking=false` (`chat_off`) | "The capital of France is Paris." (8 tokens, 35 prompt tokens) | 74.4 t/s |
| "What is 17*23? Show the result.", `reasoning_effort=high` (`chat_high`) | `reasoning_content` "... 17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391 ...", then "17 × 23 = **391**" (135 tokens) | 76.6 t/s |
| `image_url` data-URL PNG `docs/validation/assets/qwen4/shapes.png` (synthetic 512x384: blue background, red circle left, yellow rectangle right) + "Describe this image.", thinking off (`img_shapes`) | "... three distinct geometric shapes against a solid background ... uniform, vibrant blue ... **Red Circle**: On the left side ... **Yellow Square**: To the right of the red circle ..." (221 prompt tokens: 192 image tokens + text) | 75.9 t/s; image prefill 340 t/s |
| `image_url` `mathv-1327.jpg` (401x393) + "Describe this image." (`img_math`) | "... minimalist black-and-white line drawing ... **A square** ... **Four circles** ... tangent or intersecting at the corners of the square ..." (364 tokens) | 76.4 t/s |

These descriptions are the image targets (QWN4-07). A semantic match is expected (blue background, red circle on the left, yellow square or rectangle on the right), not a byte match.

**Per-layer reference.** `llama-eval-callback -p "The capital of France is" -n 1 -c 256` wrote a 6.4 MB dump (`~/.crabinfer/qwen4-ref/ref/evalcb.txt`). It has named nodes for every component:
- inputs: `ple_embd`, `model.input_embed`;
- per layer: `hc_norm`, `hc_gate`, `hc_mixed`, `hc_inject`, `hc_combine`, `l_last`;
- GDN: `linear_attn_qkvz`, `conv_output_silu`, `q_conv_predelta`, `beta_sigmoid`, `a_softplus`, `final_output`, `linear_attn_out`;
- attention: `Qcur_normed`, `Kcur`, `gate_sigmoid`, `attn_output`;
- indexer: `indexer_q`, `indexer_k_raw`, `indexer_pool_k_new`, `indexer_score`, `indexer_top_k`, `kq_mask_qsa`;
- MoE: `ffn_moe_*`, `shared_expert_gate_sigmoid`;
- output: `result_norm`, `result_output`.

Each node prints its first and last 3 values per row and a `sum`; for example `l_last-39` sum = 391.863434 and `result_output` sum = -271559.1875. `scripts/qwen4_evalcb_extract.py` turns the dump into `golden/qwen4/evalcb_summary.json` (1,376 named nodes, 1.03 MB), the per-layer reference for the real-model check.

## 7. MLX
Not run. The local `mlx-community/Qwen4-35B-A3B-8bit` copy needs mlx-vlm `main`; the scratch venv has mlx-lm 0.32.2 (no qwen4) and no mlx-vlm, and installing into it would disturb the Phase 21 gate tooling. It is also a different quantization, so it would not be exact on the weights. **llama.cpp on the identical GGUF is the reference of record** (orchestrator decision). MLX is added only if llama.cpp and crabinfer disagree, in a separate venv.

## 8. Decisions for the phase
Orchestrator decisions, recorded verbatim (no owner checkpoint is needed for a GO):
- Recommendation GO on the GGUF path, bartowski `Qwen4-35B-A3B-Q4_K_M.gguf` + `mmproj-Qwen4-35B-A3B-f16.gguf`.
- tok/s: no target in Phase 23; it is recorded only.
- Image size cap: default 4 MP (4,194,304 px), larger inputs are downscaled preserving aspect ratio; configurable with a server flag (implemented in 23-13).
- Reference of record: Homebrew llama.cpp (build 12977, `1579b0254`) with `qwen4exp`. No MLX second reference.

Also decided:
- Capability gates: prefix cache, `--spec auto`, int8 KV and swap preemption are forced off or refused for `qwen4exp`. Prefix cache and `--spec auto` are on by default in `crabinfer serve`, and both silently corrupt recurrent state; an explicit `--spec ngram|mtp|model` or `--kv int8` is an error. Rollback with state snapshots is deferred (QWN4-09).
- The CLI (`run`, `chat`) reaches Qwen4 through the in-process serving engine; the `engine.rs` public API is unchanged and gets no `qwen4exp` path.
- Performance budget (an **estimate**, not a measurement): about 3.17 GB read per decoded token (1.8x Qwen3-30B-A3B Q4_K_M; 546 GB/s gives a ceiling near 172 tok/s). With Phase 21 at 51% of llama.cpp on Qwen3, and about 30 GDN + 80 HC small-op chains per token, crabinfer is expected at roughly 25-40 tok/s before kernel fusion (MEDIUM/LOW confidence).

## 9. Artifacts
In the repo:
- `docs/validation/qwen4-35b-a3b-spike.md` (this record)
- `docs/validation/assets/qwen4/shapes.png` (synthetic 512x384 test image, ours)
- `scripts/qwen4-model.sh` (`MODE=verify` sizes + sha256 for the GGUF, mmproj and tokenizer.json; `MODE=fetch` public HF downloads)
- `scripts/qwen4_evalcb_extract.py` (llama-eval-callback dump -> JSON node summary; Python stdlib only)
- `crabinfer-core/src/serving/testing/golden/qwen4/`: `README.md`, `prompts.json`, `simple_p{0,1,2}.txt`, `chat_{off,high}.req.json`, `chat_{off,high}.json`, `img_shapes.req.json`, `img_shapes.json`, `img_math.json`, `template_golden.txt`, `chat_template.jinja`, `evalcb_summary.json`

Outside the repo, `~/.crabinfer/qwen4-ref/` (index with sha256 and bytes per file: `~/.crabinfer/qwen4-ref/MANIFEST.txt`):
- `llamacpp/`: llama.cpp @ `74e7f446` (PR #33626, MIT) `qwen4exp.cpp`, `gated_delta_net.metal`, `ggml-metal.metal`, `delta-net-base.cpp`, conversion `qwen4exp.py` and `qwen.py`, `llama-vocab.cpp`; `mtmd/` holds the vision side (`mtmd.cpp`, `mtmd-helper.cpp`, `mtmd-model.cpp`, `mtmd-image.cpp`, `mtmd-graph.cpp`, `models/qwen3vl.cpp` and headers). At this commit `clip.cpp`/`clip-impl.h` no longer exist; the clip code lives in `mtmd-model.cpp`, `mtmd-image.cpp` and `mtmd-graph.cpp`.
- `transformers/`: transformers 5.27.1 (Apache-2.0) `qwen4`, `qwen4_exp` (incl. `modular_qwen4_exp.py`), `qwen4_moe`, `glm5_next`, `qwen2_vl`, `qwen3_vl`, `qwen3_5`, `qwen3_5_moe`, `masking_utils.py`.
- `ref/`: all llama.cpp run outputs and logs, including `evalcb.txt` and `img_math.req.json`.
- `img/`: `shapes.png` and `mathv-1327.jpg`.
- `hf/`, `headers/`, `scripts/`: HF listings and READMEs, the GGUF header parses, and the spike scripts with their logs.

`mathv-1327.jpg` is a third-party image and is not committed. It is the Qwen demo image used in the official `Qwen/Qwen4-35B-A3B` README-tokenizer example: `https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.5/demo/CI_Demo/mathv-1327.jpg`.

Decision: GO (bartowski Qwen4-35B-A3B-Q4_K_M GGUF on Metal)
