# Qwen4-35B-A3B reference fixtures (Phase 23 spike)

Small reference outputs from llama.cpp on the gate model. They are read by
path from the real-model tests, the chat-template goldens and the image
check. The full dumps, logs and third-party sources stay outside the repo in
`~/.crabinfer/qwen4-ref/` (index with sha256: `~/.crabinfer/qwen4-ref/MANIFEST.txt`).
The spike record is `docs/validation/qwen4-35b-a3b-spike.md`.

## How they were produced

- Model: bartowski `Qwen4-35B-A3B-Q4_K_M.gguf` (37,308,182,816 B, sha256
  `e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7`) and
  `mmproj-Qwen4-35B-A3B-f16.gguf` (899,283,168 B, sha256
  `96366d806953a079b225b2357bda77c5bed90712d0147e2815f6747667c7bbad`).
  Check with `MODE=verify bash scripts/qwen4-model.sh`.
- Reference: Homebrew llama.cpp `version: 1.1.1 (build 12977, commit 1579b0254)`,
  Metal backend, all layers on the GPU.
- Machine: Apple M4 Max, 128 GB, macOS 27.2.
- Date: 2026-12-23, about 20:57-21:01 local.
- Load caveat: other agents were running. The 1-minute load average was
  5.1-5.7 during the timed runs. The texts and tensors are deterministic
  (greedy); any speeds quoted from these files are not quiet-machine numbers.

## Files

| File | What | Produced by |
|---|---|---|
| `prompts.json` | The 3 gate prompts: text, raw token ids (no BOS, `add_bos_token=false`), `n_tokens`, the reference file and `n_predict`. Order is the order of `ref_runs.sh` | `llama-tokenize -m $M -p "$p" --ids`; the ids equal HF `tokenizers` over `tokenizer-compat/tokenizer.json` |
| `simple_p0.txt` | "Write a short story about a lighthouse keeper." + 64 greedy tokens | `llama-simple -m $M -n 64 "$p"` (stdout; the prompt is echoed at the start) |
| `simple_p1.txt` | "Explain how a hash map works, step by step." + 64 greedy tokens | same |
| `simple_p2.txt` | "The capital of France is" + 64 greedy tokens | same |
| `long_prompt.txt` | A 2,704-token technical manual written for the long-context test (plan 23-07; numbered sections on different subjects so QSA block scores separate). Past the dense QSA bound (2,051 tokens): 676 complete blocks > 512 selected | written by hand for this test |
| `simple_long.txt` | `long_prompt.txt` + 32 greedy tokens. `prompts.json` entry `long` holds `n_tokens`, `ids_sha256` (sha256 of the ids joined with `,`), `text_sha256` (of the text without the trailing newline), and the first/last 8 ids | `MODE=regen ONLY=long bash scripts/qwen4-ref.sh` (`llama-simple -m $M -n 32 "$(cat long_prompt.txt)"`), 2026-12-23 23:02, 1-minute load average about 80 (timings in the log are not quiet-machine numbers) |
| `chat_off.req.json` / `chat_off.json` | OpenAI chat request with `chat_template_kwargs.enable_thinking=false` and the llama-server response ("The capital of France is Paris.", 8 tokens) | `llama-server -m $M --mmproj $MM --jinja --temp 0`, `POST /v1/chat/completions` |
| `chat_high.req.json` / `chat_high.json` | Same with `reasoning_effort=high`: `reasoning_content` plus the answer "17 × 23 = **391**" (135 tokens) | same |
| `img_shapes.req.json` / `img_shapes.json` | `image_url` data-URL PNG (`docs/validation/assets/qwen4/shapes.png`, 512x384, synthetic) + "Describe this image.", thinking off; response describes a blue background, a red circle on the left and a yellow square on the right | same |
| `img_math.json` | Response only, for `mathv-1327.jpg` + "Describe this image." (a square and four circles). The request embeds a third-party image, so it is kept in `~/.crabinfer/qwen4-ref/ref/img_math.req.json` and the image in `~/.crabinfer/qwen4-ref/img/` | same |
| `template_golden.txt` | The 7 chat-template cases rendered by transformers 5.27.1 over the official compat tokenizer, each with its token ids (`default_user`, `effort_off`, `enable_thinking_false`, `effort_low_with_system`, `multi_turn`, `multi_turn_off`, `image_off`), plus the special ids and the raw prompt ids | `render_hf.py` (in `~/.crabinfer/qwen4-ref/scripts/`), with the "PyTorch was not found" warning line removed |
| `chat_template.jinja` | Official `Qwen/Qwen4-35B-A3B` `tokenizer-compat/chat_template.jinja` (git blob `b197b4ac286fe3d94b5958305738eb4467f7fd0c`, 11,897 B). It has CRLF line endings, as upstream; the GGUF's `tokenizer.chat_template` is the same text with LF | copied from the HF repo |
| `evalcb_summary.json` | Per-node reference for the per-layer check: 1,376 named nodes, each with type, op, shape, `sum`, the printed edge rows (`rows[k] = [head3, tail3]`) and their `[i3, i2, i1]` index | `llama-eval-callback -m $M -p "The capital of France is" -n 1 -c 256` -> `python3 -I scripts/qwen4_evalcb_extract.py --in ref/evalcb.txt --out evalcb_summary.json` (run from `~/.crabinfer/qwen4-ref`, default `--names` regex) |

`$M` and `$MM` are the GGUF and mmproj in
`~/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/`.

## evalcb_summary.json notes

- The prompt is the 5 ids `[760, 6511, 314, 9338, 369]`. Most nodes have 5
  rows (one per token). The last layer and the output only compute the last
  token: `l_last-39` is `[2048, 4, 1, 1]` (sum 391.863434) and
  `result_output` is `[248320, 1, 1, 1]` (sum -271559.1875).
- Node names carry the layer as `-N` (0-based). Some names repeat within a
  layer (for example `hc_norm-N`, `hc_gate-N`, `hc_mixed-N` and
  `hc_inject-N` for the attention and the FFN mixes, and `Kcur-N` before
  and after RoPE on attention layers); `occurrence` is 0 for the first and
  1 for the second, in graph order. `hc_combine-N` is the combine after the
  attention/GDN block; the FFN combine is `l_last-N`. The final mixer's
  nodes are `hc_norm` and `hc_gate` without a layer suffix.
- The values are the dump's printed values (4 decimals), so compare them
  with a tolerance, not exactly.
- Non-finite values (the QSA mask `kq_mask_qsa-N`) are written as the
  strings `"-inf"`, `"inf"`, `"nan"`.
- Views and reshapes (`(reshaped)`, `(view)`, `(cont)` ...) are skipped.
- The default regex fits under 1.5 MB (1.03 MB); it was not narrowed. The
  full 6.4 MB dump is `~/.crabinfer/qwen4-ref/ref/evalcb.txt`.

## Tiny-fixture goldens (plan 23-03)

`fixture_dense.json` (prompt "The cat sat on a mat.<|endoftext|>Hi": the PLE
reset token is in the window of the last two tokens) and `fixture_qsa.json` are llama.cpp references for the
synthetic qwen4exp fixtures written by
`crabinfer-core/src/serving/testing/tiny_qwen4_gguf.rs` (`dense_f32`:
`indexer.top_k` 2048; `qsa_f32`: `indexer.top_k` 8, so the 48-token prompt
selects 2 of 12 blocks and `indexer_top_k-3` is `[2, 48]`). Regenerate with
`bash scripts/qwen4-fixture-golden.sh` after any writer change (the
`fixture_sha256` field changes with it).

- Fields: `fixture`, `fixture_sha256` (of the written model.gguf), `llama_build`,
  `prompt`, `prompt_ids` (`llama-tokenize --ids`; the fixture vocab is
  byte-level, so ids = UTF-8 bytes), `greedy_text` / `greedy_ids` (16 greedy
  tokens from `llama-simple -ngl 0 -n 16`, ids recovered from the raw stdout
  bytes), `n_nodes`, `nodes` (every named node of `llama-eval-callback -n 1
  -ngl 0 -c 256 -t 4 --seed 1`, same schema as `evalcb_summary.json`,
  extracted with `--names '.*'`). A refused fixture would carry
  `llama_refused` and no nodes instead.
- Printed values have 4 decimals: compare edges with a tolerance of about
  5e-5 and sums relative to their magnitude.
Regenerate or check every llama.cpp reference here with `scripts/qwen4-ref.sh` (`MODE=check` is the default; `MODE=regen [ONLY=simple|long|evalcb]` reloads the 37 GB model).
