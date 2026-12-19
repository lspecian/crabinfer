# CrabInfer runtime validation (local profile)

- Date: 2026-12-19T02:42:51Z
- Commit: 9504c7d
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB
- Driver: 580.178.04, CUDA: 13.0
- Models: graph=`/home/ubuntu/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf`, bf16=`HuggingFaceTB/SmolLM2-135M-Instruct`, marlin=`Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`, embed=`nomic-ai/nomic-embed-text-v1.5`
- Raw logs: `/tmp/claude-1000/s/342985240710/scratchpad/val5`

| Check | Result | Numbers |
|-------|--------|---------|
| graph | PASS | captured=6, graphs 186.6 tok/s vs eager 159.3 tok/s |
| bf16 | PASS | Serving dtype: BF16; 32 tokens; VRAM 4651 MiB |
| marlin | FAIL | marlin layers=0; n/a tok/s |
| embed | PASS | dim=768, similar=0.6576, dissimilar=0.4358, margin=0.2218 |

## graph

- cuda_graph / cuda_kernel_tests unit tests: **PASS** (graph.unit.log)
- gauges: crabinfer_cuda_graphs_enabled=1, crabinfer_cuda_graphs_captured=6, replays_total=47
- decode tok/s: graphs on = 186.6, --enforce-eager = 159.3

## bf16

- startup: `Serving dtype: BF16`
- completion: `32 0.166 72` (completion_tokens seconds text_chars)
- VRAM used: 18 MiB before -> 4651 MiB with model loaded

## marlin

- activation: `none` (count=0)
- 128-token completion: 0 tokens in 0s = n/a tok/s (includes prefill)

## embed

- dim=768, cos(similar)=0.6576, cos(dissimilar)=0.4358, margin=0.2218
- pass criteria: dim == 768 and margin >= 0.1


## Findings (pre-validation of 2026-12-19)

- graph PASS: 6/6 graphs captured, 47 replays for a 48-token chat; ~17% faster decode than eager (SmolLM2-360M Q8).
- bf16 PASS: `--dtype auto` resolves BF16 on sm_86, coherent output, 4.6 GB VRAM incl. KV.
- embed PASS after fixes in 9cdb937: the real nomic-embed-text-v1.5 checkpoint did not load (tensor names/post-norm architecture differed from the synthetic fixtures), RoPE sin sign was inverted, BF16 dtype mismatches silently fell back to hash vectors.
- marlin FAIL (real defects, not fixed here; see `.planning/phases/11-foundations-debt-harness/deferred-items.md`):
  1. The server never passes a kernel backend to the safetensors loader, so Marlin is never activated (layers=0).
  2. HF GPTQ v1 checkpoints store zero-1 (fixed in 9504c7d) and int32 packed tensors (U32 reinterpretation fixed in 9504c7d).
  3. With the backend wired, Marlin activates (168 layers) but forward fails (F16 vs F32 dtype boundary) and CUDA graph capture of quantized layers poisons the context.
  4. Qwen2.5-0.5B-Instruct generates wrong text even unquantized, so Qwen2 GPTQ quality cannot be judged on this build.
- ab_bench host-RAM leak check needs `AB_RAM_TOL_MIB=4096` on this shared dev machine (this report was produced with it).
