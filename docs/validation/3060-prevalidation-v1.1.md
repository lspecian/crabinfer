# CrabInfer runtime validation (local profile)

- Date: 2026-12-19T03:50:18Z
- Commit: 8557b85
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB
- Driver: 580.178.04, CUDA: 13.0
- Models: graph=`/home/ubuntu/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf`, bf16=`HuggingFaceTB/SmolLM2-135M-Instruct`, marlin=`Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`, embed=`nomic-ai/nomic-embed-text-v1.5`
- Raw logs: `/tmp/claude-1000/s/342985240710/scratchpad/val7`

| Check | Result | Numbers |
|-------|--------|---------|
| graph | PASS | captured=6, graphs 195.6 tok/s vs eager 165.5 tok/s |
| bf16 | PASS | Serving dtype: BF16; 32 tokens; VRAM 4651 MiB |
| marlin | PASS | marlin layers=168; 51.95 tok/s; probe=Paris |
| embed | PASS | dim=768, similar=0.6576, dissimilar=0.4358, margin=0.2218 |

## graph

- cuda_graph / cuda_kernel_tests unit tests: **PASS** (graph.unit.log)
- gauges: crabinfer_cuda_graphs_enabled=1, crabinfer_cuda_graphs_captured=6, replays_total=47
- decode tok/s: graphs on = 195.6, --enforce-eager = 165.5

## bf16

- startup: `Serving dtype: BF16`
- completion: `32 0.131 158` (completion_tokens seconds text_chars)
- VRAM used: 18 MiB before -> 4651 MiB with model loaded

## marlin

- activation: `2026-12-19T03:50:10.934322Z  INFO crabinfer_core::serving::safetensors_loader: Activated Marlin fused kernel for 168 quantized layers` (count=168)
- 128-token completion: 128 tokens in 2.464s = 51.95 tok/s (includes prefill)
- quality probe "The capital of France is" -> " Paris. It is the largest city in Europe and the second " (must contain Paris)

## embed

- dim=768, cos(similar)=0.6576, cos(dissimilar)=0.4358, margin=0.2218
- pass criteria: dim == 768 and margin >= 0.1


## Findings (pre-validation rerun of 2026-12-19, commit 8557b85)

- All four checks PASS on the RTX 3060 Laptop (6 GB).
- marlin PASS: the server now hands the CUDA kernel backend to the safetensors loader, and 168 GPTQ layers are reformatted for Marlin. The greedy probe "The capital of France is" gives " Paris. It is the largest city in Europe and the second". The 128-token completion runs at ~52 tok/s, prefill included. Quantized safetensors models run eager by design (`CUDA graphs: disabled (runs eager): GPTQ/AWQ layers are not capture-safe`).
- The marlin check now also requires the "Paris" quality probe, so a FAIL means either layers=0 or incoherent output.
- Defects fixed since the first pre-validation (see `.planning/phases/11-foundations-debt-harness/deferred-items.md`):
  1. 2097951: the CUDA `fused_rope` kernel rotated interleaved (GPT-J) pairs for every model, but HF checkpoints need NeoX rotate-half. This was the root cause of Qwen2.5 generating " 10000000000". A per-architecture `RopeStyle` (Neox | Interleaved) now covers HF loaders, DeepSeek MLA and GGUF (llama.cpp table).
  2. 9af1145: backend wiring in the server, plus a Marlin F16 -> activation-dtype cast at the GptqLinear boundary. GPTQ/AWQ Qwen2 applied the q/k/v bias twice, which garbled output on every backend. GPTQ/AWQ safetensors models now report `GraphCapture::Unsupported`.
  3. 8557b85: dense Qwen2 q/k/v bias used candle `broadcast_add`, which cannot be captured (72 host-to-device copies). Capture for batch >= 2 failed and the first request returned 500. A graph-safe backend `bias_add` now gives 6/6 graphs.
- The previous run's numbers (commit 9504c7d: marlin FAIL, layers=0) are superseded by this report.
- ab_bench host-RAM leak check needs `AB_RAM_TOL_MIB=4096` on this shared dev machine (this report was produced with it).
