# CrabInfer runtime validation (h100 profile)

- Date: 2026-12-20T11:30:49Z
- Commit: 7187e93 (v1.1-impl; built from a git archive on the box, so the script could not read it), candle fork f1bc1bba
- GPU: NVIDIA H100 NVL, 95830 MiB
- Driver: 570.133.07, CUDA: 12.8
- Models: graph=`Qwen/Qwen3-8B`, bf16=`Qwen/Qwen3-8B`, marlin=`JunHowie/Qwen3-8B-GPTQ-Int4`, embed=`nomic-ai/nomic-embed-text-v1.5`, spec=`XiaomiMiMo/MiMo-7B-RL@732bc55e9159c2f11dd049a700af0a3dbf916668`
- Raw logs: `/root/res/found06`

| Check | Result | Numbers |
|-------|--------|---------|
| graph | PASS | captured=7, graphs 109.7 tok/s vs eager 91.4 tok/s |
| bf16 | PASS | Serving dtype: BF16; 32 tokens; VRAM 85401 MiB |
| marlin | PASS | marlin layers=252; 16.13 tok/s; probe=Paris |
| embed | PASS | dim=768, similar=0.6567, dissimilar=0.4349, margin=0.2218 |

## graph

- cuda_graph / cuda_kernel_tests unit tests: **PASS** (graph.unit.log)
- gauges: crabinfer_cuda_graphs_enabled=1, crabinfer_cuda_graphs_captured=7, replays_total=44
- decode tok/s: graphs on = 109.7, --enforce-eager = 91.4

## bf16

- startup: `Serving dtype: BF16`
- completion: `32 0.292 178` (completion_tokens seconds text_chars)
- VRAM used: 0 MiB before -> 85401 MiB with model loaded

## marlin

- activation: `2026-12-20T11:30:33.993778Z  INFO crabinfer_core::serving::safetensors_loader: Activated Marlin fused kernel for 252 quantized layers` (count=252)
- 128-token completion: 128 tokens in 7.937s = 16.13 tok/s (includes prefill)
- v1.0 H100 naive baseline: 0.23 tok/s
- quality probe "The capital of France is" -> " Paris. The capital of the United States is Washington, D " (must contain Paris)

## embed

- dim=768, cos(similar)=0.6567, cos(dissimilar)=0.4349, margin=0.2218
- pass criteria: dim == 768 and margin >= 0.1

