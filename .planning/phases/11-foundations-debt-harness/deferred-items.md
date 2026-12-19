# Deferred items (found during 11-03, pre-existing, not caused by this plan)

1. Default `--dtype auto` (BF16 on sm_86) breaks decoding on the RTX 3060:
   GGUF SmolLM2: "Forward pass failed: unexpected dtype, expected: F32, got: BF16" (same with F16);
   safetensors SmolLM2-135M: "dtype mismatch in matmul, lhs: F32, rhs: BF16". Requests return empty text after 1 token.
   `--dtype f32` generates text. Implication: 11-02 ab_bench tok/s numbers on default dtype measured failing requests.
2. CUDA graph capture fails on the 3060 even with `--dtype f32` (dense, GGUF and safetensors):
   `begin_capture: CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED "operation not permitted when stream is capturing"`
   for every batch size, so crabinfer_cuda_graphs_captured stays 0 for dense models here.

## From 11-06 (3060 pre-validation)
- RESOLVED (2097951): root cause was the CUDA fused_rope kernel using interleaved pairs for NeoX (HF) checkpoints; per-architecture RopeStyle added. Was: Qwen2 safetensors path is wrong even unquantized: Qwen/Qwen2.5-0.5B-Instruct "The capital of France is" -> " 10000000000". Suspect qkv-bias / rope / tied-lm_head in the llama-style loader. Blocks any Qwen2 GPTQ quality check.
- RESOLVED (9af1145): server wires the CUDA backend, Marlin output cast to the input dtype, quantized safetensors models run eager; also fixed double qkv bias for GPTQ/AWQ Qwen2. Was: Server never activates Marlin: crabinfer-server/src/lib.rs calls load_model_from_safetensors (backend=None). Wiring load_model_from_safetensors_with_backend makes activation succeed (168 layers) after I32->U32 fix (9504c7d), but forward then fails (F16 marlin output vs F32 activations; CUDA graph capture of quantized layers poisons context with CUDA_ERROR_INVALID_VALUE). Needs: marlin dtype boundary + graph_capture()=Unsupported for GPTQ/AWQ. Reverted to avoid unvalidated behavior change.
- RESOLVED (9af1145): graph_capture() = Unsupported for GPTQ/AWQ safetensors models (naive dequant copies to host every forward). Was: GPTQ + graph capture (naive dequant path): capture fails with INVALID_VALUE and the next forward errors -> 500. graph_capture() should be Unsupported for quantized safetensors models.
- TheBloke TinyLlama GPTQ has desc_act=true (rejected by design).
- New (found while fixing the above, not addressed): AWQ uses the GPTQ unpack/Marlin reformat but AutoAWQ packs qweight as [in, out/8] with the [0,2,4,6,1,3,5,7] nibble order, so AWQ checkpoints are likely loaded wrong. Needs a real AWQ checkpoint test.
- New (not addressed): Marlin under CUDA graph capture is not validated; the naive GPTQ path does a device->host unpack every forward (also why it is slow). Moving unpack to load time (or a device kernel) would make GPTQ capture-safe.
- RESOLVED (8557b85), found during the fix: unquantized Qwen2 on CUDA could not graph-capture batch >= 2 (q/k/v bias broadcast_add uploads layout from host; 72 H2D copies) and the failed capture made the first request 500. Now a graph-safe backend bias_add; 6/6 graphs captured.
