//! Paged-attention-native model implementations.
//!
//! These models load GGUF weights and use the serving system's paged KV cache
//! instead of managing their own. They accept flat batched inputs `[total_tokens]`
//! and dispatch to Metal paged attention kernels for decode.
//!
//! Key differences from candle-transformers models:
//! - No internal KV cache — the paged cache is external
//! - Forward takes `&self` (immutable) since all mutable state is in the cache
//! - Flat batched inputs: all sequences' tokens concatenated
//! - Positions passed as a tensor, not a scalar offset

pub mod attention;
pub mod bert;
pub mod deepseek;
pub mod llama;
pub mod mistral;
pub mod moe;
pub mod mtp;
pub(crate) mod moe_fused;
pub(crate) mod moe_indexed_gguf;
pub(crate) mod moe_w4a16;
pub mod phi3;
pub mod qwen_moe;
/// Qwen4-35B-A3B (`qwen4exp`): GGUF loader + host PLE table (23-03), layer
/// math, per-sequence state pool, QSA dense part and the ModelRunner (23-04).
pub mod qwen4;
pub mod qwen4_layers;
pub mod qwen4_ple_table;
pub mod qwen4_qsa;
pub mod qwen4_state;
#[cfg(test)]
mod qwen4_tests;
/// Qwen4 vision: preprocessing (4 MP cap) and the Qwen3-VL ViT + merger from
/// the mmproj GGUF (23-11).
pub mod qwen4_vision;
#[cfg(test)]
pub(crate) mod qwen4_mm_tests;
pub mod vision;

use candle_core::quantized::gguf_file;
use candle_core::{Device, Result, Tensor};
use candle_nn::Module;

use crate::serving::kernels::KernelBackend;
use crate::serving::quantization::{MaybeQuantizedLinear, QuantizationMethod};

// ─── Forward context ──────────────────────────────────────────────────────

/// Context for a batched forward pass with paged KV cache.
///
/// Carries all the paged attention state needed by the model layers.
/// Built by the engine loop from scheduler output.
pub struct ForwardContext<'a> {
    /// Per-token position in each sequence's context. `[total_tokens]` u32.
    pub positions: &'a Tensor,
    /// Block table mapping logical blocks to physical blocks. `[num_seqs, max_blocks_per_seq]` i32.
    pub block_table: &'a Tensor,
    /// Slot mapping for writing new K/V tokens to cache. `[total_tokens]` i32.
    pub slot_mapping: &'a Tensor,
    /// Total context length per sequence (including cached tokens). `[num_seqs]` i32.
    pub context_lens: &'a Tensor,
    /// CSR offsets: `query_start_loc[i]` = start of seq i's tokens in the flat tensor.
    /// Length = num_seqs + 1 (last element = total_tokens).
    pub query_start_loc: &'a [usize],
    /// Sequence lengths (same values as context_lens, as usize for convenience).
    pub seq_lens: &'a [usize],
    /// Per-layer KV caches: `(key_cache, value_cache)`.
    pub kv_caches: &'a [(Tensor, Tensor)],
    /// Maximum context length across all sequences (for kernel dispatch sizing).
    pub max_context_len: usize,
    /// Whether all sequences are in decode mode (exactly 1 new token each).
    /// When true, the paged attention kernel is used directly.
    /// When false, standard SDPA is used for prefill sequences.
    pub is_all_decode: bool,
    /// Kernel backend for dispatching paged attention operations.
    pub backend: &'a dyn KernelBackend,
    /// Some when the KV cache is quantized (`--kv int8`): the mode and the
    /// per-layer `(k_scale, v_scale)` planes. Models never read it;
    /// `PagedAttentionLayer` does. Always None for draft-model forwards
    /// (the draft KV stays in the float serving dtype).
    pub kv_quant: Option<crate::serving::quantization::KvQuantView<'a>>,
    /// The engine sequence of each segment, in `query_start_loc` order (one
    /// per row in all-decode batches). Hybrid recurrent models key their
    /// per-sequence state by it. `None` for forwards not tied to engine
    /// sequences (unit tests, draft-model forwards, kv_smooth calibration).
    pub seq_ids: Option<&'a [crate::serving::sequence::SeqId]>,
    /// Host copy of the flat `input_ids` (len = total tokens, same order),
    /// so models can hash tokens without a device readback. `None` where
    /// not available.
    pub token_ids: Option<&'a [u32]>,
}

impl<'a> ForwardContext<'a> {
    /// Same context with `kv_quant` replaced (the engine sets it for the
    /// target model; `BatchInput::forward_context` builds float contexts).
    pub fn with_kv_quant(mut self, kv_quant: Option<crate::serving::quantization::KvQuantView<'a>>) -> Self {
        self.kv_quant = kv_quant;
        self
    }
}

// ─── Multimodal input (23-12) ─────────────────────────────────────────────

/// One image of a request, preprocessed by the server (23-13 calls
/// `qwen4_vision::preprocess` / `patchify_rgb8`), and where its expanded
/// `<|image_pad|>` run sits in the prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageInput {
    /// `[grid_thw[1] * grid_thw[2], PATCH_DIM]` row-major f32 patches.
    pub patches: Vec<f32>,
    /// Patch grid `[t, gh, gw]` before the 2x2 spatial merge.
    pub grid_thw: [usize; 3],
    /// Prompt index of the first expanded `<|image_pad|>`.
    pub token_offset: usize,
    /// Expanded `<|image_pad|>` tokens (`t * gh * gw / 4`).
    pub n_tokens: usize,
}

impl ImageInput {
    /// Prompt token range of the image's pads.
    pub fn span(&self) -> std::ops::Range<usize> {
        self.token_offset..self.token_offset + self.n_tokens
    }
}

/// The images of one request (`Sequence::multimodal`). Kept per request,
/// not per KV block: a recompute restart at position 0 re-attaches the same
/// `Arc` ([`ModelRunner::attach_multimodal`]); the model may cache its
/// encoder output here so the restart does not re-run the vision tower.
pub struct MultimodalInput {
    /// In prompt order, non-overlapping.
    pub images: Vec<ImageInput>,
    /// Model-owned encoder output, keyed by the encoding model's identity.
    encoded: std::sync::Mutex<Option<(usize, std::sync::Arc<dyn std::any::Any + Send + Sync>)>>,
}

impl std::fmt::Debug for MultimodalInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let spans: Vec<_> = self.images.iter().map(|i| (i.span(), i.grid_thw)).collect();
        f.debug_struct("MultimodalInput").field("images", &spans).finish()
    }
}

impl MultimodalInput {
    pub fn new(images: Vec<ImageInput>) -> Self {
        Self { images, encoded: std::sync::Mutex::new(None) }
    }

    /// Spans non-empty, in prompt order, non-overlapping and inside a
    /// prompt of `prompt_len` tokens.
    pub fn check_spans(&self, prompt_len: usize) -> std::result::Result<(), String> {
        if self.images.is_empty() {
            return Err("multimodal input without images".into());
        }
        let mut end = 0;
        for (k, im) in self.images.iter().enumerate() {
            let sp = im.span();
            if im.n_tokens == 0 {
                return Err(format!("image {k}: no image tokens"));
            }
            if sp.start < end {
                return Err(format!("image {k}: tokens {sp:?} overlap or precede the previous image (ends at {end})"));
            }
            if sp.end > prompt_len {
                return Err(format!("image {k}: tokens {sp:?} are outside the {prompt_len}-token prompt"));
            }
            end = sp.end;
        }
        Ok(())
    }

    /// The cached encoder output of model `owner`, computing it with `f` on
    /// a miss (or when another model encoded it).
    pub fn cached<T: std::any::Any + Send + Sync>(
        &self,
        owner: usize,
        f: impl FnOnce() -> Result<T>,
    ) -> Result<std::sync::Arc<T>> {
        let mut g = self.encoded.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((o, v)) = g.as_ref() {
            if *o == owner {
                if let Ok(t) = std::sync::Arc::clone(v).downcast::<T>() {
                    return Ok(t);
                }
            }
        }
        let t = std::sync::Arc::new(f()?);
        *g = Some((owner, t.clone() as std::sync::Arc<dyn std::any::Any + Send + Sync>));
        Ok(t)
    }

    /// Whether an encoder output is cached (tests).
    pub fn is_encoded(&self) -> bool {
        self.encoded.lock().unwrap_or_else(|p| p.into_inner()).is_some()
    }
}

// ─── Model config ─────────────────────────────────────────────────────────

/// Model configuration extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub num_layers: usize,
    pub head_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub max_seq_len: usize,
}

// ─── Model runner trait ───────────────────────────────────────────────────

/// Trait for paged-attention-native model implementations.
///
/// Models implementing this trait:
/// - Load weights from GGUF via `from_gguf()`
/// - Accept flat batched inputs with paged attention context
/// - Return logits for all input tokens
///
/// The trait requires `Send + Sync` because the engine loop may hold
/// the model across await points.
/// Whether a model's decode forward can be captured into a CUDA graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphCapture {
    /// Forward is fully device-side and capture-safe.
    Supported,
    /// Forward needs host sync (or similar); the engine must run eager.
    Unsupported(&'static str),
}

/// Capture verdict for dense-architecture models whose projections may be
/// GPTQ/AWQ packed INT4.
///
/// The naive dequant path unpacks weights on the host every forward (device ->
/// host copy, illegal while capturing), and capturing the Marlin path left the
/// context in `CUDA_ERROR_INVALID_VALUE` on the 3060, so quantized safetensors
/// models run eager.
pub(crate) fn graph_capture_for_linear(first_proj: Option<&MaybeQuantizedLinear>) -> GraphCapture {
    if first_proj.is_some_and(|p| p.is_packed_int4()) {
        GraphCapture::Unsupported(
            "GPTQ/AWQ layers are not capture-safe (host-side dequant; Marlin capture unvalidated)",
        )
    } else {
        GraphCapture::Supported
    }
}

pub trait ModelRunner: Send + Sync {
    /// Declares whether CUDA graph capture is safe for this model.
    /// Default: [`GraphCapture::Supported`].
    fn graph_capture(&self) -> GraphCapture {
        GraphCapture::Supported
    }

    /// Whether the model keeps per-sequence recurrent state outside the paged
    /// KV cache. Prefix cache, speculative decoding, quantized KV and swap
    /// preemption are unsafe for it (QWN4-05). Default: false.
    fn is_hybrid_recurrent(&self) -> bool {
        false
    }

    /// The sequence finished, was aborted or was preempted for recompute:
    /// drop any state kept for it. Must be idempotent. Default: no-op.
    fn release_sequence(&self, _seq_id: crate::serving::sequence::SeqId) {}

    /// Load the vision tower (an mmproj GGUF) so the model accepts images.
    /// Default: error (the model has no vision path).
    fn load_vision_tower(&mut self, _mmproj: &std::path::Path) -> Result<()> {
        Err(candle_core::Error::Msg("model does not accept images (no vision tower for this architecture)".into()))
    }

    /// Attach a request's images to sequence `seq_id` before its first
    /// chunk at position 0 runs (the engine calls it on admission and on
    /// every recompute restart). The model encodes the images and uses the
    /// embeddings at the expanded `<|image_pad|>` positions. Default: error
    /// "model does not accept images".
    fn attach_multimodal(
        &self,
        _seq_id: crate::serving::sequence::SeqId,
        _input: std::sync::Arc<MultimodalInput>,
    ) -> Result<()> {
        Err(candle_core::Error::Msg("model does not accept images".into()))
    }

    /// Batched forward pass with paged KV cache.
    ///
    /// # Arguments
    /// - `input_ids`: `[total_tokens]` u32 — token IDs for all sequences concatenated
    /// - `ctx`: forward context with paged attention state
    ///
    /// # Returns
    /// Logits tensor `[total_tokens, vocab_size]`
    fn forward(&self, input_ids: &Tensor, ctx: &ForwardContext) -> Result<Tensor>;

    /// Compute embeddings for the given input tokens.
    ///
    /// Default implementation returns an error — only embedding-capable models
    /// override this. The returned tensor should be `[num_tokens, hidden_size]`.
    fn embed(&self, _input_ids: &Tensor) -> Result<Tensor> {
        Err(candle_core::Error::Msg(
            "Model does not support embeddings".to_string(),
        ))
    }

    /// Return the token embedding table, if available.
    ///
    /// Used by `EngineHandle::embed()` to produce mean-pooled embeddings
    /// from the model's learned token vectors. Shape: `[vocab_size, hidden_size]`.
    fn embedding_table(&self) -> Option<&Tensor> {
        None
    }

    /// Create a clone of this model, sharing weight tensors via Arc.
    ///
    /// Candle tensors use `Arc<Storage>` internally, so cloning a tensor is
    /// cheap (just an Arc bump). Each cloned model can be given to a separate
    /// `EngineHandle` worker — they share weights but have independent KV caches.
    fn clone_model(&self) -> Box<dyn ModelRunner>;

    fn num_layers(&self) -> usize;
    fn num_kv_heads(&self) -> usize;
    fn head_size(&self) -> usize;
    fn num_heads(&self) -> usize;
    fn config(&self) -> &ModelConfig;

    /// MoE statistics accumulated since the last call (one D2H per step).
    /// Default: `None` (dense models).
    fn take_moe_step_stats(&self) -> Option<moe::MoeStepStats> {
        None
    }

    /// Executor kind of each MoE layer, in layer order. Default: empty.
    fn moe_executor_kinds(&self) -> Vec<moe::ExecutorKind> {
        Vec::new()
    }

    /// The expert-offload store of an offloaded MoE model (Phase 14). Clones
    /// share the same `Arc`. Default: `None`.
    fn expert_store(&self) -> Option<std::sync::Arc<crate::serving::expert_offload::ExpertStore>> {
        None
    }

    /// Forward that also returns the residual stream BEFORE the final norm
    /// (`[T, H]`), which MTP heads consume. Logits are identical to
    /// [`ModelRunner::forward`]. Default: no hidden state.
    fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        ctx: &ForwardContext,
    ) -> Result<(Tensor, Option<Tensor>)> {
        Ok((self.forward(input_ids, ctx)?, None))
    }

    /// Forward that computes logits only for `logits_rows` (ascending indices
    /// into the flat `[total_tokens]` batch). Returns `[logits_rows.len(), V]`,
    /// row-for-row identical to selecting those rows from
    /// [`ModelRunner::forward`].
    ///
    /// Prefill samples one row per sequence, so restricting the final norm +
    /// lm_head to the sampled rows avoids a `[total_tokens, V]` F32 logits
    /// tensor. The default runs the full forward and selects (correct, no
    /// saving); models override it to select before the final norm.
    fn forward_rows(&self, input_ids: &Tensor, ctx: &ForwardContext, logits_rows: &[usize]) -> Result<Tensor> {
        select_rows(&self.forward(input_ids, ctx)?, logits_rows)
    }

    /// [`ModelRunner::forward_with_hidden`] with logits only for
    /// `logits_rows`; the hidden state stays `[total_tokens, H]` (MTP needs
    /// every row).
    fn forward_with_hidden_rows(
        &self,
        input_ids: &Tensor,
        ctx: &ForwardContext,
        logits_rows: &[usize],
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (logits, hidden) = self.forward_with_hidden(input_ids, ctx)?;
        Ok((select_rows(&logits, logits_rows)?, hidden))
    }

    /// Number of multi-token-prediction (nextn) layers the model carries.
    fn num_mtp_layers(&self) -> usize {
        0
    }

    /// Number of KV cache layers the engine must allocate (target layers plus
    /// any MTP layers, which write KV at `num_layers() + mtp_idx`).
    fn num_kv_layers(&self) -> usize {
        self.num_layers()
    }

    /// Whether this runner can serve a quantized KV cache (`--kv int8|k8v4`).
    ///
    /// Return false if this runner does not read K/V through PagedAttentionLayer
    /// (e.g. DeepSeek MLA). Every new ModelRunner must decide this explicitly.
    fn supports_quantized_kv(&self) -> bool {
        true
    }

    /// The additive `k_proj` bias of KV layer `kv_layer`, `[num_kv_heads *
    /// head_size]` in output-channel order, when K is exactly `x W_k^T + b`
    /// before RoPE (no QK norm or other per-channel rescale in between).
    ///
    /// Used only to derive the static K smoothing factors of a quantized KV
    /// cache (`serving::kv_smooth`, 13-06b). Default: `None` (no smoothing).
    fn k_proj_bias(&self, _kv_layer: usize) -> Option<Tensor> {
        None
    }

    /// One MTP layer step.
    ///
    /// - `hidden`: `[R, H]` previous-stage hidden (the target's pre-norm hidden
    ///   for `mtp_idx == 0`, the previous MTP output when chaining).
    /// - `next_ids`: `[R]` the token that FOLLOWS each row's position.
    /// - `ctx`: the rows' positions/slots (same as the target's for those positions).
    ///
    /// Writes KV at cache layer `num_layers() + mtp_idx` and computes lm_head only
    /// for `logits_rows` (indices into R). Returns
    /// `(logits [len(logits_rows), V], out_hidden [R, H])`.
    fn mtp_forward(
        &self,
        _hidden: &Tensor,
        _next_ids: &Tensor,
        _ctx: &ForwardContext,
        _mtp_idx: usize,
        _logits_rows: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        Err(candle_core::Error::Msg("model has no MTP layers".into()))
    }
}

/// Rows `rows` (ascending) of `x` along dim 0. Returns `x` itself when `rows`
/// is every row (pure decode: no copy), else a fresh tensor (index_select).
///
/// Never a `narrow` view: the CUDA fused RMSNorm / norm+linear kernels take
/// the raw storage and ignore the layout start offset, so a view of the last
/// row would be normalized as row 0.
pub fn select_rows(x: &Tensor, rows: &[usize]) -> Result<Tensor> {
    let all = rows.len() == x.dim(0)? && rows.iter().enumerate().all(|(i, &r)| i == r);
    if all {
        return Ok(x.clone());
    }
    let idx: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
    x.index_select(&Tensor::new(idx.as_slice(), x.device())?, 0)
}

/// The last row of each `query_start_loc` segment: the rows a plain engine
/// step samples (one per scheduled sequence).
pub fn last_token_rows(query_start_loc: &[usize]) -> Vec<usize> {
    query_start_loc.windows(2).map(|w| w[1].max(w[0] + 1) - 1).collect()
}

/// `select_rows(x, rows)` when `rows` is set, else `x`.
pub(crate) fn maybe_select_rows(x: Tensor, rows: Option<&[usize]>) -> Result<Tensor> {
    match rows {
        Some(r) => select_rows(&x, r),
        None => Ok(x),
    }
}

#[cfg(test)]
mod logits_rows_tests;

// ─── Architecture registry ───────────────────────────────────────────────

/// Factory function type for loading a model from a GGUF file.
///
/// Takes the parsed GGUF content, the open file handle, the target device,
/// and quantization method. Returns a boxed ModelRunner.
pub type ModelFactory = fn(
    gguf_file::Content,
    &mut std::fs::File,
    &Device,
    QuantizationMethod,
) -> Result<Box<dyn ModelRunner>>;

/// Registry entry for a model architecture.
struct ArchitectureEntry {
    /// GGUF `general.architecture` value(s) this loader handles.
    names: &'static [&'static str],
    /// Factory function to load the model.
    factory: ModelFactory,
}

/// Global architecture registry.
///
/// Add new architectures by appending to this array.
static ARCHITECTURE_REGISTRY: &[ArchitectureEntry] = &[
    ArchitectureEntry { names: &["llama"], factory: llama_factory },
    ArchitectureEntry { names: &["qwen3moe"], factory: qwen3moe_gguf_factory },
    ArchitectureEntry { names: &["qwen4exp"], factory: qwen4_gguf_factory },
];

/// Factory wrapper for Qwen4-35B-A3B GGUF (`general.architecture = qwen4exp`).
/// The tensor-type allowlist is checked again here: IQ quants (unreadable
/// by candle) already fail in `Content::read`, which callers should do
/// through [`qwen4::read_qwen4_gguf`] for the bartowski refusal message.
fn qwen4_gguf_factory(
    ct: gguf_file::Content,
    file: &mut std::fs::File,
    device: &Device,
    quantization: QuantizationMethod,
) -> Result<Box<dyn ModelRunner>> {
    qwen4::check_tensor_types(&ct)?;
    Ok(Box::new(qwen4::Qwen4Model::from_gguf(ct, file, device, quantization)?))
}

/// Factory wrapper for LlamaModel.
fn llama_factory(
    ct: gguf_file::Content,
    file: &mut std::fs::File,
    device: &Device,
    quantization: QuantizationMethod,
) -> Result<Box<dyn ModelRunner>> {
    let model = llama::LlamaModel::from_gguf(ct, file, device, quantization)?;
    Ok(Box::new(model))
}

/// Factory wrapper for Qwen3-MoE GGUF (`general.architecture = qwen3moe`).
fn qwen3moe_gguf_factory(
    ct: gguf_file::Content,
    file: &mut std::fs::File,
    device: &Device,
    quantization: QuantizationMethod,
) -> Result<Box<dyn ModelRunner>> {
    let model = qwen_moe::SafetensorsQwenMoeModel::from_gguf(ct, file, device, quantization)?;
    Ok(Box::new(model))
}

/// Look up a model factory by GGUF architecture name.
///
/// Returns the factory function if a matching architecture is registered,
/// or `None` if the architecture is not supported.
pub fn find_architecture(arch: &str) -> Option<ModelFactory> {
    let arch_lower = arch.to_lowercase();
    ARCHITECTURE_REGISTRY
        .iter()
        .find(|entry| entry.names.iter().any(|n| *n == arch_lower))
        .map(|entry| entry.factory)
}

/// Load a model from a GGUF file using the architecture registry.
///
/// Reads `general.architecture` from GGUF metadata, looks up the appropriate
/// loader, and returns a boxed `ModelRunner`.
pub fn load_model_from_gguf(
    ct: gguf_file::Content,
    file: &mut std::fs::File,
    device: &Device,
    quantization: QuantizationMethod,
) -> Result<Box<dyn ModelRunner>> {
    let arch = ct
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "llama".to_string());

    let factory = find_architecture(&arch).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "Unsupported model architecture: '{}'. Supported: {}",
            arch,
            supported_architectures().join(", ")
        ))
    })?;

    factory(ct, file, device, quantization)
}

/// List all supported architecture names.
pub fn supported_architectures() -> Vec<&'static str> {
    ARCHITECTURE_REGISTRY
        .iter()
        .flat_map(|entry| entry.names.iter().copied())
        .collect()
}

// ─── Shared building blocks ───────────────────────────────────────────────

/// Look up token embeddings and cast them to the model's activation dtype.
///
/// Embedding tables are kept in FP32 (DTYPE-04) while projection weights
/// follow the serving dtype (BF16/F16 on CUDA). The residual stream has to
/// run in the projections' dtype, so this is the one place the hidden state
/// changes dtype on the way in; the FP32 lm_head casts back on the way out
/// (see `MaybeQuantizedLinear::forward`).
pub(crate) fn embed_tokens(
    table: &Tensor,
    input_ids: &Tensor,
    act_dtype: Option<candle_core::DType>,
    backend: &dyn KernelBackend,
) -> Result<Tensor> {
    // Host-resident table (`--embeddings-on-host`, 15-07): copy the ids to the
    // host, gather there, upload `[n_tokens, H]`; the act-dtype cast runs on
    // the device after the upload.
    let h = if table.device().is_cpu() && !input_ids.device().is_cpu() {
        let ids = input_ids.to_device(&candle_core::Device::Cpu)?;
        table.index_select(&ids, 0)?.to_device(input_ids.device())?
    } else {
        backend.embedding(table, input_ids)?
    };
    match act_dtype {
        Some(dt) if dt != h.dtype() => h.to_dtype(dt),
        _ => Ok(h),
    }
}

/// RMS Layer Normalization.
///
/// Dequantizes the GGUF weight at construction time and applies
/// `candle_nn::ops::rms_norm` during forward.
#[derive(Clone)]
pub struct RmsNorm {
    pub(crate) weight: Tensor,
    pub(crate) eps: f32,
}

impl RmsNorm {
    /// Load from a GGUF quantized tensor.
    pub fn from_qtensor(qtensor: candle_core::quantized::QTensor, eps: f64) -> Result<Self> {
        let weight = qtensor.dequantize(&qtensor.device())?;
        Ok(Self {
            weight,
            eps: eps as f32,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.weight.dtype() != x.dtype() {
            // Norm weights are kept in FP32 (DTYPE-04); candle's rms_norm
            // wants matching dtypes.
            return candle_nn::ops::rms_norm(x, &self.weight.to_dtype(x.dtype())?, self.eps);
        }
        candle_nn::ops::rms_norm(x, &self.weight, self.eps)
    }

    /// Forward pass using fused RMSNorm kernel when available.
    ///
    /// On CUDA, this computes the entire normalization in a single kernel pass.
    pub fn forward_fused(&self, x: &Tensor, backend: &dyn KernelBackend) -> Result<Tensor> {
        backend.fused_rmsnorm(x, &self.weight, self.eps)
    }

    /// Fused RMSNorm + linear projection.
    ///
    /// On CUDA, this runs in a single kernel. On CPU/Metal, falls back to
    /// sequential norm + matmul via the default trait implementation.
    pub fn forward_linear_fused(
        &self,
        x: &Tensor,
        linear: &MaybeQuantizedLinear,
        backend: &dyn KernelBackend,
    ) -> Result<Tensor> {
        // Only use fused path for dense (non-quantized) linear layers
        // because the fused kernel expects a dense weight matrix.
        match linear.weight_tensor() {
            // The fused kernel needs the weight in the activation dtype; a
            // mismatched (e.g. FP32 lm_head behind BF16 layers) weight would be
            // re-cast on every call, so take the unfused path instead.
            Some(weight) if weight.dtype() == x.dtype() => {
                backend.fused_layernorm_linear(x, &self.weight, self.eps, weight)
            }
            _ => {
                // Quantized/GGUF or dtype-mismatched linear: unfused path
                let normed = backend.fused_rmsnorm(x, &self.weight, self.eps)?;
                linear.forward(&normed)
            }
        }
    }

    /// Fused residual add + RMSNorm.
    ///
    /// Computes `x_out = x + residual`, then normalizes in one kernel pass on CUDA.
    /// Returns `(normed, x_out)` where `x_out` is used as the next residual.
    pub fn forward_add_fused(
        &self,
        x: &Tensor,
        residual: &Tensor,
        backend: &dyn KernelBackend,
    ) -> Result<(Tensor, Tensor)> {
        backend.fused_add_rmsnorm(x, residual, &self.weight, self.eps)
    }
}

/// SwiGLU MLP: `output = down(silu(gate(x)) * up(x))`
///
/// Used by Llama, Qwen2, Phi3, and Gemma architectures.
#[derive(Clone)]
pub struct SwiGluMlp {
    pub(crate) gate: MaybeQuantizedLinear,
    pub(crate) down: MaybeQuantizedLinear,
    pub(crate) up: MaybeQuantizedLinear,
}

impl SwiGluMlp {
    pub fn new(gate: MaybeQuantizedLinear, down: MaybeQuantizedLinear, up: MaybeQuantizedLinear) -> Self {
        Self { gate, down, up }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate.forward(x)?)?;
        let up = self.up.forward(x)?;
        self.down.forward(&(gate * up)?)
    }

    /// Forward pass using fused SiLU+multiply kernel when available.
    ///
    /// On CUDA, this eliminates 2 intermediate tensor allocations by computing
    /// `silu(gate(x)) * up(x)` in a single kernel pass.
    pub fn forward_fused(&self, x: &Tensor, backend: &dyn KernelBackend) -> Result<Tensor> {
        let gate_out = self.gate.forward(x)?;
        let up_out = self.up.forward(x)?;
        let fused = backend.fused_silu_mul(&gate_out, &up_out)?;
        self.down.forward(&fused)
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn test_rmsnorm_forward_shape() {
        let weight = Tensor::ones(64, DType::F32, &Device::Cpu).unwrap();
        let norm = RmsNorm {
            weight,
            eps: 1e-5,
        };
        let x = Tensor::randn(0f32, 1.0, (4, 64), &Device::Cpu).unwrap();
        let y = norm.forward(&x).unwrap();
        assert_eq!(y.dims(), &[4, 64]);
    }

    #[test]
    fn test_rmsnorm_values() {
        // RmsNorm with weight=1 should normalize the vector
        let weight = Tensor::ones(4, DType::F32, &Device::Cpu).unwrap();
        let norm = RmsNorm {
            weight,
            eps: 1e-6,
        };
        let x = Tensor::new(&[[2.0f32, 2.0, 2.0, 2.0]], &Device::Cpu).unwrap();
        let y = norm.forward(&x).unwrap();
        let data: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        // RMS of [2,2,2,2] = 2, so normalized = [1,1,1,1]
        for v in data {
            assert!((v - 1.0).abs() < 1e-4, "expected ~1.0, got {v}");
        }
    }

    #[test]
    fn test_rmsnorm_forward_linear_fused_matches_unfused() {
        // Verify that forward_linear_fused produces the same output as
        // separate rmsnorm + linear.forward within tolerance.
        let dev = &Device::Cpu;
        let hidden_size = 64;
        let out_features = 32;

        let weight = Tensor::randn(0f32, 1.0, hidden_size, dev).unwrap();
        let norm = RmsNorm {
            weight,
            eps: 1e-5,
        };

        let x = Tensor::randn(0f32, 1.0, (4, hidden_size), dev).unwrap();

        // Create a dense MaybeQuantizedLinear
        let linear_weight =
            Tensor::randn(0f32, 1.0, (out_features, hidden_size), dev).unwrap();
        let qmm = candle_core::quantized::QMatMul::Tensor(linear_weight);
        let linear = MaybeQuantizedLinear::QMatMul(qmm);

        let backend = crate::serving::kernels::cpu_backend::CpuBackend::new();

        // Fused path
        let fused = norm.forward_linear_fused(&x, &linear, &backend).unwrap();

        // Unfused reference
        let normed = norm.forward(&x).unwrap();
        let unfused = linear.forward(&normed).unwrap();

        let diff = (&fused - &unfused).unwrap().abs().unwrap();
        let max_diff: f32 = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(
            max_diff < 1e-3,
            "fused vs unfused max_diff={max_diff}"
        );
        assert_eq!(fused.dims(), &[4, out_features]);
    }

    #[test]
    fn test_rmsnorm_forward_linear_fused_quantized_fallback() {
        // Verify that forward_linear_fused falls back gracefully for
        // quantized (QTensor) linear layers.
        let dev = &Device::Cpu;
        let hidden_size = 64;

        let weight = Tensor::ones(hidden_size, DType::F32, dev).unwrap();
        let norm = RmsNorm {
            weight,
            eps: 1e-5,
        };

        let x = Tensor::randn(0f32, 1.0, (2, hidden_size), dev).unwrap();

        // Use a QMatMul with a quantized tensor to trigger fallback
        let linear_weight =
            Tensor::randn(0f32, 1.0, (32, hidden_size), dev).unwrap();
        let qtensor = candle_core::quantized::QTensor::quantize(
            &linear_weight,
            candle_core::quantized::GgmlDType::Q4_0,
        )
        .unwrap();
        let qmm = candle_core::quantized::QMatMul::from_qtensor(qtensor).unwrap();
        let linear = MaybeQuantizedLinear::QMatMul(qmm);

        let backend = crate::serving::kernels::cpu_backend::CpuBackend::new();

        // Should still work (unfused fallback)
        let result = norm
            .forward_linear_fused(&x, &linear, &backend)
            .unwrap();
        assert_eq!(result.dims()[0], 2);
        // Output features from Q4_0 quantized
        assert!(result.dims()[1] > 0);
    }

    #[test]
    fn test_find_architecture_llama() {
        assert!(find_architecture("llama").is_some());
        assert!(find_architecture("Llama").is_some());
        assert!(find_architecture("LLAMA").is_some());
    }

    #[test]
    fn test_find_architecture_unknown() {
        assert!(find_architecture("gpt2").is_none());
        assert!(find_architecture("mamba").is_none());
    }

    #[test]
    fn test_supported_architectures() {
        let archs = supported_architectures();
        assert!(archs.contains(&"llama"));
        assert!(archs.contains(&"qwen3moe"));
        assert!(find_architecture("qwen3moe").is_some());
        assert!(find_architecture("Qwen3MoE").is_some());
        assert!(!archs.is_empty());
    }

    #[test]
    fn test_model_config_debug() {
        let config = ModelConfig {
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 8,
            num_layers: 32,
            head_size: 128,
            vocab_size: 32000,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_dim: 128,
            max_seq_len: 4096,
        };
        // Just verify it compiles and formats
        let _ = format!("{:?}", config);
    }
}
