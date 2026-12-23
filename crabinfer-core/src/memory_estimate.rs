//! Structural memory estimate for a GGUF load on candle (19-02b).
//!
//! Built from GGUF metadata (tensor shapes and dtypes plus the
//! `<arch>.*` hyper-parameters) and the way the pinned candle loaders
//! actually allocate. Each term was measured on the M4 Max host with
//! `tests/memory_breakdown.rs` (Metal `currentAllocatedSize` and
//! `phys_footprint` after each load stage):
//!
//! * **weights**: every quantized tensor stays on the GPU at its stored size.
//! * **embedding_f32**: every candle quantized loader calls
//!   `token_embd.weight.dequantize()`, so the token embedding is held as F32
//!   (`vocab * hidden * 4`). For Qwen3-0.6B that is 594 MiB, more than the
//!   whole 378 MiB file. When the output head is tied, a quantized copy of
//!   the embedding is kept for the LM head, so the stored bytes stay in
//!   `weights` as well.
//! * **load_transient**: the Metal dequantize path makes a pow2-rounded blit
//!   copy, two CPU copies of the quantized bytes, and a CPU `Vec<f32>` the
//!   size of the F32 embedding. On top of that is the dropped original
//!   quantized tensor, unless the llama loader reuses it as the tied head.
//!   Freed pages stay in `phys_footprint` (malloc and the Metal driver keep
//!   them; `malloc_zone_pressure_relief` returned 0), so this counts towards
//!   the peak for the life of the load, not just for an instant.
//! * **rope**: sin/cos tables built at the GGUF context length. Gemma3 builds
//!   them per layer at 131072 positions (62 x 64 MiB on Gemma3-27B), and
//!   llama uses a fixed 4096.
//! * **kv_cache**: `layers * 2 * pow2(kv_heads * head_dim * positions * 4)`.
//!   The caches are F32, and candle's Metal allocator rounds each buffer up
//!   to a power of two. Phi3 preallocates the GGUF context length, not the
//!   configured one.
//! * **scratch**: attention scores for a short reference prompt (all layers
//!   stay alive until the command buffer completes), FFN intermediates, and
//!   the logits.
//! * **tokenizer** (~1 KiB per vocab entry at load peak) and a fixed
//!   **runtime** overhead.
//!
//! `peak()` is the number to gate on (jetsam kills on the peak footprint).
//! It is the sum of everything above, because the load transient stays in
//! the footprint while the KV cache grows. `steady()` leaves out the load
//! transient and is reported for information only.
//!
//! Not covered: a long-prompt prefill. The llama-family path keeps
//! `layers * heads * P^2 * 4` bytes of attention scores alive at once
//! (measured 8.6 GB extra for SmolLM2-360M at P = 1984), so a long prompt
//! can exceed any load-time estimate. See [`prefill_scratch_bytes`].

use candle_core::quantized::gguf_file;
use candle_core::quantized::GgmlDType;

const MIB: u64 = 1024 * 1024;

/// Process + Metal device/library + pipelines + GGUF parse, plus the
/// run-to-run variance of freed-but-retained pages. Measured 5-15 MB on the
/// host before the tokenizer, but the SmolLM2-360M full-context lifetime
/// max varied between 1227 and 1413 MB across identical runs (the Metal
/// driver keeps freed buffers in the footprint, and GPU contention
/// changes how many are in flight). 128 MiB keeps the worst run inside -10%.
pub const RUNTIME_OVERHEAD_BYTES: u64 = 128 * MIB;
/// HF tokenizer at load peak, per vocab entry. Measured: Qwen3 (151,936)
/// 148 MB lifetime max, SmolLM2 (49,152) 35 MB.
pub const TOKENIZER_BYTES_PER_TOKEN: u64 = 1024;
/// Prompt length behind the scratch term (a short chat turn with template).
pub const REFERENCE_PROMPT_TOKENS: u64 = 128;
/// KV caches and activations in the candle quantized models are F32.
const ACT_BYTES: u64 = 4;
/// Fixed RoPE length in candle's quantized_llama (MAX_SEQ_LEN).
const LLAMA_ROPE_LEN: u64 = 4096;
/// Fixed RoPE length in candle's quantized_gemma3 (MAX_SEQ_LEN), per layer.
const GEMMA3_ROPE_LEN: u64 = 131072;

/// The model facts the estimate needs, read from a GGUF header (or, for
/// catalog entries, from the published config).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelShape {
    /// `general.architecture` (lower case).
    pub arch: String,
    /// Sum of stored tensor bytes (about the file size).
    pub tensor_bytes: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    /// `<arch>.context_length` from the GGUF.
    pub gguf_context: u64,
    /// RoPE dimension (`<arch>.rope.dimension_count`, else head_dim).
    pub rope_dim: u64,
    /// Stored bytes of `token_embd.weight`.
    pub embedding_bytes: u64,
    /// `output.weight` absent: the LM head reuses the embedding.
    pub tied_output: bool,
}

/// Bytes per term. See the module docs for what each term covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryBreakdown {
    pub runtime: u64,
    pub tokenizer: u64,
    pub weights: u64,
    pub embedding_f32: u64,
    pub rope: u64,
    pub load_transient: u64,
    pub kv_cache: u64,
    pub scratch: u64,
}

impl MemoryBreakdown {
    /// Footprint once the load transient has been returned to the OS
    /// (informational; the host does not return it during a session).
    pub fn steady(&self) -> u64 {
        self.runtime
            + self.tokenizer
            + self.weights
            + self.embedding_f32
            + self.rope
            + self.kv_cache
            + self.scratch
    }

    /// Footprint right after the load, before any KV.
    pub fn load_peak(&self) -> u64 {
        self.runtime + self.tokenizer + self.weights + self.embedding_f32 + self.rope + self.load_transient
    }

    /// Peak footprint over load + generation to the configured context.
    /// This is the value the iOS pre-flight gates on.
    pub fn peak(&self) -> u64 {
        self.steady() + self.load_transient
    }
}

fn pow2(n: u64) -> u64 {
    if n == 0 {
        0
    } else {
        n.next_power_of_two()
    }
}

/// KV positions actually allocated for `context_length`.
fn kv_positions(shape: &ModelShape, context_length: u64) -> u64 {
    match shape.arch.as_str() {
        // candle_nn KvCache::new(2, phi3.context_length): first append
        // allocates the full GGUF context.
        "phi3" => context_length.max(shape.gguf_context),
        _ => context_length,
    }
}

/// The llama loader keeps the quantized embedding as the tied LM head
/// (no second read); qwen3 and gemma3 read `token_embd.weight` again.
fn reuses_embedding_for_head(shape: &ModelShape) -> bool {
    shape.tied_output && !matches!(shape.arch.as_str(), "qwen3" | "qwen2" | "gemma3" | "gemma2" | "gemma" | "phi3" | "qwen3moe")
}

/// Structural estimate for `shape` loaded with `context_length`.
pub fn estimate(shape: &ModelShape, context_length: u32) -> MemoryBreakdown {
    let ctx = context_length.max(1) as u64;
    let q = shape.embedding_bytes;
    let f32_embd = shape.vocab * shape.hidden * 4;

    // Quantized weights resident on the GPU. The original embedding QTensor
    // is dropped after the dequantize; a tied head keeps a quantized copy.
    let weights = shape.tensor_bytes.saturating_sub(q) + if shape.tied_output { q } else { 0 };

    // Dequantize: blit copy (pow2) + CPU read + CPU read_to_vec + CPU F32
    // out + the dropped original (unless reused as the tied head).
    let dropped_original = if reuses_embedding_for_head(shape) { 0 } else { q };
    let load_transient = pow2(q) + 2 * q + f32_embd + dropped_original;

    // RoPE sin + cos tables (+ one table-sized transient for idx_theta).
    let half = (shape.rope_dim.max(2)) / 2;
    let (rope_len, rope_copies) = match shape.arch.as_str() {
        "gemma3" | "gemma2" | "gemma" => (GEMMA3_ROPE_LEN, shape.layers.max(1)),
        "qwen3" | "qwen2" | "phi3" | "qwen3moe" => (shape.gguf_context.max(ctx), 1),
        _ => (LLAMA_ROPE_LEN, 1),
    };
    let table = pow2(rope_len * half * 4);
    let rope = rope_copies * 2 * table + table;

    let per_layer_kv = pow2(shape.kv_heads * shape.head_dim * kv_positions(shape, ctx) * ACT_BYTES);
    let kv_cache = shape.layers * 2 * per_layer_kv;

    let p = REFERENCE_PROMPT_TOKENS.min(ctx);
    let scratch = prefill_scratch_bytes(shape, p)
        + 3 * pow2(p * shape.ffn.max(shape.hidden) * ACT_BYTES)
        + 2 * pow2(shape.vocab * ACT_BYTES);

    MemoryBreakdown {
        runtime: RUNTIME_OVERHEAD_BYTES,
        tokenizer: shape.vocab * TOKENIZER_BYTES_PER_TOKEN,
        weights,
        embedding_f32: f32_embd,
        rope,
        load_transient,
        kv_cache,
        scratch,
    }
}

/// Attention-score scratch for a single prefill of `prompt_tokens` tokens:
/// `layers * pow2(heads * P^2 * 4)`. Every layer's scores stay alive until
/// the Metal command buffer completes. Measured on SmolLM2-360M at P = 1984:
/// +8.6 GB (formula 7.5 GiB). Exposed so a future prompt-length guard can
/// use it; the load-time estimate only includes [`REFERENCE_PROMPT_TOKENS`].
pub fn prefill_scratch_bytes(shape: &ModelShape, prompt_tokens: u64) -> u64 {
    shape.layers * pow2(shape.heads * prompt_tokens * prompt_tokens * ACT_BYTES)
}

/// Stored bytes of one tensor.
fn tensor_stored_bytes(info: &gguf_file::TensorInfo) -> u64 {
    let dtype: GgmlDType = info.ggml_dtype;
    let elems = info.shape.elem_count() as u64;
    let block = dtype.block_size().max(1) as u64;
    elems / block * dtype.type_size() as u64
}

fn md_u64(md: &std::collections::HashMap<String, gguf_file::Value>, key: &str) -> Option<u64> {
    md.get(key).and_then(|v| match v {
        gguf_file::Value::U8(n) => Some(*n as u64),
        gguf_file::Value::U16(n) => Some(*n as u64),
        gguf_file::Value::U32(n) => Some(*n as u64),
        gguf_file::Value::U64(n) => Some(*n),
        gguf_file::Value::I32(n) if *n >= 0 => Some(*n as u64),
        gguf_file::Value::I64(n) if *n >= 0 => Some(*n as u64),
        // Some GGUFs store per-layer arrays (e.g. feed_forward_length); take the max.
        gguf_file::Value::Array(vs) => vs
            .iter()
            .filter_map(|v| v.to_u64().ok().or_else(|| v.to_u32().ok().map(|n| n as u64)))
            .max(),
        _ => None,
    })
}

/// Read a [`ModelShape`] from a parsed GGUF header. `None` if the header
/// lacks the fields the estimate needs (caller falls back to the old
/// parameter-count estimator).
pub fn shape_from_gguf(content: &gguf_file::Content) -> Option<ModelShape> {
    let md = &content.metadata;
    let arch = md
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .map(|s| s.to_lowercase())?;
    let k = |s: &str| format!("{arch}.{s}");
    let layers = md_u64(md, &k("block_count"))?;
    let hidden = md_u64(md, &k("embedding_length"))?;
    let heads = md_u64(md, &k("attention.head_count"))?.max(1);
    let kv_heads = md_u64(md, &k("attention.head_count_kv")).unwrap_or(heads);
    let head_dim = md_u64(md, &k("attention.key_length")).unwrap_or(hidden / heads);
    let ffn = md_u64(md, &k("feed_forward_length")).unwrap_or(4 * hidden);
    let gguf_context = md_u64(md, &k("context_length")).unwrap_or(4096);
    let rope_dim = md_u64(md, &k("rope.dimension_count")).unwrap_or(head_dim);

    let embd = content.tensor_infos.get("token_embd.weight")?;
    let dims = embd.shape.dims();
    // GGUF shape here is [vocab, hidden] after candle's reversal.
    let vocab = dims.iter().copied().max().unwrap_or(0) as u64;
    let embedding_bytes = tensor_stored_bytes(embd);
    let tied_output = !content.tensor_infos.contains_key("output.weight");
    let tensor_bytes = content.tensor_infos.values().map(tensor_stored_bytes).sum();

    Some(ModelShape {
        arch,
        tensor_bytes,
        vocab,
        hidden,
        layers,
        heads,
        kv_heads,
        head_dim,
        ffn,
        gguf_context,
        rope_dim,
        embedding_bytes,
        tied_output,
    })
}

/// Read only the GGUF header of `path` and return its shape.
pub fn shape_from_path(path: &str) -> Result<Option<ModelShape>, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open: {e}"))?;
    let content = gguf_file::Content::read(&mut file).map_err(|e| format!("invalid GGUF: {e}"))?;
    Ok(shape_from_gguf(&content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Shape;
    use std::collections::HashMap;

    const MB: f64 = 1024.0 * 1024.0;

    struct Fx<'a> {
        arch: &'a str,
        layers: u32,
        hidden: u32,
        heads: u32,
        kv_heads: u32,
        key_length: Option<u32>,
        ffn: u32,
        ctx: u32,
        vocab: usize,
        embd: GgmlDType,
        output: Option<GgmlDType>,
        /// Stored bytes of everything except token_embd/output (the
        /// per-layer weights), emitted as one synthetic Q4K tensor.
        rest_bytes: u64,
    }

    /// Build a GGUF header (metadata + tensor infos) like the real file.
    fn fixture(f: &Fx) -> gguf_file::Content {
        use gguf_file::Value;
        let mut md = HashMap::new();
        md.insert("general.architecture".into(), Value::String(f.arch.into()));
        let a = f.arch;
        md.insert(format!("{a}.block_count"), Value::U32(f.layers));
        md.insert(format!("{a}.embedding_length"), Value::U32(f.hidden));
        md.insert(format!("{a}.attention.head_count"), Value::U32(f.heads));
        md.insert(format!("{a}.attention.head_count_kv"), Value::U32(f.kv_heads));
        if let Some(kl) = f.key_length {
            md.insert(format!("{a}.attention.key_length"), Value::U32(kl));
        }
        md.insert(format!("{a}.feed_forward_length"), Value::U32(f.ffn));
        md.insert(format!("{a}.context_length"), Value::U32(f.ctx));
        let mut ti = HashMap::new();
        let ti_of = |dtype: GgmlDType, shape: Vec<usize>| gguf_file::TensorInfo {
            ggml_dtype: dtype,
            shape: Shape::from(shape),
            offset: 0,
        };
        ti.insert(
            "token_embd.weight".to_string(),
            ti_of(f.embd, vec![f.vocab, f.hidden as usize]),
        );
        if let Some(o) = f.output {
            ti.insert("output.weight".to_string(), ti_of(o, vec![f.vocab, f.hidden as usize]));
        }
        // Q4K: 144 bytes per 256 elements.
        let rest_elems = (f.rest_bytes / 144 * 256) as usize;
        ti.insert("blk.rest".to_string(), ti_of(GgmlDType::Q4K, vec![rest_elems]));
        gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata: md,
            tensor_infos: ti,
            tensor_data_offset: 0,
        }
    }

    // Stored sizes from the real files (Q6_K = 210 B / 256, Q8_0 = 34 B / 32,
    // Q4_K = 144 B / 256).
    fn qwen3_06b() -> gguf_file::Content {
        let embd = 151_936u64 * 1024 / 256 * 210; // 121.7 MiB
        fixture(&Fx {
            arch: "qwen3",
            layers: 28,
            hidden: 1024,
            heads: 16,
            kv_heads: 8,
            key_length: Some(128),
            ffn: 3072,
            ctx: 40960,
            vocab: 151_936,
            embd: GgmlDType::Q6K,
            output: None,
            rest_bytes: 396_705_472 - embd - 6_000_000, // file - embd - header
        })
    }

    fn smollm2_360m() -> gguf_file::Content {
        let embd = 49_152u64 * 960 / 32 * 34; // 47.8 MiB
        fixture(&Fx {
            arch: "llama",
            layers: 32,
            hidden: 960,
            heads: 15,
            kv_heads: 5,
            key_length: None,
            ffn: 2560,
            ctx: 8192,
            vocab: 49_152,
            embd: GgmlDType::Q8_0,
            output: None,
            rest_bytes: 386_405_280 - embd - 2_000_000,
        })
    }

    fn phi4_14b() -> gguf_file::Content {
        let embd = 100_352u64 * 5120 / 256 * 144;
        let out = 100_352u64 * 5120 / 256 * 210;
        fixture(&Fx {
            arch: "phi3",
            layers: 40,
            hidden: 5120,
            heads: 40,
            kv_heads: 10,
            key_length: None,
            ffn: 17920,
            ctx: 32768,
            vocab: 100_352,
            embd: GgmlDType::Q4K,
            output: Some(GgmlDType::Q6K),
            rest_bytes: 9_053_116_416 - embd - out - 5_000_000,
        })
    }

    fn mb(b: u64) -> f64 {
        b as f64 / MB
    }

    fn within(est: u64, measured_mb: f64) -> f64 {
        (mb(est) - measured_mb) / measured_mb * 100.0
    }

    #[test]
    fn shape_reads_gguf_metadata() {
        let s = shape_from_gguf(&qwen3_06b()).unwrap();
        assert_eq!(s.arch, "qwen3");
        assert_eq!((s.layers, s.hidden, s.heads, s.kv_heads, s.head_dim), (28, 1024, 16, 8, 128));
        assert_eq!(s.vocab, 151_936);
        assert!(s.tied_output);
        assert_eq!(s.embedding_bytes, 151_936 * 1024 / 256 * 210);
        let l = shape_from_gguf(&smollm2_360m()).unwrap();
        assert_eq!(l.head_dim, 64, "llama without key_length: hidden / heads");
        assert!(shape_from_gguf(&gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: HashMap::new(),
            tensor_data_offset: 0,
        })
        .is_none());
    }

    #[test]
    fn qwen3_terms_match_measured_breakdown() {
        let s = shape_from_gguf(&qwen3_06b()).unwrap();
        let e = estimate(&s, 2048);
        // Measured: F32 embedding 594 MiB, Metal after load 983 MiB,
        // KV at ctx 2048 +456 MiB Metal.
        assert!((mb(e.embedding_f32) - 594.0).abs() < 2.0, "{}", mb(e.embedding_f32));
        let metal_after_load = mb(e.weights + e.embedding_f32 + e.rope);
        assert!((metal_after_load - 983.0).abs() / 983.0 < 0.05, "{metal_after_load}");
        assert!((mb(e.kv_cache) - 448.0).abs() < 1.0, "{}", mb(e.kv_cache));
    }

    /// The 19-02b validation: estimate vs measured `ri_lifetime_max_phys_footprint`
    /// on the M4 Max host. Window: -10%..+30%.
    #[test]
    fn validation_against_host_measurements() {
        let cases: &[(&str, gguf_file::Content, u32, f64)] = &[
            // 19-02 PEAK scenario: ctx 2048 engine, prompt + 64 tokens (KV ~72 positions).
            ("qwen3 64 tok", qwen3_06b(), 72, 2180.0),
            ("smollm2 64 tok", smollm2_360m(), 72, 1009.0),
            // decode_to_ctx_peak: KV filled to 2048.
            // SmolLM2 has two runs (freed-page retention varies run to run).
            ("qwen3 ctx 2048", qwen3_06b(), 2048, 2410.0),
            ("smollm2 ctx 2048 run 1", smollm2_360m(), 2048, 1227.0),
            ("smollm2 ctx 2048 run 2", smollm2_360m(), 2048, 1414.0),
            // phi3 preallocates its 32768 GGUF context; engine PEAK run.
            ("phi4-14b ctx 2048", phi4_14b(), 2048, 34230.0),
        ];
        for (name, c, ctx, measured) in cases {
            let s = shape_from_gguf(c).unwrap();
            let e = estimate(&s, *ctx);
            let d = within(e.peak(), *measured);
            println!("VALIDATE {name}: estimate {:.0} MB measured {measured:.0} MB ({d:+.1}%)", mb(e.peak()));
            assert!((-10.0..=30.0).contains(&d), "{name}: {d:+.1}% ({e:?})");
        }
    }

    /// Gating at the configured context is never below the measured
    /// short-run peak (the 19-02 PEAK numbers at ctx 2048, 64 tokens).
    #[test]
    fn ctx_2048_estimate_covers_short_run_peak() {
        for (c, measured) in [(qwen3_06b(), 2182.0), (smollm2_360m(), 1012.0)] {
            let e = estimate(&shape_from_gguf(&c).unwrap(), 2048);
            let d = within(e.peak(), measured);
            assert!(d >= 0.0, "{d:+.1}%");
        }
    }

    #[test]
    fn kv_scales_with_context_and_phi3_preallocates() {
        let q = shape_from_gguf(&qwen3_06b()).unwrap();
        assert_eq!(estimate(&q, 4096).kv_cache, 2 * estimate(&q, 2048).kv_cache);
        let p = shape_from_gguf(&phi4_14b()).unwrap();
        assert_eq!(estimate(&p, 512).kv_cache, estimate(&p, 2048).kv_cache);
        // 40 layers * 2 * pow2(10*128*32768*4 = 160 MiB) = 20 GiB
        assert_eq!(estimate(&p, 2048).kv_cache, 40 * 2 * 256 * 1024 * 1024);
    }

    #[test]
    fn untied_drops_quantized_embedding_from_weights() {
        let p = shape_from_gguf(&phi4_14b()).unwrap();
        assert!(!p.tied_output);
        let e = estimate(&p, 2048);
        assert_eq!(e.weights, p.tensor_bytes - p.embedding_bytes);
    }

    #[test]
    fn gemma3_rope_is_per_layer() {
        // Gemma3-27B: 62 layers, key_length 128; measured Metal after load
        // 25,123 MiB = weights + F32 embedding + 62 x 64 MiB RoPE.
        let embd = 262_208u64 * 5376 / 256 * 210;
        let c = fixture(&Fx {
            arch: "gemma3",
            layers: 62,
            hidden: 5376,
            heads: 32,
            kv_heads: 16,
            key_length: Some(128),
            ffn: 21504,
            ctx: 131072,
            vocab: 262_208,
            embd: GgmlDType::Q6K,
            output: None,
            rest_bytes: 16_546_688_736 - embd - 10_000_000,
        });
        let e = estimate(&shape_from_gguf(&c).unwrap(), 2048);
        assert_eq!(e.rope, 62 * 2 * 32 * 1024 * 1024 + 32 * 1024 * 1024);
        let metal = mb(e.weights + e.embedding_f32 + e.rope);
        assert!((metal - 25123.0).abs() / 25123.0 < 0.03, "{metal}");
    }

    #[test]
    fn peak_is_steady_plus_transient() {
        let e = estimate(&shape_from_gguf(&smollm2_360m()).unwrap(), 2048);
        assert_eq!(e.peak(), e.steady() + e.load_transient);
        assert!(e.load_peak() < e.peak());
    }

    #[test]
    fn prefill_scratch_quadratic() {
        let s = shape_from_gguf(&smollm2_360m()).unwrap();
        // P = 1984: 32 * pow2(15 * 1984^2 * 4 = 225 MiB) = 32 * 256 MiB
        assert_eq!(prefill_scratch_bytes(&s, 1984), 32 * 256 * 1024 * 1024);
        assert!(prefill_scratch_bytes(&s, 256) >= 4 * prefill_scratch_bytes(&s, 128));
    }
}
