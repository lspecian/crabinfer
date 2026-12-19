//! Host KV tier (HKV-01/02/05): a bounded, hash-addressed second home in host RAM for
//! evicted GPU prefix blocks.
//!
//! - One host slot holds one whole GPU block: every KV layer (including MTP layers)
//!   and every plane (k, v and, for int8/k8v4, the scale planes). See [`copier::SlotLayout`].
//! - Slots live in chunks reserved through the shared
//!   [`HostRamAccountant`](crate::serving::host_ram::HostRamAccountant) before
//!   allocation (pinned on CUDA, heap on CPU). See [`chunk`].
//! - Isolation (HKV-02) holds by construction: one tier per engine, built for one
//!   [`TierNamespace`], and every entry is verified on lookup against its `salt_id`,
//!   parent hash and token ids.
//! - Copies go through [`copier::KvBlockCopier`] (16-03 implements CPU and CUDA).

pub mod chunk;
pub mod copier;
pub mod cpu_copier;
#[cfg(feature = "cuda")]
pub mod cuda_copier;
pub mod stats;

use candle_core::DType;
use sha2::{Digest, Sha256};

use crate::serving::block::BlockHash;
use crate::serving::quantization::KvCacheSpec;

pub use chunk::{ChunkBacking, ChunkOptions, HostChunk};
pub use copier::{HostSlot, KvBlockCopier, SlotLayout};
pub use stats::{HostKvStats, HostKvStatsSnapshot};

/// Version of the host slot format; part of the namespace digest.
pub const HOST_KV_FORMAT_V1: &str = "crabinfer-host-kv-v1";

/// Isolation namespace of a tier (one per engine / loaded model).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TierNamespace(pub u64);

impl TierNamespace {
    /// 16 lowercase hex chars (namespace info gauge, 16-04/16-05).
    pub fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// Everything that makes host KV bytes reusable.
pub struct NamespaceInputs<'a> {
    /// Model identity (e.g. 14-07's `fingerprint(model_dir)`, or GGUF size + header hash).
    pub model_fingerprint: &'a [u8],
    pub spec: &'a KvCacheSpec,
    pub serving_dtype: DType,
    /// e.g. "none", "gptq", "awq", "gguf-q4_k".
    pub quant_method: &'a str,
    /// Rope scaling and max_model_len, canonically formatted by the caller.
    pub rope_key: &'a str,
}

fn put(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn first_u64(d: &[u8]) -> u64 {
    u64::from_le_bytes(d[..8].try_into().expect("sha256 is 32 bytes"))
}

/// Namespace digest: the first 8 bytes (LE) of SHA-256 over the length-prefixed fields
/// `HOST_KV_FORMAT_V1, fingerprint, mode, data_dtype, num_layers, num_kv_heads,
/// head_size, block_size, serving_dtype, quant_method, rope_key`.
///
/// `data_dtype` is explicit because `KvCacheSpec::hash_tag()` is 0 for BOTH f16 and
/// bf16 float caches, and the GPU `BlockHash` carries no model identity at all: an
/// f16 entry must never be restored into a bf16 cache (Pitfall 3).
pub fn namespace(inp: &NamespaceInputs) -> TierNamespace {
    let s = inp.spec;
    let mut h = Sha256::new();
    put(&mut h, HOST_KV_FORMAT_V1.as_bytes());
    put(&mut h, inp.model_fingerprint);
    put(&mut h, format!("{:?}", s.mode).as_bytes());
    put(&mut h, format!("{:?}", s.data_dtype).as_bytes());
    for v in [s.num_layers, s.num_kv_heads, s.head_size, s.block_size] {
        put(&mut h, &(v as u64).to_le_bytes());
    }
    put(&mut h, format!("{:?}", inp.serving_dtype).as_bytes());
    put(&mut h, inp.quant_method.as_bytes());
    put(&mut h, inp.rope_key.as_bytes());
    TierNamespace(first_u64(&h.finalize()))
}

/// Per-entry tenant id: 0 iff both are None; else the first 8 bytes of
/// SHA-256(`"salt\0{salt}\0lora\0{lora}"`), where an absent value is encoded with a
/// distinct marker so `Some("")` and `None` differ. Never 0 for a non-empty pair.
///
/// The LoRA adapter is mixed in although the engine does not apply adapters yet, so a
/// future LoRA wiring cannot alias host entries across adapters. NOTE for the LoRA
/// owner: the GPU `BlockHash` has the same latent gap (adapter not in the hash).
pub fn salt_id(cache_salt: Option<&str>, lora_adapter: Option<&str>) -> u64 {
    if cache_salt.is_none() && lora_adapter.is_none() {
        return 0;
    }
    let enc = |v: Option<&str>| match v {
        Some(s) => format!("={s}"),
        None => "\u{1}none".to_string(),
    };
    let text = format!("salt\0{}\0lora\0{}", enc(cache_salt), enc(lora_adapter));
    match first_u64(&Sha256::digest(text.as_bytes())) {
        0 => 1,
        v => v,
    }
}

/// What a host entry is verified against on lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMeta {
    pub salt_id: u64,
    pub parent: Option<BlockHash>,
    pub tokens: Box<[u32]>,
}

/// A slot inside the tier: `(chunk index, slot index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotRef {
    pub chunk: u32,
    pub index: u32,
}

/// Why a demotion or restore was skipped (metrics label `reason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkipReason {
    /// The host-RAM accountant refused growth (free-RAM floor).
    Floor,
    /// The host-RAM accountant refused growth (`--host-ram-limit-mib`).
    Cap,
    /// The tier is at its byte budget and only pinned/held entries remain.
    Budget,
    /// The tier is off.
    Disabled,
    /// A copy failed to enqueue.
    CopyError,
    /// The restore is too small to beat recompute.
    MinBlocks,
    /// The serving stream is capturing a CUDA graph.
    Capturing,
}

impl SkipReason {
    pub const COUNT: usize = 7;
    pub const ALL: [SkipReason; Self::COUNT] = [
        SkipReason::Floor,
        SkipReason::Cap,
        SkipReason::Budget,
        SkipReason::Disabled,
        SkipReason::CopyError,
        SkipReason::MinBlocks,
        SkipReason::Capturing,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SkipReason::Floor => "floor",
            SkipReason::Cap => "cap",
            SkipReason::Budget => "budget",
            SkipReason::Disabled => "disabled",
            SkipReason::CopyError => "copy_error",
            SkipReason::MinBlocks => "min_blocks",
            SkipReason::Capturing => "capturing",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Result of [`HostKvTier::insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Already resident: touched, no copy needed.
    Deduped(SlotRef),
    /// A fresh slot; the caller must fill it (d2h).
    Inserted(SlotRef),
    Skipped(SkipReason),
}

/// Tier sizing.
#[derive(Debug, Clone)]
pub struct HostKvConfig {
    /// Upper bound on `capacity_bytes` (sum of chunk lengths).
    pub budget_bytes: u64,
    /// Target chunk size (rounded down to whole slots, at least one).
    pub chunk_bytes: u64,
    /// Pin chunks on CUDA (mmap + cuMemHostRegister_v2).
    pub want_pinned: bool,
    /// Upper bound of pinned ENTRY bytes (HKV-04 pins) as a fraction of `budget_bytes`.
    pub max_pinned_fraction: f64,
}

pub const DEFAULT_CHUNK_BYTES: u64 = 64 << 20;

impl Default for HostKvConfig {
    fn default() -> Self {
        Self {
            budget_bytes: 0,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            want_pinned: true,
            max_pinned_fraction: 0.25,
        }
    }
}

impl HostKvConfig {
    pub fn with_budget(budget_bytes: u64) -> Self {
        Self { budget_bytes, ..Default::default() }
    }
}

/// Auto-pinned system prefix (HKV-04, 16-11).
#[derive(Debug, Clone)]
pub struct PinConfig {
    pub enabled: bool,
    pub max_tokens: usize,
    pub gpu_max_fraction: f64,
    pub host_max_fraction: f64,
    pub max_entries: usize,
    pub min_sightings: u32,
}

impl Default for PinConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_tokens: 32768,
            gpu_max_fraction: 0.25,
            host_max_fraction: 0.25,
            max_entries: 2,
            min_sightings: 2,
        }
    }
}

/// When a host hit is worth restoring instead of recomputing.
#[derive(Debug, Clone)]
pub struct RestorePolicy {
    pub min_restore_blocks: usize,
    /// Measured H2D bandwidth (16-03/16-07), if known.
    pub h2d_bytes_per_sec: Option<f64>,
    /// Measured prefill throughput, if known.
    pub prefill_tok_per_sec: Option<f64>,
}

impl Default for RestorePolicy {
    fn default() -> Self {
        Self { min_restore_blocks: 2, h2d_bytes_per_sec: None, prefill_tok_per_sec: None }
    }
}

impl RestorePolicy {
    /// `Err(MinBlocks)` if fewer than `min_restore_blocks`, or (when both rates are known)
    /// if the copy would take at least half the time of recomputing the tokens.
    pub fn should_restore(&self, blocks: usize, bytes: u64, tokens: usize) -> Result<(), SkipReason> {
        if blocks < self.min_restore_blocks {
            return Err(SkipReason::MinBlocks);
        }
        if let (Some(bw), Some(tps)) = (self.h2d_bytes_per_sec, self.prefill_tok_per_sec) {
            if bw > 0.0 && tps > 0.0 && bytes as f64 / bw >= 0.5 * tokens as f64 / tps {
                return Err(SkipReason::MinBlocks);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::quantization::KvQuantMode;

    fn spec(mode: KvQuantMode, dt: DType, block: usize) -> KvCacheSpec {
        KvCacheSpec {
            mode,
            data_dtype: dt,
            num_layers: 2,
            num_kv_heads: 2,
            head_size: 16,
            block_size: block,
        }
    }

    fn ns(fp: &[u8], s: &KvCacheSpec) -> TierNamespace {
        namespace(&NamespaceInputs {
            model_fingerprint: fp,
            spec: s,
            serving_dtype: DType::BF16,
            quant_method: "none",
            rope_key: "rope=none;max=4096",
        })
    }

    #[test]
    fn host_kv_namespace_dtype() {
        let f16 = spec(KvQuantMode::None, DType::F16, 16);
        let bf16 = spec(KvQuantMode::None, DType::BF16, 16);
        assert_eq!(f16.hash_tag(), bf16.hash_tag());
        assert_ne!(ns(b"a", &f16), ns(b"a", &bf16));
        let int8 = spec(KvQuantMode::Int8, DType::U8, 16);
        assert_ne!(ns(b"a", &int8), ns(b"a", &spec(KvQuantMode::None, DType::U8, 16)));
        assert_ne!(ns(b"a", &f16), ns(b"a", &spec(KvQuantMode::None, DType::F16, 32)));
        assert_ne!(ns(b"a", &f16), ns(b"b", &f16));
        assert_eq!(ns(b"a", &f16), ns(b"a", &f16.clone()));
        // Serving dtype, quant method and rope key all matter.
        let base = NamespaceInputs {
            model_fingerprint: b"a",
            spec: &f16,
            serving_dtype: DType::BF16,
            quant_method: "none",
            rope_key: "r",
        };
        let n0 = namespace(&base);
        assert_ne!(n0, namespace(&NamespaceInputs { serving_dtype: DType::F16, ..base }));
        let base = NamespaceInputs { model_fingerprint: b"a", spec: &f16, serving_dtype: DType::BF16, quant_method: "none", rope_key: "r" };
        assert_ne!(n0, namespace(&NamespaceInputs { quant_method: "gptq", ..base }));
        let base = NamespaceInputs { model_fingerprint: b"a", spec: &f16, serving_dtype: DType::BF16, quant_method: "none", rope_key: "r" };
        assert_ne!(n0, namespace(&NamespaceInputs { rope_key: "r2", ..base }));
        let h = n0.hex();
        assert_eq!(h.len(), 16);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn host_kv_salt_id_values() {
        assert_eq!(salt_id(None, None), 0);
        assert_ne!(salt_id(Some("s1"), None), salt_id(Some("s2"), None));
        assert_ne!(salt_id(Some("s"), Some("lora")), salt_id(Some("s"), None));
        assert_ne!(salt_id(Some(""), None), salt_id(None, Some("")));
        assert_ne!(salt_id(Some(""), None), 0);
        assert_eq!(salt_id(Some("s"), None), salt_id(Some("s"), None));
    }

    #[test]
    fn host_kv_restore_policy() {
        let p = RestorePolicy::default();
        assert_eq!(p.should_restore(1, 1, 16), Err(SkipReason::MinBlocks));
        assert_eq!(p.should_restore(2, 1 << 30, 32), Ok(()));
        // 1 MB at 1 GB/s = 1 ms; 32 tokens at 1000 tok/s = 32 ms -> restore.
        let q = RestorePolicy { h2d_bytes_per_sec: Some(1e9), prefill_tok_per_sec: Some(1000.0), ..p };
        assert_eq!(q.should_restore(2, 1_000_000, 32), Ok(()));
        // 100 MB = 100 ms >= 0.5 * 32 ms -> recompute.
        assert_eq!(q.should_restore(2, 100_000_000, 32), Err(SkipReason::MinBlocks));
    }

    #[test]
    fn host_kv_skip_labels() {
        let l: Vec<_> = SkipReason::ALL.iter().map(|r| r.label()).collect();
        assert_eq!(l, ["floor", "cap", "budget", "disabled", "copy_error", "min_blocks", "capturing"]);
        for (i, r) in SkipReason::ALL.iter().enumerate() {
            assert_eq!(r.index(), i);
        }
    }
}
