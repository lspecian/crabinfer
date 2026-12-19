//! Hardware planner (17-02, OPS-05/OPS-06): turns model metadata and hardware
//! facts into ranked, explained fit rows of (weight quant, KV mode, context,
//! offload) with VRAM/RAM need.
//!
//! Every byte figure comes from the functions the server allocates with:
//! `KvCacheSpec::bytes_per_block` (KV, scale planes included) and
//! `gpu_memory::activation_reserve` (activations + `WORKSPACE_SLACK_BYTES`),
//! with the server's `kv_layer_config` reproduced by [`ModelMeta`]. No KV or
//! activation formula lives in this module.

pub mod hardware;
pub mod meta;

pub use hardware::{HardwareInfo, PlanDevice};
pub use meta::{ModelMeta, MoeMeta, WeightFormat};

use crate::serving::quantization::{KVCacheDType, KvCacheSpec};

/// CUDA context + cuBLAS/cuRAND + module overhead per process.
/// Placeholder; 17-07 replaces it with the 3060 measurement (17-01 measured
/// 118 MiB per-process VRAM after unload with the context alive, ~160 MiB with
/// the tiny fixture loaded).
pub const CUDA_CTX_OVERHEAD_BYTES: u64 = 300 << 20;

/// Sequences the KV cache must hold at the full row context. The server only
/// requires `max_model_len` to fit one sequence; more concurrency at that
/// length is a bonus, so the planner does not size `max_num_seqs` full-length
/// sequences (a 64-seq default would make every long context unfit).
pub const FULL_CONTEXT_SEQS: usize = 1;

/// Weight quantization applied at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightQuant {
    /// As stored (float, GPTQ/AWQ, GGUF).
    Native,
    /// `--quantization int8` on a float checkpoint.
    Int8Runtime,
}

impl WeightQuant {
    pub fn label(&self) -> &'static str {
        match self {
            WeightQuant::Native => "native",
            WeightQuant::Int8Runtime => "int8",
        }
    }
}

/// What to enumerate.
#[derive(Debug, Clone)]
pub struct PlanRequest {
    /// Context grid; clipped to `max_position` (which is added when below the largest value).
    pub contexts: Vec<usize>,
    pub kv_modes: Vec<KVCacheDType>,
    /// `Int8Runtime` is only used for float checkpoints.
    pub weight_quant: Vec<WeightQuant>,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub workers: usize,
    /// Extra VRAM to keep free (MiB).
    pub reserve_mib: u64,
    pub gpu_memory_utilization: f64,
    /// KV block size (`--block-size`, server default 16).
    pub block_size: usize,
}

impl Default for PlanRequest {
    /// Server defaults (`crabinfer-server` config: 64 seqs, 2048 batched tokens,
    /// 1 worker, 0.90 utilization, block 16).
    fn default() -> Self {
        PlanRequest {
            contexts: vec![4096, 8192, 16384, 32768, 65536, 131072],
            kv_modes: vec![KVCacheDType::Auto, KVCacheDType::Int8, KVCacheDType::K8V4],
            weight_quant: vec![WeightQuant::Native, WeightQuant::Int8Runtime],
            max_num_seqs: 64,
            max_num_batched_tokens: 2048,
            workers: 1,
            reserve_mib: 0,
            gpu_memory_utilization: 0.90,
            block_size: 16,
        }
    }
}

/// Expert placement of a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffloadChoice {
    None,
    Experts { n_cpu_moe: usize, cache_slots: usize },
}

/// One configuration and its verdict.
#[derive(Debug, Clone)]
pub struct PlanRow {
    pub weight_quant: WeightQuant,
    pub kv: KVCacheDType,
    pub max_model_len: usize,
    pub offload: OffloadChoice,
    pub vram_need: u64,
    pub ram_need: u64,
    pub fits: bool,
    pub headroom_vram: i64,
    pub headroom_ram: i64,
    pub notes: Vec<String>,
}

/// Expert-offload rows for a MoE model (Phase 14 sizing; 17-07 implements it).
pub trait OffloadBudget {
    fn offload_rows(&self, m: &ModelMeta, hw: &HardwareInfo, req: &PlanRequest, kv: &KvCacheSpec, ctx: usize) -> Vec<PlanRow>;
    /// Note added to no-offload rows of MoE models when this provider cannot
    /// produce offload rows at all.
    fn missing_note(&self) -> Option<String> {
        None
    }
}

/// No offload rows (until 17-07 wires Phase 14's `plan_arena` / `plan_vram_cache`).
pub struct NoOffload;

impl OffloadBudget for NoOffload {
    fn offload_rows(&self, _: &ModelMeta, _: &HardwareInfo, _: &PlanRequest, _: &KvCacheSpec, _: usize) -> Vec<PlanRow> {
        Vec::new()
    }
    fn missing_note(&self) -> Option<String> {
        Some("expert offload rows need Phase 14 (crabinfer-core expert_offload::budget)".to_string())
    }
}
