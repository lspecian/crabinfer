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
pub mod offload;

pub use hardware::{HardwareInfo, PlanDevice};
pub use meta::{ModelMeta, MoeMeta, WeightFormat};
pub use offload::Phase14OffloadBudget;

use crate::serving::gpu_memory::{activation_reserve, MIN_BLOCKS_PER_WORKER};
use crate::serving::quantization::{KVCacheDType, KvCacheSpec, KvQuantMode};

const MIB: u64 = 1 << 20;

/// CUDA context + cuBLAS/cuRAND + PTX modules + CUDA graphs per process.
/// Measured on the RTX 3060 Laptop (17-07, docs/validation/autofit-3060.md):
/// idle per-process VRAM minus weights minus allocated KV was 187 MiB
/// (Qwen2.5-0.5B) and 174 MiB (Qwen2.5-1.5B); 17-01 measured 118 MiB for a bare
/// context with cuBLAS/cuRAND. Rounded up to 16 MiB. Per-request activations
/// are covered by the activation reserve term, not by this constant.
pub const CUDA_CTX_OVERHEAD_BYTES: u64 = 192 << 20;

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
    /// Expert offload batch cap (`--offload-max-batch`, server default 4).
    pub offload_max_batch: usize,
    /// Batched-token cap under offload (server `OFFLOAD_MAX_BATCHED_TOKENS`, 512).
    pub offload_max_batched_tokens: usize,
    /// `--expert-prefetch on`: the ring gains two prefetch partitions.
    pub offload_prefetch: bool,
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
            offload_max_batch: 4,
            offload_max_batched_tokens: 512,
            offload_prefetch: false,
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
    /// VRAM the configuration allocates. No-offload rows: overhead + weights
    /// + activation reserve + KV + reserve. Offload rows: the resident process
    /// VRAM once serving (see `offload::OffloadVramTerms`).
    pub vram_need: u64,
    /// VRAM the configuration keeps free on top of `vram_need` (offload rows:
    /// activations + floor + margin; 0 for no-offload rows, whose need already
    /// holds the activation reserve).
    pub vram_reserved: u64,
    pub ram_need: u64,
    pub fits: bool,
    /// Free VRAM minus `vram_need + vram_reserved` (no-offload: usable VRAM minus need).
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

/// VRAM the server may use: `total x utilization` minus what is already used
/// on the device (the server's `MemoryBudget` subtracts all used memory).
pub fn usable_vram(hw: &HardwareInfo, req: &PlanRequest) -> u64 {
    let allowed = (hw.vram_total as f64 * req.gpu_memory_utilization) as u64;
    allowed.saturating_sub(hw.vram_total.saturating_sub(hw.vram_free))
}

/// KV blocks for one row: per worker `max(ceil(ctx / block_size) x FULL_CONTEXT_SEQS,
/// MIN_BLOCKS_PER_WORKER)` (the server's per-worker floor), times workers.
pub fn kv_blocks(ctx: usize, req: &PlanRequest) -> usize {
    let per_seq = ctx.div_ceil(req.block_size.max(1));
    let seqs = req.max_num_seqs.clamp(1, FULL_CONTEXT_SEQS);
    (per_seq * seqs).max(MIN_BLOCKS_PER_WORKER) * req.workers.max(1)
}

/// VRAM weights of the model under `wq`.
fn weight_vram(m: &ModelMeta, wq: WeightQuant) -> u64 {
    match (wq, m.weight_format) {
        (WeightQuant::Int8Runtime, WeightFormat::F32) => m.weight_bytes_total / 4,
        (WeightQuant::Int8Runtime, _) => m.weight_bytes_total / 2,
        _ => m.weight_bytes_total,
    }
}

/// VRAM need of a no-offload row: context overhead + `weights` + activation
/// reserve + KV + reserve. Shared with offload providers (they pass the
/// non-expert weights and their own block count).
pub fn vram_need(m: &ModelMeta, req: &PlanRequest, weights: u64, kv: &KvCacheSpec, blocks: usize) -> u64 {
    CUDA_CTX_OVERHEAD_BYTES
        + weights
        + activation_reserve(&m.kv_cfg, req.max_num_batched_tokens, req.max_num_seqs, req.workers) as u64
        + (blocks * kv.bytes_per_block()) as u64
        + req.reserve_mib * MIB
}

/// The context grid for `m`: request contexts <= max_position, plus
/// max_position itself when it is below the largest requested value.
fn context_grid(m: &ModelMeta, req: &PlanRequest) -> (Vec<usize>, Vec<usize>) {
    let mut grid: Vec<usize> = req.contexts.iter().copied().filter(|&c| c > 0 && c <= m.max_position).collect();
    let dropped: Vec<usize> = req.contexts.iter().copied().filter(|&c| c > m.max_position).collect();
    if !dropped.is_empty() && !grid.contains(&m.max_position) {
        grid.push(m.max_position);
    }
    grid.sort_unstable();
    grid.dedup();
    (grid, dropped)
}

fn unfit(wq: WeightQuant, kv: KVCacheDType, ctx: usize, notes: Vec<String>) -> PlanRow {
    PlanRow {
        weight_quant: wq,
        kv,
        max_model_len: ctx,
        offload: OffloadChoice::None,
        vram_need: 0,
        vram_reserved: 0,
        ram_need: 0,
        fits: false,
        headroom_vram: 0,
        headroom_ram: 0,
        notes,
    }
}

/// Enumerate weight quant x KV mode x context rows, then the offload rows of
/// `offload` for MoE models (native weights, every valid KV mode and context).
pub fn plan(m: &ModelMeta, hw: &HardwareInfo, req: &PlanRequest, offload: &dyn OffloadBudget) -> Vec<PlanRow> {
    let usable = usable_vram(hw, req);
    let ram_budget = hw.ram_budget();
    let (grid, dropped) = context_grid(m, req);
    let clip_note = (!dropped.is_empty()).then(|| {
        format!("context grid clipped to max_position {} (dropped {:?})", m.max_position, dropped)
    });
    let is_moe = m.moe.is_some();
    let mut rows = Vec::new();
    let mut offload_rows = Vec::new();

    for &wq in &req.weight_quant {
        if wq == WeightQuant::Int8Runtime && !m.weight_format.is_float() {
            continue;
        }
        for &kv in &req.kv_modes {
            for &ctx in &grid {
                let mut notes = Vec::new();
                if ctx == m.max_position {
                    notes.extend(clip_note.clone());
                }
                if kv.quant_mode() != KvQuantMode::None && !m.supports_quantized_kv {
                    notes.push(format!("{kv:?} KV is not supported by the {:?} runner (MLA cache)", m.arch));
                    rows.push(unfit(wq, kv, ctx, notes));
                    continue;
                }
                let spec = match KvCacheSpec::new(kv, m.serving_dtype, &m.kv_cfg, m.num_kv_layers, req.block_size) {
                    Ok(s) => s,
                    Err(e) => {
                        notes.push(e);
                        rows.push(unfit(wq, kv, ctx, notes));
                        continue;
                    }
                };
                if wq == WeightQuant::Int8Runtime {
                    notes.push("estimate: runtime int8 halves linear weights".to_string());
                }
                let weights = weight_vram(m, wq);
                let need = vram_need(m, req, weights, &spec, kv_blocks(ctx, req));
                // No-offload rows commit no host RAM beyond the (mmap) load.
                let ram_need = 0u64;
                let fits = need <= usable && ram_need <= ram_budget;
                if CUDA_CTX_OVERHEAD_BYTES + weights > usable {
                    notes.push("weights exceed VRAM".to_string());
                }
                if is_moe {
                    if let Some(n) = offload.missing_note() {
                        notes.push(n);
                    }
                }
                rows.push(PlanRow {
                    weight_quant: wq,
                    kv,
                    max_model_len: ctx,
                    offload: OffloadChoice::None,
                    vram_need: need,
                    vram_reserved: 0,
                    ram_need,
                    fits,
                    headroom_vram: usable as i64 - need as i64,
                    headroom_ram: ram_budget as i64 - ram_need as i64,
                    notes,
                });
                if is_moe && wq == WeightQuant::Native {
                    offload_rows.extend(offload.offload_rows(m, hw, req, &spec, ctx).into_iter().map(|mut r| {
                        r.kv = kv;
                        r
                    }));
                }
            }
        }
    }
    rows.extend(offload_rows);
    rows
}

/// KV preference: float first, then int8, then k8v4.
fn kv_rank(kv: KVCacheDType) -> u8 {
    match kv.quant_mode() {
        KvQuantMode::None => 0,
        KvQuantMode::Int8 => 1,
        KvQuantMode::K8V4 => 2,
    }
}

/// KV modes that passed the v1 KV quality gate (float: fp16/bf16/f32, and
/// int8). k8v4 is experimental (KVQ-04 partial): auto-fit never picks it on
/// its own (owner decision 2026-12-20).
pub fn kv_validated(kv: KVCacheDType) -> bool {
    match kv.quant_mode() {
        KvQuantMode::None | KvQuantMode::Int8 => kv != KVCacheDType::Fp8E4M3,
        KvQuantMode::K8V4 => false,
    }
}

/// Auto-fit choice among fitting rows with `max_model_len <= target_ctx` and a
/// validated KV mode ([`kv_validated`]): when no validated row fits at a
/// context, a shorter context wins, never an experimental KV mode.
/// Deterministic ranking (first key wins):
/// 1. no offload before expert offload;
/// 2. larger context (the largest <= min(target, max_position); rows are already clipped);
/// 3. at the same context: float KV, then int8 (then k8v4 under [`choose_for`]);
/// 4. native weights before runtime int8;
/// 5. fewer notes, then larger VRAM headroom, then input order.
pub fn choose(rows: &[PlanRow], target_ctx: usize) -> Option<&PlanRow> {
    choose_inner(rows, target_ctx, false)
}

/// [`choose`] for a request whose KV modes the user named. Experimental KV
/// rows are eligible only when the user asked for experimental modes alone
/// (`--kv k8v4`: auto-fit then fills only the other fields); otherwise
/// exactly [`choose`].
pub fn choose_for<'a>(rows: &'a [PlanRow], target_ctx: usize, kv_modes: &[KVCacheDType]) -> Option<&'a PlanRow> {
    choose_inner(rows, target_ctx, experimental_requested(kv_modes))
}

/// True when every requested KV mode is experimental (the user chose one explicitly).
pub fn experimental_requested(kv_modes: &[KVCacheDType]) -> bool {
    !kv_modes.is_empty() && kv_modes.iter().all(|k| !kv_validated(*k))
}

fn choose_inner(rows: &[PlanRow], target_ctx: usize, allow_experimental: bool) -> Option<&PlanRow> {
    rows.iter()
        .enumerate()
        .filter(|(_, r)| r.fits && r.max_model_len <= target_ctx && (allow_experimental || kv_validated(r.kv)))
        .min_by_key(|(i, r)| {
            (
                r.offload != OffloadChoice::None,
                std::cmp::Reverse(r.max_model_len),
                kv_rank(r.kv),
                r.weight_quant != WeightQuant::Native,
                r.notes.len(),
                std::cmp::Reverse(r.headroom_vram),
                *i,
            )
        })
        .map(|(_, r)| r)
}

/// Table label; experimental modes carry a `*` (see the table footer).
fn kv_label(kv: KVCacheDType, m: &ModelMeta) -> String {
    match kv.quant_mode() {
        KvQuantMode::None => format!("{:?}", kv.resolve(m.serving_dtype)).to_lowercase(),
        KvQuantMode::Int8 => "int8".into(),
        KvQuantMode::K8V4 => "k8v4*".into(),
    }
}

/// The `--kv-cache-dtype` flag value of a row's KV mode ("auto" for float).
pub fn kv_flag(kv: KVCacheDType) -> &'static str {
    match kv.quant_mode() {
        KvQuantMode::None => "auto",
        KvQuantMode::Int8 => "int8",
        KvQuantMode::K8V4 => "k8v4",
    }
}

/// One-line description of a row (the `Recommended (auto-fit):` line and the server's auto-fit log).
pub fn row_summary(r: &PlanRow) -> String {
    let off = match &r.offload {
        OffloadChoice::None => "offload none".to_string(),
        OffloadChoice::Experts { n_cpu_moe, cache_slots } => {
            format!("expert offload (n_cpu_moe {n_cpu_moe}, cache {cache_slots} slots)")
        }
    };
    format!(
        "weights {}, KV {}, ctx {}, {off}, VRAM {}, RAM {}",
        r.weight_quant.label(),
        kv_flag(r.kv),
        r.max_model_len,
        gib(r.vram_need),
        if r.ram_need == 0 { "-".to_string() } else { gib(r.ram_need) }
    )
}

/// The smallest VRAM need among rows with a computed need (for "nothing fits" errors).
pub fn smallest_need(rows: &[PlanRow]) -> Option<&PlanRow> {
    rows.iter().filter(|r| r.vram_need > 0).min_by_key(|r| (r.vram_need, r.ram_need))
}

/// Default auto-fit target context: `min(max_position, 32768)`.
pub fn default_target_ctx(m: &ModelMeta) -> usize {
    m.max_position.min(32768)
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
}

/// The `crabinfer plan` table (17-07's CLI prints it).
pub fn format_table(rows: &[PlanRow], hw: &HardwareInfo, m: &ModelMeta) -> String {
    use std::fmt::Write;
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let mut s = String::new();
    let _ = writeln!(s, "{}", hw.summary());
    let moe = match &m.moe {
        Some(x) => format!(
            ", {} experts top-{}; weights {}: experts {}, other {}",
            x.experts,
            x.top_k,
            gb(m.weight_bytes_total),
            gb(m.expert_bytes_total),
            gb(m.non_expert_bytes)
        ),
        None => format!("; weights {}", gb(m.weight_bytes_total)),
    };
    let _ = writeln!(
        s,
        "Model: {} ({:?}, {}, {} layers{moe}; max_position {})",
        m.id,
        m.arch,
        m.weight_format.label(),
        m.num_kv_layers,
        m.max_position
    );
    let _ = writeln!(s, " {:<8}{:<6}{:>8}  {:<20} {:>10}  {:>9}  {:<4}  notes", "weights", "KV", "ctx", "offload", "VRAM need", "RAM need", "fits");
    for r in rows {
        let off = match &r.offload {
            OffloadChoice::None => "none".to_string(),
            OffloadChoice::Experts { n_cpu_moe, cache_slots } => format!("experts (cpu {n_cpu_moe}, cache {cache_slots})"),
        };
        let vram = if r.vram_need == 0 { "-".to_string() } else { gib(r.vram_need) };
        let ram = if r.ram_need == 0 { "-".to_string() } else { gib(r.ram_need) };
        let _ = writeln!(
            s,
            " {:<8}{:<6}{:>8}  {:<20} {:>10}  {:>9}  {:<4}  {}",
            r.weight_quant.label(),
            kv_label(r.kv, m),
            r.max_model_len,
            off,
            vram,
            ram,
            if r.fits { "yes" } else { "no" },
            r.notes.join("; ")
        );
    }
    if rows.iter().any(|r| !kv_validated(r.kv)) {
        let _ = writeln!(
            s,
            " * experimental KV mode (did not pass the full v1 KV quality gate): listed for reference, never recommended by auto-fit; pass --kv k8v4 to use it"
        );
    }
    s
}

#[cfg(test)]
mod tests;
