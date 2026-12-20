//! Expert-offload rows for MoE models (17-07, OPS-05), sized only with
//! Phase 14's budget functions (`expert_offload::budget`): `plan_arena` for the
//! host arena, `plan_vram_cache` for the VRAM expert cache,
//! `gpu_memory::offload_kv_blocks` for the capped KV pool and
//! `offload_activation_reserve` / `prefill_activation_estimate` for activations.
//!
//! Per row: VRAM = context overhead + non-expert weights + KV + activations +
//! the free-VRAM floor + cache; RAM = the arena (every routed expert in Q4_0 on
//! the host, as the Phase 14 loader lays it out). One worker and a batch cap
//! (OFFL-09) always apply under offload.

use super::{HardwareInfo, ModelMeta, MoeMeta, OffloadBudget, OffloadChoice, PlanRequest, PlanRow, WeightQuant, CUDA_CTX_OVERHEAD_BYTES};
use crate::serving::expert_offload::budget::{
    self as eb, offload_activation_reserve, plan_arena, plan_vram_cache, prefill_activation_estimate, DEFAULT_VRAM_FLOOR,
};
use crate::serving::expert_offload::ExpertShape;
use crate::serving::gpu_memory::{activation_reserve, offload_kv_blocks};
use crate::serving::models::attention::sdpa_prefill_peak_bytes;
use crate::serving::quantization::{KVCacheDType, KvCacheSpec, KvQuantMode};

const MIB: u64 = 1 << 20;

/// Offload rows from Phase 14's budget functions.
pub struct Phase14OffloadBudget;

/// Bytes of one routed expert in the host arena and in a VRAM cache slot
/// (Q4_0, `ExpertShape::expert_bytes`); the stored size when the shape is
/// unknown or not Q4_0-aligned.
pub fn expert_slot_bytes(moe: &MoeMeta) -> u64 {
    match moe.expert_shape {
        Some((hidden, inter)) => {
            let s = ExpertShape { hidden, inter };
            match s.validate() {
                Ok(()) => s.expert_bytes() as u64,
                Err(_) => moe.expert_bytes,
            }
        }
        None => moe.expert_bytes,
    }
}

/// Host arena bytes: every routed expert of every MoE layer.
pub fn arena_bytes(moe: &MoeMeta) -> u64 {
    expert_slot_bytes(moe) * (moe.layers * moe.experts) as u64
}

/// The n_cpu_moe values a plan lists: {0, L/4, L/2, L}, deduplicated.
pub fn n_cpu_moe_grid(layers: usize) -> Vec<usize> {
    let mut v = vec![0, layers / 4, layers / 2, layers];
    v.sort_unstable();
    v.dedup();
    v
}

/// The VRAM terms of an offload row before the cache (shared by rows of one context).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadVramTerms {
    pub batch: usize,
    pub kv_blocks: usize,
    pub kv_bytes: u64,
    pub activations: u64,
    pub floor: u64,
    /// Free VRAM handed to `plan_vram_cache` (device free minus overhead, non-expert weights and KV).
    pub free_for_cache: u64,
}

pub fn vram_terms(m: &ModelMeta, hw: &HardwareInfo, req: &PlanRequest, kv: &KvCacheSpec, ctx: usize) -> OffloadVramTerms {
    let moe = m.moe.as_ref().expect("MoE model");
    let batch = req.max_num_seqs.min(req.offload_max_batch).max(1);
    let tokens = req.max_num_batched_tokens.min(req.offload_max_batched_tokens).max(1);
    let kv_blocks = offload_kv_blocks(batch, ctx, req.block_size);
    let kv_bytes = (kv_blocks * kv.bytes_per_block()) as u64;
    let (hidden, inter) = moe.expert_shape.unwrap_or((m.kv_cfg.hidden_size, m.kv_cfg.intermediate_size));
    let c = &m.kv_cfg;
    let estimate = prefill_activation_estimate(tokens, moe.top_k, inter, hidden)
        .max(sdpa_prefill_peak_bytes(c.num_heads, c.num_kv_heads, c.head_size, ctx) as u64);
    let (activations, _) = offload_activation_reserve(activation_reserve(c, tokens, batch, 1) as u64, estimate);
    let reserve = req.reserve_mib * MIB;
    let free_for_cache = hw.vram_free.saturating_sub(CUDA_CTX_OVERHEAD_BYTES + m.non_expert_bytes + kv_bytes);
    OffloadVramTerms { batch, kv_blocks, kv_bytes, activations, floor: DEFAULT_VRAM_FLOOR + reserve, free_for_cache }
}

impl OffloadBudget for Phase14OffloadBudget {
    fn offload_rows(&self, m: &ModelMeta, hw: &HardwareInfo, req: &PlanRequest, kv: &KvCacheSpec, ctx: usize) -> Vec<PlanRow> {
        let Some(moe) = m.moe.as_ref() else { return Vec::new() };
        let per_slot = expert_slot_bytes(moe);
        let arena = arena_bytes(moe);
        let t = vram_terms(m, hw, req, kv, ctx);
        let reserve = req.reserve_mib * MIB;
        let planned = plan_vram_cache(
            Some(t.free_for_cache),
            DEFAULT_VRAM_FLOOR,
            reserve,
            t.activations,
            eb::MARGIN,
            per_slot,
            None,
        );
        // RAM: the arena must fit the host budget (Phase 14 refuses otherwise),
        // and other consumers' pending reservations come off the top.
        let arena_plan = plan_arena(arena, &hw.ram, None, hw.ram_floor);
        let ram_budget = hw.ram_budget();
        let mut rows = Vec::new();
        for n_cpu in n_cpu_moe_grid(moe.layers) {
            let cap = (moe.layers - n_cpu) * moe.experts;
            let slots = planned.slots.min(cap);
            let cache = slots as u64 * per_slot;
            let need = CUDA_CTX_OVERHEAD_BYTES + m.non_expert_bytes + t.kv_bytes + t.activations + t.floor + cache;
            let mut notes = vec![format!("single worker, batch cap {}", t.batch)];
            notes.extend(planned.warnings.iter().cloned());
            if slots == 0 {
                notes.push("0 cache slots: every routed expert runs on the CPU".to_string());
            }
            let mut fits = planned.budget_bytes > 0 || cap == 0;
            if t.free_for_cache < t.floor + t.activations + eb::MARGIN {
                fits = false;
                notes.push("non-expert weights + KV + activations + floor exceed VRAM".to_string());
            }
            match &arena_plan {
                Ok(_) => {}
                Err(e) => {
                    fits = false;
                    notes.push(e.clone());
                }
            }
            if arena > ram_budget {
                fits = false;
                if hw.ram_reserved_elsewhere > 0 {
                    notes.push(format!(
                        "expert arena {:.1} GiB exceeds the RAM budget {:.1} GiB after {:.1} GiB reserved by other consumers",
                        arena as f64 / (1u64 << 30) as f64,
                        ram_budget as f64 / (1u64 << 30) as f64,
                        hw.ram_reserved_elsewhere as f64 / (1u64 << 30) as f64
                    ));
                }
            }
            rows.push(PlanRow {
                weight_quant: WeightQuant::Native,
                // plan() overwrites it with the exact KVCacheDType of the row.
                kv: match kv.mode {
                    KvQuantMode::None => KVCacheDType::Auto,
                    KvQuantMode::Int8 => KVCacheDType::Int8,
                    KvQuantMode::K8V4 => KVCacheDType::K8V4,
                },
                max_model_len: ctx,
                offload: OffloadChoice::Experts { n_cpu_moe: n_cpu, cache_slots: slots },
                vram_need: need,
                ram_need: arena,
                fits,
                headroom_vram: hw.vram_free as i64 - need as i64,
                headroom_ram: ram_budget as i64 - arena as i64,
                notes,
            });
        }
        rows
    }
}
