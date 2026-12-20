//! Expert-offload rows for MoE models (17-07, OPS-05), sized only with
//! Phase 14's budget functions (`expert_offload::budget`): `plan_arena` for the
//! host arena, `plan_vram_cache` for the VRAM expert cache,
//! `gpu_memory::offload_kv_blocks` for the capped KV pool and
//! `offload_activations` for activations; the cache is sized with
//! `plan_offload_cache`, the same call the server's `size_expert_cache` makes.
//!
//! Per row (17-07 re-fit): VRAM need = context overhead + resident non-expert
//! weights (the loader's VRAM diet: embed_tokens on the host, plus the measured
//! `OFFLOAD_STARTUP_OVERHEAD_BYTES`) + ring + KV +
//! cache, i.e. the process VRAM once serving. `vram_reserved` = activations +
//! floor + margin, kept free and not allocated. RAM = the arena (every routed
//! expert in Q4_0 on the host, as the Phase 14 loader lays it out). One worker
//! and a batch cap (OFFL-09) always apply under offload.

use super::{HardwareInfo, ModelMeta, MoeMeta, OffloadBudget, OffloadChoice, PlanRequest, PlanRow, WeightQuant, CUDA_CTX_OVERHEAD_BYTES};
use crate::serving::expert_offload::budget::{self as eb, plan_arena};
use crate::serving::expert_offload::ring::DEFAULT_RING_SLOTS;
use crate::serving::expert_offload::ExpertShape;
use crate::serving::gpu_memory::{activation_reserve, offload_kv_blocks};
use crate::serving::quantization::{KVCacheDType, KvCacheSpec, KvQuantMode};

const MIB: u64 = 1 << 20;

/// VRAM an expert-offload start holds when the server sizes the cache, beyond
/// [`CUDA_CTX_OVERHEAD_BYTES`] + the stored resident non-expert bytes + ring +
/// KV. Measured on the RTX 3060 Laptop with Qwen3-30B-A3B-GPTQ-Int4 (17-07
/// re-fit, docs/validation/autofit-3060-offload.md): the server's cache budget
/// of 446.1 MiB puts its free VRAM at sizing at 1662 MiB, 238 MiB below
/// `5788 - 192 - 1068.5 (non-expert minus embed_tokens) - 81 (ring) - 2544 (KV)`.
/// It is the device-side growth of the non-expert weights over their stored
/// bytes (F32 router and RoPE tables, Marlin scales next to the GPTQ ones,
/// allocator rounding) plus engine buffers live at that moment. Rounded up to
/// 16 MiB; counted as resident, so the row's VRAM need is an upper bound.
pub const OFFLOAD_STARTUP_OVERHEAD_BYTES: u64 = 240 << 20;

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
///
/// 17-07 re-fit (OPS-06): an offload row's `vram_need` is the VRAM the server
/// process holds once it is serving (what `nvidia-smi` shows for its PID):
/// context overhead + resident non-expert weights + ring + KV + cache. The
/// activation reserve, the floor and the margin are headroom the server keeps
/// free, not memory it allocates; they are `vram_reserved` of the row and
/// must fit next to the need. The load-time peak (raw GPTQ next to its Marlin
/// copy) is checked separately and is not part of the figure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadVramTerms {
    pub batch: usize,
    pub kv_blocks: usize,
    pub kv_bytes: u64,
    pub activations: u64,
    /// `budget::vram_floor` (256 MiB + `--vram-reserve-mib`).
    pub floor: u64,
    /// `budget::offload_kept_free`: activations + floor + margin.
    pub kept_free: u64,
    /// Non-expert weights resident in VRAM (`budget::offload_resident_non_expert`
    /// + [`OFFLOAD_STARTUP_OVERHEAD_BYTES`]).
    pub weights: u64,
    /// Load-time peak of the non-expert weights (`budget::offload_load_peak_non_expert`).
    pub weights_peak: u64,
    /// Transient prefill ring (`budget::offload_ring_bytes`), present while a
    /// cached layer is not fully resident.
    pub ring: u64,
    /// Free VRAM handed to `plan_offload_cache` when cached layers exist
    /// (device free minus overhead, resident weights, ring and KV), as the
    /// server measures it after the KV pool is allocated.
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
    let reserve = req.reserve_mib * MIB;
    let (activations, _) = eb::offload_activations(&eb::OffloadActivationInputs {
        budget_reserve: activation_reserve(c, tokens, batch, 1) as u64,
        batched_tokens: tokens,
        top_k: moe.top_k,
        hidden,
        inter,
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        head_size: c.head_size,
        max_model_len: ctx,
    });
    let stored = eb::offload_resident_non_expert(m.non_expert_bytes, m.embed_bytes, true, m.tied_embeddings);
    let cuda = !matches!(hw.device, super::PlanDevice::Cpu);
    let weights = stored + if cuda { OFFLOAD_STARTUP_OVERHEAD_BYTES } else { 0 };
    let weights_peak = eb::offload_load_peak_non_expert(stored, m.gptq_qweight_bytes, cuda);
    let ring = if cuda {
        eb::offload_ring_bytes(expert_slot_bytes(moe), moe.experts, DEFAULT_RING_SLOTS, req.offload_prefetch)
    } else {
        0
    };
    let free_for_cache = hw.vram_free.saturating_sub(CUDA_CTX_OVERHEAD_BYTES + weights + ring + kv_bytes);
    OffloadVramTerms {
        batch,
        kv_blocks,
        kv_bytes,
        activations,
        floor: eb::vram_floor(reserve),
        kept_free: eb::offload_kept_free(reserve, activations),
        weights,
        weights_peak,
        ring,
        free_for_cache,
    }
}

impl OffloadBudget for Phase14OffloadBudget {
    fn offload_rows(&self, m: &ModelMeta, hw: &HardwareInfo, req: &PlanRequest, kv: &KvCacheSpec, ctx: usize) -> Vec<PlanRow> {
        let Some(moe) = m.moe.as_ref() else { return Vec::new() };
        let per_slot = expert_slot_bytes(moe);
        let arena = arena_bytes(moe);
        let t = vram_terms(m, hw, req, kv, ctx);
        let reserve = req.reserve_mib * MIB;
        // The server's own cache sizing (crabinfer-server size_expert_cache).
        let planned = eb::plan_offload_cache(Some(t.free_for_cache), reserve, t.activations, per_slot, None);
        // RAM: the arena must fit the host budget (Phase 14 refuses otherwise),
        // and other consumers' pending reservations come off the top.
        let arena_plan = plan_arena(arena, &hw.ram, None, hw.ram_floor);
        let ram_budget = hw.ram_budget();
        let mut rows = Vec::new();
        for n_cpu in n_cpu_moe_grid(moe.layers) {
            let cap = (moe.layers - n_cpu) * moe.experts;
            let slots = planned.slots.min(cap);
            let cache = slots as u64 * per_slot;
            // The store drops the ring once every cached layer is fully resident
            // (and never builds one without cached layers).
            let ring = if cap > 0 && slots < cap { t.ring } else { 0 };
            let need = CUDA_CTX_OVERHEAD_BYTES + t.weights + ring + t.kv_bytes + cache;
            let mut notes = vec![format!("single worker, batch cap {}", t.batch)];
            notes.push(format!(
                "VRAM need is resident; keeps {:.0} MiB free (activations {:.0}, floor {:.0}, margin {:.0})",
                t.kept_free as f64 / MIB as f64,
                t.activations as f64 / MIB as f64,
                t.floor as f64 / MIB as f64,
                eb::MARGIN as f64 / MIB as f64
            ));
            notes.extend(planned.warnings.iter().cloned());
            if slots == 0 {
                notes.push("0 cache slots: every routed expert runs on the CPU".to_string());
            }
            let mut fits = planned.budget_bytes > 0 || cap == 0;
            if t.free_for_cache < t.kept_free {
                fits = false;
                notes.push("non-expert weights + KV + activations + floor exceed VRAM".to_string());
            }
            if CUDA_CTX_OVERHEAD_BYTES + t.weights_peak + t.ring > hw.vram_free {
                fits = false;
                notes.push(format!(
                    "load peak {:.0} MiB (raw GPTQ + Marlin copy before the release) exceeds free VRAM",
                    (CUDA_CTX_OVERHEAD_BYTES + t.weights_peak + t.ring) as f64 / MIB as f64
                ));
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
                vram_reserved: t.kept_free,
                ram_need: arena,
                fits,
                headroom_vram: hw.vram_free as i64 - (need + t.kept_free) as i64,
                headroom_ram: ram_budget as i64 - arena as i64,
                notes,
            });
        }
        rows
    }
}
