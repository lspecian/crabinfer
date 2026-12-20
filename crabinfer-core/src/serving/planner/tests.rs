//! plan() / choose() on fixed hardware and ModelMeta literals (no files).

use super::*;
use crate::serving::models::ModelConfig;
use crate::serving::safetensors_loader::ModelArchitecture;
use candle_core::DType;

#[allow(clippy::too_many_arguments)]
fn cfg(hidden: usize, inter: usize, heads: usize, kv: usize, layers: usize, head: usize, vocab: usize, max: usize) -> ModelConfig {
    ModelConfig {
        hidden_size: hidden,
        intermediate_size: inter,
        num_heads: heads,
        num_kv_heads: kv,
        num_layers: layers,
        head_size: head,
        vocab_size: vocab,
        rms_norm_eps: 1e-6,
        rope_theta: 1e6,
        rope_dim: head,
        max_seq_len: max,
    }
}

fn dense(id: &str, kv_cfg: ModelConfig, weights: u64, fmt: WeightFormat) -> ModelMeta {
    ModelMeta {
        id: id.into(),
        arch: ModelArchitecture::Qwen2,
        num_kv_layers: kv_cfg.num_layers,
        max_position: kv_cfg.max_seq_len,
        kv_cfg,
        weight_bytes_total: weights,
        expert_bytes_total: 0,
        non_expert_bytes: weights,
        embed_bytes: 0,
        tied_embeddings: true,
        gptq_qweight_bytes: 0,
        moe: None,
        weight_format: fmt,
        serving_dtype: DType::BF16,
        supports_quantized_kv: true,
    }
}

/// Qwen2.5-0.5B-like.
fn dense_05b() -> ModelMeta {
    dense("dense-0.5b", cfg(896, 4864, 14, 2, 24, 64, 151936, 32768), 990_000_000, WeightFormat::BF16)
}

/// Qwen2.5-7B-GPTQ-like.
fn dense_7b_gptq() -> ModelMeta {
    dense("dense-7b-gptq", cfg(3584, 18944, 28, 4, 28, 128, 152064, 32768), 4_200_000_000, WeightFormat::Gptq)
}

/// Qwen3-30B-A3B-like: experts 15.2 GB, other 1.9 GB.
fn moe_30b_a3b() -> ModelMeta {
    let kv_cfg = cfg(2048, 6144, 32, 4, 48, 128, 151936, 40960);
    ModelMeta {
        id: "moe-30b-a3b".into(),
        arch: ModelArchitecture::Qwen3Moe,
        num_kv_layers: 48,
        max_position: 40960,
        kv_cfg,
        weight_bytes_total: 17_100_000_000,
        expert_bytes_total: 15_200_000_000,
        non_expert_bytes: 1_900_000_000,
        embed_bytes: 151936 * 2048 * 2,
        tied_embeddings: false,
        gptq_qweight_bytes: 432 << 20,
        moe: Some(MoeMeta { layers: 48, experts: 128, top_k: 8, expert_bytes: 15_200_000_000 / (48 * 128), expert_shape: Some((2048, 768)) }),
        weight_format: WeightFormat::Gptq,
        serving_dtype: DType::BF16,
        supports_quantized_kv: true,
    }
}

fn mla_tiny() -> ModelMeta {
    let mut m = dense("mla-tiny", cfg(64, 128, 4, 4, 3, 16, 128, 1024), 2_000_000, WeightFormat::F32);
    m.arch = ModelArchitecture::DeepSeekV2;
    m.supports_quantized_kv = false;
    m
}

fn hw6() -> HardwareInfo {
    HardwareInfo::fixed(6144, 30720)
}

fn best_ctx(rows: &[PlanRow], kv: KVCacheDType) -> usize {
    rows.iter()
        .filter(|r| r.fits && r.kv == kv && r.weight_quant == WeightQuant::Native && r.offload == OffloadChoice::None)
        .map(|r| r.max_model_len)
        .max()
        .unwrap_or(0)
}

#[test]
fn dense_small_fits() {
    let m = dense_05b();
    let req = PlanRequest::default();
    let rows = plan(&m, &hw6(), &req, &NoOffload);
    let row = rows
        .iter()
        .find(|r| r.kv == KVCacheDType::Auto && r.max_model_len == 32768 && r.weight_quant == WeightQuant::Native)
        .expect("bf16 row at 32768");
    assert!(row.fits, "{row:?}");
    // Recompute from the same pub fns the server uses.
    let spec = KvCacheSpec::new(KVCacheDType::Auto, DType::BF16, &m.kv_cfg, m.num_kv_layers, 16).unwrap();
    let blocks = 32768usize.div_ceil(16);
    let want = CUDA_CTX_OVERHEAD_BYTES
        + m.weight_bytes_total
        + activation_reserve(&m.kv_cfg, req.max_num_batched_tokens, req.max_num_seqs, req.workers) as u64
        + (blocks * spec.bytes_per_block()) as u64;
    assert_eq!(row.vram_need, want);
    assert_eq!(row.headroom_vram, usable_vram(&hw6(), &req) as i64 - want as i64);
    // Contexts above max_position (65536, 131072) are dropped.
    assert!(rows.iter().all(|r| r.max_model_len <= 32768));
    assert_eq!(choose(&rows, 32768).unwrap().max_model_len, 32768);
    assert_eq!(choose(&rows, 32768).unwrap().kv, KVCacheDType::Auto);
}

#[test]
fn kv_modes_ordered() {
    // ~6.9 GiB: the 7B GPTQ weights + activation reserve leave ~1 GB for KV.
    // (Was 8 GiB while the reserve sized logits for all 2048 batched tokens,
    // ~1.15 GiB more than the 64 sampled rows it sizes now.)
    let m = dense_7b_gptq();
    let rows = plan(&m, &HardwareInfo::fixed(7040, 30720), &PlanRequest::default(), &NoOffload);
    let (fp, i8, k84) = (best_ctx(&rows, KVCacheDType::Auto), best_ctx(&rows, KVCacheDType::Int8), best_ctx(&rows, KVCacheDType::K8V4));
    assert!(fp > 0, "fp16/bf16 fits at some context");
    assert!(i8 as f64 >= 1.8 * fp as f64, "int8 {i8} vs float {fp}");
    assert!(k84 >= i8 && i8 >= fp, "monotonic: {k84} >= {i8} >= {fp}");
    // GPTQ checkpoints get no runtime-int8 rows.
    assert!(rows.iter().all(|r| r.weight_quant == WeightQuant::Native));
    // The chosen row at 32K is the largest context a validated KV mode fits
    // (int8), never k8v4 even where k8v4 fits a longer context.
    let c = choose(&rows, 32768).unwrap();
    assert_eq!((c.max_model_len, c.kv), (i8.min(32768), KVCacheDType::Int8));
    assert!(rows.iter().filter(|r| r.kv == KVCacheDType::K8V4).all(|r| !std::ptr::eq(r, c)));
}

struct OneExpertsRow;
impl OffloadBudget for OneExpertsRow {
    fn offload_rows(&self, _m: &ModelMeta, _hw: &HardwareInfo, _req: &PlanRequest, _kv: &KvCacheSpec, ctx: usize) -> Vec<PlanRow> {
        if ctx != 16384 {
            return Vec::new();
        }
        vec![PlanRow {
            weight_quant: WeightQuant::Native,
            kv: KVCacheDType::Int8,
            max_model_len: ctx,
            offload: OffloadChoice::Experts { n_cpu_moe: 48, cache_slots: 412 },
            vram_need: 5 << 30,
            vram_reserved: 0,
            ram_need: 19 << 30,
            fits: true,
            headroom_vram: 1,
            headroom_ram: 1,
            notes: vec!["stub".into()],
        }]
    }
}

#[test]
fn moe_needs_offload() {
    let m = moe_30b_a3b();
    let rows = plan(&m, &hw6(), &PlanRequest::default(), &NoOffload);
    assert!(!rows.is_empty());
    for r in &rows {
        assert!(!r.fits, "{r:?}");
        assert!(r.notes.iter().any(|n| n.contains("weights exceed VRAM")), "{r:?}");
        assert!(r.notes.iter().any(|n| n.contains("Phase 14")), "{r:?}");
    }
    assert!(choose(&rows, 32768).is_none());

    let rows = plan(&m, &hw6(), &PlanRequest::default(), &OneExpertsRow);
    let c = choose(&rows, 32768).expect("offload row chosen");
    assert_eq!(c.offload, OffloadChoice::Experts { n_cpu_moe: 48, cache_slots: 412 });
    assert!(rows.iter().filter(|r| r.offload == OffloadChoice::None).all(|r| !r.notes.iter().any(|n| n.contains("Phase 14"))));
}

#[test]
fn mla_skips_quant_kv() {
    let rows = plan(&mla_tiny(), &hw6(), &PlanRequest::default(), &NoOffload);
    for r in rows.iter().filter(|r| r.kv != KVCacheDType::Auto) {
        assert!(!r.fits);
        assert!(r.notes.iter().any(|n| n.contains("not supported") && n.contains("MLA")), "{r:?}");
    }
    assert!(rows.iter().any(|r| r.kv == KVCacheDType::Auto && r.fits));
}

#[test]
fn refusals_become_notes() {
    let m = dense("head16", cfg(64, 128, 4, 2, 2, 16, 128, 4096), 1_000_000, WeightFormat::BF16);
    let rows = plan(&m, &hw6(), &PlanRequest::default(), &NoOffload);
    let k84: Vec<_> = rows.iter().filter(|r| r.kv == KVCacheDType::K8V4).collect();
    assert!(!k84.is_empty());
    for r in k84 {
        assert!(!r.fits);
        assert!(r.notes.iter().any(|n| n.contains("head_size % 32")), "{r:?}");
    }
    // int8 accepts head 16.
    assert!(rows.iter().any(|r| r.kv == KVCacheDType::Int8 && r.fits));
    // fp8 is refused by KvCacheSpec too.
    let req = PlanRequest { kv_modes: vec![KVCacheDType::Fp8E4M3], ..PlanRequest::default() };
    assert!(plan(&m, &hw6(), &req, &NoOffload).iter().all(|r| !r.fits && !r.notes.is_empty()));
}

fn row(kv: KVCacheDType, ctx: usize, offload: bool, notes: usize, headroom: i64) -> PlanRow {
    PlanRow {
        weight_quant: WeightQuant::Native,
        kv,
        max_model_len: ctx,
        offload: if offload { OffloadChoice::Experts { n_cpu_moe: 1, cache_slots: 1 } } else { OffloadChoice::None },
        vram_need: 1,
        vram_reserved: 0,
        ram_need: 0,
        fits: true,
        headroom_vram: headroom,
        headroom_ram: 0,
        notes: vec!["n".to_string(); notes],
    }
}

#[test]
fn choose_ranking() {
    use KVCacheDType::*;
    // 1. no offload beats offload even at a smaller context.
    let rows = vec![row(Auto, 32768, true, 0, 0), row(Auto, 8192, false, 0, 0)];
    assert_eq!(choose(&rows, 32768).unwrap().max_model_len, 8192);
    // 2. larger context wins over KV preference.
    let rows = vec![row(Auto, 8192, false, 0, 0), row(Int8, 16384, false, 0, 0)];
    assert_eq!(choose(&rows, 32768).unwrap().kv, Int8);
    // ...but never above the target.
    assert_eq!(choose(&rows, 8192).unwrap().kv, Auto);
    // 3. same context: float > int8; k8v4 is never chosen on its own.
    let rows = vec![row(K8V4, 16384, false, 0, 0), row(Int8, 16384, false, 0, 0), row(BF16, 16384, false, 0, 0)];
    assert_eq!(choose(&rows, 16384).unwrap().kv, BF16);
    let rows = vec![row(K8V4, 16384, false, 0, 0), row(Int8, 16384, false, 0, 0)];
    assert_eq!(choose(&rows, 16384).unwrap().kv, Int8);
    // Ties: fewer notes, then larger headroom, then input order.
    let rows = vec![row(Int8, 4096, false, 2, 100), row(Int8, 4096, false, 1, 0)];
    assert_eq!(choose(&rows, 4096).unwrap().notes.len(), 1);
    let rows = vec![row(Int8, 4096, false, 0, 5), row(Int8, 4096, false, 0, 50)];
    assert_eq!(choose(&rows, 4096).unwrap().headroom_vram, 50);
    let rows = vec![row(Int8, 4096, false, 0, 5), row(Int8, 4096, false, 0, 5)];
    assert!(std::ptr::eq(choose(&rows, 4096).unwrap(), &rows[0]));
    // All unfit -> None.
    let mut rows = vec![row(Auto, 4096, false, 0, 0)];
    rows[0].fits = false;
    assert!(choose(&rows, 4096).is_none());
    assert!(choose(&[], 4096).is_none());
}

#[test]
fn context_clip() {
    let mut m = dense_05b();
    m.max_position = 20000;
    m.kv_cfg.max_seq_len = 20000;
    let rows = plan(&m, &hw6(), &PlanRequest::default(), &NoOffload);
    let mut ctxs: Vec<usize> = rows.iter().map(|r| r.max_model_len).collect();
    ctxs.sort_unstable();
    ctxs.dedup();
    assert_eq!(ctxs, vec![4096, 8192, 16384, 20000]);
    let clipped: Vec<_> = rows.iter().filter(|r| r.max_model_len == 20000).collect();
    assert!(clipped.iter().all(|r| r.notes.iter().any(|n| n.contains("clipped to max_position 20000"))));
    // max_position already on the grid: nothing added, but the dropped contexts are noted on it.
    let rows = plan(&dense_05b(), &hw6(), &PlanRequest::default(), &NoOffload);
    assert!(rows.iter().filter(|r| r.max_model_len == 32768).all(|r| r.notes.iter().any(|n| n.contains("clipped"))));
    let req = PlanRequest { contexts: vec![4096, 8192], ..PlanRequest::default() };
    assert!(plan(&dense_05b(), &hw6(), &req, &NoOffload).iter().all(|r| !r.notes.iter().any(|n| n.contains("clipped"))));
}

#[test]
fn weight_quant_int8_runtime() {
    let m = dense_05b();
    let rows = plan(&m, &hw6(), &PlanRequest::default(), &NoOffload);
    let native = rows.iter().find(|r| r.weight_quant == WeightQuant::Native && r.kv == KVCacheDType::Auto && r.max_model_len == 4096).unwrap();
    let int8 = rows.iter().find(|r| r.weight_quant == WeightQuant::Int8Runtime && r.kv == KVCacheDType::Auto && r.max_model_len == 4096).unwrap();
    assert_eq!(native.vram_need - int8.vram_need, m.weight_bytes_total - m.weight_bytes_total / 2);
    assert!(int8.notes.iter().any(|n| n == "estimate: runtime int8 halves linear weights"));
    // Native wins the tie at the same context and KV.
    assert_eq!(choose(&rows, 4096).unwrap().weight_quant, WeightQuant::Native);
    // Quantized checkpoints never get Int8Runtime rows.
    let rows = plan(&dense_7b_gptq(), &hw6(), &PlanRequest::default(), &NoOffload);
    assert!(rows.iter().all(|r| r.weight_quant == WeightQuant::Native));
}

#[test]
fn used_vram_and_reserve_reduce_headroom() {
    let m = dense_05b();
    let mut hw = hw6();
    let base = plan(&m, &hw, &PlanRequest::default(), &NoOffload);
    hw.vram_free -= 1 << 30; // another process uses 1 GiB
    let req = PlanRequest { reserve_mib: 512, ..PlanRequest::default() };
    let rows = plan(&m, &hw, &req, &NoOffload);
    assert_eq!(rows[0].vram_need, base[0].vram_need + (512 << 20));
    assert_eq!(rows[0].headroom_vram, base[0].headroom_vram - (1 << 30) - (512 << 20));
}

#[test]
fn format_table_layout() {
    let m = moe_30b_a3b();
    let hw = hw6();
    let rows = plan(&m, &hw, &PlanRequest::default(), &OneExpertsRow);
    let t = format_table(&rows, &hw, &m);
    let lines: Vec<&str> = t.lines().collect();
    assert!(lines[0].starts_with("Hardware: fixed (sm_86) VRAM 6144 MiB"), "{t}");
    assert!(lines[1].contains("moe-30b-a3b") && lines[1].contains("128 experts top-8"), "{t}");
    assert!(lines[2].contains("KV") && lines[2].contains("VRAM need") && lines[2].contains("fits"), "{t}");
    // + the footer that explains the experimental `k8v4*` rows.
    assert_eq!(lines.len(), 3 + rows.len() + 1);
    assert!(lines.last().unwrap().contains("experimental KV mode"), "{t}");
    assert!(t.contains("k8v4*"), "{t}");
    assert!(t.contains("experts (cpu 48, cache 412)"));
    assert!(t.contains("bf16") && t.contains("int8") && t.contains("weights exceed VRAM"));
}

// ─── 17-07: Phase 14 offload rows ─────────────────────────────────────────

fn offload_rows_of(m: &ModelMeta, hw: &HardwareInfo) -> Vec<PlanRow> {
    plan(m, hw, &PlanRequest::default(), &Phase14OffloadBudget)
        .into_iter()
        .filter(|r| r.offload != OffloadChoice::None)
        .collect()
}

#[test]
fn offload_rows_moe() {
    use crate::serving::expert_offload::budget as eb;
    let m = moe_30b_a3b();
    let hw = hw6();
    let rows = offload_rows_of(&m, &hw);
    assert!(!rows.is_empty());
    let fit = rows
        .iter()
        .find(|r| r.fits && matches!(r.offload, OffloadChoice::Experts { cache_slots, .. } if cache_slots > 0))
        .expect("a fitting offload row with cache slots");
    // RAM need is Phase 14's arena reservation for the experts (Q4_0, ExpertShape::expert_bytes).
    let per_slot = crate::serving::expert_offload::ExpertShape { hidden: 2048, inter: 768 }.expert_bytes() as u64;
    assert_eq!(per_slot, 2_654_208);
    let arena = eb::plan_arena(per_slot * 48 * 128, &hw.ram, None, hw.ram_floor).unwrap();
    assert_eq!(fit.ram_need, arena.arena_bytes);
    // Cache slots are plan_vram_cache's for the same inputs.
    let req = PlanRequest::default();
    let spec = KvCacheSpec::new(fit.kv, m.serving_dtype, &m.kv_cfg, m.num_kv_layers, req.block_size).unwrap();
    let t = offload::vram_terms(&m, &hw, &req, &spec, fit.max_model_len);
    let planned = eb::plan_vram_cache(Some(t.free_for_cache), eb::DEFAULT_VRAM_FLOOR, 0, t.activations, eb::MARGIN, per_slot, None);
    assert_eq!(planned, eb::plan_offload_cache(Some(t.free_for_cache), 0, t.activations, per_slot, None));
    let OffloadChoice::Experts { n_cpu_moe, cache_slots } = fit.offload.clone() else { unreachable!() };
    assert_eq!(cache_slots, planned.slots.min((48 - n_cpu_moe) * 128));
    assert_eq!(t.batch, 4);
    assert_eq!(t.kv_blocks, crate::serving::gpu_memory::offload_kv_blocks(4, fit.max_model_len, 16));
    assert!(fit.notes.iter().any(|n| n.contains("single worker, batch cap 4")), "{:?}", fit.notes);
    // n_cpu_moe grid {0, 12, 24, 48}; all-CPU rows have 0 slots.
    let grid: std::collections::BTreeSet<usize> = rows
        .iter()
        .map(|r| match r.offload {
            OffloadChoice::Experts { n_cpu_moe, .. } => n_cpu_moe,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(grid.into_iter().collect::<Vec<_>>(), vec![0, 12, 24, 48]);
    assert!(rows.iter().all(|r| match r.offload {
        OffloadChoice::Experts { n_cpu_moe: 48, cache_slots } => cache_slots == 0,
        _ => true,
    }));
    // choose() at 16K picks an offload row (no-offload rows cannot hold 17 GB of weights).
    let all = plan(&m, &hw, &PlanRequest::default(), &Phase14OffloadBudget);
    let c = choose(&all, 16384).expect("a choice");
    assert!(matches!(c.offload, OffloadChoice::Experts { .. }), "{c:?}");
    // VRAM need = overhead + resident non-expert + ring + KV + cache (resident
    // process VRAM); activations + floor + margin are kept free on top.
    let OffloadChoice::Experts { cache_slots, n_cpu_moe } = c.offload.clone() else { unreachable!() };
    let spec = KvCacheSpec::new(c.kv, m.serving_dtype, &m.kv_cfg, m.num_kv_layers, 16).unwrap();
    let t = offload::vram_terms(&m, &hw, &req, &spec, c.max_model_len);
    let ring = if cache_slots < (48 - n_cpu_moe) * 128 { t.ring } else { 0 };
    assert_eq!(
        t.weights,
        m.non_expert_bytes - m.embed_bytes + m.gptq_qweight_bytes + offload::OFFLOAD_WEIGHTS_OVERHEAD_BYTES,
        "embed_tokens stays on the host; the raw GPTQ bytes stay in the CUDA pool"
    );
    assert_eq!(c.vram_need, CUDA_CTX_OVERHEAD_BYTES + t.weights + ring + t.kv_bytes + cache_slots as u64 * per_slot);
    assert_eq!(c.vram_reserved, t.activations + t.floor + eb::MARGIN);
    assert!(c.vram_need + c.vram_reserved <= hw.vram_free);
    assert_eq!(c.headroom_vram, hw.vram_free as i64 - (c.vram_need + c.vram_reserved) as i64);
    assert!(c.headroom_vram >= 0 && (c.headroom_vram as u64) < per_slot + eb::MARGIN, "the cache takes the rest");
}

#[test]
fn offload_rows_dense() {
    assert!(offload_rows_of(&dense_05b(), &hw6()).is_empty());
    assert!(offload_rows_of(&dense_7b_gptq(), &hw6()).is_empty());
}

#[test]
fn ram_budget_used() {
    let m = moe_30b_a3b();
    let mut hw = hw6();
    assert!(offload_rows_of(&m, &hw).iter().any(|r| r.fits));
    hw.ram_reserved_elsewhere = 20 << 30;
    let rows = offload_rows_of(&m, &hw);
    assert!(rows.iter().all(|r| !r.fits), "20 GiB reserved elsewhere leaves no room for a 16 GB arena");
    assert!(rows.iter().all(|r| r.notes.iter().any(|n| n.contains("reserved by other consumers"))), "{:?}", rows[0].notes);
    // Not enough RAM at all: Phase 14's plan_arena refusal becomes a note.
    let small = HardwareInfo::fixed(6144, 8192);
    let rows = offload_rows_of(&m, &small);
    assert!(rows.iter().all(|r| !r.fits));
    assert!(rows[0].notes.iter().any(|n| n.contains("exceeds host RAM budget")), "{:?}", rows[0].notes);
}

// ─── 17-07 re-fit: validated KV modes only (owner decision 2026-12-20) ────

#[test]
fn never_picks_experimental_kv() {
    use KVCacheDType::*;
    assert!(kv_validated(Auto) && kv_validated(F16) && kv_validated(BF16) && kv_validated(Int8));
    assert!(!kv_validated(K8V4) && !kv_validated(Fp8E4M3));
    // k8v4 fits 16K, int8 only 8K: a shorter validated context wins.
    let rows = vec![row(K8V4, 16384, false, 0, 0), row(Int8, 8192, false, 0, 0), row(BF16, 4096, false, 0, 0)];
    let c = choose(&rows, 32768).unwrap();
    assert_eq!((c.kv, c.max_model_len), (Int8, 8192));
    // The default request lists every mode: still validated only.
    let defaults = PlanRequest::default().kv_modes;
    assert!(defaults.contains(&K8V4));
    assert_eq!(choose_for(&rows, 32768, &defaults).unwrap().kv, Int8);
    assert_eq!(choose_for(&rows, 32768, &[Auto, K8V4]).unwrap().kv, Int8);
    // Only k8v4 fits: nothing is recommended.
    let only = vec![row(K8V4, 4096, false, 0, 0), row(K8V4, 16384, true, 0, 0)];
    assert!(choose(&only, 32768).is_none());
    assert!(choose_for(&only, 32768, &defaults).is_none());
    // An explicit --kv k8v4 (the only requested mode) is honoured.
    assert!(experimental_requested(&[K8V4]) && !experimental_requested(&[K8V4, Int8]) && !experimental_requested(&[]));
    assert_eq!(choose_for(&only, 32768, &[K8V4]).unwrap().max_model_len, 4096);
    assert_eq!(choose_for(&rows, 32768, &[K8V4]).unwrap().kv, K8V4);
}

#[test]
fn moe_offload_never_k8v4() {
    // The 17-07 30B row: auto-fit picked k8v4 offload at 16K; it must take a
    // validated mode (at a shorter context when that is all that fits).
    let m = moe_30b_a3b();
    let hw = hw6();
    let rows = plan(&m, &hw, &PlanRequest::default(), &Phase14OffloadBudget);
    let c = choose(&rows, 32768).expect("an offload row");
    assert!(kv_validated(c.kv), "{c:?}");
    assert!(matches!(c.offload, OffloadChoice::Experts { .. }));
    // The table lists k8v4 rows, marked experimental.
    let t = format_table(&rows, &hw, &m);
    assert!(t.contains("k8v4*") && t.contains("never recommended by auto-fit"), "{t}");
    // With --kv k8v4 alone the k8v4 row is recommended.
    let req = PlanRequest { kv_modes: vec![KVCacheDType::K8V4], ..PlanRequest::default() };
    let rows = plan(&m, &hw, &req, &Phase14OffloadBudget);
    assert_eq!(choose_for(&rows, 32768, &req.kv_modes).unwrap().kv, KVCacheDType::K8V4);
    assert!(choose(&rows, 32768).is_none());
}

// ─── 17-07 re-fit: offload rows pinned to the server's budget functions ──

/// Qwen3-30B-A3B-GPTQ-Int4 as `ModelMeta::read` sees it (byte counts from its
/// safetensors headers: non-expert 1662.15 MiB, embed_tokens BF16 593.5 MiB,
/// attention qweight 432 MiB, untied lm_head).
fn qwen3_30b_gptq() -> ModelMeta {
    let mut m = moe_30b_a3b();
    m.weight_bytes_total = 16_924_176_384;
    m.expert_bytes_total = 15_181_283_328;
    m.non_expert_bytes = 1_742_893_056;
    m.embed_bytes = 622_329_856;
    m.tied_embeddings = false;
    m.gptq_qweight_bytes = 452_984_832;
    m.moe = Some(MoeMeta { layers: 48, experts: 128, top_k: 8, expert_bytes: 15_181_283_328 / (48 * 128), expert_shape: Some((2048, 768)) });
    m
}

/// Two recorded 3060 starts of the 30B (docs/validation/autofit-3060-offload.md),
/// 5788 MiB free: the 17-07 run (k8v4, 16384) and the re-fit run (bf16, 8192).
/// Per start: (kv, ctx, kv blocks, bytes/block, activations MiB, server cache
/// budget MiB, server slots, measured PID MiB after one chat).
const RECORDED_30B: [(KVCacheDType, usize, usize, usize, u64, f64, usize, u64); 2] = [
    (KVCacheDType::K8V4, 16384, 4096, 651_264, 896, 446.1, 176, 4398),
    (KVCacheDType::Auto, 8192, 2048, 1_572_864, 448, 126.1, 49, 4878),
];

/// Every term the server logged at those starts comes out of the same budget
/// functions; the planner's slots never exceed the server's and its VRAM
/// need is within the OPS-06 tolerance of the measurement.
#[test]
fn offload_row_pins_server_budget_30b() {
    use crate::serving::expert_offload::budget as eb;
    const MIB: u64 = 1 << 20;
    let m = qwen3_30b_gptq();
    let mut hw = HardwareInfo::fixed(5804, 30720);
    hw.vram_free = 6_069_157_888; // 5788 MiB, the planner's input on both runs
    let per_slot = offload::expert_slot_bytes(m.moe.as_ref().unwrap());
    for (kv, ctx, blocks, bpb, act_mib, server_budget_mib, server_slots, measured_mib) in RECORDED_30B {
        let req = PlanRequest { kv_modes: vec![kv], contexts: vec![ctx], ..PlanRequest::default() };
        let spec = KvCacheSpec::new(kv, m.serving_dtype, &m.kv_cfg, m.num_kv_layers, 16).unwrap();
        let t = offload::vram_terms(&m, &hw, &req, &spec, ctx);
        // Server log: "KV cache: N blocks ... bytes/block".
        assert_eq!((t.kv_blocks, spec.bytes_per_block()), (blocks, bpb), "{kv:?}");
        // Server log: "offload prefill activation estimate X MiB ... reserving the estimate".
        assert_eq!(t.activations, act_mib * MIB, "{kv:?}");
        // Server log: "ring 32 slots (81.0 MiB)"; floor 256 MiB, margin 64 MiB.
        assert_eq!(t.ring, 32 * per_slot);
        assert_eq!((t.floor, t.kept_free), (256 * MIB, (act_mib + 256 + 64) * MIB));
        // Budget table: 1613.0 MiB non-expert = stored - embed_tokens + raw GPTQ
        // (kept by the CUDA pool) + 112.4 MiB device growth.
        assert_eq!(t.weights, m.non_expert_bytes - m.embed_bytes + m.gptq_qweight_bytes + offload::OFFLOAD_WEIGHTS_OVERHEAD_BYTES);
        assert!(t.weights.abs_diff(1613 * MIB) <= 16 * MIB, "{} MiB", t.weights / MIB);
        // The server's sizing call on the free VRAM it measured (budget + kept
        // free) gives its slots: one function on both sides.
        let server_free0 = (server_budget_mib * MIB as f64) as u64 + t.kept_free;
        assert_eq!(eb::plan_offload_cache(Some(server_free0), 0, t.activations, per_slot, None).slots, server_slots);
        // The planner's row is that function on its own free estimate.
        let rows: Vec<PlanRow> = plan(&m, &hw, &req, &Phase14OffloadBudget)
            .into_iter()
            .filter(|r| matches!(r.offload, OffloadChoice::Experts { n_cpu_moe: 0, .. }))
            .collect();
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        assert!(r.fits, "{r:?}");
        let planned = eb::plan_offload_cache(Some(t.free_for_cache), 0, t.activations, per_slot, None);
        let OffloadChoice::Experts { cache_slots, .. } = r.offload else { unreachable!() };
        assert_eq!(cache_slots, planned.slots);
        assert!(cache_slots > 0 && cache_slots <= server_slots, "planner {cache_slots} vs server {server_slots} slots");
        assert_eq!(r.vram_need, CUDA_CTX_OVERHEAD_BYTES + t.weights + t.ring + t.kv_bytes + cache_slots as u64 * per_slot);
        // Measured PID VRAM after one chat; OPS-06 tolerance max(15%, 300 MiB);
        // the prediction is an upper bound.
        let measured = measured_mib * MIB;
        let tol = ((measured as f64 * 0.15) as u64).max(300 * MIB);
        assert!(r.vram_need >= measured && r.vram_need - measured <= tol, "{kv:?}: predicted {} MiB vs measured {measured_mib} MiB", r.vram_need / MIB);
    }
}

/// Small fixture: every offload-row term is the budget function of the meta.
#[test]
fn offload_row_pins_budget_small() {
    use crate::serving::expert_offload::budget as eb;
    let kv_cfg = cfg(256, 512, 4, 2, 4, 64, 1000, 4096);
    let moe = MoeMeta { layers: 4, experts: 8, top_k: 2, expert_bytes: 0, expert_shape: Some((256, 128)) };
    let per_slot = offload::expert_slot_bytes(&moe);
    let m = ModelMeta {
        id: "tiny-moe".into(),
        arch: ModelArchitecture::Qwen3Moe,
        num_kv_layers: 4,
        max_position: 4096,
        kv_cfg,
        weight_bytes_total: 64 << 20,
        expert_bytes_total: per_slot * 32,
        non_expert_bytes: (64 << 20) - per_slot * 32,
        embed_bytes: 1000 * 256 * 2,
        tied_embeddings: false,
        gptq_qweight_bytes: 0,
        moe: Some(moe.clone()),
        weight_format: WeightFormat::BF16,
        serving_dtype: DType::BF16,
        supports_quantized_kv: true,
    };
    let hw = HardwareInfo::fixed(2048, 8192);
    let req = PlanRequest { contexts: vec![4096], kv_modes: vec![KVCacheDType::Auto], reserve_mib: 32, ..PlanRequest::default() };
    let spec = KvCacheSpec::new(KVCacheDType::Auto, m.serving_dtype, &m.kv_cfg, 4, 16).unwrap();
    let t = offload::vram_terms(&m, &hw, &req, &spec, 4096);
    let overhead = offload::OFFLOAD_WEIGHTS_OVERHEAD_BYTES;
    assert_eq!(t.weights, eb::offload_resident_non_expert(m.non_expert_bytes, m.embed_bytes, true, false, 0, true) + overhead);
    assert_eq!(t.weights, m.non_expert_bytes - m.embed_bytes + overhead);
    assert_eq!(t.floor, eb::vram_floor(32 << 20));
    assert_eq!(t.ring, eb::offload_ring_bytes(per_slot, 8, crate::serving::expert_offload::ring::DEFAULT_RING_SLOTS, false));
    // 8 experts: the prefill halves are capped at 2 x E = 16 slots.
    assert_eq!(t.ring, 16 * per_slot);
    let rows: Vec<PlanRow> = plan(&m, &hw, &req, &Phase14OffloadBudget).into_iter().filter(|r| r.offload != OffloadChoice::None).collect();
    for r in &rows {
        let OffloadChoice::Experts { n_cpu_moe, cache_slots } = r.offload else { unreachable!() };
        let cap = (4 - n_cpu_moe) * 8;
        let planned = eb::plan_offload_cache(Some(t.free_for_cache), 32 << 20, t.activations, per_slot, None);
        assert_eq!(cache_slots, planned.slots.min(cap));
        // 2 GB holds every expert: full layers drop the ring.
        let ring = if cap > 0 && cache_slots < cap { t.ring } else { 0 };
        assert_eq!(ring, 0, "{r:?}");
        assert_eq!(r.vram_need, CUDA_CTX_OVERHEAD_BYTES + t.weights + t.kv_bytes + cache_slots as u64 * per_slot);
        assert_eq!(r.vram_reserved, eb::offload_kept_free(32 << 20, t.activations));
    }
    // Tied embeddings: the lm_head needs a device copy, so nothing is saved.
    let mut tied = m.clone();
    tied.tied_embeddings = true;
    assert_eq!(offload::vram_terms(&tied, &hw, &req, &spec, 4096).weights, m.non_expert_bytes + overhead);
    // Prefetch adds two partitions of MAX_PREFETCH_CUDA slots.
    let pf = PlanRequest { offload_prefetch: true, ..req.clone() };
    let tp = offload::vram_terms(&m, &hw, &pf, &spec, 4096);
    assert_eq!(tp.ring, t.ring + 2 * crate::serving::expert_offload::prefetch::MAX_PREFETCH_CUDA as u64 * per_slot);
}
