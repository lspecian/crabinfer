//! `OffloadedExperts`: the Phase 12 `ExpertExecutor` for offloaded MoE layers
//! (plan 14-04, OFFL-01/OFFL-04).
//!
//! Per layer call (correct, not yet fast; 14-06 adds the single pinned sync,
//! GPU/CPU overlap and prefill streaming):
//! 1. `plan.host()`: the one counted D2H of ids + weights; plus one read of x.
//! 2. Slot ids from the cache (`Cached`) or all misses (`CpuOnly`).
//! 3. CUDA hits: `run_slot_experts` over the layer's GPU slots (3 launches),
//!    summed over k, then `mark_layer_used`. Host backend hits: the CPU kernel on
//!    the cache's host slot blobs (counted as hits, not CPU misses).
//! 4. Misses: grouped by expert (ascending id, tokens in order) and computed on
//!    the CPU pool from the arena blobs.
//! 5. y = y_hit + y_cpu, `[T, H]` in `x.dtype()` on `x.device()`.

use std::collections::BTreeMap;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};

use super::cpu_pool::MissJob;
use super::{ExpertStore, LayerPlacement, LayerRecord};
use crate::serving::models::moe::{ExecutorKind, ExpertExecutor, RoutePlan};
use crate::serving::models::ForwardContext;

/// Above this many tokens a GPU hit GEMM uses the fork's WMMA prefill path
/// (activations converted to f16/bf16); at or below, the f32 MMVQ decode path.
pub const PREFILL_MIN_TOKENS: usize = 8;

fn err(m: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(m.into())
}

/// Executor of one offloaded MoE layer. Shares the store with every other layer
/// and with `clone_model()` clones; holds no stats sink (counts go to the store).
pub struct OffloadedExperts {
    store: Arc<ExpertStore>,
    moe_layer: usize,
}

impl OffloadedExperts {
    pub fn new(store: Arc<ExpertStore>, moe_layer: usize) -> Result<Self> {
        if moe_layer >= store.spec.moe_layers.len() {
            return Err(err(format!(
                "OffloadedExperts: MoE layer {moe_layer} out of range ({} MoE layers)",
                store.spec.moe_layers.len()
            )));
        }
        Ok(Self { store, moe_layer })
    }

    pub fn moe_layer(&self) -> usize {
        self.moe_layer
    }

    pub fn store(&self) -> &Arc<ExpertStore> {
        &self.store
    }
}

/// Assignments grouped by expert id (ascending), tokens in order.
fn group(ids: &[u32], w: &[f32], k: usize, keep: impl Fn(usize) -> bool) -> BTreeMap<u32, Vec<(u32, f32)>> {
    let mut m: BTreeMap<u32, Vec<(u32, f32)>> = BTreeMap::new();
    for (a, (&e, &wt)) in ids.iter().zip(w).enumerate() {
        if keep(a) {
            m.entry(e).or_default().push(((a / k) as u32, wt));
        }
    }
    m
}

impl ExpertExecutor for OffloadedExperts {
    fn kind(&self) -> ExecutorKind {
        ExecutorKind::Offloaded
    }

    fn device_bytes(&self) -> usize {
        let c = self.store.cache().read().unwrap_or_else(|e| e.into_inner());
        if c.is_gpu() {
            super::cache::VramExpertCache::bytes_for(c.shape(), c.capacity(self.moe_layer))
        } else {
            0
        }
    }

    fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, _ctx: &ForwardContext) -> Result<Tensor> {
        let store = &*self.store;
        let shape = store.spec.shape;
        let (t, hd) = x.dims2()?;
        let k = plan.top_k;
        if hd != shape.hidden {
            return Err(err(format!("OffloadedExperts: x hidden {hd} != expert hidden {}", shape.hidden)));
        }
        if plan.num_experts != store.spec.num_experts {
            return Err(err(format!(
                "OffloadedExperts: route over {} experts, store has {}",
                plan.num_experts, store.spec.num_experts
            )));
        }
        if t == 0 {
            return Tensor::zeros((0, hd), x.dtype(), x.device());
        }
        // (a) One counted D2H of ids + weights, one read of x.
        // TODO(14-06): one pinned D2H + one event for ids, weights and x.
        let h = plan.host()?;
        let xh: Vec<f32> = x.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
        let l = self.moe_layer;
        store.counters().record_assignments(l, &h.topk_ids);
        let placement = store.placement(l);

        let mut y_cpu = vec![0f32; t * hd];
        #[allow(unused_mut)]
        let mut y_gpu: Option<Tensor> = None;
        let (hits, misses, cpu_experts);
        {
            #[cfg(feature = "cuda")]
            let mut cache = store.cache().write().unwrap_or_else(|e| e.into_inner());
            #[cfg(not(feature = "cuda"))]
            let cache = store.cache().read().unwrap_or_else(|e| e.into_inner());
            // (b) Slot ids per assignment (-1 = miss).
            let (slot_ids, hit) = match placement {
                LayerPlacement::Cached => cache.build_slot_ids(l, &h.topk_ids),
                LayerPlacement::CpuOnly => (vec![-1; t * k], vec![false; t * k]),
            };
            hits = hit.iter().filter(|&&b| b).count();
            misses = t * k - hits;
            // (c) Misses grouped by expert, blobs from the arena.
            let miss_groups = group(&h.topk_ids, &h.topk_w, k, |a| !hit[a]);
            cpu_experts = miss_groups.len();
            let mut jobs: Vec<MissJob> = miss_groups
                .into_iter()
                .map(|(e, tokens)| MissJob { expert_id: e, blob: store.arena().expert(l, e as usize), tokens })
                .collect();

            // (d) Hits.
            if hits > 0 {
                if cache.is_gpu() {
                    #[cfg(feature = "cuda")]
                    {
                        let w: Vec<f32> =
                            h.topk_w.iter().zip(&hit).map(|(&w, &is_hit)| if is_hit { w } else { 0.0 }).collect();
                        let w = Tensor::from_vec(w, t * k, x.device())?;
                        let is_prefill = t > PREFILL_MIN_TOKENS;
                        let dt = if x.dtype() == DType::BF16 { DType::BF16 } else { DType::F16 };
                        let r = super::cache::run_slot_experts(&cache, l, x, &slot_ids, &w, k, is_prefill, dt)?;
                        y_gpu = Some(r.reshape((t, k, hd))?.sum(1)?);
                        cache.mark_layer_used(l)?;
                    }
                } else {
                    // Host backend: hit and miss experts are disjoint, so one pool
                    // call over both (ascending expert id) stays deterministic.
                    for (e, tokens) in group(&h.topk_ids, &h.topk_w, k, |a| hit[a]) {
                        let slot = slot_ids[tokens_first_assignment(&h.topk_ids, &hit, e)] as u32;
                        let blob = cache
                            .host_slot(l, slot)
                            .ok_or_else(|| err(format!("OffloadedExperts: layer {l} slot {slot} has no host blob")))?;
                        jobs.push(MissJob { expert_id: e, blob, tokens });
                    }
                    jobs.sort_by_key(|j| j.expert_id);
                }
            }
            // (e) CPU pool (host-backend hits included). Blocking; after the GPU enqueue.
            // TODO(14-06): ring-stream prefill misses to the GPU instead of the CPU.
            if !jobs.is_empty() {
                store.pool().run_misses(&shape, &jobs, &xh, &mut y_cpu);
            }
        }

        // (f) Combine to [T, H] in x.dtype.
        let y = if misses > 0 || y_gpu.is_none() {
            let cpu = Tensor::from_vec(y_cpu, (t, hd), x.device())?;
            match y_gpu {
                Some(g) => (g + cpu)?,
                None => cpu,
            }
        } else {
            y_gpu.expect("checked")
        };
        // (g) Counters.
        store.counters().record_layer(
            l,
            LayerRecord {
                hits: hits as u64,
                misses: misses as u64,
                cpu_experts: cpu_experts as u64,
                cpu_token_rows: misses as u64,
                pcie_bytes: 0,
            },
        );
        y.to_dtype(x.dtype())
    }
}

/// Index of the first hit assignment of expert `e` (its slot id is shared by all).
fn tokens_first_assignment(ids: &[u32], hit: &[bool], e: u32) -> usize {
    ids.iter().zip(hit).position(|(&i, &h)| h && i == e).expect("expert has a hit assignment")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::expert_offload::OffloadConfig;
    use crate::serving::host_ram::{HostRamAccountant, HostRamConsumer};
    use crate::serving::models::moe::ExecutorChoice;
    use crate::serving::models::{GraphCapture, ModelRunner};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::{
        load_model_from_safetensors_with_moe_choice, load_model_from_safetensors_with_options, LoadOptions,
    };
    use crate::serving::testing::offload_fixtures::run::{greedy, parity, random_ids, teacher_forced};
    use crate::serving::testing::offload_fixtures::{write_offload_fixture, OffloadFixture, OffloadFixtureInfo};
    use crate::serving::testing::tiny_moe::VOCAB;
    use std::path::Path;

    const SEQ: usize = 64;

    fn fixture(f: OffloadFixture) -> (tempfile::TempDir, OffloadFixtureInfo) {
        let d = tempfile::tempdir().unwrap();
        let info = write_offload_fixture(d.path(), f).unwrap();
        (d, info)
    }

    fn cfg(slots: usize) -> OffloadConfig {
        OffloadConfig { cache_slots_per_layer: Some(slots), cpu_threads: Some(2), ..Default::default() }
    }

    fn load_offloaded(dir: &Path, dev: &Device, c: OffloadConfig) -> Box<dyn ModelRunner> {
        load_model_from_safetensors_with_options(
            dir,
            dev,
            QuantizationMethod::None,
            None,
            DType::F32,
            &LoadOptions { offload: Some(c), ..Default::default() },
        )
        .unwrap()
    }

    /// Phase 12's non-offloaded GPTQ path on the same checkpoint (Auto).
    fn load_reference(dir: &Path, dev: &Device) -> Box<dyn ModelRunner> {
        load_model_from_safetensors_with_moe_choice(
            dir,
            dev,
            QuantizationMethod::None,
            None,
            DType::F32,
            Some(ExecutorChoice::Auto),
        )
        .unwrap()
    }

    fn check_parity(name: &str, reference: &[Vec<f32>], got: &[Vec<f32>]) -> (f64, f64) {
        let (top1, kl, max_abs) = parity(reference, got);
        eprintln!("{name}: top-1 {top1:.4} over {} positions, mean KL {kl:.3e}, max |dlogit| {max_abs:.3e}", got.len());
        assert!(top1 >= 0.95, "{name}: top-1 agreement {top1} < 0.95");
        assert!(kl <= 0.01, "{name}: mean KL {kl} > 0.01");
        (top1, kl)
    }

    #[test]
    fn offload_loads_no_device_experts() {
        let (d, info) = fixture(OffloadFixture::Default);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(0));
        let loaded = crate::serving::safetensors_loader::last_loaded_weight_devices();
        assert!(!loaded.is_empty());
        assert!(
            loaded.iter().all(|(n, _)| !n.contains(".mlp.experts.")),
            "no routed-expert tensor may enter the weights map"
        );
        assert!(loaded.iter().any(|(n, _)| n == "model.layers.0.mlp.gate.weight"), "router is a normal weight");
        let store = m.expert_store().expect("offloaded model exposes its store");
        let eb = info.expert_shape.expert_bytes() as u64;
        let p = &info.params;
        let rep = store.report();
        assert_eq!(rep.arena_bytes, (p.num_layers * p.num_experts) as u64 * eb, "one chunk, no padding");
        assert_eq!(rep.cache_bytes, 0);
        assert_eq!(rep.cache_slots, vec![0; p.num_layers]);
        assert_eq!(rep.pinned_bytes, 0, "CPU device pins nothing");
        assert_eq!(store.spec.moe_layers, vec![0, 1, 2]);
        // Clones share the store.
        let c = m.clone_model();
        assert!(Arc::ptr_eq(&c.expert_store().unwrap(), &store));
    }

    #[test]
    fn executor_kind() {
        let (d, _) = fixture(OffloadFixture::Default);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(4));
        assert_eq!(m.moe_executor_kinds(), vec![ExecutorKind::Offloaded; 3]);
        match m.graph_capture() {
            GraphCapture::Unsupported(r) => assert!(r.contains("expert offload"), "{r}"),
            GraphCapture::Supported => panic!("offloaded MoE must run eager"),
        }
        let reference = load_reference(d.path(), &Device::Cpu);
        assert!(reference.expert_store().is_none());
    }

    #[test]
    fn offload_parity_cpu() {
        let (d, _) = fixture(OffloadFixture::Default);
        let ids = random_ids(0x0FF1_0AD1, SEQ, VOCAB);
        let want = teacher_forced(load_reference(d.path(), &Device::Cpu).as_ref(), &Device::Cpu, &ids);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(0));
        let got = teacher_forced(m.as_ref(), &Device::Cpu, &ids);
        check_parity("offload_parity_cpu (0 slots)", &want, &got);
        let s = m.expert_store().unwrap().stats();
        assert_eq!(s.hits, 0);
        assert_eq!(s.misses, (SEQ * 4 * 3) as u64, "T x k x MoE layers, all misses");
        assert_eq!(s.cpu_token_rows, s.misses);
        assert!(s.cpu_experts > 0 && s.cpu_experts <= 3 * 16);
    }

    #[test]
    fn offload_parity_slots_cpu() {
        let (d, info) = fixture(OffloadFixture::Default);
        let ids = random_ids(0x0FF1_0AD2, SEQ, VOCAB);
        let want = teacher_forced(load_reference(d.path(), &Device::Cpu).as_ref(), &Device::Cpu, &ids);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(6));
        let store = m.expert_store().unwrap();
        assert_eq!(store.report().cache_slots, vec![6; 3]);
        assert_eq!(store.report().cache_bytes, 3 * 6 * info.expert_shape.expert_bytes() as u64);
        let got = teacher_forced(m.as_ref(), &Device::Cpu, &ids);
        check_parity("offload_parity_slots_cpu (6 slots, host backend)", &want, &got);
        let s = store.stats();
        assert!(s.hits > 0 && s.misses > 0, "{s:?}");
        assert_eq!(s.hits + s.misses, (SEQ * info.params.top_k * 3) as u64);
        // Hits are exactly the assignments to resident experts 0..6.
        let resident_hits: u64 = (0..3).map(|l| store.counters().assignments(l)[..6].iter().sum::<u64>()).sum();
        assert_eq!(s.hits, resident_hits);
        // Host-backend hits run the same kernel on byte-identical slot copies, so the
        // split between hits and misses cannot change a single bit.
        let all_miss = teacher_forced(load_offloaded(d.path(), &Device::Cpu, cfg(0)).as_ref(), &Device::Cpu, &ids);
        assert_eq!(got, all_miss, "6 host slots vs 0 slots must be bit-identical");
    }

    #[test]
    fn n_cpu_moe_effect() {
        let (d, info) = fixture(OffloadFixture::Default);
        let e = info.params.num_experts;
        let eb = info.expert_shape.expert_bytes() as u64;
        let all = load_offloaded(d.path(), &Device::Cpu, cfg(e));
        let m = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { n_cpu_moe: 2, ..cfg(e) });
        let store = m.expert_store().unwrap();
        let rep = store.report();
        assert_eq!(rep.cache_slots, vec![0, 0, e]);
        assert_eq!(rep.cache_bytes, e as u64 * eb, "(moe_layers - 2) x E experts");
        assert!(rep.cache_bytes < all.expert_store().unwrap().report().cache_bytes);
        let ids = random_ids(0x0FF1_0AD3, 32, VOCAB);
        let _ = teacher_forced(m.as_ref(), &Device::Cpu, &ids);
        let c = store.counters();
        for l in 0..2 {
            let assigned: u64 = c.assignments(l).iter().sum();
            assert_eq!(assigned, (32 * info.params.top_k) as u64);
            assert_eq!(c.layer(l), (0, assigned), "CPU-only layer {l}: every assignment is a miss");
        }
        let assigned2: u64 = c.assignments(2).iter().sum();
        assert_eq!(c.layer(2), (assigned2, 0), "fully cached layer: every assignment hits");
    }

    #[test]
    fn deterministic_repeat() {
        let (d, _) = fixture(OffloadFixture::Default);
        let prompt = random_ids(0x0FF1_0AD4, 12, VOCAB);
        let a = load_offloaded(d.path(), &Device::Cpu, cfg(6));
        let g1 = greedy(a.as_ref(), &Device::Cpu, &prompt, 16);
        let g2 = greedy(a.as_ref(), &Device::Cpu, &prompt, 16);
        let b = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { cpu_threads: Some(3), ..cfg(6) });
        let g3 = greedy(b.as_ref(), &Device::Cpu, &prompt, 16);
        assert_eq!(g1.len(), 16);
        assert_eq!(g1, g2, "same model, two runs");
        assert_eq!(g1, g3, "fresh load, different pool size");
        let reference = greedy(load_reference(d.path(), &Device::Cpu).as_ref(), &Device::Cpu, &prompt, 16);
        let same = g1.iter().zip(&reference).filter(|(a, b)| a == b).count();
        eprintln!("deterministic_repeat: offload {g1:?}\n  reference {reference:?} ({same}/16 equal)");
    }

    /// The relabelled skew sends >= 85% of assignments to the high ids, never to 0.
    #[test]
    fn fixture_skewed_high() {
        let (d, info) = fixture(OffloadFixture::Skewed);
        let k = info.params.top_k;
        assert_eq!(k, 2);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(0));
        let ids = random_ids(0x0FF1_0AD5, SEQ, VOCAB);
        let _ = teacher_forced(m.as_ref(), &Device::Cpu, &ids);
        let c = m.expert_store().unwrap().counters().clone_counts();
        let mut hot = 0u64;
        let mut total = 0u64;
        for (l, counts) in c.iter().enumerate() {
            assert_eq!(counts[0], 0, "layer {l}: relabelled cold expert 0 was selected");
            total += counts.iter().sum::<u64>();
            hot += info.hot_experts.iter().map(|&e| counts[e as usize]).sum::<u64>();
        }
        assert_eq!(total, (SEQ * k * info.params.num_layers) as u64);
        let share = hot as f64 / total as f64;
        eprintln!("fixture_skewed_high: hot share {share:.3} ({hot}/{total}), per layer {c:?}");
        assert!(share >= 0.85, "hot share {share}");
    }

    #[test]
    fn offload_refusals() {
        // Dense (non-GPTQ) MoE checkpoint.
        let d = tempfile::tempdir().unwrap();
        crate::serving::testing::tiny_qwen_moe::write_tiny_qwen_moe(
            d.path(),
            &crate::serving::testing::tiny_qwen_moe::qwen3_moe_params(),
        )
        .unwrap();
        let opts = LoadOptions { offload: Some(cfg(0)), ..Default::default() };
        let e = load_model_from_safetensors_with_options(d.path(), &Device::Cpu, QuantizationMethod::None, None, DType::F32, &opts)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("expert offload") && e.contains("GPTQ"), "{e}");
        // Asymmetric GPTQ config.
        let (g, _) = fixture(OffloadFixture::Default);
        let qc = g.path().join("quantize_config.json");
        let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&qc).unwrap()).unwrap();
        v["sym"] = false.into();
        std::fs::write(&qc, v.to_string()).unwrap();
        let e = load_model_from_safetensors_with_options(g.path(), &Device::Cpu, QuantizationMethod::None, None, DType::F32, &opts)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("asymmetric"), "{e}");
    }

    /// 16-10 hook: an injected accountant holds the arena reservation; global() is untouched.
    #[test]
    fn offload_reserves_injected() {
        let (d, _) = fixture(OffloadFixture::Default);
        let probe: crate::serving::host_ram::RamProbe = Arc::new(|| crate::serving::host_ram::HostRamInfo {
            mem_total: 128 << 30,
            mem_available: 64 << 30,
            cgroup_max: None,
            cgroup_current: None,
            memlock_soft: None,
        });
        let acct = HostRamAccountant::shared_with_probe(0, None, probe);
        let m = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { host_ram: Some(Arc::clone(&acct)), ..cfg(2) });
        let arena = m.expert_store().unwrap().report().arena_bytes;
        assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), arena);
        drop(m);
        assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), 0, "dropping the model releases the arena");
    }

    // ─── CUDA (child process: moe_gemm_gguf initializes cudart, 12-03 dev. 2) ───

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_offload_gpu_suite() {
        crate::serving::expert_offload::cache::gpu_test_util::run_child_suite(
            "expert_offload::offloaded::tests::cuda_offload_parity",
            1,
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_offload_gpu_suite"]
    fn cuda_offload_parity() {
        use crate::serving::gpu_memory::query_gpu_memory_info;
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        let (d, info) = fixture(OffloadFixture::Default);
        let ids = random_ids(0x0FF1_0AD6, SEQ, VOCAB);
        let reference = load_reference(d.path(), &dev);
        let want = teacher_forced(reference.as_ref(), &dev, &ids);
        drop(reference);

        // Non-expert bytes as loaded (F32 upper bound: 2x the F16/I32 file bytes).
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(d.path().join("model.safetensors")).unwrap() };
        let non_expert: u64 = st
            .tensors()
            .iter()
            .filter(|(n, _)| !n.contains(".mlp.experts."))
            .map(|(_, v)| v.data().len() as u64 * 2)
            .sum();
        dev.synchronize().unwrap();
        let before = query_gpu_memory_info().unwrap().used_bytes as i64;
        let m = load_offloaded(d.path(), &dev, cfg(6));
        dev.synchronize().unwrap();
        let after = query_gpu_memory_info().unwrap().used_bytes as i64;
        let store = m.expert_store().unwrap();
        let rep = store.report();
        assert!(store.cache().read().unwrap().is_gpu());
        assert_eq!(rep.cache_bytes, 3 * 6 * info.expert_shape.expert_bytes() as u64);
        let bound = non_expert as i64 + rep.cache_bytes as i64 + (64 << 20);
        let expert_disk: u64 = st.tensors().iter().filter(|(n, _)| n.contains(".mlp.experts.")).map(|(_, v)| v.data().len() as u64).sum();
        eprintln!(
            "cuda_offload_parity: VRAM delta {:.1} MiB (bound {:.1} MiB; non-expert {:.2} MiB, cache {:.2} MiB, experts on disk {:.2} MiB); pinned {} B",
            (after - before) as f64 / 1048576.0,
            bound as f64 / 1048576.0,
            non_expert as f64 / 1048576.0,
            rep.cache_bytes as f64 / 1048576.0,
            expert_disk as f64 / 1048576.0,
            rep.pinned_bytes,
        );
        assert!(after - before < bound, "VRAM delta {} >= {bound}", after - before);
        assert_eq!(rep.pinned_bytes, rep.arena_bytes, "small arena fully pinned on CUDA");

        let got = teacher_forced(m.as_ref(), &dev, &ids);
        check_parity("cuda_offload_parity (6 GPU slots, prefill)", &want, &got);
        let s = store.stats();
        assert!(s.hits > 0 && s.misses > 0, "{s:?}");
        // Decode path (MMVQ, T=1) against the CPU offload path on the same prompt.
        let prompt = &ids[..12];
        let g_gpu = greedy(m.as_ref(), &dev, prompt, 8);
        let g_gpu2 = greedy(m.as_ref(), &dev, prompt, 8);
        let cpu = load_offloaded(d.path(), &Device::Cpu, cfg(6));
        let g_cpu = greedy(cpu.as_ref(), &Device::Cpu, prompt, 8);
        let same = g_gpu.iter().zip(&g_cpu).filter(|(a, b)| a == b).count();
        eprintln!("cuda_offload_parity: greedy gpu {g_gpu:?} / repeat {g_gpu2:?} / cpu {g_cpu:?} ({same}/8 equal)");
        assert_eq!(g_gpu, g_gpu2, "GPU decode repeat");
    }
}
