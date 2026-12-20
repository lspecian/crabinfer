//! `OffloadedExperts`: the Phase 12 `ExpertExecutor` for offloaded MoE layers
//! (plans 14-04 / 14-06, OFFL-01/02/04/08).
//!
//! Per layer call on CUDA (14-06, Pattern 2: one host wait per layer):
//! a. Enqueue one pinned D2H of topk ids, topk weights and x (f32) on S0.
//! b. Record an event and synchronize it: THE host wait (`debug_syncs`).
//! c. Host planning: slot ids (cache hits), prefill ring split (tau), CPU jobs.
//! d. Routing H2D from pinned staging, hit GEMMs over the slot cache,
//!    `mark_layer_used`; in prefill, ring batches (stage on S1, GEMM on S0).
//! e. Record `hits_done`; the layer overlapped if it is not complete yet.
//! f. CPU misses on the pool, concurrent with the GPU work.
//! g. y_cpu H2D from pinned staging on S0, added to the GPU sum.
//!
//! The cache write lock is held for the whole layer (mark_layer_used must follow
//! the hit GEMMs with no install in between). The host backend (non-CUDA) keeps
//! the simple path: hits run the CPU kernel on the host slot blobs, misses on the
//! pool, one pool call over both (bit-identical to all-miss).

use std::collections::BTreeMap;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};

use super::cpu_pool::MissJob;
use super::{ExpertStore, LayerPlacement, LayerRecord};
use crate::serving::models::moe::{ExecutorKind, ExpertExecutor, RoutePlan};
use crate::serving::models::ForwardContext;

/// Above this many tokens a GPU hit GEMM uses the fork's WMMA prefill path
/// (activations converted to f16/bf16); at or below, the f32 MMVQ decode path.
/// Only when [`WMMA_PREFILL`] is on.
pub const PREFILL_MIN_TOKENS: usize = 8;

/// Use the fork's WMMA GGUF prefill kernel (`moe_gemm_gguf_prefill_kernel`,
/// candle-kernels/src/moe/moe_wmma_gguf.cu) for GPU hit GEMMs above
/// [`PREFILL_MIN_TOKENS`]. 14-06 found a shared-memory race in that kernel (no
/// `__syncthreads()` between the WMMA loop of K step `k` and the A-tile load of
/// step `k + 1`; ring prefill logits differed run to run by up to 2.3). The fork
/// now has the barrier, so this is on; set it to false to force the MMVQ path.
pub const WMMA_PREFILL: bool = true;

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

/// Per-token count of `true` entries in a `[T*k]` mask.
fn per_token(mask: &[bool], k: usize) -> Vec<u16> {
    mask.chunks(k).map(|c| c.iter().filter(|&&b| b).count() as u16).collect()
}

/// Feed the expert profile and write the layer's routing to `--dump-routing`: decode rows (1-token
/// segments, or every row of an all-decode step) and prefill rows as separate
/// records of the same (step, layer).
fn dump_routing(store: &ExpertStore, step: u64, layer: usize, off: usize, ids: &[u32], k: usize, ctx: &ForwardContext) {
    if ctx.is_all_decode {
        store.observe_profile(layer, ids, &[]);
        store.observe_adapt(layer, ids, &[]);
        if let Some(d) = store.routing_dump() {
            d.write(step, layer, false, ids, k);
        }
        return;
    }
    let qsl = ctx.query_start_loc;
    let (mut dec, mut pre) = (Vec::new(), Vec::new());
    for (i, row) in ids.chunks(k).enumerate() {
        let r = off + i;
        let is_decode = qsl.windows(2).find(|w| w[0] <= r && r < w[1]).is_some_and(|w| w[1] - w[0] == 1);
        if is_decode { dec.extend_from_slice(row) } else { pre.extend_from_slice(row) }
    }
    // Expert profile (OFFL-05): decode 1.0, prefill 0.1.
    store.observe_profile(layer, &dec, &pre);
    store.observe_adapt(layer, &dec, &pre);
    let Some(d) = store.routing_dump() else { return };
    d.write(step, layer, false, &dec, k);
    d.write(step, layer, true, &pre, k);
}

/// Everything a layer call reports back to the store.
struct LayerOutcome {
    y: Tensor,
    record: LayerRecord,
    per_token_hits: Vec<u16>,
    overlapped: bool,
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

    fn run(&self, _layer_idx: usize, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext) -> Result<Tensor> {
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
        let l = self.moe_layer;
        let (off, step) = {
            let mut b = store.step_buffer().lock().unwrap_or_else(|e| e.into_inner());
            let off = b.begin(l, t);
            (off, b.forward)
        };
        if l == 0 {
            store.counters().record_tokens(t as u64);
        }
        let prefill = !ctx.is_all_decode;
        #[cfg(feature = "cuda")]
        let out = if x.device().is_cuda() {
            self.run_cuda(x, plan, ctx, prefill, off, step)?
        } else {
            self.run_host(x, plan, ctx, off, step)?
        };
        #[cfg(not(feature = "cuda"))]
        let out = {
            let _ = prefill;
            self.run_host(x, plan, ctx, off, step)?
        };
        store.counters().record_layer(l, out.record);
        if out.overlapped {
            store.counters().record_overlap();
        }
        store
            .step_buffer()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .add(off, &out.per_token_hits, k as u16);
        out.y.to_dtype(x.dtype())
    }
}

impl OffloadedExperts {
    /// Host backend (and any non-CUDA device): one host read, CPU kernel for hits
    /// (host slots) and misses (arena) in one pool call.
    fn run_host(&self, x: &Tensor, plan: &RoutePlan, ctx: &ForwardContext, off: usize, step: u64) -> Result<LayerOutcome> {
        let store = &*self.store;
        let shape = store.spec.shape;
        let (t, hd) = x.dims2()?;
        let k = plan.top_k;
        let l = self.moe_layer;
        // The one host read of the layer (ids + weights + x).
        let h = plan.host()?;
        let xh: Vec<f32> = x.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
        store.count_sync();
        store.counters().record_assignments(l, &h.topk_ids);
        dump_routing(store, step, l, off, &h.topk_ids, k, ctx);

        let cache = store.cache().read().unwrap_or_else(|e| e.into_inner());
        let (slot_ids, mut hit) = match store.placement(l) {
            LayerPlacement::Cached => cache.build_slot_ids(l, &h.topk_ids),
            LayerPlacement::CpuOnly => (vec![-1; t * k], vec![false; t * k]),
        };
        // 14-08 prefetch: assignments that miss the cache but hit the host
        // ring's prefetch partition for this layer (staged at layer l - 1).
        let mut ring_guard = store.host_ring().lock().unwrap_or_else(|e| e.into_inner());
        let pf_layer = ring_guard.as_ref().and_then(|r| r.prefetched(l));
        let mut pf_hit = vec![false; t * k];
        let mut pf_used = 0u64;
        if let (Some(r), Some(pl)) = (ring_guard.as_ref(), pf_layer) {
            let mut used = vec![false; store.spec.num_experts];
            for (a, &e) in h.topk_ids.iter().enumerate() {
                if !hit[a] && r.cache().slot_of(pl, e).is_some() {
                    pf_hit[a] = true;
                    used[e as usize] = true;
                }
            }
            pf_used = used.iter().filter(|&&u| u).count() as u64;
        }
        let hits = hit.iter().filter(|&&b| b).count() + pf_hit.iter().filter(|&&b| b).count();
        let misses = t * k - hits;
        let miss_groups = group(&h.topk_ids, &h.topk_w, k, |a| !hit[a] && !pf_hit[a]);
        let cpu_experts = miss_groups.len();
        let cpu_rows = miss_groups.values().map(|v| v.len()).sum::<usize>();
        let mut jobs: Vec<MissJob> = miss_groups
            .into_iter()
            .map(|(e, tokens)| MissJob { expert_id: e, blob: store.arena().expert(l, e as usize), tokens })
            .collect();
        for (e, tokens) in group(&h.topk_ids, &h.topk_w, k, |a| hit[a]) {
            let slot = slot_ids[first_hit(&h.topk_ids, &hit, e)] as u32;
            let blob = cache
                .host_slot(l, slot)
                .ok_or_else(|| err(format!("OffloadedExperts: layer {l} slot {slot} has no host blob")))?;
            jobs.push(MissJob { expert_id: e, blob, tokens });
        }
        if let (Some(r), Some(pl)) = (ring_guard.as_ref(), pf_layer) {
            for (e, tokens) in group(&h.topk_ids, &h.topk_w, k, |a| pf_hit[a]) {
                let slot = r.cache().slot_of(pl, e).expect("prefetched expert has a ring slot");
                let blob = r
                    .cache()
                    .host_slot(pl, slot)
                    .ok_or_else(|| err(format!("OffloadedExperts: ring layer {pl} slot {slot} has no host blob")))?;
                jobs.push(MissJob { expert_id: e, blob, tokens });
            }
        }
        jobs.sort_by_key(|j| j.expert_id);
        let mut y = vec![0f32; t * hd];
        if !jobs.is_empty() {
            store.pool().run_misses(&shape, &jobs, &xh, &mut y);
        }
        drop(jobs);
        // Predict layer l + 1 and stage its experts (memcpy) for the next call.
        let mut issued = 0u64;
        if let Some(r) = ring_guard.as_mut() {
            r.release_prefetch(l)?;
            let backend = super::adapt::SlotBackendKind::Host;
            if let Some(pred) = super::prefetch::NextLayerPredictor::for_layer(store, &cache, l, ctx.is_all_decode, backend) {
                let logits: Vec<f32> = pred.logits(x)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1()?;
                let e_total = store.spec.num_experts;
                let resident: Vec<bool> = (0..e_total as u32).map(|e| cache.slot_of(pred.target, e).is_some()).collect();
                let mut chosen = pred.predict(&logits, e_total, k, &resident, &[]);
                chosen.truncate(r.prefetch_slots());
                if !chosen.is_empty() {
                    let srcs: Vec<_> = chosen.iter().map(|&e| (e, store.arena().expert(pred.target, e as usize))).collect();
                    r.stage_prefetch(pred.target, &srcs)?;
                    issued = chosen.len() as u64;
                }
            }
        }
        drop(ring_guard);
        if issued > 0 || pf_used > 0 {
            store.counters().record_prefetch(issued, pf_used);
        }
        for (a, p) in pf_hit.iter().enumerate() {
            hit[a] |= *p;
        }
        drop(cache);
        Ok(LayerOutcome {
            y: Tensor::from_vec(y, (t, hd), x.device())?,
            record: LayerRecord {
                hits: hits as u64,
                misses: misses as u64,
                cpu_experts: cpu_experts as u64,
                cpu_token_rows: cpu_rows as u64,
                pcie_bytes: 0,
            },
            per_token_hits: per_token(&hit, k),
            overlapped: false,
        })
    }
}

/// Index of the first hit assignment of expert `e` (its slot id is shared by all).
fn first_hit(ids: &[u32], hit: &[bool], e: u32) -> usize {
    ids.iter().zip(hit).position(|(&i, &h)| h && i == e).expect("expert has a hit assignment")
}

// ─── CUDA: pinned staging, single sync, overlap, ring ─────────────────────

#[cfg(feature = "cuda")]
pub use cuda_impl::{run_probe, GpuState};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use crate::serving::expert_offload::cache::{run_slot_experts_routed, SlotRouting};
    use crate::serving::expert_offload::ring::TransientRing;
    use crate::serving::expert_offload::stats::{self, OffloadProbe};
    use crate::serving::expert_offload::{arena::HostExpertArena, cpu_pool::ExpertCpuPool, loader, ExpertShape};
    use crate::serving::models::moe::fresh;
    use candle_core::cuda_backend::cudarc::driver::{sys, CudaEvent, CudaStream};

    fn ck(r: sys::CUresult, what: &str) -> Result<()> {
        if r == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(err(format!("{what}: {r:?}")))
        }
    }

    /// Page-locked staging (`cuMemAllocHost_v2`, registered with PinnedAccountant).
    pub struct PinnedBuf {
        ptr: *mut u8,
        cap: usize,
    }

    // SAFETY: owned buffer, only touched under the store's gpu mutex.
    unsafe impl Send for PinnedBuf {}

    impl PinnedBuf {
        fn empty() -> Self {
            Self { ptr: std::ptr::null_mut(), cap: 0 }
        }

        /// Grow to at least `bytes`. The caller guarantees no copy from/to the old
        /// buffer is in flight (every caller is past the layer's sync point or
        /// before any enqueue that uses it).
        fn ensure(&mut self, bytes: usize) -> Result<()> {
            if bytes <= self.cap {
                return Ok(());
            }
            self.free();
            let cap = bytes.max(self.cap * 2).max(64 << 10);
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: plain allocation call; the context is current (bound by the caller).
            ck(unsafe { sys::cuMemAllocHost_v2(&mut p, cap) }, "offload staging cuMemAllocHost")?;
            crate::serving::swap::PinnedAccountant::global().add(cap);
            self.ptr = p as *mut u8;
            self.cap = cap;
            Ok(())
        }

        fn free(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: allocated by cuMemAllocHost_v2 above.
                unsafe { sys::cuMemFreeHost(self.ptr as *mut std::ffi::c_void) };
                crate::serving::swap::PinnedAccountant::global().sub(self.cap);
                self.ptr = std::ptr::null_mut();
                self.cap = 0;
            }
        }

        /// Typed view of `[off, off + n)` elements of 4-byte `T` (off in bytes).
        ///
        /// # Safety
        /// No in-flight copy may write the range; `off % 4 == 0`.
        unsafe fn view<T: Copy>(&self, off: usize, n: usize) -> &mut [T] {
            assert!(std::mem::size_of::<T>() == 4 && off % 4 == 0 && off + n * 4 <= self.cap);
            std::slice::from_raw_parts_mut(self.ptr.add(off) as *mut T, n)
        }

        fn at(&self, off: usize) -> *mut std::ffi::c_void {
            debug_assert!(off <= self.cap);
            // SAFETY: in bounds.
            unsafe { self.ptr.add(off) as *mut std::ffi::c_void }
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            self.free();
        }
    }

    /// CUDA state of a store: staging, the two per-layer events and the ring.
    pub struct GpuState {
        s0: Arc<CudaStream>,
        d2h: PinnedBuf,
        h2d: PinnedBuf,
        ev_sync: CudaEvent,
        ev_hits: CudaEvent,
        pub(crate) ring: Option<TransientRing>,
    }

    // SAFETY: CudaEvent/CudaStream are thread-safe handles; buffers are owned.
    unsafe impl Send for GpuState {}

    impl Drop for GpuState {
        fn drop(&mut self) {
            // Pending H2D copies read the staging buffers.
            let _ = self.s0.synchronize();
        }
    }

    impl GpuState {
        pub fn new(device: &Device, shape: ExpertShape, num_experts: usize, ring_slots: usize) -> Result<Option<Self>> {
            let Device::Cuda(cd) = device else { return Ok(None) };
            let s0 = cd.cuda_stream();
            s0.context().bind_to_thread().map_err(|e| err(format!("bind: {e}")))?;
            let ev = |what: &str| s0.context().new_event(None).map_err(|e| err(format!("{what} event: {e}")));
            let (ev_sync, ev_hits) = (ev("sync")?, ev("hits")?);
            let ring = TransientRing::new(device, shape, num_experts, ring_slots)?;
            Ok(Some(Self { s0, d2h: PinnedBuf::empty(), h2d: PinnedBuf::empty(), ev_sync, ev_hits, ring }))
        }
    }

    /// Startup micro-probe: pinned H2D into the ring (64 MiB), one CPU expert at
    /// m = 1 and m = 8, tau from both.
    pub fn run_probe(g: &mut GpuState, spec: &loader::OffloadExpertSpec, arena: &HostExpertArena, pool: &ExpertCpuPool) -> OffloadProbe {
        let shape = spec.shape;
        let eb = shape.expert_bytes();
        let n = spec.moe_layers.len();
        let mut srcs = Vec::new();
        'o: for l in 0..n {
            for e in 0..spec.num_experts {
                let r = arena.expert(l, e);
                if r.pinned {
                    srcs.push(r);
                    if srcs.len() * eb >= 64 << 20 {
                        break 'o;
                    }
                }
            }
        }
        let gbps = g.ring.as_mut().and_then(|r| r.probe_h2d(&shape, &srcs, 64 << 20)).unwrap_or(0.0);
        if n == 0 || spec.num_experts == 0 {
            return OffloadProbe { h2d_gbps: gbps, ..Default::default() };
        }
        let blob = arena.expert(0, 0);
        let m1 = stats::probe_cpu_expert_us(pool, &shape, blob, 1, 5);
        let m8 = stats::probe_cpu_expert_us(pool, &shape, blob, 8, 5) / 8.0;
        OffloadProbe {
            h2d_gbps: gbps,
            expert_h2d_us: if gbps > 0.0 { eb as f64 / (gbps * 1e3) } else { 0.0 },
            cpu_us_m1: m1,
            cpu_us_per_row_m8: m8,
            tau: stats::compute_tau(gbps, eb, m8),
        }
    }

    /// Base device address of a fresh (offset 0) u32/f32 CUDA tensor.
    fn dptr(t: &Tensor, s0: &Arc<CudaStream>) -> Result<u64> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::Storage;
        let (st, layout) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*st else { return Err(err("offload staging: tensor is not on CUDA")) };
        let base = match t.dtype() {
            DType::U32 => cs.as_cuda_slice::<u32>()?.device_ptr(s0).0,
            DType::F32 => cs.as_cuda_slice::<f32>()?.device_ptr(s0).0,
            d => return Err(err(format!("offload staging: unsupported dtype {d:?}"))),
        };
        Ok(base + (layout.start_offset() * 4) as u64)
    }

    /// Uninitialized device tensor filled by an async H2D from `buf[off..]`.
    fn upload(buf: &PinnedBuf, off: usize, n: usize, dtype: DType, shape: &[usize], dev: &Device, s0: &Arc<CudaStream>) -> Result<Tensor> {
        // SAFETY: every element is written by the copy below before any kernel reads it
        // (both on S0).
        let t = unsafe { Tensor::empty(shape, dtype, dev)? };
        if n > 0 {
            let p = dptr(&t, s0)?;
            // SAFETY: pinned source in bounds; destination is a fresh n*4-byte buffer.
            ck(unsafe { sys::cuMemcpyHtoDAsync_v2(p, buf.at(off), n * 4, s0.cu_stream()) }, "staging H2D")?;
        }
        Ok(t)
    }

    /// Write one routing block (sorted ids, slot ids, weights) at `off` and upload it.
    #[allow(clippy::too_many_arguments)]
    fn upload_routing(
        buf: &PinnedBuf,
        off: usize,
        slot_ids: &[i32],
        w: &[f32],
        keep: impl Fn(usize) -> bool,
        dev: &Device,
        s0: &Arc<CudaStream>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let m = slot_ids.len();
        let r = SlotRouting::from_slot_ids(slot_ids);
        // SAFETY: past this layer's sync point nothing reads the block; offsets are 4-aligned.
        unsafe {
            buf.view::<u32>(off, m).copy_from_slice(&r.sorted_token_ids);
            buf.view::<u32>(off + 4 * m, m).copy_from_slice(&r.expert_ids);
            let wv = buf.view::<f32>(off + 8 * m, m);
            for (a, o) in wv.iter_mut().enumerate() {
                *o = if keep(a) { w[a] } else { 0.0 };
            }
        }
        Ok((
            upload(buf, off, m, DType::U32, &[m], dev, s0)?,
            upload(buf, off + 4 * m, m, DType::U32, &[m], dev, s0)?,
            upload(buf, off + 8 * m, m, DType::F32, &[m], dev, s0)?,
        ))
    }

    impl OffloadedExperts {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn run_cuda(
            &self,
            x: &Tensor,
            plan: &RoutePlan,
            ctx: &ForwardContext,
            prefill: bool,
            off: usize,
            step: u64,
        ) -> Result<LayerOutcome> {
            let store = &*self.store;
            let shape = store.spec.shape;
            let e_total = store.spec.num_experts;
            let (t, hd) = x.dims2()?;
            let k = plan.top_k;
            let m = t * k;
            let l = self.moe_layer;
            let dev = x.device();

            // Lock order: cache, then gpu state (both for the whole layer).
            let mut cache = store.cache().write().unwrap_or_else(|e| e.into_inner());
            let mut gpu = store.gpu_state().lock().unwrap_or_else(|e| e.into_inner());
            let g = gpu.as_mut().ok_or_else(|| err("OffloadedExperts: CUDA store without GPU state"))?;
            let GpuState { s0, d2h, h2d, ev_sync, ev_hits, ring } = g;
            s0.context().bind_to_thread().map_err(|e| err(format!("bind: {e}")))?;

            // (a) One pinned D2H of ids, weights and x (+ the next layer's router
            // logits when prefetching, 14-08: same transfer, same sync).
            let ids_d = fresh(&plan.topk_ids.flatten_all()?.to_dtype(DType::U32)?)?;
            let w_d = fresh(&plan.topk_w.flatten_all()?.to_dtype(DType::F32)?)?;
            let x32 = fresh(&x.to_dtype(DType::F32)?)?;
            let pred = if ring.as_ref().is_some_and(|r| r.prefetch_slots() > 0) {
                // `cache` is the write guard held for the whole layer.
                super::super::prefetch::NextLayerPredictor::for_layer(
                    store,
                    &cache,
                    l,
                    ctx.is_all_decode,
                    super::super::adapt::SlotBackendKind::Cuda,
                )
            } else {
                None
            };
            let logits_next = match &pred {
                Some(p) => Some(fresh(&p.logits(&x32)?)?),
                None => None,
            };
            let (o_w, o_x) = (4 * m, 8 * m);
            let o_l = o_x + 4 * t * hd;
            d2h.ensure(o_l + logits_next.as_ref().map_or(0, |_| 4 * t * e_total))?;
            let mut d2h_srcs = vec![(&ids_d, 0, m), (&w_d, o_w, m), (&x32, o_x, t * hd)];
            if let Some(ln) = &logits_next {
                d2h_srcs.push((ln, o_l, t * e_total));
            }
            for (src, o, n) in d2h_srcs {
                let p = dptr(src, s0)?;
                // SAFETY: pinned destination in bounds; the source tensors outlive the sync below.
                ck(unsafe { sys::cuMemcpyDtoHAsync_v2(d2h.at(o), p, n * 4, s0.cu_stream()) }, "staging D2H")?;
            }
            // (b) THE host wait of the layer.
            let t_sync = std::time::Instant::now();
            ev_sync.record(s0).map_err(|e| err(format!("record sync: {e}")))?;
            ev_sync.synchronize().map_err(|e| err(format!("sync: {e}")))?;
            store.add_timing(0, t_sync.elapsed());
            store.count_sync();
            // SAFETY: the D2H completed; nothing writes d2h until the next layer.
            let (ids, w, xh): (&[u32], &[f32], &[f32]) =
                unsafe { (d2h.view::<u32>(0, m), d2h.view::<f32>(o_w, m), d2h.view::<f32>(o_x, t * hd)) };
            if let Some(&bad) = ids.iter().find(|&&e| e as usize >= e_total) {
                return Err(err(format!("RoutePlan: expert id {bad} out of range (num_experts {e_total})")));
            }

            // (c) Host planning.
            store.counters().record_assignments(l, ids);
            dump_routing(store, step, l, off, ids, k, ctx);
            let placement = store.placement(l);
            let (slot_ids, mut hit) = match placement {
                LayerPlacement::Cached => cache.build_slot_ids(l, ids),
                LayerPlacement::CpuOnly => (vec![-1; m], vec![false; m]),
            };
            // 14-08 prefetch: cache misses served by the ring partition staged
            // for this layer at layer l - 1.
            let pf_layer = ring.as_ref().and_then(|r| r.prefetched(l));
            let mut pf_hit = vec![false; m];
            let mut pf_slot_ids = vec![-1i32; m];
            let mut pf_used = 0u64;
            if let (Some(r), Some(pl)) = (ring.as_ref(), pf_layer) {
                let (rs, _) = r.cache().build_slot_ids(pl, ids);
                let mut used = vec![false; e_total];
                for a in 0..m {
                    if !hit[a] && rs[a] >= 0 {
                        pf_hit[a] = true;
                        pf_slot_ids[a] = rs[a];
                        used[ids[a] as usize] = true;
                    }
                }
                pf_used = used.iter().filter(|&&u| u).count() as u64;
            }
            let pf_hits = pf_hit.iter().filter(|&&b| b).count();
            let hits = hit.iter().filter(|&&b| b).count() + pf_hits;
            let misses = m - hits;
            // Prefill ring split (Cached layers only: n_cpu_moe keeps its meaning).
            let mut in_ring = vec![false; e_total];
            let mut ring_experts: Vec<u32> = Vec::new();
            let tau = store.prefill_tau();
            if prefill
                && misses > 0
                && placement == LayerPlacement::Cached
                && tau != usize::MAX
                && ring.as_ref().is_some_and(|r| r.has_halves())
            {
                let mut counts = vec![0u32; e_total];
                let mut resident = vec![false; e_total];
                for (a, &e) in ids.iter().enumerate() {
                    counts[e as usize] += 1;
                    resident[e as usize] |= hit[a] || pf_hit[a];
                }
                let pinned: Vec<bool> = (0..e_total).map(|e| counts[e] > 0 && store.arena().expert(l, e).pinned).collect();
                ring_experts = stats::split_prefill(&counts, &resident, &pinned, tau).ring;
                for &e in &ring_experts {
                    in_ring[e as usize] = true;
                }
            }
            let cpu_mask: Vec<bool> = (0..m).map(|a| !hit[a] && !pf_hit[a] && !in_ring[ids[a] as usize]).collect();
            let miss_groups = group(ids, w, k, |a| cpu_mask[a]);
            let cpu_experts = miss_groups.len();
            let cpu_rows = cpu_mask.iter().filter(|&&b| b).count();
            let jobs: Vec<MissJob> = miss_groups
                .into_iter()
                .map(|(e, tokens)| MissJob { expert_id: e, blob: store.arena().expert(l, e as usize), tokens })
                .collect();

            let batch = ring.as_ref().map_or(1, |r| r.batch_slots().max(1));
            let n_batches = ring_experts.len().div_ceil(batch);
            // Routing blocks: 0 = cache hits, 1 = prefetch hits, 2.. = ring batches.
            let block = 12 * m;
            let o_y = block * (2 + n_batches);
            h2d.ensure(o_y + 4 * t * hd)?;

            // (d) GPU work: cache hits, then ring batches.
            let t_gpu = std::time::Instant::now();
            let is_prefill_kernel = WMMA_PREFILL && t > PREFILL_MIN_TOKENS;
            let dt = if x.dtype() == DType::BF16 { DType::BF16 } else { DType::F16 };
            let mut acc: Option<Tensor> = None;
            let add = |acc: Option<Tensor>, r: Tensor| -> Result<Option<Tensor>> {
                Ok(Some(match acc {
                    None => r,
                    Some(a) => (a + r)?,
                }))
            };
            // Decode-cache hits only (prefetch hits run over the ring below).
            if hits > pf_hits {
                let (sorted, eids, wt) = upload_routing(h2d, 0, &slot_ids, w, |a| hit[a], dev, s0)?;
                let r = run_slot_experts_routed(&cache, l, &x32, &sorted, &eids, &wt, k, is_prefill_kernel, dt)?;
                cache.mark_layer_used(l)?;
                acc = add(acc, r)?;
            }
            let mut pcie = 0u64;
            let mut issued = 0u64;
            if let Some(ring) = ring.as_mut() {
                if let Some(pl) = pf_layer {
                    if pf_hits > 0 {
                        let (sorted, eids, wt) = upload_routing(h2d, block, &pf_slot_ids, w, |a| pf_hit[a], dev, s0)?;
                        let r = run_slot_experts_routed(ring.cache(), pl, &x32, &sorted, &eids, &wt, k, is_prefill_kernel, dt)?;
                        acc = add(acc, r)?;
                    }
                    // Last-use event after the launch; the partition is free again.
                    ring.release_prefetch(l)?;
                }
                for (b, chunk) in ring_experts.chunks(batch).enumerate() {
                    let srcs: Vec<_> = chunk.iter().map(|&e| (e, store.arena().expert(l, e as usize))).collect();
                    let (half, bytes) = ring.stage(&srcs)?;
                    pcie += bytes;
                    let (rs, _) = ring.cache().build_slot_ids(half, ids);
                    let (sorted, eids, wt) = upload_routing(h2d, block * (2 + b), &rs, w, |a| rs[a] >= 0, dev, s0)?;
                    let r = run_slot_experts_routed(ring.cache(), half, &x32, &sorted, &eids, &wt, k, is_prefill_kernel, dt)?;
                    ring.mark_used(half)?;
                    acc = add(acc, r)?;
                }
                // Next-layer prefetch: rank from the logits copied with this
                // layer's D2H, stage on S1 (overlaps the CPU misses below).
                if let (Some(p), Some(_)) = (&pred, &logits_next) {
                    // SAFETY: the D2H completed at the sync point.
                    let lg: &[f32] = unsafe { d2h.view::<f32>(o_l, t * e_total) };
                    let resident: Vec<bool> = (0..e_total as u32).map(|e| cache.slot_of(p.target, e).is_some()).collect();
                    let pinned: Vec<bool> = (0..e_total).map(|e| store.arena().expert(p.target, e).pinned).collect();
                    let mut chosen = p.predict(lg, e_total, k, &resident, &pinned);
                    chosen.truncate(ring.prefetch_slots());
                    if !chosen.is_empty() {
                        let srcs: Vec<_> = chosen.iter().map(|&e| (e, store.arena().expert(p.target, e as usize))).collect();
                        let (_, bytes) = ring.stage_prefetch(p.target, &srcs)?;
                        pcie += bytes;
                        issued = chosen.len() as u64;
                    }
                }
            }
            if issued > 0 || pf_used > 0 {
                store.counters().record_prefetch(issued, pf_used);
            }
            // (e) Overlap probe: is the GPU still busy when the CPU starts?
            let gpu_work = acc.is_some();
            let mut overlapped = false;
            if gpu_work {
                ev_hits.record(s0).map_err(|e| err(format!("record hits: {e}")))?;
                overlapped = !jobs.is_empty() && !ev_hits.is_complete();
            }
            store.add_timing(1, t_gpu.elapsed());
            // (f) CPU misses, concurrent with the GPU.
            let y_gpu = match acc {
                Some(a) => Some(a.reshape((t, k, hd))?.sum(1)?),
                None => None,
            };
            let y = if !jobs.is_empty() {
                // SAFETY: past the sync point; the previous layer's y H2D completed.
                let y_cpu = unsafe { h2d.view::<f32>(o_y, t * hd) };
                y_cpu.fill(0.0);
                let t_cpu = std::time::Instant::now();
                store.pool().run_misses(&shape, &jobs, xh, y_cpu);
                store.add_timing(2, t_cpu.elapsed());
                if ctx.is_all_decode {
                    store.observe_cpu_phase(t_cpu.elapsed());
                }
                // (g) Staged H2D + add.
                let yc = upload(h2d, o_y, t * hd, DType::F32, &[t, hd], dev, s0)?;
                match y_gpu {
                    Some(g) => (g + yc)?,
                    None => yc,
                }
            } else {
                match y_gpu {
                    Some(g) => g,
                    None => Tensor::zeros((t, hd), DType::F32, dev)?,
                }
            };
            // ids_d / w_d / x32 / logits drop here; their D2H completed at the sync.
            drop((ids_d, w_d, logits_next));
            for (a, p) in pf_hit.iter().enumerate() {
                hit[a] |= *p;
            }
            Ok(LayerOutcome {
                y,
                record: LayerRecord {
                    hits: hits as u64,
                    misses: misses as u64,
                    cpu_experts: cpu_experts as u64,
                    cpu_token_rows: cpu_rows as u64,
                    pcie_bytes: pcie,
                },
                per_token_hits: per_token(&hit, k),
                overlapped,
            })
        }
    }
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
    use crate::serving::testing::offload_fixtures::run::{decode_forced_with, greedy, greedy_with, parity, random_ids, teacher_forced};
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
        // Tiny fixtures need almost no RAM: use a 256 MiB free floor instead of the
        // 4 GiB production headroom, so the tests don't depend on how much RAM the
        // runner happens to have free (macOS CI had 3.97 GiB).
        OffloadConfig {
            cache_slots_per_layer: Some(slots),
            cpu_threads: Some(2),
            host_ram: Some(HostRamAccountant::shared(256 << 20, None)),
            ..Default::default()
        }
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
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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

    /// 14-07 VRAM diet: the host embedding gather is exact, so host and device
    /// embed variants give bit-identical logits; lm_head is half under offload.
    #[test]
    fn host_embed_cpu() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, info) = fixture(OffloadFixture::Default);
        let ids = random_ids(0x0E3B_ED01, 32, VOCAB);
        let host = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { host_embed: true, ..cfg(4) });
        let dev = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { host_embed: false, ..cfg(4) });
        let a = teacher_forced(host.as_ref(), &Device::Cpu, &ids);
        let b = teacher_forced(dev.as_ref(), &Device::Cpu, &ids);
        assert_eq!(a, b, "host gather must equal the device gather exactly");
        let (dh, dd) = (host.expert_store().unwrap(), dev.expert_store().unwrap());
        let (dh, dd) = (dh.diet().unwrap().clone(), dd.diet().unwrap().clone());
        let p = &info.params;
        assert!(dh.embed_host_bytes >= (VOCAB * p.hidden * 2) as u64, "{dh:?}");
        assert_eq!(dd.embed_host_bytes, 0);
        // 17-07 re-fit: the planner's offload rows take embed_tokens off the
        // VRAM need with exactly the bytes the loader keeps on the host.
        let meta = crate::serving::planner::ModelMeta::read(d.path()).unwrap();
        assert_eq!(meta.embed_bytes, dh.embed_host_bytes, "planner embed bytes = loader's host table");
        assert_eq!(
            crate::serving::expert_offload::budget::offload_resident_non_expert(meta.non_expert_bytes, meta.embed_bytes, true, meta.tied_embeddings, meta.gptq_qweight_bytes, false),
            if meta.tied_embeddings { meta.non_expert_bytes } else { meta.non_expert_bytes - dh.embed_host_bytes }
        );
        let moe = meta.moe.as_ref().unwrap();
        assert_eq!(crate::serving::planner::offload::expert_slot_bytes(moe), host.expert_store().unwrap().spec.shape.expert_bytes() as u64);
        assert_eq!(dh.lm_head_dtype, "F16");
        assert_eq!(dh.lm_head_bytes * 2, dh.lm_head_f32_bytes, "half lm_head");
        assert_eq!(crate::serving::models::qwen_moe::offload_lm_head_dtype(DType::BF16), DType::BF16);
        assert_eq!(crate::serving::models::qwen_moe::offload_lm_head_dtype(DType::F32), DType::F16);
        // The embeddings endpoint still works off the host table.
        assert!(host.embedding_table().is_some_and(|t| t.device().is_cpu()));
    }

    #[test]
    fn offload_parity_cpu() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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

    /// OFFL-05: the store's profile learns the Skewed hot set from routing, and
    /// a seeded load fills the static cache with it (hottest first).
    #[test]
    fn profile_observed_and_seeded_cpu() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, info) = fixture(OffloadFixture::Skewed);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(0));
        let prompt = random_ids(0x0FF1_0AD7, 24, VOCAB);
        let _ = greedy(m.as_ref(), &Device::Cpu, &prompt, 6);
        let store = m.expert_store().unwrap();
        assert!(!store.profile_seeded());
        let p = store.profile_snapshot();
        assert_eq!(p.decode_tokens_seen, 5, "5 decode steps of 1 token");
        for l in 0..p.num_layers {
            let row = &p.counts[l];
            let hot: f32 = info.hot_experts.iter().map(|&e| row[e as usize]).sum();
            let all: f32 = row.iter().sum();
            assert!(hot >= 0.6 * all, "layer {l}: hot share {} of {row:?}", hot / all);
            assert_eq!(row[0], 0.0, "cold expert 0 never routed");
        }
        // Prefill counts at 0.1: 24 prompt tokens x k contribute 0.1 each.
        let total: f32 = p.counts.iter().flatten().sum();
        assert!(total > 0.0 && total < (24.0 * 0.1 + 5.0) * 2.0 * p.num_layers as f32 + 1e-3, "{total}");
        let seeded = load_offloaded(
            d.path(),
            &Device::Cpu,
            OffloadConfig { profile_seed: Some(p.clone()), ..cfg(3) },
        );
        let s2 = seeded.expert_store().unwrap();
        assert!(s2.profile_seeded());
        for l in 0..p.num_layers {
            let res: Vec<u32> = s2.cache().read().unwrap().residents(l).into_iter().flatten().collect();
            assert_eq!(res, p.layer_order(l)[..3].to_vec(), "layer {l}: seeded fill is the profile's top 3, hottest first");
        }
        // The seeded counts keep accumulating.
        assert_eq!(s2.profile_snapshot().counts, p.counts);
    }

    #[test]
    fn offload_refusals() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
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

    /// 16-10: an accountant with a fixed probe (`avail` bytes available, `floor`).
    fn probe_acct(floor: u64, avail: u64, cap: Option<u64>) -> Arc<HostRamAccountant> {
        let probe: crate::serving::host_ram::RamProbe = Arc::new(move || crate::serving::host_ram::HostRamInfo {
            mem_total: 128 << 30,
            mem_available: avail,
            cgroup_max: None,
            cgroup_current: None,
            memlock_soft: None,
        });
        HostRamAccountant::shared_with_probe(floor, cap, probe)
    }

    fn try_load(dir: &Path, c: OffloadConfig) -> std::result::Result<Box<dyn ModelRunner>, String> {
        load_model_from_safetensors_with_options(
            dir,
            &Device::Cpu,
            QuantizationMethod::None,
            None,
            DType::F32,
            &LoadOptions { offload: Some(c), ..Default::default() },
        )
        .map_err(|e| e.to_string())
    }

    /// 16-10 (HKV-03): an injected accountant holds the arena reservation; global() is untouched.
    #[test]
    fn offload_reserves_injected() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, _) = fixture(OffloadFixture::Default);
        let acct = probe_acct(0, 64 << 30, None);
        let before = HostRamAccountant::global().reserved_bytes();
        let m = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { host_ram: Some(Arc::clone(&acct)), ..cfg(2) });
        assert_eq!(HostRamAccountant::global().reserved_bytes(), before, "no double reservation on global()");
        let arena = m.expert_store().unwrap().report().arena_bytes;
        assert!(arena > 0);
        assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), arena);
        assert_eq!(acct.reserved(HostRamConsumer::Other), 0, "CPU, prefetch off: no staging, no ring");
        assert_eq!(acct.pending_bytes(), 0, "arena committed after streaming");
        drop(m);
        assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), 0, "dropping the model releases the arena");
        assert_eq!(acct.reserved_bytes(), 0);
        assert_eq!(HostRamAccountant::global().reserved_bytes(), before);
    }

    /// 16-10: refusals from the injected accountant name the floor and leave global() alone,
    /// both at plan time (floor above available) and at reserve time (pending bytes).
    #[test]
    fn offload_reservation_refused() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, _) = fixture(OffloadFixture::Default);
        let before = HostRamAccountant::global().reserved_bytes();
        // Plan time: floor 8 GiB > 4 GiB available.
        let acct = probe_acct(8 << 30, 4 << 30, None);
        let e = try_load(d.path(), OffloadConfig { host_ram: Some(Arc::clone(&acct)), ..cfg(2) }).err().unwrap();
        assert!(e.contains("free-RAM floor 8192 MiB"), "{e}");
        assert_eq!(acct.reserved_bytes(), 0);
        // Reserve time: the plan fits, but the host KV tier's pending bytes leave no room.
        let acct = probe_acct(0, 1 << 30, None);
        let kv = acct.try_reserve_shared(HostRamConsumer::HostKv, (1 << 30) - 4096).unwrap();
        let e = try_load(d.path(), OffloadConfig { host_ram: Some(Arc::clone(&acct)), ..cfg(2) }).err().unwrap();
        assert!(e.contains("expert arena refused by host RAM accountant") && e.contains("free-RAM floor"), "{e}");
        assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), 0);
        assert_eq!(acct.refusals(HostRamConsumer::ExpertArena, "floor"), 1);
        drop(kv);
        assert_eq!(acct.reserved_bytes(), 0);
        assert_eq!(HostRamAccountant::global().reserved_bytes(), before);
    }

    /// 16-10: the CPU host prefetch ring (14-08) is charged to the injected accountant
    /// (consumer `other`); a refused ring is dropped (prefetch off), never overcommitted.
    #[test]
    fn offload_prefetch_ring_charged() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, _) = fixture(OffloadFixture::Default);
        let before = HostRamAccountant::global().reserved_bytes();
        let acct = probe_acct(0, 64 << 30, None);
        let m = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { prefetch: true, host_ram: Some(Arc::clone(&acct)), ..cfg(0) });
        let s = m.expert_store().unwrap();
        let (slots, ring, _) = s.ring_report();
        assert!(slots > 0 && ring > 0, "host prefetch ring exists");
        assert_eq!(acct.reserved(HostRamConsumer::Other), ring as u64);
        assert_eq!(acct.reserved(HostRamConsumer::ExpertArena), s.report().arena_bytes);
        let arena = s.report().arena_bytes;
        assert_eq!(HostRamAccountant::global().reserved_bytes(), before);
        drop((s, m)); // expert_store() hands out an Arc clone
        assert_eq!((acct.reserved(HostRamConsumer::ExpertArena), acct.reserved(HostRamConsumer::Other), acct.reserved_bytes()), (0, 0, 0), "arena and ring released on drop");
        // Cap = arena: the arena fits, the ring is refused and dropped.
        let acct = probe_acct(0, 64 << 30, Some(arena));
        let m = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { prefetch: true, host_ram: Some(Arc::clone(&acct)), ..cfg(0) });
        let s = m.expert_store().unwrap();
        assert_eq!(s.ring_report(), (0, 0, 0), "refused ring dropped");
        assert_eq!(acct.reserved(HostRamConsumer::Other), 0);
        assert_eq!(acct.refusals(HostRamConsumer::Other, "cap"), 1);
        let ids = random_ids(0x0FF1_0A10, 6, VOCAB);
        let _ = greedy(m.as_ref(), &Device::Cpu, &ids, 2); // still runs without the ring
        drop((s, m));
        assert_eq!(acct.reserved_bytes(), 0);
    }

    // ─── 14-06: sync count, step stats, routing dump ───

    /// Over one decode step the store takes exactly one host wait per MoE layer.
    fn check_syncs_per_layer(dev: &Device) {
        let (d, info) = fixture(OffloadFixture::Default);
        let m = load_offloaded(d.path(), dev, cfg(6));
        let store = m.expert_store().unwrap();
        let prompt = random_ids(0x0FF1_0AE1, 12, VOCAB);
        let s0 = store.debug_syncs();
        let _ = greedy(m.as_ref(), dev, &prompt, 1); // prefill only
        let s1 = store.debug_syncs();
        let _ = greedy(m.as_ref(), dev, &prompt, 2); // prefill + 1 decode step
        let s2 = store.debug_syncs();
        let layers = info.params.num_layers as u64;
        eprintln!("syncs_per_layer({dev:?}): prefill {} decode {}", s1 - s0, (s2 - s1) - (s1 - s0));
        assert_eq!(s1 - s0, layers, "prefill: one sync per MoE layer");
        assert_eq!((s2 - s1) - (s1 - s0), layers, "decode step: one sync per MoE layer");
    }

    #[test]
    fn syncs_per_layer() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        check_syncs_per_layer(&Device::Cpu);
    }

    #[test]
    fn step_stats_and_overlap_cpu() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, info) = fixture(OffloadFixture::Default);
        let m = load_offloaded(d.path(), &Device::Cpu, cfg(6));
        let store = m.expert_store().unwrap();
        assert_eq!(store.prefill_tau(), usize::MAX, "CPU: never stream");
        assert_eq!(store.ring_report(), (0, 0, 0));
        let ids = random_ids(0x0FF1_0AE2, 10, VOCAB);
        let _ = teacher_forced(m.as_ref(), &Device::Cpu, &ids);
        let st = store.take_step().expect("one forward");
        let kl = (info.params.top_k * info.params.num_layers) as u16;
        assert_eq!(st.per_token_total, vec![kl; 10]);
        let s = store.stats();
        assert_eq!(st.hits(), s.hits);
        assert_eq!(s.steps, 1);
        assert_eq!(s.tokens, 10);
        assert_eq!(s.layers_overlapped, 0, "no overlap on the host backend");
        assert!(store.take_step().is_none());
        let per = st.per_seq(&[0, 4, 10]);
        assert_eq!(per[0].1 + per[1].1, 10 * kl as u64);
    }

    #[test]
    fn dump_routing_jsonl() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        let (d, info) = fixture(OffloadFixture::Default);
        let path = d.path().join("routing.jsonl");
        let m = load_offloaded(d.path(), &Device::Cpu, OffloadConfig { dump_routing: Some(path.clone()), ..cfg(4) });
        let prompt = random_ids(0x0FF1_0AE3, 5, VOCAB);
        let _ = greedy(m.as_ref(), &Device::Cpu, &prompt, 3); // prefill + 2 decode steps
        m.expert_store().unwrap().flush_routing_dump();
        let text = std::fs::read_to_string(&path).unwrap();
        let recs: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let layers = info.params.num_layers;
        let k = info.params.top_k;
        let pre: Vec<_> = recs.iter().filter(|r| r["phase"] == "prefill").collect();
        let dec: Vec<_> = recs.iter().filter(|r| r["phase"] == "decode").collect();
        assert_eq!(pre.len(), layers, "{text}");
        assert_eq!(dec.len(), 2 * layers, "2 decode steps x 3 MoE layers");
        for r in &pre {
            assert_eq!(r["ids"].as_array().unwrap().len(), 5);
        }
        let mut last = (0u64, 0u64);
        for (i, r) in dec.iter().enumerate() {
            let ids = r["ids"].as_array().unwrap();
            assert_eq!(ids.len(), 1);
            let row = ids[0].as_array().unwrap();
            assert_eq!(row.len(), k);
            assert!(row.iter().all(|e| e.as_u64().unwrap() < info.params.num_experts as u64));
            assert_eq!(r["layer"].as_u64().unwrap(), (i % layers) as u64, "MoE layer index");
            let key = (r["step"].as_u64().unwrap(), r["layer"].as_u64().unwrap());
            assert!(i == 0 || key > last, "records in (step, layer) order");
            last = key;
        }
        let steps: std::collections::BTreeSet<u64> = recs.iter().map(|r| r["step"].as_u64().unwrap()).collect();
        assert_eq!(steps.len(), 3, "prefill + 2 decode forwards");
    }

    // ─── 14-08: adaptive swaps and next-layer prefetch ───

    /// OFFL-06 (core): with adapt on, swaps move hot experts into the 2 slots
    /// (filled cold, ascending ids) between steps; off never swaps.
    fn check_adapt_swaps(dev: &Device) {
        let (d, info) = fixture(OffloadFixture::Skewed);
        let prompt = random_ids(0x0FF1_0B01, 6, VOCAB);
        let off = load_offloaded(d.path(), dev, cfg(2));
        let on = load_offloaded(d.path(), dev, OffloadConfig { adapt: true, ..cfg(2) });
        let (so, sn) = (off.expert_store().unwrap(), on.expert_store().unwrap());
        assert!(!so.adapt_enabled() && sn.adapt_enabled());
        // Warm-up: the engine calls end_step after each step; the test drives it.
        for m in [&off, &on] {
            let s = m.expert_store().unwrap();
            assert_eq!(greedy_with(m.as_ref(), dev, &prompt, 16, || s.end_step()).len(), 16);
        }
        assert_eq!(so.stats().swaps, 0, "adapt off never swaps");
        let swaps = sn.stats().swaps;
        assert!(swaps > 0, "adapt on swapped: {:?}", sn.stats());
        if dev.is_cuda() {
            assert!(sn.stats().pcie_bytes > so.stats().pcie_bytes, "swap copies count as PCIe bytes");
        }
        let hot: std::collections::BTreeSet<u32> = info.hot_experts.iter().copied().collect();
        let hot_slots: usize = (0..info.params.num_layers)
            .map(|l| sn.cache().read().unwrap().residents(l).into_iter().flatten().filter(|e| hot.contains(e)).count())
            .sum();
        let r_off = rate_with_end_step(off.as_ref(), dev, &prompt, 12);
        let r_on = rate_with_end_step(on.as_ref(), dev, &prompt, 12);
        eprintln!("adapt_swaps({dev:?}): swaps {swaps}, hot residents {hot_slots}/6, decode hit rate off {r_off:.3} on {r_on:.3}");
        assert!(hot_slots >= 4, "most slots hold hot experts after adapting");
        assert!(r_on > r_off, "adapt raises the hit rate on the skewed fixture: {r_on} vs {r_off}");
        let st = sn.adapt_snapshot().unwrap();
        assert!(st.step > 0 && st.counts.iter().flatten().any(|&c| c > 0.0));
    }

    /// Decode-dominated hit rate of `n` greedy tokens with end_step between steps.
    fn rate_with_end_step(m: &dyn ModelRunner, dev: &Device, prompt: &[u32], n: usize) -> f64 {
        let s = m.expert_store().unwrap();
        let a = s.stats();
        let _ = greedy_with(m, dev, prompt, n, || s.end_step());
        let b = s.stats();
        (b.hits - a.hits) as f64 / ((b.hits + b.misses) - (a.hits + a.misses)).max(1) as f64
    }

    #[test]
    fn adapt_swaps_cpu() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        check_adapt_swaps(&Device::Cpu);
    }

    /// OFFL-07 (core): Skewed fixture, layer 2 with 0 slots so only prefetch
    /// can hit there. Prefetch on: issued > 0, 0 < used <= issued, layer-2 hits
    /// > 0; logits within the 14-04 parity contract of prefetch off
    /// (bit-identical on the host backend).
    fn check_prefetch_hit_accounting(dev: &Device) {
        let (d, info) = fixture(OffloadFixture::Skewed);
        let prompt = random_ids(0x0FF1_0B02, 12, VOCAB);
        // 48 positions: one GPU-vs-CPU numerics flip (Pitfall 11) is 2%, not 8%.
        let forced = random_ids(0x0FF1_0B03, 48, VOCAB);
        let run = |prefetch: bool| {
            let m = load_offloaded(d.path(), dev, OffloadConfig { prefetch, ..cfg(0) });
            let s = m.expert_store().unwrap();
            s.configure_cache(&[2, 2, 0], &crate::serving::expert_offload::ascending_fill_order(info.params.num_experts))
                .unwrap();
            let base = s.stats();
            // end_step is a no-op here (adapt off); kept to mirror the engine.
            let logits = decode_forced_with(m.as_ref(), dev, &prompt, &forced, || s.end_step());
            let st = s.stats();
            (logits, s, base, st)
        };
        let (want, s_off, _, off) = run(false);
        let (got, s_on, base, on) = run(true);
        assert!(!s_off.prefetch_enabled() && s_on.prefetch_enabled(), "fixture routers are dense");
        assert_eq!((off.prefetch_issued, off.prefetch_used), (0, 0));
        assert_eq!(s_off.counters().layer(2).0, 0, "layer 2 has no slots: no hits without prefetch");
        let issued = on.prefetch_issued - base.prefetch_issued;
        let used = on.prefetch_used - base.prefetch_used;
        let l2 = s_on.counters().layer(2);
        eprintln!(
            "prefetch_hit_accounting({dev:?}): issued {issued} used {used} ({:.2}); layer-2 hits {} misses {}; ring {:?}; hits on {} off {}",
            used as f64 / issued.max(1) as f64,
            l2.0,
            l2.1,
            s_on.ring_report(),
            on.hits,
            off.hits
        );
        assert!(issued > 0, "prefetch issued");
        assert!(used > 0 && used <= issued, "used {used} issued {issued}");
        assert!(l2.0 > 0, "prefetched experts count as hits at layer 2");
        assert!(on.hits > off.hits);
        assert_eq!(on.hits + on.misses, off.hits + off.misses, "same assignments");
        check_parity("prefetch on vs off (decode)", &want, &got);
        if !dev.is_cuda() {
            assert_eq!(want, got, "host backend: prefetched blobs are byte copies, bit-identical");
            assert_eq!(s_on.ring_report().0, 4, "host prefetch ring: 2 partitions x 2 slots");
        }
        assert_eq!(s_off.ring_report().0 == 0, !dev.is_cuda(), "no host ring when prefetch is off");
    }

    #[test]
    fn prefetch_hit_accounting_cpu() {
        let _g = crate::serving::testing::gpu_test_lock(); // global() host-RAM deltas (16-10)
        check_prefetch_hit_accounting(&Device::Cpu);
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

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_overlap_ring_suite() {
        crate::serving::expert_offload::cache::gpu_test_util::run_child_suite(
            "expert_offload::offloaded::tests::cuda1406_",
            5,
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_overlap_ring_suite"]
    fn cuda1406_syncs_per_layer() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        check_syncs_per_layer(&dev);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_overlap_ring_suite"]
    fn cuda1406_overlap_counter() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        for (f, slots) in [(OffloadFixture::Default, 6), (OffloadFixture::Large, 6)] {
            let (d, info) = fixture(f);
            // No ring: prefill misses run on the CPU too (overlap in prefill and decode).
            let m = load_offloaded(d.path(), &dev, OffloadConfig { ring_slots: 0, ..cfg(slots) });
            let store = m.expert_store().unwrap();
            let p = store.probe();
            eprintln!("cuda1406 probe ({f:?}, expert {} B): {p:?}", info.expert_shape.expert_bytes());
            assert_eq!(p.h2d_gbps, 0.0, "no ring: nothing to probe into");
            assert_eq!(store.prefill_tau(), usize::MAX);
            let prompt = random_ids(0x0FF1_0AE4, 48, VOCAB);
            let _ = greedy(m.as_ref(), &dev, &prompt, 1);
            let (b, c0, t0) = (store.stats(), store.debug_syncs(), store.layer_timings_ns());
            let _ = greedy(m.as_ref(), &dev, &prompt, 8);
            let (s, c1, t1) = (store.stats(), store.debug_syncs(), store.layer_timings_ns());
            let calls = (c1 - c0) as f64;
            eprintln!(
                "cuda1406_overlap_counter({f:?}): overlapped {} of {} layer calls (48-token prefill + 7 decode); hits {} misses {}; per layer: sync {:.1} us, GPU enqueue {:.1} us, CPU misses {:.1} us",
                s.layers_overlapped - b.layers_overlapped,
                c1 - c0,
                s.hits - b.hits,
                s.misses - b.misses,
                (t1[0] - t0[0]) as f64 / calls / 1e3,
                (t1[1] - t0[1]) as f64 / calls / 1e3,
                (t1[2] - t0[2]) as f64 / calls / 1e3,
            );
            assert!(s.hits > b.hits && s.misses > b.misses);
            if f == OffloadFixture::Large {
                assert!(s.layers_overlapped > b.layers_overlapped, "GPU hits still running when the CPU started");
            }
        }
    }

    // 14-08 on the GPU: swaps through the event protocol, prefetch into the ring.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_adapt_prefetch_suite() {
        crate::serving::expert_offload::cache::gpu_test_util::run_child_suite(
            "expert_offload::offloaded::tests::cuda1408_",
            3,
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_adapt_prefetch_suite"]
    fn cuda1408_adapt_swaps() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        check_adapt_swaps(&dev);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_adapt_prefetch_suite"]
    fn cuda1408_prefetch_hit_accounting() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        check_prefetch_hit_accounting(&dev);
    }

    /// Swapped-in and prefetched experts compute exactly like resident ones:
    /// adapt + prefetch on vs every expert resident (Large fixture, decode).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_adapt_prefetch_suite"]
    fn cuda1408_swap_prefetch_exact() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        let (d, info) = fixture(OffloadFixture::Large);
        let e = info.params.num_experts;
        let prompt = random_ids(0x0FF1_0B04, 8, VOCAB);
        let forced = random_ids(0x0FF1_0B05, 16, VOCAB);
        let all = load_offloaded(d.path(), &dev, OffloadConfig { prefill_tau_override: Some(usize::MAX), ..cfg(e) });
        let want = decode_forced_with(all.as_ref(), &dev, &prompt, &forced, || {});
        drop(all);
        let m = load_offloaded(
            d.path(),
            &dev,
            OffloadConfig { adapt: true, prefetch: true, prefill_tau_override: Some(usize::MAX), ..cfg(2) },
        );
        let s = m.expert_store().unwrap();
        // Forced decode with end_step between steps (swaps land between forwards).
        let got = decode_forced_with(m.as_ref(), &dev, &prompt, &forced, || s.end_step());
        let st = s.stats();
        let (t1, kl, mx) = parity(&want, &got);
        eprintln!(
            "cuda1408_swap_prefetch_exact: swaps {} issued {} used {} pcie {}; vs all-resident top-1 {t1:.4} KL {kl:.3e} max {mx:.3e}",
            st.swaps, st.prefetch_issued, st.prefetch_used, st.pcie_bytes
        );
        assert!(st.prefetch_issued > 0);
        // GPU hits (cache, swapped or prefetched) use the same kernel on the same
        // bytes as all-resident; CPU misses differ by Q8_0 vs Q8_1 numerics, so
        // only the parity contract holds overall (Pitfall 11).
        assert!(t1 >= 0.9, "top-1 {t1}");
    }

    /// Ring streaming in prefill (tau 1): logits, and checks on pcie bytes and
    /// the decode cache (no admission).
    #[cfg(feature = "cuda")]
    fn ring_run(dev: &Device, dir: &Path, info: &OffloadFixtureInfo, ring_slots: usize, ids: &[u32]) -> Vec<Vec<f32>> {
        let eb = info.expert_shape.expert_bytes() as u64;
        let m = load_offloaded(dir, dev, OffloadConfig { ring_slots, prefill_tau_override: Some(1), ..cfg(2) });
        let store = m.expert_store().unwrap();
        let p = store.probe();
        eprintln!("probe (expert {eb} B): {p:?}");
        assert!(p.h2d_gbps > 0.0 && p.tau >= 1 && p.tau < usize::MAX, "pinned arena + ring: probe measured");
        let layers = info.params.num_layers;
        let residents: Vec<_> = (0..layers).map(|l| store.cache().read().unwrap().residents(l)).collect();
        let pcie0 = store.stats().pcie_bytes;
        let got = teacher_forced(m.as_ref(), dev, ids);
        let (slots, bytes, staged) = store.ring_report();
        let s = store.stats();
        eprintln!(
            "ring_run(R={ring_slots}): ring {slots} slots ({bytes} B), staged {staged} experts, pcie +{} B, cpu_experts {}",
            s.pcie_bytes - pcie0,
            s.cpu_experts
        );
        assert!(staged >= 6 * layers as u64, "streamed experts: {staged}");
        assert_eq!(s.pcie_bytes - pcie0, staged * eb, "pcie_bytes += ring experts x expert_bytes");
        let after: Vec<_> = (0..layers).map(|l| store.cache().read().unwrap().residents(l)).collect();
        assert_eq!(residents, after, "prefill streaming admits nothing into the decode cache");
        got
    }

    #[cfg(feature = "cuda")]
    fn max_abs(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_overlap_ring_suite"]
    fn cuda1406_ring_prefill_parity() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        // (1) Default fixture: ring prefill vs all-CPU prefill, 14-04 parity contract.
        let (d, info) = fixture(OffloadFixture::Default);
        let ids = random_ids(0x0FF1_0AE5, 96, VOCAB);
        let cpu = load_offloaded(d.path(), &dev, OffloadConfig { prefill_tau_override: Some(usize::MAX), ..cfg(2) });
        let want = teacher_forced(cpu.as_ref(), &dev, &ids);
        assert_eq!(cpu.expert_store().unwrap().ring_report().2, 0, "tau MAX streams nothing");
        drop(cpu);
        let got = ring_run(&dev, d.path(), &info, 32, &ids);
        check_parity("ring prefill (Default, tau 1, R 32) vs all-CPU prefill (tau MAX)", &want, &got);
        // (2) Large fixture: ring prefill (2 slots + streamed) vs every expert
        // resident on the GPU (16 slots, tau MAX): same kernel on the same bytes,
        // each assignment row non-zero in exactly one launch -> bit-identical.
        let (d, info) = fixture(OffloadFixture::Large);
        let e = info.params.num_experts;
        let all = load_offloaded(d.path(), &dev, OffloadConfig { prefill_tau_override: Some(usize::MAX), ..cfg(e) });
        let resident = teacher_forced(all.as_ref(), &dev, &ids);
        assert_eq!(all.expert_store().unwrap().stats().misses, 0);
        drop(all);
        let got = ring_run(&dev, d.path(), &info, 32, &ids);
        let mx = max_abs(&resident, &got);
        eprintln!("ring prefill (Large) vs all-resident GPU: max |dlogit| {mx:.3e}");
        assert_eq!(mx, 0.0, "streamed experts must compute exactly like resident ones");
        let cpu = load_offloaded(d.path(), &dev, OffloadConfig { prefill_tau_override: Some(usize::MAX), ..cfg(2) });
        let (t1, kl, mxc) = parity(&teacher_forced(cpu.as_ref(), &dev, &ids), &got);
        eprintln!("ring prefill (Large) vs all-CPU prefill (info, Pitfall 11 numerics): top-1 {t1:.4} KL {kl:.3e} max {mxc:.3e}");
    }

    /// R = 2 (1 slot per half): every streamed expert reuses a slot two batches
    /// later, so a missing last-use wait would corrupt results.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_overlap_ring_suite"]
    fn cuda1406_ring_double_buffer_ordering() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        let (d, info) = fixture(OffloadFixture::Large);
        let ids = random_ids(0x0FF1_0AE6, 96, VOCAB);
        let wide = ring_run(&dev, d.path(), &info, 32, &ids);
        let narrow = ring_run(&dev, d.path(), &info, 2, &ids);

        let mx = max_abs(&wide, &narrow);
        let scale = wide.iter().flatten().map(|v| v.abs()).fold(0.0, f32::max);
        eprintln!("ring R=2 vs R=32: max |dlogit| {mx:.3e} (max |logit| {scale:.3e})");
        // Rows of one assignment are non-zero in exactly one batch, so the
        // batch sums are exact: R=2 must reproduce R=32 bit for bit.
        assert_eq!(mx, 0.0, "R=2 diverges from R=32: {mx} (max |logit| {scale})");
    }

    /// Repeated ring prefills on one model are bit-identical (14-06 found the
    /// WMMA prefill race this way; see [`WMMA_PREFILL`]).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU child test; run by cuda_overlap_ring_suite"]
    fn cuda1406_ring_deterministic() {
        let Some((_g, dev)) = crate::serving::expert_offload::cache::gpu_test_util::gpu() else { return };
        let (d, _info) = fixture(OffloadFixture::Large);
        let ids = random_ids(0x0FF1_0AE6, 96, VOCAB);
        let m = load_offloaded(d.path(), &dev, OffloadConfig { ring_slots: 32, prefill_tau_override: Some(1), ..cfg(2) });
        let first = teacher_forced(m.as_ref(), &dev, &ids);
        for i in 0..3 {
            let b = teacher_forced(m.as_ref(), &dev, &ids);
            assert_eq!(max_abs(&first, &b), 0.0, "ring prefill repeat {i} differs");
        }
    }
}
