//! VRAM expert slot cache (plan 14-03, OFFL-02/OFFL-03).
//!
//! Each cached MoE layer `l` owns `S_l` slots. On CUDA a layer's slots are three
//! stacked Q4_0 `QTensor`s (`gate`/`up` `[S_l, inter, hidden]`, `down`
//! `[S_l, hidden, inter]`), so all GPU-resident hits of a layer run as three
//! `candle_nn::moe::moe_gemm_gguf` launches indexed by slot id
//! ([`run_slot_experts`]). Slot `s` of projection `p` starts at
//! `device_ptr() + s * shape.proj_bytes(p)` and is filled with raw H2D copies from
//! the host arena's Q4_0 blob (same `[N, K]` block order).
//!
//! # Stream protocol (event tracking is OFF on the serving device, Pitfall 8)
//! - Slot writes run on a private non-blocking copy stream S1
//!   (`s0.context().new_stream()`), never on the serving stream S0.
//! - [`VramExpertCache::publish_writes`]: `S1.record_event -> S0.wait`. Call it once
//!   after a batch of installs and before the forward that reads the new slots.
//! - [`VramExpertCache::mark_layer_used`]: records an S0 event after the layer's hit
//!   GEMMs were enqueued. [`VramExpertCache::install`] makes S1 wait on that event
//!   before it overwrites any slot of the layer, so a copy never races a kernel
//!   that still reads the old expert.
//! - Only pinned sources (`HostExpertRef::pinned`) use `cuMemcpyHtoDAsync_v2`
//!   directly. Pageable sources go through a small pinned bounce buffer and the
//!   call blocks until the copy is done (startup fill only; Pitfall 7).
//!
//! # Host backend
//! On non-CUDA devices every layer's slots are one host `Vec<u8>` of
//! `[S_l][gate|up|down]` blobs with the same mapping API, so executor logic is
//! testable in CPU CI; [`VramExpertCache::host_slot`] exposes the blobs.

use super::{ExpertShape, HostExpertRef};
#[cfg(feature = "cuda")]
use super::ExpertProj;
use candle_core::{Device, Result};

#[cfg(feature = "cuda")]
use candle_core::quantized::QTensor;
#[cfg(feature = "cuda")]
use candle_core::{DType, Tensor};
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{
    sys, CudaContext, CudaEvent, CudaStream, PinnedHostSlice,
};

fn err(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}

#[cfg(feature = "cuda")]
const PROJS: [ExpertProj; 3] = [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down];

/// Backing storage of one layer's slots.
pub enum SlotStore {
    /// `[S][gate|up|down]` Q4_0 blobs, `S * expert_bytes` long.
    Host(Vec<u8>),
    /// Three stacked `[S, N, K]` Q4_0 tensors on the GPU.
    #[cfg(feature = "cuda")]
    Cuda { gate: QTensor, up: QTensor, down: QTensor },
}

/// One layer's slot table.
pub struct LayerSlots {
    /// Number of slots (already capped at the expert count).
    pub capacity: usize,
    store: Option<SlotStore>,
    /// expert -> slot, -1 when not resident. Length E.
    expert_to_slot: Vec<i32>,
    /// slot -> expert, -1 when empty. Length `capacity`.
    slot_to_expert: Vec<i32>,
}

/// Copy counters (tests, metrics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CopyStats {
    /// Installs from pinned sources (async H2D on the copy stream).
    pub async_installs: u64,
    /// Installs from pageable sources (pinned bounce buffer, blocking).
    pub sync_installs: u64,
    /// Host-backend installs (memcpy).
    pub host_installs: u64,
    pub bytes: u64,
}

/// Copy stream S1 plus the per-layer last-use events recorded on S0.
#[cfg(feature = "cuda")]
pub struct CopyStream {
    s0: Arc<CudaStream>,
    s1: Arc<CudaStream>,
    last_use: Vec<Option<CudaEvent>>,
    /// Installs were enqueued on S1 since the last `publish_writes`.
    pending: bool,
    /// Pinned bounce buffer for pageable sources (lazy, one projection long).
    bounce: Option<PinnedHostSlice<u8>>,
}

#[cfg(feature = "cuda")]
impl CopyStream {
    fn new(s0: Arc<CudaStream>, layers: usize) -> Result<Self> {
        let s1 = s0.context().new_stream().map_err(|e| err(format!("copy stream: {e}")))?;
        Ok(Self { s0, s1, last_use: (0..layers).map(|_| None).collect(), pending: false, bounce: None })
    }

    pub fn serving_stream(&self) -> &Arc<CudaStream> {
        &self.s0
    }

    pub fn copy_stream(&self) -> &Arc<CudaStream> {
        &self.s1
    }

    fn context(&self) -> &Arc<CudaContext> {
        self.s0.context()
    }
}

#[cfg(feature = "cuda")]
impl Drop for CopyStream {
    fn drop(&mut self) {
        // In-flight copies write into slot tensors and read host sources/bounce.
        let _ = self.s1.synchronize();
        if let Some(b) = self.bounce.take() {
            crate::serving::swap::PinnedAccountant::global().sub(b.num_bytes());
        }
    }
}

/// Per-layer VRAM (or host) expert slots.
pub struct VramExpertCache {
    shape: ExpertShape,
    num_experts: usize,
    layers: Vec<LayerSlots>,
    device: Device,
    #[cfg(feature = "cuda")]
    copy: Option<CopyStream>,
    bytes: usize,
    stats: CopyStats,
}

impl VramExpertCache {
    /// Allocate zeroed slots: layer `l` gets `min(slots_per_layer[l], num_experts)`.
    /// On CUDA this also runs a tiny warm-up of both `moe_gemm_gguf` paths so the
    /// fork's runtime-API init happens now, not during a graph capture
    /// elsewhere (12-03 deviation 2).
    pub fn new(
        device: &Device,
        shape: ExpertShape,
        num_experts: usize,
        slots_per_layer: &[usize],
    ) -> Result<Self> {
        shape.validate().map_err(err)?;
        if num_experts == 0 || num_experts > i32::MAX as usize {
            return Err(err(format!("VramExpertCache: bad expert count {num_experts}")));
        }
        let mut layers = Vec::with_capacity(slots_per_layer.len());
        let mut bytes = 0;
        for &want in slots_per_layer {
            let cap = want.min(num_experts);
            let store = if cap == 0 { None } else { Some(Self::alloc_store(device, &shape, cap)?) };
            bytes += Self::bytes_for(&shape, cap);
            layers.push(LayerSlots {
                capacity: cap,
                store,
                expert_to_slot: vec![-1; num_experts],
                slot_to_expert: vec![-1; cap],
            });
        }
        #[cfg(feature = "cuda")]
        let copy = match device {
            Device::Cuda(d) => Some(CopyStream::new(d.cuda_stream(), layers.len())?),
            _ => None,
        };
        let cache = Self {
            shape,
            num_experts,
            layers,
            device: device.clone(),
            #[cfg(feature = "cuda")]
            copy,
            bytes,
            stats: CopyStats::default(),
        };
        #[cfg(feature = "cuda")]
        cache.warm_up()?;
        Ok(cache)
    }

    fn alloc_store(device: &Device, shape: &ExpertShape, cap: usize) -> Result<SlotStore> {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                use candle_core::quantized::{GgmlDType, QStorage};
                use std::borrow::Cow;
                let mk = |p: ExpertProj| -> Result<QTensor> {
                    let (n, k) = shape.dims(p);
                    let zeros = vec![0u8; cap * shape.proj_bytes(p)];
                    // Borrowed, not Owned: before candle fork 64a7f587 ("fix(quantized):
                    // as_t_slice borrows instead of consuming the Cow") `as_t_slice`
                    // took the Cow by value and returned a slice into it, so an owned
                    // buffer was freed before the H2D copy read it (use-after-free;
                    // segfaults once the allocation is large enough to be munmapped).
                    // Kept Borrowed so older fork checkouts stay safe.
                    let st = QStorage::from_data(Cow::Borrowed(&zeros), device, GgmlDType::Q4_0)?;
                    QTensor::new(st, (cap, n, k))
                };
                Ok(SlotStore::Cuda {
                    gate: mk(ExpertProj::Gate)?,
                    up: mk(ExpertProj::Up)?,
                    down: mk(ExpertProj::Down)?,
                })
            }
            _ => Ok(SlotStore::Host(vec![0u8; cap * shape.expert_bytes()])),
        }
    }

    /// Slot bytes for `slots` experts of `shape` (excludes the fork's small
    /// per-tensor MATRIX_ROW_PADDING tail).
    pub fn bytes_for(shape: &ExpertShape, slots: usize) -> usize {
        slots * shape.expert_bytes()
    }

    pub fn total_bytes(&self) -> usize {
        self.bytes
    }

    pub fn total_slots(&self) -> usize {
        self.layers.iter().map(|l| l.capacity).sum()
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn shape(&self) -> &ExpertShape {
        &self.shape
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn copy_stats(&self) -> CopyStats {
        self.stats
    }

    /// True when slots live on the GPU (CUDA backend).
    pub fn is_gpu(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.copy.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn capacity(&self, layer: usize) -> usize {
        self.layers.get(layer).map_or(0, |l| l.capacity)
    }

    pub fn slot_of(&self, layer: usize, expert: u32) -> Option<u32> {
        let s = *self.layers.get(layer)?.expert_to_slot.get(expert as usize)?;
        (s >= 0).then_some(s as u32)
    }

    pub fn expert_in_slot(&self, layer: usize, slot: u32) -> Option<u32> {
        let e = *self.layers.get(layer)?.slot_to_expert.get(slot as usize)?;
        (e >= 0).then_some(e as u32)
    }

    /// Resident experts of `layer` in slot order (`None` = empty slot).
    pub fn residents(&self, layer: usize) -> Vec<Option<u32>> {
        self.layers.get(layer).map_or_else(Vec::new, |l| {
            l.slot_to_expert.iter().map(|&e| (e >= 0).then_some(e as u32)).collect()
        })
    }

    /// (S0 serving stream, S1 copy stream) of a GPU cache (14-06: staging, ring
    /// and probe share the protocol).
    #[cfg(feature = "cuda")]
    pub(crate) fn streams(&self) -> Option<(&Arc<CudaStream>, &Arc<CudaStream>)> {
        self.copy.as_ref().map(|c| (&c.s0, &c.s1))
    }

    /// Stacked slot tensors (gate, up, down) of a GPU layer.
    #[cfg(feature = "cuda")]
    pub fn slot_tensors(&self, layer: usize) -> Option<(&QTensor, &QTensor, &QTensor)> {
        match self.layers.get(layer)?.store.as_ref()? {
            SlotStore::Cuda { gate, up, down } => Some((gate, up, down)),
            SlotStore::Host(_) => None,
        }
    }

    /// Copy `src`'s three projections into `slot` of `layer` and map `expert` to it.
    /// An expert already in that slot is evicted. Errors if `expert` is resident in a
    /// different slot of the layer (evict it first) or `src` has the wrong length.
    ///
    /// - CUDA + pinned `src`: async H2D on the copy stream; `src` must stay valid
    ///   until the copy completes (the arena lives for the model's lifetime).
    /// - CUDA + pageable `src`: copied through a pinned bounce buffer; blocks until
    ///   done (startup fill only).
    /// - Host backend: memcpy.
    ///
    /// On CUDA the copy stream first waits on the layer's last-use event, so a slot
    /// is never overwritten while a kernel enqueued before [`Self::mark_layer_used`]
    /// still reads it. Call [`Self::publish_writes`] before the forward that reads it.
    pub fn install(&mut self, layer: usize, slot: u32, expert: u32, src: HostExpertRef) -> Result<u64> {
        let eb = self.shape.expert_bytes();
        let num_experts = self.num_experts;
        let l = self
            .layers
            .get(layer)
            .ok_or_else(|| err(format!("install: layer {layer} out of range")))?;
        if slot as usize >= l.capacity {
            return Err(err(format!("install: slot {slot} >= capacity {} (layer {layer})", l.capacity)));
        }
        if expert as usize >= num_experts {
            return Err(err(format!("install: expert {expert} >= {num_experts}")));
        }
        if src.len != eb {
            return Err(err(format!("install: source is {} bytes, expert is {eb}", src.len)));
        }
        let cur = l.expert_to_slot[expert as usize];
        if cur >= 0 && cur as u32 != slot {
            return Err(err(format!(
                "install: expert {expert} already resident in slot {cur} of layer {layer}"
            )));
        }

        self.copy_into_slot(layer, slot as usize, src)?;

        let l = &mut self.layers[layer];
        let old = l.slot_to_expert[slot as usize];
        if old >= 0 {
            l.expert_to_slot[old as usize] = -1;
        }
        l.slot_to_expert[slot as usize] = expert as i32;
        l.expert_to_slot[expert as usize] = slot as i32;
        self.stats.bytes += eb as u64;
        Ok(eb as u64)
    }

    /// Drop the mapping of `slot` (the bytes stay; no copy).
    pub fn evict(&mut self, layer: usize, slot: u32) -> Option<u32> {
        let l = self.layers.get_mut(layer)?;
        let e = *l.slot_to_expert.get(slot as usize)?;
        if e < 0 {
            return None;
        }
        l.slot_to_expert[slot as usize] = -1;
        l.expert_to_slot[e as usize] = -1;
        Some(e as u32)
    }

    fn copy_into_slot(&mut self, layer: usize, slot: usize, src: HostExpertRef) -> Result<()> {
        let shape = self.shape;
        match self.layers[layer].store.as_mut() {
            None => Err(err(format!("install: layer {layer} has no slots"))),
            Some(SlotStore::Host(buf)) => {
                let eb = shape.expert_bytes();
                // SAFETY: the caller guarantees `src` is valid for `src.len` bytes.
                let s = unsafe { src.as_slice() };
                buf[slot * eb..(slot + 1) * eb].copy_from_slice(s);
                self.stats.host_installs += 1;
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Some(SlotStore::Cuda { gate, up, down }) => {
                let dst = [gate.device_ptr()? as u64, up.device_ptr()? as u64, down.device_ptr()? as u64];
                let copy = self.copy.as_mut().ok_or_else(|| err("install: no copy stream"))?;
                cuda_install(copy, &shape, layer, slot, dst, src)?;
                if src.pinned {
                    self.stats.async_installs += 1;
                } else {
                    self.stats.sync_installs += 1;
                }
                Ok(())
            }
        }
    }

    /// Make all installs so far visible to the serving stream (`S1.record_event ->
    /// S0.wait`). No-op on the host backend or when nothing was installed.
    pub fn publish_writes(&mut self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(c) = self.copy.as_mut() {
            if c.pending {
                let ev = c.s1.record_event(None).map_err(|e| err(format!("record S1: {e}")))?;
                c.s0.wait(&ev).map_err(|e| err(format!("S0 wait: {e}")))?;
                c.pending = false;
            }
        }
        Ok(())
    }

    /// Record the S0 last-use event for `layer`; call after its hit GEMMs were
    /// enqueued. Later installs into this layer wait on it. No-op on the host backend.
    pub fn mark_layer_used(&mut self, layer: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(c) = self.copy.as_mut() {
            let slot = c
                .last_use
                .get_mut(layer)
                .ok_or_else(|| err(format!("mark_layer_used: layer {layer} out of range")))?;
            // Re-recording does not affect waits already enqueued on the old state.
            match slot {
                Some(ev) => ev.record(&c.s0).map_err(|e| err(format!("record S0: {e}")))?,
                None => *slot = Some(c.s0.record_event(None).map_err(|e| err(format!("record S0: {e}")))?),
            }
        }
        let _ = layer;
        Ok(())
    }

    /// Per assignment (topk order) the slot id, or -1 for a miss, plus the hit mask.
    /// Layers without slots and out-of-range expert ids are all misses.
    pub fn build_slot_ids(&self, layer: usize, topk_ids: &[u32]) -> (Vec<i32>, Vec<bool>) {
        let map = self.layers.get(layer).map(|l| &l.expert_to_slot);
        let ids: Vec<i32> = topk_ids
            .iter()
            .map(|&e| map.and_then(|m| m.get(e as usize).copied()).unwrap_or(-1))
            .collect();
        let hit = ids.iter().map(|&s| s >= 0).collect();
        (ids, hit)
    }

    /// Host backend: the Q4_0 blob in `slot`, if occupied (lets 14-04 compute
    /// host-side hits with the CPU kernel). Valid while `self` is not mutated.
    pub fn host_slot(&self, layer: usize, slot: u32) -> Option<HostExpertRef> {
        let l = self.layers.get(layer)?;
        if *l.slot_to_expert.get(slot as usize)? < 0 {
            return None;
        }
        match l.store.as_ref()? {
            SlotStore::Host(buf) => {
                let eb = self.shape.expert_bytes();
                let s = &buf[slot as usize * eb..][..eb];
                Some(HostExpertRef { ptr: s.as_ptr(), len: eb, pinned: false })
            }
            #[cfg(feature = "cuda")]
            SlotStore::Cuda { .. } => None,
        }
    }

    /// Run both `moe_gemm_gguf` paths once on the first cached layer (all ids
    /// skipped, so nothing is computed) to trigger the fork's one-time cudart
    /// init and lazy kernel loading at load time.
    #[cfg(feature = "cuda")]
    fn warm_up(&self) -> Result<()> {
        let Some(layer) = self.layers.iter().position(|l| l.capacity > 0) else { return Ok(()) };
        if !self.is_gpu() {
            return Ok(());
        }
        let x = Tensor::zeros((1, self.shape.hidden), DType::F32, &self.device)?;
        let w = Tensor::zeros(1, DType::F32, &self.device)?;
        // A real slot id (0) so the kernels launch; slots are zero-filled.
        for prefill in [false, true] {
            let (sorted, eids) = SlotRouting::from_slot_ids(&[0]).upload(&self.device)?;
            run_slot_experts_routed(self, layer, &x, &sorted, &eids, &w, 1, prefill, DType::F16)?;
        }
        if let Some(c) = &self.copy {
            c.s0.synchronize().map_err(|e| err(format!("warm-up sync: {e}")))?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for VramExpertCache {
    fn drop(&mut self) {
        // Slot tensors are freed on S0 (stream-ordered); S1 copies into them must
        // be complete first. CopyStream's own Drop runs after the layers drop.
        if let Some(c) = &self.copy {
            let _ = c.s1.synchronize();
        }
    }
}

#[cfg(feature = "cuda")]
fn ck(r: sys::CUresult, what: &str) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(err(format!("{what}: {r:?}")))
    }
}

/// Enqueue (pinned) or perform (pageable, via bounce) the three projection copies
/// of one expert into `slot`, after S1 waits on the layer's last-use event.
#[cfg(feature = "cuda")]
fn cuda_install(
    copy: &mut CopyStream,
    shape: &ExpertShape,
    layer: usize,
    slot: usize,
    dst: [u64; 3],
    src: HostExpertRef,
) -> Result<()> {
    copy.context().bind_to_thread().map_err(|e| err(format!("bind: {e}")))?;
    if let Some(ev) = copy.last_use.get(layer).and_then(|e| e.as_ref()) {
        copy.s1.wait(ev).map_err(|e| err(format!("S1 wait last-use: {e}")))?;
    }
    let s1 = copy.s1.cu_stream();
    if src.pinned {
        for (i, p) in PROJS.iter().enumerate() {
            let pb = shape.proj_bytes(*p);
            let from = src.proj(shape, *p);
            let to = dst[i] + (slot * pb) as u64;
            // SAFETY: `to..to+pb` is inside the slot tensor (slot < capacity); `from`
            // is pinned host memory the caller keeps alive until the copy completes.
            unsafe { ck(sys::cuMemcpyHtoDAsync_v2(to, from.ptr as *const _, pb, s1), "slot H2D")? };
        }
    } else {
        let max_pb = PROJS.iter().map(|p| shape.proj_bytes(*p)).max().unwrap_or(0);
        if copy.bounce.as_ref().is_none_or(|b| b.len() < max_pb) {
            if let Some(b) = copy.bounce.take() {
                crate::serving::swap::PinnedAccountant::global().sub(b.num_bytes());
            }
            // SAFETY: bytes are written before they are read by the copy.
            let b = unsafe { copy.context().alloc_pinned::<u8>(max_pb) }
                .map_err(|e| err(format!("bounce alloc: {e}")))?;
            crate::serving::swap::PinnedAccountant::global().add(b.num_bytes());
            copy.bounce = Some(b);
        }
        for (i, p) in PROJS.iter().enumerate() {
            let pb = shape.proj_bytes(*p);
            let from = src.proj(shape, *p);
            // SAFETY: the caller guarantees `src` is valid; the previous copy out of
            // the bounce buffer finished (s1.synchronize below).
            let s = unsafe { from.as_slice() };
            let b = copy.bounce.as_mut().unwrap();
            let bs = b.as_mut_slice().map_err(|e| err(format!("bounce: {e}")))?;
            bs[..pb].copy_from_slice(s);
            let to = dst[i] + (slot * pb) as u64;
            // SAFETY: pinned bounce source; destination inside the slot tensor.
            unsafe { ck(sys::cuMemcpyHtoDAsync_v2(to, bs.as_ptr() as *const _, pb, s1), "slot H2D (bounce)")? };
            copy.s1.synchronize().map_err(|e| err(format!("S1 sync: {e}")))?;
        }
    }
    copy.pending = true;
    Ok(())
}

/// Host-built `moe_gemm_gguf` routing for one layer: assignments sorted by slot id
/// (as u32, so misses (-1 = 0xFFFFFFFF) sort LAST; the fork's prefill offset scan
/// requires the valid ids to form the prefix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotRouting {
    /// Assignment indices (t * k + j) in slot order.
    pub sorted_token_ids: Vec<u32>,
    /// Slot id per sorted entry (u32 bit pattern; 0xFFFFFFFF = miss, skipped).
    pub expert_ids: Vec<u32>,
    pub hits: usize,
}

impl SlotRouting {
    pub fn from_slot_ids(slot_ids: &[i32]) -> Self {
        let mut order: Vec<u32> = (0..slot_ids.len() as u32).collect();
        order.sort_by_key(|&a| (slot_ids[a as usize] as u32, a));
        let expert_ids: Vec<u32> = order.iter().map(|&a| slot_ids[a as usize] as u32).collect();
        let hits = slot_ids.iter().filter(|&&s| s >= 0).count();
        Self { sorted_token_ids: order, expert_ids, hits }
    }

    /// Upload as two fresh u32 tensors (sorted_token_ids, expert_ids).
    #[cfg(feature = "cuda")]
    pub fn upload(&self, device: &Device) -> Result<(Tensor, Tensor)> {
        let n = self.sorted_token_ids.len();
        Ok((
            Tensor::from_slice(&self.sorted_token_ids, n, device)?,
            Tensor::from_slice(&self.expert_ids, n, device)?,
        ))
    }
}

/// One layer's GPU-resident hit experts as three `moe_gemm_gguf` launches over the
/// layer's slot tensors (gate, up with no weights; `silu(gate) * up`; down with
/// `topk_w`).
///
/// - `x`: `[T, H]` hidden states (any float dtype; converted to f32, which the fork
///   requires; in prefill the fork converts again to `dtype` = F16/BF16 internally).
/// - `slot_ids`: `[T*k]` from [`VramExpertCache::build_slot_ids`] (-1 = miss).
/// - `topk_w`: `[T*k]` (or `[T, k]`) routing weights; miss entries are ignored.
///
/// Returns `[T*k, H]` f32 with miss rows exactly 0 (the caller sums over k).
/// Both decode and prefill accept misses (fork 14-03 patch). Uploads the routing
/// with two small pageable H2D copies; 14-04 can stage them itself and call
/// [`run_slot_experts_routed`]. Call [`VramExpertCache::mark_layer_used`] after.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn run_slot_experts(
    cache: &VramExpertCache,
    layer: usize,
    x: &Tensor,
    slot_ids: &[i32],
    topk_w: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: DType,
) -> Result<Tensor> {
    let routing = SlotRouting::from_slot_ids(slot_ids);
    if routing.hits == 0 {
        let t = x.dims2()?.0;
        return Tensor::zeros((t * topk, cache.shape.hidden), DType::F32, x.device());
    }
    let (sorted, eids) = routing.upload(x.device())?;
    run_slot_experts_routed(cache, layer, x, &sorted, &eids, topk_w, topk, is_prefill, dtype)
}

/// [`run_slot_experts`] with device-resident routing tensors (u32 `[T*k]`, sorted
/// by slot id with misses last; see [`SlotRouting`]).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn run_slot_experts_routed(
    cache: &VramExpertCache,
    layer: usize,
    x: &Tensor,
    sorted_token_ids: &Tensor,
    expert_ids: &Tensor,
    topk_w: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: DType,
) -> Result<Tensor> {
    use crate::serving::models::moe::fresh;
    use candle_nn::moe::moe_gemm_gguf;

    let (gate_w, up_w, down_w) = cache
        .slot_tensors(layer)
        .ok_or_else(|| err(format!("run_slot_experts: layer {layer} has no GPU slots")))?;
    let (t, h) = x.dims2()?;
    if h != cache.shape.hidden {
        return Err(err(format!("run_slot_experts: x hidden {h} != {}", cache.shape.hidden)));
    }
    let m = t * topk;
    if sorted_token_ids.elem_count() != m || expert_ids.elem_count() != m {
        return Err(err(format!("run_slot_experts: routing length != T*k = {m}")));
    }
    if is_prefill && !matches!(dtype, DType::F16 | DType::BF16) {
        return Err(err(format!("run_slot_experts: prefill dtype must be f16/bf16, got {dtype:?}")));
    }
    // Raw-pointer kernels ignore layout offsets (Phase 12 Pitfall 1): fresh inputs only.
    let x = fresh(&x.to_dtype(DType::F32)?)?;
    let w = fresh(&topk_w.flatten_all()?.to_dtype(DType::F32)?)?;
    if w.elem_count() != m {
        return Err(err(format!("run_slot_experts: topk_w has {} != {m}", w.elem_count())));
    }
    let sorted = fresh(sorted_token_ids)?;
    let eids = fresh(expert_ids)?;

    let gate = moe_gemm_gguf(&x, gate_w, &None, &sorted, &eids, topk, is_prefill, dtype)?;
    let up = moe_gemm_gguf(&x, up_w, &None, &sorted, &eids, topk, is_prefill, dtype)?;
    let hmid = (gate.silu()? * up)?; // [T*k, I] f32, fresh; miss rows 0
    moe_gemm_gguf(&hmid, down_w, &Some(w), &sorted, &eids, topk, is_prefill, dtype)
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) mod gpu_test_util {
    //! Shared helpers for the CUDA tests in this file.
    use candle_core::quantized::{GgmlDType, QStorage, QTensor};
    use candle_core::{Device, Tensor};
    use std::borrow::Cow;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    /// Serving device (dedicated stream, event tracking off) under the in-process
    /// GPU lock. None when no CUDA device is present.
    pub fn gpu() -> Option<(std::sync::MutexGuard<'static, ()>, Device)> {
        let g = crate::serving::testing::gpu_test_lock();
        match crate::serving::cuda_graphs::new_capturable_cuda_device(0) {
            Ok(d) => Some((g, d)),
            Err(_) => {
                eprintln!("no CUDA device; skipping");
                None
            }
        }
    }

    /// Quantize `w` ([E, N, K] f32 row-major) on the CPU; returns (raw blocks,
    /// dequantized f32 [E*N*K]).
    pub fn quantize(w: &[f32], e: usize, n: usize, k: usize, dt: GgmlDType) -> (Vec<u8>, Vec<f32>) {
        let t = Tensor::from_slice(w, (e, n, k), &Device::Cpu).unwrap();
        let q = QTensor::quantize(&t, dt).unwrap();
        let bytes = q.data().unwrap().into_owned();
        let deq = q.dequantize(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        (bytes, deq)
    }

    pub fn upload(bytes: &[u8], shape: (usize, usize, usize), dt: GgmlDType, dev: &Device) -> QTensor {
        let st = QStorage::from_data(Cow::Borrowed(bytes), dev, dt).unwrap();
        QTensor::new(st, shape).unwrap()
    }

    /// Host-side `moe_gemm_gguf` routing tensors for flattened per-assignment
    /// expert ids (`-1` = skip): (expert_ids sorted ascending as u32 so `-1`
    /// sorts last, sorted assignment indices).
    pub fn sort_ids(ids: &[i32], dev: &Device) -> (Tensor, Tensor) {
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&a| (ids[a as usize] as u32, a));
        let eids: Vec<u32> = order.iter().map(|&a| ids[a as usize] as u32).collect();
        (
            Tensor::from_vec(eids, ids.len(), dev).unwrap(),
            Tensor::from_vec(order, ids.len(), dev).unwrap(),
        )
    }

    /// out[r] = (w ? w[r] : 1) * Wdeq[ids[r]] @ x[row_of(r)], zero for ids < 0.
    pub fn reference(
        deq: &[f32],
        n: usize,
        k: usize,
        x: &[f32],
        ids: &[i32],
        input_row: impl Fn(usize) -> usize,
        w: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut out = vec![0f32; ids.len() * n];
        for (r, &e) in ids.iter().enumerate() {
            if e < 0 {
                continue;
            }
            let xr = &x[input_row(r) * k..][..k];
            let we = &deq[e as usize * n * k..][..n * k];
            let s = w.map_or(1.0, |w| w[r]);
            for o in 0..n {
                let row = &we[o * k..][..k];
                out[r * n + o] = s * row.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        out
    }

    /// max |a - b| / max |b|.
    pub fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let num = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let den = b.iter().map(|y| y.abs()).fold(0f32, f32::max).max(1e-12);
        num / den
    }

    /// ||a - b||_2 / ||b||_2.
    pub fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = b.iter().map(|y| y * y).sum();
        (num / den.max(1e-24)).sqrt()
    }

    /// Run the `#[ignore]`d GPU tests matching `filter` in a child process (the
    /// fork's runtime-API kernels must not first-initialize next to a concurrent
    /// CUDA graph capture in this process, 12-03 deviation 2) and require `expect` passes.
    pub fn run_child_suite(filter: &str, expect: usize) {
        // Hold the in-process GPU lock for the child's lifetime so its VRAM use
        // does not overlap GPU tests in this process (e.g. device-wide VRAM deltas).
        let _g = crate::serving::testing::gpu_test_lock();
        if crate::serving::cuda_graphs::new_capturable_cuda_device(0).is_err() {
            eprintln!("no CUDA device; skipping");
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([filter, "--ignored", "--test-threads=1", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        eprintln!("{stdout}\n{stderr}");
        assert!(out.status.success(), "GPU child failed:\n{stdout}\n{stderr}");
        // `--nocapture` output interleaves with "... ok", so read the summary line.
        let ok: usize = stdout
            .lines()
            .filter_map(|l| l.strip_prefix("test result: ok. "))
            .filter_map(|r| r.split(" passed").next()?.trim().parse::<usize>().ok())
            .sum();
        assert_eq!(ok, expect, "GPU child ran {ok} tests, expected {expect}:\n{stdout}");
    }
}

/// `candle_nn::moe::moe_gemm_gguf` with Q4_0 weights (fork patch, 14-03 Task 1).
#[cfg(all(test, feature = "cuda"))]
mod gguf_kernel_tests {
    use super::gpu_test_util::*;
    use candle_core::quantized::GgmlDType;
    use candle_core::{DType, Device, Tensor};

    const GPU_TESTS: usize = 6;

    #[test]
    fn gguf_kernel_gpu_suite() {
        run_child_suite("serving::expert_offload::cache::gguf_kernel_tests::cuda_", GPU_TESTS);
    }

    /// One gate/up-shaped call (topk_weights None: input row = assignment / k) and
    /// one down-shaped call (topk_weights Some: input row = assignment, scaled).
    /// Returns the worst rel err and the two outputs/refs for extra checks.
    #[allow(clippy::too_many_arguments)]
    fn check(
        dev: &Device,
        dt: GgmlDType,
        e: usize,
        n: usize,
        k: usize,
        t: usize,
        topk: usize,
        ids: &[i32],
        prefill: Option<DType>,
        seed: u64,
    ) -> (f32, Vec<f32>, Vec<f32>) {
        assert_eq!(ids.len(), t * topk);
        let mut rng = Rng(seed);
        let w = rng.vec(e * n * k, 0.5);
        let (bytes, deq) = quantize(&w, e, n, k, dt);
        let qw = upload(&bytes, (e, n, k), dt, dev);
        let (eids, sorted) = sort_ids(ids, dev);
        let (is_prefill, dtype) = match prefill {
            Some(d) => (true, d),
            None => (false, DType::F32),
        };

        // gate/up shape: x [T, K]
        let x = rng.vec(t * k, 1.0);
        let xt = Tensor::from_slice(&x, (t, k), dev).unwrap();
        let out = candle_nn::moe::moe_gemm_gguf(&xt, &qw, &None, &sorted, &eids, topk, is_prefill, dtype)
            .unwrap();
        assert_eq!(out.dims(), &[t * topk, n]);
        let got_a = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let ref_a = reference(&deq, n, k, &x, ids, |r| r / topk, None);

        // down shape: x [T*k, K], weights [T*k]
        let x2 = rng.vec(t * topk * k, 1.0);
        let tw: Vec<f32> = (0..t * topk).map(|_| 0.25 + 0.5 * rng.next().abs()).collect();
        let x2t = Tensor::from_slice(&x2, (t * topk, k), dev).unwrap();
        let twt = Tensor::from_slice(&tw, t * topk, dev).unwrap();
        let out2 = candle_nn::moe::moe_gemm_gguf(&x2t, &qw, &Some(twt), &sorted, &eids, topk, is_prefill, dtype)
            .unwrap();
        assert_eq!(out2.dims(), &[t * topk, n]);
        let got_b = out2.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let ref_b = reference(&deq, n, k, &x2, ids, |r| r, Some(&tw));

        let err = rel_err(&got_a, &ref_a).max(rel_err(&got_b, &ref_b));
        let mut got = got_a;
        got.extend(got_b);
        let mut refv = ref_a;
        refv.extend(ref_b);
        (err, got, refv)
    }

    /// Every row of a skipped assignment is exactly 0.0 (in both calls).
    fn assert_skipped_zero(got: &[f32], ids: &[i32], n: usize) {
        let half = ids.len() * n;
        for (r, &e) in ids.iter().enumerate() {
            if e < 0 {
                for part in [0, half] {
                    let row = &got[part + r * n..][..n];
                    assert!(row.iter().all(|v| v.to_bits() == 0), "skipped row {r} not zero: {:?}", &row[..4]);
                }
            }
        }
    }

    fn random_ids(t: usize, topk: usize, e: usize, seed: u64) -> Vec<i32> {
        let mut rng = Rng(seed);
        let mut ids = Vec::with_capacity(t * topk);
        for _ in 0..t {
            let mut row: Vec<i32> = Vec::new();
            while row.len() < topk {
                let c = ((rng.next() * 0.5 + 0.5) * e as f32) as i32 % e as i32;
                if !row.contains(&c) {
                    row.push(c);
                }
            }
            ids.extend(row);
        }
        ids
    }

    #[test]
    #[ignore = "GPU: run in a child process by gguf_kernel_gpu_suite"]
    fn cuda_q4_0_decode_parity() {
        let Some((_g, dev)) = gpu() else { return };
        let ids = [0, 3, 1, 2, 2, 0];
        let (err, _, _) = check(&dev, GgmlDType::Q4_0, 4, 64, 128, 3, 2, &ids, None, 1);
        println!("q4_0 decode rel err {err:.5}");
        assert!(err <= 2e-2, "q4_0 decode rel err {err}");
    }

    #[test]
    #[ignore = "GPU: run in a child process by gguf_kernel_gpu_suite"]
    fn cuda_q4_0_decode_skips_negative() {
        let Some((_g, dev)) = gpu() else { return };
        let ids = [0, 3, -1, 2, 2, 0];
        let (_, got, refv) = check(&dev, GgmlDType::Q4_0, 4, 64, 128, 3, 2, &ids, None, 2);
        assert_skipped_zero(&got, &ids, 64);
        let err = rel_err(&got, &refv);
        println!("q4_0 decode (with skip) rel err {err:.5}");
        assert!(err <= 2e-2, "q4_0 decode rel err {err}");
    }

    #[test]
    #[ignore = "GPU: run in a child process by gguf_kernel_gpu_suite"]
    fn cuda_q4_0_prefill_parity() {
        let Some((_g, dev)) = gpu() else { return };
        let ids = random_ids(64, 2, 4, 3);
        for dt in [DType::F16, DType::BF16] {
            let (err, _, _) = check(&dev, GgmlDType::Q4_0, 4, 64, 128, 64, 2, &ids, Some(dt), 4);
            println!("q4_0 prefill {dt:?} rel err {err:.5}");
            let tol = if dt == DType::F16 { 3e-2 } else { 4e-2 };
            assert!(err <= tol, "q4_0 prefill {dt:?} rel err {err}");
        }
    }

    #[test]
    #[ignore = "GPU: run in a child process by gguf_kernel_gpu_suite"]
    fn cuda_q4_0_prefill_negative() {
        let Some((_g, dev)) = gpu() else { return };
        let mut ids = random_ids(64, 2, 4, 5);
        for a in [0usize, 7, 8, 63, 100, 127] {
            ids[a] = -1;
        }
        let (_, got, refv) = check(&dev, GgmlDType::Q4_0, 4, 64, 128, 64, 2, &ids, Some(DType::F16), 6);
        assert_skipped_zero(&got, &ids, 64);
        let err = rel_err(&got, &refv);
        println!("q4_0 prefill (with skips) rel err {err:.5}");
        assert!(err <= 3e-2, "q4_0 prefill rel err {err}");
        // All skipped: output is all zeros.
        let all = vec![-1i32; 8];
        let (_, got, _) = check(&dev, GgmlDType::Q4_0, 4, 64, 128, 4, 2, &all, Some(DType::F16), 7);
        assert!(got.iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    #[ignore = "GPU: run in a child process by gguf_kernel_gpu_suite"]
    fn cuda_q4_0_real_shape_decode() {
        // Qwen3-30B-A3B projection shapes on 8 slots, T=1, k=8.
        let Some((_g, dev)) = gpu() else { return };
        let ids: Vec<i32> = vec![5, 1, -1, 7, 0, 3, -1, 2];
        let (err, got, _) = check(&dev, GgmlDType::Q4_0, 8, 768, 2048, 1, 8, &ids, None, 8);
        assert_skipped_zero(&got, &ids, 768);
        println!("q4_0 decode 768x2048 rel err {err:.5}");
        assert!(err <= 2e-2, "rel err {err}");
        let (err, got, _) = check(&dev, GgmlDType::Q4_0, 8, 2048, 768, 1, 8, &ids, None, 9);
        assert_skipped_zero(&got, &ids, 2048);
        println!("q4_0 decode 2048x768 rel err {err:.5}");
        assert!(err <= 2e-2, "rel err {err}");
    }

    #[test]
    #[ignore = "GPU: run in a child process by gguf_kernel_gpu_suite"]
    fn cuda_existing_q8_0_unchanged() {
        let Some((_g, dev)) = gpu() else { return };
        let ids = [0, 3, 1, 2, 2, 0];
        let (err, _, _) = check(&dev, GgmlDType::Q8_0, 4, 64, 128, 3, 2, &ids, None, 10);
        println!("q8_0 decode rel err {err:.5}");
        assert!(err <= 2e-2, "q8_0 decode rel err {err}");
        let ids = random_ids(64, 2, 4, 11);
        let (err, _, _) = check(&dev, GgmlDType::Q8_0, 4, 64, 128, 64, 2, &ids, Some(DType::F16), 12);
        println!("q8_0 prefill rel err {err:.5}");
        assert!(err <= 3e-2, "q8_0 prefill rel err {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> ExpertShape {
        ExpertShape { hidden: 64, inter: 32 }
    }

    fn blob(shape: &ExpertShape, seed: u8) -> Vec<u8> {
        (0..shape.expert_bytes()).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
    }

    fn r(b: &[u8]) -> HostExpertRef {
        HostExpertRef { ptr: b.as_ptr(), len: b.len(), pinned: false }
    }

    #[test]
    fn mapping_cpu() {
        let s = shape();
        let mut c = VramExpertCache::new(&Device::Cpu, s, 8, &[0, 3, 8, 12]).unwrap();
        assert!(!c.is_gpu());
        assert_eq!((0..4).map(|l| c.capacity(l)).collect::<Vec<_>>(), vec![0, 3, 8, 8]);
        assert!(c.layers[0].store.is_none());
        assert_eq!(c.capacity(9), 0);

        let a = blob(&s, 1);
        let b = blob(&s, 2);
        assert_eq!(c.install(1, 2, 5, r(&a)).unwrap(), s.expert_bytes() as u64);
        assert_eq!(c.slot_of(1, 5), Some(2));
        assert_eq!(c.expert_in_slot(1, 2), Some(5));
        assert_eq!(c.slot_of(2, 5), None, "mapping is per layer");
        let got = c.host_slot(1, 2).unwrap();
        assert_eq!(unsafe { got.as_slice() }, &a[..]);

        // Overwrite evicts the previous expert.
        c.install(1, 2, 6, r(&b)).unwrap();
        assert_eq!(c.slot_of(1, 5), None);
        assert_eq!(c.slot_of(1, 6), Some(2));
        assert_eq!(c.expert_in_slot(1, 2), Some(6));
        assert_eq!(unsafe { c.host_slot(1, 2).unwrap().as_slice() }, &b[..]);
        assert!(c.host_slot(1, 0).is_none(), "empty slot");
        assert_eq!(c.residents(1), vec![None, None, Some(6)]);

        // Errors: duplicate residency, bad slot/layer/expert/length.
        assert!(c.install(1, 0, 6, r(&a)).is_err());
        assert!(c.install(1, 3, 1, r(&a)).is_err());
        assert!(c.install(0, 0, 1, r(&a)).is_err());
        assert!(c.install(1, 0, 8, r(&a)).is_err());
        assert!(c.install(1, 0, 1, r(&a[1..])).is_err());
        // Re-installing the same expert into its own slot is fine.
        c.install(1, 2, 6, r(&a)).unwrap();

        assert_eq!(c.evict(1, 2), Some(6));
        assert_eq!(c.slot_of(1, 6), None);
        assert_eq!(c.evict(1, 2), None);

        // Host backend: publish/mark are no-ops.
        c.publish_writes().unwrap();
        c.mark_layer_used(1).unwrap();
        let st = c.copy_stats();
        assert_eq!((st.host_installs, st.async_installs, st.sync_installs), (3, 0, 0));
    }

    #[test]
    fn bytes_for() {
        let s = shape();
        assert_eq!(VramExpertCache::bytes_for(&s, 5), 5 * s.expert_bytes());
        assert_eq!(VramExpertCache::bytes_for(&s, 0), 0);
        let c = VramExpertCache::new(&Device::Cpu, s, 8, &[0, 3, 8, 12]).unwrap();
        assert_eq!(c.total_slots(), 19);
        assert_eq!(c.total_bytes(), 19 * s.expert_bytes());
        let q = ExpertShape { hidden: 2048, inter: 768 };
        assert_eq!(VramExpertCache::bytes_for(&q, 16), 16 * 2_654_208);
    }

    #[test]
    fn rejects_bad_config() {
        assert!(VramExpertCache::new(&Device::Cpu, ExpertShape { hidden: 48, inter: 32 }, 8, &[1]).is_err());
        assert!(VramExpertCache::new(&Device::Cpu, shape(), 0, &[1]).is_err());
    }

    #[test]
    fn slot_ids_build() {
        let s = shape();
        let mut c = VramExpertCache::new(&Device::Cpu, s, 8, &[0, 4]).unwrap();
        let a = blob(&s, 3);
        c.install(1, 3, 5, r(&a)).unwrap();
        c.install(1, 0, 7, r(&a)).unwrap();
        let (ids, hit) = c.build_slot_ids(1, &[5, 1, 7, 5]);
        assert_eq!(ids, vec![3, -1, 0, 3]);
        assert_eq!(hit, vec![true, false, true, true]);
        // Layer without slots, and out-of-range ids: all misses.
        assert_eq!(c.build_slot_ids(0, &[5, 7]).0, vec![-1, -1]);
        assert_eq!(c.build_slot_ids(1, &[99]).0, vec![-1]);
        assert_eq!(c.build_slot_ids(5, &[5]).0, vec![-1]);
    }

    #[test]
    fn cache_is_send_sync() {
        fn ok<T: Send + Sync>() {}
        ok::<VramExpertCache>();
        ok::<SlotRouting>();
    }

    #[test]
    fn routing_sorts_misses_last() {
        let rt = SlotRouting::from_slot_ids(&[2, -1, 0, 2, -1]);
        assert_eq!(rt.sorted_token_ids, vec![2, 0, 3, 1, 4]);
        assert_eq!(rt.expert_ids, vec![0, 2, 2, u32::MAX, u32::MAX]);
        assert_eq!(rt.hits, 3);
        let rt = SlotRouting::from_slot_ids(&[-1, -1]);
        assert_eq!(rt.hits, 0);
    }
}

/// VRAM slot cache on the serving device (14-03 Task 2).
#[cfg(all(test, feature = "cuda"))]
mod cuda_cache_tests {
    use super::gpu_test_util::*;
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::Tensor;

    const GPU_TESTS: usize = 4;

    #[test]
    fn cuda_cache_gpu_suite() {
        run_child_suite("serving::expert_offload::cache::cuda_cache_tests::cuda_", GPU_TESTS);
    }

    /// One expert: its Q4_0 blob [gate|up|down] and dequantized f32 matrices.
    struct TestExpert {
        blob: Vec<u8>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    fn make_expert(s: &ExpertShape, seed: u64) -> TestExpert {
        let mut rng = Rng(seed);
        let mut blob = Vec::new();
        let mut deq = Vec::new();
        for p in PROJS {
            let (n, k) = s.dims(p);
            let w = Tensor::from_vec(rng.vec(n * k, 0.5), (n, k), &Device::Cpu).unwrap();
            let q = QTensor::quantize(&w, GgmlDType::Q4_0).unwrap();
            let bytes = q.data().unwrap().into_owned();
            assert_eq!(bytes.len(), s.proj_bytes(p));
            blob.extend_from_slice(&bytes);
            deq.push(q.dequantize(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap());
        }
        let down = deq.pop().unwrap();
        let up = deq.pop().unwrap();
        let gate = deq.pop().unwrap();
        TestExpert { blob, gate, up, down }
    }

    fn matvec(w: &[f32], n: usize, k: usize, x: &[f32]) -> Vec<f32> {
        (0..n).map(|o| w[o * k..][..k].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }

    /// [T*k, H] reference: w * down(silu(gate x) * up x) per hit, 0 per miss, with
    /// dequantized Q4_0 weights and f32 activations.
    #[allow(clippy::too_many_arguments)]
    fn reference(s: &ExpertShape, experts: &[TestExpert], x: &[f32], ids: &[i32], hit: &[bool], w: &[f32], topk: usize) -> Vec<f32> {
        let (h, i) = (s.hidden, s.inter);
        let mut out = vec![0f32; ids.len() * h];
        for a in 0..ids.len() {
            if !hit[a] {
                continue;
            }
            let e = &experts[ids[a] as usize];
            let xr = &x[(a / topk) * h..][..h];
            let g = matvec(&e.gate, i, h, xr);
            let u = matvec(&e.up, i, h, xr);
            let m: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let y = matvec(&e.down, h, i, &m);
            for (o, v) in y.iter().enumerate() {
                out[a * h + o] = w[a] * v;
            }
        }
        out
    }

    /// Bit-faithful host emulation of the fork's decode MMVQ for Q4_0 x Q8_1:
    /// per 32-block, d8 = amax/127 and q8 = round(x/d8), ds = (half(d8), half(sum x));
    /// result += d4 * (sum(nibble * q8) * d8 - 8 * sum_x).
    fn mmvq_q4_0(w: &[u8], n: usize, k: usize, x: &[f32]) -> Vec<f32> {
        use half::f16;
        let nb = k / 32;
        let mut q8 = vec![0i32; k];
        let mut ds = vec![(0f32, 0f32); nb];
        for b in 0..nb {
            let xs = &x[b * 32..][..32];
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            for (i, v) in xs.iter().enumerate() {
                q8[b * 32 + i] = if amax == 0.0 { 0 } else { (v / d).round() as i32 };
            }
            ds[b] = (f16::from_f32(d).to_f32(), f16::from_f32(xs.iter().sum::<f32>()).to_f32());
        }
        (0..n)
            .map(|o| {
                let mut acc = 0f32;
                for b in 0..nb {
                    let blk = &w[(o * nb + b) * 18..][..18];
                    let d4 = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        sumi += (blk[2 + j] & 0xF) as i32 * q8[b * 32 + j];
                        sumi += (blk[2 + j] >> 4) as i32 * q8[b * 32 + j + 16];
                    }
                    acc += d4 * (sumi as f32 * ds[b].0 - 8.0 * ds[b].1);
                }
                acc
            })
            .collect()
    }

    /// Decode-path emulation of one layer's hit chain (see `mmvq_q4_0`).
    #[allow(clippy::too_many_arguments)]
    fn reference_decode(s: &ExpertShape, experts: &[TestExpert], x: &[f32], ids: &[i32], hit: &[bool], w: &[f32], topk: usize) -> Vec<f32> {
        let (h, i) = (s.hidden, s.inter);
        let mut out = vec![0f32; ids.len() * h];
        for a in 0..ids.len() {
            if !hit[a] {
                continue;
            }
            let e = &experts[ids[a] as usize];
            let pr = |p: ExpertProj| &e.blob[s.proj_offset(p)..][..s.proj_bytes(p)];
            let xr = &x[(a / topk) * h..][..h];
            let g = mmvq_q4_0(pr(ExpertProj::Gate), i, h, xr);
            let u = mmvq_q4_0(pr(ExpertProj::Up), i, h, xr);
            let m: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let y = mmvq_q4_0(pr(ExpertProj::Down), h, i, &m);
            for (o, v) in y.iter().enumerate() {
                out[a * h + o] = w[a] * v;
            }
        }
        out
    }

    /// Decode-path check of the full SwiGLU chain: tight against the bit-faithful
    /// MMVQ emulation, loose against exact f32 activations (the Q4_0 MMVQ offset
    /// term uses half(sum x), not d8 * sum(q8), which costs 1-3% on random data).
    #[allow(clippy::too_many_arguments)]
    fn check_decode(tag: &str, got: &[f32], s: &ExpertShape, experts: &[TestExpert], x: &[f32], ids: &[i32], hit: &[bool], w: &[f32], topk: usize) {
        let em = reference_decode(s, experts, x, ids, hit, w, topk);
        let ex = reference(s, experts, x, ids, hit, w, topk);
        let (l2_em, mx_em) = (rel_l2(got, &em), rel_err(got, &em));
        let (l2_ex, mx_ex) = (rel_l2(got, &ex), rel_err(got, &ex));
        println!("{tag}: vs MMVQ emulation rel L2 {l2_em:.6} / max {mx_em:.6}; vs exact f32 rel L2 {l2_ex:.5} / max {mx_ex:.5}");
        assert!(l2_em <= 1e-3 && mx_em <= 2e-3, "{tag}: vs MMVQ emulation L2 {l2_em} max {mx_em}");
        assert!(l2_ex <= 5e-2 && mx_ex <= 5e-2, "{tag}: vs exact f32 L2 {l2_ex} max {mx_ex}");
    }

    /// Page-aligned host buffer registered with cuMemHostRegister (like the arena).
    struct PinnedBuf {
        ptr: *mut u8,
        layout: std::alloc::Layout,
    }

    impl PinnedBuf {
        fn new(dev: &Device, data: &[u8]) -> Self {
            let len = data.len().div_ceil(4096) * 4096;
            let layout = std::alloc::Layout::from_size_align(len, 4096).unwrap();
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!ptr.is_null());
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
            let Device::Cuda(d) = dev else { panic!("cuda") };
            d.cuda_stream().context().bind_to_thread().unwrap();
            let r = unsafe { sys::cuMemHostRegister_v2(ptr as *mut _, len, sys::CU_MEMHOSTREGISTER_PORTABLE) };
            assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
            Self { ptr, layout }
        }

        fn expert(&self, s: &ExpertShape, idx: usize) -> HostExpertRef {
            let eb = s.expert_bytes();
            HostExpertRef { ptr: self.ptr.wrapping_add(idx * eb), len: eb, pinned: true }
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            unsafe {
                sys::cuMemHostUnregister(self.ptr as *mut _);
                std::alloc::dealloc(self.ptr, self.layout);
            }
        }
    }

    fn stream0(dev: &Device) -> Arc<CudaStream> {
        let Device::Cuda(d) = dev else { panic!("cuda") };
        d.cuda_stream()
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_cache_gpu_suite"]
    fn cuda_slot_parity() {
        let Some((_g, dev)) = gpu() else { return };
        let s = ExpertShape { hidden: 256, inter: 128 };
        let experts: Vec<TestExpert> = (0..6).map(|e| make_expert(&s, 100 + e)).collect();
        let all: Vec<u8> = experts.iter().flat_map(|e| e.blob.iter().copied()).collect();
        let pinned = PinnedBuf::new(&dev, &all);

        let mut c = VramExpertCache::new(&dev, s, 6, &[0, 4]).unwrap();
        assert!(c.is_gpu());
        // Permuted placement: expert -> slot.
        for (e, slot) in [(4u32, 0u32), (1, 3), (5, 1), (2, 2)] {
            c.install(1, slot, e, pinned.expert(&s, e as usize)).unwrap();
        }
        c.publish_writes().unwrap();
        assert_eq!(c.copy_stats().async_installs, 4);
        assert_eq!(c.copy_stats().sync_installs, 0);

        let mut rng = Rng(7);
        for (t, topk, prefill) in [(2usize, 2usize, None), (16, 2, Some(DType::F16)), (16, 4, Some(DType::BF16))] {
            let topk_ids: Vec<u32> = if t == 2 {
                vec![4, 0, 2, 5] // expert 0 is a miss
            } else {
                (0..t * topk).map(|a| ((a * 7 + a / topk) % 6) as u32).collect()
            };
            let (slot_ids, hit) = c.build_slot_ids(1, &topk_ids);
            assert!(hit.iter().any(|h| !h) && hit.iter().any(|h| *h));
            let x = rng.vec(t * s.hidden, 1.0);
            let w: Vec<f32> = (0..t * topk).map(|_| 0.2 + 0.6 * rng.next().abs()).collect();
            let xt = Tensor::from_slice(&x, (t, s.hidden), &dev).unwrap();
            let wt = Tensor::from_slice(&w, (t, topk), &dev).unwrap();
            let (is_prefill, dtype) = prefill.map_or((false, DType::F32), |d| (true, d));
            let out = run_slot_experts(&c, 1, &xt, &slot_ids, &wt, topk, is_prefill, dtype).unwrap();
            c.mark_layer_used(1).unwrap();
            assert_eq!(out.dims(), &[t * topk, s.hidden]);
            let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let ids_e: Vec<i32> = topk_ids.iter().map(|&e| e as i32).collect();
            for (a, h) in hit.iter().enumerate() {
                if !h {
                    assert!(got[a * s.hidden..][..s.hidden].iter().all(|v| v.to_bits() == 0), "miss row {a} not 0");
                }
            }
            if prefill.is_none() {
                check_decode(&format!("slot parity T={t} k={topk} decode"), &got, &s, &experts, &x, &ids_e, &hit, &w, topk);
                continue;
            }
            let refv = reference(&s, &experts, &x, &ids_e, &hit, &w, topk);
            let err = rel_err(&got, &refv);
            println!("slot parity T={t} k={topk} prefill={prefill:?}: rel err {err:.5}");
            let tol = if prefill == Some(DType::BF16) { 4e-2 } else { 2e-2 };
            assert!(err <= tol, "rel err {err} (T={t}, prefill={prefill:?})");
        }
        // All misses: zeros without launching.
        let xt = Tensor::zeros((1, s.hidden), DType::F32, &dev).unwrap();
        let wt = Tensor::ones(2, DType::F32, &dev).unwrap();
        let out = run_slot_experts(&c, 1, &xt, &[-1, -1], &wt, 2, false, DType::F32).unwrap();
        assert!(out.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().all(|v| *v == 0.0));
        // A layer without slots is an error, not a silent zero.
        assert!(run_slot_experts(&c, 0, &xt, &[0, 0], &wt, 2, false, DType::F32).is_err());
        drop(c);
        drop(pinned);
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_cache_gpu_suite"]
    fn cuda_overwrite_ordering() {
        let Some((_g, dev)) = gpu() else { return };
        let s = ExpertShape { hidden: 256, inter: 128 };
        let ea = make_expert(&s, 1);
        let eb = make_expert(&s, 2);
        let mut both = ea.blob.clone();
        both.extend_from_slice(&eb.blob);
        let pinned = PinnedBuf::new(&dev, &both);
        let mut c = VramExpertCache::new(&dev, s, 2, &[1]).unwrap();

        // Everything the two runs need is uploaded first: a pageable H2D may
        // synchronize S0 and would hide the race.
        let mut rng = Rng(3);
        let x = rng.vec(s.hidden, 1.0);
        let xt = Tensor::from_slice(&x, (1, s.hidden), &dev).unwrap();
        let wt = Tensor::from_slice(&[0.7f32], 1, &dev).unwrap();
        let (sorted, eids) = SlotRouting::from_slot_ids(&[0]).upload(&dev).unwrap();
        let big = Tensor::from_vec(rng.vec(2048 * 2048, 0.01), (2048, 2048), &dev).unwrap();
        stream0(&dev).synchronize().unwrap();

        c.install(0, 0, 0, pinned.expert(&s, 0)).unwrap();
        c.publish_writes().unwrap();
        // Keep S0 busy (~tens of ms) so the reader below is still queued when the
        // overwrite is issued.
        let mut acc = big.clone();
        for _ in 0..40 {
            acc = acc.matmul(&big).unwrap();
        }
        let out_a = run_slot_experts_routed(&c, 0, &xt, &sorted, &eids, &wt, 1, false, DType::F32).unwrap();
        c.mark_layer_used(0).unwrap();
        // Overwrite slot 0 with B without any host sync.
        c.install(0, 0, 1, pinned.expert(&s, 1)).unwrap();
        let still_busy = !c.copy.as_ref().unwrap().last_use[0].as_ref().unwrap().is_complete();
        c.publish_writes().unwrap();
        let out_b = run_slot_experts_routed(&c, 0, &xt, &sorted, &eids, &wt, 1, false, DType::F32).unwrap();
        c.mark_layer_used(0).unwrap();
        println!("S0 still busy when the overwrite was enqueued: {still_busy}");
        assert!(still_busy, "prelude too short: the test would not catch a missing wait");

        let got_a = out_a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got_b = out_b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let ex = [ea, eb];
        let ref_a = reference_decode(&s, &ex, &x, &[0], &[true], &[0.7], 1);
        let ref_b = reference_decode(&s, &ex, &x, &[1], &[true], &[0.7], 1);
        let (err_a, err_b) = (rel_l2(&got_a, &ref_a), rel_l2(&got_b, &ref_b));
        let (cross_a, cross_b) = (rel_l2(&got_a, &ref_b), rel_l2(&got_b, &ref_a));
        println!("ordering (rel L2): first run vs A {err_a:.5} (vs B {cross_a:.3}), second run vs B {err_b:.5} (vs A {cross_b:.3})");
        assert!(cross_a > 0.5 && cross_b > 0.5, "A and B are not distinguishable");
        assert!(err_a <= 1e-3, "first run read the overwritten slot (rel L2 vs A {err_a})");
        assert!(err_b <= 1e-3, "second run did not see the new expert (rel L2 vs B {err_b})");
        let _ = acc;
        drop(c);
        drop(pinned);
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_cache_gpu_suite"]
    fn cuda_pageable_source_sync() {
        let Some((_g, dev)) = gpu() else { return };
        let pinned_before = crate::serving::swap::PinnedAccountant::global().bytes();
        let s = ExpertShape { hidden: 256, inter: 128 };
        let e = make_expert(&s, 9);
        let src = HostExpertRef { ptr: e.blob.as_ptr(), len: e.blob.len(), pinned: false };
        let mut c = VramExpertCache::new(&dev, s, 4, &[2]).unwrap();
        c.install(0, 1, 3, src).unwrap();
        let st = c.copy_stats();
        assert_eq!((st.sync_installs, st.async_installs), (1, 0));
        // The bounce buffer is pinned and accounted.
        assert!(crate::serving::swap::PinnedAccountant::global().bytes() > pinned_before);
        // The copy is complete on return (the source may be dropped/reused).
        assert!(c.copy.as_ref().unwrap().s1.context().bind_to_thread().is_ok());
        c.publish_writes().unwrap();

        let mut rng = Rng(4);
        let x = rng.vec(s.hidden, 1.0);
        let xt = Tensor::from_slice(&x, (1, s.hidden), &dev).unwrap();
        let wt = Tensor::from_slice(&[1.0f32, 0.5], 2, &dev).unwrap();
        let (slot_ids, hit) = c.build_slot_ids(0, &[3, 0]);
        assert_eq!(slot_ids, vec![1, -1]);
        let out = run_slot_experts(&c, 0, &xt, &slot_ids, &wt, 2, false, DType::F32).unwrap();
        let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let experts = [make_expert(&s, 0), make_expert(&s, 0), make_expert(&s, 0), e];
        check_decode("pageable install", &got, &s, &experts, &x, &[3, 0], &hit, &[1.0, 0.5], 2);
        assert!(got[s.hidden..].iter().all(|v| v.to_bits() == 0), "miss row not 0");
        drop(c);
        assert_eq!(crate::serving::swap::PinnedAccountant::global().bytes(), pinned_before);
    }

    #[test]
    #[ignore = "GPU: run in a child process by cuda_cache_gpu_suite"]
    fn cuda_hit_gemm_timing_t1() {
        // Qwen3-30B-A3B shapes: one layer, 16 slots, T=1, k=8 with 6 hits.
        let Some((_g, dev)) = gpu() else { return };
        let s = ExpertShape { hidden: 2048, inter: 768 };
        let e = make_expert(&s, 5);
        let mut c = VramExpertCache::new(&dev, s, 128, &[16]).unwrap();
        for slot in 0..16u32 {
            let src = HostExpertRef { ptr: e.blob.as_ptr(), len: e.blob.len(), pinned: false };
            c.install(0, slot, slot * 8, src).unwrap();
        }
        c.publish_writes().unwrap();
        let topk_ids: Vec<u32> = vec![0, 8, 3, 16, 24, 5, 32, 40];
        let (slot_ids, hit) = c.build_slot_ids(0, &topk_ids);
        assert_eq!(hit.iter().filter(|h| **h).count(), 6);
        let xt = Tensor::from_vec(Rng(1).vec(s.hidden, 1.0), (1, s.hidden), &dev).unwrap();
        let wt = Tensor::from_slice(&[0.125f32; 8], 8, &dev).unwrap();
        let rt = SlotRouting::from_slot_ids(&slot_ids);
        let (sorted, eids) = rt.upload(&dev).unwrap();
        let s0 = stream0(&dev);
        for _ in 0..5 {
            run_slot_experts_routed(&c, 0, &xt, &sorted, &eids, &wt, 8, false, DType::F32).unwrap();
        }
        s0.synchronize().unwrap();
        let iters = 50;
        let ctx = s0.context();
        let e0 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        let e1 = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        let t0 = std::time::Instant::now();
        e0.record(&s0).unwrap();
        for _ in 0..iters {
            run_slot_experts_routed(&c, 0, &xt, &sorted, &eids, &wt, 8, false, DType::F32).unwrap();
        }
        e1.record(&s0).unwrap();
        let host_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gpu_us = e0.elapsed_ms(&e1).unwrap() as f64 * 1e3 / iters as f64;
        // Including the two routing uploads (run_slot_experts).
        s0.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            run_slot_experts(&c, 0, &xt, &slot_ids, &wt, 8, false, DType::F32).unwrap();
        }
        s0.synchronize().unwrap();
        let with_upload_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "hit GEMMs (1 layer, T=1, k=8, 6 hits, 16 slots, 2048x768): GPU {gpu_us:.1} us/layer (events), host enqueue {host_us:.1} us/layer, with routing upload {with_upload_us:.1} us/layer (wall)"
        );
        assert!(gpu_us > 0.0);
    }
}
