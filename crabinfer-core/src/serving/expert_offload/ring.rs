//! Transient expert ring for prefill streaming (plan 14-06, Pattern 5; 14-08
//! reuses it for prefetch).
//!
//! `R` Q4_0 slots shared by every MoE layer, split into two halves that
//! alternate between batches (double buffering). Each half is one "layer" of a
//! private [`VramExpertCache`], so the cache's stream protocol gives the ordering
//! for free:
//! - [`TransientRing::stage`] evicts the half, then installs each expert on the
//!   ring's copy stream S1. Every install first makes S1 wait on the half's
//!   last-use event (recorded on S0 after the GEMMs that read the previous batch
//!   in that half), so a slot is never overwritten while a kernel still reads it.
//! - `publish_writes` (S1 record -> S0 wait) orders the batch's GEMMs after its
//!   copies; batch b+1's copies into the other half overlap batch b's GEMMs.
//! - [`TransientRing::mark_used`] records the half's last-use event.
//!
//! Only pinned arena experts are staged (Pitfall 7: a pageable source would block
//! the host on a bounce copy). The ring never touches the decode cache: prefill
//! streaming admits nothing.
//!
//! 14-08 (next-layer prefetch, OFFL-07) adds two prefetch partitions after the
//! halves ([`TransientRing::with_prefetch`]). Experts predicted at layer `l` for
//! layer `l + 1` go to partition `(l + 1) % 2`, so layer `l + 1`'s own prefill
//! batches (halves) never overwrite them, and staging for `l + 2` (at layer
//! `l + 1`) goes to the other partition while `l + 1`'s GEMMs read this one.
//! The same last-use / publish protocol orders every copy. A prefetch-only ring
//! (no halves) may live on the host backend (CPU device: memcpy, any source).

use candle_core::{Device, Result};

use super::cache::VramExpertCache;
use super::{ExpertShape, HostExpertRef};

/// Default ring slots (`OffloadConfig::ring_slots`).
pub const DEFAULT_RING_SLOTS: usize = 32;

fn err(m: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(m.into())
}

/// Prefetch partitions (alternating by target layer parity).
pub const PREFETCH_PARTS: usize = 2;

/// Partition sizes of a ring ([`TransientRing::with_prefetch`]'s layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingParts {
    pub halves: usize,
    pub half_slots: usize,
    /// Slots per prefetch partition ([`PREFETCH_PARTS`] of them; 0 = none).
    pub pf_slots: usize,
}

impl RingParts {
    /// No halves and no prefetch partitions (no ring is allocated).
    pub fn is_empty(&self) -> bool {
        self.halves == 0 && self.pf_slots == 0
    }

    pub fn total_slots(&self) -> usize {
        self.halves * self.half_slots + if self.pf_slots > 0 { PREFETCH_PARTS * self.pf_slots } else { 0 }
    }
}

/// The ring layout for `ring_slots` prefill slots and `pf_slots` prefetch
/// slots per partition: halves exist on CUDA with `ring_slots > 0` only. The
/// allocator and the planner (17-07: ring VRAM of an offload row) both use it.
pub fn ring_parts(ring_slots: usize, num_experts: usize, pf_slots: usize, cuda: bool) -> RingParts {
    let (halves, half_slots) = if ring_slots == 0 || !cuda {
        (0, 0)
    } else {
        let r = ring_slots.min(2 * num_experts);
        if r >= 2 {
            (2, r / 2)
        } else {
            (1, 1)
        }
    };
    RingParts { halves, half_slots, pf_slots: pf_slots.min(num_experts) }
}

/// R shared Q4_0 slots in two alternating halves, plus optional prefetch
/// partitions.
pub struct TransientRing {
    cache: VramExpertCache,
    halves: usize,
    half_slots: usize,
    next: usize,
    /// Experts staged so far (tests / metrics; halves and prefetch).
    staged: u64,
    /// Slots per prefetch partition (0 = no prefetch partitions).
    pf_slots: usize,
    /// MoE layer whose prediction each prefetch partition holds.
    pf_target: [Option<usize>; PREFETCH_PARTS],
}

impl TransientRing {
    /// `None` unless the device is CUDA and `ring_slots > 0`.
    pub fn new(device: &Device, shape: ExpertShape, num_experts: usize, ring_slots: usize) -> Result<Option<Self>> {
        Self::with_prefetch(device, shape, num_experts, ring_slots, 0)
    }

    /// Prefill halves (CUDA and `ring_slots > 0` only) plus two prefetch
    /// partitions of `pf_slots` each (any backend). `None` when neither exists.
    pub fn with_prefetch(
        device: &Device,
        shape: ExpertShape,
        num_experts: usize,
        ring_slots: usize,
        pf_slots: usize,
    ) -> Result<Option<Self>> {
        let cuda = device.is_cuda();
        let parts = ring_parts(ring_slots, num_experts, pf_slots, cuda);
        if parts.is_empty() {
            return Ok(None);
        }
        let (halves, half_slots, pf_slots) = (parts.halves, parts.half_slots, parts.pf_slots);
        let mut parts = vec![half_slots; halves];
        if pf_slots > 0 {
            parts.extend([pf_slots; PREFETCH_PARTS]);
        }
        let cache = VramExpertCache::new(device, shape, num_experts, &parts)?;
        if cuda && !cache.is_gpu() {
            return Ok(None);
        }
        Ok(Some(Self { cache, halves, half_slots, next: 0, staged: 0, pf_slots, pf_target: [None; PREFETCH_PARTS] }))
    }

    /// Experts per batch (slots of one half; 0 = no prefill halves).
    pub fn batch_slots(&self) -> usize {
        self.half_slots
    }

    /// True when the ring has prefill halves (prefill streaming possible).
    pub fn has_halves(&self) -> bool {
        self.halves > 0
    }

    /// Slots per prefetch partition (0 = no prefetch).
    pub fn prefetch_slots(&self) -> usize {
        self.pf_slots
    }

    pub fn total_slots(&self) -> usize {
        self.cache.total_slots()
    }

    pub fn bytes(&self) -> usize {
        self.cache.total_bytes()
    }

    pub fn staged(&self) -> u64 {
        self.staged
    }

    /// The slot store (GEMMs run over `cache().slot_tensors(half)`).
    pub fn cache(&self) -> &VramExpertCache {
        &self.cache
    }

    /// Stage `experts` (`<= batch_slots()`, pinned sources) into the next half.
    /// Returns the half and the bytes copied H2D. The half's slot ids map exactly
    /// these experts (`cache().build_slot_ids(half, ..)`).
    pub fn stage(&mut self, experts: &[(u32, HostExpertRef)]) -> Result<(usize, u64)> {
        if self.halves == 0 {
            return Err(err("ring: no prefill halves (prefetch-only ring)"));
        }
        if experts.len() > self.half_slots {
            return Err(err(format!("ring: batch of {} > {} slots", experts.len(), self.half_slots)));
        }
        let half = self.next % self.halves;
        self.next = self.next.wrapping_add(1);
        for s in 0..self.half_slots as u32 {
            self.cache.evict(half, s);
        }
        let mut bytes = 0;
        for (i, &(e, src)) in experts.iter().enumerate() {
            if !src.pinned {
                return Err(err(format!("ring: expert {e} is pageable (only pinned experts stream)")));
            }
            bytes += self.cache.install(half, i as u32, e, src)?;
        }
        self.cache.publish_writes()?;
        self.staged += experts.len() as u64;
        Ok((half, bytes))
    }

    /// Record the half's last-use event (after its GEMMs were enqueued on S0).
    pub fn mark_used(&mut self, half: usize) -> Result<()> {
        self.cache.mark_layer_used(half)
    }

    /// Ring "layer" (index into [`Self::cache`]) of the prefetch partition for
    /// target MoE layer `target`.
    fn pf_layer(&self, target: usize) -> usize {
        self.halves + target % PREFETCH_PARTS
    }

    /// Stage `experts` (`<= prefetch_slots()`) predicted for MoE layer `target`
    /// into partition `target % 2`. On the GPU only pinned sources are allowed.
    /// Waits (on S1) for the partition's last use, publishes the writes.
    /// Returns (ring layer, bytes copied).
    pub fn stage_prefetch(&mut self, target: usize, experts: &[(u32, HostExpertRef)]) -> Result<(usize, u64)> {
        if self.pf_slots == 0 {
            return Err(err("ring: no prefetch partitions"));
        }
        if experts.len() > self.pf_slots {
            return Err(err(format!("ring: prefetch of {} > {} slots", experts.len(), self.pf_slots)));
        }
        let layer = self.pf_layer(target);
        for s in 0..self.pf_slots as u32 {
            self.cache.evict(layer, s);
        }
        self.pf_target[target % PREFETCH_PARTS] = None;
        let gpu = self.cache.is_gpu();
        let mut bytes = 0;
        for (i, &(e, src)) in experts.iter().enumerate() {
            if gpu && !src.pinned {
                return Err(err(format!("ring: expert {e} is pageable (only pinned experts prefetch)")));
            }
            bytes += self.cache.install(layer, i as u32, e, src)?;
        }
        self.cache.publish_writes()?;
        self.staged += experts.len() as u64;
        self.pf_target[target % PREFETCH_PARTS] = Some(target);
        Ok((layer, if gpu { bytes } else { 0 }))
    }

    /// Ring layer holding the prefetch for MoE layer `target`, if any.
    pub fn prefetched(&self, target: usize) -> Option<usize> {
        (self.pf_slots > 0 && self.pf_target[target % PREFETCH_PARTS] == Some(target)).then(|| self.pf_layer(target))
    }

    /// Experts staged for `target` (empty if none).
    pub fn prefetched_experts(&self, target: usize) -> Vec<u32> {
        self.prefetched(target)
            .map(|l| self.cache.residents(l).into_iter().flatten().collect())
            .unwrap_or_default()
    }

    /// Done with `target`'s prefetch: record the partition's last-use event
    /// (after its GEMMs were enqueued) and forget the mapping.
    pub fn release_prefetch(&mut self, target: usize) -> Result<()> {
        if let Some(l) = self.prefetched(target) {
            self.cache.mark_layer_used(l)?;
            self.pf_target[target % PREFETCH_PARTS] = None;
        }
        Ok(())
    }

    /// Startup probe: pinned arena -> ring H2D bandwidth in GB/s on the ring's
    /// copy stream (CUDA events), copying `srcs` round-robin into half 0 until
    /// `target_bytes` moved. `None` without pinned sources.
    #[cfg(feature = "cuda")]
    pub fn probe_h2d(&mut self, shape: &ExpertShape, srcs: &[HostExpertRef], target_bytes: usize) -> Option<f64> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let srcs: Vec<HostExpertRef> = srcs.iter().copied().filter(|s| s.pinned).collect();
        if srcs.is_empty() {
            return None;
        }
        let (s0, s1) = self.cache.streams()?;
        let (g, u, d) = self.cache.slot_tensors(0)?;
        let dst = [g.device_ptr().ok()? as u64, u.device_ptr().ok()? as u64, d.device_ptr().ok()? as u64];
        let projs = [super::ExpertProj::Gate, super::ExpertProj::Up, super::ExpertProj::Down];
        let eb = shape.expert_bytes();
        let n = target_bytes.div_ceil(eb).clamp(1, 4096);
        let slots0 = self.cache.capacity(0).max(1);
        s1.context().bind_to_thread().ok()?;
        // The ring is idle at startup, but be explicit: nothing pending on S0/S1.
        s0.synchronize().ok()?;
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = s1.record_event(flags).ok()?;
        for i in 0..n {
            let src = srcs[i % srcs.len()];
            let slot = i % slots0;
            for (j, p) in projs.iter().enumerate() {
                let pb = shape.proj_bytes(*p);
                let from = src.proj(shape, *p);
                let to = dst[j] + (slot * pb) as u64;
                // SAFETY: destination inside half 0's slot tensors; pinned arena source.
                let r = unsafe { sys::cuMemcpyHtoDAsync_v2(to, from.ptr as *const _, pb, s1.cu_stream()) };
                if r != sys::CUresult::CUDA_SUCCESS {
                    tracing::warn!("ring probe H2D failed: {r:?}");
                    let _ = s1.synchronize();
                    return None;
                }
            }
        }
        let end = s1.record_event(flags).ok()?;
        let ms = start.elapsed_ms(&end).ok()? as f64;
        let _ = s1.synchronize();
        // Ring layer 0 now holds probe bytes; its mapping is empty (staging evicts anyway).
        for s in 0..slots0 as u32 {
            self.cache.evict(0, s);
        }
        (ms > 0.0).then(|| (n * eb) as f64 / (ms * 1e-3) / 1e9)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_cpu_is_none() {
        let s = ExpertShape { hidden: 64, inter: 32 };
        assert!(TransientRing::new(&Device::Cpu, s, 8, 32).unwrap().is_none());
        assert!(TransientRing::with_prefetch(&Device::Cpu, s, 8, 32, 0).unwrap().is_none());
    }

    /// 14-08: a prefetch-only ring on the host backend (memcpy, pageable sources).
    #[test]
    fn host_ring_prefetch_partitions() {
        let s = ExpertShape { hidden: 64, inter: 32 };
        let eb = s.expert_bytes();
        let mut r = TransientRing::with_prefetch(&Device::Cpu, s, 8, 32, 2).unwrap().expect("host prefetch ring");
        assert!(!r.has_halves());
        assert_eq!((r.prefetch_slots(), r.total_slots(), r.bytes()), (2, 4, 4 * eb));
        assert!(r.stage(&[]).is_err(), "no prefill halves on the host");
        let blobs: Vec<Vec<u8>> = (0..8u8).map(|e| vec![e; eb]).collect();
        let src = |e: u32| HostExpertRef { ptr: blobs[e as usize].as_ptr(), len: eb, pinned: false };
        let (l1, bytes) = r.stage_prefetch(1, &[(5, src(5)), (6, src(6))]).unwrap();
        assert_eq!(bytes, 0, "host copies are not PCIe");
        let (l2, _) = r.stage_prefetch(2, &[(3, src(3))]).unwrap();
        assert_ne!(l1, l2, "alternate partitions by target parity");
        assert_eq!(r.prefetched(1), Some(l1));
        assert_eq!(r.prefetched_experts(1), vec![5, 6]);
        assert_eq!(r.prefetched(3), None, "partition 1 holds target 1, not 3");
        let slot = r.cache().slot_of(l1, 6).unwrap();
        let blob = r.cache().host_slot(l1, slot).unwrap();
        assert!(unsafe { blob.as_slice() }.iter().all(|&b| b == 6));
        r.release_prefetch(1).unwrap();
        assert_eq!(r.prefetched(1), None);
        assert_eq!(r.prefetched_experts(2), vec![3]);
        assert!(r.stage_prefetch(1, &[(0, src(0)), (1, src(1)), (2, src(2))]).is_err(), "over capacity");
        assert_eq!(r.staged(), 3);
    }
}
