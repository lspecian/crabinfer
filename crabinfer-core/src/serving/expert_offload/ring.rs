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

use candle_core::{Device, Result};

use super::cache::VramExpertCache;
use super::{ExpertShape, HostExpertRef};

/// Default ring slots (`OffloadConfig::ring_slots`).
pub const DEFAULT_RING_SLOTS: usize = 32;

fn err(m: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(m.into())
}

/// R shared Q4_0 slots in two alternating halves.
pub struct TransientRing {
    cache: VramExpertCache,
    halves: usize,
    half_slots: usize,
    next: usize,
    /// Experts staged so far (tests / metrics).
    staged: u64,
}

impl TransientRing {
    /// `None` unless the device is CUDA and `ring_slots > 0`.
    pub fn new(device: &Device, shape: ExpertShape, num_experts: usize, ring_slots: usize) -> Result<Option<Self>> {
        if ring_slots == 0 || !device.is_cuda() {
            return Ok(None);
        }
        let r = ring_slots.min(2 * num_experts);
        let (halves, half_slots) = if r >= 2 { (2, r / 2) } else { (1, 1) };
        let cache = VramExpertCache::new(device, shape, num_experts, &vec![half_slots; halves])?;
        if !cache.is_gpu() {
            return Ok(None);
        }
        Ok(Some(Self { cache, halves, half_slots, next: 0, staged: 0 }))
    }

    /// Experts per batch (slots of one half).
    pub fn batch_slots(&self) -> usize {
        self.half_slots
    }

    pub fn total_slots(&self) -> usize {
        self.halves * self.half_slots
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
        s1.context().bind_to_thread().ok()?;
        // The ring is idle at startup, but be explicit: nothing pending on S0/S1.
        s0.synchronize().ok()?;
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = s1.record_event(flags).ok()?;
        for i in 0..n {
            let src = srcs[i % srcs.len()];
            let slot = i % self.half_slots;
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
        // Half 0 now holds probe bytes; its mapping is empty (stage() evicts anyway).
        for s in 0..self.half_slots as u32 {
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
    }
}
