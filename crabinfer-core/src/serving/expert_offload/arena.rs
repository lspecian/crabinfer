//! Host expert arena (OFFL-01): every routed expert's Q4_0 blob
//! (`[gate][up][down]`, see [`ExpertShape`]) in one anonymous mapping.
//!
//! - Linux: `mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE)` + `MADV_HUGEPAGE`.
//!   Pages are faulted by this process, so they are memcg-charged.
//! - Pinning: chunk by chunk (about 1 GiB, expert-aligned, page-aligned starts) with
//!   `cuMemHostRegister_v2(PORTABLE)`. A chunk that fails to pin, or that does not
//!   fit the pin budget, stays pageable: the bytes are identical, only PCIe paths
//!   must skip it (Pitfall 7). Never `alloc_pinned`: it is write-combined (Pitfall 2).
//! - Accounting: each pinned chunk is added to `PinnedAccountant::global()` and
//!   subtracted after `cuMemHostUnregister` on drop (Pitfall 15).
//!
//! **Write before pin.** All writes (`expert_mut`, `layer_experts_mut`) happen
//! before [`HostExpertArena::pin`]; the arena is treated as read-only afterwards.
//! Writes need `&mut self`, so a shared `&HostExpertArena` (Send + Sync) is read-only.

use std::ops::Range;
use std::ptr::NonNull;
use std::time::Instant;

use candle_core::{Device, Result};

use super::budget::HostRamReservation;
use super::{ExpertShape, HostExpertRef};
#[cfg(feature = "cuda")]
use crate::serving::swap::PinnedAccountant;

/// Default pin chunk size (1 GiB).
pub const DEFAULT_CHUNK_BYTES: usize = 1 << 30;
/// Chunk starts are aligned to this so no host page is shared by two chunks
/// (registering an already-registered page fails with HOST_MEMORY_ALREADY_REGISTERED).
pub const CHUNK_ALIGN: usize = 4096;

fn round_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// Expert placement in the arena. Index = `moe_layer * num_experts + expert`
/// ("layer" is the MoE-layer index; dense layers are excluded, the caller maps
/// model layer -> MoE index). Experts never straddle a chunk; each chunk starts on
/// a [`CHUNK_ALIGN`] boundary. When `expert_bytes` is a page multiple (Qwen3-30B-A3B:
/// 648 pages) there is no padding and `offset(l, e) == (l * E + e) * expert_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaLayout {
    pub num_layers: usize,
    pub num_experts: usize,
    pub shape: ExpertShape,
    pub experts_per_chunk: usize,
}

impl ArenaLayout {
    /// `experts_per_chunk = max(1, max_chunk_bytes / expert_bytes)`.
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        shape: ExpertShape,
        max_chunk_bytes: usize,
    ) -> Self {
        let eb = shape.expert_bytes().max(1);
        Self { num_layers, num_experts, shape, experts_per_chunk: (max_chunk_bytes / eb).max(1) }
    }

    pub fn expert_bytes(&self) -> usize {
        self.shape.expert_bytes()
    }

    pub fn num_slots(&self) -> usize {
        self.num_layers * self.num_experts
    }

    pub fn num_chunks(&self) -> usize {
        self.num_slots().div_ceil(self.experts_per_chunk)
    }

    /// Byte distance between chunk starts.
    fn chunk_stride(&self) -> usize {
        round_up(self.experts_per_chunk * self.expert_bytes(), CHUNK_ALIGN)
    }

    fn index(&self, moe_layer: usize, expert: usize) -> usize {
        assert!(
            moe_layer < self.num_layers && expert < self.num_experts,
            "arena index ({moe_layer}, {expert}) out of range ({} x {})",
            self.num_layers,
            self.num_experts
        );
        moe_layer * self.num_experts + expert
    }

    pub fn chunk_of(&self, moe_layer: usize, expert: usize) -> usize {
        self.index(moe_layer, expert) / self.experts_per_chunk
    }

    pub fn offset(&self, moe_layer: usize, expert: usize) -> usize {
        let i = self.index(moe_layer, expert);
        let c = i / self.experts_per_chunk;
        c * self.chunk_stride() + (i - c * self.experts_per_chunk) * self.expert_bytes()
    }

    /// Byte range of the experts in chunk `c` (padding excluded).
    /// Chunks whose experts all lie in the first `slots` layer-major slots.
    pub fn chunks_complete(&self, slots: usize) -> usize {
        if slots >= self.num_slots() {
            self.num_chunks()
        } else {
            slots / self.experts_per_chunk
        }
    }

    pub fn chunk_range(&self, c: usize) -> Range<usize> {
        assert!(c < self.num_chunks(), "chunk {c} out of range ({})", self.num_chunks());
        let first = c * self.experts_per_chunk;
        let n = (self.num_slots() - first).min(self.experts_per_chunk);
        let start = c * self.chunk_stride();
        start..start + n * self.expert_bytes()
    }

    /// Mapping length in use (end of the last chunk).
    pub fn total_bytes(&self) -> usize {
        if self.num_slots() == 0 {
            return 0;
        }
        self.chunk_range(self.num_chunks() - 1).end
    }
}

/// Pinning options. Only a test hook today.
#[derive(Debug, Clone, Default)]
pub struct PinOptions {
    /// Test hook: chunks whose register is reported as failed (no driver call).
    #[cfg(any(test, feature = "test-fixtures"))]
    pub fail_chunks: Vec<usize>,
}

impl PinOptions {
    #[cfg(feature = "cuda")]
    #[allow(unused_variables)]
    fn forced_fail(&self, c: usize) -> bool {
        #[cfg(any(test, feature = "test-fixtures"))]
        {
            self.fail_chunks.contains(&c)
        }
        #[cfg(not(any(test, feature = "test-fixtures")))]
        {
            false
        }
    }
}

/// Result of [`HostExpertArena::pin`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PinReport {
    pub pinned_bytes: u64,
    pub pageable_bytes: u64,
    pub pinned_chunks: Vec<usize>,
    pub failed_chunks: Vec<usize>,
    pub elapsed_ms: u64,
    /// Why nothing was pinned (e.g. "no CUDA device"), if applicable.
    pub reason: Option<String>,
}

#[derive(Debug, Clone)]
struct ChunkState {
    range: Range<usize>,
    pinned: bool,
}

enum Backing {
    #[cfg(target_os = "linux")]
    Mmap { map_len: usize },
    #[cfg(not(target_os = "linux"))]
    Heap(#[allow(dead_code)] Box<[u8]>),
}

/// See the module docs.
pub struct HostExpertArena {
    base: NonNull<u8>,
    len: usize,
    layout: ArenaLayout,
    chunks: Vec<ChunkState>,
    thp: bool,
    backing: Backing,
    #[cfg(feature = "cuda")]
    ctx: Option<std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>>,
    /// Optional host-RAM reservation tied to the arena's lifetime (released after unmap).
    reservation: Option<HostRamReservation>,
}

// SAFETY: the mapping is owned exclusively by the arena; mutation requires
// `&mut self`, and shared access is read-only.
unsafe impl Send for HostExpertArena {}
unsafe impl Sync for HostExpertArena {}

impl HostExpertArena {
    /// Map (zeroed, lazily faulted) memory for `layout`. Nothing is pinned yet.
    pub fn allocate(layout: ArenaLayout) -> Result<Self> {
        layout.shape.validate().map_err(candle_core::Error::Msg)?;
        let len = layout.total_bytes();
        if len == 0 {
            return Err(candle_core::Error::Msg("expert arena: layout has no experts".to_string()));
        }
        let chunks = (0..layout.num_chunks())
            .map(|c| ChunkState { range: layout.chunk_range(c), pinned: false })
            .collect();

        #[cfg(target_os = "linux")]
        let (base, thp, backing) = unsafe {
            let map_len = round_up(len, CHUNK_ALIGN);
            let p = libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                return Err(candle_core::Error::Msg(format!(
                    "expert arena: mmap of {len} bytes failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let thp = libc::madvise(p, map_len, libc::MADV_HUGEPAGE) == 0;
            if !thp {
                tracing::warn!(
                    "expert arena: madvise(MADV_HUGEPAGE) failed ({}); continuing with 4 KiB pages",
                    std::io::Error::last_os_error()
                );
            }
            (NonNull::new(p as *mut u8).expect("mmap returned null"), thp, Backing::Mmap { map_len })
        };

        #[cfg(not(target_os = "linux"))]
        let (base, thp, backing) = {
            let mut b = vec![0u8; len].into_boxed_slice();
            let p = NonNull::new(b.as_mut_ptr()).expect("non-null heap");
            (p, false, Backing::Heap(b))
        };

        tracing::info!(
            "expert arena: {} MoE layers x {} experts, {:.2} GiB in {} chunks ({} experts/chunk), THP {}",
            layout.num_layers,
            layout.num_experts,
            len as f64 / (1u64 << 30) as f64,
            layout.num_chunks(),
            layout.experts_per_chunk,
            if thp { "advised" } else { "off" },
        );

        Ok(Self {
            base,
            len,
            layout,
            chunks,
            thp,
            backing,
            #[cfg(feature = "cuda")]
            ctx: None,
            reservation: None,
        })
    }

    pub fn layout(&self) -> &ArenaLayout {
        &self.layout
    }

    pub fn total_bytes(&self) -> usize {
        self.len
    }

    pub fn thp_advised(&self) -> bool {
        self.thp
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn chunk_pinned(&self, c: usize) -> bool {
        self.chunks[c].pinned
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.chunks.iter().filter(|c| c.pinned).map(|c| c.range.len() as u64).sum()
    }

    /// Tie a host-RAM reservation to the arena (released when the arena drops).
    pub fn attach_reservation(&mut self, r: HostRamReservation) {
        self.reservation = Some(r);
    }

    /// The attached reservation, if any (e.g. to `commit()` it after streaming).
    pub fn reservation_mut(&mut self) -> Option<&mut HostRamReservation> {
        self.reservation.as_mut()
    }

    /// Mutable blob of one expert. Must be called before `pin`.
    pub fn expert_mut(&mut self, moe_layer: usize, expert: usize) -> &mut [u8] {
        let off = self.layout.offset(moe_layer, expert);
        let n = self.layout.expert_bytes();
        debug_assert!(off + n <= self.len);
        // SAFETY: in-bounds, exclusive via &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr().add(off), n) }
    }

    /// Disjoint mutable blobs of every expert of `moe_layer`, in expert order
    /// (for rayon `into_par_iter`). Chunk padding may separate them, so a layer is
    /// not exposed as one contiguous slice.
    pub fn layer_experts_mut(&mut self, moe_layer: usize) -> Vec<&mut [u8]> {
        let n = self.layout.expert_bytes();
        let base = self.base.as_ptr();
        (0..self.layout.num_experts)
            .map(|e| {
                let off = self.layout.offset(moe_layer, e);
                debug_assert!(off + n <= self.len);
                // SAFETY: each (layer, expert) range is in-bounds and disjoint from
                // every other; the &mut self borrow covers all returned slices.
                unsafe { std::slice::from_raw_parts_mut(base.add(off), n) }
            })
            .collect()
    }

    /// Read-only view of one expert; `pinned` comes from its chunk.
    pub fn expert(&self, moe_layer: usize, expert: usize) -> HostExpertRef {
        let off = self.layout.offset(moe_layer, expert);
        let c = self.layout.chunk_of(moe_layer, expert);
        HostExpertRef {
            // SAFETY: in-bounds offset.
            ptr: unsafe { self.base.as_ptr().add(off) as *const u8 },
            len: self.layout.expert_bytes(),
            pinned: self.chunks[c].pinned,
        }
    }

    pub fn expert_payload_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.range.len() as u64).sum()
    }

    /// Pin chunks (in `chunk_order`, default ascending) while the pinned total stays
    /// within `budget_bytes`. Already-pinned chunks are skipped. Failures leave the
    /// chunk pageable and are logged. CPU/Metal devices pin nothing.
    #[allow(unused_variables)]
    pub fn pin(
        &mut self,
        device: &Device,
        budget_bytes: u64,
        chunk_order: Option<&[usize]>,
        opts: &PinOptions,
    ) -> PinReport {
        let start = Instant::now();
        let order: Vec<usize> = match chunk_order {
            Some(o) => o.iter().copied().filter(|&c| c < self.chunks.len()).collect(),
            None => (0..self.chunks.len()).collect(),
        };

        #[cfg(feature = "cuda")]
        if let Device::Cuda(cd) = device {
            return self.pin_cuda(cd, budget_bytes, &order, opts, start);
        }

        let reason = "no CUDA device".to_string();
        tracing::info!(
            "expert arena: not pinned ({reason}); all {} chunks pageable",
            self.chunks.len()
        );
        PinReport {
            pinned_bytes: 0,
            pageable_bytes: self.expert_payload_bytes(),
            pinned_chunks: vec![],
            failed_chunks: vec![],
            elapsed_ms: start.elapsed().as_millis() as u64,
            reason: Some(reason),
        }
    }

    #[cfg(feature = "cuda")]
    fn pin_cuda(
        &mut self,
        cd: &candle_core::CudaDevice,
        budget_bytes: u64,
        order: &[usize],
        opts: &PinOptions,
        start: Instant,
    ) -> PinReport {
        use candle_core::cuda_backend::cudarc::driver::sys;

        let ctx = cd.cuda_stream().context().clone();
        if let Err(e) = ctx.bind_to_thread() {
            let reason = format!("could not bind CUDA context: {e}");
            tracing::warn!("expert arena: not pinned ({reason})");
            return PinReport {
                pinned_bytes: self.pinned_bytes(),
                pageable_bytes: self.expert_payload_bytes() - self.pinned_bytes(),
                elapsed_ms: start.elapsed().as_millis() as u64,
                reason: Some(reason),
                ..Default::default()
            };
        }
        self.ctx = Some(ctx);

        let memlock = super::budget::read_memlock_soft();
        let gib = (1u64 << 30) as f64;
        let mib = (1u64 << 20) as f64;
        let mut pinned_total = self.pinned_bytes();
        let mut report = PinReport::default();
        let mut register_secs = 0.0f64;
        for &c in order {
            if self.chunks[c].pinned {
                continue;
            }
            let range = self.chunks[c].range.clone();
            let len = range.len();
            if pinned_total + len as u64 > budget_bytes {
                continue;
            }
            let t = Instant::now();
            let r = if opts.forced_fail(c) {
                sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
            } else {
                // SAFETY: range is inside our mapping; the context is bound.
                unsafe {
                    sys::cuMemHostRegister_v2(
                        self.base.as_ptr().add(range.start) as *mut std::ffi::c_void,
                        len,
                        sys::CU_MEMHOSTREGISTER_PORTABLE,
                    )
                }
            };
            let secs = t.elapsed().as_secs_f64();
            let ms = secs * 1e3;
            if r == sys::CUresult::CUDA_SUCCESS {
                register_secs += secs;
                self.chunks[c].pinned = true;
                PinnedAccountant::global().add(len);
                let before = pinned_total;
                pinned_total += len as u64;
                report.pinned_chunks.push(c);
                match memlock {
                    // Pitfall 3: record on the host that the driver ignores memlock.
                    Some(lim) if pinned_total > lim => tracing::info!(
                        "expert arena: chunk {c} pinned ({:.0} MiB, {ms:.1} ms); pinned total {:.2} GiB {} RLIMIT_MEMLOCK {:.2} GiB (driver does not enforce memlock)",
                        len as f64 / mib,
                        pinned_total as f64 / gib,
                        if before > lim { "above" } else { "crossed" },
                        lim as f64 / gib,
                    ),
                    _ => tracing::debug!(
                        "expert arena: chunk {c} pinned ({:.0} MiB, {ms:.1} ms)",
                        len as f64 / mib
                    ),
                }
            } else {
                tracing::warn!(
                    "expert arena: pinning chunk {c} ({:.0} MiB) failed ({r:?}); it stays pageable (CPU-only)",
                    len as f64 / mib
                );
                report.failed_chunks.push(c);
            }
        }
        report.pinned_bytes = self.pinned_bytes();
        report.pageable_bytes = self.expert_payload_bytes() - report.pinned_bytes;
        report.elapsed_ms = start.elapsed().as_millis() as u64;
        let newly = report
            .pinned_chunks
            .iter()
            .map(|&c| self.chunks[c].range.len() as u64)
            .sum::<u64>() as f64
            / gib;
        tracing::info!(
            "expert arena: pinned {:.2} GiB in {} chunks, pageable {:.2} GiB, {} failed; register {:.0} ms ({:.0} ms/GiB)",
            report.pinned_bytes as f64 / gib,
            report.pinned_chunks.len(),
            report.pageable_bytes as f64 / gib,
            report.failed_chunks.len(),
            register_secs * 1e3,
            if newly > 0.0 { register_secs * 1e3 / newly } else { 0.0 },
        );
        report
    }
}

impl Drop for HostExpertArena {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(ctx) = self.ctx.take() {
            use candle_core::cuda_backend::cudarc::driver::sys;
            let bound = ctx.bind_to_thread();
            for c in self.chunks.iter_mut().filter(|c| c.pinned) {
                let len = c.range.len();
                let r = if bound.is_ok() {
                    // SAFETY: this exact pointer was registered by pin_cuda.
                    unsafe {
                        sys::cuMemHostUnregister(
                            self.base.as_ptr().add(c.range.start) as *mut std::ffi::c_void
                        )
                    }
                } else {
                    sys::CUresult::CUDA_ERROR_INVALID_CONTEXT
                };
                if r != sys::CUresult::CUDA_SUCCESS {
                    tracing::warn!("expert arena: cuMemHostUnregister of chunk failed ({r:?})");
                }
                c.pinned = false;
                PinnedAccountant::global().sub(len);
            }
        }
        match &self.backing {
            #[cfg(target_os = "linux")]
            Backing::Mmap { map_len } => unsafe {
                libc::munmap(self.base.as_ptr() as *mut libc::c_void, *map_len);
            },
            #[cfg(not(target_os = "linux"))]
            Backing::Heap(_) => {}
        }
        // Release the host-RAM reservation only after the memory is gone.
        drop(self.reservation.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> ExpertShape {
        ExpertShape { hidden: 64, inter: 32 }
    }

    #[test]
    fn layout_offsets() {
        let s = small();
        let eb = s.expert_bytes();
        let l = ArenaLayout::new(3, 5, s, 2 * eb);
        assert_eq!(l.experts_per_chunk, 2);
        assert_eq!(l.num_chunks(), 8);
        for c in 0..l.num_chunks() {
            let r = l.chunk_range(c);
            assert_eq!(r.start % CHUNK_ALIGN, 0, "chunk {c} start aligned");
            if c + 1 < l.num_chunks() {
                assert!(r.end <= l.chunk_range(c + 1).start);
            }
        }
        for layer in 0..3 {
            for e in 0..5 {
                let off = l.offset(layer, e);
                let r = l.chunk_range(l.chunk_of(layer, e));
                assert!(off >= r.start && off + eb <= r.end, "no straddle ({layer},{e})");
                assert_eq!(l.chunk_of(layer, e), (layer * 5 + e) / 2);
            }
        }
        // Page-multiple expert size: no padding, the dense formula holds.
        let p = ExpertShape { hidden: 2048, inter: 768 };
        let lp = ArenaLayout::new(3, 5, p, 2 * p.expert_bytes());
        assert_eq!(lp.num_chunks(), 8);
        for layer in 0..3 {
            for e in 0..5 {
                assert_eq!(lp.offset(layer, e), (layer * 5 + e) * p.expert_bytes());
            }
        }
        assert_eq!(lp.total_bytes(), 15 * p.expert_bytes());
    }

    #[test]
    fn layout_real() {
        let s = ExpertShape { hidden: 2048, inter: 768 };
        let l = ArenaLayout::new(48, 128, s, DEFAULT_CHUNK_BYTES);
        assert_eq!(l.total_bytes(), 16_307_453_952);
        assert_eq!(l.experts_per_chunk, 404);
        assert_eq!(l.num_chunks(), 6144usize.div_ceil(404));
    }

    #[test]
    fn arena_write_read() {
        let s = small();
        let eb = s.expert_bytes();
        let l = ArenaLayout::new(3, 5, s, 2 * eb);
        let mut a = HostExpertArena::allocate(l).unwrap();
        for layer in 0..3 {
            for e in 0..5 {
                let v = (layer * 5 + e) as u8;
                a.expert_mut(layer, e)
                    .iter_mut()
                    .enumerate()
                    .for_each(|(i, b)| *b = v ^ (i as u8));
            }
        }
        for (e, blob) in a.layer_experts_mut(2).into_iter().enumerate() {
            assert_eq!(blob[0], (10 + e) as u8);
        }
        for layer in 0..3 {
            for e in 0..5 {
                let r = a.expert(layer, e);
                assert!(!r.pinned);
                let v = (layer * 5 + e) as u8;
                let got = unsafe { r.as_slice() };
                assert_eq!(got.len(), eb);
                assert!(got.iter().enumerate().all(|(i, b)| *b == v ^ (i as u8)));
            }
        }
        let rep = a.pin(&Device::Cpu, u64::MAX, None, &PinOptions::default());
        assert_eq!(rep.pinned_bytes, 0);
        assert_eq!(rep.reason.as_deref(), Some("no CUDA device"));
        assert_eq!(a.pinned_bytes(), 0);
        assert_eq!(rep.pageable_bytes, (15 * eb) as u64);
    }

    #[test]
    fn empty_layout_refused() {
        let l = ArenaLayout::new(0, 5, small(), 1 << 20);
        assert!(HostExpertArena::allocate(l).is_err());
    }

    #[test]
    fn arena_releases_reservation() {
        use super::super::budget::{HostRamAccountant, HostRamInfo, GIB};
        static A: HostRamAccountant = HostRamAccountant::new();
        let info = HostRamInfo { mem_total: 30 * GIB, mem_available: 26 * GIB, ..Default::default() };
        let l = ArenaLayout::new(3, 5, small(), 1 << 20);
        let mut a = HostExpertArena::allocate(l).unwrap();
        a.attach_reservation(A.try_reserve("expert-arena", a.total_bytes() as u64, &info).unwrap());
        assert_eq!(A.pending_bytes(), a.total_bytes() as u64);
        a.reservation_mut().unwrap().commit();
        assert_eq!(A.pending_bytes(), 0);
        assert_eq!(A.reserved_bytes(), a.total_bytes() as u64);
        drop(a);
        assert_eq!(A.reserved_bytes(), 0);
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use super::*;
        use crate::serving::swap::PinnedAccountant;
        use crate::serving::testing::gpu_test_lock;

        fn dev() -> Device {
            Device::new_cuda(0).expect("CUDA device")
        }

        /// 3 chunks of about 8 MiB. hidden 1024 / inter 512 -> 884_736 B (216 pages).
        fn layout_3x8mib() -> ArenaLayout {
            let s = ExpertShape { hidden: 1024, inter: 512 };
            let eb = s.expert_bytes();
            let per = (8 << 20) / eb; // 9 experts per chunk
            ArenaLayout::new(3, per, s, per * eb)
        }

        fn fill(a: &mut HostExpertArena) {
            let l = *a.layout();
            for layer in 0..l.num_layers {
                for (e, b) in a.layer_experts_mut(layer).into_iter().enumerate() {
                    b.fill((layer * 31 + e) as u8);
                }
            }
        }

        fn check(a: &HostExpertArena) {
            let l = *a.layout();
            for layer in 0..l.num_layers {
                for e in 0..l.num_experts {
                    let r = a.expert(layer, e);
                    let s = unsafe { r.as_slice() };
                    assert!(s.iter().all(|b| *b == (layer * 31 + e) as u8));
                }
            }
        }

        #[test]
        fn cuda_pin_and_account() {
            let _g = gpu_test_lock();
            let d = dev();
            let l = layout_3x8mib();
            assert_eq!(l.num_chunks(), 3);
            let base = PinnedAccountant::global().bytes();
            {
                let mut a = HostExpertArena::allocate(l).unwrap();
                fill(&mut a);
                let total: u64 = (0..3).map(|c| l.chunk_range(c).len() as u64).sum();
                let t = Instant::now();
                let rep = a.pin(&d, u64::MAX, None, &PinOptions::default());
                let secs = t.elapsed().as_secs_f64();
                eprintln!(
                    "cuda_pin_and_account: registered {:.1} MiB in {:.2} ms ({:.1} ms/GiB, {:.2} GB/s)",
                    total as f64 / (1 << 20) as f64,
                    secs * 1e3,
                    secs * 1e3 / (total as f64 / (1u64 << 30) as f64),
                    total as f64 / secs / 1e9,
                );
                assert_eq!(rep.pinned_chunks, vec![0, 1, 2]);
                assert!(rep.failed_chunks.is_empty());
                assert_eq!(rep.pinned_bytes, total);
                assert_eq!(PinnedAccountant::global().bytes(), base + total);
                assert!(a.expert(2, 0).pinned);
                // Pinning again is a no-op.
                let again = a.pin(&d, u64::MAX, None, &PinOptions::default());
                assert!(again.pinned_chunks.is_empty());
                assert_eq!(PinnedAccountant::global().bytes(), base + total);
                check(&a);
            }
            assert_eq!(PinnedAccountant::global().bytes(), base);
        }

        #[test]
        fn cuda_pin_partial() {
            let _g = gpu_test_lock();
            let d = dev();
            let l = layout_3x8mib();
            let base = PinnedAccountant::global().bytes();
            {
                let mut a = HostExpertArena::allocate(l).unwrap();
                fill(&mut a);
                let c1 = l.chunk_range(1).len() as u64;
                // Budget = one chunk, profile order puts chunk 1 first.
                let rep = a.pin(&d, c1, Some(&[1, 0, 2]), &PinOptions::default());
                assert_eq!(rep.pinned_chunks, vec![1]);
                assert_eq!(rep.pinned_bytes, c1);
                assert_eq!(PinnedAccountant::global().bytes(), base + c1);
                for layer in 0..3 {
                    for e in 0..l.num_experts {
                        let c = l.chunk_of(layer, e);
                        assert_eq!(a.expert(layer, e).pinned, c == 1, "({layer},{e}) chunk {c}");
                    }
                }
                check(&a);
            }
            assert_eq!(PinnedAccountant::global().bytes(), base);
        }

        #[test]
        fn cuda_pin_failure_fallback() {
            let _g = gpu_test_lock();
            let d = dev();
            let l = layout_3x8mib();
            let base = PinnedAccountant::global().bytes();
            {
                let mut a = HostExpertArena::allocate(l).unwrap();
                fill(&mut a);
                let rep = a.pin(&d, u64::MAX, None, &PinOptions { fail_chunks: vec![1] });
                assert_eq!(rep.pinned_chunks, vec![0, 2]);
                assert_eq!(rep.failed_chunks, vec![1]);
                assert!(!a.chunk_pinned(1));
                assert!(!a.expert(1, 0).pinned);
                assert_eq!(rep.pageable_bytes, l.chunk_range(1).len() as u64);
                assert_eq!(PinnedAccountant::global().bytes(), base + rep.pinned_bytes);
                check(&a);
            }
            assert_eq!(PinnedAccountant::global().bytes(), base);
        }

        /// Pitfall 3 on this host: pin more than RLIMIT_MEMLOCK in 1 GiB chunks.
        /// Needs memlock + 1 GiB of free RAM, so it is opt-in:
        /// `cargo test ... cuda_pin_beyond_memlock -- --ignored --nocapture`.
        #[test]
        #[ignore]
        fn cuda_pin_beyond_memlock() {
            let _g = gpu_test_lock();
            let Some(lim) = crate::serving::expert_offload::budget::read_memlock_soft() else {
                eprintln!("RLIMIT_MEMLOCK unlimited; nothing to check");
                return;
            };
            let d = dev();
            let s = ExpertShape { hidden: 2048, inter: 768 };
            let want = lim + (1u64 << 30);
            let experts = (want as usize).div_ceil(s.expert_bytes());
            let l = ArenaLayout::new(1, experts, s, DEFAULT_CHUNK_BYTES);
            let base = PinnedAccountant::global().bytes();
            {
                let mut a = HostExpertArena::allocate(l).unwrap();
                for b in a.layer_experts_mut(0) {
                    b.fill(0x5A);
                }
                let rep = a.pin(&d, u64::MAX, None, &PinOptions::default());
                let gib = (1u64 << 30) as f64;
                eprintln!(
                    "cuda_pin_beyond_memlock: memlock {:.2} GiB, pinned {:.2} GiB in {} chunks, failed {:?}, {} ms ({:.0} ms/GiB)",
                    lim as f64 / gib,
                    rep.pinned_bytes as f64 / gib,
                    rep.pinned_chunks.len(),
                    rep.failed_chunks,
                    rep.elapsed_ms,
                    rep.elapsed_ms as f64 / (rep.pinned_bytes as f64 / gib),
                );
                assert!(rep.failed_chunks.is_empty(), "driver refused pinning above memlock");
                assert!(rep.pinned_bytes > lim);
            }
            assert_eq!(PinnedAccountant::global().bytes(), base);
        }
    }
}
