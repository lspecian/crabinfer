//! Host memory chunks for the host KV tier: a run of equal-size, 64-byte-aligned
//! slots, reserved through the shared [`HostRamAccountant`] before allocation.
//!
//! Backings:
//! - `Heap`: CPU (and non-CUDA devices). Pages are written so they are resident.
//! - `Pinned`: CUDA. `mmap(MAP_NORESERVE)` + `cuMemHostRegister_v2`, counted in
//!   `PinnedAccountant::global()`. Not the driver's host-allocation API or cudarc's
//!   pinned allocator: those are write-combined (slow CPU reads) and not charged to
//!   the cgroup.
//! - `Pageable`: CUDA fallback when registration fails (correct, slower copies).
//!
//! Drop on CUDA binds the context, synchronizes the SERVING stream (not the whole
//! context, which would also wait on Phase 14's expert ring) so no async copy still
//! targets this memory, unregisters, subtracts from the pinned gauge and unmaps. The
//! accountant reservation is released last.

use std::sync::Arc;

use candle_core::Device;

use super::SkipReason;
use crate::serving::host_ram::{HostRamAccountant, HostRamConsumer, HostRamReservation};
#[cfg(feature = "cuda")]
use crate::serving::swap::PinnedAccountant;

/// Slot alignment inside a chunk.
pub const SLOT_ALIGN: usize = 64;
const PAGE: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkBacking {
    Heap,
    Pinned,
    Pageable,
}

/// Test hooks.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChunkOptions {
    /// Pretend `cuMemHostRegister_v2` failed (exercises the pageable fallback).
    pub fail_register: bool,
}

#[cfg(feature = "cuda")]
type CudaHandles = (
    Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>,
    Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
);

/// One chunk of host slots. See the module docs.
pub struct HostChunk {
    ptr: *mut u8,
    len: usize,
    slot_bytes: usize,
    slots: u32,
    free: Vec<u32>,
    backing: ChunkBacking,
    /// Heap layout (Heap backing only).
    heap_layout: Option<std::alloc::Layout>,
    #[cfg(feature = "cuda")]
    cuda: Option<CudaHandles>,
    register_nanos: u64,
    // Dropped after Drop::drop has freed the memory.
    _resv: HostRamReservation,
}

// SAFETY: the chunk exclusively owns its mapping; it is only mutated through &mut.
unsafe impl Send for HostChunk {}

impl std::fmt::Debug for HostChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostChunk")
            .field("len", &self.len)
            .field("slot_bytes", &self.slot_bytes)
            .field("slots", &self.slots)
            .field("free", &self.free.len())
            .field("backing", &self.backing)
            .finish()
    }
}

/// `slot_bytes` rounded up to [`SLOT_ALIGN`].
pub fn aligned_slot_bytes(slot_bytes: usize) -> usize {
    slot_bytes.max(1).div_ceil(SLOT_ALIGN) * SLOT_ALIGN
}

/// `(slots, len)` of a chunk: at least one slot, whole slots, length page-rounded.
pub fn chunk_geometry(slot_bytes: usize, chunk_bytes: u64) -> (u32, usize) {
    let s = aligned_slot_bytes(slot_bytes);
    let slots = ((chunk_bytes as usize) / s).clamp(1, u32::MAX as usize);
    (slots as u32, (slots * s).div_ceil(PAGE) * PAGE)
}

impl HostChunk {
    /// Reserve, allocate and fault in a chunk. Refusals map to `SkipReason::Floor`/`Cap`;
    /// allocation failure maps to `SkipReason::Floor` (no memory).
    pub fn alloc(
        acct: &Arc<HostRamAccountant>,
        slot_bytes: usize,
        chunk_bytes: u64,
        want_pinned: bool,
        device: &Device,
        opts: ChunkOptions,
    ) -> Result<HostChunk, SkipReason> {
        let sb = aligned_slot_bytes(slot_bytes);
        let (slots, len) = chunk_geometry(slot_bytes, chunk_bytes);
        let resv = acct
            .try_reserve_shared(HostRamConsumer::HostKv, len as u64)
            .map_err(|r| match r.reason_label() {
                "cap" => SkipReason::Cap,
                _ => SkipReason::Floor,
            })?;

        let mut chunk = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(cd) => Self::alloc_cuda(cd, len, want_pinned, opts, resv)?,
            _ => {
                let _ = (want_pinned, opts);
                Self::alloc_heap(len, resv)?
            }
        };
        chunk.slot_bytes = sb;
        chunk.slots = slots;
        chunk.free = (0..slots).rev().collect();
        // Pages are resident now (written or registered): MemAvailable shows them.
        chunk._resv.commit();
        Ok(chunk)
    }

    fn base(len: usize, backing: ChunkBacking, ptr: *mut u8, resv: HostRamReservation) -> HostChunk {
        HostChunk {
            ptr,
            len,
            slot_bytes: 0,
            slots: 0,
            free: vec![],
            backing,
            heap_layout: None,
            #[cfg(feature = "cuda")]
            cuda: None,
            register_nanos: 0,
            _resv: resv,
        }
    }

    fn alloc_heap(len: usize, resv: HostRamReservation) -> Result<HostChunk, SkipReason> {
        let layout = std::alloc::Layout::from_size_align(len, PAGE).map_err(|_| SkipReason::Floor)?;
        // SAFETY: len > 0 (at least one slot).
        let p = unsafe { std::alloc::alloc(layout) };
        if p.is_null() {
            return Err(SkipReason::Floor);
        }
        // Fault the pages in so the commit() below is truthful.
        unsafe { std::ptr::write_bytes(p, 0, len) };
        let mut c = Self::base(len, ChunkBacking::Heap, p, resv);
        c.heap_layout = Some(layout);
        Ok(c)
    }

    #[cfg(feature = "cuda")]
    fn alloc_cuda(
        cd: &candle_core::CudaDevice,
        len: usize,
        want_pinned: bool,
        opts: ChunkOptions,
        resv: HostRamReservation,
    ) -> Result<HostChunk, SkipReason> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        use std::sync::atomic::{AtomicBool, Ordering};
        static WARNED: AtomicBool = AtomicBool::new(false);

        // SAFETY: anonymous private mapping; checked below.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(SkipReason::Floor);
        }
        let p = p as *mut u8;
        let stream = cd.cuda_stream();
        let ctx = stream.context().clone();
        let mut c = Self::base(len, ChunkBacking::Pageable, p, resv);
        c.cuda = Some((ctx.clone(), stream));

        let mut why = String::new();
        if want_pinned {
            if opts.fail_register {
                why = "registration disabled by test hook".into();
            } else if let Err(e) = ctx.bind_to_thread() {
                why = format!("could not bind CUDA context: {e}");
            } else {
                let t = std::time::Instant::now();
                // SAFETY: p..p+len is our mapping; the context is bound.
                let r = unsafe { sys::cuMemHostRegister_v2(p as *mut std::ffi::c_void, len, 0) };
                c.register_nanos = t.elapsed().as_nanos() as u64;
                if r == sys::CUresult::CUDA_SUCCESS {
                    c.backing = ChunkBacking::Pinned;
                    PinnedAccountant::global().add(len);
                    tracing::debug!(
                        "host KV: pinned chunk of {:.1} MiB in {:.2} ms",
                        len as f64 / (1 << 20) as f64,
                        c.register_nanos as f64 / 1e6
                    );
                } else {
                    why = format!("cuMemHostRegister_v2 failed ({r:?})");
                }
            }
        }
        if c.backing == ChunkBacking::Pageable {
            if want_pinned && !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!("host KV: chunk is pageable ({why}); host-tier copies will be slower");
            }
            // Fault the pages in.
            unsafe { std::ptr::write_bytes(p, 0, len) };
        }
        Ok(c)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Slot stride (64-byte aligned).
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    pub fn free_slots(&self) -> usize {
        self.free.len()
    }

    pub fn used_slots(&self) -> usize {
        self.slots as usize - self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.free.len() == self.slots as usize
    }

    pub fn is_full(&self) -> bool {
        self.free.is_empty()
    }

    pub fn backing(&self) -> ChunkBacking {
        self.backing
    }

    /// Time spent in `cuMemHostRegister_v2` (0 for heap/pageable).
    pub fn register_nanos(&self) -> u64 {
        self.register_nanos
    }

    /// Lowest free slot index first.
    pub fn alloc_slot(&mut self) -> Option<u32> {
        self.free.pop()
    }

    pub fn free_slot(&mut self, i: u32) {
        debug_assert!(i < self.slots && !self.free.contains(&i), "double free of slot {i}");
        if i < self.slots {
            self.free.push(i);
        }
    }

    pub fn slot_ptr(&self, i: u32) -> *mut u8 {
        assert!(i < self.slots, "slot {i} out of range ({} slots)", self.slots);
        // SAFETY: i < slots, slots * slot_bytes <= len.
        unsafe { self.ptr.add(i as usize * self.slot_bytes) }
    }
}

impl Drop for HostChunk {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some((ctx, stream)) = self.cuda.take() {
            use candle_core::cuda_backend::cudarc::driver::sys;
            let bound = ctx.bind_to_thread();
            if bound.is_ok() {
                if let Err(e) = stream.synchronize() {
                    tracing::warn!("host KV: stream synchronize before freeing a chunk failed: {e}");
                }
            }
            if self.backing == ChunkBacking::Pinned {
                let r = if bound.is_ok() {
                    // SAFETY: this exact pointer was registered in alloc_cuda.
                    unsafe { sys::cuMemHostUnregister(self.ptr as *mut std::ffi::c_void) }
                } else {
                    sys::CUresult::CUDA_ERROR_INVALID_CONTEXT
                };
                if r != sys::CUresult::CUDA_SUCCESS {
                    tracing::warn!("host KV: cuMemHostUnregister failed ({r:?})");
                }
                PinnedAccountant::global().sub(self.len);
            }
            // SAFETY: our mapping of exactly len bytes.
            unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
            return;
        }
        if let Some(l) = self.heap_layout.take() {
            // SAFETY: allocated with this layout in alloc_heap.
            unsafe { std::alloc::dealloc(self.ptr, l) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::host_ram::{HostRamInfo, RamProbe};

    const GIB: u64 = 1 << 30;

    pub(crate) fn acct(avail: u64, floor: u64, cap: Option<u64>) -> Arc<HostRamAccountant> {
        let p: RamProbe = Arc::new(move || HostRamInfo {
            mem_total: avail,
            mem_available: avail,
            ..Default::default()
        });
        HostRamAccountant::shared_with_probe(floor, cap, p)
    }

    #[test]
    fn host_kv_chunk_heap_alloc() {
        let a = acct(GIB, 0, None);
        let c = HostChunk::alloc(&a, 8192, 64 << 10, true, &Device::Cpu, ChunkOptions::default()).unwrap();
        assert_eq!(c.slots(), 8);
        assert_eq!(c.len(), 65536);
        assert_eq!(c.backing(), ChunkBacking::Heap);
        assert_eq!(a.reserved(HostRamConsumer::HostKv), 65536);
        assert_eq!(a.pending_bytes(), 0, "committed once resident");
        drop(c);
        assert_eq!(a.reserved(HostRamConsumer::HostKv), 0);
        assert_eq!(a.reserved_bytes(), 0);
    }

    #[test]
    fn host_kv_chunk_floor_refused() {
        let a = acct(GIB, 2 * GIB, None);
        let e = HostChunk::alloc(&a, 8192, 64 << 10, false, &Device::Cpu, ChunkOptions::default()).unwrap_err();
        assert_eq!(e, SkipReason::Floor);
        assert_eq!(a.reserved_bytes(), 0);
        let c = acct(GIB, 0, Some(32 << 10));
        let e = HostChunk::alloc(&c, 8192, 64 << 10, false, &Device::Cpu, ChunkOptions::default()).unwrap_err();
        assert_eq!(e, SkipReason::Cap);
        assert_eq!(c.reserved_bytes(), 0);
    }

    #[test]
    fn host_kv_chunk_slot_alloc() {
        let a = acct(GIB, 0, None);
        // 8100-byte slots round up to 8128 (127 x 64); 65536 / 8128 = 8 slots.
        let mut c = HostChunk::alloc(&a, 8100, 8 * 8192, false, &Device::Cpu, ChunkOptions::default()).unwrap();
        assert_eq!(c.slot_bytes(), 8128);
        assert_eq!(c.slots(), 8);
        let mut got: Vec<u32> = (0..8).map(|_| c.alloc_slot().unwrap()).collect();
        assert!(c.alloc_slot().is_none());
        assert!(c.is_full());
        for &i in &got {
            assert_eq!(c.slot_ptr(i) as usize % SLOT_ALIGN, 0);
            // Writable over the whole slot.
            unsafe { std::ptr::write_bytes(c.slot_ptr(i), i as u8, 8100) };
        }
        got.sort();
        got.dedup();
        assert_eq!(got.len(), 8);
        c.free_slot(5);
        assert_eq!(c.alloc_slot(), Some(5));
        for i in 0..8 {
            c.free_slot(i);
        }
        assert!(c.is_empty());
    }

    #[test]
    fn host_kv_chunk_geometry() {
        assert_eq!(chunk_geometry(8192, 64 << 10), (8, 65536));
        // A slot bigger than the chunk still gets one slot.
        assert_eq!(chunk_geometry(100_000, 4096), (1, 102_400));
        assert_eq!(aligned_slot_bytes(1), 64);
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use super::*;
        use crate::serving::swap::PinnedAccountant;
        use crate::serving::testing::gpu_test_lock;

        fn dev() -> Device {
            crate::serving::cuda_graphs::new_capturable_cuda_device(0)
                .or_else(|_| Device::new_cuda(0))
                .expect("CUDA device")
        }

        #[test]
        fn cuda_chunk_pinned() {
            let _g = gpu_test_lock();
            let d = dev();
            let a = acct(64 * GIB, 0, None);
            let base = PinnedAccountant::global().bytes();
            let chunk = 64u64 << 20;
            let t = std::time::Instant::now();
            let mut c = HostChunk::alloc(&a, 229_376, chunk, true, &d, ChunkOptions::default()).unwrap();
            let total_ms = t.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "cuda_chunk_pinned: {:.1} MiB chunk, cuMemHostRegister_v2 {:.2} ms, alloc total {:.2} ms",
                c.len() as f64 / (1 << 20) as f64,
                c.register_nanos() as f64 / 1e6,
                total_ms
            );
            assert_eq!(c.backing(), ChunkBacking::Pinned);
            assert_eq!(PinnedAccountant::global().bytes(), base + c.len() as u64);
            assert_eq!(a.reserved(HostRamConsumer::HostKv), c.len() as u64);
            let i = c.alloc_slot().unwrap();
            unsafe { std::ptr::write_bytes(c.slot_ptr(i), 0x5A, c.slot_bytes()) };
            drop(c);
            assert_eq!(PinnedAccountant::global().bytes(), base);
            assert_eq!(a.reserved_bytes(), 0);
        }

        #[test]
        fn cuda_chunk_pageable_fallback() {
            let _g = gpu_test_lock();
            let d = dev();
            let a = acct(64 * GIB, 0, None);
            let base = PinnedAccountant::global().bytes();
            let mut c = HostChunk::alloc(&a, 8192, 1 << 20, true, &d, ChunkOptions { fail_register: true }).unwrap();
            assert_eq!(c.backing(), ChunkBacking::Pageable);
            assert_eq!(PinnedAccountant::global().bytes(), base);
            while let Some(i) = c.alloc_slot() {
                unsafe { std::ptr::write_bytes(c.slot_ptr(i), i as u8, c.slot_bytes()) };
                assert_eq!(unsafe { *c.slot_ptr(i) }, i as u8);
            }
            drop(c);
            assert_eq!(PinnedAccountant::global().bytes(), base);
            assert_eq!(a.reserved_bytes(), 0);
        }
    }
}
