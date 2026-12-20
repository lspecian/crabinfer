//! CUDA block copier for the host KV tier: async `cuMemcpy{DtoH,HtoD}Async` on the
//! serving stream, coalescing runs of consecutive block ids, refusing to enqueue while
//! the stream is capturing a graph.
//!
//! # Ordering argument
//!
//! Every GPU write to a KV block (reshape_and_cache in the forward pass, copy_blocks for
//! copy-on-write, an H2D restore) is enqueued on the ONE serving stream. A demotion
//! enqueues its D2H read at eviction time, before the block id is handed to its next
//! owner, so every later write to that block id is enqueued after the read and stream
//! order serializes them. A restore's H2D is enqueued before the forward pass that reads
//! the block. No host sync and no event is needed on the hot path; [`CudaCopier::sync`]
//! (serving-stream synchronize) is only used before host memory is freed or reused by
//! the host itself. The old swap path (`cuMemcpyDtoH_v2` on the legacy stream) did not
//! order against the `CU_STREAM_NON_BLOCKING` serving stream; this one does.
//!
//! # Device pointers
//!
//! Base pointers are taken per `(layer, plane)` by matching [`CudaStorageSlice`] for
//! every KV dtype (u8 data and f32 scales for int8/k8v4, f16/bf16/f32 caches), never via
//! a typed (f32-only) slice accessor. The serving context has cudarc event tracking disabled
//! (`cuda_graphs::new_capturable_cuda_device`), so taking the pointer records nothing.
//! The tensors are kept alive by `keepalive` clones; candle never reallocates storage.
//!
//! # Coalescing
//!
//! Items whose block ids are consecutive AND whose host slots are consecutive slots of
//! one chunk (constant pointer pitch) form a run; a run of `r > 1` becomes one
//! `cuMemcpy2DAsync_v2` per `(layer, plane)` (device pitch = plane bytes, host pitch =
//! slot stride). If the driver rejects a 2D copy, that plane falls back to per-block
//! copies and coalescing is disabled for the copier's lifetime.

use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{sys, CudaStream, DevicePtr};
use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::{Device, Storage, Tensor};

use super::copier::{plane_bytes_from_tensors, plane_tensors, HostSlot, KvBlockCopier, SlotLayout};
use super::SkipReason;
use crate::serving::block::BlockId;
use crate::serving::quantization::KvCacheSpec;
use crate::serving::swap::PinnedAccountant;

/// Same-stream async block copier for CUDA KV planes.
pub struct CudaCopier {
    /// `[layer][plane]` CUdeviceptr of block 0.
    bases: Vec<Vec<u64>>,
    layout: SlotLayout,
    stream: sys::CUstream,
    stream_arc: Arc<CudaStream>,
    num_blocks: usize,
    #[allow(dead_code)]
    keepalive: Vec<Tensor>,
    /// Driver copy calls issued (1D + 2D), for tests and diagnostics.
    copies_issued: u64,
    /// 2D copies issued.
    copies_2d: u64,
    /// Set when the driver rejected a 2D copy; all later runs use per-block copies.
    no_2d: bool,
}

// SAFETY: `stream` is a CUstream handle kept valid by `stream_arc`; the tensors are
// Send. The copier is only used by the thread that holds the host KV runtime lock.
unsafe impl Send for CudaCopier {}

fn cu(r: sys::CUresult, what: &str) -> candle_core::Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("host KV copy: {what} failed: {r:?}")
    }
}

/// `CUstreamCaptureStatus` of `stream`; any non-NONE status (active OR invalidated
/// capture) means "do not enqueue".
fn capturing(stream: sys::CUstream) -> bool {
    let mut st = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    // SAFETY: valid stream handle (see CudaCopier), out pointer to a local.
    let r = unsafe { sys::cuStreamIsCapturing(stream, &mut st) };
    // A failed query is treated as capturing: refusing a copy is always safe.
    r != sys::CUresult::CUDA_SUCCESS || st != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
}

/// A run of items: `(start, len, host pitch)`.
type Run = (usize, usize, usize);

/// Group `(block, slot)` pairs into coalescable runs (see the module docs).
fn runs(items: &[(BlockId, HostSlot)], slot_bytes: usize) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let s0 = items[i].1;
        let mut len = 1;
        let mut pitch = 0usize;
        while i + len < items.len() {
            let (pb, ps) = items[i + len - 1];
            let (nb, ns) = items[i + len];
            let d = (ns.ptr as usize).wrapping_sub(ps.ptr as usize);
            let ok = nb == pb + 1
                && ns.chunk == s0.chunk
                && ns.index == ps.index + 1
                && (ns.ptr as usize) > (ps.ptr as usize)
                && d >= slot_bytes
                && (len == 1 || d == pitch);
            if !ok {
                break;
            }
            pitch = d;
            len += 1;
        }
        out.push((i, len, pitch));
        i += len;
    }
    out
}

impl CudaCopier {
    /// Every plane must be a CUDA tensor on `device`'s stream, contiguous from offset 0,
    /// with a supported dtype (u8, f16, bf16, f32), and the per-block bytes must agree
    /// with `spec`.
    pub fn new(
        caches: &[(Tensor, Tensor)],
        scales: Option<&[(Tensor, Tensor)]>,
        num_blocks: usize,
        spec: &KvCacheSpec,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let layout = plane_bytes_from_tensors(caches, scales, num_blocks, spec)?;
        let Device::Cuda(cd) = device else {
            candle_core::bail!("CudaCopier: device is not CUDA");
        };
        let stream_arc = cd.cuda_stream();
        let stream = stream_arc.cu_stream();
        let mut bases = Vec::with_capacity(caches.len());
        let mut keepalive = Vec::new();
        for (l, planes) in plane_tensors(caches, scales).iter().enumerate() {
            let mut row = Vec::with_capacity(planes.len());
            for (p, t) in planes.iter().enumerate() {
                let (st, lay) = t.storage_and_layout();
                if !lay.is_contiguous() || lay.start_offset() != 0 {
                    candle_core::bail!("CudaCopier: layer {l} plane {p} is not contiguous from offset 0");
                }
                let Storage::Cuda(c) = &*st else {
                    candle_core::bail!("CudaCopier: layer {l} plane {p} is not on CUDA");
                };
                if c.device.cuda_stream().cu_stream() != stream {
                    candle_core::bail!(
                        "CudaCopier: layer {l} plane {p} lives on a different CUDA stream than the serving stream"
                    );
                }
                let ptr = match &c.slice {
                    CudaStorageSlice::U8(s) => s.device_ptr(&stream_arc).0,
                    CudaStorageSlice::F16(s) => s.device_ptr(&stream_arc).0,
                    CudaStorageSlice::BF16(s) => s.device_ptr(&stream_arc).0,
                    CudaStorageSlice::F32(s) => s.device_ptr(&stream_arc).0,
                    _ => candle_core::bail!(
                        "CudaCopier: unsupported KV dtype {:?} (layer {l} plane {p})",
                        t.dtype()
                    ),
                };
                row.push(ptr);
                keepalive.push((*t).clone());
            }
            bases.push(row);
        }
        Ok(Self {
            bases,
            layout,
            stream,
            stream_arc,
            num_blocks,
            keepalive,
            copies_issued: 0,
            copies_2d: 0,
            no_2d: false,
        })
    }

    /// Driver copy calls issued so far (1D + 2D).
    pub fn copies_issued(&self) -> u64 {
        self.copies_issued
    }

    /// 2D (coalesced) copies issued so far.
    pub fn copies_2d(&self) -> u64 {
        self.copies_2d
    }

    /// Whether 2D coalescing was disabled after a driver rejection.
    pub fn coalescing_disabled(&self) -> bool {
        self.no_2d
    }

    fn bind(&self) -> candle_core::Result<()> {
        self.stream_arc
            .context()
            .bind_to_thread()
            .map_err(|e| candle_core::Error::Msg(format!("host KV copy: bind CUDA context: {e}")))
    }

    /// Bind, refuse while capturing, validate items.
    fn prologue(&self, blocks: impl Iterator<Item = BlockId>, slots: &[HostSlot]) -> candle_core::Result<()> {
        self.bind()?;
        if capturing(self.stream) {
            candle_core::bail!("host KV copy refused: stream capturing");
        }
        for b in blocks {
            if b >= self.num_blocks {
                candle_core::bail!("host KV copy: block {b} out of range ({} blocks)", self.num_blocks);
            }
        }
        for s in slots {
            if s.ptr.is_null() || s.len < self.layout.slot_bytes {
                candle_core::bail!("host KV copy: bad slot {s:?} (need {} bytes)", self.layout.slot_bytes);
            }
        }
        Ok(())
    }

    /// Enqueue one direction for every `(block, slot)` item.
    fn enqueue(&mut self, items: &[(BlockId, HostSlot)], d2h: bool) -> candle_core::Result<u64> {
        let slots: Vec<HostSlot> = items.iter().map(|(_, s)| *s).collect();
        self.prologue(items.iter().map(|(b, _)| *b), &slots)?;
        let rs = runs(items, self.layout.slot_bytes);
        for l in 0..self.layout.num_layers {
            for p in 0..self.layout.planes_per_layer {
                let pb = self.layout.plane_bytes[p];
                let off = self.layout.offset(l, p);
                let base = self.bases[l][p];
                for &(start, len, pitch) in &rs {
                    let (b0, s0) = items[start];
                    // SAFETY: off + pb <= slot_bytes <= slot.len (checked in prologue).
                    let host0 = unsafe { s0.ptr.add(off) };
                    let dev0 = base + (b0 * pb) as u64;
                    if len > 1 && !self.no_2d {
                        let r = self.copy_2d(host0, dev0, pitch, pb, len, d2h);
                        if r == sys::CUresult::CUDA_SUCCESS {
                            self.copies_issued += 1;
                            self.copies_2d += 1;
                            continue;
                        }
                        tracing::warn!(
                            "host KV: cuMemcpy2DAsync_v2 rejected ({r:?}); falling back to per-block copies"
                        );
                        self.no_2d = true;
                    }
                    for k in 0..len {
                        let (b, s) = items[start + k];
                        // SAFETY: as above.
                        let host = unsafe { s.ptr.add(off) };
                        let dev = base + (b * pb) as u64;
                        // SAFETY: dev..dev+pb is inside the plane allocation (b < num_blocks);
                        // host..host+pb is inside the slot; the stream is valid and bound.
                        let r = unsafe {
                            if d2h {
                                sys::cuMemcpyDtoHAsync_v2(host as *mut _, dev, pb, self.stream)
                            } else {
                                sys::cuMemcpyHtoDAsync_v2(dev, host as *const _, pb, self.stream)
                            }
                        };
                        cu(r, if d2h { "cuMemcpyDtoHAsync_v2" } else { "cuMemcpyHtoDAsync_v2" })?;
                        self.copies_issued += 1;
                    }
                }
            }
        }
        Ok((items.len() * self.layout.slot_bytes) as u64)
    }

    fn copy_2d(&self, host: *mut u8, dev: u64, host_pitch: usize, width: usize, height: usize, d2h: bool) -> sys::CUresult {
        use sys::CUmemorytype::{CU_MEMORYTYPE_DEVICE as DEV, CU_MEMORYTYPE_HOST as HOST};
        let (src_t, dst_t) = if d2h { (DEV, HOST) } else { (HOST, DEV) };
        let c = sys::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: src_t,
            srcHost: if d2h { std::ptr::null() } else { host as *const _ },
            srcDevice: if d2h { dev } else { 0 },
            srcArray: std::ptr::null_mut(),
            srcPitch: if d2h { width } else { host_pitch },
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: dst_t,
            dstHost: if d2h { host as *mut _ } else { std::ptr::null_mut() },
            dstDevice: if d2h { 0 } else { dev },
            dstArray: std::ptr::null_mut(),
            dstPitch: if d2h { host_pitch } else { width },
            WidthInBytes: width,
            Height: height,
        };
        // SAFETY: a run's rows are inside consecutive slots of one chunk and consecutive
        // blocks of one plane; the stream is valid and bound.
        unsafe { sys::cuMemcpy2DAsync_v2(&c, self.stream) }
    }

    /// Measured host-to-device bandwidth (B/s) from pinned memory on the serving stream:
    /// one warmup plus 3 timed `cuMemcpyHtoDAsync_v2` + stream sync rounds of `bytes`.
    /// Uses a temporary `cuMemHostRegister`ed mmap buffer (counted in the pinned gauge
    /// while it exists) and a temporary device buffer; both are freed before returning.
    /// 16-04 calls it once at engine start for `RestorePolicy::h2d_bytes_per_sec`.
    pub fn probe_h2d_bandwidth(&self, bytes: usize) -> candle_core::Result<f64> {
        if bytes == 0 {
            candle_core::bail!("probe_h2d_bandwidth: zero bytes");
        }
        self.bind()?;
        if capturing(self.stream) {
            candle_core::bail!("host KV copy refused: stream capturing");
        }
        let page = 4096;
        let len = bytes.div_ceil(page) * page;
        // SAFETY: anonymous private mapping, checked.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            candle_core::bail!("probe_h2d_bandwidth: mmap of {len} bytes failed");
        }
        // Fault the pages in so the register and the copies see resident memory.
        // SAFETY: p..p+len is our mapping.
        unsafe { std::ptr::write_bytes(p as *mut u8, 0xA5, len) };
        struct Cleanup {
            p: *mut libc::c_void,
            len: usize,
            registered: bool,
            dev: u64,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                // SAFETY: each resource was created by the probe and is released once.
                unsafe {
                    if self.dev != 0 {
                        sys::cuMemFree_v2(self.dev);
                    }
                    if self.registered {
                        sys::cuMemHostUnregister(self.p);
                        PinnedAccountant::global().sub(self.len);
                    }
                    libc::munmap(self.p, self.len);
                }
            }
        }
        let mut g = Cleanup { p, len, registered: false, dev: 0 };
        // SAFETY: our mapping; the context is bound.
        cu(unsafe { sys::cuMemHostRegister_v2(p, len, 0) }, "cuMemHostRegister_v2")?;
        g.registered = true;
        PinnedAccountant::global().add(len);
        let mut dev: sys::CUdeviceptr = 0;
        // SAFETY: out pointer to a local.
        cu(unsafe { sys::cuMemAlloc_v2(&mut dev, bytes) }, "cuMemAlloc_v2")?;
        g.dev = dev;
        let sync = || {
            self.stream_arc
                .synchronize()
                .map_err(|e| candle_core::Error::Msg(format!("probe: stream synchronize: {e}")))
        };
        // Wait for prior work so it is not timed.
        sync()?;
        let mut best = f64::INFINITY;
        let mut total = 0.0;
        for round in 0..4 {
            let t = std::time::Instant::now();
            // SAFETY: dev holds `bytes`, p holds len >= bytes; pinned, bound, valid stream.
            cu(unsafe { sys::cuMemcpyHtoDAsync_v2(dev, p, bytes, self.stream) }, "cuMemcpyHtoDAsync_v2")?;
            sync()?;
            let s = t.elapsed().as_secs_f64();
            if round > 0 {
                total += s;
                best = best.min(s);
            }
        }
        drop(g);
        let rate = bytes as f64 * 3.0 / total;
        tracing::debug!(
            "host KV H2D probe: {bytes} B, mean {:.2} GB/s, best {:.2} GB/s",
            rate / 1e9,
            bytes as f64 / best / 1e9
        );
        Ok(rate)
    }
}

impl KvBlockCopier for CudaCopier {
    fn d2h(&mut self, items: &[(BlockId, HostSlot)]) -> candle_core::Result<u64> {
        if items.is_empty() {
            return Ok(0);
        }
        self.enqueue(items, true)
    }

    fn h2d(&mut self, items: &[(HostSlot, BlockId)]) -> candle_core::Result<u64> {
        if items.is_empty() {
            return Ok(0);
        }
        let flipped: Vec<(BlockId, HostSlot)> = items.iter().map(|(s, b)| (*b, *s)).collect();
        self.enqueue(&flipped, false)
    }

    /// Serving-stream synchronize (never context-wide).
    fn sync(&self) -> candle_core::Result<()> {
        self.bind()?;
        self.stream_arc
            .synchronize()
            .map_err(|e| candle_core::Error::Msg(format!("host KV: stream synchronize: {e}")))
    }

    fn layout(&self) -> &SlotLayout {
        &self.layout
    }

    fn can_enqueue(&self) -> Result<(), SkipReason> {
        if self.bind().is_err() || capturing(self.stream) {
            return Err(SkipReason::Capturing);
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "cuda"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::host_kv::chunk::{ChunkBacking, ChunkOptions, HostChunk};
    use crate::serving::host_kv::cpu_copier::test_util::*;
    use crate::serving::host_ram::HostRamAccountant;
    use crate::serving::quantization::KvQuantMode;
    use crate::serving::testing::gpu_test_lock;
    use candle_core::DType;

    fn dev() -> Device {
        crate::serving::cuda_graphs::new_capturable_cuda_device(0).expect("capturable CUDA device")
    }

    fn acct() -> Arc<HostRamAccountant> {
        HostRamAccountant::shared_simulated(0, None, 64 << 30)
    }

    /// A chunk with at least `n` slots of `slot_bytes`.
    fn chunk(slot_bytes: usize, n: usize, d: &Device, pinned: bool) -> HostChunk {
        let a = acct();
        let opts = ChunkOptions { fail_register: !pinned };
        let bytes = (crate::serving::host_kv::chunk::aligned_slot_bytes(slot_bytes) * n) as u64;
        let c = HostChunk::alloc(&a, slot_bytes, bytes, true, d, opts).expect("chunk");
        assert_eq!(c.backing(), if pinned { ChunkBacking::Pinned } else { ChunkBacking::Pageable });
        c
    }

    fn slot_of(c: &mut HostChunk, chunk_id: u32) -> HostSlot {
        let i = c.alloc_slot().expect("free slot");
        HostSlot { ptr: c.slot_ptr(i), len: c.slot_bytes(), chunk: chunk_id, index: i }
    }

    fn slot_bytes_vec(s: &HostSlot, n: usize) -> Vec<u8> {
        // SAFETY: test slot of at least n bytes.
        unsafe { std::slice::from_raw_parts(s.ptr, n) }.to_vec()
    }

    fn roundtrip(mode: KvQuantMode, dt: DType, pinned: bool) {
        let _g = gpu_test_lock();
        let d = dev();
        let s = spec(mode, dt, 2, 4, 64);
        let p = s.allocate(16, &d).unwrap();
        let planes = all_planes(&p);
        let mut c = CudaCopier::new(&p.caches, p.scales.as_deref(), 16, &s, &d).unwrap();
        let sb = c.layout().slot_bytes;
        let pat = fill_block(&planes, 3);
        let mut ch = chunk(sb, 1, &d, pinned);
        let slot = slot_of(&mut ch, 0);
        assert_eq!(c.d2h(&[(3, slot)]).unwrap(), sb as u64);
        c.sync().unwrap();
        let host = slot_bytes_vec(&slot, sb);
        for (l, ps) in pat.iter().enumerate() {
            for (pi, bytes) in ps.iter().enumerate() {
                let o = c.layout().offset(l, pi);
                assert_eq!(&host[o..o + bytes.len()], &bytes[..], "{mode:?} {dt:?} slot l{l} p{pi}");
            }
        }
        assert_eq!(c.h2d(&[(slot, 9)]).unwrap(), sb as u64);
        c.sync().unwrap();
        assert_eq!(read_block(&planes, 9), pat, "{mode:?} {dt:?}: block 9 == block 3");
        if let Some(sc) = &p.scales {
            assert_eq!(block_bytes(&sc[1].0, 9), pat[1][2], "k_scale exact");
            assert_eq!(block_bytes(&sc[1].1, 9), pat[1][3], "v_scale exact");
        }
        assert_eq!(c.copies_issued(), 2 * (2 * planes[0].len()) as u64);
        drop(ch);
    }

    #[test]
    fn cuda_roundtrip_f16() {
        roundtrip(KvQuantMode::None, DType::F16, true);
    }

    #[test]
    fn cuda_roundtrip_bf16() {
        roundtrip(KvQuantMode::None, DType::BF16, true);
    }

    #[test]
    fn cuda_roundtrip_f32() {
        roundtrip(KvQuantMode::None, DType::F32, true);
    }

    #[test]
    fn cuda_roundtrip_int8() {
        roundtrip(KvQuantMode::Int8, DType::U8, true);
    }

    #[test]
    fn cuda_roundtrip_k8v4() {
        roundtrip(KvQuantMode::K8V4, DType::U8, true);
    }

    #[test]
    fn cuda_pageable_slot() {
        roundtrip(KvQuantMode::None, DType::F16, false);
        roundtrip(KvQuantMode::Int8, DType::U8, false);
    }

    #[test]
    fn cuda_rejects_wrong_device() {
        let _g = gpu_test_lock();
        let d = dev();
        let s = spec(KvQuantMode::None, DType::F16, 2, 4, 64);
        let cpu = s.allocate(4, &Device::Cpu).unwrap();
        assert!(CudaCopier::new(&cpu.caches, None, 4, &s, &d).is_err());
        assert!(CudaCopier::new(&cpu.caches, None, 4, &s, &Device::Cpu).is_err());
        // A tensor on another stream (plain new_cuda device) is refused.
        if let Ok(other) = Device::new_cuda_with_stream(0) {
            let p = s.allocate(4, &other).unwrap();
            let e = CudaCopier::new(&p.caches, None, 4, &s, &d).err().expect("stream mismatch").to_string();
            assert!(e.contains("different CUDA stream"), "{e}");
        }
    }

    #[test]
    fn cuda_ordering_same_stream() {
        let _g = gpu_test_lock();
        let d = dev();
        // 8 layers x (k + v) x 32 heads x 128 x 16 x f32 = 4 MiB per block.
        let s = spec(KvQuantMode::None, DType::F32, 8, 32, 128);
        assert_eq!(s.bytes_per_block(), 4 << 20);
        let p = s.allocate(16, &d).unwrap();
        let planes = all_planes(&p);
        let mut c = CudaCopier::new(&p.caches, None, 16, &s, &d).unwrap();
        let sb = c.layout().slot_bytes;
        let mut ch = chunk(sb, 1, &d, true);
        let slot = slot_of(&mut ch, 0);
        let zeros: Vec<Tensor> = planes[0]
            .iter()
            .map(|t| {
                let mut sh = t.dims().to_vec();
                sh[0] = 1;
                Tensor::zeros(sh, t.dtype(), &d).unwrap()
            })
            .collect();
        for it in 0..50 {
            let pat = fill_block(&planes, 3);
            zero_block(&planes, 9);
            c.sync().unwrap();
            // Demote 3, then (no sync) overwrite 3 with a later device op on the same
            // stream, then restore into 9, then sync.
            c.d2h(&[(3, slot)]).unwrap();
            for ps in &planes {
                for (pi, t) in ps.iter().enumerate() {
                    t.slice_set(&zeros[pi], 0, 3).unwrap();
                }
            }
            c.h2d(&[(slot, 9)]).unwrap();
            c.sync().unwrap();
            assert_eq!(read_block(&planes, 9), pat, "iteration {it}: block 9 == original block 3");
            let z = read_block(&planes, 3);
            assert!(z.iter().flatten().all(|b| b.iter().all(|&x| x == 0)), "iteration {it}: block 3 zeroed");
        }
        drop(ch);
    }

    #[test]
    fn cuda_coalesced_runs() {
        let _g = gpu_test_lock();
        let d = dev();
        let s = spec(KvQuantMode::Int8, DType::U8, 4, 8, 128);
        let p = s.allocate(16, &d).unwrap();
        let planes = all_planes(&p);
        let mut c = CudaCopier::new(&p.caches, p.scales.as_deref(), 16, &s, &d).unwrap();
        let sb = c.layout().slot_bytes;
        let ppl = c.layout().planes_per_layer as u64;
        let nl = c.layout().num_layers as u64;
        let pats: Vec<_> = [4, 5, 6].iter().map(|&b| fill_block(&planes, b)).collect();
        let mut ch = chunk(sb, 6, &d, true);
        let run: Vec<HostSlot> = (0..3).map(|_| slot_of(&mut ch, 0)).collect();
        let single: Vec<HostSlot> = (0..3).map(|_| slot_of(&mut ch, 0)).collect();
        c.sync().unwrap();

        let before = c.copies_issued();
        let t = std::time::Instant::now();
        c.d2h(&[(4, run[0]), (5, run[1]), (6, run[2])]).unwrap();
        c.sync().unwrap();
        let t_run = t.elapsed();
        let coalesced = c.copies_issued() - before;
        let before = c.copies_issued();
        let t = std::time::Instant::now();
        for (i, b) in [4usize, 5, 6].into_iter().enumerate() {
            c.d2h(&[(b, single[i])]).unwrap();
        }
        c.sync().unwrap();
        let t_single = t.elapsed();
        let singles = c.copies_issued() - before;
        eprintln!(
            "cuda_coalesced_runs: slot {sb} B, {} planes; run of 3: {coalesced} copies in {:?}; 3 singles: {singles} copies in {:?}; 2D disabled: {}",
            nl * ppl,
            t_run,
            t_single,
            c.coalescing_disabled()
        );
        assert!(!c.coalescing_disabled(), "cuMemcpy2DAsync_v2 must work for D2H");
        assert_eq!(coalesced, nl * ppl, "one 2D copy per (layer, plane)");
        assert_eq!(singles, 3 * nl * ppl);
        for i in 0..3 {
            assert_eq!(slot_bytes_vec(&run[i], sb), slot_bytes_vec(&single[i], sb), "slot {i}");
        }
        // H2D of the run into consecutive blocks 10..13 is coalesced too.
        let before = c.copies_issued();
        c.h2d(&[(run[0], 10), (run[1], 11), (run[2], 12)]).unwrap();
        c.sync().unwrap();
        assert_eq!(c.copies_issued() - before, nl * ppl);
        assert!(!c.coalescing_disabled(), "cuMemcpy2DAsync_v2 must work for H2D");
        for (i, b) in [10usize, 11, 12].into_iter().enumerate() {
            assert_eq!(read_block(&planes, b), pats[i], "coalesced restore block {b}");
        }
        // Non-consecutive items fall back to per-block copies.
        let before = c.copies_issued();
        c.h2d(&[(run[0], 1), (run[1], 3), (run[2], 2)]).unwrap();
        c.sync().unwrap();
        assert_eq!(c.copies_issued() - before, 3 * nl * ppl);
        for (i, b) in [1usize, 3, 2].into_iter().enumerate() {
            assert_eq!(read_block(&planes, b), pats[i], "per-block restore block {b}");
        }
        drop(ch);
    }

    #[test]
    fn cuda_capture_refused() {
        let _g = gpu_test_lock();
        let d = dev();
        let s = spec(KvQuantMode::None, DType::F16, 2, 4, 64);
        let p = s.allocate(8, &d).unwrap();
        let planes = all_planes(&p);
        let mut c = CudaCopier::new(&p.caches, None, 8, &s, &d).unwrap();
        let sb = c.layout().slot_bytes;
        let pat = fill_block(&planes, 2);
        let mut ch = chunk(sb, 1, &d, true);
        let slot = slot_of(&mut ch, 0);
        c.sync().unwrap();
        assert!(c.can_enqueue().is_ok());
        let Device::Cuda(cd) = &d else { unreachable!() };
        let stream = cd.cuda_stream();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .unwrap();
        assert_eq!(c.can_enqueue(), Err(SkipReason::Capturing));
        let before = c.copies_issued();
        let e = c.d2h(&[(2, slot)]).unwrap_err().to_string();
        assert!(e.contains("capturing"), "{e}");
        let e = c.h2d(&[(slot, 5)]).unwrap_err().to_string();
        assert!(e.contains("capturing"), "{e}");
        assert_eq!(c.copies_issued(), before, "nothing enqueued under capture");
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        // SAFETY: the stream is capturing; end it and destroy the (empty) graph.
        let r = unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
        if !graph.is_null() {
            unsafe { sys::cuGraphDestroy(graph) };
        }
        assert!(c.can_enqueue().is_ok());
        c.d2h(&[(2, slot)]).unwrap();
        c.h2d(&[(slot, 5)]).unwrap();
        c.sync().unwrap();
        assert_eq!(read_block(&planes, 5), pat);
        drop(ch);
    }

    #[test]
    fn cuda_probe_bandwidth() {
        let _g = gpu_test_lock();
        let d = dev();
        let s = spec(KvQuantMode::None, DType::F16, 2, 4, 64);
        let p = s.allocate(4, &d).unwrap();
        let c = CudaCopier::new(&p.caches, None, 4, &s, &d).unwrap();
        let base = PinnedAccountant::global().bytes();
        let bw = c.probe_h2d_bandwidth(64 << 20).unwrap();
        eprintln!("cuda_probe_bandwidth: H2D {:.2} GB/s (64 MiB pinned)", bw / 1e9);
        assert!(bw.is_finite() && bw > 0.5e9, "{bw}");
        assert_eq!(PinnedAccountant::global().bytes(), base, "probe buffer unaccounted after return");
    }

    #[test]
    fn cuda_runs_grouping() {
        let mut buf = vec![0u8; 4096];
        let p = buf.as_mut_ptr();
        let s = |i: u32, chunk: u32| HostSlot {
            // SAFETY: inside buf.
            ptr: unsafe { p.add(i as usize * 512) },
            len: 512,
            chunk,
            index: i,
        };
        let items = [(4, s(0, 0)), (5, s(1, 0)), (6, s(2, 0)), (8, s(3, 0)), (9, s(4, 1)), (10, s(5, 1))];
        assert_eq!(runs(&items, 500), vec![(0, 3, 512), (3, 1, 0), (4, 2, 512)]);
        assert_eq!(runs(&items, 600), vec![(0, 1, 0), (1, 1, 0), (2, 1, 0), (3, 1, 0), (4, 1, 0), (5, 1, 0)]);
        drop(buf);
    }
}
