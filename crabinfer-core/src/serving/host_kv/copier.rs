//! Block copier trait between the GPU KV planes and host slots (16-03 implements it
//! for CPU and CUDA), the host slot layout, and a recording test double.
//!
//! A host slot holds ONE GPU block across all KV layers and all planes, laid out
//! `[layer][plane]` with per-plane byte counts taken from the allocated tensors.

use candle_core::Tensor;

use super::SkipReason;
use crate::serving::block::BlockId;
use crate::serving::quantization::KvCacheSpec;

/// A host slot (one whole block). The pointer is into a chunk owned by the tier; the
/// chunk outlives every enqueued copy because `HostChunk::drop` synchronizes the
/// serving stream before freeing.
#[derive(Clone, Copy, Debug)]
pub struct HostSlot {
    pub ptr: *mut u8,
    pub len: usize,
    pub chunk: u32,
    pub index: u32,
}

// SAFETY: the pointee is owned by the tier (see the type docs); a slot is only used
// by the thread that holds the tier lock.
unsafe impl Send for HostSlot {}

/// Byte layout of one host slot: `[layer][plane]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotLayout {
    pub num_layers: usize,
    pub planes_per_layer: usize,
    /// Bytes of each plane for one block of one layer (len = `planes_per_layer`).
    pub plane_bytes: Vec<usize>,
    /// `sum(plane_bytes) * num_layers`.
    pub slot_bytes: usize,
}

impl SlotLayout {
    pub fn new(num_layers: usize, plane_bytes: Vec<usize>) -> Self {
        let slot_bytes = plane_bytes.iter().sum::<usize>() * num_layers;
        Self { num_layers, planes_per_layer: plane_bytes.len(), plane_bytes, slot_bytes }
    }

    /// Layout from the spec alone (tests and cross-checks; the engine uses
    /// [`plane_bytes_from_tensors`]).
    pub fn from_spec(spec: &KvCacheSpec) -> Self {
        Self::new(spec.num_layers, spec.planes().iter().map(|p| p.bytes()).collect())
    }

    /// Bytes of one layer (all planes).
    pub fn layer_bytes(&self) -> usize {
        self.plane_bytes.iter().sum()
    }

    /// Byte offset of `(layer, plane)` inside a slot.
    pub fn offset(&self, layer: usize, plane: usize) -> usize {
        layer * self.layer_bytes() + self.plane_bytes[..plane].iter().sum::<usize>()
    }
}

/// Planes per layer in canonical order: `[k, v]` or `[k, v, k_scale, v_scale]`.
pub fn plane_tensors<'a>(
    caches: &'a [(Tensor, Tensor)],
    scales: Option<&'a [(Tensor, Tensor)]>,
) -> Vec<Vec<&'a Tensor>> {
    caches
        .iter()
        .enumerate()
        .map(|(l, (k, v))| {
            let mut p = vec![k, v];
            if let Some((ks, vs)) = scales.and_then(|s| s.get(l)) {
                p.push(ks);
                p.push(vs);
            }
            p
        })
        .collect()
}

/// Per-plane bytes of ONE block from the real tensors (`dims()[0] == num_blocks`,
/// contiguous, `start_offset == 0`). Geometry is NOT recomputed from the model config,
/// so padded layouts (DeepSeek MLA padded V, 12-05) and MTP layers stay correct.
/// Err if a plane is malformed, layers disagree, or `sum * layers != spec.bytes_per_block()`.
pub fn plane_bytes_from_tensors(
    caches: &[(Tensor, Tensor)],
    scales: Option<&[(Tensor, Tensor)]>,
    num_blocks: usize,
    spec: &KvCacheSpec,
) -> candle_core::Result<SlotLayout> {
    if caches.is_empty() || num_blocks == 0 {
        candle_core::bail!("host KV layout: no KV layers or zero blocks");
    }
    if let Some(s) = scales {
        if s.len() != caches.len() {
            candle_core::bail!(
                "host KV layout: {} scale layers for {} KV layers",
                s.len(),
                caches.len()
            );
        }
    }
    let per_layer = plane_tensors(caches, scales);
    let mut first: Option<Vec<usize>> = None;
    for (l, planes) in per_layer.iter().enumerate() {
        let mut bytes = Vec::with_capacity(planes.len());
        for (p, t) in planes.iter().enumerate() {
            let dims = t.dims();
            if dims.first() != Some(&num_blocks) {
                candle_core::bail!(
                    "host KV layout: layer {l} plane {p} has dims {dims:?}, expected leading {num_blocks}"
                );
            }
            if !t.is_contiguous() || t.layout().start_offset() != 0 {
                candle_core::bail!("host KV layout: layer {l} plane {p} is not contiguous from offset 0");
            }
            if t.elem_count() % num_blocks != 0 {
                candle_core::bail!("host KV layout: layer {l} plane {p} is not divisible by {num_blocks} blocks");
            }
            bytes.push(t.elem_count() / num_blocks * t.dtype().size_in_bytes());
        }
        match &first {
            None => first = Some(bytes),
            Some(f) if *f != bytes => candle_core::bail!(
                "host KV layout: layer {l} plane bytes {bytes:?} differ from layer 0 {f:?}"
            ),
            _ => {}
        }
    }
    let layout = SlotLayout::new(caches.len(), first.unwrap_or_default());
    if layout.slot_bytes != spec.bytes_per_block() {
        candle_core::bail!(
            "host KV layout: tensors give {} bytes per block, spec says {}",
            layout.slot_bytes,
            spec.bytes_per_block()
        );
    }
    Ok(layout)
}

/// Copies whole blocks between GPU KV planes and host slots. All copies are enqueued
/// on the serving stream (no host wait) so they are ordered with the forward passes.
///
/// `Any` is a supertrait so tests can downcast a `Box<dyn KvBlockCopier>` (trait
/// upcasting) to inspect a [`RecordingCopier`].
pub trait KvBlockCopier: Send + std::any::Any {
    /// Enqueue GPU block -> host slot copies; returns the bytes enqueued.
    fn d2h(&mut self, items: &[(BlockId, HostSlot)]) -> candle_core::Result<u64>;
    /// Enqueue host slot -> GPU block copies; returns the bytes enqueued.
    fn h2d(&mut self, items: &[(HostSlot, BlockId)]) -> candle_core::Result<u64>;
    /// Wait for every copy enqueued so far (serving-stream synchronize, never context-wide).
    fn sync(&self) -> candle_core::Result<()>;
    fn layout(&self) -> &SlotLayout;
    /// Cheap pre-check before any slot is reserved: `Err(SkipReason::Capturing)` while
    /// the stream is capturing a CUDA graph; Ok on CPU.
    fn can_enqueue(&self) -> Result<(), SkipReason>;
    fn name(&self) -> &'static str;
}

/// Test double: fake GPU memory (one `Vec<u8>` per block, `slot_bytes` long) and a
/// record of every call. Copies are real byte copies to/from the host slot pointers.
#[cfg(any(test, feature = "test-fixtures"))]
pub struct RecordingCopier {
    pub device_blocks: Vec<Vec<u8>>,
    pub d2h_calls: Vec<Vec<BlockId>>,
    pub h2d_calls: Vec<Vec<BlockId>>,
    /// The next d2h/h2d call fails (and resets the flag).
    pub fail_next: bool,
    /// can_enqueue() returns `Err(Capturing)` while set.
    pub capturing: bool,
    pub syncs: usize,
    layout: SlotLayout,
}

#[cfg(any(test, feature = "test-fixtures"))]
impl RecordingCopier {
    /// `num_blocks` fake blocks; block `b` is filled with the byte pattern `(b*31 + i) as u8`.
    pub fn new(layout: SlotLayout, num_blocks: usize) -> Self {
        let device_blocks = (0..num_blocks)
            .map(|b| (0..layout.slot_bytes).map(|i| (b * 31 + i) as u8).collect())
            .collect();
        Self {
            device_blocks,
            d2h_calls: vec![],
            h2d_calls: vec![],
            fail_next: false,
            capturing: false,
            syncs: 0,
            layout,
        }
    }

    fn take_fail(&mut self) -> candle_core::Result<()> {
        if std::mem::take(&mut self.fail_next) {
            candle_core::bail!("RecordingCopier: injected copy failure");
        }
        Ok(())
    }

    fn check(&self, b: BlockId, s: &HostSlot) -> candle_core::Result<()> {
        if b >= self.device_blocks.len() || s.len < self.layout.slot_bytes || s.ptr.is_null() {
            candle_core::bail!("RecordingCopier: bad block {b} or slot {s:?}");
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-fixtures"))]
impl KvBlockCopier for RecordingCopier {
    fn d2h(&mut self, items: &[(BlockId, HostSlot)]) -> candle_core::Result<u64> {
        self.take_fail()?;
        let n = self.layout.slot_bytes;
        for (b, s) in items {
            self.check(*b, s)?;
            // SAFETY: the slot is at least slot_bytes long (checked) and owned by the tier.
            unsafe { std::ptr::copy_nonoverlapping(self.device_blocks[*b].as_ptr(), s.ptr, n) };
        }
        self.d2h_calls.push(items.iter().map(|(b, _)| *b).collect());
        Ok((items.len() * n) as u64)
    }

    fn h2d(&mut self, items: &[(HostSlot, BlockId)]) -> candle_core::Result<u64> {
        self.take_fail()?;
        let n = self.layout.slot_bytes;
        for (s, b) in items {
            self.check(*b, s)?;
            // SAFETY: as in d2h.
            unsafe { std::ptr::copy_nonoverlapping(s.ptr, self.device_blocks[*b].as_mut_ptr(), n) };
        }
        self.h2d_calls.push(items.iter().map(|(_, b)| *b).collect());
        Ok((items.len() * n) as u64)
    }

    fn sync(&self) -> candle_core::Result<()> {
        Ok(())
    }

    fn layout(&self) -> &SlotLayout {
        &self.layout
    }

    fn can_enqueue(&self) -> Result<(), SkipReason> {
        if self.capturing {
            Err(SkipReason::Capturing)
        } else {
            Ok(())
        }
    }

    fn name(&self) -> &'static str {
        "recording"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::quantization::KvQuantMode;
    use candle_core::{DType, Device};

    pub(crate) fn tiny_spec(mode: KvQuantMode, dt: DType) -> KvCacheSpec {
        KvCacheSpec {
            mode,
            data_dtype: if mode == KvQuantMode::None { dt } else { DType::U8 },
            num_layers: 2,
            num_kv_heads: 2,
            head_size: 16,
            block_size: 16,
        }
    }

    #[test]
    fn host_kv_slot_layout_spec() {
        let s = tiny_spec(KvQuantMode::None, DType::F32);
        let l = SlotLayout::from_spec(&s);
        assert_eq!(l.plane_bytes, vec![2048, 2048]);
        assert_eq!(l.slot_bytes, 8192);
        assert_eq!(l.slot_bytes, s.bytes_per_block());
        assert_eq!(l.offset(1, 1), 8192 / 2 + 2048);
        assert_eq!(l.offset(0, 0), 0);
        let q = tiny_spec(KvQuantMode::Int8, DType::U8);
        let lq = SlotLayout::from_spec(&q);
        assert_eq!(lq.planes_per_layer, 4);
        assert_eq!(lq.slot_bytes, q.bytes_per_block());
        let k = tiny_spec(KvQuantMode::K8V4, DType::U8);
        assert_eq!(SlotLayout::from_spec(&k).slot_bytes, k.bytes_per_block());
    }

    #[test]
    fn host_kv_plane_bytes_from_tensors_ok() {
        for (mode, dt) in [
            (KvQuantMode::None, DType::F32),
            (KvQuantMode::None, DType::F16),
            (KvQuantMode::Int8, DType::U8),
            (KvQuantMode::K8V4, DType::U8),
        ] {
            let s = tiny_spec(mode, dt);
            let p = s.allocate(24, &Device::Cpu).unwrap();
            let l = plane_bytes_from_tensors(&p.caches, p.scales.as_deref(), 24, &s).unwrap();
            assert_eq!(l, SlotLayout::from_spec(&s), "{mode:?} {dt:?}");
            assert_eq!(plane_tensors(&p.caches, p.scales.as_deref())[1].len(), l.planes_per_layer);
        }
    }

    #[test]
    fn host_kv_plane_bytes_mismatch() {
        let s = tiny_spec(KvQuantMode::None, DType::F32);
        let mut p = s.allocate(24, &Device::Cpu).unwrap();
        p.caches[1].0 = Tensor::zeros((24, 2, 4, 8, 4), DType::F32, &Device::Cpu).unwrap();
        let e = plane_bytes_from_tensors(&p.caches, None, 24, &s).unwrap_err().to_string();
        assert!(e.contains("layer 1"), "{e}");
        // Wrong leading dim.
        let p = s.allocate(24, &Device::Cpu).unwrap();
        let e = plane_bytes_from_tensors(&p.caches, None, 23, &s).unwrap_err().to_string();
        assert!(e.contains("expected leading 23"), "{e}");
        // Missing scales for a quantized spec: sum disagrees with the spec.
        let q = tiny_spec(KvQuantMode::Int8, DType::U8);
        let pq = q.allocate(24, &Device::Cpu).unwrap();
        let e = plane_bytes_from_tensors(&pq.caches, None, 24, &q).unwrap_err().to_string();
        assert!(e.contains("spec says"), "{e}");
    }

    #[test]
    fn host_kv_recording_copier_roundtrip() {
        let l = SlotLayout::from_spec(&tiny_spec(KvQuantMode::None, DType::F32));
        let mut c = RecordingCopier::new(l.clone(), 4);
        let orig = c.device_blocks[2].clone();
        let mut host = vec![0u8; l.slot_bytes];
        let slot = HostSlot { ptr: host.as_mut_ptr(), len: host.len(), chunk: 0, index: 0 };
        assert_eq!(c.d2h(&[(2, slot)]).unwrap(), l.slot_bytes as u64);
        c.device_blocks[2].iter_mut().for_each(|b| *b = 0xEE);
        assert_eq!(c.h2d(&[(slot, 3)]).unwrap(), l.slot_bytes as u64);
        assert_eq!(c.device_blocks[3], orig);
        assert_eq!(c.d2h_calls, vec![vec![2]]);
        assert_eq!(c.h2d_calls, vec![vec![3]]);
        c.fail_next = true;
        assert!(c.d2h(&[(1, slot)]).is_err());
        assert!(!c.fail_next);
        assert!(c.can_enqueue().is_ok());
        c.capturing = true;
        assert_eq!(c.can_enqueue(), Err(SkipReason::Capturing));
        drop(host);
    }
}
