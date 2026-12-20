//! CPU block copier for the host KV tier (`KvBlockCopier` over CPU KV tensors).
//!
//! Used by CI and the CPU e2e tests. D2H reads the block's bytes straight out of the
//! CPU storage of each plane (planes are contiguous from offset 0, checked by
//! [`plane_bytes_from_tensors`]); H2D builds a one-block tensor with
//! `Tensor::from_raw_buffer` and writes it with `slice_set`, which writes IN PLACE into
//! the shared storage (the same mechanism the candle KV caches use), so the scheduler's
//! and the model's tensor handles see the restored block.

use candle_core::{DType, Device, Storage, Tensor};

use super::copier::{plane_bytes_from_tensors, plane_tensors, HostSlot, KvBlockCopier, SlotLayout};
use super::SkipReason;
use crate::serving::block::BlockId;
use crate::serving::quantization::KvCacheSpec;

/// Copies whole blocks between CPU KV planes and host slots. Copies are synchronous.
pub struct CpuCopier {
    /// `[layer][plane]` tensor handles (Arc-shared storage with the engine's caches).
    planes: Vec<Vec<Tensor>>,
    /// Per-plane one-block shape (without the leading block dim).
    block_shapes: Vec<Vec<usize>>,
    num_blocks: usize,
    layout: SlotLayout,
}

impl CpuCopier {
    /// Every plane must be a CPU tensor `[num_blocks, ..]`, contiguous from offset 0,
    /// and the per-block bytes must agree with `spec` (Err otherwise, never a panic).
    pub fn new(
        caches: &[(Tensor, Tensor)],
        scales: Option<&[(Tensor, Tensor)]>,
        num_blocks: usize,
        spec: &KvCacheSpec,
    ) -> candle_core::Result<Self> {
        let layout = plane_bytes_from_tensors(caches, scales, num_blocks, spec)?;
        let per_layer = plane_tensors(caches, scales);
        let mut planes = Vec::with_capacity(per_layer.len());
        for (l, ps) in per_layer.iter().enumerate() {
            let mut v = Vec::with_capacity(ps.len());
            for (p, t) in ps.iter().enumerate() {
                if !matches!(t.device(), Device::Cpu) {
                    candle_core::bail!("CpuCopier: layer {l} plane {p} is not on the CPU");
                }
                if !supported(t.dtype()) {
                    candle_core::bail!("CpuCopier: unsupported KV dtype {:?}", t.dtype());
                }
                v.push((*t).clone());
            }
            planes.push(v);
        }
        let block_shapes = planes[0].iter().map(|t| t.dims()[1..].to_vec()).collect();
        Ok(Self { planes, block_shapes, num_blocks, layout })
    }

    fn check_block(&self, b: BlockId) -> candle_core::Result<()> {
        if b >= self.num_blocks {
            candle_core::bail!("CpuCopier: block {b} out of range ({} blocks)", self.num_blocks);
        }
        Ok(())
    }

    fn check_slot(&self, s: &HostSlot) -> candle_core::Result<()> {
        if s.ptr.is_null() || s.len < self.layout.slot_bytes {
            candle_core::bail!("CpuCopier: bad slot {s:?} (need {} bytes)", self.layout.slot_bytes);
        }
        Ok(())
    }
}

/// Raw bytes of a CPU storage (the dtypes the KV planes use).
fn cpu_bytes(s: &Storage) -> candle_core::Result<&[u8]> {
    use candle_core::CpuStorage as C;
    fn raw<T>(v: &[T]) -> &[u8] {
        // SAFETY: plain-old-data element types; the byte view covers exactly the vec.
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }
    match s {
        Storage::Cpu(C::U8(v)) => Ok(v.as_slice()),
        Storage::Cpu(C::F16(v)) => Ok(raw(v)),
        Storage::Cpu(C::BF16(v)) => Ok(raw(v)),
        Storage::Cpu(C::F32(v)) => Ok(raw(v)),
        Storage::Cpu(_) => candle_core::bail!("CpuCopier: unsupported KV dtype (need u8/f16/bf16/f32)"),
        _ => candle_core::bail!("CpuCopier: KV plane is not CPU storage"),
    }
}

fn supported(dt: DType) -> bool {
    matches!(dt, DType::U8 | DType::F16 | DType::BF16 | DType::F32)
}

impl KvBlockCopier for CpuCopier {
    fn d2h(&mut self, items: &[(BlockId, HostSlot)]) -> candle_core::Result<u64> {
        for (b, s) in items {
            self.check_block(*b)?;
            self.check_slot(s)?;
        }
        for (l, planes) in self.planes.iter().enumerate() {
            for (p, t) in planes.iter().enumerate() {
                let pb = self.layout.plane_bytes[p];
                let off = self.layout.offset(l, p);
                let (st, _) = t.storage_and_layout();
                let bytes = cpu_bytes(&st)?;
                for (b, s) in items {
                    let src = &bytes[b * pb..(b + 1) * pb];
                    // SAFETY: the slot holds slot_bytes (checked) and off + pb <= slot_bytes.
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), s.ptr.add(off), pb) };
                }
            }
        }
        Ok((items.len() * self.layout.slot_bytes) as u64)
    }

    fn h2d(&mut self, items: &[(HostSlot, BlockId)]) -> candle_core::Result<u64> {
        for (s, b) in items {
            self.check_block(*b)?;
            self.check_slot(s)?;
        }
        for (l, planes) in self.planes.iter().enumerate() {
            for (p, t) in planes.iter().enumerate() {
                let pb = self.layout.plane_bytes[p];
                let off = self.layout.offset(l, p);
                let mut shape = Vec::with_capacity(self.block_shapes[p].len() + 1);
                shape.push(1);
                shape.extend_from_slice(&self.block_shapes[p]);
                for (s, b) in items {
                    // SAFETY: as in d2h; the slot is only read.
                    let src = unsafe { std::slice::from_raw_parts(s.ptr.add(off), pb) };
                    let one = Tensor::from_raw_buffer(src, t.dtype(), &shape, &Device::Cpu)?;
                    t.slice_set(&one, 0, *b)?;
                }
            }
        }
        Ok((items.len() * self.layout.slot_bytes) as u64)
    }

    fn sync(&self) -> candle_core::Result<()> {
        Ok(())
    }

    fn layout(&self) -> &SlotLayout {
        &self.layout
    }

    fn can_enqueue(&self) -> Result<(), SkipReason> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        "cpu"
    }
}

/// Test helpers shared by the CPU and CUDA copier tests.
#[cfg(test)]
pub(crate) mod test_util {
    use super::*;
    use crate::serving::quantization::{KvPlanes, KvQuantMode};

    pub fn spec(mode: KvQuantMode, dt: DType, layers: usize, heads: usize, head: usize) -> KvCacheSpec {
        KvCacheSpec {
            mode,
            data_dtype: if mode == KvQuantMode::None { dt } else { DType::U8 },
            num_layers: layers,
            num_kv_heads: heads,
            head_size: head,
            block_size: 16,
        }
    }

    /// Deterministic byte pattern. For f32/f16/bf16 planes the bytes are arbitrary bit
    /// patterns: copies must be byte exact.
    pub fn pattern(seed: usize, len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 7 + seed * 131 + 17) % 251) as u8).collect()
    }

    /// The whole plane tensor's bytes, read back on the CPU.
    pub fn plane_host_bytes(t: &Tensor) -> Vec<u8> {
        let c = t.to_device(&Device::Cpu).unwrap();
        let (st, _) = c.storage_and_layout();
        cpu_bytes(&st).unwrap().to_vec()
    }

    /// Bytes of block `b` of plane tensor `t`.
    pub fn block_bytes(t: &Tensor, b: usize) -> Vec<u8> {
        let all = plane_host_bytes(t);
        let pb = all.len() / t.dims()[0];
        all[b * pb..(b + 1) * pb].to_vec()
    }

    /// Write `bytes` into block `b` of `t` (any device) via slice_set.
    pub fn write_block(t: &Tensor, b: usize, bytes: &[u8]) {
        let mut shape = t.dims().to_vec();
        shape[0] = 1;
        let one = Tensor::from_raw_buffer(bytes, t.dtype(), &shape, &Device::Cpu)
            .unwrap()
            .to_device(t.device())
            .unwrap();
        t.slice_set(&one, 0, b).unwrap();
    }

    pub fn all_planes(p: &KvPlanes) -> Vec<Vec<Tensor>> {
        plane_tensors(&p.caches, p.scales.as_deref())
            .into_iter()
            .map(|v| v.into_iter().cloned().collect())
            .collect()
    }

    pub fn plane_block_bytes(t: &Tensor) -> usize {
        t.elem_count() / t.dims()[0] * t.dtype().size_in_bytes()
    }

    /// Fill block `b` of every plane with a distinct pattern; returns `[layer][plane]`.
    pub fn fill_block(planes: &[Vec<Tensor>], b: usize) -> Vec<Vec<Vec<u8>>> {
        planes
            .iter()
            .enumerate()
            .map(|(l, ps)| {
                ps.iter()
                    .enumerate()
                    .map(|(p, t)| {
                        let pat = pattern(b * 1000 + l * 10 + p, plane_block_bytes(t));
                        write_block(t, b, &pat);
                        pat
                    })
                    .collect()
            })
            .collect()
    }

    pub fn zero_block(planes: &[Vec<Tensor>], b: usize) {
        for ps in planes {
            for t in ps {
                write_block(t, b, &vec![0u8; plane_block_bytes(t)]);
            }
        }
    }

    pub fn read_block(planes: &[Vec<Tensor>], b: usize) -> Vec<Vec<Vec<u8>>> {
        planes.iter().map(|ps| ps.iter().map(|t| block_bytes(t, b)).collect()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;
    use crate::serving::quantization::KvQuantMode;

    const N: usize = 8;

    fn roundtrip(mode: KvQuantMode, dt: DType) {
        let s = spec(mode, dt, 2, 2, 32);
        let p = s.allocate(N, &Device::Cpu).unwrap();
        let planes = all_planes(&p);
        assert_eq!(planes[0].len(), if mode == KvQuantMode::None { 2 } else { 4 });
        let mut c = CpuCopier::new(&p.caches, p.scales.as_deref(), N, &s).unwrap();
        let before: Vec<_> = (0..N).map(|b| read_block(&planes, b)).collect();
        let pat = fill_block(&planes, 3);
        let mut host = vec![0u8; c.layout().slot_bytes];
        let slot = HostSlot { ptr: host.as_mut_ptr(), len: host.len(), chunk: 0, index: 0 };
        assert_eq!(c.d2h(&[(3, slot)]).unwrap(), c.layout().slot_bytes as u64);
        // The slot is [layer][plane] with the layout's offsets.
        for (l, ps) in pat.iter().enumerate() {
            for (pi, bytes) in ps.iter().enumerate() {
                let o = c.layout().offset(l, pi);
                assert_eq!(&host[o..o + bytes.len()], &bytes[..], "{mode:?} {dt:?} slot l{l} p{pi}");
            }
        }
        zero_block(&planes, 3);
        assert_eq!(c.h2d(&[(slot, 5)]).unwrap(), c.layout().slot_bytes as u64);
        assert_eq!(read_block(&planes, 5), pat, "{mode:?} {dt:?}: block 5 == original block 3");
        // The engine's own handles (p.caches / p.scales) see the in-place write too.
        assert_eq!(block_bytes(&p.caches[1].1, 5), pat[1][1]);
        if let Some(sc) = &p.scales {
            assert_eq!(block_bytes(&sc[0].0, 5), pat[0][2], "k_scale exact");
            assert_eq!(block_bytes(&sc[1].1, 5), pat[1][3], "v_scale exact");
        }
        for b in (0..N).filter(|&b| b != 3 && b != 5) {
            assert_eq!(read_block(&planes, b), before[b], "block {b} untouched");
        }
        drop(host);
    }

    #[test]
    fn host_kv_cpu_roundtrip_f32() {
        roundtrip(KvQuantMode::None, DType::F32);
    }

    #[test]
    fn host_kv_cpu_roundtrip_f16() {
        roundtrip(KvQuantMode::None, DType::F16);
    }

    #[test]
    fn host_kv_cpu_roundtrip_bf16() {
        roundtrip(KvQuantMode::None, DType::BF16);
    }

    #[test]
    fn host_kv_cpu_roundtrip_int8() {
        roundtrip(KvQuantMode::Int8, DType::U8);
    }

    #[test]
    fn host_kv_cpu_roundtrip_k8v4() {
        roundtrip(KvQuantMode::K8V4, DType::U8);
    }

    #[test]
    fn host_kv_cpu_batch() {
        let s = spec(KvQuantMode::Int8, DType::U8, 2, 2, 32);
        let p = s.allocate(N, &Device::Cpu).unwrap();
        let planes = all_planes(&p);
        let mut c = CpuCopier::new(&p.caches, p.scales.as_deref(), N, &s).unwrap();
        let sb = c.layout().slot_bytes;
        let pats: Vec<_> = [1, 2, 6].iter().map(|&b| fill_block(&planes, b)).collect();
        let mut batch = vec![0u8; 3 * sb];
        let mut single = vec![0u8; 3 * sb];
        let slots = |buf: &mut Vec<u8>| -> Vec<HostSlot> {
            (0..3)
                .map(|i| HostSlot {
                    // SAFETY: i * sb < buf.len().
                    ptr: unsafe { buf.as_mut_ptr().add(i * sb) },
                    len: sb,
                    chunk: 0,
                    index: i as u32,
                })
                .collect()
        };
        let bs = slots(&mut batch);
        let ss = slots(&mut single);
        let items: Vec<_> = [1usize, 2, 6].iter().zip(&bs).map(|(&b, &s)| (b, s)).collect();
        assert_eq!(c.d2h(&items).unwrap(), 3 * sb as u64);
        for (i, &b) in [1usize, 2, 6].iter().enumerate() {
            assert_eq!(c.d2h(&[(b, ss[i])]).unwrap(), sb as u64);
        }
        assert_eq!(batch, single, "batch d2h == 3 single d2h");
        let back: Vec<_> = bs.iter().zip([0usize, 4, 7]).map(|(&s, b)| (s, b)).collect();
        assert_eq!(c.h2d(&back).unwrap(), 3 * sb as u64);
        for (i, b) in [0usize, 4, 7].into_iter().enumerate() {
            assert_eq!(read_block(&planes, b), pats[i], "batch h2d block {b}");
        }
        // Out-of-range block and short slot are errors, not panics.
        assert!(c.d2h(&[(N, bs[0])]).is_err());
        let short = HostSlot { len: sb - 1, ..bs[0] };
        assert!(c.h2d(&[(short, 0)]).is_err());
        assert!(c.can_enqueue().is_ok());
        assert!(c.sync().is_ok());
        assert_eq!(c.name(), "cpu");
    }

    #[test]
    fn host_kv_cpu_layout_from_tensors() {
        let s = spec(KvQuantMode::None, DType::F32, 2, 2, 32);
        let mut p = s.allocate(N, &Device::Cpu).unwrap();
        p.caches[1].0 = Tensor::zeros((N, 2, 4, 8, 4), DType::F32, &Device::Cpu).unwrap();
        let e = CpuCopier::new(&p.caches, None, N, &s).err().expect("mismatch is Err").to_string();
        assert!(e.contains("host KV layout"), "{e}");
        // A quantized spec without scale planes disagrees with the spec.
        let q = spec(KvQuantMode::Int8, DType::U8, 2, 2, 32);
        let pq = q.allocate(N, &Device::Cpu).unwrap();
        assert!(CpuCopier::new(&pq.caches, None, N, &q).is_err());
        // Wrong block count.
        let p = s.allocate(N, &Device::Cpu).unwrap();
        assert!(CpuCopier::new(&p.caches, None, N + 1, &s).is_err());
    }
}
