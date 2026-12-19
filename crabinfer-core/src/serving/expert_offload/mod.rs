//! Expert offload (Phase 14): routed MoE experts live in host RAM (pinned when
//! possible) as GGUF Q4_0 blocks; a VRAM slot cache holds hot experts; misses run
//! on a dedicated CPU pool. W1 owners: cpu_kernel/cpu_pool (14-01),
//! arena/budget/repack/loader (14-02), cache (14-03).
pub mod arena;
pub mod budget;
pub mod cache;
pub mod cpu_kernel;
pub mod cpu_pool;
pub mod loader;
pub mod repack;

/// Weights per Q4_0 / Q8_0 block (ggml QK4_0 == QK8_0 == 32).
pub const QK: usize = 32;
/// ggml block_q4_0 = { d: f16 (LE), qs: [u8; 16] }; value = d * (q - 8);
/// qs[j] = q[j] | (q[j + 16] << 4) for j in 0..16.
pub const BLOCK_Q4_0_BYTES: usize = 18;
/// ggml block_q8_0 = { d: f16 (LE), qs: [i8; 32] }; value = d * q.
pub const BLOCK_Q8_0_BYTES: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}

/// One routed SwiGLU expert. Matrices are [N, K] with rows = output channels and
/// Q4_0 blocks running along K: gate/up = [inter, hidden], down = [hidden, inter].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertShape {
    pub hidden: usize,
    pub inter: usize,
}

impl ExpertShape {
    /// Err unless hidden % QK == 0 && inter % QK == 0 && both > 0.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.inter == 0 {
            return Err(format!(
                "expert shape must be non-zero (hidden {}, inter {})",
                self.hidden, self.inter
            ));
        }
        if self.hidden % QK != 0 || self.inter % QK != 0 {
            return Err(format!(
                "expert shape must be a multiple of {QK} for Q4_0 (hidden {}, inter {})",
                self.hidden, self.inter
            ));
        }
        Ok(())
    }

    /// (n, k) of a projection.
    pub fn dims(&self, p: ExpertProj) -> (usize, usize) {
        match p {
            ExpertProj::Gate | ExpertProj::Up => (self.inter, self.hidden),
            ExpertProj::Down => (self.hidden, self.inter),
        }
    }

    /// n * (k / QK) * BLOCK_Q4_0_BYTES.
    pub fn proj_bytes(&self, p: ExpertProj) -> usize {
        let (n, k) = self.dims(p);
        n * (k / QK) * BLOCK_Q4_0_BYTES
    }

    /// Blob layout [gate][up][down]: Gate -> 0, Up -> gate bytes, Down -> gate + up bytes.
    pub fn proj_offset(&self, p: ExpertProj) -> usize {
        match p {
            ExpertProj::Gate => 0,
            ExpertProj::Up => self.proj_bytes(ExpertProj::Gate),
            ExpertProj::Down => {
                self.proj_bytes(ExpertProj::Gate) + self.proj_bytes(ExpertProj::Up)
            }
        }
    }

    /// Sum of the three projections (Qwen3-30B-A3B: hidden 2048, inter 768 -> 2_654_208).
    pub fn expert_bytes(&self) -> usize {
        self.proj_bytes(ExpertProj::Gate)
            + self.proj_bytes(ExpertProj::Up)
            + self.proj_bytes(ExpertProj::Down)
    }
}

/// Read-only view of one expert's Q4_0 blob in host memory. Valid while the owning
/// arena (or test buffer) lives; never written after pinning.
#[derive(Debug, Clone, Copy)]
pub struct HostExpertRef {
    pub ptr: *const u8,
    pub len: usize,
    pub pinned: bool,
}

// SAFETY: the view is read-only and the owner guarantees the memory outlives it.
unsafe impl Send for HostExpertRef {}
unsafe impl Sync for HostExpertRef {}

impl HostExpertRef {
    /// # Safety: the backing memory must outlive the returned slice.
    pub unsafe fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        std::slice::from_raw_parts(self.ptr, self.len)
    }

    /// Sub-view of one projection.
    pub fn proj(&self, shape: &ExpertShape, p: ExpertProj) -> HostExpertRef {
        let off = shape.proj_offset(p);
        let len = shape.proj_bytes(p);
        assert!(
            off + len <= self.len,
            "HostExpertRef::proj: {p:?} [{off}, {}) exceeds blob of {} bytes",
            off + len,
            self.len
        );
        HostExpertRef { ptr: self.ptr.wrapping_add(off), len, pinned: self.pinned }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_bytes_qwen3_30b() {
        let s = ExpertShape { hidden: 2048, inter: 768 };
        s.validate().unwrap();
        assert_eq!(s.expert_bytes(), 2_654_208);
        assert_eq!(s.proj_bytes(ExpertProj::Gate), 884_736);
        assert_eq!(s.proj_bytes(ExpertProj::Up), 884_736);
        assert_eq!(s.proj_bytes(ExpertProj::Down), 884_736);
        assert_eq!(s.dims(ExpertProj::Down), (2048, 768));
    }

    #[test]
    fn proj_offsets() {
        let s = ExpertShape { hidden: 2048, inter: 768 };
        assert_eq!(s.proj_offset(ExpertProj::Gate), 0);
        assert_eq!(s.proj_offset(ExpertProj::Up), 884_736);
        assert_eq!(s.proj_offset(ExpertProj::Down), 2 * 884_736);
        let buf = vec![0u8; s.expert_bytes()];
        let r = HostExpertRef { ptr: buf.as_ptr(), len: buf.len(), pinned: false };
        let d = r.proj(&s, ExpertProj::Down);
        assert_eq!(d.len, 884_736);
        assert_eq!(d.ptr as usize - buf.as_ptr() as usize, 2 * 884_736);
    }

    #[test]
    fn validate_rejects_non_multiple() {
        assert!(ExpertShape { hidden: 48, inter: 64 }.validate().is_err());
        assert!(ExpertShape { hidden: 64, inter: 0 }.validate().is_err());
        assert!(ExpertShape { hidden: 64, inter: 32 }.validate().is_ok());
    }
}
