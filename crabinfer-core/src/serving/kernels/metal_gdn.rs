//! Metal Gated DeltaNet scan (Phase 23, QWN4-02/03): one dispatch per layer
//! per batch of sequence chunks, the f32 recurrent state updated in place on
//! the GPU, no host readback. Shader: `gated_delta_net.metal` (port of
//! llama.cpp's `kernel_gated_delta_net_impl`, MIT); CPU oracle:
//! `qwen4_layers::gdn_scan_reference` (same arguments and state layout).
//!
//! The library is compiled with fast math off (own pipeline cache, as
//! `metal_kv_quant`), so `exp` of the decay matches the CPU oracle closely.
//!
//! Multi-sequence: the kernel takes per-sequence token offsets, so `n_seqs`
//! chunks of different lengths share one dispatch when their states are
//! stacked in one `[n_seqs, v_heads, d, d]` tensor. `Qwen4Model` keeps one
//! state tensor per sequence slot, so its per-sequence GDN loop calls this
//! with `n_seqs = 1` (one dispatch per layer per sequence chunk).

use candle_core::{DType, Device, Result, Tensor};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use objc2_metal::{MTLCompileOptions, MTLSize};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

const SOURCE: &str = include_str!("gated_delta_net.metal");

/// Head sizes (`d_k == d_v`) the shader is instantiated for: 128 (the real
/// Qwen4-35B-A3B) and 32 (the tiny qwen4exp fixture).
pub(crate) const SUPPORTED_HEAD_DIMS: [usize; 2] = [32, 128];

/// Largest `n_seqs` per dispatch (the offsets go through `setBytes`, 4 KiB).
const MAX_SEQS: usize = 1023;

/// Dispatches encoded by [`gdn_scan_metal`] in this process (test-only;
/// the fixture forward test asserts the Metal path really ran the kernel).
/// Atomic: the serving engine runs on its own thread.
#[cfg(test)]
pub(crate) static DISPATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Mirrors `GdnParams` in the shader (9 x 4 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy)]
struct GdnParams {
    n_seqs: u32,
    v_heads: u32,
    k_heads: u32,
    q_tok_stride: u32,
    k_tok_stride: u32,
    v_tok_stride: u32,
    gb_tok_stride: u32,
    out_tok_stride: u32,
    scale: f32,
}

// ─── Pipeline cache (own library, fast math off) ─────────────────────────

static PIPELINES: OnceLock<RwLock<HashMap<String, ComputePipeline>>> = OnceLock::new();

fn pipeline(device: &candle_metal_kernels::metal::Device, name: &str) -> Result<ComputePipeline> {
    let cache = PIPELINES.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let r = cache.read().map_err(|e| candle_core::Error::Msg(format!("gdn pipeline cache poisoned: {e}")))?;
        if let Some(p) = r.get(name) {
            return Ok(p.clone());
        }
    }
    let opts = MTLCompileOptions::new();
    #[allow(deprecated)]
    opts.setFastMathEnabled(false);
    let library = device
        .new_library_with_source(SOURCE, Some(&opts))
        .map_err(|e| candle_core::Error::Msg(format!("Metal gated_delta_net shader compilation failed: {e}")))?;
    let function = library
        .get_function(name, None)
        .map_err(|e| candle_core::Error::Msg(format!("Metal function '{name}' not found: {e}")))?;
    let p = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|e| candle_core::Error::Msg(format!("Metal pipeline creation failed for '{name}': {e}")))?;
    let mut w = cache.write().map_err(|e| candle_core::Error::Msg(format!("gdn pipeline cache poisoned: {e}")))?;
    w.insert(name.to_string(), p.clone());
    Ok(p)
}

/// Metal buffer and byte offset of a tensor. Keep `$guard` alive while the
/// buffer is bound.
macro_rules! buf {
    ($guard:ident) => {{
        let (st, lay) = &$guard;
        let b = match &**st {
            candle_core::Storage::Metal(s) => s.buffer(),
            _ => candle_core::bail!("gdn_scan_metal: expected Metal storage"),
        };
        (b, lay.start_offset() * DType::F32.size_in_bytes())
    }};
}

/// Gated DeltaNet scan on Metal, same math and layouts as
/// `qwen4_layers::gdn_scan_reference`, over `n_seqs` sequence chunks packed
/// along the token axis.
///
/// - `q`, `k` `[T, k_heads, d]` (L2-normed), `v` `[T, v_heads, d]`,
///   `g` `[T, v_heads]` (log decay), `beta` `[T, v_heads]` (sigmoided);
/// - `state` f32 `[n_seqs, v_heads, d, d]` (or `[v_heads, d, d]` when
///   `n_seqs == 1`), contiguous, **updated in place**;
/// - `seq_offsets` `[n_seqs + 1]`: sequence `s` owns tokens
///   `seq_offsets[s] .. seq_offsets[s + 1]`, starting at 0 and ending at `T`.
///
/// All tensors f32, contiguous, on one Metal device; `d` must be one of
/// [`SUPPORTED_HEAD_DIMS`]. Encodes one dispatch on candle's current command
/// encoder (no wait) and returns `out` `[T, v_heads, d]`.
pub fn gdn_scan_metal(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, seq_offsets: &[usize]) -> Result<Tensor> {
    let (t, kh, d) = q.dims3()?;
    let (tv, vh, dv) = v.dims3()?;
    if k.dims() != q.dims() || tv != t || dv != d || g.dims() != [t, vh] || beta.dims() != [t, vh] {
        candle_core::bail!(
            "gdn_scan_metal: inconsistent shapes q {:?} k {:?} v {:?} g {:?} beta {:?}",
            q.dims(),
            k.dims(),
            v.dims(),
            g.dims(),
            beta.dims()
        );
    }
    if kh == 0 || vh % kh != 0 {
        candle_core::bail!("gdn_scan_metal: v_heads {vh} is not a multiple of k_heads {kh}");
    }
    if !SUPPORTED_HEAD_DIMS.contains(&d) {
        candle_core::bail!("gdn_scan_metal: head dim {d} has no kernel instance (supported: {SUPPORTED_HEAD_DIMS:?}, d_k == d_v)");
    }
    let n_seqs = seq_offsets.len().checked_sub(1).filter(|&n| n > 0).ok_or_else(|| {
        candle_core::Error::Msg("gdn_scan_metal: seq_offsets needs at least two entries".into())
    })?;
    if n_seqs > MAX_SEQS {
        candle_core::bail!("gdn_scan_metal: {n_seqs} sequences in one dispatch (max {MAX_SEQS})");
    }
    if seq_offsets[0] != 0 || seq_offsets[n_seqs] != t || seq_offsets.windows(2).any(|w| w[0] > w[1]) {
        candle_core::bail!("gdn_scan_metal: seq_offsets {seq_offsets:?} must rise from 0 to T = {t}");
    }
    let state_ok = match state.dims() {
        [s, h, a, b] => *s == n_seqs && *h == vh && *a == d && *b == d,
        [h, a, b] => n_seqs == 1 && *h == vh && *a == d && *b == d,
        _ => false,
    };
    if !state_ok {
        candle_core::bail!("gdn_scan_metal: state {:?}, expected [{n_seqs}, {vh}, {d}, {d}]", state.dims());
    }
    let dev = match q.device() {
        Device::Metal(m) => m.clone(),
        _ => candle_core::bail!("gdn_scan_metal: expected Metal tensors"),
    };
    for (name, x) in [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("state", state)] {
        if x.dtype() != DType::F32 {
            candle_core::bail!("gdn_scan_metal: {name} must be F32 (got {:?})", x.dtype());
        }
        if !x.is_contiguous() {
            candle_core::bail!("gdn_scan_metal: {name} must be contiguous");
        }
        if !x.device().same_device(q.device()) {
            candle_core::bail!("gdn_scan_metal: {name} is on another device");
        }
    }

    let out = Tensor::zeros((t, vh, d), DType::F32, q.device())?;
    if t == 0 {
        return Ok(out);
    }
    let offs: Vec<u32> = seq_offsets.iter().map(|&o| o as u32).collect();
    let params = GdnParams {
        n_seqs: n_seqs as u32,
        v_heads: vh as u32,
        k_heads: kh as u32,
        q_tok_stride: (kh * d) as u32,
        k_tok_stride: (kh * d) as u32,
        v_tok_stride: (vh * d) as u32,
        gb_tok_stride: vh as u32,
        out_tok_stride: (vh * d) as u32,
        scale: 1.0 / (d as f32).sqrt(),
    };
    let nsg = d / 32;
    let pipe = pipeline(dev.metal_device(), &format!("gated_delta_net_f32_d{d}"))?;

    // `command_encoder()` returns a CommandsGuard holding the Commands mutex;
    // keep it alive until the dispatch is encoded.
    let guard = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipe);
    {
        let gq = q.storage_and_layout();
        let gk = k.storage_and_layout();
        let gv = v.storage_and_layout();
        let gg = g.storage_and_layout();
        let gb = beta.storage_and_layout();
        let gs = state.storage_and_layout();
        let go = out.storage_and_layout();
        let (bq, oq) = buf!(gq);
        let (bk, ok) = buf!(gk);
        let (bv, ov) = buf!(gv);
        let (bg, og) = buf!(gg);
        let (bb, ob) = buf!(gb);
        let (bs, os) = buf!(gs);
        let (bo, oo) = buf!(go);
        encoder.set_bytes(0, &params);
        encoder.set_input_buffer(1, Some(bq), oq);
        encoder.set_input_buffer(2, Some(bk), ok);
        encoder.set_input_buffer(3, Some(bv), ov);
        encoder.set_input_buffer(4, Some(bg), og);
        encoder.set_input_buffer(5, Some(bb), ob);
        // Read and written in place: declared as an output so candle orders
        // it after earlier writers and before later readers.
        encoder.set_output_buffer(6, Some(bs), os);
        encoder.set_output_buffer(7, Some(bo), oo);
        encoder.set_bytes_directly(8, offs.len() * 4, offs.as_ptr() as *const std::ffi::c_void);
    }
    encoder.dispatch_thread_groups(
        MTLSize { width: d / nsg, height: vh, depth: n_seqs },
        MTLSize { width: 32, height: nsg, depth: 1 },
    );
    drop(guard);
    #[cfg(test)]
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::models::qwen4_layers::gdn_scan_reference;
    use crate::serving::testing::metal_test_device;

    /// Deterministic xorshift64* in [0, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
        }
        fn sym(&mut self) -> f32 {
            2.0 * self.next() - 1.0
        }
        fn vec(&mut self, n: usize, f: impl Fn(&mut Self) -> f32) -> Vec<f32> {
            (0..n).map(|_| f(self)).collect()
        }
    }

    /// One random problem on the CPU: q, k (L2-normed per head), v, g
    /// (negative), beta in (0, 1), and n_seqs random initial states.
    struct Case {
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        states: Vec<Tensor>,
    }

    fn l2_rows(x: Vec<f32>, d: usize) -> Vec<f32> {
        x.chunks(d)
            .flat_map(|r| {
                let n = (r.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt();
                r.iter().map(move |a| a / n).collect::<Vec<_>>()
            })
            .collect()
    }

    fn case(seed: u64, t: usize, n_seqs: usize, vh: usize, kh: usize, d: usize) -> Case {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let cpu = &Device::Cpu;
        let q = l2_rows(r.vec(t * kh * d, Rng::sym), d);
        let k = l2_rows(r.vec(t * kh * d, Rng::sym), d);
        let v = r.vec(t * vh * d, Rng::sym);
        let g = r.vec(t * vh, |r| -(0.005 + 0.5 * r.next()));
        let beta = r.vec(t * vh, |r| 0.02 + 0.96 * r.next());
        let states = (0..n_seqs)
            .map(|_| Tensor::from_vec(r.vec(vh * d * d, |r| 0.3 * r.sym()), (vh, d, d), cpu).unwrap())
            .collect();
        Case {
            q: Tensor::from_vec(q, (t, kh, d), cpu).unwrap(),
            k: Tensor::from_vec(k, (t, kh, d), cpu).unwrap(),
            v: Tensor::from_vec(v, (t, vh, d), cpu).unwrap(),
            g: Tensor::from_vec(g, (t, vh), cpu).unwrap(),
            beta: Tensor::from_vec(beta, (t, vh), cpu).unwrap(),
            states,
        }
    }

    /// Token offsets splitting `t` into `n` near-equal (uneven) chunks.
    fn offsets(t: usize, n: usize) -> Vec<usize> {
        let mut o: Vec<usize> = (0..n).map(|i| i * t / n).collect();
        o.push(t);
        o
    }

    fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
        let a = a.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = b.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(a.len(), b.len());
        a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    /// CPU oracle per sequence: (out [T, vh, d], final states).
    fn reference(c: &Case, offs: &[usize]) -> (Tensor, Vec<Tensor>) {
        let mut outs = Vec::new();
        let mut states = Vec::new();
        for (s, w) in offs.windows(2).enumerate() {
            let n = w[1] - w[0];
            let mut st = c.states[s].clone();
            if n > 0 {
                let nar = |x: &Tensor| x.narrow(0, w[0], n).unwrap().contiguous().unwrap();
                outs.push(gdn_scan_reference(&nar(&c.q), &nar(&c.k), &nar(&c.v), &nar(&c.g), &nar(&c.beta), &mut st).unwrap());
            }
            states.push(st);
        }
        (Tensor::cat(&outs, 0).unwrap(), states)
    }

    fn run_metal(dev: &Device, c: &Case, offs: &[usize]) -> (Tensor, Tensor) {
        let up = |x: &Tensor| x.to_device(dev).unwrap();
        let state = up(&Tensor::stack(&c.states, 0).unwrap());
        let out = gdn_scan_metal(&up(&c.q), &up(&c.k), &up(&c.v), &up(&c.g), &up(&c.beta), &state, offs).unwrap();
        (out, state)
    }

    /// The Metal kernel equals `gdn_scan_reference` on random problems at
    /// the real dims (32 v-heads, 16 k-heads, d 128) and the fixture dims
    /// (8 v-heads, 4 k-heads, d 32), T in {1, 7, 64, 300}, 1 and 3
    /// sequences (uneven chunks), random initial state: out and final state
    /// within 1e-4.
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_gdn_matches_cpu() {
        let Some(dev) = metal_test_device() else { return };
        let mut worst = 0f32;
        for (vh, kh, d) in [(32, 16, 128), (8, 4, 32)] {
            for t in [1usize, 7, 64, 300] {
                for n_seqs in [1usize, 3] {
                    if n_seqs > t {
                        continue;
                    }
                    let c = case((t * 31 + n_seqs * 7 + d) as u64, t, n_seqs, vh, kh, d);
                    let offs = offsets(t, n_seqs);
                    let (ro, rs) = reference(&c, &offs);
                    let (mo, ms) = run_metal(&dev, &c, &offs);
                    let tag = format!("vh {vh} kh {kh} d {d} T {t} seqs {n_seqs}");
                    let eo = max_abs(&ro, &mo);
                    let es = max_abs(&Tensor::stack(&rs, 0).unwrap(), &ms);
                    assert!(eo <= 1e-4, "{tag}: out max abs {eo}");
                    assert!(es <= 1e-4, "{tag}: state max abs {es}");
                    worst = worst.max(eo).max(es);
                }
            }
        }
        // 1 sequence of T=1 with 3 offsets including an empty chunk.
        let c = case(99, 5, 3, 4, 2, 32);
        let offs = vec![0, 2, 2, 5];
        let (ro, rs) = reference(&c, &offs);
        let (mo, ms) = run_metal(&dev, &c, &offs);
        assert!(max_abs(&ro, &mo) <= 1e-4 && max_abs(&Tensor::stack(&rs, 0).unwrap(), &ms) <= 1e-4, "empty chunk case");
        eprintln!("metal_gdn_matches_cpu: worst max abs {worst:e}");
    }

    /// T = 64 as one call equals 4 x 16 calls carrying the state on the GPU.
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_gdn_chunked_equals_whole() {
        let Some(dev) = metal_test_device() else { return };
        for (vh, kh, d) in [(32, 16, 128), (8, 4, 32)] {
            let c = case(7 + d as u64, 64, 1, vh, kh, d);
            let (whole_o, whole_s) = run_metal(&dev, &c, &[0, 64]);
            let up = |x: &Tensor| x.to_device(&dev).unwrap();
            let state = up(&c.states[0]);
            let mut outs = Vec::new();
            for i in 0..4 {
                let nar = |x: &Tensor| up(&x.narrow(0, i * 16, 16).unwrap().contiguous().unwrap());
                outs.push(gdn_scan_metal(&nar(&c.q), &nar(&c.k), &nar(&c.v), &nar(&c.g), &nar(&c.beta), &state, &[0, 16]).unwrap());
            }
            let eo = max_abs(&whole_o, &Tensor::cat(&outs, 0).unwrap());
            let es = max_abs(&whole_s.squeeze(0).unwrap(), &state);
            assert!(eo <= 1e-5 && es <= 1e-5, "d {d}: chunked vs whole out {eo} state {es}");
        }
    }

    /// Unsupported head dims and bad offsets fail with a clear error.
    #[test]
    #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
    fn metal_gdn_rejects_bad_inputs() {
        let Some(dev) = metal_test_device() else { return };
        let c = case(1, 4, 1, 4, 2, 32);
        let up = |x: &Tensor| x.to_device(&dev).unwrap();
        let st = up(&c.states[0]);
        let e = gdn_scan_metal(&up(&c.q), &up(&c.k), &up(&c.v), &up(&c.g), &up(&c.beta), &st, &[0, 3]).unwrap_err();
        assert!(e.to_string().contains("seq_offsets"), "{e}");
        let c = case(1, 4, 1, 4, 2, 16);
        let st = up(&c.states[0]);
        let e = gdn_scan_metal(&up(&c.q), &up(&c.k), &up(&c.v), &up(&c.g), &up(&c.beta), &st, &[0, 4]).unwrap_err();
        assert!(e.to_string().contains("head dim 16"), "{e}");
    }
}
