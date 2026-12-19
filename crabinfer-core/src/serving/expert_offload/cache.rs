//! VRAM expert slot cache (plan 14-03).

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

    /// Run the `#[ignore]`d GPU tests matching `filter` in a child process (the
    /// fork's runtime-API kernels must not first-initialize next to a concurrent
    /// CUDA graph capture in this process, 12-03 deviation 2) and require `expect` passes.
    pub fn run_child_suite(filter: &str, expect: usize) {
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
