//! GGUF-on-CUDA regression tests.
//!
//! Defect: the second GGUF model load in a process returned all-NaN logits for
//! any multi-token prefill (decode was fine). Root cause in candle's CUDA
//! quantized storage: weights live in a buffer padded by `MATRIX_ROW_PADDING`
//! elements, and the padding was left uninitialized. The MMQ prefill kernel
//! (`mul_mat_q*`, used for M > 8 rows) walks K in steps of `WARP_SIZE / qi`
//! blocks with no bound check, so when the number of blocks per row is not a
//! multiple of that step (SmolLM2: hidden 960 = 30 Q8_0 blocks, step 4) the
//! last weight row reads two blocks of padding. The matching activation blocks
//! are zero, but `NaN * 0 = NaN`. cudarc allocates through the stream-ordered
//! pool, so a fresh process gets zero pages (first load fine) while the second
//! load reuses the first model's freed memory.
//!
//! `qmatmul_padding_*` runs everywhere CUDA is available. The SmolLM2 test
//! needs the model on disk and is `#[ignore]`d:
//! `cargo test -p crabinfer-core --lib gguf_real -- --ignored --nocapture`

#![cfg(test)]

#[cfg(feature = "cuda")]
mod cuda {
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::{DType, Device, Module, Tensor};

    use crate::serving::kernels::detect_backend;
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::testing::qwen2_real::greedy_serving;

    /// Poison the stream-ordered pool: fill buffers of `sizes` bytes with 0xFF
    /// (an f16 NaN bit pattern) and free them without synchronizing. cudarc's
    /// pool trims freed memory at sync points, so the next allocations on this
    /// stream reuse the dirty memory only if nothing syncs in between.
    fn poison_pool(dev: &Device, sizes: &[usize]) {
        let ts: Vec<Tensor> = sizes.iter().map(|&b| Tensor::full(u8::MAX, b, dev).unwrap()).collect();
        drop(ts);
    }

    /// Q8_0 weight with K = 96 (3 blocks per row, not a multiple of the MMQ
    /// step of 4), loaded through the GGUF path onto recycled poisoned memory,
    /// used for an M = 16 prefill-shaped matmul: every output must be finite
    /// and match the CPU result.
    #[test]
    fn qmatmul_padding_q8_0_prefill_is_finite_on_recycled_memory() {
        use candle_core::quantized::gguf_file;
        let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
        let (n, k, m) = (64usize, 96usize, 16usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &Device::Cpu).unwrap();
        let qw = QTensor::quantize(&w, GgmlDType::Q8_0).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.gguf");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            gguf_file::write(&mut f, &[], &[("w", &qw)]).unwrap();
        }
        let x_cpu = Tensor::randn(0f32, 1.0, (m, k), &Device::Cpu).unwrap();
        let want: Vec<Vec<f32>> = QMatMul::from_qtensor(qw).unwrap().forward(&x_cpu).unwrap().to_vec2().unwrap();
        let x = x_cpu.to_device(&dev).unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        // Padded weight buffer: (n*k + 512) / 32 * 34 bytes.
        let padded = (n * k + 512) / 32 * 34;
        for round in 0..4 {
            dev.synchronize().unwrap();
            poison_pool(&dev, &[padded; 8]);
            let qt = ct.tensor(&mut f, "w", &dev).unwrap();
            let got: Vec<Vec<f32>> = QMatMul::from_qtensor(qt).unwrap().forward(&x).unwrap().to_vec2().unwrap();
            for (r, (g, w)) in got.iter().zip(&want).enumerate() {
                for (c, (a, b)) in g.iter().zip(w).enumerate() {
                    assert!(a.is_finite(), "round {round}: out[{r}][{c}] = {a} (MMQ read uninitialized padding)");
                    assert!((a - b).abs() < 0.25, "round {round}: out[{r}][{c}] {a} vs cpu {b}");
                }
            }
        }
    }

    fn smollm2_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("CRABINFER_SMOLLM2_GGUF") {
            return Some(p.into());
        }
        let p = std::path::PathBuf::from(std::env::var("HOME").ok()?)
            .join(".crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf");
        p.exists().then_some(p)
    }

    fn load(path: &std::path::Path, dev: &Device) -> Box<dyn crate::serving::models::ModelRunner> {
        let mut f = std::fs::File::open(path).unwrap();
        let ct = candle_core::quantized::gguf_file::Content::read(&mut f).unwrap();
        crate::serving::models::load_model_from_gguf(ct, &mut f, dev, QuantizationMethod::None).unwrap()
    }

    /// The original symptom: load SmolLM2 Q8_0, drop it, load it again in the
    /// same process; the second load's multi-token prefill must be finite and
    /// identical to the first.
    #[test]
    #[ignore = "needs SmolLM2-360M-Instruct-Q8_0.gguf (CRABINFER_SMOLLM2_GGUF) and a CUDA GPU"]
    fn smollm2_gguf_second_load_prefill_is_finite() {
        let Some(path) = smollm2_path() else {
            eprintln!("SmolLM2 GGUF not found; skipping");
            return;
        };
        let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
        let backend = detect_backend(Some(&dev));
        let prompt: Vec<u32> = vec![504, 3575, 282, 4649, 314, 1, 28, 44, 17, 30, 9, 100, 200];
        let mut runs = Vec::new();
        for load_idx in 0..3 {
            let model = load(&path, &dev);
            let (ids, first) = greedy_serving(model.as_ref(), backend.as_ref(), &dev, DType::F32, &prompt, 4);
            let nan = first.iter().filter(|v| !v.is_finite()).count();
            eprintln!("load {load_idx}: ids={ids:?} non-finite logits={nan}/{}", first.len());
            assert_eq!(nan, 0, "load {load_idx}: prefill logits contain non-finite values");
            runs.push((ids, first));
            // No synchronize here: the next load must be able to reuse the
            // freed weight memory, as in a server reloading a model.
            drop(model);
        }
        for (i, r) in runs.iter().enumerate().skip(1) {
            assert_eq!(r.0, runs[0].0, "load {i} tokens differ from load 0");
            assert_eq!(r.1, runs[0].1, "load {i} logits differ from load 0");
        }
    }
}
