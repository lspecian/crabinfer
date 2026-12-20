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

    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::{ForwardContext, ModelRunner};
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

    fn load(path: &std::path::Path, dev: &Device) -> Box<dyn ModelRunner> {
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

    fn prefill_last_logits(
        model: &dyn ModelRunner,
        backend: &dyn KernelBackend,
        dev: &Device,
        kv_dtype: DType,
        ids: &[u32],
        chunks: &[usize],
    ) -> Vec<f32> {
        let cfg = model.config().clone();
        let nb = ids.len().div_ceil(BLOCK_SIZE) + 1;
        let kv = allocate_kv_caches(cfg.num_layers, nb, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, kv_dtype, dev).unwrap();
        let blocks: Vec<i32> = (0..nb as i32).collect();
        let block_table = Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, nb)).unwrap();
        let mut start = 0usize;
        let mut last = Vec::new();
        for &n in chunks {
            let chunk = &ids[start..start + n];
            let ids_t: Vec<i64> = chunk.iter().map(|&x| x as i64).collect();
            let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
            let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
            let ids_t = Tensor::new(ids_t.as_slice(), dev).unwrap();
            let positions = Tensor::new(pos.as_slice(), dev).unwrap();
            let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
            let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
            let ctx = ForwardContext {
                positions: &positions,
                block_table: &block_table,
                slot_mapping: &slot_mapping,
                context_lens: &context_lens,
                query_start_loc: &[0, n],
                seq_lens: &[start + n],
                kv_caches: &kv,
                max_context_len: start + n,
                is_all_decode: n == 1 && start > 0,
                backend,
                kv_quant: None,
            };
            let logits = model.forward(&ids_t, &ctx).unwrap();
            last = logits.get(n - 1).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap();
            start += n;
        }
        assert_eq!(start, ids.len());
        last
    }

    fn log_softmax_at(v: &[f32], i: usize) -> f64 {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = v.iter().map(|&x| ((x as f64) - m).exp()).sum();
        v[i] as f64 - m - s.ln()
    }

    fn prompt_ids(gguf: &std::path::Path, n: usize) -> Vec<u32> {
        let tok = tokenizers::Tokenizer::from_file(
            gguf.with_file_name("tokenizer.json"),
        )
        .unwrap();
        let colors = ["red", "green", "blue", "amber", "violet", "silver", "orange", "teal"];
        let mut text = String::from("Here is an inventory list.\n");
        for i in 0..2000 {
            text += &format!("Record {i}: the box with label {} is {}.\n", i * 7 % 101, colors[i % 8]);
        }
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        ids[..n].to_vec()
    }

    /// Issue A (13-01 deferred): a final prefill chunk / prefix-hit suffix of
    /// 2..=16 tokens gives slightly different logits than single-shot
    /// prefill; 17+ tokens are bit-exact. Diagnosed as kernel dispatch, not a
    /// bug: cuBLAS SGEMM selects a different kernel for M <= 16 in the
    /// attention QK^T / PV matmuls (and candle's Q8_0 matmul uses mmvq for
    /// M <= 8), which changes the summation order at the ulp level; the q8_1
    /// activation re-quantization in every GGUF matmul then amplifies that to
    /// a max |dlogit| of ~0.2-0.5 on SmolLM2 (1.5K-7.6K context), the same
    /// size as a 1-token decode step through the paged kernel. Padding both
    /// to the large-M kernels makes 2..=16 bit-exact. This test pins the
    /// invariant (>= 17 exact) and bounds the drift.
    #[test]
    #[ignore = "needs SmolLM2-360M-Instruct-Q8_0.gguf (CRABINFER_SMOLLM2_GGUF) and a CUDA GPU"]
    fn smollm2_final_chunk_size_drift_is_bounded() {
        let Some(path) = smollm2_path() else {
            eprintln!("SmolLM2 GGUF not found; skipping");
            return;
        };
        let Ok(dev) = crate::serving::cuda_graphs::new_capturable_cuda_device(0) else { return };
        let backend = detect_backend(Some(&dev));
        let model = load(&path, &dev);
        let l = 1500;
        let ids = prompt_ids(&path, l);
        let reference = prefill_last_logits(model.as_ref(), backend.as_ref(), &dev, DType::F32, &ids, &[l]);
        for s in [2usize, 5, 8, 9, 12, 16, 17, 32, 55, 256] {
            let got = prefill_last_logits(model.as_ref(), backend.as_ref(), &dev, DType::F32, &ids, &[l - s, s]);
            let d = got.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("last chunk {s:3}: max |dlogit| = {d:.3e}");
            assert!(got.iter().all(|v| v.is_finite()));
            if s >= 17 {
                assert_eq!(d, 0.0, "last chunk {s}: large-M kernels must be bit-exact with single shot");
            } else {
                assert!(d < 1.5, "last chunk {s}: drift {d} beyond kernel-dispatch noise");
            }
        }
    }
}
