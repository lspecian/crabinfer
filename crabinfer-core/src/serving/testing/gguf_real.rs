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
//!
//! `gate_real` (Phase 21 gate, Metal) compares IndexedGguf with the Grouped
//! reference on the real Qwen3-30B-A3B GGUF on Metal (`CRABINFER_TEST_MODEL`).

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
                seq_ids: None,
                token_ids: None,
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

/// Phase 21 gate (21-05, MMOE-02): the real Qwen3-30B-A3B GGUF loaded twice on
/// Metal, once with IndexedGguf and once with the Grouped reference (per-expert
/// slices of the same stacked QTensors), decoded greedily in lockstep.
///
/// Neither the module nor the test name contains `metal_` on purpose:
/// `scripts/metal-local.sh` filters `--ignored metal_` on the full test path
/// and must never load the 30B model. Run it through `scripts/metal-moe-gate.sh MODE=gate`, or:
/// `CRABINFER_TEST_MODEL=<gguf> cargo test -p crabinfer-core --release --features metal,providers --lib real_qwen3moe_30b_indexed_vs_grouped -- --ignored --nocapture`
#[cfg(feature = "metal")]
mod gate_real {
    use candle_core::{DType, Device, Tensor};

    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::models::{ForwardContext, ModelRunner};
    use crate::serving::testing::tiny_qwen_moe_gguf::load_tiny_qwen3moe_gguf;

    const PROMPTS: [&str; 3] = [
        "Write a short story about a lighthouse keeper.",
        "Explain how a hash map works, step by step.",
        "The capital of France is",
    ];
    const STEPS: usize = 64;
    /// A divergence where the reference's top-2 gap is below this (nats) is a near tie.
    const NEAR_TIE: f64 = 0.01;

    /// One sequence with a fresh, contiguous paged KV cache.
    struct Seq {
        kv: Vec<(Tensor, Tensor)>,
        nb: usize,
        len: usize,
    }

    impl Seq {
        fn new(model: &dyn ModelRunner, dev: &Device, max_len: usize) -> Self {
            let cfg = model.config().clone();
            let nb = max_len.div_ceil(BLOCK_SIZE) + 1;
            let kv = allocate_kv_caches(cfg.num_layers, nb, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, dev)
                .unwrap();
            Self { kv, nb, len: 0 }
        }

        /// Forward `ids` at the current position; returns the last row's logits (F32).
        fn step(&mut self, model: &dyn ModelRunner, backend: &dyn KernelBackend, dev: &Device, ids: &[u32]) -> Vec<f32> {
            let (start, n) = (self.len, ids.len());
            let blocks: Vec<i32> = (0..self.nb as i32).collect();
            let block_table = Tensor::new(blocks.as_slice(), dev).unwrap().reshape((1, self.nb)).unwrap();
            let ids_t: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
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
                kv_caches: &self.kv,
                max_context_len: start + n,
                is_all_decode: n == 1 && start > 0,
                backend,
                kv_quant: None,
                seq_ids: None,
                token_ids: None,
            };
            let logits = model.forward(&ids_t, &ctx).unwrap();
            self.len += n;
            logits.get(n - 1).unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap()
        }
    }

    fn log_softmax(v: &[f32]) -> Vec<f64> {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = v.iter().map(|&x| ((x as f64) - m).exp()).sum::<f64>().ln() + m;
        v.iter().map(|&x| x as f64 - lse).collect()
    }

    /// (argmax, top-2 gap) of log-probs.
    fn top2(lp: &[f64]) -> (usize, f64) {
        let (mut i1, mut v1, mut v2) = (0usize, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (i, &x) in lp.iter().enumerate() {
            if x > v1 {
                v2 = v1;
                v1 = x;
                i1 = i;
            } else if x > v2 {
                v2 = x;
            }
        }
        (i1, v1 - v2)
    }

    #[test]
    #[ignore = "local-only: needs CRABINFER_TEST_MODEL (Qwen3-30B-A3B GGUF, ~37 GB for two copies) and Metal"]
    fn real_qwen3moe_30b_indexed_vs_grouped() {
        let Ok(path) = std::env::var("CRABINFER_TEST_MODEL") else {
            eprintln!("SKIP: CRABINFER_TEST_MODEL is not set");
            return;
        };
        let path = std::path::PathBuf::from(path);
        let _g = super::super::gpu_test_lock();
        let Some(dev) = super::super::metal_test_device() else {
            eprintln!("SKIP: no Metal device");
            return;
        };
        let tok = tokenizers::Tokenizer::from_file(path.with_file_name("tokenizer.json")).expect("tokenizer.json next to the model");
        let backend = detect_backend(Some(&dev));

        let t0 = std::time::Instant::now();
        let a = load_tiny_qwen3moe_gguf(&path, &dev, ExecutorChoice::Force(ExecutorKind::IndexedGguf)).unwrap();
        let b = load_tiny_qwen3moe_gguf(&path, &dev, ExecutorChoice::Force(ExecutorKind::Grouped)).unwrap();
        let (ka, kb) = (a.moe_executor_kinds(), b.moe_executor_kinds());
        eprintln!("loaded both arms in {:.1}s: {} layers", t0.elapsed().as_secs_f64(), ka.len());
        assert!(!ka.is_empty() && ka.iter().all(|k| *k == ExecutorKind::IndexedGguf), "arm A kinds {ka:?}");
        assert!(kb.iter().all(|k| *k == ExecutorKind::Grouped), "arm B kinds {kb:?}");
        let _ = (a.take_moe_step_stats(), b.take_moe_step_stats());

        let (mut agree, mut near_ties, mut diverged) = (0usize, 0usize, 0usize);
        let (mut max_dlp, mut min_gap) = (0f64, f64::INFINITY);
        let mut first_div = Vec::new();
        let mut texts = Vec::new();
        for (p, text) in PROMPTS.iter().enumerate() {
            let ids = tok.encode(*text, false).unwrap().get_ids().to_vec();
            eprintln!("prompt {p} ids={ids:?}");
            let max_len = ids.len() + STEPS + 1;
            let (mut sa, mut sb) = (Seq::new(a.as_ref(), &dev, max_len), Seq::new(b.as_ref(), &dev, max_len));
            let (mut la, mut lb) = (sa.step(a.as_ref(), backend.as_ref(), &dev, &ids), sb.step(b.as_ref(), backend.as_ref(), &dev, &ids));
            let mut out = Vec::new();
            let mut div = None;
            for s in 0..STEPS {
                assert!(la.iter().all(|v| v.is_finite()) && lb.iter().all(|v| v.is_finite()), "prompt {p} step {s}: non-finite logits");
                let (pa, pb) = (log_softmax(&la), log_softmax(&lb));
                let (ta, _) = top2(&pa);
                let (tb, gap) = top2(&pb);
                max_dlp = max_dlp.max((pa[tb] - pb[tb]).abs());
                min_gap = min_gap.min(gap);
                if ta != tb {
                    div = Some((s, gap, ta, tb));
                    break;
                }
                agree += 1;
                out.push(tb as u32);
                if s + 1 < STEPS {
                    la = sa.step(a.as_ref(), backend.as_ref(), &dev, &[tb as u32]);
                    lb = sb.step(b.as_ref(), backend.as_ref(), &dev, &[tb as u32]);
                }
            }
            let decoded = tok.decode(&out, false).unwrap_or_default();
            eprintln!("prompt {p} tokens={out:?}");
            eprintln!("prompt {p} text={decoded:?}");
            texts.push(decoded);
            match div {
                Some((s, gap, ta, tb)) => {
                    diverged += 1;
                    if gap < NEAR_TIE {
                        near_ties += 1;
                    }
                    eprintln!("prompt {p}: first divergence at step {s}: indexed={ta} grouped={tb} ref top-2 gap={gap:.5}");
                    first_div.push(format!("{p}:{s}(gap={gap:.4})"));
                }
                None => first_div.push(format!("{p}:none")),
            }
        }
        let sa = a.take_moe_step_stats().unwrap_or_default();
        let sb = b.take_moe_step_stats().unwrap_or_default();
        let total = PROMPTS.len() * STEPS;
        println!("agree_ab_tokens={agree}/{total}");
        println!("near_ties={near_ties}");
        println!("diverged_prompts={diverged}");
        println!("max_abs_dlogprob={max_dlp:.3e}");
        println!("min_top2_gap={min_gap:.4}");
        println!("first_div={}", first_div.join(","));
        println!("ref_host_syncs_indexed={}", sa.host_syncs);
        println!("ref_host_syncs_grouped={}", sb.host_syncs);
        println!("ref_nonfinite={}", sa.nonfinite_tokens.len() + sb.nonfinite_tokens.len());
        assert_eq!(sa.host_syncs, 0, "IndexedGguf arm synced to host");
        assert!(sb.host_syncs > 0, "Grouped control did not sync");
        let pass = diverged == 0 || (diverged == 1 && near_ties == 1);
        assert!(pass, "IndexedGguf vs Grouped: {diverged} prompt(s) diverged, {near_ties} at near ties: {first_div:?}");
    }
}
