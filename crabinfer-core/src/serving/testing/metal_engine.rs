//! Engine-level Metal tests (20-03 recompute preemption; 20-04 parity).
//!
//! Recompute preemption: with a KV pool too small for every sequence at
//! once, the scheduler preempts by freeing a sequence's blocks and
//! re-prefills it on readmission (there is no host KV tier on Metal). Greedy
//! F32 output must equal a run with a large pool, and the engine's
//! `preemptions_total` counter must show the preemptions happened.
//!
//! Parity (20-04), with the CPU backend as the oracle:
//! - forward level: prefill + decode through the real `PagedAttentionLayer`
//!   for head 64/128/256 (incl. GQA 8), F32 and F16, and chunked prefill
//!   over cached context (native `MetalBackend::gather_kv`, never the
//!   host-readback fallback);
//! - engine level: batched + chunked greedy, two sequences > 512 tokens in
//!   one V2 decode batch, a prefix-cache hit, and 20 identical runs with the
//!   Metal default dtype (Auto -> F16).
//!
//! The `metal_*` tests are `#[ignore]`d ("metal-gpu"): `scripts/metal-local.sh`
//! runs them with `CRABINFER_REQUIRE_METAL=1`.

use candle_core::Device;
use tokenizers::Tokenizer;

use crate::serving::engine_loop::{EngineHandle, ServingEngineConfig};
use crate::serving::quantization::{QuantizationMethod, ServingDType};
use crate::serving::safetensors_loader::load_model_from_safetensors;
use crate::serving::sequence::{FinishReason, SamplingParams};
use crate::serving::testing::tiny_llama::{write_tiny_llama_with, TinyLlamaSpec, EOS_TOKEN_ID};

const BLOCK_SIZE: usize = 16;
const MAX_TOKENS: usize = 40;
/// Large pool: every sequence fits at once, so nothing is preempted.
const BIG_POOL: usize = 64;

/// Deterministic prompt over the tiny vocab (1..=120, never EOS 0).
fn prompt(len: usize, mul: usize, add: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * mul + add) % 120 + 1) as u32).collect()
}

/// Five prompts of 24..=32 tokens.
fn prompts() -> Vec<Vec<u32>> {
    vec![
        prompt(24, 7, 3),
        prompt(28, 11, 5),
        prompt(32, 13, 9),
        prompt(26, 17, 1),
        prompt(30, 19, 4),
    ]
}

/// Blocks one sequence needs at its full length (prompt + MAX_TOKENS).
fn blocks_for(len: usize) -> usize {
    (len + MAX_TOKENS).div_ceil(BLOCK_SIZE)
}

/// A pool that holds the longest sequence at full length (so one sequence can
/// always complete) plus a few blocks, but far fewer than all five need.
fn small_pool(prompts: &[Vec<u32>]) -> usize {
    let max_one = prompts.iter().map(|p| blocks_for(p.len())).max().unwrap();
    let all: usize = prompts.iter().map(|p| blocks_for(p.len())).sum();
    let pool = max_one + 3;
    assert!(pool * 2 < all, "fixture: small pool ({pool}) must not fit the batch ({all} blocks)");
    pool
}

struct Run {
    outs: Vec<Vec<u32>>,
    preemptions: u64,
    host_kv_enabled: bool,
    prefix_hit_tokens: u64,
}

/// Engine knobs the parity tests vary (the rest is fixed: eager, no host tier).
#[derive(Clone, Copy)]
struct Opts {
    max_tokens: usize,
    max_num_seqs: usize,
    max_num_batched_tokens: usize,
    enable_prefix_cache: bool,
    /// Submit each prompt only after the previous one finished.
    sequential: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            max_tokens: MAX_TOKENS,
            max_num_seqs: 8,
            max_num_batched_tokens: 256,
            enable_prefix_cache: false,
            sequential: false,
        }
    }
}

/// A started engine plus the fixture directory it was loaded from.
struct Engine {
    handle: EngineHandle,
    _dir: tempfile::TempDir,
}

fn start_engine(dev: &Device, spec: &TinyLlamaSpec, dtype: ServingDType, num_blocks: usize, o: Opts) -> Engine {
    let d = tempfile::tempdir().unwrap();
    write_tiny_llama_with(d.path(), spec).unwrap();
    let resolved = crate::serving::quantization::resolve_serving_dtype(dtype, dev).unwrap();
    let model = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, resolved).unwrap();
    let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
    let handle = EngineHandle::start(
        model,
        tok,
        EOS_TOKEN_ID,
        dev.clone(),
        ServingEngineConfig {
            max_num_seqs: o.max_num_seqs,
            max_num_batched_tokens: o.max_num_batched_tokens,
            block_size: BLOCK_SIZE,
            num_kv_cache_blocks: Some(num_blocks),
            enable_prefix_cache: o.enable_prefix_cache,
            enforce_eager: true,
            serving_dtype: dtype,
            ..ServingEngineConfig::default()
        },
    )
    .unwrap();
    Engine { handle, _dir: d }
}

/// Greedy tokens of one batch of `prompts` on a running engine. Every stream
/// must end with MaxTokens or EndOfSequence (never Error, never cut off).
fn run_batch(handle: &EngineHandle, prompts: &[Vec<u32>], o: Opts) -> Vec<Vec<u32>> {
    let params = SamplingParams { temperature: 0.0, max_tokens: o.max_tokens, ..Default::default() };
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let drain = |mut rx: crate::serving::engine_loop::TokenReceiver| async move {
            let mut v = Vec::new();
            let mut finish = None;
            while let Some(t) = rx.recv().await {
                v.push(t.token_id);
                if t.finish_reason.is_some() {
                    finish = t.finish_reason;
                    break;
                }
            }
            (v, finish)
        };
        let mut results = Vec::new();
        if o.sequential {
            for p in prompts {
                let rx = handle.submit(p.clone(), params.clone()).unwrap();
                results.push(drain(rx).await);
            }
        } else {
            let mut rxs = Vec::new();
            for p in prompts {
                rxs.push(handle.submit(p.clone(), params.clone()).unwrap());
            }
            // Drain every stream concurrently (one task per stream).
            let tasks: Vec<_> = rxs.into_iter().map(|rx| tokio::spawn(drain(rx))).collect();
            for t in tasks {
                results.push(t.await.unwrap());
            }
        }
        results
            .into_iter()
            .map(|(v, finish)| {
                assert_ne!(finish, Some(FinishReason::Error), "engine forward failed");
                assert!(
                    matches!(finish, Some(FinishReason::MaxTokens | FinishReason::EndOfSequence)),
                    "stream ended with {finish:?} after {} tokens",
                    v.len()
                );
                v
            })
            .collect()
    })
}

/// Greedy run of `prompts` through a fresh serving engine.
fn run_engine_opts(
    dev: &Device,
    spec: &TinyLlamaSpec,
    dtype: ServingDType,
    num_blocks: usize,
    prompts: &[Vec<u32>],
    o: Opts,
) -> Run {
    let e = start_engine(dev, spec, dtype, num_blocks, o);
    let outs = run_batch(&e.handle, prompts, o);
    let run = Run {
        outs,
        preemptions: e.handle.preemptions_total(),
        host_kv_enabled: e.handle.host_kv_stats().is_some(),
        prefix_hit_tokens: e.handle.prefix_cache_hit_tokens(),
    };
    assert_eq!(e.handle.moe_nonfinite_total(), 0, "non-finite logits");
    e.handle.shutdown();
    run
}

/// Greedy run of `prompts` through the serving engine (`EngineHandle`, eager,
/// no prefix cache, no host tier) with a pool of `num_blocks`.
fn run_engine(dev: &Device, spec: &TinyLlamaSpec, dtype: ServingDType, num_blocks: usize, prompts: &[Vec<u32>]) -> Run {
    run_engine_opts(dev, spec, dtype, num_blocks, prompts, Opts::default())
}

/// Every sequence must produce enough tokens that the preempted ones were
/// actually re-prefilled mid-decode (the test cannot pass vacuously).
fn assert_long_enough(outs: &[Vec<u32>], what: &str) {
    for (i, o) in outs.iter().enumerate() {
        assert!(o.len() >= 20, "{what}: sequence {i} stopped after {} tokens: {o:?}", o.len());
    }
}

/// CPU reference for recompute preemption (runs on every CI runner).
#[test]
fn preemption_recomputes_cpu() {
    let spec = TinyLlamaSpec::head64();
    let ps = prompts();
    let pool = small_pool(&ps);
    let a = run_engine(&Device::Cpu, &spec, ServingDType::F32, BIG_POOL, &ps);
    assert_long_enough(&a.outs, "cpu big pool");
    assert_eq!(a.preemptions, 0, "the big pool must not preempt");
    let b = run_engine(&Device::Cpu, &spec, ServingDType::F32, pool, &ps);
    assert!(b.preemptions > 0, "a {pool}-block pool must preempt");
    assert_eq!(b.outs, a.outs, "recompute preemption changed greedy output");
    eprintln!("preemption_recomputes_cpu: pool {pool} blocks, {} preemptions", b.preemptions);
}

/// Recompute preemption on the Apple GPU: F32 greedy output with a tiny pool
/// equals the large-pool Metal run AND the CPU reference token for token, the
/// host tier is off, and preemptions happened.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_preemption_recomputes() {
    let Some(metal) = super::metal_test_device() else { return };
    let spec = TinyLlamaSpec::head64();
    let ps = prompts();
    let pool = small_pool(&ps);
    let cpu = run_engine(&Device::Cpu, &spec, ServingDType::F32, BIG_POOL, &ps);
    assert_long_enough(&cpu.outs, "cpu big pool");

    let a = run_engine(&metal, &spec, ServingDType::F32, BIG_POOL, &ps);
    assert_eq!(a.preemptions, 0, "metal: the big pool must not preempt");
    assert!(!a.host_kv_enabled);
    let b = run_engine(&metal, &spec, ServingDType::F32, pool, &ps);
    assert!(!b.host_kv_enabled, "metal: no host KV tier");
    assert!(b.preemptions > 0, "metal: a {pool}-block pool must preempt");
    assert_eq!(b.outs, a.outs, "metal: recompute preemption changed greedy output");
    assert_eq!(b.outs, cpu.outs, "metal preempted run differs from the CPU reference");
    eprintln!("metal_preemption_recomputes: pool {pool} blocks, {} preemptions", b.preemptions);
}

/// The core engine refuses a host KV tier on Metal (an error, not a warn).
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_engine_rejects_host_kv() {
    use crate::serving::engine_loop::HostKvEngineConfig;
    use crate::serving::host_ram::HostRamAccountant;
    let Some(metal) = super::metal_test_device() else { return };
    let d = tempfile::tempdir().unwrap();
    let spec = TinyLlamaSpec::head64();
    write_tiny_llama_with(d.path(), &spec).unwrap();
    let model =
        load_model_from_safetensors(d.path(), &metal, QuantizationMethod::None, candle_core::DType::F32).unwrap();
    let tok = Tokenizer::from_file(d.path().join("tokenizer.json")).unwrap();
    let acct = HostRamAccountant::shared_simulated(0, None, 16 << 30);
    let r = EngineHandle::start(
        model,
        tok,
        EOS_TOKEN_ID,
        metal,
        ServingEngineConfig {
            num_kv_cache_blocks: Some(16),
            enforce_eager: true,
            serving_dtype: ServingDType::F32,
            host_kv: Some(HostKvEngineConfig::new(8 << 20, acct)),
            ..ServingEngineConfig::default()
        },
    );
    match r {
        Ok(h) => {
            h.shutdown();
            panic!("metal engine accepted a host KV tier");
        }
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains("not supported on Metal"), "{msg}");
        }
    }
}

// ─── 20-04: Metal vs CPU parity ─────────────────────────────────────────────

/// Forward-level harness (copied from `tiny_llama::cuda_tests`, without the
/// CUDA-graph parts): one sequence over a shuffled block table.
#[cfg(feature = "metal")]
mod fwd {
    use candle_core::{DType, Device, Tensor};

    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
    use crate::serving::models::{ForwardContext, ModelRunner};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::safetensors_loader::load_model_from_safetensors;
    use crate::serving::testing::tiny_llama::{write_tiny_llama_with, TinyLlamaSpec, VOCAB};

    pub(super) const NUM_BLOCKS: usize = 8;
    /// Shuffled physical blocks (128 token slots).
    const BLOCKS: [i32; NUM_BLOCKS] = [3, 0, 7, 1, 5, 2, 6, 4];

    struct Inputs {
        ids: Tensor,
        positions: Tensor,
        slots: Tensor,
        block_table: Tensor,
        context_lens: Tensor,
    }

    fn inputs(dev: &Device, ids: &[u32], start_pos: usize) -> Inputs {
        let n = ids.len();
        let ids_i64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
        let pos: Vec<i64> = (start_pos..start_pos + n).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start_pos..start_pos + n)
            .map(|p| BLOCKS[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32)
            .collect();
        Inputs {
            ids: Tensor::new(ids_i64.as_slice(), dev).unwrap(),
            positions: Tensor::new(pos.as_slice(), dev).unwrap(),
            slots: Tensor::new(slots.as_slice(), dev).unwrap(),
            block_table: Tensor::new(&BLOCKS[..], dev).unwrap().reshape((1, NUM_BLOCKS)).unwrap(),
            context_lens: Tensor::new(&[(start_pos + n) as i32], dev).unwrap(),
        }
    }

    fn forward(
        model: &dyn ModelRunner,
        backend: &dyn KernelBackend,
        kv: &[(Tensor, Tensor)],
        inp: &Inputs,
        start_pos: usize,
    ) -> Tensor {
        let n = inp.ids.elem_count();
        let ctx = ForwardContext {
            positions: &inp.positions,
            block_table: &inp.block_table,
            slot_mapping: &inp.slots,
            context_lens: &inp.context_lens,
            query_start_loc: &[0, n],
            seq_lens: &[start_pos + n],
            kv_caches: kv,
            max_context_len: start_pos + n,
            is_all_decode: n == 1 && start_pos > 0,
            backend,
            kv_quant: None,
            seq_ids: None,
            token_ids: None,
        };
        model.forward(&inp.ids, &ctx).unwrap()
    }

    /// Prefill `prompt` in one shot, then decode `decode` one token at a
    /// time (paged attention). Returns every logits row, `[len][VOCAB]`.
    pub(super) fn prefill_decode(
        dev: &Device,
        spec: &TinyLlamaSpec,
        dtype: DType,
        kv_dtype: DType,
        prompt: &[u32],
        decode: &[u32],
    ) -> Vec<Vec<f32>> {
        assert!(prompt.len() + decode.len() <= NUM_BLOCKS * BLOCK_SIZE);
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama_with(d.path(), spec).unwrap();
        let model = load_model_from_safetensors(d.path(), dev, QuantizationMethod::None, dtype).unwrap();
        let backend = detect_backend(Some(dev));
        let kv = allocate_kv_caches(
            spec.num_layers,
            NUM_BLOCKS,
            spec.num_kv_heads,
            spec.head_size,
            BLOCK_SIZE,
            kv_dtype,
            dev,
        )
        .unwrap();
        let rows = |t: Tensor| -> Vec<Vec<f32>> {
            let r: Vec<Vec<f32>> = t.to_dtype(DType::F32).unwrap().to_vec2().unwrap();
            assert!(r.iter().all(|row| row.len() == VOCAB));
            r
        };
        let mut out = rows(forward(model.as_ref(), backend.as_ref(), &kv, &inputs(dev, prompt, 0), 0));
        for (i, &t) in decode.iter().enumerate() {
            let pos = prompt.len() + i;
            out.extend(rows(forward(model.as_ref(), backend.as_ref(), &kv, &inputs(dev, &[t], pos), pos)));
        }
        out
    }

    /// Prefill `prompt` (F32 KV), drain the MoE step stats, then measure the
    /// Metal host-wait count delta around ONE decode forward of `token` plus
    /// its logits readback. Returns (waits, MoE layer calls of that step).
    /// The inputs are uploaded before the measured window.
    pub(super) fn decode_step_waits(model: &dyn ModelRunner, dev: &Device, prompt: &[u32], token: u32) -> (u64, u32) {
        let Device::Metal(m) = dev else { panic!("decode_step_waits needs Metal") };
        let cfg = model.config().clone();
        let backend = detect_backend(Some(dev));
        let kv = allocate_kv_caches(cfg.num_layers, NUM_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, dev)
            .unwrap();
        let pre = forward(model, backend.as_ref(), &kv, &inputs(dev, prompt, 0), 0);
        let _: Vec<Vec<f32>> = pre.to_vec2().unwrap();
        let _ = model.take_moe_step_stats();
        let pos = prompt.len();
        let inp = inputs(dev, &[token], pos);
        let w0 = m.host_wait_count();
        let logits = forward(model, backend.as_ref(), &kv, &inp, pos);
        let row: Vec<Vec<f32>> = logits.to_vec2().unwrap();
        let w1 = m.host_wait_count();
        assert!(row[0].iter().all(|v| v.is_finite()));
        let st = model.take_moe_step_stats().expect("MoE stats");
        (w1 - w0, st.moe_layers)
    }
}

#[cfg(feature = "metal")]
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    (dot / (na * nb).max(1e-30)) as f32
}

#[cfg(feature = "metal")]
fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

#[cfg(feature = "metal")]
fn max_diff_rows(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Half-precision rows vs an F32 reference: (min cosine, argmax mismatches).
#[cfg(feature = "metal")]
fn half_vs_ref(got: &[Vec<f32>], want: &[Vec<f32>]) -> (f32, usize) {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().flatten().all(|x| x.is_finite()), "non-finite logits");
    let min_cos = got.iter().zip(want).map(|(g, w)| cosine(g, w)).fold(1.0, f32::min);
    let mismatches = got.iter().zip(want).filter(|(g, w)| argmax(g) != argmax(w)).count();
    (min_cos, mismatches)
}

/// The forward-level specs: head 64/128/256 (4q/2kv) and head 256 with GQA 8
/// (16q/2kv, the Qwen gated-attention shape), 2 layers each.
#[cfg(feature = "metal")]
fn head_specs() -> [(&'static str, TinyLlamaSpec); 4] {
    let s = |head_size, num_heads| TinyLlamaSpec { head_size, num_heads, num_kv_heads: 2, num_layers: 2 };
    [("hs64", s(64, 4)), ("hs128", s(128, 4)), ("hs256", s(256, 4)), ("hs256-gqa8", s(256, 16))]
}

#[cfg(feature = "metal")]
fn fallback_calls() -> u64 {
    crate::serving::models::attention::GATHER_FALLBACK_CALLS.with(|c| c.get())
}

/// Prefill 40 tokens (SDPA over fresh K/V) then 4 decode steps (paged
/// attention) on Metal and CPU, for every head spec: F32 within 1e-3 of CPU
/// F32 on every row; F16 Metal vs CPU F32 cosine > 0.999 with the same top-1.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_forward_matches_cpu_heads() {
    use candle_core::DType;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let ids = prompt(40, 7, 3);
    let decode = [17u32, 23, 31, 45];
    let before = fallback_calls();
    for (name, spec) in head_specs() {
        let cpu = fwd::prefill_decode(&Device::Cpu, &spec, DType::F32, DType::F32, &ids, &decode);
        let m32 = fwd::prefill_decode(&metal, &spec, DType::F32, DType::F32, &ids, &decode);
        let m16 = fwd::prefill_decode(&metal, &spec, DType::F16, DType::F16, &ids, &decode);
        let d32 = max_diff_rows(&m32, &cpu);
        let (cos16, miss16) = half_vs_ref(&m16, &cpu);
        eprintln!("metal_forward_matches_cpu_heads {name}: F32 max|diff| {d32:e}; F16 min cosine {cos16:.6}, argmax mismatches {miss16}/{}", cpu.len());
        assert!(d32 < 1e-3, "{name}: Metal F32 vs CPU max|diff| {d32}");
        assert!(cos16 > 0.999, "{name}: Metal F16 vs CPU F32 min cosine {cos16}");
        assert_eq!(miss16, 0, "{name}: Metal F16 top-1 differs from CPU F32 on {miss16} rows");
    }
    assert_eq!(fallback_calls(), before, "a Metal forward used the host-readback gather fallback");
}

/// Chunked prefill on Metal (each chunk attends to cached context through
/// `MetalBackend::gather_kv`) equals single-shot prefill and the CPU result.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_chunked_prefill_matches_single_and_cpu() {
    use super::tiny_llama::context_prefill::chunked_vs_single_with;
    use candle_core::DType;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let before = fallback_calls();
    let specs = head_specs();
    for (name, spec) in [specs[0], specs[3]] {
        let (cpu_single, cpu_chunked) = chunked_vs_single_with(&Device::Cpu, &spec, DType::F32, DType::F32, 100, 32);
        let (single, chunked) = chunked_vs_single_with(&metal, &spec, DType::F32, DType::F32, 100, 32);
        let d_chunk = max_diff_rows(&single, &chunked);
        let d_cpu = max_diff_rows(&single, &cpu_single);
        let d_cpu_chunked = max_diff_rows(&chunked, &cpu_chunked);
        let (h_single, h_chunked) = chunked_vs_single_with(&metal, &spec, DType::F16, DType::F16, 100, 32);
        let cos_chunk = h_single.iter().zip(&h_chunked).map(|(a, b)| cosine(a, b)).fold(1.0, f32::min);
        let (cos_cpu, miss) = half_vs_ref(&h_chunked, &cpu_single);
        eprintln!(
            "metal_chunked_prefill {name}: F32 chunked vs single {d_chunk:e}, Metal vs CPU single {d_cpu:e}, chunked {d_cpu_chunked:e}; \
             F16 chunked vs single min cosine {cos_chunk:.6}, F16 chunked vs CPU F32 min cosine {cos_cpu:.6} (argmax mismatches {miss}/100)"
        );
        assert!(d_chunk < 1e-4, "{name}: Metal chunked vs single max|diff| {d_chunk}");
        assert!(d_cpu < 1e-3, "{name}: Metal vs CPU single-shot max|diff| {d_cpu}");
        assert!(d_cpu_chunked < 1e-3, "{name}: Metal vs CPU chunked max|diff| {d_cpu_chunked}");
        assert!(cos_chunk > 0.999, "{name}: F16 chunked vs single min cosine {cos_chunk}");
        assert!(cos_cpu > 0.999, "{name}: F16 chunked vs CPU F32 min cosine {cos_cpu}");
    }
    assert_eq!(fallback_calls(), before, "Metal chunked prefill used the host-readback gather fallback");
}

/// Five prompts of mixed lengths (3..=40 tokens).
fn mixed_prompts() -> Vec<Vec<u32>> {
    vec![prompt(3, 5, 2), prompt(12, 7, 3), prompt(21, 11, 5), prompt(33, 13, 9), prompt(40, 17, 1)]
}

/// Batched greedy decode through the whole engine, with prompts chunked by a
/// 64-token step budget (cached-context prefill inside the engine): Metal
/// F32 tokens == CPU F32 tokens, head 64 and head 256 GQA 8.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_engine_greedy_matches_cpu() {
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let specs = head_specs();
    let ps = mixed_prompts();
    let o = Opts { max_tokens: 24, max_num_batched_tokens: 64, ..Opts::default() };
    for (name, spec) in [specs[0], specs[3]] {
        let cpu = run_engine_opts(&Device::Cpu, &spec, ServingDType::F32, BIG_POOL, &ps, o);
        let gpu = run_engine_opts(&metal, &spec, ServingDType::F32, BIG_POOL, &ps, o);
        for (i, v) in cpu.outs.iter().enumerate() {
            assert!(v.len() >= 8, "{name}: cpu sequence {i} stopped after {} tokens: {v:?}", v.len());
        }
        assert_eq!(gpu.outs, cpu.outs, "{name}: Metal F32 greedy tokens differ from CPU");
        let lens: Vec<usize> = gpu.outs.iter().map(Vec::len).collect();
        eprintln!("metal_engine_greedy_matches_cpu {name}: equal, output lengths {lens:?}");
    }
}

/// Two prompts of 600 and 700 tokens decoded together: max_context_len > 512
/// selects paged attention V2, with both sequences in one dispatch (the 18-04
/// bug shape). Metal F32 == CPU, nothing was preempted (so the two never
/// ran one at a time), and V2 saw num_seqs >= 2.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_engine_long_context_v2() {
    use crate::serving::kernels::metal_dispatch::V2_MAX_NUM_SEQS;
    use std::sync::atomic::Ordering;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let spec = TinyLlamaSpec { head_size: 128, ..TinyLlamaSpec::default() };
    let ps = vec![prompt(600, 7, 3), prompt(700, 11, 5)];
    // Full length: ceil(616/16) + ceil(716/16) = 39 + 45 = 84 blocks.
    let need: usize = ps.iter().map(|p| (p.len() + 16).div_ceil(BLOCK_SIZE)).sum();
    let pool = 96;
    assert!(need <= pool, "fixture: {need} blocks do not fit {pool}");
    let o = Opts { max_tokens: 16, max_num_seqs: 2, max_num_batched_tokens: 512, ..Opts::default() };
    let cpu = run_engine_opts(&Device::Cpu, &spec, ServingDType::F32, pool, &ps, o);
    V2_MAX_NUM_SEQS.store(0, Ordering::Relaxed);
    let gpu = run_engine_opts(&metal, &spec, ServingDType::F32, pool, &ps, o);
    let v2_seqs = V2_MAX_NUM_SEQS.load(Ordering::Relaxed);
    eprintln!(
        "metal_engine_long_context_v2: lengths {:?}, preemptions {}, V2 max num_seqs {v2_seqs}",
        gpu.outs.iter().map(Vec::len).collect::<Vec<_>>(),
        gpu.preemptions
    );
    assert_eq!(gpu.preemptions, 0, "the {pool}-block pool must hold both sequences");
    assert_eq!(cpu.preemptions, 0);
    assert!(v2_seqs >= 2, "V2 never ran with both sequences in one batch (max num_seqs {v2_seqs})");
    for (i, v) in cpu.outs.iter().enumerate() {
        assert!(v.len() >= 2, "cpu sequence {i} stopped after {} tokens", v.len());
    }
    assert_eq!(gpu.outs, cpu.outs, "Metal V2 greedy tokens differ from CPU");
}

/// Two requests sharing a 48-token prefix, the second submitted after the
/// first finished: the second reuses >= 48 cached tokens, and F32 outputs
/// equal a prefix-cache-off run and the CPU reference.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_engine_prefix_hit_matches_cold() {
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let spec = TinyLlamaSpec::head64();
    let prefix = prompt(48, 7, 3);
    let mut a = prefix.clone();
    a.extend(prompt(9, 13, 2));
    let mut b = prefix.clone();
    b.extend(prompt(14, 19, 6));
    let ps = vec![a, b];
    let base = Opts { max_tokens: 24, sequential: true, ..Opts::default() };
    let hot = run_engine_opts(&metal, &spec, ServingDType::F32, BIG_POOL, &ps, Opts { enable_prefix_cache: true, ..base });
    let cold = run_engine_opts(&metal, &spec, ServingDType::F32, BIG_POOL, &ps, base);
    let cpu = run_engine_opts(&Device::Cpu, &spec, ServingDType::F32, BIG_POOL, &ps, base);
    eprintln!("metal_engine_prefix_hit_matches_cold: prefix hit tokens {}", hot.prefix_hit_tokens);
    assert!(hot.prefix_hit_tokens >= 48, "prefix hit tokens {} < 48", hot.prefix_hit_tokens);
    assert_eq!(cold.prefix_hit_tokens, 0);
    assert_eq!(hot.outs, cold.outs, "prefix-cache hit changed Metal F32 greedy output");
    assert_eq!(cold.outs, cpu.outs, "Metal F32 differs from CPU");
}

/// The Metal default dtype (Auto -> F16): a batch completes without errors
/// or non-finite logits, and 20 identical runs give identical tokens
/// (encoder / hazard races, Pitfall 7). Agreement with CPU F32 on the first
/// 4 tokens is printed, not asserted (F16 may flip near-ties).
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_engine_default_dtype_f16_deterministic() {
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let resolved = crate::serving::quantization::resolve_serving_dtype(ServingDType::Auto, &metal).unwrap();
    assert_eq!(resolved, candle_core::DType::F16, "Metal Auto must resolve to F16");
    let spec = TinyLlamaSpec::head64();
    let ps = mixed_prompts();
    let o = Opts { max_tokens: 16, ..Opts::default() };
    let cpu = run_engine_opts(&Device::Cpu, &spec, ServingDType::F32, BIG_POOL, &ps, o);
    let e = start_engine(&metal, &spec, ServingDType::Auto, BIG_POOL, o);
    let first = run_batch(&e.handle, &ps, o);
    for i in 1..20 {
        let again = run_batch(&e.handle, &ps, o);
        assert_eq!(again, first, "F16 run {i} differs from run 0");
    }
    assert_eq!(e.handle.moe_nonfinite_total(), 0, "non-finite logits");
    e.handle.shutdown();
    let (mut same, mut total) = (0, 0);
    for (g, c) in first.iter().zip(&cpu.outs) {
        for (x, y) in g.iter().zip(c).take(4) {
            total += 1;
            same += usize::from(x == y);
        }
    }
    eprintln!("metal_engine_default_dtype_f16_deterministic: 20 runs identical; first-4-token agreement with CPU F32 {same}/{total}");
}

// ─── 21-03: qwen3moe GGUF (IndexedGguf) through the engine on Metal ─────────

#[cfg(feature = "metal")]
mod moe_gguf {
    use candle_core::Device;
    use tokenizers::Tokenizer;

    use crate::serving::engine_loop::{EngineHandle, MoeMetricsSnapshot, ServingEngineConfig, TokenLogprob, TokenReceiver};
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::quantization::{KVCacheDType, ServingDType};
    use crate::serving::sequence::{FinishReason, SamplingParams};
    use crate::serving::testing::tiny_qwen_moe_gguf::{load_tiny_qwen3moe_gguf, write_tiny_qwen3moe_gguf, TinyQwen3MoeGgufParams};

    /// The fixture's `tokenizer.ggml.eos_token_id`.
    pub(super) const MOE_EOS: u32 = 0;
    const MOE_POOL: usize = 160;

    pub(super) struct MoeFx {
        _dir: tempfile::TempDir,
        pub(super) gguf: std::path::PathBuf,
        tok: std::path::PathBuf,
        pub(super) layers: usize,
    }

    pub(super) fn moe_fx(p: TinyQwen3MoeGgufParams) -> MoeFx {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen3moe_gguf(d.path(), &p).unwrap();
        MoeFx { gguf: s.gguf_path, tok: s.tokenizer_path, layers: s.num_layers, _dir: d }
    }

    #[derive(Clone, Copy)]
    pub(super) struct MoeOpts {
        pub(super) max_tokens: usize,
        pub(super) max_num_batched_tokens: usize,
        pub(super) kv: KVCacheDType,
        /// Top logprobs per token (0 = none).
        pub(super) top_logprobs: usize,
    }

    impl Default for MoeOpts {
        fn default() -> Self {
            Self { max_tokens: 24, max_num_batched_tokens: 256, kv: KVCacheDType::Auto, top_logprobs: 0 }
        }
    }

    pub(super) fn engine_config(o: MoeOpts) -> ServingEngineConfig {
        ServingEngineConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: o.max_num_batched_tokens,
            block_size: super::BLOCK_SIZE,
            num_kv_cache_blocks: Some(MOE_POOL),
            enable_prefix_cache: false,
            enforce_eager: true,
            // GGUF serving runs F32 activations.
            serving_dtype: ServingDType::F32,
            kv_cache_dtype: o.kv,
            ..ServingEngineConfig::default()
        }
    }

    /// Load the fixture on `dev` with `choice`; returns the per-layer
    /// executor kinds the loader picked.
    pub(super) fn load(
        fx: &MoeFx,
        dev: &Device,
        choice: ExecutorChoice,
    ) -> (Box<dyn crate::serving::models::ModelRunner>, Tokenizer, Vec<ExecutorKind>) {
        let model = load_tiny_qwen3moe_gguf(&fx.gguf, dev, choice).unwrap();
        let kinds = model.moe_executor_kinds();
        assert_eq!(kinds.len(), fx.layers, "every layer is MoE");
        (model, Tokenizer::from_file(&fx.tok).unwrap(), kinds)
    }

    pub(super) fn start(fx: &MoeFx, dev: &Device, choice: ExecutorChoice, o: MoeOpts) -> (EngineHandle, Vec<ExecutorKind>) {
        let (model, tok, kinds) = load(fx, dev, choice);
        (EngineHandle::start(model, tok, MOE_EOS, dev.clone(), engine_config(o)).unwrap(), kinds)
    }

    /// One stream: tokens and, per token, the top logprobs (if requested).
    #[derive(Clone, Debug)]
    pub(super) struct Stream {
        pub(super) tokens: Vec<u32>,
        pub(super) top: Vec<Vec<TokenLogprob>>,
    }

    async fn drain(mut rx: TokenReceiver) -> (Stream, Option<FinishReason>) {
        let mut s = Stream { tokens: Vec::new(), top: Vec::new() };
        while let Some(t) = rx.recv().await {
            s.tokens.push(t.token_id);
            s.top.push(t.top_logprobs.clone().unwrap_or_default());
            if t.finish_reason.is_some() {
                return (s, t.finish_reason);
            }
        }
        (s, None)
    }

    /// Greedy streams of `prompts` submitted together, drained concurrently.
    /// Every stream ends with MaxTokens or EndOfSequence.
    pub(super) fn run_batch(handle: &EngineHandle, prompts: &[Vec<u32>], o: MoeOpts) -> Vec<Stream> {
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: o.max_tokens,
            logprobs: o.top_logprobs > 0,
            top_logprobs: o.top_logprobs,
            ..Default::default()
        };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let rxs: Vec<_> = prompts.iter().map(|p| handle.submit(p.clone(), params.clone()).unwrap()).collect();
            let tasks: Vec<_> = rxs.into_iter().map(|rx| tokio::spawn(drain(rx))).collect();
            let mut out = Vec::new();
            for t in tasks {
                let (s, finish) = t.await.unwrap();
                assert!(
                    matches!(finish, Some(FinishReason::MaxTokens | FinishReason::EndOfSequence)),
                    "stream ended with {finish:?} after {} tokens",
                    s.tokens.len()
                );
                out.push(s);
            }
            out
        })
    }

    /// Sequential single prompts of 5, 37 and 300 tokens, then a 4-way
    /// concurrent batch: 7 streams.
    pub(super) fn parity_workload(handle: &EngineHandle, o: MoeOpts) -> Vec<Stream> {
        let mut out = Vec::new();
        for p in [super::prompt(5, 7, 3), super::prompt(37, 11, 5), super::prompt(300, 13, 9)] {
            out.extend(run_batch(handle, &[p], o));
        }
        out.extend(run_batch(handle, &batch4(), o));
        out
    }

    pub(super) fn batch4() -> Vec<Vec<u32>> {
        vec![super::prompt(9, 17, 1), super::prompt(16, 19, 4), super::prompt(23, 5, 2), super::prompt(31, 3, 7)]
    }

    pub(super) fn metrics(handle: &EngineHandle) -> MoeMetricsSnapshot {
        handle.moe_metrics()
    }
}

/// MMOE-01 (ROADMAP criterion 1): with Auto on Metal every MoE layer runs
/// IndexedGguf and the engine records 0 MoE host syncs over a chunked
/// 300-token prefill (256-token steps x k=8 = 2048 slots, two 1024-slot
/// Metal routing chunks per layer) plus 3 concurrent prompts x 16 decode
/// steps. Control: Force(Grouped) syncs, exactly one per MoE layer for an
/// isolated decode step.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_moe_engine_zero_host_syncs() {
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::testing::tiny_qwen_moe_gguf::TinyQwen3MoeGgufParams;
    use moe_gguf::*;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    // k = 8 so a 256-token step crosses the 1024-slot Metal chunk.
    let fx = moe_fx(TinyQwen3MoeGgufParams { experts: 16, top_k: 8, ..TinyQwen3MoeGgufParams::default() });
    let o = MoeOpts { max_tokens: 16, max_num_batched_tokens: 256, ..MoeOpts::default() };
    let long = vec![prompt(300, 13, 9)];
    let short = vec![prompt(6, 7, 3), prompt(11, 11, 5), prompt(14, 17, 1)];

    let (h, kinds) = start(&fx, &metal, ExecutorChoice::Auto, o);
    assert_eq!(kinds, vec![ExecutorKind::IndexedGguf; fx.layers], "Auto on Metal must pick IndexedGguf");
    let a = run_batch(&h, &long, o);
    let b = run_batch(&h, &short, o);
    let m = metrics(&h);
    h.shutdown();
    eprintln!(
        "metal_moe_engine_zero_host_syncs: Auto: steps {}, host_syncs {}, indexed calls {}, grouped calls {}, nonfinite {}, lengths {:?}",
        m.steps_total,
        m.host_syncs_total,
        m.executor_calls_for(ExecutorKind::IndexedGguf),
        m.executor_calls_for(ExecutorKind::Grouped),
        m.nonfinite_total,
        a.iter().chain(&b).map(|s| s.tokens.len()).collect::<Vec<_>>()
    );
    assert_eq!(m.host_syncs_total, 0, "IndexedGguf engine run synced");
    assert!(m.executor_calls_for(ExecutorKind::IndexedGguf) > 0);
    assert_eq!(m.executor_calls_for(ExecutorKind::Grouped), 0);
    assert_eq!(m.nonfinite_total, 0);
    // Every engine step that ran the model ran IndexedGguf on every layer.
    assert_eq!(m.executor_calls_for(ExecutorKind::IndexedGguf), m.steps_total * fx.layers as u64);

    // Control on the same workload: Grouped reads every route on the host.
    let (h, kinds) = start(&fx, &metal, ExecutorChoice::Force(ExecutorKind::Grouped), o);
    assert_eq!(kinds, vec![ExecutorKind::Grouped; fx.layers]);
    run_batch(&h, &long, o);
    run_batch(&h, &short, o);
    let g = metrics(&h);
    h.shutdown();
    assert!(g.host_syncs_total > 0, "Grouped control did not sync");
    assert_eq!(g.executor_calls_for(ExecutorKind::IndexedGguf), 0);

    // Isolated decode step (engine driven on this thread): +1 sync per layer.
    let (model, tok, _) = load(&fx, &metal, ExecutorChoice::Force(ExecutorKind::Grouped));
    let (mut eng, handle) =
        crate::serving::engine_loop::EngineHandle::build_engine(model, tok, MOE_EOS, metal.clone(), engine_config(o), None).unwrap();
    let params = crate::serving::sequence::SamplingParams { temperature: 0.0, max_tokens: 4, ..Default::default() };
    let mut rx = handle.submit(prompt(10, 7, 3), params).unwrap();
    let mut got = 0;
    for _ in 0..10 {
        eng.step_once();
        while rx.try_recv().is_ok() {
            got += 1;
        }
        if got > 0 {
            break;
        }
    }
    assert_eq!(got, 1, "prefill step produced the first token");
    let before = handle.moe_metrics().host_syncs_total;
    assert!(eng.step_once(), "decode step ran");
    assert!(rx.try_recv().is_ok(), "decode step produced a token");
    let per_step = handle.moe_metrics().host_syncs_total - before;
    eprintln!(
        "metal_moe_engine_zero_host_syncs: Grouped control: host_syncs {} over the workload, {per_step} for one decode step ({} MoE layers)",
        g.host_syncs_total, fx.layers
    );
    assert_eq!(per_step, fx.layers as u64, "Grouped: one host sync per MoE layer per decode step");
    drop(rx);
    eng.step_once();
}

/// First index where two token streams differ.
#[cfg(feature = "metal")]
fn first_divergence(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then(|| a.len().min(b.len())))
}

/// Near ties at the first CPU/Metal divergence of each stream: `(stream,
/// step, CPU top-2 logprob gap)`.
#[cfg(feature = "metal")]
fn cpu_divergences(metal: &[moe_gguf::Stream], cpu: &[moe_gguf::Stream]) -> Vec<(usize, usize, f32)> {
    let mut out = Vec::new();
    for (i, (x, z)) in metal.iter().zip(cpu).enumerate() {
        let Some(j) = first_divergence(&x.tokens, &z.tokens) else { continue };
        let top = &z.top[j];
        assert!(top.len() >= 2, "stream {i} step {j}: CPU top logprobs missing");
        out.push((i, j, top[0].logprob - top[1].logprob));
    }
    out
}

/// MMOE-02 at engine level, tiny qwen3moe GGUF, prompts of 5, 37 and 300
/// tokens plus a 4-way batch, 24 greedy tokens each:
/// - QuantMix: IndexedGguf on Metal == Grouped on Metal, token for token;
/// - AllF32: IndexedGguf on Metal == Grouped on CPU, except where the first
///   divergence is a near tie (top-2 logprob gap < 0.01 in the CPU arm).
///   The cross-device arm uses AllF32 because candle's CPU `QMatMul`
///   quantizes activations to Q8 before every quantized dot (attention,
///   lm_head and experts), so QuantMix CPU vs Metal is not an fp-rounding
///   comparison; its divergences are printed, not asserted.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_moe_engine_greedy_matches_grouped() {
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::testing::tiny_qwen_moe_gguf::{FixtureVariant, TinyQwen3MoeGgufParams};
    use moe_gguf::*;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let quant = moe_fx(TinyQwen3MoeGgufParams::default());
    let f32fx = moe_fx(TinyQwen3MoeGgufParams::with_variant(FixtureVariant::AllF32));
    let o = MoeOpts::default();
    let lp = MoeOpts { top_logprobs: 2, ..o };
    let arm = |fx: &MoeFx, dev: &Device, kind: ExecutorKind, o: MoeOpts| {
        let (h, kinds) = start(fx, dev, ExecutorChoice::Force(kind), o);
        assert_eq!(kinds, vec![kind; fx.layers]);
        let out = parity_workload(&h, o);
        let m = metrics(&h);
        h.shutdown();
        assert_eq!(m.nonfinite_total, 0, "{kind:?} on {dev:?}: non-finite");
        assert_eq!(m.executor_calls_for(kind), m.steps_total * fx.layers as u64);
        (out, m)
    };
    let (a, ma) = arm(&quant, &metal, ExecutorKind::IndexedGguf, o);
    let (b, mb) = arm(&quant, &metal, ExecutorKind::Grouped, o);
    let (cq, _) = arm(&quant, &Device::Cpu, ExecutorKind::Grouped, lp);
    let (a32, ma32) = arm(&f32fx, &metal, ExecutorKind::IndexedGguf, o);
    let (c32, _) = arm(&f32fx, &Device::Cpu, ExecutorKind::Grouped, lp);
    assert_eq!(ma.host_syncs_total + ma32.host_syncs_total, 0);
    assert!(mb.host_syncs_total > 0);
    let lens: Vec<usize> = a.iter().map(|s| s.tokens.len()).collect();
    for st in a.iter().chain(&a32) {
        assert!(st.tokens.len() >= 8, "stream too short to compare: {lens:?}");
    }
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.tokens, y.tokens, "QuantMix stream {i}: IndexedGguf (Metal) differs from Grouped (Metal)");
    }
    let quant_cpu = cpu_divergences(&a, &cq);
    let f32_cpu = cpu_divergences(&a32, &c32);
    for &(i, j, gap) in &f32_cpu {
        assert!(gap < 0.01, "AllF32 stream {i}: Metal vs CPU divergence at step {j} is not a near tie (gap {gap})");
    }
    eprintln!(
        "metal_moe_engine_greedy_matches_grouped: {} streams, lengths {lens:?}; QuantMix Metal IndexedGguf == Metal Grouped; \
         AllF32 Metal vs CPU divergences (stream, step, gap) {f32_cpu:?}; QuantMix CPU (Q8 activations, report only) {quant_cpu:?}; \
         host syncs indexed {} grouped {}",
        a.len(),
        ma.host_syncs_total,
        mb.host_syncs_total
    );
}

/// IndexedGguf on Metal with F16 KV: the same batch (4 short prompts plus
/// the 300-token one) run 20 times gives identical tokens.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_moe_engine_indexed_deterministic() {
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::quantization::KVCacheDType;
    use crate::serving::testing::tiny_qwen_moe_gguf::TinyQwen3MoeGgufParams;
    use moe_gguf::*;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let fx = moe_fx(TinyQwen3MoeGgufParams::default());
    let o = MoeOpts { max_tokens: 16, kv: KVCacheDType::F16, ..MoeOpts::default() };
    let (h, kinds) = start(&fx, &metal, ExecutorChoice::Force(ExecutorKind::IndexedGguf), o);
    assert_eq!(kinds, vec![ExecutorKind::IndexedGguf; fx.layers]);
    let mut ps = batch4();
    ps.push(prompt(300, 13, 9));
    let tokens = |v: Vec<Stream>| v.into_iter().map(|s| s.tokens).collect::<Vec<_>>();
    let first = tokens(run_batch(&h, &ps, o));
    for i in 1..20 {
        assert_eq!(tokens(run_batch(&h, &ps, o)), first, "F16-KV IndexedGguf run {i} differs from run 0");
    }
    let m = metrics(&h);
    h.shutdown();
    assert_eq!(m.nonfinite_total, 0);
    assert_eq!(m.host_syncs_total, 0);
    eprintln!(
        "metal_moe_engine_indexed_deterministic: 20 runs identical, lengths {:?}, {} steps",
        first.iter().map(Vec::len).collect::<Vec<_>>(),
        m.steps_total
    );
}

/// Metal host waits (candle `MetalDevice::host_wait_count`) for one decode
/// forward plus its logits readback, on a 2-layer and a 4-layer QuantMix
/// fixture: equal under IndexedGguf (no per-layer wait), growing with layers
/// under Grouped (one route readback per layer). The model runs on this
/// thread, so `GATHER_FALLBACK_CALLS` covers it: it must not change.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs an Apple GPU (scripts/metal-local.sh)"]
fn metal_moe_forward_waits_layer_invariant() {
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::testing::tiny_qwen_moe_gguf::TinyQwen3MoeGgufParams;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let before = fallback_calls();
    let mut waits = std::collections::BTreeMap::new();
    for kind in [ExecutorKind::IndexedGguf, ExecutorKind::Grouped] {
        for layers in [2usize, 4] {
            let fx = moe_gguf::moe_fx(TinyQwen3MoeGgufParams { layers, ..TinyQwen3MoeGgufParams::default() });
            let (model, _, kinds) = moe_gguf::load(&fx, &metal, ExecutorChoice::Force(kind));
            assert_eq!(kinds, vec![kind; layers]);
            let (w, moe_layers) = fwd::decode_step_waits(model.as_ref(), &metal, &prompt(12, 7, 3), 17);
            eprintln!("metal_moe_forward_waits_layer_invariant: {kind:?} {layers} layers: {w} host waits per decode step (+ readback), {moe_layers} MoE layer calls");
            assert_eq!(moe_layers as usize, layers, "MoeStats per-layer count");
            waits.insert((format!("{kind:?}"), layers), w);
        }
    }
    let get = |k: &str, l: usize| waits[&(k.to_string(), l)];
    assert_eq!(get("IndexedGguf", 2), get("IndexedGguf", 4), "IndexedGguf host waits grow with layer count: {waits:?}");
    assert!(get("Grouped", 4) > get("Grouped", 2), "Grouped control: waits should grow with layers: {waits:?}");
    // The logits readback is the only wait under IndexedGguf. Grouped adds
    // `RoutePlan::host()` per layer: two readbacks (ids, weights), counted as
    // one MoeStats host sync.
    assert_eq!(get("IndexedGguf", 2), 1, "IndexedGguf: only the logits readback waits: {waits:?}");
    for l in [2usize, 4] {
        assert_eq!(get("Grouped", l), 1 + 2 * l as u64, "Grouped {l} layers: {waits:?}");
    }
    assert_eq!(fallback_calls(), before, "a forward used the host-readback gather fallback");
}

// ─── 23-06: Qwen4 (qwen4exp) fixture forward on Metal ─────────────────────

/// Forward harness for the tiny qwen4exp fixture on any device: one
/// sequence through the paged KV path (a hand-built `ForwardContext`, as in
/// `models::qwen4_tests`), the recurrent state carried in the model's pool.
#[cfg(feature = "metal")]
mod qwen4_fwd {
    use candle_core::{DType, Device, Tensor};

    use crate::serving::engine_loop::allocate_kv_caches;
    use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
    use crate::serving::models::moe::{ExecutorChoice, ExecutorKind};
    use crate::serving::models::qwen4::{read_qwen4_gguf, Qwen4Model};
    use crate::serving::models::{ForwardContext, ModelRunner};
    use crate::serving::quantization::QuantizationMethod;
    use crate::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};

    /// 128 token slots, shuffled physical blocks.
    const BLOCKS: [i32; 8] = [3, 0, 7, 1, 5, 2, 6, 4];

    /// Last-row logits of every forward and the token fed after each one.
    pub(super) struct Run {
        pub rows: Vec<Vec<f32>>,
        pub argmax: Vec<u32>,
    }

    /// Prefill `prompt` in one shot, then `decode` single-token steps. The
    /// token fed at decode step `s` is `forced[s]` when given (teacher
    /// forcing, so two devices stay aligned), else the previous argmax.
    pub(super) fn run(dev: &Device, p: &TinyQwen4Params, prompt: &[u32], decode: usize, forced: Option<&[u32]>) -> Run {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen4_gguf(d.path(), p).unwrap();
        let mut f = std::fs::File::open(&s.gguf_path).unwrap();
        let ct = read_qwen4_gguf(&mut f).unwrap();
        let model =
            Qwen4Model::from_gguf_with(ct, &mut f, dev, QuantizationMethod::None, ExecutorChoice::Force(ExecutorKind::Grouped), 4)
                .unwrap();
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(model.num_kv_layers(), BLOCKS.len(), cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, dev)
            .unwrap();
        let backend = detect_backend(Some(dev));
        assert!(prompt.len() + decode <= BLOCKS.len() * BLOCK_SIZE);
        let step = |ids: &[u32], start: usize| -> Vec<f32> {
            let n = ids.len();
            let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
            let slots: Vec<i32> =
                (start..start + n).map(|p| BLOCKS[p / BLOCK_SIZE] * BLOCK_SIZE as i32 + (p % BLOCK_SIZE) as i32).collect();
            let positions = Tensor::new(pos.as_slice(), dev).unwrap();
            let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
            let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
            let block_table = Tensor::new(&BLOCKS[..], dev).unwrap().reshape((1, BLOCKS.len())).unwrap();
            let ctx = ForwardContext {
                positions: &positions,
                block_table: &block_table,
                slot_mapping: &slot_mapping,
                context_lens: &context_lens,
                query_start_loc: &[0, n],
                seq_lens: &[start + n],
                kv_caches: &kv,
                max_context_len: start + n,
                is_all_decode: n == 1,
                backend: backend.as_ref(),
                kv_quant: None,
                seq_ids: Some(&[1]),
                token_ids: Some(ids),
            };
            let input = Tensor::new(ids, dev).unwrap();
            let out: Vec<Vec<f32>> = model.forward(&input, &ctx).unwrap().to_dtype(DType::F32).unwrap().to_vec2().unwrap();
            out.last().unwrap().clone()
        };
        let mut rows = vec![step(prompt, 0)];
        let mut argmax = vec![super::argmax(&rows[0]) as u32];
        for s in 0..decode {
            let tok = forced.map(|f| f[s]).unwrap_or(argmax[s]);
            let r = step(&[tok], prompt.len() + s);
            argmax.push(super::argmax(&r) as u32);
            rows.push(r);
        }
        assert!(rows.iter().flatten().all(|x| x.is_finite()), "non-finite qwen4 logits on {dev:?}");
        Run { rows, argmax }
    }
}

/// The tiny qwen4exp fixture (3 GDN layers on the Metal scan kernel, 1
/// gated-attention layer on paged attention, PLE, HC, MoE): prefill + 15
/// greedy decode steps.
/// - AllF32: Metal == CPU token for token (and == the llama.cpp golden),
///   every logits row within 1e-3.
/// - QuantMix: two Metal runs give identical ids; vs CPU (teacher-forced on
///   the CPU tokens), any argmax mismatch must be a near tie on the CPU
///   (top-2 margin < 0.05): CPU QMatMul quantizes activations to Q8_K,
///   Metal does not (Pitfall 10).
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_qwen4_fixture_forward_matches_cpu() {
    use crate::serving::testing::tiny_qwen4_gguf::{load_qwen4_fixture_golden, TinyQwen4Params};
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let golden = load_qwen4_fixture_golden("fixture_dense.json").unwrap();
    let prompt = golden.prompt_ids.clone();
    const DECODE: usize = 15;

    // AllF32
    let p = TinyQwen4Params::dense_f32();
    let cpu = qwen4_fwd::run(&Device::Cpu, &p, &prompt, DECODE, None);
    let dispatches = || crate::serving::kernels::metal_gdn::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed);
    let before = dispatches();
    let m = qwen4_fwd::run(&metal, &p, &prompt, DECODE, None);
    // 3 GDN layers x (1 prefill + DECODE) forwards, one dispatch each (other
    // tests may run kernels concurrently, so at least).
    let ran = dispatches() - before;
    let forced_ref = std::env::var("CRABINFER_QWEN4_GDN").is_ok_and(|v| v.eq_ignore_ascii_case("reference"));
    assert!(forced_ref || ran >= 3 * (DECODE + 1), "Metal forward did not run the GDN kernel ({ran} dispatches)");
    let d = max_diff_rows(&m.rows, &cpu.rows);
    eprintln!("metal_qwen4_fixture_forward_matches_cpu AllF32: ids {:?}, logits max|diff| {d:e}", m.argmax);
    assert_eq!(m.argmax, cpu.argmax, "AllF32: Metal vs CPU greedy ids");
    assert!(d < 1e-3, "AllF32: Metal vs CPU logits max|diff| {d}");
    let want = &golden.greedy_ids[..golden.greedy_ids.len().min(DECODE + 1)];
    assert_eq!(&m.argmax[..want.len()], want, "AllF32: Metal greedy ids vs llama.cpp golden");

    // QuantMix
    let p = TinyQwen4Params::dense_quant();
    let m1 = qwen4_fwd::run(&metal, &p, &prompt, DECODE, None);
    let m2 = qwen4_fwd::run(&metal, &p, &prompt, DECODE, None);
    assert_eq!(m1.argmax, m2.argmax, "QuantMix: Metal greedy ids differ between two runs");
    let det = max_diff_rows(&m1.rows, &m2.rows);
    let cpu = qwen4_fwd::run(&Device::Cpu, &p, &prompt, DECODE, None);
    let forced = qwen4_fwd::run(&metal, &p, &prompt, DECODE, Some(&cpu.argmax[..DECODE]));
    let mut ties = Vec::new();
    for (s, (row, (&c, &g))) in cpu.rows.iter().zip(cpu.argmax.iter().zip(&forced.argmax)).enumerate() {
        if c != g {
            let margin = (row[c as usize] - row[g as usize]).abs();
            assert!(margin < 0.05, "QuantMix step {s}: Metal argmax {g} vs CPU {c}, CPU margin {margin} is not a near tie");
            ties.push((s, margin));
        }
    }
    let dq = max_diff_rows(&forced.rows, &cpu.rows);
    eprintln!(
        "metal_qwen4_fixture_forward_matches_cpu QuantMix: Metal ids {:?} (run-to-run logits max|diff| {det:e}), CPU ids {:?}, \
         teacher-forced logits max|diff| {dq:e}, near-tie mismatches {ties:?}",
        m1.argmax, cpu.argmax
    );
}

/// 23-08: the tiny qwen4exp fixture through the serving engine on Metal
/// (GDN scan kernel, paged attention, recurrent state per sequence), with
/// the server's hybrid overrides (prefix cache off, no speculation):
/// - AllF32: three concurrent requests under a 24-token budget (chunked,
///   mixed prefill + decode batches) on Metal give the CPU's solo tokens;
/// - QuantMix: concurrent on Metal == each request alone on Metal, and a
///   recompute preemption on Metal changes nothing.
/// 23-12: image requests on Metal (vision tower encode on the GPU, the
/// embedding merge, 3-D M-RoPE in attention and the QSA indexer, decode past
/// the bound through `decode_on_device`): the fixture image prompt gives
/// llama-mtmd-cli's greedy tokens on the dense, `theta10` and `qsa_theta10`
/// fixtures, one-shot and with the image span split across chunks next to a
/// text request.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_qwen4_mm_fixture_engine() {
    use crate::serving::engine_loop::qwen4_tests::{cfg, drive_mm, engine_vision_on, greedy, mm_one, ok_ids, prompt};
    use crate::serving::models::qwen4_mm_tests::{
        golden_mm_prompt, qsa_theta10, theta10, LLAMACPP_MM_GREEDY, LLAMACPP_QSA_THETA10_GREEDY, LLAMACPP_THETA10_GREEDY,
    };
    use crate::serving::testing::tiny_qwen4_gguf::TinyQwen4Params;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let (ids, im) = golden_mm_prompt();
    let params = greedy(8);
    for (name, p, want) in [
        ("dense", TinyQwen4Params::dense_f32(), LLAMACPP_MM_GREEDY),
        ("theta10", theta10(), LLAMACPP_THETA10_GREEDY),
        ("qsa_theta10", qsa_theta10(), LLAMACPP_QSA_THETA10_GREEDY),
    ] {
        // The masked QSA decode kernel is instantiated for head 16 / 256
        // only (23-10b; the fixture's head is 64), so the QSA fixture decodes
        // past its bound on the host-gather path here.
        crate::serving::models::qwen4_qsa::trace::force_host(name == "qsa_theta10");
        let mut fx = engine_vision_on(&metal, &p, 4, cfg(64, 256, 4), true);
        let one = ok_ids(&drive_mm(&mut fx, &[(ids.clone(), mm_one(&im))], &params));
        let mut fx = engine_vision_on(&metal, &p, 4, cfg(64, 24, 4), true);
        let both = ok_ids(&drive_mm(&mut fx, &[(prompt(30, 11, 5), None), (ids.clone(), mm_one(&im))], &params));
        eprintln!("metal_qwen4_mm_fixture_engine {name}: one-shot {:?}, chunked {:?}, llama.cpp {want:?}", one[0], both[1]);
        assert_eq!(one[0], want, "{name}: Metal one-shot vs llama-mtmd-cli");
        assert_eq!(both[1], want, "{name}: Metal chunked vs llama-mtmd-cli");
    }
    crate::serving::models::qwen4_qsa::trace::force_host(false);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_qwen4_fixture_engine() {
    use crate::serving::engine_loop::qwen4_tests::{cfg, drive, engine_on, greedy, prompt, solo_on, BLOCK};
    use crate::serving::testing::tiny_qwen4_gguf::TinyQwen4Params;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let prompts = vec![prompt(9, 7, 3), prompt(30, 11, 5), prompt(45, 13, 9)];
    let params = greedy(12);

    // AllF32: Metal concurrent == CPU sequential.
    let p = TinyQwen4Params::dense_f32();
    let mut fx = engine_on(&metal, &p, 4, cfg(64, 24, 4));
    let metal_conc = drive(&mut fx, &prompts, &params);
    let (mixed, widest) = fx.batch_shape();
    assert!(mixed && widest >= 3, "fixture: batches not mixed ({mixed}, widest {widest})");
    let cpu = solo_on(&Device::Cpu, &p, &prompts, &params);
    eprintln!("metal_qwen4_fixture_engine AllF32: Metal concurrent {metal_conc:?}, CPU solo {cpu:?}");
    assert_eq!(metal_conc, cpu, "AllF32: Metal concurrent != CPU sequential");

    // QuantMix: Metal concurrent == Metal sequential.
    let q = TinyQwen4Params::dense_quant();
    let mut fx = engine_on(&metal, &q, 4, cfg(64, 24, 4));
    let conc = drive(&mut fx, &prompts, &params);
    let seq = solo_on(&metal, &q, &prompts, &params);
    eprintln!("metal_qwen4_fixture_engine QuantMix: concurrent {conc:?}, sequential {seq:?}");
    assert_eq!(conc, seq, "QuantMix: Metal concurrent != sequential");

    // QuantMix with a pool that forces recompute preemption.
    let long = greedy(MAX_TOKENS);
    let pre: Vec<Vec<u32>> = vec![prompt(24, 7, 3), prompt(28, 11, 5), prompt(32, 13, 9), prompt(26, 17, 1), prompt(30, 19, 4)];
    let max_one = pre.iter().map(|x| (x.len() + MAX_TOKENS).div_ceil(BLOCK)).max().unwrap();
    let mut fx = engine_on(&metal, &q, 8, cfg(max_one + 3, 256, 8));
    let preempted = drive(&mut fx, &pre, &long);
    let n = fx.handle.preemptions_total();
    assert!(n > 0, "a {}-block pool must preempt", max_one + 3);
    let unpre = solo_on(&metal, &q, &pre, &long);
    eprintln!("metal_qwen4_fixture_engine QuantMix preemption: {n} preemptions");
    assert_eq!(preempted, unpre, "QuantMix: preempted run != unpreempted on Metal");
}

/// 23-08 regression: a quantized (GGUF) linear on Metal applied to a
/// `narrow`ed row block with a non-zero start offset (one sequence of a
/// batch) must use those rows. candle cc239bac's Metal mm path drops the
/// offset; `MaybeQuantizedLinear` hands it a fresh tensor. Compared with
/// the CPU on the same weights, for 1-row (mv) and multi-row (mm) blocks.
#[cfg(feature = "metal")]
#[test]
#[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]
fn metal_quantized_linear_narrowed_rows() {
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::{Module, Tensor};
    use crate::serving::quantization::MaybeQuantizedLinear;
    let _g = super::gpu_test_lock();
    let Some(metal) = super::metal_test_device() else { return };
    let (n, k, rows) = (64usize, 256usize, 9usize);
    let w: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let x: Vec<f32> = (0..rows * k).map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0).collect();
    let lin = |dev: &Device| {
        let wt = Tensor::from_vec(w.clone(), (n, k), dev).unwrap();
        let q = QTensor::quantize(&wt, GgmlDType::Q8_0).unwrap();
        MaybeQuantizedLinear::QMatMul(QMatMul::from_qtensor(q).unwrap())
    };
    let (lm, lc) = (lin(&metal), lin(&Device::Cpu));
    let xm = Tensor::from_vec(x.clone(), (rows, k), &metal).unwrap();
    let xc = Tensor::from_vec(x.clone(), (rows, k), &Device::Cpu).unwrap();
    for (start, len) in [(0usize, 4usize), (4, 5), (3, 1), (8, 1), (2, 6)] {
        let gm: Vec<Vec<f32>> = lm.forward(&xm.narrow(0, start, len).unwrap()).unwrap().to_vec2().unwrap();
        let gc: Vec<Vec<f32>> = lc.forward(&xc.narrow(0, start, len).unwrap()).unwrap().to_vec2().unwrap();
        let d = gm.iter().flatten().zip(gc.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = gc.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!("metal_quantized_linear_narrowed_rows {start}..{}: max|diff| {d:e} (max|y| {scale})", start + len);
        // CPU Q8_0 quantizes the activations too; a wrong row block is off by O(max|y|).
        assert!(d < 0.02 * scale, "rows {start}..{}: Metal vs CPU max|diff| {d} (max|y| {scale})", start + len);
    }
}
