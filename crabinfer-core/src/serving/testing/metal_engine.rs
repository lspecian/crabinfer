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
        let drain = |mut rx: tokio::sync::mpsc::Receiver<crate::serving::engine_loop::GeneratedToken>| async move {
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
