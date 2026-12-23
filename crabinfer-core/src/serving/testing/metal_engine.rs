//! Engine-level Metal tests (20-03; 20-04 adds the parity suites).
//!
//! Recompute preemption: with a KV pool too small for every sequence at
//! once, the scheduler preempts by freeing a sequence's blocks and
//! re-prefills it on readmission (there is no host KV tier on Metal). Greedy
//! F32 output must equal a run with a large pool, and the engine's
//! `preemptions_total` counter must show the preemptions happened.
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
}

/// Greedy run of `prompts` through the serving engine (`EngineHandle`, eager,
/// no prefix cache, no host tier) with a pool of `num_blocks`.
fn run_engine(dev: &Device, spec: &TinyLlamaSpec, dtype: ServingDType, num_blocks: usize, prompts: &[Vec<u32>]) -> Run {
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
            max_num_seqs: 8,
            max_num_batched_tokens: 256,
            block_size: BLOCK_SIZE,
            num_kv_cache_blocks: Some(num_blocks),
            enable_prefix_cache: false,
            enforce_eager: true,
            serving_dtype: dtype,
            ..ServingEngineConfig::default()
        },
    )
    .unwrap();
    let params = SamplingParams { temperature: 0.0, max_tokens: MAX_TOKENS, ..Default::default() };
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let outs = rt.block_on(async {
        let mut rxs = Vec::new();
        for p in prompts {
            rxs.push(handle.submit(p.clone(), params.clone()).unwrap());
        }
        // Drain every stream concurrently: the per-request token channel holds
        // 32 tokens, so reading them one after another would let a later
        // stream fill up while an earlier one is still decoding.
        let tasks: Vec<_> = rxs
            .into_iter()
            .map(|mut rx| {
                tokio::spawn(async move {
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
                })
            })
            .collect();
        let mut outs = Vec::new();
        for t in tasks {
            let (v, finish) = t.await.unwrap();
            assert_ne!(finish, Some(FinishReason::Error), "engine forward failed");
            assert!(
                matches!(finish, Some(FinishReason::MaxTokens | FinishReason::EndOfSequence)),
                "stream ended with {finish:?} after {} tokens (pool {num_blocks})",
                v.len()
            );
            outs.push(v);
        }
        outs
    });
    let run = Run {
        outs,
        preemptions: handle.preemptions_total(),
        host_kv_enabled: handle.host_kv_stats().is_some(),
    };
    handle.shutdown();
    run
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
