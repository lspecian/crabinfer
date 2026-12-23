//! Qwen4Model tests on the tiny `qwen4exp` fixture (CPU, AllF32 unless
//! stated), driven through the paged KV path with a hand-built
//! `ForwardContext` (`qwen4_fixture_*` / `qwen4_state_*`).

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};

use super::moe::{ExecutorChoice, ExecutorKind};
use super::qwen4::{read_qwen4_gguf, Qwen4Model};
use super::qwen4_state::StateLayout;
use super::{ForwardContext, ModelRunner};
use crate::serving::engine_loop::allocate_kv_caches;
use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::sequence::SeqId;
use crate::serving::testing::tiny_qwen4_gguf::{load_qwen4_fixture_golden, write_tiny_qwen4_gguf, TinyQwen4Params};

const CPU: Device = Device::Cpu;
/// Blocks per sequence row of the block table (128 tokens).
const MAX_BLOCKS: usize = 128 / BLOCK_SIZE;
/// Block-table rows (distinct sequences alive at once in a harness).
const ROWS: usize = 6;

/// The dense golden's prompt "The cat sat on a mat.<|endoftext|>Hi".
fn dense_prompt() -> Vec<u32> {
    load_qwen4_fixture_golden("fixture_dense.json").unwrap().prompt_ids
}

struct Harness {
    _dir: tempfile::TempDir,
    model: Qwen4Model,
    kv: Vec<(Tensor, Tensor)>,
    backend: Box<dyn KernelBackend>,
}

/// One sequence's chunk in a step.
#[derive(Clone)]
struct Chunk {
    seq: SeqId,
    /// Block-table row (its blocks are `row * MAX_BLOCKS ..`).
    row: usize,
    start: usize,
    ids: Vec<u32>,
}

fn load(p: &TinyQwen4Params, slots: usize) -> (tempfile::TempDir, Qwen4Model) {
    let d = tempfile::tempdir().unwrap();
    let s = write_tiny_qwen4_gguf(d.path(), p).unwrap();
    let mut f = std::fs::File::open(&s.gguf_path).unwrap();
    let ct = read_qwen4_gguf(&mut f).unwrap();
    let m = Qwen4Model::from_gguf_with(ct, &mut f, &CPU, QuantizationMethod::None, ExecutorChoice::Force(ExecutorKind::Grouped), slots)
        .unwrap();
    (d, m)
}

impl Harness {
    fn new(p: &TinyQwen4Params) -> Self {
        Self::with_slots(p, 8)
    }

    fn with_slots(p: &TinyQwen4Params, slots: usize) -> Self {
        let (dir, model) = load(p, slots);
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(model.num_kv_layers(), ROWS * MAX_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, &CPU)
            .unwrap();
        Self { _dir: dir, model, kv, backend: detect_backend(Some(&CPU)) }
    }

    /// One forward over `chunks` (all rows' logits, `[T, V]`).
    fn try_step(&self, chunks: &[Chunk]) -> candle_core::Result<Vec<Vec<f32>>> {
        let mut pos = Vec::new();
        let mut slots = Vec::new();
        let mut ids = Vec::new();
        let mut qsl = vec![0usize];
        let mut seq_lens = Vec::new();
        let mut table = Vec::new();
        let mut seq_ids = Vec::new();
        for c in chunks {
            for (j, &t) in c.ids.iter().enumerate() {
                let p = c.start + j;
                pos.push(p as i64);
                slots.push((c.row * MAX_BLOCKS * BLOCK_SIZE + p) as i32);
                ids.push(t);
            }
            qsl.push(ids.len());
            seq_lens.push(c.start + c.ids.len());
            table.extend((0..MAX_BLOCKS).map(|b| (c.row * MAX_BLOCKS + b) as i32));
            seq_ids.push(c.seq);
        }
        let positions = Tensor::new(pos.as_slice(), &CPU)?;
        let slot_mapping = Tensor::new(slots.as_slice(), &CPU)?;
        let ctx_lens: Vec<i32> = seq_lens.iter().map(|&l| l as i32).collect();
        let context_lens = Tensor::new(ctx_lens.as_slice(), &CPU)?;
        let block_table = Tensor::new(table.as_slice(), &CPU)?.reshape((chunks.len(), MAX_BLOCKS))?;
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: &self.kv,
            max_context_len: *seq_lens.iter().max().unwrap(),
            is_all_decode: chunks.iter().all(|c| c.ids.len() == 1),
            backend: self.backend.as_ref(),
            kv_quant: None,
            seq_ids: Some(&seq_ids),
            token_ids: Some(&ids),
        };
        let input = Tensor::new(ids.as_slice(), &CPU)?;
        self.model.forward(&input, &ctx)?.to_dtype(DType::F32)?.to_vec2()
    }

    fn step(&self, chunks: &[Chunk]) -> Vec<Vec<f32>> {
        self.try_step(chunks).unwrap()
    }

    /// Prefill `prompt` in `chunk_sizes` pieces (the rest in the last), then
    /// `decode` greedy steps. Returns (last-row logits of every forward, the
    /// greedy tokens).
    fn generate(&self, seq: SeqId, row: usize, prompt: &[u32], chunk_sizes: &[usize], decode: usize) -> (Vec<Vec<f32>>, Vec<u32>) {
        let mut lasts = Vec::new();
        let mut start = 0;
        let mut sizes = chunk_sizes.to_vec();
        sizes.push(prompt.len());
        for n in sizes {
            if start >= prompt.len() {
                break;
            }
            let n = n.min(prompt.len() - start);
            let r = self.step(&[Chunk { seq, row, start, ids: prompt[start..start + n].to_vec() }]);
            lasts.push(r.last().unwrap().clone());
            start += n;
        }
        let mut toks = vec![argmax(lasts.last().unwrap())];
        for s in 0..decode {
            let r = self.step(&[Chunk { seq, row, start: prompt.len() + s, ids: vec![*toks.last().unwrap()] }]);
            toks.push(argmax(&r[0]));
            lasts.push(r[0].clone());
        }
        (lasts, toks)
    }
}

fn argmax(r: &[f32]) -> u32 {
    r.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0 as u32
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

/// Chunked prefill (3 / 5 / rest) == one-shot prefill, row for row, and
/// the decode steps after it agree too.
#[test]
fn qwen4_fixture_chunked_equals_oneshot() {
    let h = Harness::new(&TinyQwen4Params::dense_f32());
    let prompt = dense_prompt();
    let one = h.step(&[Chunk { seq: 1, row: 0, start: 0, ids: prompt.clone() }]);
    let mut got = Vec::new();
    let mut start = 0;
    for n in [3usize, 5, prompt.len() - 8] {
        got.extend(h.step(&[Chunk { seq: 2, row: 1, start, ids: prompt[start..start + n].to_vec() }]));
        start += n;
    }
    assert_eq!(got.len(), one.len());
    let worst = one.iter().zip(&got).map(|(a, b)| max_diff(a, b)).fold(0f32, f32::max);
    assert!(worst < 1e-5, "chunked vs one-shot logits differ by {worst}");
    // and a few decode steps on top of each
    let (a, ta) = h.generate(3, 2, &prompt, &[], 4);
    let (b, tb) = h.generate(4, 3, &prompt, &[3, 5], 4);
    assert_eq!(ta, tb);
    assert!(max_diff(a.last().unwrap(), b.last().unwrap()) < 1e-5);
    eprintln!("qwen4_fixture_chunked_equals_oneshot: max |d| {worst:e}, tokens {ta:?}");
}

/// Two different prompts prefilled in one batch and then decoded together
/// give the same tokens (and logits) as each run alone.
#[test]
fn qwen4_fixture_two_sequences_batched() {
    let h = Harness::new(&TinyQwen4Params::dense_f32());
    let a = dense_prompt();
    let b: Vec<u32> = "Once upon a time".bytes().map(u32::from).collect();
    let steps = 5;
    let (la, ta) = h.generate(10, 0, &a, &[], steps);
    let (lb, tb) = h.generate(11, 1, &b, &[], steps);

    let r = h.step(&[
        Chunk { seq: 20, row: 2, start: 0, ids: a.clone() },
        Chunk { seq: 21, row: 3, start: 0, ids: b.clone() },
    ]);
    let (mut xa, mut xb) = (vec![argmax(&r[a.len() - 1])], vec![argmax(&r[a.len() + b.len() - 1])]);
    assert!(max_diff(&r[a.len() - 1], &la[0]) < 1e-5);
    assert!(max_diff(&r[a.len() + b.len() - 1], &lb[0]) < 1e-5);
    for s in 0..steps {
        let r = h.step(&[
            Chunk { seq: 20, row: 2, start: a.len() + s, ids: vec![*xa.last().unwrap()] },
            Chunk { seq: 21, row: 3, start: b.len() + s, ids: vec![*xb.last().unwrap()] },
        ]);
        assert!(max_diff(&r[0], &la[s + 1]) < 1e-5, "step {s} seq a");
        assert!(max_diff(&r[1], &lb[s + 1]) < 1e-5, "step {s} seq b");
        xa.push(argmax(&r[0]));
        xb.push(argmax(&r[1]));
    }
    assert_eq!((xa, xb), (ta, tb));
    // a mixed batch: one sequence prefilling while the other decodes
    let (lc, _) = h.generate(30, 4, &b, &[], 0);
    let r = h.step(&[
        Chunk { seq: 31, row: 5, start: 0, ids: b[..7].to_vec() },
        Chunk { seq: 20, row: 2, start: a.len() + steps, ids: vec![0] },
    ]);
    let r2 = h.step(&[Chunk { seq: 31, row: 5, start: 7, ids: b[7..].to_vec() }]);
    assert!(max_diff(r2.last().unwrap(), &lc[0]) < 1e-5);
    assert_eq!(r.len(), 8);
}

/// Re-admitting a SeqId at position 0 (after release, or as a recompute
/// restart without one) gives identical output; an unknown id at position
/// > 0 and an out-of-sync chunk error; a full pool errors naming its capacity.
#[test]
fn qwen4_fixture_reset_and_release() {
    let h = Harness::with_slots(&TinyQwen4Params::dense_f32(), 2);
    let prompt = dense_prompt();
    let (l1, t1) = h.generate(5, 0, &prompt, &[10], 3);
    assert!(h.model.state_pool().contains(5));
    h.model.release_sequence(5);
    h.model.release_sequence(5); // idempotent
    assert!(!h.model.state_pool().contains(5));
    let (l2, t2) = h.generate(5, 0, &prompt, &[10], 3);
    assert_eq!(t1, t2);
    assert_eq!(l1, l2, "re-admission after release must be bit-identical");
    // recompute restart: position 0 again without a release resets the slot
    let (l3, t3) = h.generate(5, 0, &prompt, &[], 3);
    assert_eq!(t1, t3);
    assert!(max_diff(l1.last().unwrap(), l3.last().unwrap()) < 1e-5);

    let e = h.try_step(&[Chunk { seq: 99, row: 1, start: 3, ids: vec![1] }]).unwrap_err().to_string();
    assert!(e.contains("no recurrent state") && e.contains("position 3"), "{e}");
    let e = h.try_step(&[Chunk { seq: 5, row: 0, start: 2, ids: vec![1] }]).unwrap_err().to_string();
    assert!(e.contains("out of sync"), "{e}");

    h.step(&[Chunk { seq: 6, row: 1, start: 0, ids: prompt[..4].to_vec() }]);
    let e = h.try_step(&[Chunk { seq: 7, row: 2, start: 0, ids: prompt[..4].to_vec() }]).unwrap_err().to_string();
    assert!(e.contains("pool is full") && e.contains("2 slots"), "{e}");
    h.model.release_sequence(6);
    h.step(&[Chunk { seq: 7, row: 2, start: 0, ids: prompt[..4].to_vec() }]);
    assert_eq!(h.model.state_pool().len(), 2);
}

/// The qsa fixture (`indexer.top_k` 8: dense up to 11 tokens): within the
/// bound it runs the dense path; the 48-token golden prompt errors clearly
/// until 23-05 (never silently dense). 23-05 deletes this test.
#[test]
fn qwen4_fixture_qsa_bound_errors() {
    let h = Harness::new(&TinyQwen4Params::qsa());
    let g = load_qwen4_fixture_golden("fixture_qsa.json").unwrap();
    assert!(g.prompt_ids.len() > 11);
    h.step(&[Chunk { seq: 1, row: 0, start: 0, ids: g.prompt_ids[..11].to_vec() }]);
    let e = h.try_step(&[Chunk { seq: 1, row: 0, start: 11, ids: vec![g.prompt_ids[11]] }]).unwrap_err().to_string();
    assert!(e.contains("QSA selection path not implemented yet") && e.contains("context 12 > bound 11"), "{e}");
    let e = h.try_step(&[Chunk { seq: 2, row: 1, start: 0, ids: g.prompt_ids.clone() }]).unwrap_err().to_string();
    assert!(e.contains("QSA selection path not implemented yet"), "{e}");
}

/// `load_model_from_gguf` returns the qwen4exp runner with the hybrid
/// capability answers; forwards without engine ids are refused.
#[test]
fn qwen4_fixture_registry() {
    assert!(super::find_architecture("qwen4exp").is_some());
    assert!(super::supported_architectures().contains(&"qwen4exp"));
    let d = tempfile::tempdir().unwrap();
    let s = write_tiny_qwen4_gguf(d.path(), &TinyQwen4Params::dense_f32()).unwrap();
    let mut f = std::fs::File::open(&s.gguf_path).unwrap();
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let m = super::load_model_from_gguf(ct, &mut f, &CPU, QuantizationMethod::None).unwrap();
    assert!(m.is_hybrid_recurrent());
    assert!(!m.supports_quantized_kv());
    assert_eq!((m.num_layers(), m.num_kv_layers(), m.config().num_layers), (4, 1, 1));
    assert_eq!((m.num_heads(), m.num_kv_heads(), m.head_size()), (4, 2, 64));
    assert_eq!(m.config().vocab_size, 264);
    assert_eq!(m.moe_executor_kinds().len(), 4);
    m.release_sequence(12345); // unknown id: no-op
    let c = m.clone_model();
    assert!(c.is_hybrid_recurrent() && c.num_kv_layers() == 1);

    // no seq_ids -> clear error
    let kv = allocate_kv_caches(1, MAX_BLOCKS, 2, 64, BLOCK_SIZE, DType::F32, &CPU).unwrap();
    let backend = detect_backend(Some(&CPU));
    let z = Tensor::new(&[0i64], &CPU).unwrap();
    let zi = Tensor::new(&[0i32], &CPU).unwrap();
    let ctx_lens = Tensor::new(&[1i32], &CPU).unwrap();
    let bt = Tensor::arange(0i32, MAX_BLOCKS as i32, &CPU).unwrap().reshape((1, MAX_BLOCKS)).unwrap();
    let ctx = ForwardContext {
        positions: &z,
        block_table: &bt,
        slot_mapping: &zi,
        context_lens: &ctx_lens,
        query_start_loc: &[0, 1],
        seq_lens: &[1],
        kv_caches: &kv,
        max_context_len: 1,
        is_all_decode: false,
        backend: backend.as_ref(),
        kv_quant: None,
        seq_ids: None,
        token_ids: None,
    };
    let e = m.forward(&Tensor::new(&[1u32], &CPU).unwrap(), &ctx).unwrap_err().to_string();
    assert!(e.contains("qwen4exp needs engine sequence ids"), "{e}");
}

/// `bytes_per_slot`: the formula on the fixture config and on the real
/// Qwen4-35B-A3B values (pure arithmetic).
#[test]
fn qwen4_state_bytes_per_slot() {
    let (_d, m) = load(&TinyQwen4Params::dense_f32(), 4);
    // fixture: 3 GDN x ((3 x 512) + 8 x 32 x 32) x 4 = 116,736; PLE 9 x 1024 x 4 + 2 x 4 = 36,872;
    // indexer at 4096: 1 x (1024 x 32 x 4 + 3 x 32 x 4) = 131,456
    assert_eq!(m.state_pool().bytes_per_slot(4096), 116_736 + 36_872 + 131_456);
    assert_eq!(m.state_pool().bytes_per_slot(4093), 116_736 + 36_872 + 1024 * 128 + 384, "ceil(4093 / 4) blocks");

    use super::qwen4::Qwen4LayerKind::{Attention, GatedDeltaNet};
    let real = StateLayout {
        kinds: (0..40).map(|i| if i % 4 == 3 { Attention } else { GatedDeltaNet }).collect(),
        gdn_conv_rows: 3,
        gdn_conv_dim: 8192,
        gdn_v_heads: 32,
        gdn_head_dim: 128,
        ple_hist_rows: 9,
        ple_conv_dim: 8192,
        ple_token_hist: 2,
        attn_layers: 10,
        idx_head_dim: 128,
        compress_ratio: 4,
    };
    let fixed = 30 * (3 * 8192 + 32 * 128 * 128) * 4 + 9 * 8192 * 4 + 8;
    assert_eq!(fixed, 66_158_600);
    assert_eq!(real.bytes_per_slot(0), fixed + 10 * 3 * 512);
    assert_eq!(real.bytes_per_slot(32_768), 108_117_000);
    assert_eq!(real.bytes_per_slot(32_768) - fixed, 41_958_400);
}
