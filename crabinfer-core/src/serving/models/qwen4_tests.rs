//! Qwen4Model tests on the tiny `qwen4exp` fixture (CPU, AllF32 unless
//! stated), driven through the paged KV path with a hand-built
//! `ForwardContext` (`qwen4_fixture_*` / `qwen4_state_*`).

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};

use super::moe::{ExecutorChoice, ExecutorKind};
use super::qwen4::{read_qwen4_gguf, Qwen4Model};
use super::qwen4_layers::NodeStat;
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
        self.try_step_rows(chunks, None)
    }

    /// One forward; `rows` = only those rows' logits (`forward_rows`, which
    /// also crops the last layer like llama.cpp's output-row selection).
    fn try_step_rows(&self, chunks: &[Chunk], rows: Option<&[usize]>) -> candle_core::Result<Vec<Vec<f32>>> {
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
        let out = match rows {
            Some(r) => self.model.forward_rows(&input, &ctx, r)?,
            None => self.model.forward(&input, &ctx)?,
        };
        out.to_dtype(DType::F32)?.to_vec2()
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

/// Non-1 dims of a ggml shape (llama.cpp sometimes keeps a unit dim we
/// fold, e.g. `ple_gate` is `[1, heads, T]` there and `[heads, T]` here;
/// the value order is the same).
fn squeeze(s: &[usize]) -> Vec<usize> {
    s.iter().copied().filter(|&d| d != 1).collect()
}

/// Relative sum tolerance (plan: 1e-4).
const SUM_REL: f64 = 1e-4;
/// Edge-value tolerance (plan: abs 1e-4; the golden prints 4 decimals).
const EDGE_ABS: f64 = 1e-4;

/// Tolerances of [`compare_node_tol`].
#[derive(Clone, Copy)]
struct NodeTol {
    sum_rel: f64,
    /// Sum floor per sqrt(numel) (random-walk drift of the elements).
    sum_walk: f64,
    edge: f64,
    /// Edge tolerance relative to |golden| (whichever of the two is larger).
    edge_rel: f64,
}

/// The dense golden's tolerances (plan 23-04).
const TOL_DENSE: NodeTol = NodeTol { sum_rel: SUM_REL, sum_walk: SUM_REL * 0.01, edge: EDGE_ABS, edge_rel: 0.0 };

/// One node's agreement: `Err(reason)` on a mismatch, else (sum |d|, sum
/// tolerance, worst edge |d|).
fn compare_node(node: &serde_json::Value, st: &NodeStat) -> Result<(f64, f64, f64), String> {
    compare_node_tol(node, st, TOL_DENSE)
}

fn compare_node_tol(node: &serde_json::Value, st: &NodeStat, tl: NodeTol) -> Result<(f64, f64, f64), String> {
    let gshape: Vec<usize> = node["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    if squeeze(&gshape) != squeeze(&st.shape) {
        return Err(format!("shape {:?} vs golden {gshape:?}", st.shape));
    }
    let numel: usize = gshape.iter().product();
    // Sum: rel 1e-4 of the larger of |sum| and an abs floor that scales
    // with sqrt(numel) (sums of many O(1) values with cancellation; the
    // golden is accumulated in f32 by ggml, ours in f64).
    let gsum = node["sum"].as_f64().unwrap();
    let tol = (tl.sum_rel * gsum.abs()).max(tl.sum_walk * (numel as f64).sqrt());
    let dsum = (st.sum - gsum).abs();
    if dsum > tol {
        return Err(format!("sum {} vs golden {gsum} (|d| {dsum:e} > {tol:e})", st.sum));
    }
    let ne0 = gshape[0];
    let (ne1, ne2) = (gshape[1], gshape[2]);
    let mut worst = 0f64;
    let rows = node["rows"].as_array().unwrap();
    let idx = node["row_index"].as_array().unwrap();
    assert_eq!(rows.len(), idx.len());
    for (row, ix) in rows.iter().zip(idx) {
        let ix: Vec<usize> = ix.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let off = ((ix[0] * ne2 + ix[1]) * ne1 + ix[2]) * ne0;
        let ours = &st.values[off..off + ne0];
        let parts = row.as_array().unwrap();
        let head: Vec<f64> = parts[0].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let tail: Vec<f64> = parts[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let pairs = head.iter().enumerate().map(|(k, &g)| (k, g)).chain(tail.iter().enumerate().map(|(k, &g)| (ne0 - tail.len() + k, g)));
        for (k, g) in pairs {
            let d = (ours[k] as f64 - g).abs();
            worst = worst.max(d);
            if d > tl.edge.max(tl.edge_rel * g.abs()) {
                return Err(format!("value [{ix:?}][{k}] {} vs golden {g} (|d| {d:e})", ours[k]));
            }
        }
    }
    Ok((dsum, tol, worst))
}

/// Prefill the dense golden prompt with capture on; every node we record
/// that llama.cpp also printed (same name and occurrence) agrees in shape,
/// sum and edge values. The last row only produces logits (llama.cpp crops
/// the last layer to the output row), so the prefill uses `forward_rows`.
#[test]
fn qwen4_fixture_nodes_match_llamacpp() {
    let g = load_qwen4_fixture_golden("fixture_dense.json").unwrap();
    assert!(g.llama_refused.is_none(), "golden was refused by llama.cpp: {:?}", g.llama_refused);
    let h = Harness::new(&TinyQwen4Params::dense_f32());
    h.model.set_capture(Some(Vec::new()));
    let n = g.prompt_ids.len();
    let logits = h.try_step_rows(&[Chunk { seq: 1, row: 0, start: 0, ids: g.prompt_ids.clone() }], Some(&[n - 1])).unwrap();
    let stats = h.model.take_capture();
    h.model.set_capture(None);
    assert_eq!(logits.len(), 1);
    assert_eq!(argmax(&logits[0]), g.greedy_ids[0]);

    let ours: std::collections::HashMap<(String, usize), &NodeStat> =
        stats.iter().map(|s| ((s.name.clone(), s.occurrence), s)).collect();
    let mut compared = std::collections::HashSet::new();
    let mut failures = Vec::new();
    for (gi, node) in g.nodes.iter().enumerate() {
        let name = node["name"].as_str().unwrap().to_string();
        let occ = node["occurrence"].as_u64().unwrap() as usize;
        let Some(st) = ours.get(&(name.clone(), occ)) else { continue };
        compared.insert((name.clone(), occ));
        match compare_node(node, st) {
            Ok((dsum, tol, edge)) => eprintln!("  ok   #{gi:3} {name}[{occ}] sum |d| {dsum:.2e} (tol {tol:.1e}) edge |d| {edge:.2e}"),
            Err(e) => {
                eprintln!("  FAIL #{gi:3} {name}[{occ}]: {e}");
                failures.push(format!("#{gi} {name}[{occ}]: {e}"));
            }
        }
    }
    let uncompared: Vec<String> =
        stats.iter().filter(|s| !compared.contains(&(s.name.clone(), s.occurrence))).map(|s| format!("{}[{}]", s.name, s.occurrence)).collect();
    assert!(uncompared.is_empty(), "captured nodes with no llama.cpp counterpart: {uncompared:?}");
    let mut required: Vec<(String, usize)> = vec![("ple_embd".into(), 0), ("result_norm".into(), 0), ("result_output".into(), 0)];
    for il in 0..4 {
        required.extend([(format!("hc_mixed-{il}"), 0), (format!("hc_mixed-{il}"), 1), (format!("attn_output-{il}"), 0), (format!("l_last-{il}"), 0)]);
        if il < 3 {
            required.push((format!("linear_attn_out-{il}"), 0));
        }
    }
    let missing: Vec<_> = required.iter().filter(|k| !compared.contains(*k)).collect();
    assert!(missing.is_empty(), "required nodes not compared: {missing:?}");
    assert!(failures.is_empty(), "{} of {} nodes diverge; first in graph order: {}", failures.len(), compared.len(), failures[0]);
    eprintln!("qwen4_fixture_nodes_match_llamacpp: {} nodes agree", compared.len());
}

/// Prefill, then decode one token at a time through the paged cache (the
/// recurrent state carried in the pool): the greedy ids equal llama.cpp's.
#[test]
fn qwen4_fixture_greedy_matches_llamacpp() {
    let g = load_qwen4_fixture_golden("fixture_dense.json").unwrap();
    assert!(g.llama_refused.is_none());
    let want = &g.greedy_ids[..g.greedy_ids.len().min(16)];
    assert!(!want.is_empty());
    let h = Harness::new(&TinyQwen4Params::dense_f32());
    let (_, toks) = h.generate(1, 0, &g.prompt_ids, &[], want.len() - 1);
    assert_eq!(toks, want, "greedy ids vs llama.cpp");
    // chunked prefill gives the same continuation
    let (_, toks2) = h.generate(2, 1, &g.prompt_ids, &[7, 9], want.len() - 1);
    assert_eq!(toks2, want, "greedy ids after chunked prefill");
    eprintln!("qwen4_fixture_greedy_matches_llamacpp: {} ids agree", want.len());
}

/// Edge values of a golden node `[ne0, ne1, ..]` as `(ne1 index, ne0 index,
/// value)` (`-inf` printed as the string "-inf").
fn golden_edges(node: &serde_json::Value) -> Vec<(usize, usize, f64)> {
    let ne0 = node["shape"][0].as_u64().unwrap() as usize;
    let num = |v: &serde_json::Value| v.as_f64().unwrap_or_else(|| if v.as_str() == Some("-inf") { f64::NEG_INFINITY } else { panic!("{v}") });
    let mut out = Vec::new();
    for (row, ix) in node["rows"].as_array().unwrap().iter().zip(node["row_index"].as_array().unwrap()) {
        let i1 = ix[2].as_u64().unwrap() as usize;
        let parts = row.as_array().unwrap();
        let head = parts[0].as_array().unwrap();
        let tail = parts[1].as_array().unwrap();
        out.extend(head.iter().enumerate().map(|(k, v)| (i1, k, num(v))));
        out.extend(tail.iter().enumerate().map(|(k, v)| (i1, ne0 - tail.len() + k, num(v))));
    }
    out
}

fn golden_node<'a>(g: &'a [serde_json::Value], name: &str) -> &'a serde_json::Value {
    g.iter().find(|n| n["name"] == name && n["occurrence"] == 0).unwrap_or_else(|| panic!("golden has no {name}"))
}

/// Tolerances on the 48-token qsa golden. llama.cpp's own layers 0-2 (GDN,
/// untouched by QSA) differ from ours by up to 3.2e-4 abs (up to 2.6e-4
/// relative on the large `gate-N` values) on this prompt (e.g.
/// `gate-0` row 0: -1.7570 vs -1.75726, a function of the matched
/// `hc_mixed-0` row and F32 weights only), while the same weights agree to
/// 5e-5 on the 24-token dense golden: ggml takes a different matmul path for
/// batches of >= 32 rows (about 5e-4 abs on a dot product, which
/// `gate = softplus(alpha) * ssm_a` scales by |ssm_a|: gate-1 [7] is -3.0347
/// vs -3.03391). So edges get 4e-4 abs or 4e-4 relative and sums a
/// 1e-4-per-element random-walk floor; the QSA-specific checks below are
/// exact (sets, masks) or discriminating (dense attention misses the golden
/// by far more).
/// Extra relative tolerance of the pooled keys and block scores: llama.cpp
/// pools F16-cached raw keys, we pool F32 ones (see the pooled-key check).
const POOL_REL: f64 = 1e-3;

const TOL_QSA: NodeTol = NodeTol { sum_rel: 5e-4, sum_walk: 1e-4, edge: 4e-4, edge_rel: 4e-4 };

/// The qsa fixture (`indexer.top_k` 8, compress 4: dense only up to 11
/// tokens) on its 48-token golden prompt, through the QSA selection path:
/// - every captured node llama.cpp printed agrees ([`TOL_QSA`]:
///   attn_output-3, l_last-3, result_output, ...), and the dense attention
///   output of the same weights does NOT (the selection is what matches);
/// - from the selection trace: `indexer_q-3` (full node), the pooled keys
///   (`indexer_k-3` / `indexer_pool_k_new-3` printed rows of the real blocks;
///   llama.cpp pads the pool), `indexer_score-3` printed values (incl. -inf),
///   `indexer_top_k-3` as sets of the live (visible) blocks, and the
///   `kq_mask_qsa-3` printed cells;
/// - 16 greedy ids equal llama.cpp's, after one-shot and after a chunked
///   prefill that starts dense (11 tokens) and crosses the bound.
#[test]
fn qwen4_fixture_qsa_matches_llamacpp() {
    use super::qwen4_qsa::trace;
    let g = load_qwen4_fixture_golden("fixture_qsa.json").unwrap();
    assert!(g.llama_refused.is_none(), "golden was refused by llama.cpp: {:?}", g.llama_refused);
    let h = Harness::new(&TinyQwen4Params::qsa());
    let n = g.prompt_ids.len();
    assert!(n > 11);
    h.model.set_capture(Some(Vec::new()));
    trace::start();
    let logits = h.try_step_rows(&[Chunk { seq: 1, row: 0, start: 0, ids: g.prompt_ids.clone() }], Some(&[n - 1])).unwrap();
    let traces = trace::take();
    let stats = h.model.take_capture();
    h.model.set_capture(None);
    assert_eq!(argmax(&logits[0]), g.greedy_ids[0]);

    // 1. ordinary captured nodes
    let ours: std::collections::HashMap<(String, usize), &NodeStat> =
        stats.iter().map(|s| ((s.name.clone(), s.occurrence), s)).collect();
    let mut compared = std::collections::HashSet::new();
    let mut failures = Vec::new();
    for (gi, node) in g.nodes.iter().enumerate() {
        let name = node["name"].as_str().unwrap().to_string();
        let occ = node["occurrence"].as_u64().unwrap() as usize;
        let Some(st) = ours.get(&(name.clone(), occ)) else { continue };
        compared.insert((name.clone(), occ));
        if let Err(e) = compare_node_tol(node, st, TOL_QSA) {
            eprintln!("  FAIL #{gi:3} {name}[{occ}]: {e}");
            failures.push(format!("#{gi} {name}[{occ}]: {e}"));
        }
    }
    for k in ["indexer_k_raw-3", "attn_output-3", "l_last-3", "result_norm", "result_output"] {
        assert!(compared.contains(&(k.to_string(), 0)), "{k} not compared");
    }
    assert!(failures.is_empty(), "{} of {} nodes diverge; first: {}", failures.len(), compared.len(), failures[0]);

    // the same weights with dense attention (top_k 2048) miss attn_output-3
    let dense = Harness::new(&TinyQwen4Params::dense_f32());
    dense.model.set_capture(Some(vec!["attn_output-3".into()]));
    dense.try_step_rows(&[Chunk { seq: 1, row: 0, start: 0, ids: g.prompt_ids.clone() }], Some(&[n - 1])).unwrap();
    let dstat = dense.model.take_capture().pop().unwrap();
    let attn_node = golden_node(&g.nodes, "attn_output-3");
    let dense_err = compare_node_tol(attn_node, &dstat, NodeTol { sum_rel: 0.0, sum_walk: f64::INFINITY, edge: 1e-2, edge_rel: 0.0 });
    assert!(dense_err.is_err(), "dense attention also matches attn_output-3 within 1e-2: the test does not exercise QSA");
    let (_, _, ours_edge) = compare_node_tol(attn_node, ours[&("attn_output-3".to_string(), 0)], TOL_QSA).unwrap();
    eprintln!("  attn_output-3: QSA worst edge |d| {ours_edge:.2e}; dense: {}", dense_err.unwrap_err());

    // 2. the selection trace (one attention layer, one sequence)
    assert_eq!(traces.len(), 1, "one QSA call (layer 3)");
    let tr = &traces[0];
    assert_eq!(tr.positions, (0..n).collect::<Vec<_>>());
    let (qd, qv) = tr.q_idx.clone().expect("indexer q traced");
    let mut cap = super::qwen4_layers::NodeCapture::new(None);
    cap.record("indexer_q-3", &Tensor::from_vec(qv, qd.as_slice(), &CPU).unwrap()).unwrap();
    compare_node_tol(golden_node(&g.nodes, "indexer_q-3"), &cap.stats[0], TOL_QSA).unwrap_or_else(|e| panic!("indexer_q-3: {e}"));

    let pooled = tr.pooled.as_ref().expect("pooled keys traced");
    let nb = pooled.len();
    assert_eq!(nb, n / 4);
    let mut checked = 0;
    for name in ["indexer_k-3", "indexer_pool_k_new-3"] {
        let node = golden_node(&g.nodes, name);
        // ne1 of indexer_k is 1 (shape [32, 1, 64]): its block index is ne2
        let block_dim = if node["shape"][1].as_u64() == Some(1) { 1 } else { 2 };
        for (row, ix) in node["rows"].as_array().unwrap().iter().zip(node["row_index"].as_array().unwrap()) {
            let b = ix[block_dim].as_u64().unwrap() as usize;
            if b >= nb {
                continue; // llama.cpp's padded pool rows
            }
            let parts = row.as_array().unwrap();
            let (head, tail) = (parts[0].as_array().unwrap(), parts[1].as_array().unwrap());
            let d = pooled[b].len();
            // llama.cpp keeps the indexer cache in F16: it pools the
            // F16-stored raw keys (the RMSNorm then scales their rounding up)
            // and indexer_k is read back from it (1.6729 = f16 1.67285).
            // Allow POOL_REL relative on top of TOL_QSA.
            let f16_half_ulp = POOL_REL;
            for (k, v) in head.iter().enumerate().chain(tail.iter().enumerate().map(|(k, v)| (d - tail.len() + k, v))) {
                let gv = v.as_f64().unwrap();
                let dv = (pooled[b][k] as f64 - gv).abs();
                assert!(dv <= TOL_QSA.edge.max(TOL_QSA.edge_rel * gv.abs()) + f16_half_ulp * gv.abs(), "{name} block {b} [{k}]: {} vs {v} (|d| {dv:e})", pooled[b][k]);
                checked += 1;
            }
        }
    }
    assert!(checked >= 36, "pooled key values compared: {checked}");

    let scores = tr.scores.as_ref().expect("scores traced");
    for (t, b, gv) in golden_edges(golden_node(&g.nodes, "indexer_score-3")) {
        if b >= nb {
            assert_eq!(gv, f64::NEG_INFINITY, "padded pool {b} of row {t} must be -inf");
            continue;
        }
        let ov = scores[t][b] as f64;
        if gv == f64::NEG_INFINITY {
            assert_eq!(ov, f64::NEG_INFINITY, "score[{t}][{b}] {ov} vs golden -inf");
        } else {
            assert!((ov - gv).abs() <= TOL_QSA.edge.max(POOL_REL * gv.abs()), "score[{t}][{b}] {ov} vs golden {gv}");
        }
    }

    let top = golden_node(&g.nodes, "indexer_top_k-3");
    let mut top_rows = 0;
    for (row, ix) in top["rows"].as_array().unwrap().iter().zip(top["row_index"].as_array().unwrap()) {
        let t = ix[2].as_u64().unwrap() as usize;
        let visible = (t + 1) / 4;
        let mut want: Vec<u32> =
            row[0].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as u32).filter(|&b| (b as usize) < visible).collect();
        want.sort_unstable();
        let mut got = tr.blocks[t].clone();
        got.sort_unstable();
        assert_eq!(got, want, "indexer_top_k row {t} (live picks)");
        top_rows += 1;
    }
    assert_eq!(top_rows, 6);

    for (t, cell, gv) in golden_edges(golden_node(&g.nodes, "kq_mask_qsa-3")) {
        let sel = tr.tokens[t].contains(&cell);
        assert_eq!(sel, gv == 0.0, "kq_mask_qsa row {t} cell {cell}: golden {gv}, ours selected={sel}");
    }

    // 3. greedy decode (crosses more blocks), one-shot and chunked
    let want = &g.greedy_ids[..g.greedy_ids.len().min(16)];
    let (_, toks) = h.generate(2, 1, &g.prompt_ids, &[], want.len() - 1);
    assert_eq!(toks, want, "greedy ids vs llama.cpp");
    let (_, toks2) = h.generate(3, 2, &g.prompt_ids, &[11, 9], want.len() - 1);
    assert_eq!(toks2, want, "greedy ids after a dense-then-sparse chunked prefill");
    eprintln!("qwen4_fixture_qsa_matches_llamacpp: {} nodes + selection trace agree, {} greedy ids", compared.len(), want.len());
}

/// Capture off: nothing is recorded and the logits are bit-identical to a
/// capture-on run (capture only reads tensors back, it never changes math).
#[test]
fn qwen4_fixture_capture_off_is_free() {
    let h = Harness::new(&TinyQwen4Params::dense_f32());
    let prompt = dense_prompt();
    let off = h.step(&[Chunk { seq: 1, row: 0, start: 0, ids: prompt.clone() }]);
    assert!(h.model.take_capture().is_empty());
    h.model.set_capture(Some(vec!["l_last".into(), "result_output".into()]));
    let on = h.step(&[Chunk { seq: 2, row: 1, start: 0, ids: prompt.clone() }]);
    let stats = h.model.take_capture();
    assert_eq!(stats.len(), 5, "4 l_last + result_output: {:?}", stats.iter().map(|s| &s.name).collect::<Vec<_>>());
    h.model.set_capture(None);
    assert_eq!(off, on, "capture must not change logits");
    let again = h.step(&[Chunk { seq: 3, row: 2, start: 0, ids: prompt }]);
    assert!(h.model.take_capture().is_empty());
    assert_eq!(off, again);
}
