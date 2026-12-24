//! 23-12: images in the Qwen4 language model (`qwen4_mm_*`, CPU): M-RoPE
//! positions, the interleaved section map, the embedding merge (also when a
//! chunk splits an image span), the PLE / pad checks and the refusals, on
//! the tiny qwen4exp fixture + the tiny mmproj of 23-11.

use std::sync::Arc;

use candle_core::{DType, Device, Tensor};

use super::attention::precompute_rope;
use super::moe::{ExecutorChoice, ExecutorKind};
use super::qwen4::{read_qwen4_gguf, MropeLayout, Qwen4Model};
use super::qwen4_qsa::{mrope_axes, rope_any, RopePositions};
use super::qwen4_vision::PATCH_DIM;
use super::{ForwardContext, ImageInput, ModelRunner, MultimodalInput};
use crate::serving::engine_loop::allocate_kv_caches;
use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::sequence::SeqId;
use crate::serving::testing::tiny_qwen4_gguf::{load_qwen4_fixture_golden, write_tiny_qwen4_gguf, TinyQwen4Params, IMAGE_PAD_ID};
use crate::serving::testing::tiny_qwen4_mmproj::{write_tiny_qwen4_mmproj, TinyQwen4MmprojParams};

const CPU: Device = Device::Cpu;
/// `<|vision_start|>` / `<|vision_end|>` of the fixture vocabulary (256 + 5, 256 + 6).
pub(crate) const VISION_START: u32 = 261;
pub(crate) const VISION_END: u32 = 262;
/// Blocks per block-table row (256 tokens).
const MAX_BLOCKS: usize = 256 / BLOCK_SIZE;
const ROWS: usize = 6;

/// Deterministic patches in [-1, 1] for a `[1, gh, gw]` grid.
pub(crate) fn patches(gh: usize, gw: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..gh * gw * PATCH_DIM)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// `text_a`, `<|vision_start|>`, the expanded pads of a `[1, gh, gw]` image,
/// `<|vision_end|>`, `text_b`; and the image (seeded patches).
pub(crate) fn image_prompt(text_a: &[u32], gh: usize, gw: usize, text_b: &[u32], seed: u64) -> (Vec<u32>, ImageInput) {
    let n = gh * gw / 4;
    let mut ids = text_a.to_vec();
    ids.push(VISION_START);
    let offset = ids.len();
    ids.extend(std::iter::repeat_n(IMAGE_PAD_ID, n));
    ids.push(VISION_END);
    ids.extend_from_slice(text_b);
    let im = ImageInput { patches: patches(gh, gw, seed), grid_thw: [1, gh, gw], token_offset: offset, n_tokens: n };
    (ids, im)
}

/// Byte-token text (ids 1..=250).
pub(crate) fn text(len: usize, mul: usize, add: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * mul + add) % 250 + 1) as u32).collect()
}

/// The tiny mmproj (projection 256 = the fixture hidden) in `dir`.
pub(crate) fn mmproj(dir: &std::path::Path) -> std::path::PathBuf {
    write_tiny_qwen4_mmproj(dir, &TinyQwen4MmprojParams::default()).unwrap()
}

struct Harness {
    _dir: tempfile::TempDir,
    model: Qwen4Model,
    kv: Vec<(Tensor, Tensor)>,
    backend: Box<dyn KernelBackend>,
}

#[derive(Clone)]
struct Chunk {
    seq: SeqId,
    row: usize,
    start: usize,
    ids: Vec<u32>,
}

impl Harness {
    fn new(p: &TinyQwen4Params, vision: bool) -> Self {
        let d = tempfile::tempdir().unwrap();
        let s = write_tiny_qwen4_gguf(d.path(), p).unwrap();
        let mut f = std::fs::File::open(&s.gguf_path).unwrap();
        let ct = read_qwen4_gguf(&mut f).unwrap();
        let mut model =
            Qwen4Model::from_gguf_with(ct, &mut f, &CPU, QuantizationMethod::None, ExecutorChoice::Force(ExecutorKind::Grouped), 8)
                .unwrap();
        if vision {
            model.load_vision_tower(&mmproj(d.path())).unwrap();
        }
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(model.num_kv_layers(), ROWS * MAX_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, &CPU)
            .unwrap();
        Self { _dir: d, model, kv, backend: detect_backend(Some(&CPU)) }
    }

    /// One forward over `chunks`: every row's logits.
    fn try_step(&self, chunks: &[Chunk]) -> candle_core::Result<Vec<Vec<f32>>> {
        let (mut pos, mut slots, mut ids, mut qsl, mut seq_lens, mut table, mut seq_ids) =
            (Vec::new(), Vec::new(), Vec::new(), vec![0usize], Vec::new(), Vec::new(), Vec::new());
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
        let lens: Vec<i32> = seq_lens.iter().map(|&l| l as i32).collect();
        let context_lens = Tensor::new(lens.as_slice(), &CPU)?;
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
    /// `decode` greedy steps. Returns (every prefill row's logits and each
    /// decode step's, the greedy tokens). `attach` runs before the first
    /// chunk (as the engine does at position 0).
    fn generate(&self, seq: SeqId, row: usize, prompt: &[u32], chunk_sizes: &[usize], decode: usize, attach: impl FnOnce(&Qwen4Model)) -> (Vec<Vec<f32>>, Vec<u32>) {
        attach(&self.model);
        let mut rows = Vec::new();
        let mut start = 0;
        let mut sizes = chunk_sizes.to_vec();
        sizes.push(prompt.len());
        for n in sizes {
            if start >= prompt.len() {
                break;
            }
            let n = n.min(prompt.len() - start);
            rows.extend(self.step(&[Chunk { seq, row, start, ids: prompt[start..start + n].to_vec() }]));
            start += n;
        }
        let mut toks = vec![argmax(rows.last().unwrap())];
        for s in 0..decode {
            let r = self.step(&[Chunk { seq, row, start: prompt.len() + s, ids: vec![*toks.last().unwrap()] }]);
            toks.push(argmax(&r[0]));
            rows.push(r[0].clone());
        }
        self.model.release_sequence(seq);
        (rows, toks)
    }
}

fn argmax(r: &[f32]) -> u32 {
    r.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0 as u32
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0f32, f32::max)
}

fn attach_img(seq: SeqId, im: &ImageInput) -> impl FnOnce(&Qwen4Model) + '_ {
    move |m| m.attach_multimodal(seq, Arc::new(MultimodalInput::new(vec![im.clone()]))).unwrap()
}

// ─── Positions ───────────────────────────────────────────────────────────

/// Prompt "a b c <vs> [image: merged grid 1x2x3 = 6 pads] <ve> d e", then
/// decode. Hand-derived from transformers `get_rope_index` /
/// `get_vision_position_ids` (llama.cpp `MTMD_POS_TYPE_MROPE` is the same):
/// - text 0..=3 (a b c <vs>): t = h = w = 0, 1, 2, 3; running position 4;
/// - image at running s = 4, llm grid (T, H, W) = (1, 2, 3), token k =
///   (s + k / 6, s + (k / 3) % 2, s + k % 3):
///   (4,4,4) (4,4,5) (4,4,6) (4,5,4) (4,5,5) (4,5,6); max = 6;
/// - next text continues at max + 1 = 7: <ve> = 7, d = 8, e = 9;
/// - decode token at index 13 -> 10 (`mrope_position_deltas` = max + 1 -
///   len = 10 - 13 = -3 = `tail_shift`).
#[test]
fn qwen4_mm_positions_match_reference() {
    let l = MropeLayout::new(&[(4, [1, 2, 3])]);
    #[rustfmt::skip]
    let want: [[usize; 3]; 15] = [
        [0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3],
        [4, 4, 4], [4, 4, 5], [4, 4, 6], [4, 5, 4], [4, 5, 5], [4, 5, 6],
        [7, 7, 7], [8, 8, 8], [9, 9, 9],
        [10, 10, 10], [11, 11, 11],
    ];
    let got: Vec<[usize; 3]> = (0..15).map(|i| l.position(i)).collect();
    assert_eq!(got, want);
    assert_eq!(l.tail_shift(), -3);
    assert_eq!(l.image_at(4), Some((0, 0)));
    assert_eq!(l.image_at(9), Some((0, 5)));
    assert_eq!((l.image_at(3), l.image_at(10)), (None, None));

    // Two images: a tall 1x3x2 one right after the first (the next starts at
    // the previous max + 1 + its own text). Image 1 at index 2 (s = 2):
    // (2,2,2) (2,2,3) (2,3,2) (2,3,3) (2,4,2) (2,4,3), max 4 -> text at 5;
    // index 8 = 5, 9 = 6; image 2 (1x1x2) at index 10, s = 7: (7,7,7) (7,7,8);
    // max 8 -> index 12 = 9. tail_shift = 9 - 12 = -3.
    let l = MropeLayout::new(&[(2, [1, 3, 2]), (10, [1, 1, 2])]);
    let got: Vec<[usize; 3]> = (0..13).map(|i| l.position(i)).collect();
    #[rustfmt::skip]
    let want: Vec<[usize; 3]> = vec![
        [0, 0, 0], [1, 1, 1],
        [2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3], [2, 4, 2], [2, 4, 3],
        [5, 5, 5], [6, 6, 6],
        [7, 7, 7], [7, 7, 8],
        [9, 9, 9],
    ];
    assert_eq!(got, want);
    assert_eq!(l.tail_shift(), -3);

    // The attached sequence uses the same table: the model builds it from
    // the ImageInput (grid_thw [1, 4, 6] -> merged 1x2x3).
    let h = Harness::new(&TinyQwen4Params::dense_f32(), true);
    let (ids, im) = image_prompt(&text(3, 7, 3), 4, 6, &text(2, 5, 1), 1);
    assert_eq!((ids.len(), im.token_offset, im.n_tokens), (13, 4, 6));
    h.model.attach_multimodal(7, Arc::new(MultimodalInput::new(vec![im]))).unwrap();
    assert!(h.model.state_pool().has_mm(7));
}

/// The interleaved section map (ggml IMROPE == transformers
/// `apply_interleaved_mrope`) for the real [11, 11, 10, 0] and the fixture's
/// [3, 3, 2, 0]; and the 3-D rope against a direct host evaluation.
#[test]
fn qwen4_mm_rope_sections_and_values() {
    // transformers: freqs_t = freqs[0]; h at slice(1, 3 * 11, 3), w at slice(2, 3 * 10, 3).
    let hf = |sec: [usize; 3], half: usize| -> Vec<u8> {
        let mut a = vec![0u8; half];
        for (dim, off) in [(1usize, 1usize), (2, 2)] {
            let mut i = off;
            while i < (sec[dim] * 3).min(half) {
                a[i] = dim as u8;
                i += 3;
            }
        }
        a
    };
    assert_eq!(mrope_axes(&[11, 11, 10, 0], 32).unwrap(), hf([11, 11, 10], 32));
    assert_eq!(mrope_axes(&[3, 3, 2, 0], 8).unwrap(), vec![0, 1, 2, 0, 1, 2, 0, 1]);
    assert_eq!(mrope_axes(&[0, 0, 0, 0], 8), None);

    let (rope_dim, theta, max_pos) = (16usize, 1e7f32, 64usize);
    let (cos, sin) = precompute_rope(rope_dim, theta, max_pos, &CPU).unwrap();
    let axes = mrope_axes(&[3, 3, 2, 0], rope_dim / 2).unwrap();
    let (n, heads, d) = (5usize, 2usize, 24usize);
    let xv: Vec<f32> = (0..n * heads * d).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
    let x = Tensor::from_vec(xv.clone(), (n, heads, d), &CPU).unwrap();
    let thw: Vec<[usize; 3]> = vec![[3, 3, 3], [4, 4, 5], [4, 5, 4], [9, 9, 9], [4, 6, 6]];
    let index: Vec<usize> = (0..n).collect();
    let got: Vec<f32> = rope_any(&x, RopePositions::ThreeD { index: &index, thw: &thw }, &cos, &sin, rope_dim, Some(&axes))
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    // NeoX pairs (i, i + rope_dim / 2), pair i at position thw[axis(i)], inv_freq = theta^(-2i / rope_dim).
    let half = rope_dim / 2;
    let mut worst = 0f32;
    for r in 0..n {
        for hh in 0..heads {
            let b = (r * heads + hh) * d;
            for i in 0..d {
                let want = if i < rope_dim {
                    let pair = i % half;
                    let p = thw[r][axes[pair] as usize] as f64;
                    let ang = p * (theta as f64).powf(-2.0 * pair as f64 / rope_dim as f64);
                    let (c, s) = (ang.cos(), ang.sin());
                    let (x1, x2) = (xv[b + pair] as f64, xv[b + pair + half] as f64);
                    if i < half {
                        x1 * c - x2 * s
                    } else {
                        x2 * c + x1 * s
                    }
                } else {
                    xv[b + i] as f64
                };
                worst = worst.max((got[b + i] as f64 - want).abs() as f32);
            }
        }
    }
    assert!(worst < 1e-5, "3-D rope vs host: {worst}");

    // t = h = w rows: the 3-D path is the 1-D path bit for bit.
    let lin = [3usize, 7, 0, 63, 12];
    let thw: Vec<[usize; 3]> = lin.iter().map(|&p| [p; 3]).collect();
    let a: Vec<f32> = rope_any(&x, RopePositions::Linear(&lin), &cos, &sin, rope_dim, Some(&axes)).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let b: Vec<f32> = rope_any(&x, RopePositions::ThreeD { index: &index, thw: &thw }, &cos, &sin, rope_dim, Some(&axes))
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "t = h = w 3-D rope differs from 1-D");
}

// ─── Text path unchanged ─────────────────────────────────────────────────

/// Text-only requests are unchanged by the image work: with a vision tower
/// loaded the 23-04 greedy golden still holds and every logit equals a model
/// without a tower bit for bit; the 3-D rope path at t = h = w (forced for a
/// text-only run, chunked prefill + decode, on the dense and the QSA
/// fixture) gives the 1-D logits bit for bit; and a text sequence batched
/// next to an image sequence stays within the batching tolerance of
/// `qwen4_fixture_two_sequences_batched` (1e-5) with the same greedy ids
/// (the other sequence's rows change the MoE expert groups, so batching is
/// not bitwise even for two text sequences).
#[test]
fn qwen4_mm_text_only_unchanged() {
    let g = load_qwen4_fixture_golden("fixture_dense.json").unwrap();
    let want = &g.greedy_ids[..g.greedy_ids.len().min(16)];
    let plain = Harness::new(&TinyQwen4Params::dense_f32(), false);
    let vis = Harness::new(&TinyQwen4Params::dense_f32(), true);
    let (rows_p, toks_p) = plain.generate(1, 0, &g.prompt_ids, &[], want.len() - 1, |_| ());
    let (rows_v, toks_v) = vis.generate(1, 0, &g.prompt_ids, &[], want.len() - 1, |_| ());
    assert_eq!(toks_v, want, "greedy ids vs the 23-04 golden (vision tower loaded)");
    assert_eq!(toks_p, want);
    let bits = |r: &[Vec<f32>]| r.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&rows_p), bits(&rows_v), "text logits changed by loading the vision tower");

    // The 3-D path itself, forced on text: bitwise equal to 1-D.
    for (name, p, prompt) in [
        ("dense", TinyQwen4Params::dense_f32(), g.prompt_ids.clone()),
        ("qsa", TinyQwen4Params::qsa(), text(30, 7, 3)),
    ] {
        let h = Harness::new(&p, false);
        let (r1, t1) = h.generate(1, 0, &prompt, &[7, 9], 8, |_| ());
        h.model.force_mrope(true);
        let (r3, t3) = h.generate(2, 1, &prompt, &[7, 9], 8, |_| ());
        h.model.force_mrope(false);
        assert_eq!(t1, t3, "{name}");
        assert_eq!(bits(&r1), bits(&r3), "{name}: 3-D rope at t = h = w differs from 1-D");
    }

    // Mixed batch: text seq A (row 0) + image seq B (row 1), prefill then decode.
    let (img_ids, im) = image_prompt(&text(5, 7, 3), 4, 6, &text(4, 5, 1), 3);
    let t = &g.prompt_ids;
    vis.model.attach_multimodal(2, Arc::new(MultimodalInput::new(vec![im.clone()]))).unwrap();
    let r = vis.step(&[Chunk { seq: 1, row: 0, start: 0, ids: t.clone() }, Chunk { seq: 2, row: 1, start: 0, ids: img_ids.clone() }]);
    let mut mixed: Vec<Vec<f32>> = r[..t.len()].to_vec();
    let (mut a, mut b) = (argmax(&r[t.len() - 1]), argmax(r.last().unwrap()));
    let mut toks = vec![a];
    for s in 0..4 {
        let r = vis.step(&[
            Chunk { seq: 1, row: 0, start: t.len() + s, ids: vec![a] },
            Chunk { seq: 2, row: 1, start: img_ids.len() + s, ids: vec![b] },
        ]);
        mixed.push(r[0].clone());
        (a, b) = (argmax(&r[0]), argmax(&r[1]));
        toks.push(a);
    }
    let d = max_diff(&mixed, &rows_p[..t.len() + 4]);
    eprintln!("qwen4_mm_text_only_unchanged: text rows next to an image sequence vs solo: max |d| {d:e}");
    assert!(d < 1e-5, "text rows next to an image sequence vs solo: {d}");
    assert_eq!(toks, want[..5].to_vec());
}

// ─── Merge ───────────────────────────────────────────────────────────────

/// Chunks that split the image span (and one that starts on its first pad
/// / ends on its last) give the one-shot prefill's logits and the same
/// greedy continuation; also on the QSA fixture past its 11-token dense
/// bound (indexer queries and pooled keys at 3-D positions).
#[test]
fn qwen4_mm_chunked_span_equals_oneshot() {
    for (name, p) in [("dense", TinyQwen4Params::dense_f32()), ("qsa", TinyQwen4Params::qsa())] {
        let h = Harness::new(&p, true);
        // 6 text + <vs> + 16 pads (grid 8x8) + <ve> + 5 text = 29 tokens; pads at 7..23.
        let (ids, im) = image_prompt(&text(6, 7, 3), 8, 8, &text(5, 11, 2), 5);
        assert_eq!((im.token_offset, im.n_tokens, ids.len()), (7, 16, 29));
        let (one, toks1) = h.generate(1, 0, &ids, &[], 6, attach_img(1, &im));
        for (k, split) in [vec![12], vec![7, 9], vec![3, 4, 16, 2], vec![10, 1, 1, 1]].into_iter().enumerate() {
            let (ch, toks) = h.generate(2 + k as u64, 1 + k % 4, &ids, &split, 6, attach_img(2 + k as u64, &im));
            let d = max_diff(&one, &ch);
            assert!(d < 1e-5, "{name}: chunks {split:?} vs one-shot: max |d| {d}");
            assert_eq!(toks, toks1, "{name}: chunks {split:?}");
        }
        eprintln!("qwen4_mm_chunked_span_equals_oneshot[{name}]: greedy {toks1:?}");
    }
}

/// The image embeddings are what the forward merges: the encoder output
/// attached by hand gives the same logits bit for bit; a different image
/// changes them; zeroing the vision output (a zero encoder output cached in
/// the request, through `attach_multimodal`) equals feeding zero embeddings
/// directly (`attach_embeddings`), and differs from the real image.
#[test]
fn qwen4_mm_merge_uses_image_embeddings() {
    let h = Harness::new(&TinyQwen4Params::dense_f32(), true);
    let (ids, im) = image_prompt(&text(4, 7, 3), 4, 6, &text(3, 5, 1), 9);
    let grid = [1, 2, 3];
    let last = |seq: SeqId, attach: &dyn Fn(&Qwen4Model)| -> Vec<f32> {
        attach(&h.model);
        let r = h.step(&[Chunk { seq, row: 0, start: 0, ids: ids.clone() }]);
        h.model.release_sequence(seq);
        r.last().unwrap().clone()
    };
    let input = Arc::new(MultimodalInput::new(vec![im.clone()]));
    let real = last(1, &|m| m.attach_multimodal(1, input.clone()).unwrap());
    assert!(input.is_encoded());
    let emb = input.cached(h.model.mm_cache_key(), || -> candle_core::Result<Vec<Tensor>> { panic!("must be cached") }).unwrap();
    let by_hand = last(2, &|m| m.attach_embeddings(2, &[(im.token_offset, grid)], vec![emb[0].clone()]).unwrap());
    assert!(real.iter().zip(&by_hand).all(|(a, b)| a.to_bits() == b.to_bits()), "hand-attached encoder output differs");

    let mut other = im.clone();
    other.patches = patches(4, 6, 77);
    let changed = last(3, &|m| m.attach_multimodal(3, Arc::new(MultimodalInput::new(vec![other.clone()]))).unwrap());
    let d = real.iter().zip(&changed).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(d > 1e-3, "a different image left the logits unchanged ({d})");

    let zeros = Tensor::zeros((6, 256), DType::F32, &CPU).unwrap();
    let zin = Arc::new(MultimodalInput::new(vec![im.clone()]));
    zin.cached(h.model.mm_cache_key(), || Ok(vec![zeros.clone()])).unwrap();
    let zero_vision = last(4, &|m| m.attach_multimodal(4, zin.clone()).unwrap());
    let zero_direct = last(5, &|m| m.attach_embeddings(5, &[(im.token_offset, grid)], vec![zeros.clone()]).unwrap());
    assert!(zero_vision.iter().zip(&zero_direct).all(|(a, b)| a.to_bits() == b.to_bits()));
    let d0 = real.iter().zip(&zero_vision).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(d0 > 1e-3, "zero image embeddings left the logits unchanged ({d0})");
}

// ─── Refusals ────────────────────────────────────────────────────────────

/// Clear errors: no vision tower; a llama runner ("does not accept
/// images"); bad grids / pad counts / patch sizes / spans; a pad outside
/// the attached span and a non-pad inside it (forward-time checks).
#[test]
fn qwen4_mm_missing_tower_errors() {
    let (ids, im) = image_prompt(&text(4, 7, 3), 4, 6, &text(3, 5, 1), 2);
    let one = |im: ImageInput| Arc::new(MultimodalInput::new(vec![im]));

    let plain = Harness::new(&TinyQwen4Params::dense_f32(), false);
    let e = plain.model.attach_multimodal(1, one(im.clone())).unwrap_err().to_string();
    assert!(e.contains("vision tower") && e.contains("mmproj"), "{e}");
    assert!(!plain.model.state_pool().contains(1));
    // A text-only forward of the pad-carrying prompt on the plain model is the old text path (no error).
    assert!(plain.try_step(&[Chunk { seq: 1, row: 0, start: 0, ids: ids.clone() }]).is_ok());

    // A llama runner refuses with the trait default.
    let d = tempfile::tempdir().unwrap();
    crate::serving::testing::tiny_llama::write_tiny_llama(d.path()).unwrap();
    let dt = crate::serving::quantization::resolve_serving_dtype(crate::serving::quantization::ServingDType::F32, &CPU).unwrap();
    let mut llama = crate::serving::safetensors_loader::load_model_from_safetensors(d.path(), &CPU, QuantizationMethod::None, dt).unwrap();
    let e = llama.attach_multimodal(1, one(im.clone())).unwrap_err().to_string();
    assert!(e.contains("does not accept images"), "{e}");
    let e = llama.load_vision_tower(std::path::Path::new("/nonexistent/mmproj.gguf")).unwrap_err().to_string();
    assert!(e.contains("does not accept images"), "{e}");

    let h = Harness::new(&TinyQwen4Params::dense_f32(), true);
    let bad = |f: &dyn Fn(&mut ImageInput), want: &str| {
        let mut b = im.clone();
        f(&mut b);
        let e = h.model.attach_multimodal(9, one(b)).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    };
    bad(&|b| b.n_tokens = 5, "<|image_pad|> tokens");
    bad(&|b| b.grid_thw = [1, 3, 6], "grid_thw");
    bad(&|b| b.grid_thw = [2, 4, 6], "grid_thw");
    bad(&|b| b.patches.truncate(100), "patch values");
    let two = MultimodalInput::new(vec![im.clone(), im.clone()]);
    let e = h.model.attach_multimodal(9, Arc::new(two)).unwrap_err().to_string();
    assert!(e.contains("overlap"), "{e}");
    let e = MultimodalInput::new(vec![im.clone()]).check_spans(8).unwrap_err();
    assert!(e.contains("outside the 8-token prompt"), "{e}");

    // Forward-time checks: a pad outside the span, a non-pad inside it.
    let mut shifted = im.clone();
    shifted.token_offset += 1; // span 6..12, but index 5 holds a pad and 11 holds <ve>
    h.model.attach_multimodal(10, one(shifted)).unwrap();
    let e = h.try_step(&[Chunk { seq: 10, row: 0, start: 0, ids: ids.clone() }]).unwrap_err().to_string();
    assert!(e.contains("outside every attached image span") || e.contains("expected <|image_pad|>"), "{e}");
    let mut wrong = ids.clone();
    wrong[im.token_offset + 2] = 7;
    h.model.attach_multimodal(11, one(im.clone())).unwrap();
    let e = h.try_step(&[Chunk { seq: 11, row: 1, start: 0, ids: wrong }]).unwrap_err().to_string();
    assert!(e.contains("inside an image span but holds token 7"), "{e}");
    // The request's own pads are the PLE image token (ple.image_token_id), so the n-gram hash sees it.
    assert_eq!(h.model.qwen4_config().ple.image_token_id, IMAGE_PAD_ID);
    // Release drops the image data with the slot.
    h.model.release_sequence(11);
    assert!(!h.model.state_pool().has_mm(11));
}

/// Writes the dense fixture + the tiny mmproj into `$CRABINFER_QWEN4_MM_OUT`
/// (for trying `llama-mtmd-cli` on them; see the 23-12 summary).
#[test]
#[ignore]
fn qwen4_mm_dump_fixture() {
    let out = std::path::PathBuf::from(std::env::var("CRABINFER_QWEN4_MM_OUT").expect("set CRABINFER_QWEN4_MM_OUT"));
    for (name, p) in [("dense", TinyQwen4Params::dense_f32()), ("theta10", theta10()), ("qsa_theta10", qsa_theta10())] {
        let d = out.join(name);
        let s = write_tiny_qwen4_gguf(&d, &p).unwrap();
        let m = mmproj(&d);
        println!("model {} mmproj {}", s.gguf_path.display(), m.display());
    }
    golden_image().save(out.join("img.png")).unwrap();
}

/// The dense fixture with `rope.freq_base = 10`: every frequency pair
/// rotates fast, so 1-D vs 3-D image positions change the greedy tokens.
pub(crate) fn theta10() -> TinyQwen4Params {
    TinyQwen4Params { rope_theta: 10.0, ..TinyQwen4Params::dense_f32() }
}

/// [`theta10`] with the QSA fixture's 2-block budget: the 87-token image
/// prompt runs the selection path (indexer queries and pooled keys at 3-D
/// positions).
pub(crate) fn qsa_theta10() -> TinyQwen4Params {
    TinyQwen4Params { rope_theta: 10.0, ..TinyQwen4Params::qsa() }
}

/// The synthetic 256x256 RGB image of the llama.cpp golden (pixel (x, y) =
/// ((5x + y) % 256, 3x % 256, 2y % 256)); 256x256 is inside both resize
/// bounds, so llama.cpp and crabinfer encode it unresized as a 16x16 patch
/// grid (8x8 = 64 image tokens).
pub(crate) fn golden_image() -> image::DynamicImage {
    let img = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([((5 * x + y) % 256) as u8, ((3 * x) % 256) as u8, ((2 * y) % 256) as u8]));
    image::DynamicImage::ImageRgb8(img)
}

/// `<|im_start|>user\n<|vision_start|>[64 pads]<|vision_end|>Hi<|im_end|>\n<|im_start|>assistant\n`
/// (llama-mtmd-cli `--chat-template chatml -p Hi --image`), and the image.
pub(crate) fn golden_mm_prompt() -> (Vec<u32>, ImageInput) {
    use super::qwen4_vision::{patchify_rgb8, resize_for_vision, DEFAULT_MAX_IMAGE_PIXELS};
    let r = resize_for_vision(&golden_image(), DEFAULT_MAX_IMAGE_PIXELS).unwrap();
    assert_eq!(r.grid_thw, [1, 16, 16]);
    let patches = patchify_rgb8(&r.rgb, r.width, r.height).unwrap();
    let mut ids = vec![257];
    ids.extend(b"user\n".iter().map(|&b| b as u32));
    ids.push(VISION_START);
    let off = ids.len();
    ids.extend(std::iter::repeat_n(IMAGE_PAD_ID, 64));
    ids.push(VISION_END);
    ids.extend(b"Hi".iter().map(|&b| b as u32));
    ids.push(258);
    ids.push(b'\n' as u32);
    ids.push(257);
    ids.extend(b"assistant\n".iter().map(|&b| b as u32));
    (ids, ImageInput { patches, grid_thw: r.grid_thw, token_offset: off, n_tokens: 64 })
}

/// llama.cpp's 8 greedy tokens for [`golden_mm_prompt`] on the dense
/// fixture + tiny mmproj. Produced with llama.cpp b12977 (1579b0254):
/// `qwen4_mm_dump_fixture` writes model.gguf / mmproj.gguf, the image is
/// [`golden_image`] saved as PNG, then
/// `llama-mtmd-cli -m model.gguf --mmproj mmproj.gguf --image img.png -p Hi
/// -n 8 --temp 0 -ngl 0 --no-mmproj-offload -c 512 --chat-template chatml`
/// (stderr: nx = ny = 8, 87 prompt tokens). stdout was
/// `\n</think>\xd0\xdaN[x\xafa\n\n` (the cli's own newlines around the
/// output; the fixture tokenizer is byte-level, ids 0..255 = bytes,
/// 260 = `</think>`).
pub(crate) const LLAMACPP_MM_GREEDY: [u32; 8] = [260, 0xd0, 0xda, b'N' as u32, b'[' as u32, b'x' as u32, 0xaf, b'a' as u32];

/// The image prompt's greedy tokens equal llama-mtmd-cli's (llama.cpp's
/// M-RoPE positions, merge and PLE image token on the same fixture), also
/// with the prefill chunked inside the image; with the pads fed as plain
/// text tokens instead, the continuation diverges (the golden depends on
/// the image path).
#[test]
fn qwen4_mm_fixture_matches_llamacpp() {
    let h = Harness::new(&TinyQwen4Params::dense_f32(), true);
    let (ids, im) = golden_mm_prompt();
    assert_eq!(ids.len(), 87);
    let (_, toks) = h.generate(1, 0, &ids, &[], 7, attach_img(1, &im));
    assert_eq!(toks, LLAMACPP_MM_GREEDY, "image greedy vs llama-mtmd-cli");
    let (_, chunked) = h.generate(2, 1, &ids, &[20, 33], 7, attach_img(2, &im));
    assert_eq!(chunked, LLAMACPP_MM_GREEDY, "chunked image greedy vs llama-mtmd-cli");
    let (_, as_text) = h.generate(3, 2, &ids, &[], 7, |_| ());
    assert_ne!(as_text, LLAMACPP_MM_GREEDY, "the golden does not depend on the image");
    eprintln!("qwen4_mm_fixture_matches_llamacpp: {toks:?} (pads as text: {as_text:?})");
}

/// llama.cpp (b12977) on the `theta10` fixture: greedy ids from
/// llama-mtmd-cli (same command as [`LLAMACPP_MM_GREEDY`]; stdout
/// `\n</think>\xd0\x95\xe9\xa8 <|vision_end|>\xd9\n\n`) and the top-5
/// logprobs of steps 0, 2, 5 and 6 from llama-server
/// (`/v1/chat/completions`, `logprobs`, `top_logprobs: 5`, same image and
/// template; the server reports one entry per complete UTF-8 piece, so the
/// other steps are merged into these).
pub(crate) const LLAMACPP_THETA10_GREEDY: [u32; 8] = [260, 0xd0, 0x95, 0xe9, 0xa8, b' ' as u32, 262, 0xd9];
#[rustfmt::skip]
const LLAMACPP_THETA10_TOP5: [(usize, [(u32, f32); 5]); 4] = [
    (0, [(260, -3.998_201_8), (108, -4.199_151), (201, -4.300_012_6), (216, -4.300_375), (2, -4.334_011)]),
    (2, [(149, -3.975_027_3), (218, -3.985_908), (85, -3.991_746_7), (194, -3.996_726_5), (17, -4.119_197_4)]),
    (5, [(32, -2.915_921_4), (81, -3.484_891), (162, -3.659_282_7), (62, -3.695_359_7), (157, -3.986_227_5)]),
    (6, [(262, -3.789_698_4), (48, -4.092_549_3), (100, -4.112_168), (14, -4.135_788), (125, -4.176_203)]),
];

/// llama.cpp on the `qsa_theta10` fixture (same commands): mtmd-cli stdout
/// `\n</think>\xd0\xdaN[x\xafa\n\n` and the server's top-5 at steps 0, 3,
/// 4, 5, 6, 7 (step 7's second entry is a special token without bytes,
/// left out).
pub(crate) const LLAMACPP_QSA_THETA10_GREEDY: [u32; 8] = [260, 0xd0, 0xda, b'N' as u32, b'[' as u32, b'x' as u32, 0xaf, b'a' as u32];
#[rustfmt::skip]
const LLAMACPP_QSA_THETA10_TOP5: [(usize, &[(u32, f32)]); 6] = [
    (0, &[(260, -4.004_248_6), (108, -4.180_138), (201, -4.302_644), (216, -4.318_21), (2, -4.336_854)]),
    (3, &[(78, -3.532_416_6), (23, -3.654_778_2), (84, -3.814_440_7), (177, -3.911_902), (87, -3.978_965_3)]),
    (4, &[(91, -3.788_698_9), (127, -4.045_301_4), (176, -4.296_515), (238, -4.299_257_3), (136, -4.310_579_3)]),
    (5, &[(120, -3.644_772_5), (81, -3.833_632_7), (44, -4.075_933_5), (179, -4.111_705_8), (70, -4.164_388)]),
    (6, &[(175, -3.778_277_9), (73, -3.814_968_3), (125, -3.939_595_2), (19, -4.105_054_4), (22, -4.153_792_4)]),
    (7, &[(97, -3.385_964_2), (139, -4.252_863), (219, -4.262_974), (246, -4.284_358_5)]),
];

/// With `rope.freq_base = 10` the image positions matter: our greedy ids
/// equal llama-mtmd-cli's and our logprobs equal llama-server's within 5e-4
/// at every reported entry, on the dense fixture and on the QSA one (87
/// tokens > its 11-token bound: selection with indexer queries and pooled
/// keys at 3-D positions). 23-12 checked by mutation that 1-D positions for
/// the image tokens miss by ~7e-3 (the greedy ids alone do not tell them
/// apart on these fixtures). A decode step whose QSA top-k boundary is a
/// near tie (2nd vs 3rd block score within 1e-3: one block flips between
/// implementations, the 23-07 near-tie rule) is not compared; on
/// `qsa_theta10` that is step 6 only (gap 4.4e-5, logprobs off by ~6e-2).
#[test]
fn qwen4_mm_fixture_positions_match_llamacpp() {
    let (ids, im) = golden_mm_prompt();
    let n = ids.len();
    let theta_top: Vec<(usize, &[(u32, f32)])> = LLAMACPP_THETA10_TOP5.iter().map(|(s, t)| (*s, &t[..])).collect();
    for (name, p, greedy, top) in [
        ("theta10", theta10(), LLAMACPP_THETA10_GREEDY, &theta_top[..]),
        ("qsa_theta10", qsa_theta10(), LLAMACPP_QSA_THETA10_GREEDY, &LLAMACPP_QSA_THETA10_TOP5[..]),
    ] {
        let h = Harness::new(&p, true);
        super::qwen4_qsa::trace::start();
        let (rows, toks) = h.generate(1, 0, &ids, &[], 7, attach_img(1, &im));
        let tr = super::qwen4_qsa::trace::take();
        assert_eq!(toks, greedy, "{name}: greedy vs llama-mtmd-cli");
        // Decode step k (position n - 1 + k) -> its top-k boundary gap.
        let kmax = (p.indexer_top_k / p.compress_ratio).max(1);
        let near_tie = |step: usize| -> Option<f32> {
            let t = tr.iter().find(|t| t.positions == [n - 1 + step])?;
            let mut sc = t.scores.as_ref()?[0].clone();
            sc.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let gap = sc[kmax - 1] - sc.get(kmax).copied().unwrap_or(f32::NEG_INFINITY);
            (gap < 1e-3).then_some(gap)
        };
        let mut worst = 0f32;
        let mut skipped = Vec::new();
        for &(step, entries) in top {
            if let Some(gap) = near_tie(step) {
                skipped.push((step, gap));
                continue;
            }
            let r = &rows[n - 1 + step];
            let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = m + r.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
            for &(tok, lp) in entries {
                worst = worst.max((r[tok as usize] - lse - lp).abs());
            }
        }
        eprintln!("qwen4_mm_fixture_positions_match_llamacpp[{name}]: worst |d logprob| {worst:e}, near-tie steps skipped {skipped:?}");
        assert!(worst < 5e-4, "{name}: logprobs vs llama-server: worst |d| {worst}");
        assert!(skipped.len() <= 1, "{name}: too many near-tie steps {skipped:?}");
    }
}

/// Prints the golden prompt's greedy steps with their top-5 logprobs (for
/// comparing against llama-server `n_probs`).
#[test]
#[ignore]
fn qwen4_mm_print_fixture_greedy() {
    let p = match std::env::var("FIX").as_deref() {
        Ok("theta10") => theta10(),
        Ok("qsa_theta10") => qsa_theta10(),
        _ => TinyQwen4Params::dense_f32(),
    };
    let h = Harness::new(&p, true);
    let (ids, im) = golden_mm_prompt();
    let text_only = std::env::var("TEXT").is_ok();
    let (rows, toks) = if text_only { h.generate(1, 0, &ids, &[], 7, |_| ()) } else { h.generate(1, 0, &ids, &[], 7, attach_img(1, &im)) };
    let n = ids.len();
    for (s, r) in rows[n - 1..].iter().enumerate() {
        let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + r.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
        let mut ix: Vec<usize> = (0..r.len()).collect();
        ix.sort_by(|&a, &b| r[b].partial_cmp(&r[a]).unwrap());
        let top: Vec<(usize, f32)> = ix[..5].iter().map(|&i| (i, r[i] - lse)).collect();
        eprintln!("step {s} tok {} top {top:?}", toks[s]);
    }
}

