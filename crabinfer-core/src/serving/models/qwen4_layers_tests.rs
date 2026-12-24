//! Unit tests of the Qwen4 layer math (`qwen4_layer_*`, CPU).

use super::*;
use crate::serving::models::qwen4::{Qwen4Linear, Qwen4Mixer, Qwen4Weights};
use crate::serving::models::qwen4_qsa::{append_indexer_keys, dense_ok, IndexerLayerState, QsaConfig, RopePositions};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::testing::tiny_moe::Xorshift;
use crate::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};
use candle_core::quantized::{gguf_file, GgmlDType};

const CPU: Device = Device::Cpu;

fn rand(rng: &mut Xorshift, shape: &[usize], scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_vec(rng.vec(n, scale), shape, &CPU).unwrap()
}

fn lin(w: Tensor) -> Qwen4Linear {
    let (out_dim, in_dim) = w.dims2().unwrap();
    Qwen4Linear { lin: MaybeQuantizedLinear::QMatMul(QMatMul::Tensor(w)), dtype: GgmlDType::F32, out_dim, in_dim }
}

fn v1(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

fn max_abs(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims());
    v1(a).iter().zip(v1(b)).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn fixture(p: &TinyQwen4Params) -> (tempfile::TempDir, Qwen4Weights) {
    let d = tempfile::tempdir().unwrap();
    let s = write_tiny_qwen4_gguf(d.path(), p).unwrap();
    let mut f = std::fs::File::open(&s.gguf_path).unwrap();
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let w = Qwen4Weights::load(&ct, &mut f, &CPU, QuantizationMethod::None).unwrap();
    (d, w)
}

/// HC mix/combine shapes on a batch, and one token (hc = 2, H = 4, low
/// rank 2) against the formula written out in plain Rust.
#[test]
fn qwen4_layer_hc_mix_combine_hand_case() {
    let (hc, h, lr) = (2usize, 4usize, 2usize);
    let mut rng = Xorshift(11);
    let norm = (rand(&mut rng, &[hc * h], 0.2) + 1.0).unwrap();
    let down = rand(&mut rng, &[lr, hc * h], 0.5);
    let inject = rand(&mut rng, &[hc, hc * h], 0.5);
    let up = rand(&mut rng, &[hc * h, lr], 0.5);
    let m = Qwen4HcMix { norm: norm.clone(), down: lin(down.clone()), inject: lin(inject.clone()), up: lin(up.clone()) };
    let res = rand(&mut rng, &[1, hc, h], 1.0);
    let eps = 1e-6f32;
    let mut cap = None;
    let (mixed, inj) = hc_mix(&m, &res, eps, 0, &mut cap).unwrap();
    assert_eq!((mixed.dims(), inj.dims()), (&[1, h][..], &[1, hc][..]));

    // plain Rust
    let r = v1(&res);
    let (g, dw, iw, uw) = (v1(&norm), v1(&down), v1(&inject), v1(&up));
    let mut xn = vec![0f32; hc * h];
    for s in 0..hc {
        let row = &r[s * h..(s + 1) * h];
        let ms = row.iter().map(|x| x * x).sum::<f32>() / h as f32;
        for j in 0..h {
            xn[s * h + j] = row[j] / (ms + eps).sqrt() * g[s * h + j];
        }
    }
    let dot = |w: &[f32], o: usize| (0..hc * h).map(|j| w[o * hc * h + j] * xn[j]).sum::<f32>();
    let lo: Vec<f32> = (0..lr).map(|o| dot(&dw, o) / hc as f32).collect();
    let want_inj: Vec<f32> = (0..hc).map(|o| dot(&iw, o) / hc as f32).collect();
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let gate: Vec<f32> = (0..hc * h).map(|o| (0..lr).map(|j| uw[o * lr + j] * silu(lo[j])).sum::<f32>()).collect();
    let want_mixed: Vec<f32> = (0..h).map(|j| (0..hc).map(|s| xn[s * h + j] * sig(gate[s * h + j])).sum::<f32>() / hc as f32).collect();
    for (a, b) in v1(&mixed).iter().zip(&want_mixed) {
        assert!((a - b).abs() < 1e-5, "mixed {a} vs {b}");
    }
    for (a, b) in v1(&inj).iter().zip(&want_inj) {
        assert!((a - b).abs() < 1e-5, "inject {a} vs {b}");
    }

    // combine: res + 2 * sigmoid(inj)[s] * out
    let out = rand(&mut rng, &[1, h], 1.0);
    let c = hc_combine(&res, &out, &inj).unwrap();
    assert_eq!(c.dims(), &[1, hc, h]);
    let (cv, ov) = (v1(&c), v1(&out));
    for s in 0..hc {
        for j in 0..h {
            let want = r[s * h + j] + 2.0 * sig(want_inj[s]) * ov[j];
            assert!((cv[s * h + j] - want).abs() < 1e-5);
        }
    }
    // a zero injection is a plain residual add (2 * sigmoid(0) = 1)
    let z = Tensor::zeros((1, hc), DType::F32, &CPU).unwrap();
    let plain = hc_combine(&res, &out, &z).unwrap();
    assert!(max_abs(&plain, &res.broadcast_add(&out.unsqueeze(1).unwrap()).unwrap()) < 1e-6);

    // batch shapes on the fixture mixer and final mixer
    let (_d, w) = fixture(&TinyQwen4Params::default());
    let res = rand(&mut rng, &[5, 4, 256], 1.0);
    let (mx, ij) = hc_mix(&w.layers[0].hc_attn, &res, eps, 0, &mut cap).unwrap();
    assert_eq!((mx.dims(), ij.dims()), (&[5, 256][..], &[5, 4][..]));
    assert_eq!(final_mixer(&w.final_mix, &res, eps).unwrap().dims(), &[5, 256]);
    // per-token: row 3 alone == row 3 of the batch
    let (m3, _) = hc_mix(&w.layers[0].hc_attn, &res.narrow(0, 3, 1).unwrap(), eps, 0, &mut cap).unwrap();
    assert!(max_abs(&m3, &mx.narrow(0, 3, 1).unwrap()) < 1e-6);
}

/// The causal conv with a carried state: 3 + 4 rows in two calls == 7 rows
/// in one (dilation 1 for GDN, 3 for PLE), and both equal the direct formula
/// over a zero history.
#[test]
fn qwen4_layer_conv_state_continuity() {
    let mut rng = Xorshift(5);
    for (k, dil) in [(4usize, 1usize), (4, 3)] {
        let c = 6;
        let s = (k - 1) * dil;
        let x = rand(&mut rng, &[7, c], 1.0);
        let w = rand(&mut rng, &[c, k], 0.5);
        let mut st1 = Tensor::zeros((s, c), DType::F32, &CPU).unwrap();
        let one = causal_conv(&x, &mut st1, &w, dil).unwrap();
        let mut st2 = Tensor::zeros((s, c), DType::F32, &CPU).unwrap();
        let a = causal_conv(&x.narrow(0, 0, 3).unwrap(), &mut st2, &w, dil).unwrap();
        let b = causal_conv(&x.narrow(0, 3, 4).unwrap(), &mut st2, &w, dil).unwrap();
        let two = Tensor::cat(&[a, b], 0).unwrap();
        assert!(max_abs(&one, &two) < 1e-6, "k {k} dil {dil}");
        assert!(max_abs(&st1, &st2) < 1e-7, "final states differ");
        // direct: out[t, ch] = sum_j w[ch, j] * x[t - (K - 1 - j) * dil, ch] (0 before the start)
        let (xv, wv, ov) = (v1(&x), v1(&w), v1(&one));
        for t in 0..7 {
            for ch in 0..c {
                let mut acc = 0f32;
                for j in 0..k {
                    let back = (k - 1 - j) * dil;
                    if t >= back {
                        acc += wv[ch * k + j] * xv[(t - back) * c + ch];
                    }
                }
                assert!((ov[t * c + ch] - acc).abs() < 1e-5);
            }
        }
        // state holds the last S inputs
        if s <= 7 {
            assert!(max_abs(&st1, &x.narrow(0, 7 - s, s).unwrap()) < 1e-7);
        }
    }
}

fn scan_inputs(rng: &mut Xorshift, t: usize, kh: usize, vh: usize, d: usize) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let l2 = |x: Tensor| (rms_unit(&x, 1e-6).unwrap() / (d as f64).sqrt()).unwrap();
    let q = l2(rand(rng, &[t, kh, d], 1.0));
    let k = l2(rand(rng, &[t, kh, d], 1.0));
    let v = rand(rng, &[t, vh, d], 1.0);
    let g = (rand(rng, &[t, vh], 1.0).abs().unwrap().neg().unwrap() * 0.5).unwrap();
    let beta = candle_nn::ops::sigmoid(&rand(rng, &[t, vh], 2.0)).unwrap();
    (q, k, v, g, beta)
}

/// `gdn_scan_reference` over T = 5 == five single-token calls with the state
/// carried, and both equal a plain-Rust HF-layout oracle
/// (`S[k, v]`, state[h, i, j] = S[j, i]) from a random initial state.
#[test]
fn qwen4_layer_gdn_scan_chunked_equals_single_tokens() {
    let (t, kh, vh, d) = (5usize, 2usize, 4usize, 8usize);
    let mut rng = Xorshift(99);
    let (q, k, v, g, beta) = scan_inputs(&mut rng, t, kh, vh, d);
    let s0 = rand(&mut rng, &[vh, d, d], 0.3);
    let mut s_all = s0.clone();
    let o_all = gdn_scan_reference(&q, &k, &v, &g, &beta, &mut s_all).unwrap();
    assert_eq!(o_all.dims(), &[t, vh, d]);
    let mut s_one = s0.clone();
    let mut outs = Vec::new();
    for i in 0..t {
        let nr = |x: &Tensor| x.narrow(0, i, 1).unwrap();
        outs.push(gdn_scan(&nr(&q), &nr(&k), &nr(&v), &nr(&g), &nr(&beta), &mut s_one).unwrap());
    }
    let o_one = Tensor::cat(&outs, 0).unwrap();
    assert!(max_abs(&o_all, &o_one) < 1e-6);
    assert!(max_abs(&s_all, &s_one) < 1e-6);

    // HF oracle: per v-head h (k-head h % kh), S[j][i] (key j, value i)
    let (qv, kv, vv, gv, bv) = (v1(&q), v1(&k), v1(&v), v1(&g), v1(&beta));
    let mut st = v1(&s0); // st[h][i][j]
    let mut want = vec![0f32; t * vh * d];
    let scale = 1.0 / (d as f32).sqrt();
    for ti in 0..t {
        for h in 0..vh {
            let kh_i = h % kh;
            let kk = &kv[(ti * kh + kh_i) * d..][..d];
            let qq = &qv[(ti * kh + kh_i) * d..][..d];
            let vv_h = &vv[(ti * vh + h) * d..][..d];
            let s = &mut st[h * d * d..(h + 1) * d * d];
            let decay = gv[ti * vh + h].exp();
            s.iter_mut().for_each(|x| *x *= decay);
            // kv_mem[i] = sum_j S[j][i] k[j]
            let kv_mem: Vec<f32> = (0..d).map(|i| (0..d).map(|j| s[i * d + j] * kk[j]).sum()).collect();
            let delta: Vec<f32> = (0..d).map(|i| (vv_h[i] - kv_mem[i]) * bv[ti * vh + h]).collect();
            for i in 0..d {
                for j in 0..d {
                    s[i * d + j] += kk[j] * delta[i];
                }
            }
            for i in 0..d {
                want[(ti * vh + h) * d + i] = (0..d).map(|j| s[i * d + j] * qq[j]).sum::<f32>() * scale;
            }
        }
    }
    let wt = Tensor::from_vec(want, (t, vh, d), &CPU).unwrap();
    assert!(max_abs(&o_all, &wt) < 1e-5, "{}", max_abs(&o_all, &wt));
    let st_t = Tensor::from_vec(st, (vh, d, d), &CPU).unwrap();
    assert!(max_abs(&s_all, &st_t) < 1e-5);
}

/// Tiled head mapping: v-head j reads k-head j mod k_heads (not
/// repeat_interleave). Two k heads with very different keys: output head 2
/// must equal output head 0's computation with v-head 2's values.
#[test]
fn qwen4_layer_tiled_head_mapping() {
    let x = Tensor::arange(0f32, 2.0 * 3.0, &CPU).unwrap().reshape((1, 2, 3)).unwrap();
    let t = tile_heads(&x, 3).unwrap();
    assert_eq!(t.dims(), &[1, 6, 3]);
    let rows: Vec<Vec<f32>> = t.squeeze(0).unwrap().to_vec2().unwrap();
    for (j, r) in rows.iter().enumerate() {
        assert_eq!(r, &rows[j % 2], "head {j}");
    }
    // scan with kh = 2, vh = 4: head h uses k-head h % 2
    let (t, kh, vh, d) = (1usize, 2usize, 4usize, 4usize);
    let mut rng = Xorshift(3);
    let (q, k, _, g, beta) = scan_inputs(&mut rng, t, kh, vh, d);
    // identical values for all v heads: then heads 0 and 2 (same k head) agree, 0 and 1 differ
    let v = rand(&mut rng, &[1, 1, d], 1.0).broadcast_as((1, vh, d)).unwrap().contiguous().unwrap();
    let g = g.narrow(1, 0, 1).unwrap().broadcast_as((1, vh)).unwrap().contiguous().unwrap();
    let beta = beta.narrow(1, 0, 1).unwrap().broadcast_as((1, vh)).unwrap().contiguous().unwrap();
    let mut s = Tensor::zeros((vh, d, d), DType::F32, &CPU).unwrap();
    let o = gdn_scan_reference(&q, &k, &v, &g, &beta, &mut s).unwrap().squeeze(0).unwrap();
    let head = |h: usize| o.get(h).unwrap();
    assert!(max_abs(&head(0), &head(2)) < 1e-7);
    assert!(max_abs(&head(1), &head(3)) < 1e-7);
    assert!(max_abs(&head(0), &head(1)) > 1e-4);
}

/// PLE on the fixture's blk.1 weights: the host row/emb path (history
/// carried across chunks) and the PLE block with its conv state: two chunks
/// == one shot, shapes `[T, hc, H]`, and the gate in (0, 1).
#[test]
fn qwen4_layer_ple_rows_and_emb_path() {
    let p = TinyQwen4Params::default();
    let (_d, w) = fixture(&p);
    let c = &w.config;
    let ple = w.layers[c.ple.layer].ple.as_ref().unwrap();
    let pd = PleDims::new(c);
    assert_eq!(pd.history_rows(), 9);
    let toks: Vec<u32> = vec![84, 104, 101, 256, 32, 99, 97, 116];
    let hash = c.ple.hash();
    let emb_all = w.ple_table.embed_tokens(&hash, &[], &toks).unwrap();
    let e1 = w.ple_table.embed_tokens(&hash, &[], &toks[..3]).unwrap();
    let e2 = w.ple_table.embed_tokens(&hash, &toks[1..3], &toks[3..]).unwrap();
    assert_eq!(emb_all, [e1, e2].concat(), "history carried across chunks");
    let t = toks.len();
    let emb = Tensor::from_vec(emb_all, (t, c.hidden), &CPU).unwrap();
    let mut rng = Xorshift(77);
    let res = rand(&mut rng, &[t, c.hc_count, c.hidden], 1.0);
    let hist = || Tensor::zeros((pd.history_rows(), c.hc_dim()), DType::F32, &CPU).unwrap();
    let mut cap = Some(NodeCapture::new(Some(vec!["ple_gate".into()])));
    let mut s1 = hist();
    let one = ple_forward(ple, &pd, &res, &emb, &mut s1, 1, &mut cap).unwrap();
    assert_eq!(one.dims(), &[t, c.hc_count, c.hidden]);
    let gate = &cap.as_ref().unwrap().stats[0];
    assert_eq!(gate.shape, [1, c.hc_count, t, 1]);
    assert!(gate.values.iter().all(|&g| g > 0.0 && g < 1.0));
    let mut s2 = hist();
    let mut none = None;
    let a = ple_forward(ple, &pd, &res.narrow(0, 0, 5).unwrap(), &emb.narrow(0, 0, 5).unwrap(), &mut s2, 1, &mut none).unwrap();
    let b = ple_forward(ple, &pd, &res.narrow(0, 5, 3).unwrap(), &emb.narrow(0, 5, 3).unwrap(), &mut s2, 1, &mut none).unwrap();
    assert!(max_abs(&one, &Tensor::cat(&[a, b], 0).unwrap()) < 1e-5);
    assert!(max_abs(&s1, &s2) < 1e-6);
}

/// MoE: softmax router, top-2 renormalised, SwiGLU experts, plus the
/// sigmoid-gated shared expert, against a plain-Rust oracle over the
/// dequantized fixture tensors.
#[test]
fn qwen4_layer_moe_routing_renormalised() {
    let p = TinyQwen4Params::default();
    let (_d, w) = fixture(&p);
    let c = w.config.clone();
    // dequantized copies for the oracle before the block takes the weights
    let l0 = &w.layers[0].moe;
    let router = v1(&l0.router);
    let (gate_e, up_e, down_e) = match &l0.experts {
        crate::serving::models::moe::ExpertWeights::GgufStacked { gate, up, down } => (
            v1(&gate.dequantize(&CPU).unwrap()),
            v1(&up.dequantize(&CPU).unwrap()),
            v1(&down.dequantize(&CPU).unwrap()),
        ),
        _ => panic!("GgufStacked"),
    };
    let sh_w = |l: &Qwen4Linear| v1(l.lin.weight_tensor().unwrap());
    let (sg, su, sd, sgi) = (sh_w(&l0.shexp_gate), sh_w(&l0.shexp_up), sh_w(&l0.shexp_down), v1(&l0.shexp_gate_inp));
    let w = w; // move
    let moe = w.layers.into_iter().next().unwrap().moe;
    let block = build_moe_block(0, moe, &c, MoeStats::new(), ExecutorChoice::Force(crate::serving::models::moe::ExecutorKind::Grouped), &CPU).unwrap();
    let mut rng = Xorshift(21);
    let t = 3;
    let x = rand(&mut rng, &[t, c.hidden], 1.0);
    let got = crate::serving::models::moe::with_cpu_ctx(|ctx| block.forward(&x, ctx)).unwrap();
    assert_eq!(got.dims(), &[t, c.hidden]);

    let (h, e, ff, sff, k) = (c.hidden, c.experts, c.expert_ff, c.shared_expert_ff, c.top_k);
    let xv = v1(&x);
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let mv = |m: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
        (0..rows).map(|r| (0..cols).map(|j| m[r * cols + j] * x[j]).sum()).collect()
    };
    let gv = v1(&got);
    for ti in 0..t {
        let xr = &xv[ti * h..(ti + 1) * h];
        let logits = mv(&router, e, h, xr);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        let probs: Vec<f32> = ex.iter().map(|v| v / sum).collect();
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap());
        let top = &idx[..k];
        let wsum: f32 = top.iter().map(|&i| probs[i]).sum();
        let mut out = vec![0f32; h];
        for &ei in top {
            let wgt = probs[ei] / wsum; // renormalised
            let g = mv(&gate_e[ei * ff * h..(ei + 1) * ff * h], ff, h, xr);
            let u = mv(&up_e[ei * ff * h..(ei + 1) * ff * h], ff, h, xr);
            let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            let y = mv(&down_e[ei * h * ff..(ei + 1) * h * ff], h, ff, &a);
            out.iter_mut().zip(y).for_each(|(o, y)| *o += wgt * y);
        }
        let g = mv(&sg, sff, h, xr);
        let u = mv(&su, sff, h, xr);
        let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let y = mv(&sd, h, sff, &a);
        let gate = 1.0 / (1.0 + (-(sgi.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>())).exp());
        for j in 0..h {
            let want = out[j] + gate * y[j];
            assert!((gv[ti * h + j] - want).abs() < 1e-4, "token {ti} dim {j}: {} vs {want}", gv[ti * h + j]);
        }
    }
}

/// softplus, the QSA dense bound, and the indexer key pool (chunked ==
/// one shot; pooled block count; raw tail <= ratio - 1).
#[test]
fn qwen4_layer_qsa_dense_part_and_softplus() {
    let x = Tensor::new(&[-30f32, -2.0, 0.0, 1.5, 30.0], &CPU).unwrap();
    for (a, b) in v1(&softplus(&x).unwrap()).iter().zip([-30f32, -2.0, 0.0, 1.5, 30.0]) {
        let want = if b > 20.0 { b } else { (1.0 + b.exp()).ln() };
        assert!((a - want).abs() < 1e-6, "softplus({b}) = {a}, want {want}");
    }

    let p = TinyQwen4Params::qsa();
    let (_d, w) = fixture(&p);
    let c = &w.config;
    let (cos, sin) = crate::serving::models::attention::precompute_rope(c.rope_dim, c.rope_theta, 64, &CPU).unwrap();
    let qsa = QsaConfig::new(c, cos, sin);
    assert_eq!((qsa.compress_ratio, qsa.max_blocks(), qsa.dense_bound()), (4, 2, 11));
    assert!(dense_ok(11, &qsa) && !dense_ok(12, &qsa));
    let mut real = qsa.clone();
    (real.top_k, real.compress_ratio) = (2048, 4);
    assert_eq!(real.dense_bound(), 2051);
    assert!(dense_ok(2051, &real) && !dense_ok(2052, &real));

    let idx = match &w.layers[3].mixer {
        Qwen4Mixer::Attn(a) => &a.indexer,
        _ => panic!("blk.3 is attention"),
    };
    let mut rng = Xorshift(8);
    let t = 14;
    let xr = rand(&mut rng, &[t, c.hidden], 1.0);
    let pos: Vec<usize> = (0..t).collect();
    let mut one = IndexerLayerState::default();
    append_indexer_keys(&qsa, idx, &xr, RopePositions::Linear(&pos), &mut one).unwrap();
    assert_eq!((one.n_tokens, one.n_blocks(), one.tail_len(), one.tail_pos.clone()), (14, 3, 2, vec![12, 13]));
    let mut two = IndexerLayerState::default();
    for (a, b) in [(0usize, 5usize), (5, 6), (6, 14)] {
        append_indexer_keys(&qsa, idx, &xr.narrow(0, a, b - a).unwrap(), RopePositions::Linear(&pos[a..b]), &mut two).unwrap();
    }
    assert_eq!((two.n_tokens, two.n_blocks(), two.tail_len()), (14, 3, 2));
    assert!(max_abs(one.pooled.as_ref().unwrap(), two.pooled.as_ref().unwrap()) < 1e-5);
    // Chunked vs whole matmuls take different gemm blockings on x86 (CI Linux), so the
    // raw tail gets the same 1e-5 float-reassociation bound as the pooled keys.
    assert!(max_abs(one.raw_tail.as_ref().unwrap(), two.raw_tail.as_ref().unwrap()) < 1e-5);
    // block 1's pooled key = rope(rmsnorm(mean(k_raw[4..8])) * k_norm, pos 4)
    let raw = xr.matmul(&idx.k_proj.t().unwrap()).unwrap();
    let mean = (raw.narrow(0, 4, 4).unwrap().sum_keepdim(0).unwrap() / 4.0).unwrap();
    let normed = rms_gamma(&mean, &idx.k_norm, c.rms_eps).unwrap();
    let want = qwen4_qsa::rope_rows(&normed.reshape((1, 1, c.indexer_head_dim)).unwrap(), &[4], &qsa).unwrap();
    let got = one.pooled.as_ref().unwrap().narrow(0, 1, 1).unwrap();
    assert!(max_abs(&got, &want.reshape((1, c.indexer_head_dim)).unwrap()) < 1e-5);
}
