//! Real Qwen4-35B-A3B Q4_K_M on Metal vs llama.cpp (plan 23-07).
//!
//! All tests are `#[ignore]`d and skip (with a message) unless
//! `CRABINFER_TEST_MODEL` points at the bartowski `Qwen4-35B-A3B-Q4_K_M.gguf`
//! (`tokenizer.json` next to it). The 37 GB model is loaded once per process
//! and shared, so run them on one thread:
//!
//! ```text
//! CRABINFER_TEST_MODEL="$HOME/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/Qwen4-35B-A3B-Q4_K_M.gguf" \
//! CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --lib real_qwen4 \
//!   -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The references are llama.cpp b12977 outputs in `golden/qwen4/`
//! (`scripts/qwen4-ref.sh`). Every test prints `qwen4_*=` key=value lines
//! for the phase gate script. Names avoid `metal_` on purpose:
//! `scripts/metal-local.sh` runs `--ignored metal_` as a substring filter
//! and must not pick up the 35B tests.

#![cfg(all(test, feature = "metal"))]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

use crate::serving::engine_loop::allocate_kv_caches;
use crate::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
use crate::serving::models::moe::ExecutorChoice;
use crate::serving::models::qwen4::{read_qwen4_gguf, Qwen4Model};
use crate::serving::models::qwen4_layers::NodeStat;
use crate::serving::models::qwen4_qsa;
use crate::serving::models::{ForwardContext, ModelRunner};
use crate::serving::quantization::QuantizationMethod;
use crate::serving::sequence::SeqId;

/// Paged blocks of the one block-table row (3,072 tokens: the long prompt + 32 + slack).
const MAX_BLOCKS: usize = 192;
/// State slots (one sequence at a time; released after every run).
const SLOTS: usize = 2;
/// Near-tie rule: a first divergence is accepted only where our top-2
/// logprob gap is below this (nats).
const NEAR_TIE: f32 = 0.1;
/// Per-node tolerances vs llama-eval-callback (plan: 5e-2 relative).
const NODE_REL: f64 = 5e-2;
/// Plan gate on the GPU allocation after load (the 14 GB PLE table stays on the host).
const GPU_LIMIT_BYTES: u64 = 30 * 1024 * 1024 * 1024;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/serving/testing/golden/qwen4")
}

fn read_golden(name: &str) -> String {
    std::fs::read_to_string(golden_dir().join(name)).unwrap_or_else(|e| panic!("golden/qwen4/{name}: {e}"))
}

fn prompts() -> serde_json::Value {
    serde_json::from_str(&read_golden("prompts.json")).unwrap()
}

/// Process RSS in bytes (`ps`; works without extra deps).
fn rss_bytes() -> u64 {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output();
    out.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok()).map(|kb| kb * 1024).unwrap_or(0)
}

fn gpu_alloc_bytes(dev: &Device) -> u64 {
    dev.as_metal_device().map(|m| m.current_allocated_size() as u64).unwrap_or(0)
}

struct LoadStats {
    load_s: f64,
    rss_before: u64,
    rss_after: u64,
    gpu_before: u64,
    gpu_after: u64,
}

struct Real {
    dev: Device,
    model: Qwen4Model,
    kv: Vec<(Tensor, Tensor)>,
    backend: Box<dyn KernelBackend>,
    tok: Tokenizer,
    load: LoadStats,
    next_seq: Mutex<SeqId>,
}

static REAL: OnceLock<Option<Real>> = OnceLock::new();

/// The shared model, or `None` (with a printed reason) when the test should skip.
fn real() -> Option<&'static Real> {
    REAL.get_or_init(|| {
        let Ok(path) = std::env::var("CRABINFER_TEST_MODEL") else {
            eprintln!("CRABINFER_TEST_MODEL unset; skipping the real Qwen4 tests");
            return None;
        };
        let Some(dev) = super::metal_test_device() else {
            eprintln!("no Metal device; skipping the real Qwen4 tests");
            return None;
        };
        let path = PathBuf::from(path);
        let tok_path = path.with_file_name("tokenizer.json");
        let tok = Tokenizer::from_file(&tok_path).unwrap_or_else(|e| panic!("{}: {e}", tok_path.display()));
        let (rss_before, gpu_before) = (rss_bytes(), gpu_alloc_bytes(&dev));
        let t0 = Instant::now();
        let mut f = std::fs::File::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let ct = read_qwen4_gguf(&mut f).unwrap();
        let choice = ExecutorChoice::from_env().unwrap();
        let model = Qwen4Model::from_gguf_with(ct, &mut f, &dev, QuantizationMethod::None, choice, SLOTS).unwrap();
        dev.synchronize().unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        let (rss_after, gpu_after) = (rss_bytes(), gpu_alloc_bytes(&dev));
        let cfg = model.config().clone();
        let kv = allocate_kv_caches(model.num_kv_layers(), MAX_BLOCKS, cfg.num_kv_heads, cfg.head_size, BLOCK_SIZE, DType::F32, &dev)
            .unwrap();
        let backend = detect_backend(Some(&dev));
        eprintln!("qwen4_real: loaded {} in {load_s:.1}s", path.display());
        Some(Real { dev, model, kv, backend, tok, load: LoadStats { load_s, rss_before, rss_after, gpu_before, gpu_after }, next_seq: Mutex::new(1000) })
    })
    .as_ref()
}

/// Greedy step result: the chosen token, our top-2 logprob gap, and the top
/// candidates (id, logit) for locating llama.cpp's choice at a divergence.
#[derive(Clone, Debug)]
struct Step {
    id: u32,
    gap: f32,
    top: Vec<(u32, f32)>,
}

const TOP_N: usize = 16;

fn top2(row: &[f32]) -> Step {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    let k = TOP_N.min(row.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| row[b].total_cmp(&row[a]));
    idx.truncate(k);
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    let top: Vec<(u32, f32)> = idx.iter().map(|&i| (i as u32, row[i])).collect();
    // logprob gap = logit gap (same normalizer)
    Step { id: top[0].0, gap: top[0].1 - top[1].1, top }
}

impl Real {
    fn seq(&self) -> SeqId {
        let mut s = self.next_seq.lock().unwrap();
        *s += 1;
        *s
    }

    /// One forward of `ids` at `start` for sequence `seq` (block-table row 0);
    /// returns the logits of `rows` (indices into `ids`).
    fn forward(&self, seq: SeqId, start: usize, ids: &[u32], rows: &[usize]) -> Vec<Vec<f32>> {
        let dev = &self.dev;
        let n = ids.len();
        assert!(start + n <= MAX_BLOCKS * BLOCK_SIZE, "context {} > {}", start + n, MAX_BLOCKS * BLOCK_SIZE);
        let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
        let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
        let table: Vec<i32> = (0..MAX_BLOCKS as i32).collect();
        let positions = Tensor::new(pos.as_slice(), dev).unwrap();
        let slot_mapping = Tensor::new(slots.as_slice(), dev).unwrap();
        let context_lens = Tensor::new(&[(start + n) as i32], dev).unwrap();
        let block_table = Tensor::new(table.as_slice(), dev).unwrap().reshape((1, MAX_BLOCKS)).unwrap();
        let qsl = [0, n];
        let seq_lens = [start + n];
        let seq_ids = [seq];
        let ctx = ForwardContext {
            positions: &positions,
            block_table: &block_table,
            slot_mapping: &slot_mapping,
            context_lens: &context_lens,
            query_start_loc: &qsl,
            seq_lens: &seq_lens,
            kv_caches: &self.kv,
            max_context_len: start + n,
            is_all_decode: n == 1 && start > 0,
            backend: self.backend.as_ref(),
            kv_quant: None,
            seq_ids: Some(&seq_ids),
            token_ids: Some(ids),
        };
        let input = Tensor::new(ids, dev).unwrap();
        let out = self.model.forward_rows(&input, &ctx, rows).unwrap();
        out.to_dtype(DType::F32).unwrap().to_vec2().unwrap()
    }

    /// Prefill `prompt` in one chunk, then `n_new - 1` decodes: the greedy steps.
    fn greedy(&self, prompt: &[u32], n_new: usize) -> Vec<Step> {
        let seq = self.seq();
        let mut steps = Vec::with_capacity(n_new);
        let mut last = self.forward(seq, 0, prompt, &[prompt.len() - 1]).pop().unwrap();
        let mut pos = prompt.len();
        loop {
            let s = top2(&last);
            let id = s.id;
            steps.push(s);
            if steps.len() == n_new {
                break;
            }
            last = self.forward(seq, pos, &[id], &[0]).pop().unwrap();
            pos += 1;
        }
        self.model.release_sequence(seq);
        steps
    }

    /// Feed `forced` (llama.cpp's tokens) after the prompt: our step at each
    /// position, judged against the token llama.cpp emitted there.
    fn teacher_forced(&self, prompt: &[u32], forced: &[u32]) -> Vec<Step> {
        let seq = self.seq();
        let mut steps = Vec::with_capacity(forced.len());
        let mut last = self.forward(seq, 0, prompt, &[prompt.len() - 1]).pop().unwrap();
        for (k, &t) in forced.iter().enumerate() {
            steps.push(top2(&last));
            if k + 1 < forced.len() {
                last = self.forward(seq, prompt.len() + k, &[t], &[0]).pop().unwrap();
            }
        }
        self.model.release_sequence(seq);
        steps
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids, false).unwrap()
    }
}

/// llama-simple stdout = the prompt, the continuation, then one `\n`.
fn ref_continuation(file: &str, prompt_text: &str) -> String {
    let full = read_golden(file);
    let rest = full.strip_prefix(prompt_text).unwrap_or_else(|| panic!("{file} does not start with its prompt"));
    rest.strip_suffix('\n').unwrap_or(rest).to_string()
}

/// Agreement of our greedy tokens with llama.cpp's text.
struct Agreement {
    first_div: Option<usize>,
    gap_at_div: Option<f32>,
    /// llama.cpp's text continues with our second choice at the divergence.
    ref_is_our_second: Option<bool>,
    /// llama.cpp's token at the divergence among our top candidates: (rank, logit gap to our top-1).
    ref_rank_gap: Option<(usize, f32)>,
    agree: usize,
    min_gap: f32,
    min_gap_at: usize,
}

/// Token `k` agrees while `decode(ours[..=k])` is a prefix of the reference
/// text (steps whose text ends in an incomplete UTF-8 sequence are judged at
/// the next clean step; the divergence is then put right after the last
/// clean agreeing step).
fn agreement(r: &Real, steps: &[Step], reference: &str) -> Agreement {
    let ids: Vec<u32> = steps.iter().map(|s| s.id).collect();
    let mut last_ok: Option<usize> = None;
    let mut div = None;
    for k in 0..ids.len() {
        let t = r.decode(&ids[..=k]);
        if t.contains('\u{FFFD}') {
            continue;
        }
        if reference.starts_with(&t) {
            last_ok = Some(k);
        } else {
            div = Some(last_ok.map_or(0, |k| k + 1));
            break;
        }
    }
    if div.is_none() && r.decode(&ids) != reference {
        // all prefixes matched but the text is shorter/longer: call the last token divergent
        div = Some(ids.len() - 1);
    }
    let (min_gap_at, min_gap) = steps.iter().enumerate().map(|(i, s)| (i, s.gap)).fold((0, f32::INFINITY), |m, x| if x.1 < m.1 { x } else { m });
    let (gap_at_div, ref_is_our_second, ref_rank_gap) = match div {
        Some(d) => {
            let st = &steps[d];
            // llama.cpp's token: the candidate whose text extends the agreed prefix furthest along the reference
            let mut best: Option<(usize, usize, f32)> = None;
            for (rank, &(cand, logit)) in st.top.iter().enumerate() {
                let mut alt = ids[..d].to_vec();
                alt.push(cand);
                let at = r.decode(&alt);
                if !at.contains('\u{FFFD}') && reference.starts_with(&at) && best.is_none_or(|b| at.len() > b.1) {
                    best = Some((rank, at.len(), st.top[0].1 - logit));
                }
            }
            (Some(st.gap), Some(best.is_some_and(|b| b.0 == 1)), best.map(|b| (b.0, b.2)))
        }
        None => (None, None, None),
    };
    Agreement { first_div: div, gap_at_div, ref_is_our_second, ref_rank_gap, agree: div.unwrap_or(ids.len()), min_gap, min_gap_at }
}

fn report(tag: &str, a: &Agreement, n: usize) -> bool {
    let fd = a.first_div.map_or("none".to_string(), |d| d.to_string());
    let gap = a.gap_at_div.map_or("-".to_string(), |g| format!("{g:.4}"));
    let second = a.ref_is_our_second.map_or("-", |b| if b { "yes" } else { "no" });
    let rank = match (a.first_div, a.ref_rank_gap) {
        (None, _) => "-".to_string(),
        (Some(_), Some((rk, g))) => format!("{}:{g:.4}", rk + 1),
        (Some(_), None) => format!(">{TOP_N}"),
    };
    eprintln!(
        "qwen4_greedy_{tag}: first_div={fd} gap_at_div={gap} ref_is_our_top2={second} ref_rank:gap={rank} agree_tokens={}/{n} min_gap={:.4}@{}",
        a.agree, a.min_gap, a.min_gap_at
    );
    eprintln!("qwen4_{tag}_first_div={fd}");
    eprintln!("qwen4_{tag}_gap_at_div={gap}");
    eprintln!("qwen4_{tag}_agree_tokens={}", a.agree);
    a.first_div.is_none() || a.gap_at_div.is_some_and(|g| g < NEAR_TIE)
}

/// Teacher-forced agreement (informational): llama.cpp's continuation
/// re-tokenized, fed after the prompt; at every step, is llama.cpp's token
/// our top-1, and if not, how far below our top-1 is it (logit gap; `None`
/// = outside our top candidates). Skipped when the re-tokenized text does not
/// round-trip.
fn teacher_forced_report(r: &Real, tag: &str, prompt: &[u32], prompt_text: &str, reference: &str) {
    let full = r.tok.encode(format!("{prompt_text}{reference}").as_str(), false).unwrap().get_ids().to_vec();
    if !full.starts_with(prompt) || r.decode(&full[prompt.len()..]) != reference {
        eprintln!("qwen4_{tag}_tf=skipped (reference does not re-tokenize cleanly after the prompt)");
        return;
    }
    let forced = &full[prompt.len()..];
    let steps = r.teacher_forced(prompt, forced);
    let mut agree = 0;
    let mut worst: Option<f32> = Some(0.0);
    let mut misses = Vec::new();
    for (k, (st, &t)) in steps.iter().zip(forced).enumerate() {
        if st.id == t {
            agree += 1;
            continue;
        }
        let g = st.top.iter().find(|c| c.0 == t).map(|c| st.top[0].1 - c.1);
        worst = match (worst, g) {
            (Some(w), Some(g)) => Some(w.max(g)),
            _ => None,
        };
        misses.push(format!("{k}:{}", g.map_or(format!(">top{TOP_N}"), |g| format!("{g:.3}"))));
    }
    eprintln!("qwen4_{tag}_tf_agree={agree}/{}", forced.len());
    eprintln!("qwen4_{tag}_tf_worst_gap={}", worst.map_or(format!(">top{TOP_N}"), |w| format!("{w:.4}")));
    eprintln!("qwen4_{tag}_tf_misses=[{}]", misses.join(" "));
}

fn machine_note() {
    let up = std::process::Command::new("uptime").output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    eprintln!("qwen4_machine: {up}");
}

// ─── tests ────────────────────────────────────────────────────────────────

/// Load time, RSS and GPU bytes; the PLE table must stay on the host.
#[test]
#[ignore = "real model: CRABINFER_TEST_MODEL (Qwen4-35B-A3B Q4_K_M), Metal"]
fn real_qwen4_load() {
    let Some(r) = real() else { return };
    machine_note();
    let l = &r.load;
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    eprintln!("qwen4_load_s={:.2}", l.load_s);
    eprintln!("qwen4_rss_before_mb={:.0}", mb(l.rss_before));
    eprintln!("qwen4_rss_after_mb={:.0}", mb(l.rss_after));
    eprintln!("qwen4_rss_delta_mb={:.0}", mb(l.rss_after.saturating_sub(l.rss_before)));
    eprintln!("qwen4_gpu_alloc_bytes={}", l.gpu_after);
    eprintln!("qwen4_gpu_alloc_before_bytes={}", l.gpu_before);
    eprintln!("qwen4_gpu_alloc_now_bytes={}", gpu_alloc_bytes(&r.dev));
    let mut kinds = r.model.moe_executor_kinds();
    kinds.dedup();
    eprintln!("qwen4_moe_executor={kinds:?}");
    let c = r.model.qwen4_config();
    assert_eq!((c.n_layers, c.attn_layers.len(), c.experts), (40, 10, 256));
    assert!(l.gpu_after < GPU_LIMIT_BYTES, "GPU allocation {} B >= {GPU_LIMIT_BYTES} B: is the PLE table on the device?", l.gpu_after);
}

/// Per-node stats on "The capital of France is" vs llama-eval-callback.
#[test]
#[ignore = "real model: CRABINFER_TEST_MODEL (Qwen4-35B-A3B Q4_K_M), Metal"]
fn real_qwen4_layers_vs_llamacpp() {
    let Some(r) = real() else { return };
    machine_note();
    let golden: serde_json::Value = serde_json::from_str(&read_golden("evalcb_summary.json")).unwrap();
    let gnodes = golden["nodes"].as_array().unwrap();
    // graph order
    let names = [
        "model.input_embed",
        "ple_embd",
        "linear_attn_out-0",
        "l_last-0",
        "l_last-1",
        "attn_output-3",
        "l_last-3",
        "l_last-39",
        "result_norm",
        "result_output",
    ];
    let ids = [760u32, 6511, 314, 9338, 369];
    let seq = r.seq();
    r.model.set_capture(Some(names.iter().map(|s| s.to_string()).collect()));
    let logits = r.forward(seq, 0, &ids, &[ids.len() - 1]);
    let stats = r.model.take_capture();
    r.model.set_capture(None);
    r.model.release_sequence(seq);
    let top = top2(&logits[0]);
    eprintln!("qwen4_layers_top1={} ({:?}) gap={:.4}", top.id, r.decode(&[top.id]), top.gap);

    let mut first_fail = None;
    let (mut worst_sum, mut worst_edge) = (0f64, 0f64);
    for name in names {
        let g = gnodes.iter().find(|n| n["name"] == name && n["occurrence"] == 0).unwrap_or_else(|| panic!("{name} not in evalcb_summary.json"));
        let st = stats.iter().find(|s| s.name == name && s.occurrence == 0).unwrap_or_else(|| panic!("{name} was not captured"));
        let (rel_sum, edge_abs, edge_max, ok) = compare(g, st);
        worst_sum = worst_sum.max(rel_sum);
        worst_edge = worst_edge.max(edge_abs / edge_max.max(1e-30));
        eprintln!(
            "  {} {name}: sum ours {:.6} ref {:.6} rel {rel_sum:.2e}; edge max|d| {edge_abs:.4e} (max|ref| {edge_max:.4}, rel {:.2e})",
            if ok { "ok  " } else { "FAIL" },
            st.sum,
            g["sum"].as_f64().unwrap(),
            edge_abs / edge_max.max(1e-30)
        );
        eprintln!("qwen4_node_{}_rel_sum={rel_sum:.3e}", name.replace('.', "_"));
        eprintln!("qwen4_node_{}_rel_edge={:.3e}", name.replace('.', "_"), edge_abs / edge_max.max(1e-30));
        if !ok && first_fail.is_none() {
            first_fail = Some(name);
        }
    }
    eprintln!("qwen4_layers_worst_rel_sum={worst_sum:.3e}");
    eprintln!("qwen4_layers_worst_rel_edge={worst_edge:.3e}");
    assert!(first_fail.is_none(), "first failing node in graph order: {}", first_fail.unwrap());
}

/// (rel sum diff, max abs edge diff, max |ref edge|, pass).
/// The relative sum uses `max(|ref sum|, 1e-2 * sqrt(numel))` as the
/// denominator so sums that cancel to ~0 are judged on the elements' scale.
fn compare(g: &serde_json::Value, st: &NodeStat) -> (f64, f64, f64, bool) {
    let shape: Vec<usize> = g["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let sq = |s: &[usize]| s.iter().copied().filter(|&d| d != 1).collect::<Vec<_>>();
    assert_eq!(sq(&shape), sq(&st.shape), "{}: shape {:?} vs ref {shape:?}", st.name, st.shape);
    let numel: usize = shape.iter().product();
    let gsum = g["sum"].as_f64().unwrap();
    let rel_sum = (st.sum - gsum).abs() / gsum.abs().max(1e-2 * (numel as f64).sqrt());
    let (ne0, ne1, ne2) = (shape[0], shape[1], shape[2]);
    let (mut dmax, mut gmax) = (0f64, 0f64);
    for (row, ix) in g["rows"].as_array().unwrap().iter().zip(g["row_index"].as_array().unwrap()) {
        let ix: Vec<usize> = ix.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let off = ((ix[0] * ne2 + ix[1]) * ne1 + ix[2]) * ne0;
        let ours = &st.values[off..off + ne0];
        let parts = row.as_array().unwrap();
        let head = parts[0].as_array().unwrap();
        let tail = parts[1].as_array().unwrap();
        let pairs = head.iter().enumerate().map(|(k, v)| (k, v)).chain(tail.iter().enumerate().map(|(k, v)| (ne0 - tail.len() + k, v)));
        for (k, v) in pairs {
            let gv = v.as_f64().unwrap();
            dmax = dmax.max((ours[k] as f64 - gv).abs());
            gmax = gmax.max(gv.abs());
        }
    }
    let ok = rel_sum < NODE_REL && dmax < NODE_REL * gmax;
    (rel_sum, dmax, gmax, ok)
}

/// The 3 gate prompts x 64 greedy tokens vs llama-simple.
#[test]
#[ignore = "real model: CRABINFER_TEST_MODEL (Qwen4-35B-A3B Q4_K_M), Metal"]
fn real_qwen4_greedy_vs_llamacpp() {
    let Some(r) = real() else { return };
    machine_note();
    let p = prompts();
    let mut bad = Vec::new();
    for e in p["prompts"].as_array().unwrap().iter().filter(|e| e["name"] != "long") {
        let name = e["name"].as_str().unwrap();
        let text = e["text"].as_str().unwrap();
        let ids: Vec<u32> = e["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(r.tok.encode(text, false).unwrap().get_ids(), ids.as_slice(), "{name}: tokenizer.json ids differ from llama-tokenize");
        let n = e["n_predict"].as_u64().unwrap() as usize;
        let reference = ref_continuation(e["ref"].as_str().unwrap(), text);
        let t0 = Instant::now();
        let steps = r.greedy(&ids, n);
        let dt = t0.elapsed().as_secs_f64();
        let ours: Vec<u32> = steps.iter().map(|s| s.id).collect();
        let a = agreement(r, &steps, &reference);
        eprintln!("  {name} ours: {:?}", r.decode(&ours));
        if a.first_div.is_some() {
            eprintln!("  {name} ref : {reference:?}");
        }
        eprintln!("qwen4_{name}_wall_s={dt:.2} (prefill + {} decodes, not a benchmark)", n - 1);
        if !report(name, &a, n) {
            bad.push(name.to_string());
        }
        teacher_forced_report(r, name, &ids, text, &reference);
    }
    assert!(bad.is_empty(), "greedy diverges from llama.cpp at a non-tie step: {bad:?}");
}

/// The 2,704-token prompt (QSA selection active) x 32 greedy tokens.
#[test]
#[ignore = "real model: CRABINFER_TEST_MODEL (Qwen4-35B-A3B Q4_K_M), Metal"]
fn real_qwen4_long_context_vs_llamacpp() {
    use sha2::{Digest, Sha256};
    let Some(r) = real() else { return };
    machine_note();
    let p = prompts();
    let e = p["prompts"].as_array().unwrap().iter().find(|e| e["name"] == "long").expect("prompts.json has no long entry").clone();
    let text = read_golden(e["text_file"].as_str().unwrap());
    let text = text.strip_suffix('\n').unwrap_or(&text).to_string();
    let ids = r.tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    let joined = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let sha = format!("{:x}", Sha256::digest(joined.as_bytes()));
    assert_eq!(ids.len() as u64, e["n_tokens"].as_u64().unwrap(), "long prompt token count differs from llama-tokenize");
    assert_eq!(sha, e["ids_sha256"].as_str().unwrap(), "long prompt ids differ from llama-tokenize");
    let n = e["n_predict"].as_u64().unwrap() as usize;
    let reference = ref_continuation(e["ref"].as_str().unwrap(), &text);
    let bound = r.model.qwen4_config().indexer_top_k + 3;
    assert!(ids.len() > bound + 512, "{} tokens is not past the QSA dense bound", ids.len());

    qwen4_qsa::trace::start();
    let t0 = Instant::now();
    let steps = r.greedy(&ids, n);
    let dt = t0.elapsed().as_secs_f64();
    let tr = qwen4_qsa::trace::take();
    let calls = tr.len();
    let decode_calls = tr.iter().filter(|t| t.positions.len() == 1).count();
    // decode rows see > top_k/4 complete blocks: each must pick exactly top_k/4
    let k_blocks = r.model.qwen4_config().indexer_top_k / r.model.qwen4_config().qsa_block();
    let full_topk = tr.iter().filter(|t| t.positions.len() == 1 && t.blocks.len() == 1 && t.blocks[0].len() == k_blocks).count();
    eprintln!("qwen4_long_tokens={}", ids.len());
    eprintln!("qwen4_long_qsa_calls={calls}");
    eprintln!("qwen4_long_qsa_decode_calls={decode_calls}");
    eprintln!("qwen4_long_qsa_full_topk_calls={full_topk}");
    eprintln!("qwen4_long_wall_s={dt:.2} (prefill {} + {} decodes, not a benchmark)", ids.len(), n - 1);
    let attn_layers = r.model.qwen4_config().attn_layers.len();
    // prefill (1 call per attention layer) + every decode step
    assert_eq!(calls, attn_layers * n, "the QSA selection path did not run on every attention layer and step");
    assert_eq!(decode_calls, attn_layers * (n - 1));
    assert_eq!(full_topk, decode_calls, "some QSA decode call did not select top_k/4 blocks");

    let ours: Vec<u32> = steps.iter().map(|s| s.id).collect();
    let a = agreement(r, &steps, &reference);
    eprintln!("  long ours: {:?}", r.decode(&ours));
    if a.first_div.is_some() {
        eprintln!("  long ref : {reference:?}");
    }
    let ok = report("long", &a, n);
    teacher_forced_report(r, "long", &ids, &text, &reference);
    assert!(ok, "long-context greedy diverges from llama.cpp at a non-tie step");
}
