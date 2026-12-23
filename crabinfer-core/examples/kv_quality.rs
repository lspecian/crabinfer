//! KV-cache quality harness (phase 13, plan 13-05; KVQ-02 / KVQ-04).
//!
//! Teacher-forced lockstep comparison of KV cache modes on one model. The model
//! is loaded once and one paged KV cache is allocated per mode (the reference
//! plus each candidate). Every step builds its inputs once and runs them against
//! each cache, so all modes see identical tokens, positions, block tables and
//! chunk boundaries; only the KV storage differs.
//!
//! - positions [0, N - decode_tail) are fed as chunked prefill (`--chunk` tokens
//!   per chunk, each later chunk attends to the cached context);
//! - the last `--decode-tail` positions are fed one token at a time (paged decode);
//! - positions >= `--skip` are scored against the next corpus token.
//!
//! Per candidate mode it reports PPL, PPL relative delta, top-1 agreement with
//! the reference argmax, mean KL(ref || mode) in nats and the p99 over scored
//! positions of max_v |dlogit| (informational). Method and thresholds:
//! docs/validation/kv-quality.md.
//!
//! Usage (CUDA):
//!   cargo run --release -p crabinfer-core --no-default-features --features cuda,providers \
//!     --example kv_quality -- --model ~/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf \
//!     --device cuda --dtype f32 --ref fp16 --modes bf16 --n 8192 --out /tmp/crabinfer-kvq/q.json
//!
//! Metal (Apple GPU; BF16 KV is refused on Metal, so the bf16 noise floor is measured
//! with `--device cpu --modes bf16`, see scripts/kv_quality_gate.sh KVQ_NF_SOURCE=cpu):
//!   cargo run --release -p crabinfer-core --features metal,providers --example kv_quality -- \
//!     --model <gguf> --device metal --dtype f32 --ref fp16 --modes int8 --n 8192 --out /tmp/q.json
//!
//! CPU self-check with the synthetic fixture (feature test-fixtures):
//!   cargo run -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures \
//!     --example kv_quality -- --fixture tiny-llama --device cpu --dtype f32 --ref f32 --modes f32 \
//!     --n 200 --chunk 32 --decode-tail 16 --skip 16 --self-check --out /tmp/crabinfer-kvq/selfcheck.json

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Tensor, D};
use crabinfer_core::serving::kernels::{detect_backend, KernelBackend, BLOCK_SIZE};
use crabinfer_core::serving::models::{ForwardContext, ModelRunner};
use crabinfer_core::serving::quantization::{
    KVCacheDType, KvCacheSpec, KvPlanes, KvQuantMode, KvQuantView, QuantizationMethod,
};
use serde_json::{json, Map, Value};

type Res<T> = std::result::Result<T, String>;

/// Rows per statistics tile (bounds the log_softmax temporaries at large vocabularies).
const STAT_TILE: usize = 128;

// ─── Arguments ──────────────────────────────────────────────────────────────

struct Args {
    model: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    device: String,
    dtype: String,
    reference: String,
    modes: Vec<String>,
    n: usize,
    chunk: usize,
    decode_tail: usize,
    skip: usize,
    corpus: Option<PathBuf>,
    out: Option<PathBuf>,
    fixture: Option<String>,
    self_check: bool,
}

fn usage() -> &'static str {
    "kv_quality --model <gguf file | safetensors dir> [--tokenizer tokenizer.json] [--device cuda|metal|cpu]\n\
     \x20          [--dtype f32|bf16|f16] [--ref fp16] [--modes bf16,int8,...] [--n 8192] [--chunk 512]\n\
     \x20          [--decode-tail 256] [--skip 1024] [--corpus FILE] [--out JSON]\n\
     \x20          [--fixture tiny-llama|tiny-llama-h64] [--self-check]\n\
     KV modes: f32 | fp16 | bf16 | int8 | k8v4"
}

fn parse_args() -> Res<Args> {
    let mut a = Args {
        model: None,
        tokenizer: None,
        device: if cfg!(feature = "cuda") {
            "cuda".into()
        } else if cfg!(feature = "metal") {
            "metal".into()
        } else {
            "cpu".into()
        },
        dtype: "f32".into(),
        reference: "fp16".into(),
        modes: vec!["bf16".into()],
        n: 8192,
        chunk: 512,
        decode_tail: 256,
        skip: 1024,
        corpus: None,
        out: None,
        fixture: None,
        self_check: false,
    };
    let mut it = std::env::args().skip(1);
    let val = |it: &mut std::iter::Skip<std::env::Args>, flag: &str| -> Res<String> {
        it.next().ok_or_else(|| format!("{flag} needs a value"))
    };
    let num = |s: String, flag: &str| -> Res<usize> {
        s.parse::<usize>().map_err(|e| format!("{flag}: {e}"))
    };
    while let Some(s) = it.next() {
        match s.as_str() {
            "--model" => a.model = Some(PathBuf::from(val(&mut it, &s)?)),
            "--tokenizer" => a.tokenizer = Some(PathBuf::from(val(&mut it, &s)?)),
            "--device" => a.device = val(&mut it, &s)?,
            "--dtype" => a.dtype = val(&mut it, &s)?,
            "--ref" => a.reference = val(&mut it, &s)?,
            "--modes" => {
                a.modes = val(&mut it, &s)?
                    .split(',')
                    .map(|m| m.trim().to_string())
                    .filter(|m| !m.is_empty())
                    .collect()
            }
            "--n" => a.n = num(val(&mut it, &s)?, &s)?,
            "--chunk" => a.chunk = num(val(&mut it, &s)?, &s)?,
            "--decode-tail" => a.decode_tail = num(val(&mut it, &s)?, &s)?,
            "--skip" => a.skip = num(val(&mut it, &s)?, &s)?,
            "--corpus" => a.corpus = Some(PathBuf::from(val(&mut it, &s)?)),
            "--out" => a.out = Some(PathBuf::from(val(&mut it, &s)?)),
            "--fixture" => a.fixture = Some(val(&mut it, &s)?),
            "--self-check" => a.self_check = true,
            "-h" | "--help" => {
                eprintln!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{}", usage())),
        }
    }
    if a.model.is_none() && a.fixture.is_none() {
        return Err(format!("need --model or --fixture\n{}", usage()));
    }
    if a.chunk == 0 {
        return Err("--chunk must be > 0".into());
    }
    if a.decode_tail >= a.n {
        return Err(format!("--decode-tail ({}) must be < --n ({})", a.decode_tail, a.n));
    }
    if a.skip >= a.n {
        return Err(format!("--skip ({}) must be < --n ({})", a.skip, a.n));
    }
    Ok(a)
}

// ─── Setup ──────────────────────────────────────────────────────────────────

fn select_device(name: &str) -> Res<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                // Same device flavor as the server (dedicated stream, no event tracking).
                crabinfer_core::serving::cuda_graphs::new_capturable_cuda_device(0)
                    .map_err(|e| format!("CUDA device: {e}"))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err("--device cuda needs a build with --features cuda".into())
            }
        }
        "metal" => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).map_err(|e| format!("Metal device: {e}"))
            }
            #[cfg(not(feature = "metal"))]
            {
                Err("--device metal needs a build with --features metal".into())
            }
        }
        other => Err(format!("unknown device {other} (cuda|metal|cpu)")),
    }
}

fn parse_dtype(s: &str) -> Res<DType> {
    match s {
        "f32" | "fp32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" | "fp16" => Ok(DType::F16),
        other => Err(format!("unknown activation dtype {other} (f32|bf16|f16)")),
    }
}

/// KV mode name -> (KVCacheDType, serving dtype handed to KvCacheSpec::new).
/// `f32` is the Auto mode over F32 activations (a full-precision cache).
fn kv_mode(name: &str, act: DType) -> Res<(KVCacheDType, DType)> {
    match name {
        "f32" => Ok((KVCacheDType::Auto, DType::F32)),
        "fp16" | "f16" => Ok((KVCacheDType::F16, act)),
        "bf16" => Ok((KVCacheDType::BF16, act)),
        "int8" => Ok((KVCacheDType::Int8, act)),
        "k8v4" => Ok((KVCacheDType::K8V4, act)),
        other => Err(format!("unknown KV mode {other} (f32|fp16|bf16|int8|k8v4)")),
    }
}

struct Loaded {
    model: Box<dyn ModelRunner>,
    /// Corpus tokens (N + 1: inputs and the target of the last input).
    tokens: Vec<u32>,
    model_label: String,
    /// Token ids of `kv_smooth::CALIB_TEXT` (K smoothing warmup; None for fixtures).
    calib_tokens: Option<Vec<u32>>,
    _tmp: Option<tempfile::TempDir>,
}

fn is_gguf(p: &Path) -> bool {
    p.is_file() && p.extension().map(|e| e == "gguf").unwrap_or(false)
}

fn load_model(path: &Path, device: &Device, act: DType) -> Res<Box<dyn ModelRunner>> {
    if is_gguf(path) {
        if act != DType::F32 {
            return Err(format!("GGUF runners compute in F32; use --dtype f32 (got {act:?})"));
        }
        let mut file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let ct = candle_core::quantized::gguf_file::Content::read(&mut file)
            .map_err(|e| format!("read GGUF {}: {e}", path.display()))?;
        crabinfer_core::serving::models::load_model_from_gguf(ct, &mut file, device, QuantizationMethod::None)
            .map_err(|e| format!("load GGUF: {e}"))
    } else if path.is_dir() {
        // Same loader entry point as the server (Marlin backend is a no-op for dense models).
        let backend: Option<std::sync::Arc<dyn KernelBackend>> =
            if device.is_cuda() { Some(std::sync::Arc::from(detect_backend(Some(device)))) } else { None };
        crabinfer_core::serving::safetensors_loader::load_model_from_safetensors_with_backend(
            path,
            device,
            QuantizationMethod::None,
            backend,
            act,
        )
        .map_err(|e| format!("load safetensors: {e}"))
    } else {
        Err(format!("model path {} is neither a .gguf file nor a directory", path.display()))
    }
}

/// Deterministic corpus: `git ls-files '*.rs' '*.md' ':!:.planning'` of the
/// repository, sorted, concatenated with a newline after each file.
fn default_corpus() -> Res<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(&root)
        .args(["ls-files", "-z", "--", "*.rs", "*.md", ":!:.planning"])
        .output()
        .map_err(|e| format!("git ls-files: {e}"))?;
    if !out.status.success() {
        return Err(format!("git ls-files failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    let mut files: Vec<String> = out
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    files.sort();
    let mut text = String::new();
    for f in files {
        if let Ok(s) = std::fs::read_to_string(root.join(&f)) {
            text.push_str(&s);
            text.push('\n');
        }
    }
    Ok(text)
}

/// Tokenize a growing prefix of the corpus until it yields `need` tokens.
fn corpus_tokens(tok: &tokenizers::Tokenizer, text: &str, need: usize) -> Res<Vec<u32>> {
    let mut bytes = (need * 6).max(4096);
    loop {
        let mut end = bytes.min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let enc = tok.encode(&text[..end], false).map_err(|e| format!("tokenize: {e}"))?;
        let ids = enc.get_ids();
        if ids.len() >= need {
            return Ok(ids[..need].to_vec());
        }
        if end == text.len() {
            return Err(format!("corpus has only {} tokens, need {need}", ids.len()));
        }
        bytes *= 2;
    }
}

fn load(args: &Args, device: &Device, act: DType) -> Res<Loaded> {
    let need = args.n + 1;
    if let Some(fx) = &args.fixture {
        #[cfg(feature = "test-fixtures")]
        {
            use crabinfer_core::serving::testing::tiny_llama;
            // tiny-llama-h64: head 64, the smallest shape k8v4 accepts.
            let spec = match fx.as_str() {
                "tiny-llama" => tiny_llama::TinyLlamaSpec::default(),
                "tiny-llama-h64" => tiny_llama::TinyLlamaSpec::head64(),
                _ => return Err(format!("unknown fixture {fx} (tiny-llama|tiny-llama-h64)")),
            };
            let tmp = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
            tiny_llama::write_tiny_llama_with(tmp.path(), &spec).map_err(|e| format!("write fixture: {e}"))?;
            let model = load_model(tmp.path(), device, act)?;
            // Seeded xorshift token stream in [1, VOCAB).
            let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
            let tokens = (0..need)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (1 + s % (tiny_llama::VOCAB as u64 - 1)) as u32
                })
                .collect();
            return Ok(Loaded { model, tokens, model_label: format!("fixture:{fx}"), calib_tokens: None, _tmp: Some(tmp) });
        }
        #[cfg(not(feature = "test-fixtures"))]
        {
            return Err(format!("--fixture {fx} needs --features test-fixtures"));
        }
    }
    let path = args.model.clone().expect("checked in parse_args");
    let tok_path = match &args.tokenizer {
        Some(t) => t.clone(),
        None if path.is_dir() => path.join("tokenizer.json"),
        None => path.parent().unwrap_or(Path::new(".")).join("tokenizer.json"),
    };
    let tok = tokenizers::Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("tokenizer {}: {e}", tok_path.display()))?;
    let text = match &args.corpus {
        Some(c) => std::fs::read_to_string(c).map_err(|e| format!("corpus {}: {e}", c.display()))?,
        None => default_corpus()?,
    };
    let tokens = corpus_tokens(&tok, &text, need)?;
    let model = load_model(&path, device, act)?;
    let calib_tokens = tok
        .encode(crabinfer_core::serving::kv_smooth::CALIB_TEXT, false)
        .map(|e| e.get_ids().to_vec())
        .ok();
    Ok(Loaded { model, tokens, model_label: path.display().to_string(), calib_tokens, _tmp: None })
}

// ─── Lockstep forward ───────────────────────────────────────────────────────

/// One KV cache per mode.
struct ModeCache {
    name: String,
    planes: KvPlanes,
    mode: KvQuantMode,
    /// Static K smoothing planes (13-06b), built exactly as the engine does.
    k_smooth: Vec<Option<Tensor>>,
}

struct StepInputs {
    ids: Tensor,
    positions: Tensor,
    slots: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    start: usize,
    n: usize,
}

fn step_inputs(dev: &Device, tokens: &[u32], start: usize, n: usize, num_blocks: usize) -> Res<StepInputs> {
    let e = |x: candle_core::Error| x.to_string();
    let ids: Vec<i64> = tokens[start..start + n].iter().map(|&t| t as i64).collect();
    let pos: Vec<i64> = (start..start + n).map(|p| p as i64).collect();
    // Identity block table: logical block b is physical block b, so slot == position.
    let slots: Vec<i32> = (start..start + n).map(|p| p as i32).collect();
    let blocks: Vec<i32> = (0..num_blocks as i32).collect();
    Ok(StepInputs {
        ids: Tensor::new(ids.as_slice(), dev).map_err(e)?,
        positions: Tensor::new(pos.as_slice(), dev).map_err(e)?,
        slots: Tensor::new(slots.as_slice(), dev).map_err(e)?,
        block_table: Tensor::new(blocks.as_slice(), dev).map_err(e)?.reshape((1, num_blocks)).map_err(e)?,
        context_lens: Tensor::new(&[(start + n) as i32], dev).map_err(e)?,
        start,
        n,
    })
}

/// The single place a ForwardContext is built; `kv_quant` comes from
/// `cache.planes.scales` (Some for quantized modes).
fn ctx<'a>(
    inp: &'a StepInputs,
    cache: &'a ModeCache,
    qsl: &'a [usize],
    seq_lens: &'a [usize],
    backend: &'a dyn KernelBackend,
) -> ForwardContext<'a> {
    ForwardContext {
        positions: &inp.positions,
        block_table: &inp.block_table,
        slot_mapping: &inp.slots,
        context_lens: &inp.context_lens,
        query_start_loc: qsl,
        seq_lens,
        kv_caches: &cache.planes.caches,
        max_context_len: inp.start + inp.n,
        is_all_decode: inp.n == 1 && inp.start > 0,
        backend,
        kv_quant: cache
            .planes
            .scales
            .as_deref()
            .map(|scales| KvQuantView { mode: cache.mode, scales, k_smooth: &cache.k_smooth }),
        seq_ids: None,
        token_ids: None,
    }
}

fn forward(model: &dyn ModelRunner, backend: &dyn KernelBackend, inp: &StepInputs, cache: &ModeCache) -> Res<Tensor> {
    let qsl = [0, inp.n];
    let seq_lens = [inp.start + inp.n];
    let c = ctx(inp, cache, &qsl, &seq_lens, backend);
    let logits = model.forward(&inp.ids, &c).map_err(|e| format!("forward ({}): {e}", cache.name))?;
    logits.to_dtype(DType::F32).map_err(|e| e.to_string())
}

// ─── Statistics ─────────────────────────────────────────────────────────────

#[derive(Default)]
struct ModeStats {
    nll_sum: f64,
    agree: usize,
    kl_sum: f64,
    max_dlogit: Vec<f32>,
    scored: usize,
}

/// Reference per-position results for the current step (host).
struct RefRows {
    argmax: Vec<u32>,
}

fn rows_stats(
    logits: &Tensor,
    targets: &Tensor,
    rows: std::ops::Range<usize>,
) -> candle_core::Result<(Tensor, Vec<f32>, Vec<u32>)> {
    let l = logits.narrow(0, rows.start, rows.len())?;
    let lsm = candle_nn::ops::log_softmax(&l, D::Minus1)?;
    let t = targets.narrow(0, rows.start, rows.len())?.unsqueeze(1)?;
    let tlp: Vec<f32> = lsm.gather(&t, 1)?.squeeze(1)?.to_vec1()?;
    let am: Vec<u32> = l.argmax(D::Minus1)?.to_vec1()?;
    Ok((lsm, tlp, am))
}

/// Score rows `scored` (indices into the step) of reference logits.
fn score_ref(
    ref_logits: &Tensor,
    targets: &Tensor,
    scored: std::ops::Range<usize>,
    st: &mut ModeStats,
) -> Res<RefRows> {
    let e = |x: candle_core::Error| x.to_string();
    let mut argmax = Vec::with_capacity(scored.len());
    let mut r = scored.start;
    while r < scored.end {
        let t = STAT_TILE.min(scored.end - r);
        let (_, tlp, am) = rows_stats(ref_logits, targets, r..r + t).map_err(e)?;
        st.nll_sum -= tlp.iter().map(|&x| x as f64).sum::<f64>();
        st.scored += t;
        argmax.extend(am);
        r += t;
    }
    Ok(RefRows { argmax })
}

fn score_mode(
    ref_logits: &Tensor,
    logits: &Tensor,
    targets: &Tensor,
    scored: std::ops::Range<usize>,
    rr: &RefRows,
    st: &mut ModeStats,
) -> Res<()> {
    let e = |x: candle_core::Error| x.to_string();
    let mut r = scored.start;
    while r < scored.end {
        let t = STAT_TILE.min(scored.end - r);
        let (lsm, tlp, am) = rows_stats(logits, targets, r..r + t).map_err(e)?;
        let (ref_lsm, _, _) = rows_stats(ref_logits, targets, r..r + t).map_err(e)?;
        let kl: Vec<f32> = (ref_lsm.exp().map_err(e)? * (&ref_lsm - &lsm).map_err(e)?)
            .map_err(e)?
            .sum(D::Minus1)
            .map_err(e)?
            .to_vec1()
            .map_err(e)?;
        let dl: Vec<f32> = (logits.narrow(0, r, t).map_err(e)? - ref_logits.narrow(0, r, t).map_err(e)?)
            .map_err(e)?
            .abs()
            .map_err(e)?
            .max(D::Minus1)
            .map_err(e)?
            .to_vec1()
            .map_err(e)?;
        st.nll_sum -= tlp.iter().map(|&x| x as f64).sum::<f64>();
        st.kl_sum += kl.iter().map(|&x| x as f64).sum::<f64>();
        let base = r - scored.start;
        st.agree += am.iter().enumerate().filter(|(i, a)| **a == rr.argmax[base + i]).count();
        st.max_dlogit.extend(dl);
        st.scored += t;
        r += t;
    }
    Ok(())
}

fn p99(v: &mut [f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() as f64 * 0.99).ceil() as usize).clamp(1, v.len()) - 1;
    v[idx] as f64
}

// ─── Main ───────────────────────────────────────────────────────────────────

fn git_commit() -> String {
    if let Ok(c) = std::env::var("KVQ_GIT_COMMIT") {
        if !c.is_empty() {
            return c;
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn run(args: Args) -> Res<Value> {
    let t0 = Instant::now();
    let act = parse_dtype(&args.dtype)?;
    if args.device == "metal" {
        if let Some(m) = std::iter::once(&args.reference).chain(args.modes.iter()).find(|m| m.as_str() == "bf16") {
            return Err(format!(
                "KV mode {m} is not supported on Metal (BF16 KV is refused there); measure the bf16 \
                 noise floor with --device cpu --modes bf16 (scripts/kv_quality_gate.sh KVQ_NF_SOURCE=cpu)"
            ));
        }
    }
    let device = select_device(&args.device)?;
    // Validate every mode name before loading anything.
    for m in std::iter::once(&args.reference).chain(args.modes.iter()) {
        kv_mode(m, act)?;
    }
    let loaded = load(&args, &device, act)?;
    let model = loaded.model.as_ref();
    let backend = detect_backend(Some(&device));
    let cfg = model.config();
    if args.n > cfg.max_seq_len {
        eprintln!(
            "warning: --n {} exceeds the model's max_seq_len {} (results past it are extrapolation)",
            args.n, cfg.max_seq_len
        );
    }
    let num_blocks = args.n.div_ceil(BLOCK_SIZE);
    let mut caches = Vec::new();
    let mut k_smooth_stats = serde_json::Map::new();
    let smooth_cfg = crabinfer_core::serving::kv_smooth::KSmoothConfig::from_env();
    for name in std::iter::once(&args.reference).chain(args.modes.iter()) {
        let (kv, sd) = kv_mode(name, act)?;
        let spec = KvCacheSpec::new(kv, sd, cfg, model.num_kv_layers(), BLOCK_SIZE)?;
        let planes = spec.allocate(num_blocks, &device).map_err(|e| format!("allocate {name}: {e}"))?;
        eprintln!(
            "kv mode {name}: {:?}, {} layers, {} kv heads, head {}, {} blocks ({:.1} MiB)",
            spec.data_dtype,
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_size,
            num_blocks,
            (spec.bytes_per_block() * num_blocks) as f64 / (1 << 20) as f64
        );
        let (k_smooth, ks_stats) = crabinfer_core::serving::kv_smooth::build_k_smooth(
            model,
            spec.mode,
            model.num_kv_layers(),
            &device,
            &smooth_cfg,
            loaded.calib_tokens.as_deref(),
        )
        .map_err(|e| format!("k smoothing {name}: {e}"))?;
        if spec.mode != KvQuantMode::None {
            eprintln!(
                "kv mode {name}: K smoothing {}/{} layers, source {:?}, alpha {}, max factor {:.1}, {} warmup tokens",
                ks_stats.layers, ks_stats.num_kv_layers, ks_stats.source, ks_stats.alpha, ks_stats.max_factor,
                ks_stats.calib_tokens
            );
            k_smooth_stats.insert(name.clone(), serde_json::to_value(&ks_stats).map_err(|e| e.to_string())?);
        }
        caches.push(ModeCache { name: name.clone(), planes, mode: spec.mode, k_smooth });
    }

    let tokens = &loaded.tokens;
    let n = args.n;
    let prefill_end = n - args.decode_tail;
    let mut steps: Vec<(usize, usize)> = Vec::new();
    let mut s = 0;
    while s < prefill_end {
        let len = args.chunk.min(prefill_end - s);
        steps.push((s, len));
        s += len;
    }
    steps.extend((prefill_end..n).map(|p| (p, 1)));
    if let Some(&(ls, ll)) = steps.iter().filter(|(_, l)| *l > 1).last() {
        if ll <= 16 && ls > 0 {
            eprintln!("note: last prefill chunk is {ll} tokens (<= 16: cuBLAS small-M kernel, see kv-quality.md)");
        }
    }

    let mut ref_stats = ModeStats::default();
    let mut stats: Vec<ModeStats> = (1..caches.len()).map(|_| ModeStats::default()).collect();
    let t_loop = Instant::now();
    for (i, &(start, len)) in steps.iter().enumerate() {
        let inp = step_inputs(&device, tokens, start, len, num_blocks)?;
        let tgt: Vec<u32> = tokens[start + 1..start + len + 1].to_vec();
        let targets = Tensor::new(tgt.as_slice(), &device).map_err(|e| e.to_string())?;
        // Rows of this step whose absolute position is >= skip.
        let first = args.skip.saturating_sub(start).min(len);
        let scored = first..len;
        let ref_logits = forward(model, backend.as_ref(), &inp, &caches[0])?;
        let rr = if scored.is_empty() {
            RefRows { argmax: Vec::new() }
        } else {
            score_ref(&ref_logits, &targets, scored.clone(), &mut ref_stats)?
        };
        for (ci, cache) in caches.iter().enumerate().skip(1) {
            let logits = forward(model, backend.as_ref(), &inp, cache)?;
            if !scored.is_empty() {
                score_mode(&ref_logits, &logits, &targets, scored.clone(), &rr, &mut stats[ci - 1])?;
            }
        }
        if len > 1 || i + 1 == steps.len() || (start + 1 - prefill_end) % 64 == 0 {
            eprintln!(
                "step {}/{} pos {}..{} ({:.1}s)",
                i + 1,
                steps.len(),
                start,
                start + len,
                t_loop.elapsed().as_secs_f64()
            );
        }
    }

    let ref_ppl = (ref_stats.nll_sum / ref_stats.scored.max(1) as f64).exp();
    let mut modes = Map::new();
    for (ci, st) in stats.iter_mut().enumerate() {
        let name = &caches[ci + 1].name;
        let ppl = (st.nll_sum / st.scored.max(1) as f64).exp();
        let entry = json!({
            "ppl": ppl,
            "ppl_rel_delta": ppl / ref_ppl - 1.0,
            "top1_agreement": st.agree as f64 / st.scored.max(1) as f64,
            "mean_kl": st.kl_sum / st.scored.max(1) as f64,
            "p99_abs_dlogit": p99(&mut st.max_dlogit),
            "scored": st.scored,
        });
        eprintln!("{name}: {entry}");
        if args.self_check && *name == args.reference {
            let kl = entry["mean_kl"].as_f64().unwrap();
            let agree = entry["top1_agreement"].as_f64().unwrap();
            let dl = entry["p99_abs_dlogit"].as_f64().unwrap();
            if kl.abs() > 1e-9 || agree != 1.0 || dl != 0.0 || (ppl - ref_ppl).abs() > 1e-12 * ref_ppl {
                return Err(format!(
                    "self-check FAILED for {name}: mean_kl {kl}, top1 {agree}, p99 dlogit {dl}, ppl {ppl} vs {ref_ppl}"
                ));
            }
            eprintln!("self-check {name}: identical to reference (KL 0, agreement 1)");
        }
        modes.insert(name.clone(), entry);
    }
    if args.self_check && !args.modes.iter().any(|m| *m == args.reference) {
        return Err("--self-check needs the reference mode among --modes".into());
    }
    eprintln!("ref {}: ppl {ref_ppl:.4} over {} scored positions", args.reference, ref_stats.scored);

    Ok(json!({
        "model": loaded.model_label,
        "device": args.device,
        "dtype": args.dtype,
        "n": n,
        "chunk": args.chunk,
        "decode_tail": args.decode_tail,
        "skip": args.skip,
        "scored": ref_stats.scored,
        "ref": {"mode": args.reference, "ppl": ref_ppl},
        "modes": Value::Object(modes),
        // Static K smoothing per quantized mode (13-06b): alpha, layers with a plane, max factor.
        "k_smooth": Value::Object(k_smooth_stats),
        // Context/fresh prefill calls that went through FA2 varlen (0 without flash-attn
        // or when the dtypes keep prefill on SDPA, e.g. F32 activations over an F32 cache).
        "fa2_varlen_calls": crabinfer_core::serving::models::attention::FA2_VARLEN_CALLS
            .load(std::sync::atomic::Ordering::Relaxed),
        "git_commit": git_commit(),
        "elapsed_s": t0.elapsed().as_secs_f64(),
    }))
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let out = args.out.clone();
    match run(args) {
        Ok(v) => {
            let s = serde_json::to_string_pretty(&v).unwrap();
            if let Some(p) = out {
                if let Some(d) = p.parent() {
                    let _ = std::fs::create_dir_all(d);
                }
                if let Err(e) = std::fs::write(&p, &s) {
                    eprintln!("write {}: {e}", p.display());
                    std::process::exit(1);
                }
            }
            println!("{s}");
        }
        Err(e) => {
            eprintln!("kv_quality: {e}");
            std::process::exit(1);
        }
    }
}
