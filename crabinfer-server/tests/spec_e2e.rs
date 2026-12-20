//! DRAFT-01 / DRAFT-06 acceptance over HTTP: the draft-model speculation
//! source served through the real router, with its effect observed in
//! `/metrics`.
//!
//! - `draft_model_target_equals_draft`: tiny Llama target == tiny Llama draft
//!   (safetensors directory) with `--spec model` gives greedy completions
//!   identical to `--spec off`, accepts drafts (`accepted/offered >= 0.9`) and
//!   runs verify steps.
//! - `draft_model_vocab_mismatch_rejected`: a draft with a different vocab size
//!   fails `build_state` with a clear error.
//! - `metrics_shape`: the full `crabinfer_spec_*` family is rendered.
//!
//! CPU F32, eager, one worker.

mod common;

use std::collections::HashMap;
use std::path::Path;

use axum::http::StatusCode;
use candle_core::{Device, Tensor};
use common::{complete_greedy, get_text, metric, metric_sum, spec_state, try_spec_state};
use crabinfer_core::serving::testing::tiny_llama::{write_tiny_llama, VOCAB};

const PROMPT: &str = "hello world";
const MAX_TOKENS: u32 = 24;

/// Rewrite a tiny Llama checkpoint at `dir` with `extra` more vocab rows
/// (embedding + lm_head), and the matching `vocab_size` in config.json.
fn perturb_vocab(dir: &Path, extra: usize) {
    let st = dir.join("model.safetensors");
    let mut w: HashMap<String, Tensor> = candle_core::safetensors::load(&st, &Device::Cpu).unwrap();
    for name in ["model.embed_tokens.weight", "lm_head.weight"] {
        let t = w.remove(name).unwrap();
        let hidden = t.dim(1).unwrap();
        let pad = Tensor::zeros((extra, hidden), t.dtype(), &Device::Cpu).unwrap();
        w.insert(name.to_string(), Tensor::cat(&[&t, &pad], 0).unwrap());
    }
    candle_core::safetensors::save(&w, &st).unwrap();
    let cfg_path = dir.join("config.json");
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    cfg["vocab_size"] = serde_json::json!(VOCAB + extra);
    std::fs::write(&cfg_path, cfg.to_string()).unwrap();
}

// covers: DRAFT-01, DRAFT-06
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn draft_model_target_equals_draft() {
    let target = tempfile::tempdir().unwrap();
    let draft = tempfile::tempdir().unwrap();
    write_tiny_llama(target.path()).unwrap();
    write_tiny_llama(draft.path()).unwrap();

    // Reference: speculation off.
    let off = spec_state(target.path(), |c| c.spec = Some("off".to_string()));
    let off_text = complete_greedy(&off, PROMPT, MAX_TOKENS).await;
    let (_, off_metrics) = get_text(&off, "/metrics").await;
    assert_eq!(metric(&off_metrics, "crabinfer_spec_verify_steps_total"), 0.0);
    drop(off);

    // Draft model source (the default when --draft-model is set; pass it
    // explicitly as well).
    let draft_path = draft.path().to_string_lossy().to_string();
    let spec = spec_state(target.path(), |c| {
        c.draft_model_path = Some(draft_path.clone());
        c.spec = Some("model".to_string());
        c.num_draft_tokens = 3;
    });
    let spec_text = complete_greedy(&spec, PROMPT, MAX_TOKENS).await;
    assert!(!off_text.is_empty(), "empty reference completion");
    assert_eq!(spec_text, off_text, "spec model output differs from spec off");

    let (status, text) = get_text(&spec, "/metrics").await;
    assert_eq!(status, StatusCode::OK);
    let offered = metric(&text, r#"crabinfer_spec_draft_tokens_offered_total{source="model"}"#);
    let accepted = metric(&text, r#"crabinfer_spec_draft_tokens_accepted_total{source="model"}"#);
    let verify = metric(&text, "crabinfer_spec_verify_steps_total");
    eprintln!("spec model: text={spec_text:?} offered={offered} accepted={accepted} verify_steps={verify}");
    assert!(accepted > 0.0, "no accepted model drafts\n{text}");
    assert!(accepted / offered >= 0.9, "acceptance {accepted}/{offered}\n{text}");
    assert!(verify > 0.0, "no verify steps\n{text}");
    // Only the model source moved.
    assert_eq!(metric_sum(&text, "crabinfer_spec_draft_tokens_offered_total"), offered);

    // Default rule: --draft-model without --spec resolves to the model source.
    drop(spec);
    let default = spec_state(target.path(), |c| {
        c.draft_model_path = Some(draft_path.clone());
        c.num_draft_tokens = 3;
    });
    assert_eq!(complete_greedy(&default, PROMPT, MAX_TOKENS).await, off_text);
    let (_, text) = get_text(&default, "/metrics").await;
    assert!(metric(&text, r#"crabinfer_spec_draft_tokens_accepted_total{source="model"}"#) > 0.0);
}

// covers: DRAFT-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn draft_model_vocab_mismatch_rejected() {
    let target = tempfile::tempdir().unwrap();
    let draft = tempfile::tempdir().unwrap();
    write_tiny_llama(target.path()).unwrap();
    write_tiny_llama(draft.path()).unwrap();
    perturb_vocab(draft.path(), 8);

    let draft_path = draft.path().to_string_lossy().to_string();
    let err = match try_spec_state(target.path(), |c| {
        c.draft_model_path = Some(draft_path);
        c.spec = Some("model".to_string());
    }) {
        Ok(_) => panic!("vocab mismatch was accepted"),
        Err(e) => e,
    };
    assert!(err.contains("vocab"), "unclear error: {err}");
    assert!(err.contains(&VOCAB.to_string()) && err.contains(&(VOCAB + 8).to_string()), "{err}");
}

// covers: DRAFT-01
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn spec_model_without_draft_rejected() {
    let target = tempfile::tempdir().unwrap();
    write_tiny_llama(target.path()).unwrap();
    let err = match try_spec_state(target.path(), |c| c.spec = Some("model".to_string())) {
        Ok(_) => panic!("--spec model without --draft-model was accepted"),
        Err(e) => e,
    };
    assert!(err.contains("--draft-model"), "{err}");
}

// covers: DRAFT-06
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metrics_shape() {
    let target = tempfile::tempdir().unwrap();
    write_tiny_llama(target.path()).unwrap();
    let state = spec_state(target.path(), |_| {});
    let (status, text) = get_text(&state, "/metrics").await;
    assert_eq!(status, StatusCode::OK);

    assert!(text.contains("# TYPE crabinfer_spec_draft_tokens_offered_total counter"), "{text}");
    for family in [
        "crabinfer_spec_drafts_total",
        "crabinfer_spec_draft_tokens_offered_total",
        "crabinfer_spec_draft_tokens_accepted_total",
        "crabinfer_spec_emitted_tokens_total",
        "crabinfer_spec_draft_seconds_total",
    ] {
        for source in ["ngram", "mtp", "model"] {
            let series = format!("{family}{{source=\"{source}\"}}");
            assert_eq!(metric(&text, &series), 0.0, "{series}");
        }
    }
    assert_eq!(metric(&text, "crabinfer_spec_verify_steps_total"), 0.0);
    assert_eq!(metric(&text, "crabinfer_spec_verify_seconds_total"), 0.0);
    for reason in ["guided_unsupported", "sampling", "logprobs", "lookahead_alloc", "batch_cap"] {
        metric(&text, &format!("crabinfer_spec_skipped_total{{reason=\"{reason}\"}}"));
    }
    for to in ["none", "ngram", "mtp", "model"] {
        metric(&text, &format!("crabinfer_spec_source_switches_total{{to=\"{to}\"}}"));
    }
    assert!(text.contains("\ncrabinfer_spec_mtp_enabled 0\n"), "{text}");
}

// ─── N-gram source (15-03) ───────────────────────────────────────────────

/// DRAFT-02: n-gram drafts are accepted through the server on a repetitive
/// prompt (tiny MiMo BigramIdentity target: its greedy continuation cycles),
/// with greedy output identical to spec off.
// covers: DRAFT-02
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ngram_accepts_on_repetition() {
    use crabinfer_core::serving::testing::tiny_mimo::{write_tiny_mimo, TinyMimoVariant};
    let target = tempfile::tempdir().unwrap();
    write_tiny_mimo(target.path(), TinyMimoVariant::BigramIdentity).unwrap();
    let prompt = "abcdefghijkl".repeat(6);
    const N: u32 = 48;

    let off = spec_state(target.path(), |c| c.spec = Some("off".to_string()));
    let off_text = complete_greedy(&off, &prompt, N).await;
    drop(off);

    let spec = spec_state(target.path(), |c| {
        c.spec = Some("ngram".to_string());
        c.num_draft_tokens = 5;
    });
    let spec_text = complete_greedy(&spec, &prompt, N).await;
    assert!(!off_text.is_empty(), "empty reference completion");
    assert_eq!(spec_text, off_text, "spec ngram output differs from spec off");

    let (_, text) = get_text(&spec, "/metrics").await;
    let offered = metric(&text, r#"crabinfer_spec_draft_tokens_offered_total{source="ngram"}"#);
    let accepted = metric(&text, r#"crabinfer_spec_draft_tokens_accepted_total{source="ngram"}"#);
    let emitted = metric(&text, r#"crabinfer_spec_emitted_tokens_total{source="ngram"}"#);
    let verify = metric(&text, "crabinfer_spec_verify_steps_total");
    eprintln!("spec ngram: offered={offered} accepted={accepted} emitted={emitted} verify_steps={verify}");
    assert!(accepted > 0.0, "no accepted ngram drafts\n{text}");
    assert!(offered >= accepted);
    assert!(emitted > verify, "ngram must emit more than one token per verify step on average");
    assert_eq!(metric(&text, r#"crabinfer_spec_draft_tokens_offered_total{source="model"}"#), 0.0);
}

// ─── MTP source (15-03) ──────────────────────────────────────────────────

/// DRAFT-03 (CI): tiny MiMo BigramIdentity's MTP layer predicts the target's
/// next token, so `--spec mtp` accepts > 90% through the server, with greedy
/// output identical to spec off and `crabinfer_spec_mtp_enabled` 1.
// covers: DRAFT-03, DRAFT-06
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mtp_identity_accepts_http() {
    use crabinfer_core::serving::testing::tiny_mimo::{write_tiny_mimo, TinyMimoVariant};
    let target = tempfile::tempdir().unwrap();
    write_tiny_mimo(target.path(), TinyMimoVariant::BigramIdentity).unwrap();
    let prompt = "the quick brown fox";
    const N: u32 = 32;

    let off = spec_state(target.path(), |c| c.spec = Some("off".to_string()));
    let off_text = complete_greedy(&off, prompt, N).await;
    let (_, off_metrics) = get_text(&off, "/metrics").await;
    assert_eq!(metric(&off_metrics, "crabinfer_spec_mtp_enabled"), 0.0);
    drop(off);

    let spec = spec_state(target.path(), |c| c.spec = Some("mtp".to_string()));
    let spec_text = complete_greedy(&spec, prompt, N).await;
    assert!(!off_text.is_empty(), "empty reference completion");
    assert_eq!(spec_text, off_text, "spec mtp output differs from spec off");

    let (_, text) = get_text(&spec, "/metrics").await;
    let offered = metric(&text, r#"crabinfer_spec_draft_tokens_offered_total{source="mtp"}"#);
    let accepted = metric(&text, r#"crabinfer_spec_draft_tokens_accepted_total{source="mtp"}"#);
    let verify = metric(&text, "crabinfer_spec_verify_steps_total");
    eprintln!("spec mtp: offered={offered} accepted={accepted} verify_steps={verify}");
    assert!(offered > 0.0, "no MTP drafts offered\n{text}");
    assert!(accepted / offered > 0.9, "MTP acceptance {accepted}/{offered}\n{text}");
    assert_eq!(metric(&text, "crabinfer_spec_mtp_enabled"), 1.0);
}
