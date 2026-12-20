//! DRAFT-05 / DRAFT-06 over HTTP: the adaptive `--spec auto` selector (the
//! default) served through the real router, observed in `/metrics`.
//!
//! - `adaptive_switches`: tiny MiMo BigramIdentity has MTP and n-gram. One
//!   greedy request with a non-repetitive prompt starts on MTP (n-gram has no
//!   match, so its free shadow gives no estimate yet). Once the greedy output
//!   cycles, the shadow sees n-gram win and the selector switches to it in the
//!   middle of the request. Output equals `--spec off`.
//! - `auto_without_draft_sources_is_harmless`: tiny Llama (no MTP, no draft
//!   model) under the default spec mode equals `--spec off`.
//! - `sampled_requests_bypass`: a temperature 0.8 request under auto is
//!   counted as `skipped{reason="sampling"}` and succeeds.
//!
//! CPU F32, eager, one worker.

mod common;

use axum::http::StatusCode;
use common::{complete_greedy, get_text, metric, post_json, spec_state};
use crabinfer_core::serving::testing::tiny_llama::write_tiny_llama;
use crabinfer_core::serving::testing::tiny_mimo::{write_tiny_mimo, TinyMimoVariant};
use serde_json::json;

const SOURCES: [&str; 3] = ["ngram", "mtp", "model"];

fn offered(text: &str, source: &str) -> f64 {
    metric(text, &format!(r#"crabinfer_spec_draft_tokens_offered_total{{source="{source}"}}"#))
}

fn accepted(text: &str, source: &str) -> f64 {
    metric(text, &format!(r#"crabinfer_spec_draft_tokens_accepted_total{{source="{source}"}}"#))
}

fn switches(text: &str, to: &str) -> f64 {
    metric(text, &format!(r#"crabinfer_spec_source_switches_total{{to="{to}"}}"#))
}

// covers: DRAFT-05, DRAFT-06
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_switches() {
    let target = tempfile::tempdir().unwrap();
    write_tiny_mimo(target.path(), TinyMimoVariant::BigramIdentity).unwrap();
    let prompt = "the quick brown fox";
    const N: u32 = 96;

    let off = spec_state(target.path(), |c| c.spec = Some("off".to_string()));
    let off_text = complete_greedy(&off, prompt, N).await;
    let (_, off_metrics) = get_text(&off, "/metrics").await;
    assert_eq!(metric(&off_metrics, "crabinfer_spec_verify_steps_total"), 0.0);
    for s in SOURCES {
        assert_eq!(offered(&off_metrics, s), 0.0, "--spec off drafted with {s}");
    }
    drop(off);

    let auto = spec_state(target.path(), |c| {
        c.spec = Some("auto".to_string());
        c.spec_dwell = 2;
    });
    let auto_text = complete_greedy(&auto, prompt, N).await;
    assert!(!off_text.is_empty(), "empty reference completion");
    assert_eq!(auto_text, off_text, "spec auto output differs from spec off");

    let (_, text) = get_text(&auto, "/metrics").await;
    let trace: Vec<String> = ["none", "ngram", "mtp", "model"]
        .iter()
        .map(|t| format!("{t}={}", switches(&text, t)))
        .collect();
    eprintln!(
        "spec auto: mtp offered={} accepted={}, ngram offered={} accepted={}, verify_steps={}, switches_to: {}",
        offered(&text, "mtp"),
        accepted(&text, "mtp"),
        offered(&text, "ngram"),
        accepted(&text, "ngram"),
        metric(&text, "crabinfer_spec_verify_steps_total"),
        trace.join(" ")
    );
    // Both arms offered tokens within the single request...
    assert!(offered(&text, "mtp") > 0.0, "MTP never offered\n{text}");
    assert!(offered(&text, "ngram") > 0.0, "n-gram never offered\n{text}");
    // ...and a mid-request switch TO n-gram was counted (the first pick of a
    // request is never a switch).
    assert!(switches(&text, "ngram") > 0.0, "no switch to n-gram\n{text}");
    assert_eq!(offered(&text, "model"), 0.0);
    assert_eq!(metric(&text, "crabinfer_spec_mtp_enabled"), 1.0);
}

// covers: DRAFT-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auto_without_draft_sources_is_harmless() {
    let target = tempfile::tempdir().unwrap();
    write_tiny_llama(target.path()).unwrap();
    let prompt = "hello world, this is free text";
    const N: u32 = 24;

    let off = spec_state(target.path(), |c| c.spec = Some("off".to_string()));
    let off_text = complete_greedy(&off, prompt, N).await;
    drop(off);

    // Default spec mode (no --spec) is auto.
    let auto = spec_state(target.path(), |c| assert!(c.spec.is_none()));
    let auto_text = complete_greedy(&auto, prompt, N).await;
    assert_eq!(auto_text, off_text, "spec auto output differs from spec off");
    let (_, text) = get_text(&auto, "/metrics").await;
    eprintln!(
        "auto tiny_llama: ngram offered={} accepted={} verify_steps={}",
        offered(&text, "ngram"),
        accepted(&text, "ngram"),
        metric(&text, "crabinfer_spec_verify_steps_total")
    );
    assert_eq!(offered(&text, "mtp"), 0.0);
    assert_eq!(offered(&text, "model"), 0.0);
    assert_eq!(metric(&text, "crabinfer_spec_mtp_enabled"), 0.0);
}

// covers: DRAFT-05
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sampled_requests_bypass() {
    let target = tempfile::tempdir().unwrap();
    write_tiny_mimo(target.path(), TinyMimoVariant::BigramIdentity).unwrap();
    let auto = spec_state(target.path(), |_| {});
    let (status, body) = post_json(
        &auto,
        "/v1/completions",
        json!({ "model": "x", "prompt": "the quick brown fox", "max_tokens": 16, "temperature": 0.8, "seed": 7 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert!(body["choices"][0]["text"].is_string(), "{body}");
    let (_, text) = get_text(&auto, "/metrics").await;
    let skipped = metric(&text, r#"crabinfer_spec_skipped_total{reason="sampling"}"#);
    eprintln!("sampled under auto: skipped{{sampling}}={skipped}");
    assert!(skipped > 0.0, "sampled request not counted as skipped\n{text}");
    for s in SOURCES {
        assert_eq!(offered(&text, s), 0.0, "sampled request drafted with {s}");
    }
}
