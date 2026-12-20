//! DRAFT-04 over HTTP: greedy speculative output == `--spec off` output
//! through the real router.
//!
//! - `greedy_equivalence_http`: tiny MiMo AttnNoisy (random MTP head, so most
//!   drafts are rejected and every step exercises rollback), 5 prompts,
//!   `--spec mtp` vs `--spec off` on /v1/completions.
//! - `guided_json_equivalence_http`: a JSON-schema `response_format` chat
//!   request is speculated (no `guided_unsupported` skips) and identical.
//! - `ngram_equivalence_http`: tiny Llama, `--spec ngram` vs off on 3
//!   repetitive prompts.
//!
//! CPU F32, eager, one worker.

mod common;

use std::sync::Arc;

use axum::http::StatusCode;
use common::{complete_greedy, get_text, metric, post_json, spec_state};
use crabinfer_core::serving::testing::tiny_llama::write_tiny_llama;
use crabinfer_core::serving::testing::tiny_mimo::{write_tiny_mimo, TinyMimoVariant};
use crabinfer_server::state::AppState;
use serde_json::{json, Value};

const PROMPTS: [&str; 5] = [
    "the quick brown fox",
    "hello world",
    "1+1=",
    "abc abc abc abc",
    "lorem ipsum dolor sit amet, consectetur",
];

async fn metrics(state: &Arc<AppState>) -> String {
    let (status, text) = get_text(state, "/metrics").await;
    assert_eq!(status, StatusCode::OK);
    text
}

// covers: DRAFT-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn greedy_equivalence_http() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_mimo(dir.path(), TinyMimoVariant::AttnNoisy).unwrap();
    const N: u32 = 32;

    let off = spec_state(dir.path(), |c| c.spec = Some("off".to_string()));
    let mut want = Vec::new();
    for p in PROMPTS {
        want.push(complete_greedy(&off, p, N).await);
    }
    assert_eq!(metric(&metrics(&off).await, "crabinfer_spec_verify_steps_total"), 0.0);
    drop(off);

    let spec = spec_state(dir.path(), |c| c.spec = Some("mtp".to_string()));
    for (p, w) in PROMPTS.iter().zip(&want) {
        assert!(!w.is_empty(), "empty reference completion for {p:?}");
        let got = complete_greedy(&spec, p, N).await;
        assert_eq!(&got, w, "spec mtp output differs from spec off for {p:?}");
    }
    let text = metrics(&spec).await;
    let verify = metric(&text, "crabinfer_spec_verify_steps_total");
    let offered = metric(&text, r#"crabinfer_spec_draft_tokens_offered_total{source="mtp"}"#);
    let accepted = metric(&text, r#"crabinfer_spec_draft_tokens_accepted_total{source="mtp"}"#);
    eprintln!("noisy mtp: verify_steps={verify} offered={offered} accepted={accepted}");
    assert!(verify > 0.0, "no verify steps\n{text}");
    assert_eq!(metric(&text, "crabinfer_spec_mtp_enabled"), 1.0);
}

fn json_chat_body() -> Value {
    json!({
        "model": "x",
        "messages": [{"role": "user", "content": "give me a"}],
        "max_tokens": 24,
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "obj",
                "schema": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"]
                }
            }
        }
    })
}

async fn chat_content(state: &Arc<AppState>, body: Value) -> String {
    let (status, v) = post_json(state, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "body: {v}");
    v["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("no content: {v}")).to_string()
}

// covers: DRAFT-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn guided_json_equivalence_http() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_mimo(dir.path(), TinyMimoVariant::AttnNoisy).unwrap();

    let off = spec_state(dir.path(), |c| c.spec = Some("off".to_string()));
    let want = chat_content(&off, json_chat_body()).await;
    drop(off);
    assert!(want.starts_with('{'), "guided JSON reference must follow the schema: {want:?}");

    let spec = spec_state(dir.path(), |c| c.spec = Some("mtp".to_string()));
    let got = chat_content(&spec, json_chat_body()).await;
    assert_eq!(got, want, "guided JSON output differs with spec mtp");
    let text = metrics(&spec).await;
    assert_eq!(metric(&text, r#"crabinfer_spec_skipped_total{reason="guided_unsupported"}"#), 0.0);
    let verify = metric(&text, "crabinfer_spec_verify_steps_total");
    eprintln!("guided json: content={got:?} verify_steps={verify}");
    assert!(verify > 0.0, "guided request was not speculated\n{text}");
}

// covers: DRAFT-04
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ngram_equivalence_http() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_llama(dir.path()).unwrap();
    let prompts = ["abcdefgh".repeat(6), "the cat sat. ".repeat(5), "0123 4567 ".repeat(6)];
    const N: u32 = 32;

    let off = spec_state(dir.path(), |c| c.spec = Some("off".to_string()));
    let mut want = Vec::new();
    for p in &prompts {
        want.push(complete_greedy(&off, p, N).await);
    }
    drop(off);

    let spec = spec_state(dir.path(), |c| {
        c.spec = Some("ngram".to_string());
        c.num_draft_tokens = 4;
    });
    for (p, w) in prompts.iter().zip(&want) {
        assert!(!w.is_empty(), "empty reference completion for {p:?}");
        let got = complete_greedy(&spec, p, N).await;
        assert_eq!(&got, w, "spec ngram output differs from spec off for {p:?}");
    }
    let text = metrics(&spec).await;
    let offered = metric(&text, r#"crabinfer_spec_draft_tokens_offered_total{source="ngram"}"#);
    let accepted = metric(&text, r#"crabinfer_spec_draft_tokens_accepted_total{source="ngram"}"#);
    eprintln!("ngram llama: offered={offered} accepted={accepted}");
    assert!(offered > 0.0, "no n-gram drafts offered\n{text}");
}
