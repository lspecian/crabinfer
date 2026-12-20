//! Request timeout (`--request-timeout-secs`): a request still generating at
//! the deadline must not look like a normal `length` finish. Non-streaming
//! endpoints answer HTTP 504 with an OpenAI-style error (token counts
//! included); streams end with an error event; the engine-side sequence is
//! cancelled. Synthetic tiny-MoE fixture, CPU, in-process router.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use serde_json::{json, Value};

use common::{post_json, spec_state};

/// Fixture state with the given per-request timeout (`None` = no timeout).
/// Sub-second deadlines are set on the state directly (the CLI takes whole
/// seconds) so the tests are deterministic: a 1 ms deadline expires before
/// the engine thread can prefill and return the first token.
fn state(dir: &std::path::Path, timeout: Option<Duration>) -> Arc<AppState> {
    write_tiny_moe(dir).expect("write fixture");
    let mut st = spec_state(dir, |c| c.max_model_len = Some(256));
    Arc::get_mut(&mut st).expect("fresh state is uniquely owned").request_timeout = timeout;
    st
}

const TIGHT: Duration = Duration::from_millis(1);

/// The engine must drop the timed-out sequence (no generation after the
/// client got its answer).
async fn assert_engine_idle(st: &Arc<AppState>, what: &str) {
    let lease = st.slot.as_ref().unwrap().current_for_test().expect("loaded");
    let engine = &lease.pool;
    let t0 = Instant::now();
    while engine.in_flight_count() != 0 {
        assert!(t0.elapsed() < Duration::from_secs(10), "{what}: engine still has {} in-flight requests", engine.in_flight_count());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn assert_timeout_body(status: StatusCode, body: &Value, what: &str) {
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{what}: body {body}");
    let err = &body["error"];
    assert_eq!(err["type"], "timeout", "{what}: {body}");
    assert_eq!(err["code"], 504, "{what}: {body}");
    assert!(err["completion_tokens"].is_u64(), "{what}: completion_tokens missing: {body}");
    assert!(err["prompt_tokens"].as_u64().unwrap_or(0) > 0, "{what}: prompt_tokens missing: {body}");
    assert!(err["message"].as_str().unwrap_or("").contains("timed out"), "{what}: {body}");
    assert!(body.get("choices").is_none(), "{what}: a timeout must not return a completion: {body}");
}

fn chat(stream: bool) -> Value {
    json!({"model": "x", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 64, "temperature": 0, "stream": stream})
}

#[tokio::test]
async fn non_streaming_timeout_is_504_not_length() {
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path(), Some(TIGHT));

    let (s, b) = post_json(&st, "/v1/chat/completions", chat(false)).await;
    assert_timeout_body(s, &b, "/v1/chat/completions");
    assert_engine_idle(&st, "/v1/chat/completions").await;

    let (s, b) = post_json(&st, "/v1/completions", json!({"model": "x", "prompt": "hello there", "max_tokens": 64, "temperature": 0})).await;
    assert_timeout_body(s, &b, "/v1/completions");
    assert_engine_idle(&st, "/v1/completions").await;

    let (s, b) = post_json(
        &st,
        "/v1/guided/completions",
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "temperature": 0,
               "constraint": {"type": "regex", "pattern": "[a-z ]+"}}),
    )
    .await;
    assert_timeout_body(s, &b, "/v1/guided/completions");
    assert_engine_idle(&st, "/v1/guided/completions").await;

    let (s, b) = post_json(
        &st,
        "/v1/messages",
        json!({"model": "x", "max_tokens": 64, "temperature": 0, "messages": [{"role": "user", "content": "hello there"}]}),
    )
    .await;
    assert_timeout_body(s, &b, "/v1/messages");
    assert_engine_idle(&st, "/v1/messages").await;
}

/// SSE `data:` payloads of a raw event-stream body.
fn sse_data(raw: &str) -> Vec<String> {
    raw.lines().filter_map(|l| l.strip_prefix("data: ").or_else(|| l.strip_prefix("data:"))).map(|s| s.trim().to_string()).collect()
}

#[tokio::test]
async fn streaming_timeout_ends_with_error_event() {
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path(), Some(TIGHT));

    for (path, body) in [
        ("/v1/chat/completions", chat(true)),
        (
            "/v1/guided/completions",
            json!({"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "temperature": 0, "stream": true,
                   "constraint": {"type": "regex", "pattern": "[a-z ]+"}}),
        ),
    ] {
        let (s, b) = post_json(&st, path, body).await;
        assert_eq!(s, StatusCode::OK, "{path}: stream starts before the deadline");
        let raw = b["raw"].as_str().unwrap_or_default();
        let data = sse_data(raw);
        assert!(!raw.contains("\"finish_reason\":\"length\""), "{path}: timeout reported as length:\n{raw}");
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{path}: stream must still terminate:\n{raw}");
        let err: Value = data
            .iter()
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("error").is_some())
            .unwrap_or_else(|| panic!("{path}: no error event:\n{raw}"));
        assert_eq!(err["error"]["type"], "timeout", "{path}: {err}");
        assert_eq!(err["error"]["code"], 504, "{path}: {err}");
        assert!(err["error"]["completion_tokens"].is_u64(), "{path}: {err}");
        assert_engine_idle(&st, path).await;
    }

    // Anthropic: `event: error` with an Anthropic error object.
    let (s, b) = post_json(
        &st,
        "/v1/messages",
        json!({"model": "x", "max_tokens": 64, "temperature": 0, "stream": true, "messages": [{"role": "user", "content": "hello there"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let raw = b["raw"].as_str().unwrap_or_default();
    assert!(raw.contains("event: error"), "/v1/messages stream: no error event:\n{raw}");
    let err: Value = sse_data(raw)
        .iter()
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find(|v| v["type"] == "error")
        .unwrap_or_else(|| panic!("/v1/messages: no error payload:\n{raw}"));
    assert_eq!(err["error"]["type"], "timeout_error", "{err}");
    assert!(!raw.contains("\"stop_reason\":\"max_tokens\""), "/v1/messages: timeout reported as max_tokens:\n{raw}");
    assert_engine_idle(&st, "/v1/messages stream").await;
}

/// `--request-timeout-secs 0`: no deadline, requests complete normally.
#[tokio::test]
async fn zero_timeout_means_no_timeout() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_moe(dir.path()).expect("write fixture");
    let st = spec_state(dir.path(), |c| {
        c.max_model_len = Some(256);
        c.request_timeout_secs = 0;
    });
    assert_eq!(st.request_timeout, None);
    let (s, b) = post_json(&st, "/v1/chat/completions", chat(false)).await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let fr = b["choices"][0]["finish_reason"].as_str().unwrap_or_default();
    assert!(fr == "stop" || fr == "length", "{b}");

    // Default config keeps the 120 s timeout.
    let dir2 = tempfile::tempdir().unwrap();
    write_tiny_moe(dir2.path()).expect("write fixture");
    let st2 = spec_state(dir2.path(), |_| {});
    assert_eq!(st2.request_timeout, Some(Duration::from_secs(120)));
}
