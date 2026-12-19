//! Prompts that do not fit `max_model_len` are rejected with HTTP 400 on every
//! generation endpoint (vLLM behavior), instead of being served past the
//! context window. Synthetic tiny-MoE fixture (character-level tokenizer, so
//! one character is one token), CPU, in-process router.

mod common;

use axum::http::StatusCode;
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use serde_json::json;

use common::{post_json, spec_state};

const MAX_LEN: usize = 64;

fn state(dir: &std::path::Path, max_model_len: Option<usize>) -> std::sync::Arc<crabinfer_server::state::AppState> {
    write_tiny_moe(dir).expect("write fixture");
    spec_state(dir, |c| c.max_model_len = max_model_len)
}

fn assert_too_long(status: StatusCode, body: &serde_json::Value, max: usize, what: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{what}: body {body}");
    let msg = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        msg.contains(&format!("maximum context length is {max} tokens")) && msg.contains("input tokens"),
        "{what}: unexpected message {msg:?}"
    );
}

#[tokio::test]
async fn overlong_prompt_is_400_on_all_endpoints() {
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path(), Some(MAX_LEN));
    let long = "abcdefgh".repeat(20); // 160 characters = 160 tokens > 64

    let (s, b) = post_json(&st, "/v1/completions", json!({"model": "x", "prompt": long, "max_tokens": 4})).await;
    assert_too_long(s, &b, MAX_LEN, "/v1/completions");
    let n: usize = b["error"]["message"].as_str().unwrap().split("has ").nth(1).unwrap()
        .split(' ').next().unwrap().parse().unwrap();
    assert_eq!(n, long.len(), "reported input token count");

    for stream in [false, true] {
        let (s, b) = post_json(
            &st,
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role": "user", "content": long}], "max_tokens": 4, "stream": stream}),
        )
        .await;
        assert_too_long(s, &b, MAX_LEN, &format!("/v1/chat/completions stream={stream}"));

        let (s, b) = post_json(
            &st,
            "/v1/messages",
            json!({"model": "x", "max_tokens": 4, "stream": stream, "messages": [{"role": "user", "content": long}]}),
        )
        .await;
        assert_too_long(s, &b, MAX_LEN, &format!("/v1/messages stream={stream}"));
    }

    // A prompt of exactly max_model_len tokens leaves no room to generate.
    let exact = "a".repeat(MAX_LEN);
    let (s, b) = post_json(&st, "/v1/completions", json!({"model": "x", "prompt": exact, "max_tokens": 1})).await;
    assert_too_long(s, &b, MAX_LEN, "prompt == max_model_len");

    // The server keeps serving afterwards.
    let (s, b) = post_json(&st, "/v1/completions", json!({"model": "x", "prompt": "hello", "max_tokens": 2, "temperature": 0})).await;
    assert_eq!(s, StatusCode::OK, "short prompt after rejections: {b}");
}

#[tokio::test]
async fn generation_is_clamped_to_the_context_window() {
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path(), Some(MAX_LEN));
    let prompt = "a".repeat(MAX_LEN - 3);
    let (s, b) = post_json(
        &st,
        "/v1/completions",
        json!({"model": "x", "prompt": prompt, "max_tokens": 50, "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let prompt_tokens = b["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
    let completion_tokens = b["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert_eq!(prompt_tokens, MAX_LEN - 3);
    assert!(prompt_tokens + completion_tokens <= MAX_LEN, "{prompt_tokens} + {completion_tokens} > {MAX_LEN}");
}

/// Without `--max-model-len` the model's own context length (the fixture's
/// max_position_embeddings) is the limit.
#[tokio::test]
async fn default_limit_is_model_context_length() {
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path(), None);
    let max = crabinfer_core::serving::testing::tiny_moe::MAX_POS;
    let long = "x".repeat(max + 10);
    let (s, b) = post_json(&st, "/v1/completions", json!({"model": "x", "prompt": long, "max_tokens": 1})).await;
    assert_too_long(s, &b, max, "default limit");
}

/// `--max-model-len` beyond the model's native context (the RoPE table length)
/// is refused at startup with a clear error, not accepted and then served past
/// the RoPE tables.
#[test]
fn max_model_len_beyond_native_context_refused_at_startup() {
    let dir = tempfile::tempdir().unwrap();
    write_tiny_moe(dir.path()).expect("write fixture");
    let native = crabinfer_core::serving::testing::tiny_moe::MAX_POS;
    let err = match common::try_spec_state(dir.path(), |c| c.max_model_len = Some(4 * native)) {
        Ok(_) => panic!("--max-model-len {} > native {native} was accepted", 4 * native),
        Err(e) => e,
    };
    assert!(
        err.contains(&format!("--max-model-len {}", 4 * native))
            && err.contains(&format!("maximum context length of {native} tokens")),
        "unclear startup error: {err}"
    );
    // The native length itself is fine.
    let st = common::try_spec_state(dir.path(), |c| c.max_model_len = Some(native));
    assert!(st.is_ok(), "native max_model_len refused: {:?}", st.err());
}

/// With YaRN rope_scaling the scaled window (max_position_embeddings, here 8x
/// the original 128) is allowed; one past it is refused.
#[test]
fn max_model_len_with_yarn_allows_scaled_window() {
    use crabinfer_core::serving::testing::tiny_moe::{ds_v2_yarn_params, write_tiny_moe_with, MAX_POS};
    let dir = tempfile::tempdir().unwrap();
    write_tiny_moe_with(dir.path(), &ds_v2_yarn_params()).expect("write yarn fixture");
    let st = common::try_spec_state(dir.path(), |c| c.max_model_len = Some(MAX_POS));
    assert!(st.is_ok(), "YaRN scaled window {MAX_POS} (> original 128) refused: {:?}", st.err());
    let err = common::try_spec_state(dir.path(), |c| c.max_model_len = Some(MAX_POS + 1))
        .err()
        .expect("one past the scaled window must be refused");
    assert!(err.contains(&format!("maximum context length of {MAX_POS} tokens")), "{err}");
}
