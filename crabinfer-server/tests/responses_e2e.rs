//! HTTP acceptance for `POST /v1/responses` (17-06, OPS-08): non-stream and
//! stream contracts, forced tool calls as items, custom tools, stateless
//! refusals, the redacted Codex fixtures, the per-route body limit, lazy
//! load inside the stream, failure events and the Responses counters.
//! CPU tiny-MoE fixture through the real router (in-process, no network).

mod common;

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body, HttpBody};
use axum::http::{Request, StatusCode};
use common::{get_text, metric, post_admin, post_json};
use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::state::AppState;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::{json, Value};
use std::sync::Arc;
use tower::ServiceExt;

/// One test at a time: the Responses counters are process-wide.
fn serial() -> MutexGuard<'static, ()> {
    static M: Mutex<()> = Mutex::new(());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

fn state(dir: &std::path::Path) -> Arc<AppState> {
    write_tiny_moe(dir).expect("write fixture");
    let cfg = ServerConfig {
        model_path: dir.to_string_lossy().to_string(),
        serving: true,
        cpu: true,
        workers: 1,
        enforce_eager: true,
        block_size: 16,
        max_num_seqs: 4,
        max_num_batched_tokens: 256,
        spec: Some("off".into()),
        ..ServerConfig::default()
    };
    build_state(&cfg).unwrap_or_else(|e| panic!("build_state: {e}"))
}

const SHELL_CALL_RE: &str =
    r#"<tool_call>\{"name": "shell", "arguments": \{"command": \["ls"\]\}\}</tool_call>"#;

fn shell_tool() -> Value {
    json!({"type": "function", "name": "shell", "description": "run a command",
           "parameters": {"type": "object", "properties": {"command": {"type": "array", "items": {"type": "string"}}},
                          "required": ["command"]}})
}

async fn metrics(st: &Arc<AppState>) -> String {
    let (s, t) = get_text(st, "/metrics").await;
    assert_eq!(s, StatusCode::OK);
    t
}

/// One parsed SSE frame.
#[derive(Debug, Clone)]
struct Frame {
    event: String,
    data: Value,
}

fn parse_sse(text: &str) -> Vec<Frame> {
    text.split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .map(|block| {
            let mut event = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event:") {
                    event = v.trim().to_string();
                } else if let Some(v) = line.strip_prefix("data:") {
                    data.push_str(v.trim_start());
                }
            }
            let data = serde_json::from_str(&data).unwrap_or_else(|e| panic!("bad frame data {data:?}: {e}"));
            Frame { event, data }
        })
        .collect()
}

async fn post_raw(st: &Arc<AppState>, path: &str, body: String) -> (StatusCode, String) {
    let app = routes::create_router(st.clone());
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 26).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn stream(st: &Arc<AppState>, mut body: Value) -> Vec<Frame> {
    body["stream"] = json!(true);
    let (s, text) = post_raw(st, "/v1/responses", body.to_string()).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    parse_sse(&text)
}

/// The generic SSE contract: `event:` == body type, sequence numbers 0.. strictly
/// increasing, created first, a terminal event last (with the created id).
fn check_contract(frames: &[Frame]) {
    assert!(frames.len() >= 2, "{frames:?}");
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.data["type"], f.event.as_str(), "frame {i}: {f:?}");
        assert_eq!(f.data["sequence_number"].as_u64(), Some(i as u64), "frame {i}: {f:?}");
    }
    assert_eq!(frames[0].event, "response.created");
    let last = frames.last().unwrap();
    assert!(
        matches!(last.event.as_str(), "response.completed" | "response.incomplete" | "response.failed"),
        "last frame {last:?}"
    );
    assert_eq!(last.data["response"]["id"], frames[0].data["response"]["id"]);
    for f in &frames[1..frames.len() - 1] {
        assert!(!matches!(f.event.as_str(), "response.completed" | "response.failed" | "response.created"), "{f:?}");
    }
}

fn names(frames: &[Frame]) -> Vec<&str> {
    frames.iter().map(|f| f.event.as_str()).collect()
}

fn check_usage(u: &Value) {
    let (i, o, t) = (u["input_tokens"].as_u64().unwrap(), u["output_tokens"].as_u64().unwrap(), u["total_tokens"].as_u64().unwrap());
    assert!(i > 0, "{u}");
    assert_eq!(t, i + o, "{u}");
    assert!(u["input_tokens_details"]["cached_tokens"].is_u64(), "{u}");
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nonstream_string() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let (s, v) = post_json(&st, "/v1/responses", json!({"model": st.model_id(), "input": "hello", "max_output_tokens": 8})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "response");
    assert!(v["id"].as_str().unwrap().starts_with("resp_"));
    assert!(matches!(v["status"].as_str(), Some("completed" | "incomplete")), "{v}");
    assert_eq!(v["output"][0]["type"], "message");
    assert_eq!(v["output"][0]["content"][0]["type"], "output_text");
    assert!(v["output"][0]["content"][0]["text"].is_string());
    check_usage(&v["usage"]);
    assert!(v["usage"]["output_tokens"].as_u64().unwrap() <= 8);
    // Forced text: status completed, exact output.
    let (s, v) = post_json(
        &st,
        "/v1/responses",
        json!({"model": st.model_id(), "input": "hello", "max_output_tokens": 32, "guided_regex": "hello world"}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "completed", "{v}");
    assert_eq!(v["output"][0]["content"][0]["text"], "hello world");
    assert!(v["incomplete_details"].is_null());
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nonstream_items() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let body = json!({
        "model": st.model_id(),
        "instructions": "be brief",
        "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev note"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
            {"type": "function_call", "name": "shell", "arguments": "{\"command\": [\"ls\"]}", "call_id": "call_1"},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.txt"},
        ],
        "tools": [shell_tool()],
        "max_output_tokens": 8,
    });
    let (s, v) = post_json(&st, "/v1/responses", body).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert!(matches!(v["status"].as_str(), Some("completed" | "incomplete")), "{v}");
    assert!(!v["output"].as_array().unwrap().is_empty());
    check_usage(&v["usage"]);
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_event_contract() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let frames =
        stream(&st, json!({"model": st.model_id(), "input": "hello", "max_output_tokens": 8, "guided_regex": "hello world"})).await;
    check_contract(&frames);
    let n = names(&frames);
    assert_eq!(&n[..2], &["response.created", "response.in_progress"], "{n:?}");
    assert_eq!(n[2], "response.output_item.added", "{n:?}");
    assert_eq!(n[3], "response.content_part.added", "{n:?}");
    let deltas: Vec<&Frame> = frames.iter().filter(|f| f.event == "response.output_text.delta").collect();
    assert!(!deltas.is_empty(), "{n:?}");
    let tail = &n[n.len() - 4..];
    // max_output_tokens 8 cuts "hello world" (11 chars): the user's cap was
    // hit, so the terminal event is response.incomplete (reason max_output_tokens).
    assert_eq!(
        tail,
        &["response.output_text.done", "response.content_part.done", "response.output_item.done", "response.incomplete"],
        "{n:?}"
    );
    assert_eq!(frames.last().unwrap().data["response"]["incomplete_details"]["reason"], "max_output_tokens");
    let joined: String = deltas.iter().map(|f| f.data["delta"].as_str().unwrap()).collect();
    assert_eq!(joined, "hello wo");
    let item_id = frames[2].data["item"]["id"].as_str().unwrap();
    for f in &deltas {
        assert_eq!(f.data["item_id"], item_id);
        assert_eq!(f.data["output_index"], 0);
    }
    let done = frames.iter().find(|f| f.event == "response.output_text.done").unwrap();
    assert_eq!(done.data["text"], joined.as_str());
    let last = frames.last().unwrap();
    check_usage(&last.data["response"]["usage"]);
    assert_eq!(last.data["response"]["output"][0]["content"][0]["text"], joined.as_str());

    // Full forced text with room: response.completed, exact text.
    let frames =
        stream(&st, json!({"model": st.model_id(), "input": "hello", "max_output_tokens": 64, "guided_regex": "hello world"})).await;
    check_contract(&frames);
    let last = frames.last().unwrap();
    assert_eq!(last.event, "response.completed");
    assert_eq!(last.data["response"]["status"], "completed");
    assert_eq!(last.data["response"]["output"][0]["content"][0]["text"], "hello world");
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_tool_call() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let before = metric(&metrics(&st).await, "crabinfer_responses_tool_calls_total");
    let frames = stream(
        &st,
        json!({"model": st.model_id(), "input": "list the files", "tools": [shell_tool()],
               "max_output_tokens": 200, "guided_regex": SHELL_CALL_RE}),
    )
    .await;
    check_contract(&frames);
    let n = names(&frames);
    for f in frames.iter().filter(|f| f.event == "response.output_text.delta") {
        assert!(!f.data["delta"].as_str().unwrap().contains("<tool_call"), "tool call leaked as text: {f:?}");
        assert!(!f.data["delta"].as_str().unwrap().contains('<'), "partial tag leaked as text: {f:?}");
    }
    let added = frames
        .iter()
        .find(|f| f.event == "response.output_item.added" && f.data["item"]["type"] == "function_call")
        .unwrap_or_else(|| panic!("no function_call item: {n:?}"));
    assert_eq!(added.data["item"]["name"], "shell");
    let item_id = added.data["item"]["id"].as_str().unwrap().to_string();
    let call_id = added.data["item"]["call_id"].as_str().unwrap().to_string();
    assert!(call_id.starts_with("call_"));
    let delta = frames.iter().find(|f| f.event == "response.function_call_arguments.delta").expect("args delta");
    let done = frames.iter().find(|f| f.event == "response.function_call_arguments.done").expect("args done");
    assert_eq!(delta.data["item_id"], item_id.as_str());
    let args: Value = serde_json::from_str(done.data["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"command": ["ls"]}));
    let item_done = frames
        .iter()
        .find(|f| f.event == "response.output_item.done" && f.data["item"]["type"] == "function_call")
        .expect("item done");
    assert_eq!(item_done.data["item"]["status"], "completed");
    let last = frames.last().unwrap();
    assert_eq!(last.event, "response.completed", "{n:?}");
    let out = last.data["response"]["output"].as_array().unwrap();
    let call = out.iter().find(|i| i["type"] == "function_call").expect("call in completed output");
    assert_eq!(call["id"], item_id.as_str());
    assert_eq!(call["call_id"], call_id.as_str());
    assert!(out.iter().all(|i| i["type"] != "message"), "no message item for a pure tool call: {out:?}");
    let after = metric(&metrics(&st).await, "crabinfer_responses_tool_calls_total");
    assert_eq!(after - before, 1.0);

    // The model stops at EOS without `</tool_call>` (seen with Qwen2.5 under
    // Codex): still a function_call item, never text.
    let unclosed = SHELL_CALL_RE.trim_end_matches("</tool_call>");
    let frames = stream(
        &st,
        json!({"model": st.model_id(), "input": "list the files", "tools": [shell_tool()],
               "max_output_tokens": 200, "guided_regex": unclosed}),
    )
    .await;
    check_contract(&frames);
    assert!(frames.iter().all(|f| f.event != "response.output_text.delta"), "{:?}", names(&frames));
    let last = frames.last().unwrap();
    let call = last.data["response"]["output"].as_array().unwrap().iter().find(|i| i["type"] == "function_call").cloned();
    let args: Value = serde_json::from_str(call.expect("unclosed call parsed")["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"command": ["ls"]}));
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nonstream_tool_call() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let (s, v) = post_json(
        &st,
        "/v1/responses",
        json!({"model": st.model_id(), "input": "list the files", "tools": [shell_tool()],
               "max_output_tokens": 200, "guided_regex": SHELL_CALL_RE}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["status"], "completed", "{v}");
    let out = v["output"].as_array().unwrap();
    let call = out.iter().find(|i| i["type"] == "function_call").unwrap_or_else(|| panic!("{v}"));
    assert!(call["call_id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["name"], "shell");
    let args: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"command": ["ls"]}));
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn custom_tool_roundtrip() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let re = r#"<tool_call>\{"name": "apply_patch", "arguments": \{"input": "x y"\}\}</tool_call>"#;
    let body = json!({"model": st.model_id(), "input": "patch it", "max_output_tokens": 200, "guided_regex": re,
                      "tools": [{"type": "custom", "name": "apply_patch", "description": "apply a patch"}]});
    let (s, v) = post_json(&st, "/v1/responses", body.clone()).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let call = v["output"].as_array().unwrap().iter().find(|i| i["type"] == "custom_tool_call").cloned();
    let call = call.unwrap_or_else(|| panic!("{v}"));
    assert_eq!(call["name"], "apply_patch");
    assert_eq!(call["input"], "x y");
    // Stream: custom input events and the item in response.completed.
    let frames = stream(&st, body).await;
    check_contract(&frames);
    let done = frames.iter().find(|f| f.event == "response.custom_tool_call_input.done").expect("input done");
    assert_eq!(done.data["input"], "x y");
    let last = frames.last().unwrap();
    let item = last.data["response"]["output"].as_array().unwrap().iter().find(|i| i["type"] == "custom_tool_call").cloned();
    assert_eq!(item.expect("custom item")["input"], "x y");
    // Round trip: the custom call and its output come back as input items.
    let (s, v) = post_json(
        &st,
        "/v1/responses",
        json!({"model": st.model_id(), "max_output_tokens": 4,
               "tools": [{"type": "custom", "name": "apply_patch"}],
               "input": [{"role": "user", "content": "patch it"},
                         {"type": "custom_tool_call", "name": "apply_patch", "input": "x y", "call_id": "call_c1"},
                         {"type": "custom_tool_call_output", "call_id": "call_c1", "output": "done"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stateless_refusal() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let id = st.model_id();
    for extra in [
        json!({"previous_response_id": "resp_123"}),
        json!({"background": true}),
        json!({"conversation": {"id": "conv_1"}}),
    ] {
        for stream in [false, true] {
            let mut body = json!({"model": id, "input": "hi", "stream": stream});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            let (s, v) = post_json(&st, "/v1/responses", body).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{extra} stream={stream}: {v}");
            assert!(
                v["error"]["message"].as_str().unwrap().contains("stateless server: resend the full input"),
                "{v}"
            );
        }
    }
}

/// Shrink a redacted Codex request to the tiny fixture's 1024-token context:
/// every string capped at `cap` chars, only the tools named in `keep`.
fn shrink(mut v: Value, cap: usize, keep: &[&str]) -> Value {
    fn walk(v: &mut Value, cap: usize) {
        match v {
            Value::String(s) if s.chars().count() > cap => *s = s.chars().take(cap).collect(),
            Value::Array(a) => a.iter_mut().for_each(|x| walk(x, cap)),
            Value::Object(o) => o.values_mut().for_each(|x| walk(x, cap)),
            _ => {}
        }
    }
    let tools: Vec<Value> = v["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|t| t["name"].as_str().is_some_and(|n| keep.contains(&n)))
        .cloned()
        .collect();
    // Keep only each tool's required properties (the schema shape stays real).
    let tools: Vec<Value> = tools
        .into_iter()
        .map(|mut t| {
            let req: Vec<String> =
                t["parameters"]["required"].as_array().into_iter().flatten().filter_map(|r| r.as_str().map(String::from)).collect();
            if let Some(props) = t["parameters"]["properties"].as_object_mut() {
                props.retain(|k, _| req.contains(k));
            }
            t
        })
        .collect();
    v["tools"] = Value::Array(tools);
    let ids = ["call_id", "id", "arguments", "name", "type", "role", "status"];
    // Cap every free-text string; ids, names and arguments are short already.
    fn walk_skip(v: &mut Value, cap: usize, keys: &[&str]) {
        if let Value::Object(o) = v {
            for (k, x) in o.iter_mut() {
                if !keys.contains(&k.as_str()) {
                    walk(x, cap);
                    walk_skip(x, cap, keys);
                }
            }
        } else if let Value::Array(a) = v {
            a.iter_mut().for_each(|x| walk_skip(x, cap, keys));
        }
    }
    walk_skip(&mut v, cap, &ids);
    v
}

fn fixture(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn codex_fixtures_served() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let m0 = metrics(&st).await;
    for name in ["codex_responses_request.redacted.json", "codex_responses_request_tool_output.redacted.json"] {
        let mut body = shrink(fixture(name), 40, &["exec_command"]);
        body["model"] = json!(st.model_id());
        body["max_output_tokens"] = json!(8);
        body["stream"] = json!(false);
        let (s, v) = post_json(&st, "/v1/responses", body.clone()).await;
        assert_eq!(s, StatusCode::OK, "{name}: {v}");
        assert!(matches!(v["status"].as_str(), Some("completed" | "incomplete")), "{name}: {v}");
        assert!(v["usage"]["input_tokens"].as_u64().unwrap() < 1024);
        let frames = stream(&st, body).await;
        check_contract(&frames);
        let last = frames.last().unwrap();
        assert!(matches!(last.event.as_str(), "response.completed" | "response.incomplete"), "{name}: {last:?}");
    }
    let m1 = metrics(&st).await;
    // The tool-output fixture carries one function_call_output, sent twice.
    let d = metric(&m1, "crabinfer_responses_tool_outputs_total") - metric(&m0, "crabinfer_responses_tool_outputs_total");
    assert_eq!(d, 2.0);
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_too_long_fails_cleanly() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    // The full-size Codex request does not fit 1024 tokens.
    let mut body = fixture("codex_responses_request.redacted.json");
    body["model"] = json!(st.model_id());
    body["stream"] = json!(false);
    let (s, v) = post_json(&st, "/v1/responses", body.clone()).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("maximum context length"), "{v}");
    let frames = stream(&st, body).await;
    check_contract(&frames);
    let last = frames.last().unwrap();
    assert_eq!(last.event, "response.failed");
    assert_eq!(last.data["response"]["status"], "failed");
    assert_eq!(last.data["response"]["error"]["code"], "context_length_exceeded");
    // Every request finished: nothing left running.
    let t0 = Instant::now();
    loop {
        let t = metrics(&st).await;
        if metric(&t, "crabinfer_requests_running") == 0.0 && metric(&t, "crabinfer_active_requests") == 0.0 {
            assert!(metric(&t, "crabinfer_responses_failed_total") >= 2.0);
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "requests still running\n{t}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn body_limit() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let pad = "x".repeat(4 * 1024 * 1024);
    let body = json!({"model": st.model_id(), "input": "hi", "max_output_tokens": 2, "padding": pad});
    let (s, text) = post_raw(&st, "/v1/responses", body.to_string()).await;
    assert_ne!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(s, StatusCode::OK, "{}", &text[..text.len().min(300)]);
    let pad = "x".repeat(2 * 1024 * 1024);
    let body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "padding": pad});
    let (s, _) = post_raw(&st, "/v1/chat/completions", body.to_string()).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "chat keeps its 1 MiB limit");
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lazy_responses_stream() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let (s, v) = post_admin(&st, "/unload", None, Some("application/json")).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let loads0 = metric(&metrics(&st).await, "crabinfer_model_loads_total");
    assert_eq!(metric(&metrics(&st).await, "crabinfer_model_loaded"), 0.0);

    let app = routes::create_router(st.clone());
    let body = json!({"model": st.model_id(), "input": "hello", "max_output_tokens": 4, "stream": true});
    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Headers are back while the model is still unloaded/loading.
    let mut body = resp.into_body();
    let mut text = String::new();
    let first = loop {
        let frame = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx))
            .await
            .expect("stream ended early")
            .expect("body error");
        if let Some(d) = frame.data_ref() {
            text.push_str(&String::from_utf8_lossy(d));
            if let Some(f) = parse_sse(&text).into_iter().next() {
                break f;
            }
        }
    };
    assert_eq!(first.event, "response.created");
    let rest = to_bytes(body, 1 << 24).await.unwrap();
    text.push_str(&String::from_utf8_lossy(&rest));
    let frames = parse_sse(&text);
    check_contract(&frames);
    assert!(matches!(frames.last().unwrap().event.as_str(), "response.completed" | "response.incomplete"));
    let t = metrics(&st).await;
    assert_eq!(metric(&t, "crabinfer_model_loads_total"), loads0 + 1.0);
    assert_eq!(metric(&t, "crabinfer_model_loaded"), 1.0);
    // The body owned the lease: nothing active after the stream ended.
    assert_eq!(metric(&t, "crabinfer_active_requests"), 0.0);
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_move() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let m0 = metrics(&st).await;
    let id = st.model_id();
    for _ in 0..3 {
        let (s, _) = post_json(&st, "/v1/responses", json!({"model": id, "input": "hi", "max_output_tokens": 2})).await;
        assert_eq!(s, StatusCode::OK);
    }
    for _ in 0..2 {
        stream(&st, json!({"model": id, "input": "hi", "max_output_tokens": 2})).await;
    }
    let m1 = metrics(&st).await;
    let d = |s: &str| metric(&m1, s) - metric(&m0, s);
    assert_eq!(d("crabinfer_responses_requests_total{stream=\"false\"}"), 3.0);
    assert_eq!(d("crabinfer_responses_requests_total{stream=\"true\"}"), 2.0);
    assert_eq!(d("crabinfer_responses_tool_calls_total"), 0.0);
}

// covers: OPS-08
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn compact_is_404_json() {
    let _g = serial();
    let dir = tempfile::tempdir().unwrap();
    let st = state(dir.path());
    let (s, v) = post_json(&st, "/v1/responses/compact", json!({})).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    assert!(v["error"]["message"].is_string(), "{v}");
}
