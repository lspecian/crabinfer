//! Responses API output side: ids, SSE events, tool-call stream splitting and
//! response bodies (17-03, OPS-08). Free of axum types: the route (17-06) maps
//! `(name, body)` to `Event::default().event(name).data(body.to_string())`.
//!
//! Event order (17-RESEARCH Code Example 3): `response.created`,
//! `response.in_progress`, then for a message `output_item.added`,
//! `content_part.added`, `output_text.delta`*, `output_text.done`,
//! `content_part.done`, `output_item.done`, then one `function_call` item per
//! call (`output_item.added`, `function_call_arguments.delta`/`.done`,
//! `output_item.done`), and finally `response.completed` (or
//! `response.incomplete` / `response.failed`). Codex treats a stream that ends
//! without `response.completed` as an error.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

const TOOL_TAG: &str = "<tool_call>";
/// The longest text the splitter ever holds back: a partial `<tool_call>`.
pub const MAX_HOLDBACK: usize = TOOL_TAG.len() - 1;

// ---------------------------------------------------------------------------
// Ids
// ---------------------------------------------------------------------------

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// `<prefix>_<unix millis hex><process counter hex>`: unique within a process
/// (the counter) and across restarts (the time), unlike `subsec_nanos` alone.
fn next_id(prefix: &str) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default();
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{millis:011x}{n:08x}")
}

/// Ids for one response: `resp_` for the response, `msg_` for message items,
/// `fc_` for function-call items and `call_` for call ids.
#[derive(Debug, Clone)]
pub struct ResponseIds {
    pub response_id: String,
}

impl Default for ResponseIds {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponseIds {
    pub fn new() -> Self {
        ResponseIds { response_id: next_id("resp") }
    }
    pub fn message_id(&mut self) -> String {
        next_id("msg")
    }
    pub fn call_item_id(&mut self) -> String {
        next_id("fc")
    }
    pub fn call_id(&mut self) -> String {
        next_id("call")
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Stamps each event body with `type` (= the SSE event name) and a strictly
/// increasing `sequence_number` starting at 0.
#[derive(Debug, Default)]
pub struct EventBuilder {
    seq: u64,
}

impl EventBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `(event name, body)`. A non-object body is wrapped as `{"data": body}`.
    pub fn event(&mut self, name: &str, body: Value) -> (String, Value) {
        let mut body = match body {
            Value::Object(m) => m,
            other => {
                let mut m = serde_json::Map::new();
                m.insert("data".into(), other);
                m
            }
        };
        body.insert("type".into(), Value::String(name.to_string()));
        body.insert("sequence_number".into(), Value::from(self.seq));
        self.seq += 1;
        (name.to_string(), Value::Object(body))
    }

    /// The next sequence number that will be assigned.
    pub fn next_sequence_number(&self) -> u64 {
        self.seq
    }
}

// ---------------------------------------------------------------------------
// Tool-call stream splitter
// ---------------------------------------------------------------------------

/// Splits streamed model text into text that is safe to emit now and the
/// `<tool_call>` tail, which is buffered until the end.
///
/// Holdback rule: a suffix that starts at the last `<` and could still be the
/// start of a tag (only `[A-Za-z0-9_]` after the `<`, at most
/// [`MAX_HOLDBACK`] chars) is held. Everything else goes out at once, so a
/// partial tag prefix is never emitted as text.
#[derive(Debug, Default)]
pub struct ToolCallSplitter {
    held: String,
    tool: Option<String>,
}

/// What is left at the end of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitTail {
    /// Held-back text that turned out not to be a tag (emit it as text).
    pub text: String,
    /// Everything from the first `<tool_call>` on, if one appeared.
    pub tool_section: Option<String>,
}

fn holdback_start(s: &str) -> Option<usize> {
    let lt = s.rfind('<')?;
    let tail = &s[lt..];
    if tail.len() > MAX_HOLDBACK {
        return None;
    }
    let tagish = tail[1..].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    tagish.then_some(lt)
}

impl ToolCallSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a delta; returns the text that can be emitted now (possibly "").
    pub fn push(&mut self, delta: &str) -> String {
        if let Some(tool) = self.tool.as_mut() {
            tool.push_str(delta);
            return String::new();
        }
        let mut s = std::mem::take(&mut self.held);
        s.push_str(delta);
        if let Some(pos) = s.find(TOOL_TAG) {
            self.tool = Some(s[pos..].to_string());
            s.truncate(pos);
            return s;
        }
        if let Some(lt) = holdback_start(&s) {
            self.held = s[lt..].to_string();
            s.truncate(lt);
        }
        s
    }

    /// True once a `<tool_call>` tag has been seen.
    pub fn in_tool_section(&self) -> bool {
        self.tool.is_some()
    }

    /// Characters currently held back (never more than [`MAX_HOLDBACK`]).
    pub fn held_len(&self) -> usize {
        self.held.len()
    }

    pub fn finish(self) -> SplitTail {
        SplitTail { text: self.held, tool_section: self.tool }
    }
}

// ---------------------------------------------------------------------------
// Output items and bodies
// ---------------------------------------------------------------------------

/// A parsed tool call (`arguments` is a JSON string).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: String,
}

/// Token usage for `response.completed`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
}

/// An assistant message item with one `output_text` part.
pub fn message_item(id: &str, text: &str, status: &str) -> Value {
    let content = if status == "in_progress" && text.is_empty() {
        json!([])
    } else {
        json!([{ "type": "output_text", "text": text, "annotations": [] }])
    };
    json!({ "id": id, "type": "message", "role": "assistant", "status": status, "content": content })
}

/// A `function_call` item, or a `custom_tool_call` item when `name` is a custom tool.
pub fn call_item(item_id: &str, call_id: &str, call: &ParsedCall, custom: bool, status: &str) -> Value {
    if custom {
        let input = serde_json::from_str::<Value>(&call.arguments)
            .ok()
            .and_then(|v| v.get("input").and_then(|i| i.as_str()).map(str::to_string))
            .unwrap_or_else(|| call.arguments.clone());
        json!({ "id": item_id, "type": "custom_tool_call", "status": status,
                "call_id": call_id, "name": call.name, "input": input })
    } else {
        json!({ "id": item_id, "type": "function_call", "status": status,
                "call_id": call_id, "name": call.name, "arguments": call.arguments })
    }
}

/// Final output items: a message item for the text (if any), then one call
/// item per parsed call. An unparseable `tool_section` is flushed as text. If
/// there is neither text nor a call, a single empty message item is returned so
/// the response always has an output.
pub fn output_items(
    text: &str,
    tool_section: Option<&str>,
    parse: &dyn Fn(&str) -> Option<Vec<ParsedCall>>,
    custom: &HashSet<String>,
    ids: &mut ResponseIds,
) -> Vec<Value> {
    let calls = tool_section.and_then(parse).filter(|c| !c.is_empty());
    let mut text = text.to_string();
    if calls.is_none() {
        if let Some(sec) = tool_section {
            text.push_str(sec);
        }
    }
    let mut out = Vec::new();
    let calls = calls.unwrap_or_default();
    if !text.trim().is_empty() || calls.is_empty() {
        out.push(message_item(&ids.message_id(), &text, "completed"));
    }
    for call in &calls {
        let item_id = ids.call_item_id();
        let call_id = ids.call_id();
        out.push(call_item(&item_id, &call_id, call, custom.contains(&call.name), "completed"));
    }
    out
}

fn usage_json(u: Usage) -> Value {
    json!({
        "input_tokens": u.input_tokens,
        "input_tokens_details": { "cached_tokens": u.cached_tokens },
        "output_tokens": u.output_tokens,
        "output_tokens_details": { "reasoning_tokens": 0 },
        "total_tokens": u.input_tokens + u.output_tokens,
    })
}

/// The `response` object for `response.created` / `response.in_progress`.
pub fn created_body(ids: &ResponseIds, model: &str, created_at: u64) -> Value {
    json!({
        "id": ids.response_id, "object": "response", "created_at": created_at,
        "status": "in_progress", "model": model, "output": [], "usage": null,
        "incomplete_details": null, "error": null,
    })
}

/// The final response (`response.completed` payload, or the non-stream body).
/// `incomplete = Some(reason)` gives status "incomplete" with `incomplete_details.reason`.
pub fn completed_body(
    ids: &ResponseIds,
    model: &str,
    created_at: u64,
    output: Vec<Value>,
    usage: Usage,
    incomplete: Option<&str>,
) -> Value {
    let (status, details) = match incomplete {
        Some(reason) => ("incomplete", json!({ "reason": reason })),
        None => ("completed", Value::Null),
    };
    json!({
        "id": ids.response_id, "object": "response", "created_at": created_at,
        "status": status, "model": model, "output": output, "usage": usage_json(usage),
        "incomplete_details": details, "error": null,
        "parallel_tool_calls": true, "tool_choice": "auto", "tools": [],
    })
}

/// The `response` object for `response.failed`.
pub fn failed_body(ids: &ResponseIds, model: &str, message: &str) -> Value {
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default();
    json!({
        "id": ids.response_id, "object": "response", "created_at": created_at,
        "status": "failed", "model": model, "output": [], "usage": null,
        "incomplete_details": null,
        "error": { "code": "server_error", "message": message },
    })
}

/// `("response.failed", body)` ready to send.
pub fn failed_event(events: &mut EventBuilder, ids: &ResponseIds, model: &str, message: &str) -> (String, Value) {
    events.event("response.failed", json!({ "response": failed_body(ids, model, message) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_unique() {
        let mut ids = ResponseIds::new();
        assert!(ids.response_id.starts_with("resp_"));
        let mut seen = HashSet::new();
        for _ in 0..10_000 {
            assert!(seen.insert(ids.message_id()));
            assert!(seen.insert(ids.call_item_id()));
            assert!(seen.insert(ids.call_id()));
            assert!(seen.insert(ResponseIds::new().response_id));
        }
        assert!(ids.message_id().starts_with("msg_"));
        assert!(ids.call_item_id().starts_with("fc_"));
        assert!(ids.call_id().starts_with("call_"));
    }

    #[test]
    fn event_shape() {
        let mut ev = EventBuilder::new();
        let (n, b) = ev.event("response.created", json!({"response": {"id": "resp_x"}}));
        assert_eq!(n, "response.created");
        assert_eq!(b["type"], "response.created");
        assert_eq!(b["sequence_number"], 0);
        assert_eq!(b["response"]["id"], "resp_x");
        let mut last = 0;
        for i in 1..20u64 {
            let (n, b) = ev.event("response.output_text.delta", json!({"delta": "x"}));
            assert_eq!(b["type"], n.as_str());
            let s = b["sequence_number"].as_u64().unwrap();
            assert_eq!(s, i);
            assert!(s > last || i == 1);
            last = s;
        }
        assert_eq!(ev.next_sequence_number(), 20);
    }

    #[test]
    fn splitter_plain() {
        let mut s = ToolCallSplitter::new();
        assert_eq!(s.push("Hel"), "Hel");
        assert_eq!(s.push("lo"), "lo");
        assert_eq!(s.finish(), SplitTail { text: String::new(), tool_section: None });
    }

    #[test]
    fn splitter_holdback() {
        let mut s = ToolCallSplitter::new();
        assert_eq!(s.push("abc<tool"), "abc");
        assert_eq!(s.push("_call>{..}"), "");
        assert!(s.in_tool_section());
        assert_eq!(s.push(" more"), "");
        let tail = s.finish();
        assert_eq!(tail.text, "");
        assert_eq!(tail.tool_section.as_deref(), Some("<tool_call>{..} more"));
    }

    #[test]
    fn splitter_tag_in_one_delta_and_byte_by_byte() {
        let mut s = ToolCallSplitter::new();
        assert_eq!(s.push("hi <tool_call>{\"name\":\"f\"}</tool_call>"), "hi ");
        assert_eq!(s.finish().tool_section.as_deref(), Some("<tool_call>{\"name\":\"f\"}</tool_call>"));

        let input = "ok é <tool_call>{}</tool_call>";
        let mut s = ToolCallSplitter::new();
        let mut emitted = String::new();
        for ch in input.chars() {
            emitted.push_str(&s.push(&ch.to_string()));
        }
        assert_eq!(emitted, "ok é ");
        assert_eq!(s.finish().tool_section.as_deref(), Some("<tool_call>{}</tool_call>"));
    }

    #[test]
    fn splitter_false_alarm() {
        let mut s = ToolCallSplitter::new();
        assert_eq!(s.push("a <b"), "a ");
        assert_eq!(s.push(" c"), "<b c");
        assert_eq!(s.finish().text, "");

        // A held partial prefix that never completes comes back at finish.
        let mut s = ToolCallSplitter::new();
        assert_eq!(s.push("x <tool_ca"), "x ");
        let tail = s.finish();
        assert_eq!(tail.text, "<tool_ca");
        assert_eq!(tail.tool_section, None);
    }

    #[test]
    fn splitter_bounded_holdback() {
        let mut s = ToolCallSplitter::new();
        let mut emitted = String::new();
        let input = "<tool_cal<tool_callx <<<<<<<<<<<<<<<<abcdefghijklmnop <x_y_z_w_v_u_t";
        for ch in input.chars() {
            emitted.push_str(&s.push(&ch.to_string()));
            assert!(s.held_len() <= MAX_HOLDBACK, "held {}", s.held_len());
        }
        assert_eq!(MAX_HOLDBACK, 10);
        let tail = s.finish();
        assert!(tail.tool_section.is_none());
        emitted.push_str(&tail.text);
        assert_eq!(emitted, input);
    }

    fn parse_fixture(sec: &str) -> Option<Vec<ParsedCall>> {
        // Stand-in for routes::openai::parse_tool_calls_from_output (injected in 17-06).
        let mut out = Vec::new();
        for chunk in sec.split("<tool_call>").skip(1) {
            let body = chunk.split("</tool_call>").next()?.trim();
            let v: Value = serde_json::from_str(body).ok()?;
            out.push(ParsedCall {
                name: v["name"].as_str()?.to_string(),
                arguments: v["arguments"].to_string(),
            });
        }
        (!out.is_empty()).then_some(out)
    }

    #[test]
    fn output_items_text_then_calls() {
        let mut ids = ResponseIds::new();
        let sec = "<tool_call>{\"name\":\"exec_command\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>\n\
                   <tool_call>{\"name\":\"view_image\",\"arguments\":{\"path\":\"a.png\"}}</tool_call>";
        let items = output_items("ok", Some(sec), &parse_fixture, &HashSet::new(), &mut ids);
        assert_eq!(items.len(), 3);
        assert_eq!(items[0]["type"], "message");
        assert!(items[0]["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(items[0]["status"], "completed");
        assert_eq!(items[0]["role"], "assistant");
        assert_eq!(items[0]["content"][0]["type"], "output_text");
        assert_eq!(items[0]["content"][0]["text"], "ok");
        for (it, name) in items[1..].iter().zip(["exec_command", "view_image"]) {
            assert_eq!(it["type"], "function_call");
            assert!(it["id"].as_str().unwrap().starts_with("fc_"));
            assert!(it["call_id"].as_str().unwrap().starts_with("call_"));
            assert_eq!(it["name"], name);
            assert!(it["arguments"].is_string());
            assert_eq!(it["status"], "completed");
        }
        assert_eq!(items[1]["arguments"], "{\"cmd\":\"ls\"}");
        assert_ne!(items[1]["call_id"], items[2]["call_id"]);

        // No text: only the call; custom tool -> custom_tool_call with input.
        let custom: HashSet<String> = ["apply_patch".to_string()].into();
        let sec = "<tool_call>{\"name\":\"apply_patch\",\"arguments\":{\"input\":\"*** Begin Patch\"}}</tool_call>";
        let items = output_items("  \n", Some(sec), &parse_fixture, &custom, &mut ids);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["type"], "custom_tool_call");
        assert_eq!(items[0]["input"], "*** Begin Patch");
        assert_eq!(items[0]["name"], "apply_patch");
        assert!(items[0].get("arguments").is_none());
    }

    #[test]
    fn output_items_parse_failure() {
        let mut ids = ResponseIds::new();
        let items = output_items("pre ", Some("<tool_call>not json"), &parse_fixture, &HashSet::new(), &mut ids);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["type"], "message");
        assert_eq!(items[0]["content"][0]["text"], "pre <tool_call>not json");

        let items = output_items("", None, &parse_fixture, &HashSet::new(), &mut ids);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["content"][0]["text"], "");
    }

    #[test]
    fn completed_body_usage() {
        let ids = ResponseIds::new();
        let u = Usage { input_tokens: 12, cached_tokens: 4, output_tokens: 5 };
        let out = vec![message_item("msg_1", "hi", "completed")];
        let b = completed_body(&ids, "m", 1_766_112_000, out, u, None);
        assert_eq!(b["id"], ids.response_id.as_str());
        assert_eq!(b["object"], "response");
        assert_eq!(b["status"], "completed");
        assert_eq!(b["model"], "m");
        assert_eq!(b["created_at"], 1_766_112_000u64);
        assert_eq!(b["usage"]["input_tokens"], 12);
        assert_eq!(b["usage"]["input_tokens_details"]["cached_tokens"], 4);
        assert_eq!(b["usage"]["output_tokens"], 5);
        assert_eq!(b["usage"]["output_tokens_details"]["reasoning_tokens"], 0);
        assert_eq!(b["usage"]["total_tokens"], 17);
        assert!(b["incomplete_details"].is_null());
        assert!(b["error"].is_null());
        assert_eq!(b["output"][0]["content"][0]["text"], "hi");

        let b = completed_body(&ids, "m", 0, vec![], u, Some("max_output_tokens"));
        assert_eq!(b["status"], "incomplete");
        assert_eq!(b["incomplete_details"]["reason"], "max_output_tokens");

        let c = created_body(&ids, "m", 7);
        assert_eq!(c["status"], "in_progress");
        assert!(c["usage"].is_null());
        assert_eq!(c["output"], json!([]));
    }

    #[test]
    fn failed_body_shape() {
        let ids = ResponseIds::new();
        let b = failed_body(&ids, "m", "boom");
        assert_eq!(b["status"], "failed");
        assert_eq!(b["error"]["code"], "server_error");
        assert_eq!(b["error"]["message"], "boom");
        assert_eq!(b["id"], ids.response_id.as_str());

        let mut ev = EventBuilder::new();
        ev.event("response.created", json!({}));
        let (n, b) = failed_event(&mut ev, &ids, "m", "boom");
        assert_eq!(n, "response.failed");
        assert_eq!(b["type"], "response.failed");
        assert_eq!(b["sequence_number"], 1);
        assert_eq!(b["response"]["error"]["message"], "boom");
    }

    #[test]
    fn in_progress_message_item_has_empty_content() {
        let it = message_item("msg_1", "", "in_progress");
        assert_eq!(it["content"], json!([]));
        assert_eq!(it["status"], "in_progress");
    }
}
