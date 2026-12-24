//! `POST /v1/responses` (17-06, OPS-08): a stateless translation layer over
//! the chat generation core, for Codex CLI and other Responses API clients.
//!
//! Request -> `types::responses::translate_request` -> chat messages and
//! tools -> `generation::{prepare_messages, build_prompt, sampling_params}`
//! -> engine -> `ToolCallSplitter` -> `types::responses_events` items and
//! events.
//!
//! Differences from chat on purpose (17-RESEARCH Pitfalls 5, 7, 8):
//! - no `max_output_tokens` means "until the context ends", not 256;
//! - a separate [`RESPONSES_TIMEOUT_SECS`] budget (the chat request timeout
//!   does not apply), and a stream is otherwise cut only by client disconnect;
//! - streaming returns headers at once: `response.created` goes out before the
//!   engine lease is acquired, and `response.in_progress` repeats every
//!   [`KEEPALIVE_SECS`] while the model loads or prefills;
//! - `<tool_call>` output becomes `function_call` (or `custom_tool_call`)
//!   items, never text;
//! - errors after the headers end the stream with `response.failed`.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

use crabinfer_core::serving::engine_loop::{EngineError, TokenReceiver};
use crabinfer_core::serving::guided::GuidedConstraint;
use crabinfer_core::serving::sequence::FinishReason;

use crate::engine_slot::EngineLease;
use crate::error::ServerError;
use crate::state::AppState;
use crate::types::common::{ChatMessage, MessageContent};
use crate::types::openai::ResponseFormat;
use crate::types::responses::{chat_tool_choice, translate_request, InputItem, ResponsesInput, ResponsesRequest};
use crate::types::responses_events::{
    call_item, completed_body, created_body, failed_body, message_item, output_items, EventBuilder, ParsedCall,
    ResponseIds, ToolCallSplitter, Usage,
};

use super::generation::{self, extract_guided_constraint, parse_tool_calls_lenient, prepare_messages, IncrementalDecoder};
use super::timeout::{Deadline, TimedOut};

/// Generation budget of one Responses request (separate from the chat
/// `--request-timeout-secs`; a long offloaded decode needs far more).
pub const RESPONSES_TIMEOUT_SECS: u64 = 1800;
/// `response.in_progress` period while waiting for the engine or the first token.
pub const KEEPALIVE_SECS: u64 = 15;
/// Per-route body limit (Codex sends ~20 tool schemas plus a long developer prompt).
pub const MAX_RESPONSES_BODY_BYTES: usize = 32 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Metrics (process-wide; printed by /metrics below the [17-06 responses] anchor)
// ---------------------------------------------------------------------------

static REQUESTS_STREAM: AtomicU64 = AtomicU64::new(0);
static REQUESTS_NONSTREAM: AtomicU64 = AtomicU64::new(0);
static TOOL_CALLS: AtomicU64 = AtomicU64::new(0);
static TOOL_OUTPUTS: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// Prometheus text for the Responses counters.
pub(crate) fn metrics_text() -> String {
    let r = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!(
        "# HELP crabinfer_responses_requests_total POST /v1/responses requests by stream mode.\n\
         # TYPE crabinfer_responses_requests_total counter\n\
         crabinfer_responses_requests_total{{stream=\"true\"}} {}\n\
         crabinfer_responses_requests_total{{stream=\"false\"}} {}\n\
         # HELP crabinfer_responses_tool_calls_total Tool-call items returned by /v1/responses.\n\
         # TYPE crabinfer_responses_tool_calls_total counter\n\
         crabinfer_responses_tool_calls_total {}\n\
         # HELP crabinfer_responses_tool_outputs_total Tool-output input items received by /v1/responses (function_call_output, custom_tool_call_output).\n\
         # TYPE crabinfer_responses_tool_outputs_total counter\n\
         crabinfer_responses_tool_outputs_total {}\n\
         # HELP crabinfer_responses_failed_total /v1/responses requests that ended in an error (HTTP error or response.failed).\n\
         # TYPE crabinfer_responses_failed_total counter\n\
         crabinfer_responses_failed_total {}\n",
        r(&REQUESTS_STREAM),
        r(&REQUESTS_NONSTREAM),
        r(&TOOL_CALLS),
        r(&TOOL_OUTPUTS),
        r(&FAILED),
    )
}

/// Decrements `requests_running` exactly once, on drop (every exit path).
struct RunningGuard {
    state: Arc<AppState>,
}

impl RunningGuard {
    fn new(state: Arc<AppState>) -> Self {
        state.metrics.inc_request();
        RunningGuard { state }
    }
    fn fail(&self) {
        self.state.metrics.inc_error();
        FAILED.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.state.metrics.dec_running();
    }
}

// ---------------------------------------------------------------------------
// Request preparation
// ---------------------------------------------------------------------------

/// Everything a request needs once translated (no borrow of the request).
struct Job {
    messages: Vec<ChatMessage>,
    custom: HashSet<String>,
    namespaces: HashMap<String, String>,
    /// The user's `max_output_tokens` (None = until the context ends).
    cap: Option<u32>,
    temperature: f32,
    top_p: f32,
    guided: Option<GuidedConstraint>,
    model_field: String,
    model_id: String,
    created_at: u64,
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or_default()
}

fn system(text: String) -> ChatMessage {
    ChatMessage { role: "system".into(), content: Some(MessageContent::Text(text)), tool_call_id: None, tool_calls: None, name: None, reasoning_content: None }
}

/// Merge the leading system block into ONE system message: the request's own
/// system text (instructions / developer messages) first, then the tools and
/// response-format prompts that `prepare_messages` injects in front. Chat
/// templates (and models trained on them) expect a single leading system turn.
fn merge_leading_system(prepared: Vec<ChatMessage>, injected: usize) -> Vec<ChatMessage> {
    let lead = prepared.iter().take_while(|m| m.role == "system").count();
    if lead <= 1 {
        return prepared;
    }
    let mut it = prepared.into_iter();
    let head: Vec<ChatMessage> = it.by_ref().take(lead).collect();
    let (inj, own) = head.split_at(injected.min(lead));
    let text = own
        .iter()
        .chain(inj.iter())
        .map(|m| m.content_str().to_string())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    std::iter::once(system(text)).chain(it).collect()
}

/// 400 for image parts sent to a vision model outside /v1/chat/completions (23-13).
pub(crate) const IMAGES_CHAT_ONLY: &str =
    "image input on this model is supported on /v1/chat/completions (OpenAI image_url parts with data: URLs) only; \
     this endpoint does not take images";

fn build_job(state: &AppState, req: &ResponsesRequest) -> Result<Job, String> {
    if state.features().vision && req.has_images() {
        return Err(IMAGES_CHAT_ONLY.to_string());
    }
    let tr = translate_request(req)?;
    let fmt: Option<ResponseFormat> = match &tr.guided_format {
        Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| format!("invalid text.format: {e}"))?),
        None => None,
    };
    let tool_choice = chat_tool_choice(&req.tool_choice);
    let prepared = prepare_messages(&tr.messages, &tr.tools, &tool_choice, &fmt);
    let injected = prepared.len() - tr.messages.len();
    let messages = merge_leading_system(prepared, injected);
    let guided = match req.guided_regex.as_ref().filter(|s| !s.is_empty()) {
        Some(re) => Some(GuidedConstraint::Regex(re.clone())),
        None => extract_guided_constraint(&fmt),
    };
    Ok(Job {
        messages,
        custom: tr.custom_tools,
        namespaces: tr.tool_namespaces,
        cap: tr.max_tokens,
        temperature: tr.temperature.unwrap_or(0.7),
        top_p: tr.top_p.unwrap_or(0.9),
        guided,
        model_field: req.model.clone().unwrap_or_default(),
        model_id: state.model_id(),
        created_at: now_secs(),
    })
}

fn count_tool_outputs(req: &ResponsesRequest) -> u64 {
    match &req.input {
        ResponsesInput::Items(items) => items
            .iter()
            .filter(|i| matches!(i, InputItem::FunctionCallOutput { .. } | InputItem::CustomToolCallOutput { .. }))
            .count() as u64,
        ResponsesInput::Text(_) => 0,
    }
}

/// An error before or during generation: the HTTP error for non-stream
/// requests, the `response.failed` code + message for streams.
struct Fail {
    err: ServerError,
    code: &'static str,
}

impl Fail {
    fn server(err: ServerError) -> Self {
        Fail { err, code: "server_error" }
    }
    fn context(msg: String) -> Self {
        Fail { err: ServerError::bad_request(msg), code: "context_length_exceeded" }
    }
}

struct Submitted {
    rx: TokenReceiver,
    prompt_tokens: u32,
}

/// Template, tokenize, size `max_tokens` (cap or context remainder), submit.
fn submit(state: &AppState, lease: &EngineLease, job: &Job) -> Result<Submitted, Fail> {
    let built = generation::build_prompt(state, &lease.pool, &job.messages).map_err(Fail::server)?;
    let prompt_len = built.tokens.len();
    let remaining = lease.max_model_len.saturating_sub(prompt_len);
    if remaining == 0 {
        return Err(Fail::context(
            EngineError::PromptTooLong { prompt_tokens: prompt_len, max_model_len: lease.max_model_len }.to_string(),
        ));
    }
    let max_tokens = job.cap.map(|c| (c as usize).min(remaining)).unwrap_or(remaining);
    let params = generation::sampling_params(
        job.temperature,
        job.top_p,
        max_tokens,
        job.guided.clone(),
        &job.model_field,
        built.pin_prefix_tokens,
    );
    let rx = lease.pool.submit(built.tokens, params).map_err(|e| match e {
        EngineError::PromptTooLong { .. } => Fail::context(e.to_string()),
        other => Fail::server(ServerError::from_engine(other)),
    })?;
    Ok(Submitted { rx, prompt_tokens: prompt_len as u32 })
}

fn to_parsed(text: &str) -> Option<Vec<ParsedCall>> {
    parse_tool_calls_lenient(text)
        .map(|v| v.into_iter().map(|c| ParsedCall { name: c.function.name, arguments: c.function.arguments }).collect())
}

/// Codex replays namespaced tools with their `namespace`; set it on our items too.
fn tag_namespace(item: &mut Value, namespaces: &HashMap<String, String>) {
    if item["type"] == "function_call" {
        if let Some(ns) = item["name"].as_str().and_then(|n| namespaces.get(n)) {
            item["namespace"] = Value::String(ns.clone());
        }
    }
}

fn is_call(item: &Value) -> bool {
    matches!(item["type"].as_str(), Some("function_call" | "custom_tool_call"))
}

/// `incomplete_details.reason` only when the user's own cap was what stopped us.
fn incomplete_reason(finish: Option<FinishReason>, cap: Option<u32>, generated: usize) -> Option<&'static str> {
    match (finish, cap) {
        (Some(FinishReason::MaxTokens), Some(c)) if generated >= c as usize => Some("max_output_tokens"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// POST /v1/responses
pub async fn create(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ResponsesRequest>,
) -> Result<Response, ServerError> {
    let stream = req.stream == Some(true);
    let counter = if stream { &REQUESTS_STREAM } else { &REQUESTS_NONSTREAM };
    counter.fetch_add(1, Ordering::Relaxed);
    TOOL_OUTPUTS.fetch_add(count_tool_outputs(&req), Ordering::Relaxed);
    let running = RunningGuard::new(state.clone());

    let job = match build_job(&state, &req) {
        Ok(j) => j,
        Err(msg) => {
            running.fail();
            return Err(ServerError::bad_request(msg));
        }
    };
    if state.slot.is_none() {
        running.fail();
        return Err(ServerError::service_unavailable("/v1/responses requires the serving engine (start with --serving)"));
    }
    if stream {
        return Ok(stream_response(state, job, running).into_response());
    }
    nonstream(state, job, running).await
}

/// POST /v1/responses/compact: remote compaction is not offered (Codex is
/// configured with `remote_compaction = "unsupported"`; this is insurance).
pub async fn compact_unsupported() -> Response {
    let body = json!({ "error": { "message": "remote compaction is not supported by this server",
                                  "type": "not_found", "code": 404 } });
    (axum::http::StatusCode::NOT_FOUND, Json(body)).into_response()
}

async fn nonstream(state: Arc<AppState>, job: Job, running: RunningGuard) -> Result<Response, ServerError> {
    let slot = state.slot.as_ref().expect("checked by create");
    let lease = slot.acquire().await.map_err(|e| {
        running.fail();
        e
    })?;
    let start = Instant::now();
    let Submitted { mut rx, prompt_tokens } = submit(&state, &lease, &job).map_err(|f| {
        running.fail();
        f.err
    })?;
    let deadline = Deadline::start(Some(Duration::from_secs(RESPONSES_TIMEOUT_SECS)));
    let mut first = true;
    let collected = generation::collect(&mut rx, &deadline, |_| {
        if first {
            state.metrics.ttft.observe(start.elapsed().as_secs_f64());
            first = false;
        }
    })
    .await;
    let collected = match collected {
        Ok(c) => c,
        Err(generation::CollectError::Engine(reason)) => {
            running.fail();
            return Err(ServerError::internal(generation::engine_error_message(reason.as_deref())));
        }
        Err(generation::CollectError::TimedOut { generated }) => {
            drop(rx);
            running.fail();
            return Err(ServerError::request_timeout(deadline.timeout(), prompt_tokens, generated as u32));
        }
    };
    drop(rx);
    let text = lease.pool.decode(&collected.ids).unwrap_or_default();
    drop(lease);

    let mut split = ToolCallSplitter::new();
    let mut shown = split.push(&text);
    let tail = split.finish();
    shown.push_str(&tail.text);
    let mut ids = ResponseIds::new();
    let mut output = output_items(&shown, tail.tool_section.as_deref(), &to_parsed, &job.custom, &mut ids);
    for item in output.iter_mut() {
        tag_namespace(item, &job.namespaces);
    }
    TOOL_CALLS.fetch_add(output.iter().filter(|i| is_call(i)).count() as u64, Ordering::Relaxed);

    let n_out = collected.ids.len();
    let usage = Usage { input_tokens: prompt_tokens as u64, cached_tokens: 0, output_tokens: n_out as u64 };
    let incomplete = incomplete_reason(collected.finish, job.cap, n_out);
    state.metrics.inc_success();
    state.metrics.add_tokens(prompt_tokens as u64, n_out as u64);
    state.metrics.request_latency.observe(start.elapsed().as_secs_f64());
    let body = completed_body(&ids, &job.model_id, job.created_at, output, usage, incomplete);
    Ok(Json(body).into_response())
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

type EventTx = mpsc::Sender<Result<Event, Infallible>>;

/// SSE body that takes ownership of the engine lease once the producer has
/// acquired it, so the lease drops exactly when the body drops (end of
/// stream or client disconnect), as with `LeasedStream` on chat.
pub struct ResponsesBody {
    rx: ReceiverStream<Result<Event, Infallible>>,
    lease_rx: Option<oneshot::Receiver<EngineLease>>,
    lease: Option<EngineLease>,
}

impl tokio_stream::Stream for ResponsesBody {
    type Item = Result<Event, Infallible>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;
        if let Some(lrx) = self.lease_rx.as_mut() {
            match std::pin::Pin::new(lrx).poll(cx) {
                Poll::Ready(Ok(l)) => {
                    self.lease = Some(l);
                    self.lease_rx = None;
                }
                Poll::Ready(Err(_)) => self.lease_rx = None,
                Poll::Pending => {}
            }
        }
        std::pin::Pin::new(&mut self.rx).poll_next(cx)
    }
}

impl ResponsesBody {
    /// True once the lease has moved into the body (tests).
    pub fn holds_lease(&self) -> bool {
        self.lease.is_some()
    }
}

fn stream_response(state: Arc<AppState>, job: Job, running: RunningGuard) -> Sse<ResponsesBody> {
    let (tx, rx) = mpsc::channel(64);
    let (lease_tx, lease_rx) = oneshot::channel();
    tokio::spawn(run_stream(state, job, running, lease_tx, tx));
    Sse::new(ResponsesBody { rx: ReceiverStream::new(rx), lease_rx: Some(lease_rx), lease: None })
}

/// Stamps events (`type`, `sequence_number`) and sends them; `false` once the client is gone.
struct Emitter {
    tx: EventTx,
    ev: EventBuilder,
}

impl Emitter {
    async fn send(&mut self, name: &str, body: Value) -> bool {
        let (n, b) = self.ev.event(name, body);
        self.tx.send(Ok(Event::default().event(n).data(b.to_string()))).await.is_ok()
    }
}

/// Await `fut`, sending `response.in_progress` every `period` meanwhile.
/// `None` when the client went away during a keepalive send.
async fn with_keepalive<F: Future>(fut: F, em: &mut Emitter, response: &Value, period: Duration) -> Option<F::Output> {
    let mut fut = std::pin::pin!(fut);
    let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
    loop {
        tokio::select! {
            out = &mut fut => return Some(out),
            _ = tick.tick() => {
                if !em.send("response.in_progress", json!({ "response": response })).await {
                    return None;
                }
            }
        }
    }
}

/// The open assistant message item of a stream.
struct OpenMessage {
    id: String,
    index: usize,
    text: String,
}

/// Text output state: whitespace before any real text is held, so a reply
/// that is only "\n<tool_call>..." does not produce an empty message item.
struct TextOut {
    msg: Option<OpenMessage>,
    pending: String,
}

impl TextOut {
    async fn emit(&mut self, em: &mut Emitter, ids: &mut ResponseIds, s: &str, force_open: bool) -> bool {
        if s.is_empty() && !force_open {
            return true;
        }
        let delta = match self.msg.as_mut() {
            Some(m) => {
                m.text.push_str(s);
                s.to_string()
            }
            None => {
                self.pending.push_str(s);
                if self.pending.trim().is_empty() && !force_open {
                    return true;
                }
                let id = ids.message_id();
                let ok = em
                    .send("response.output_item.added", json!({ "output_index": 0, "item": message_item(&id, "", "in_progress") }))
                    .await
                    && em
                        .send(
                            "response.content_part.added",
                            json!({ "item_id": id, "output_index": 0, "content_index": 0,
                                    "part": { "type": "output_text", "text": "", "annotations": [] } }),
                        )
                        .await;
                if !ok {
                    return false;
                }
                let text = std::mem::take(&mut self.pending);
                self.msg = Some(OpenMessage { id, index: 0, text: text.clone() });
                text
            }
        };
        if delta.is_empty() {
            return true;
        }
        let m = self.msg.as_ref().expect("opened above");
        em.send(
            "response.output_text.delta",
            json!({ "item_id": m.id, "output_index": m.index, "content_index": 0, "delta": delta, "logprobs": [] }),
        )
        .await
    }

    /// Close the message item; returns its final item (None if never opened).
    async fn close(&mut self, em: &mut Emitter) -> Option<Option<Value>> {
        let Some(m) = self.msg.take() else { return Some(None) };
        let part = json!({ "type": "output_text", "text": m.text, "annotations": [] });
        let item = message_item(&m.id, &m.text, "completed");
        let ok = em
            .send(
                "response.output_text.done",
                json!({ "item_id": m.id, "output_index": m.index, "content_index": 0, "text": m.text, "logprobs": [] }),
            )
            .await
            && em
                .send("response.content_part.done", json!({ "item_id": m.id, "output_index": m.index, "content_index": 0, "part": part }))
                .await
            && em.send("response.output_item.done", json!({ "output_index": m.index, "item": item })).await;
        ok.then_some(Some(item))
    }
}

async fn send_failed(em: &mut Emitter, ids: &ResponseIds, model: &str, code: &str, message: &str, running: &RunningGuard) {
    running.fail();
    let mut body = failed_body(ids, model, message);
    body["error"]["code"] = Value::String(code.to_string());
    let _ = em.send("response.failed", json!({ "response": body })).await;
}

async fn run_stream(
    state: Arc<AppState>,
    job: Job,
    running: RunningGuard,
    lease_tx: oneshot::Sender<EngineLease>,
    tx: EventTx,
) {
    let mut em = Emitter { tx, ev: EventBuilder::new() };
    let mut ids = ResponseIds::new();
    let created = created_body(&ids, &job.model_id, job.created_at);
    if !em.send("response.created", json!({ "response": created })).await
        || !em.send("response.in_progress", json!({ "response": created })).await
    {
        return;
    }
    let period = Duration::from_secs(KEEPALIVE_SECS);
    let slot = state.slot.as_ref().expect("checked by create");

    // Acquire inside the stream: loading time is covered by keepalives.
    let lease = match with_keepalive(slot.acquire(), &mut em, &created, period).await {
        None => return,
        Some(Ok(l)) => l,
        Some(Err(e)) => return send_failed(&mut em, &ids, &job.model_id, "server_error", &e.message, &running).await,
    };
    let start = Instant::now();
    let Submitted { mut rx, prompt_tokens } = match submit(&state, &lease, &job) {
        Ok(s) => s,
        Err(f) => return send_failed(&mut em, &ids, &job.model_id, f.code, &f.err.message, &running).await,
    };
    let detok = lease.detokenizer();
    // Hand the lease to the body; if the body is gone, the request is over.
    if lease_tx.send(lease).is_err() {
        return;
    }
    let decode = |ids: &[u32]| detok.decode(ids).unwrap_or_default();

    let deadline = Deadline::start(Some(Duration::from_secs(RESPONSES_TIMEOUT_SECS)));
    let mut dec = IncrementalDecoder::default();
    let mut split = ToolCallSplitter::new();
    let mut text = TextOut { msg: None, pending: String::new() };
    let mut n_out = 0usize;
    let mut finish = None;
    loop {
        let next = if n_out == 0 {
            // Prefill: keep Codex's idle timer alive until the first token.
            match with_keepalive(deadline.recv(&mut rx), &mut em, &created, period).await {
                Some(r) => r,
                None => return,
            }
        } else {
            deadline.recv(&mut rx).await
        };
        match next {
            Ok(Some(tok)) => {
                if tok.finish_reason == Some(FinishReason::Error) {
                    tracing::error!("responses stream failed: model forward pass error");
                    let msg = "inference failed: model forward pass error (see server logs)";
                    return send_failed(&mut em, &ids, &job.model_id, "server_error", msg, &running).await;
                }
                if n_out == 0 {
                    state.metrics.ttft.observe(start.elapsed().as_secs_f64());
                }
                n_out += 1;
                let piece = dec.push(tok.token_id, decode);
                let shown = split.push(&piece);
                if !text.emit(&mut em, &mut ids, &shown, false).await {
                    return;
                }
                if let Some(r) = tok.finish_reason {
                    finish = Some(r);
                    break;
                }
            }
            Ok(None) => break,
            Err(TimedOut) => {
                drop(rx);
                let msg = crate::error::timeout_message(deadline.timeout(), n_out as u32);
                return send_failed(&mut em, &ids, &job.model_id, "server_error", &msg, &running).await;
            }
        }
    }
    drop(rx);

    let rest = dec.finish(decode);
    let shown = split.push(&rest);
    if !text.emit(&mut em, &mut ids, &shown, false).await {
        return;
    }
    let tail = split.finish();
    let calls = tail.tool_section.as_deref().and_then(to_parsed).filter(|c| !c.is_empty()).unwrap_or_default();
    let mut leftover = tail.text;
    if calls.is_empty() {
        // An unparseable tool section is plain text after all.
        if let Some(sec) = tail.tool_section {
            leftover.push_str(&sec);
        }
    }
    // With no calls the response must still carry a message item.
    if !text.emit(&mut em, &mut ids, &leftover, calls.is_empty()).await {
        return;
    }
    let mut output = Vec::new();
    match text.close(&mut em).await {
        None => return,
        Some(Some(item)) => output.push(item),
        Some(None) => {}
    }

    for call in &calls {
        let index = output.len();
        let item_id = ids.call_item_id();
        let call_id = ids.call_id();
        let custom = job.custom.contains(&call.name);
        let empty = ParsedCall { name: call.name.clone(), arguments: String::new() };
        let mut added = call_item(&item_id, &call_id, &empty, custom, "in_progress");
        let mut done = call_item(&item_id, &call_id, call, custom, "completed");
        tag_namespace(&mut added, &job.namespaces);
        tag_namespace(&mut done, &job.namespaces);
        let (delta_ev, done_ev, payload_key, payload) = if custom {
            let input = done["input"].as_str().unwrap_or_default().to_string();
            ("response.custom_tool_call_input.delta", "response.custom_tool_call_input.done", "input", input)
        } else {
            ("response.function_call_arguments.delta", "response.function_call_arguments.done", "arguments", call.arguments.clone())
        };
        let ok = em.send("response.output_item.added", json!({ "output_index": index, "item": added })).await
            && em.send(delta_ev, json!({ "item_id": item_id, "output_index": index, "delta": payload })).await
            && em.send(done_ev, json!({ "item_id": item_id, "output_index": index, payload_key: payload })).await
            && em.send("response.output_item.done", json!({ "output_index": index, "item": done })).await;
        if !ok {
            return;
        }
        output.push(done);
    }
    TOOL_CALLS.fetch_add(calls.len() as u64, Ordering::Relaxed);

    let usage = Usage { input_tokens: prompt_tokens as u64, cached_tokens: 0, output_tokens: n_out as u64 };
    let incomplete = incomplete_reason(finish, job.cap, n_out);
    state.metrics.inc_success();
    state.metrics.add_tokens(prompt_tokens as u64, n_out as u64);
    state.metrics.request_latency.observe(start.elapsed().as_secs_f64());
    let name = if incomplete.is_some() { "response.incomplete" } else { "response.completed" };
    let body = completed_body(&ids, &job.model_id, job.created_at, output, usage, incomplete);
    let _ = em.send(name, json!({ "response": body })).await;
    drop(running);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sys(t: &str) -> ChatMessage {
        system(t.to_string())
    }
    fn user(t: &str) -> ChatMessage {
        ChatMessage { role: "user".into(), content: Some(MessageContent::Text(t.into())), tool_call_id: None, tool_calls: None, name: None, reasoning_content: None }
    }

    #[test]
    fn merge_puts_own_system_first_then_injected() {
        let v = merge_leading_system(vec![sys("TOOLS"), sys("FMT"), sys("CODEX"), user("hi"), sys("later")], 2);
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].content_str(), "CODEX\n\nTOOLS\n\nFMT");
        assert_eq!(v[1].content_str(), "hi");
        assert_eq!(v[2].content_str(), "later");
        let v = merge_leading_system(vec![sys("TOOLS"), user("hi")], 1);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].content_str(), "TOOLS");
    }

    #[test]
    fn incomplete_only_for_user_cap() {
        assert_eq!(incomplete_reason(Some(FinishReason::MaxTokens), Some(8), 8), Some("max_output_tokens"));
        assert_eq!(incomplete_reason(Some(FinishReason::MaxTokens), None, 900), None);
        assert_eq!(incomplete_reason(Some(FinishReason::EndOfSequence), Some(8), 3), None);
        // Context end before the user's cap: not the user's cap.
        assert_eq!(incomplete_reason(Some(FinishReason::MaxTokens), Some(100), 40), None);
    }

    #[test]
    fn metrics_text_has_all_series() {
        let t = metrics_text();
        for s in [
            "crabinfer_responses_requests_total{stream=\"true\"}",
            "crabinfer_responses_requests_total{stream=\"false\"}",
            "crabinfer_responses_tool_calls_total",
            "crabinfer_responses_tool_outputs_total",
            "crabinfer_responses_failed_total",
        ] {
            assert!(t.lines().any(|l| l.starts_with(&format!("{s} "))), "{s} missing:\n{t}");
        }
    }

    // Real time with a short period (tokio's paused clock needs `test-util`).
    #[tokio::test]
    async fn keepalive_every_period_until_done() {
        let (tx, mut rx) = mpsc::channel(16);
        let mut em = Emitter { tx, ev: EventBuilder::new() };
        let resp = json!({ "id": "resp_x" });
        let period = Duration::from_millis(100);
        let slow = tokio::time::sleep(Duration::from_millis(350));
        let out = with_keepalive(async { slow.await; 7 }, &mut em, &resp, period).await;
        assert_eq!(out, Some(7));
        drop(em);
        let mut names = Vec::new();
        while let Some(Ok(_ev)) = rx.recv().await {
            names.push(());
        }
        // Ticks at 100, 200, 300 ms (none at 0).
        assert!((2..=4).contains(&names.len()), "{} keepalives", names.len());
    }

    #[tokio::test]
    async fn keepalive_stops_when_client_gone() {
        let (tx, rx) = mpsc::channel(16);
        drop(rx);
        let mut em = Emitter { tx, ev: EventBuilder::new() };
        let never = std::future::pending::<()>();
        let out = with_keepalive(never, &mut em, &json!({}), Duration::from_millis(10)).await;
        assert!(out.is_none());
    }
}
