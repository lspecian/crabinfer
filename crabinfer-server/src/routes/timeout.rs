//! Per-request generation deadline (`--request-timeout-secs`).
//!
//! A request still generating at the deadline is an error, not a normal
//! finish: non-streaming endpoints answer HTTP 504
//! ([`ServerError::request_timeout`](crate::error::ServerError::request_timeout)),
//! streams end with an error event. Callers drop the engine receiver on
//! timeout, which cancels the sequence on the engine's next step.

use std::time::Duration;

use axum::response::sse::Event;
use serde_json::json;
use tokio::sync::mpsc::{Receiver, UnboundedReceiver};

use crate::error::timeout_message;

/// The deadline passed before the next token arrived.
#[derive(Debug, Clone, Copy)]
pub struct TimedOut;

/// Deadline of one request, started when the request is submitted.
#[derive(Debug, Clone, Copy)]
pub struct Deadline {
    timeout: Option<Duration>,
    at: Option<tokio::time::Instant>,
}

impl Deadline {
    /// Start the clock; `None` = no timeout.
    pub fn start(timeout: Option<Duration>) -> Self {
        Self { timeout, at: timeout.map(|t| tokio::time::Instant::now() + t) }
    }

    /// The configured timeout (zero when there is none).
    pub fn timeout(&self) -> Duration {
        self.timeout.unwrap_or_default()
    }

    /// Next item of `rx`, or [`TimedOut`] once the deadline has passed.
    pub async fn recv<T, R: RecvNext<T>>(&self, rx: &mut R) -> Result<Option<T>, TimedOut> {
        match self.at {
            Some(at) => tokio::time::timeout_at(at, rx.recv_next()).await.map_err(|_| TimedOut),
            None => Ok(rx.recv_next().await),
        }
    }
}

/// A tokio mpsc receiver, bounded or unbounded (the engine's token stream
/// is unbounded: `crabinfer_core::serving::engine_loop::TokenReceiver`).
pub trait RecvNext<T> {
    fn recv_next(&mut self) -> impl std::future::Future<Output = Option<T>> + Send + '_;
}

impl<T: Send> RecvNext<T> for Receiver<T> {
    fn recv_next(&mut self) -> impl std::future::Future<Output = Option<T>> + Send + '_ {
        self.recv()
    }
}

impl<T: Send> RecvNext<T> for UnboundedReceiver<T> {
    fn recv_next(&mut self) -> impl std::future::Future<Output = Option<T>> + Send + '_ {
        self.recv()
    }
}

/// OpenAI-style stream error payload (`data: {"error": {...}}`), sent in
/// place of the final `finish_reason` chunk, followed by `data: [DONE]`.
pub fn openai_stream_error(timeout: Duration, prompt_tokens: u32, completion_tokens: u32) -> Event {
    let body = json!({
        "error": {
            "message": timeout_message(timeout, completion_tokens),
            "type": "timeout",
            "code": 504,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    });
    Event::default().data(body.to_string())
}

/// Anthropic-style stream error (`event: error`, `timeout_error`), which
/// ends the stream instead of `message_delta` / `message_stop`.
pub fn anthropic_stream_error(timeout: Duration, input_tokens: u32, output_tokens: u32) -> Event {
    let body = json!({
        "type": "error",
        "error": {
            "type": "timeout_error",
            "message": timeout_message(timeout, output_tokens),
        },
        "usage": { "input_tokens": input_tokens, "output_tokens": output_tokens },
    });
    Event::default().event("error").data(body.to_string())
}
