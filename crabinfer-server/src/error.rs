use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

/// Server error type that converts CrabInferError into HTTP responses
#[derive(Debug)]
pub struct ServerError {
    pub status: StatusCode,
    pub message: String,
    /// OpenAI `error.type` (default `server_error`).
    pub error_type: &'static str,
    /// Extra fields merged into the `error` object (e.g. token counts).
    pub details: Option<serde_json::Map<String, serde_json::Value>>,
    /// `Retry-After` header value in seconds (17-04: load timeout 503).
    pub retry_after: Option<u64>,
}

impl ServerError {
    fn with_status(status: StatusCode, msg: impl Into<String>) -> Self {
        Self { status, message: msg.into(), error_type: "server_error", details: None, retry_after: None }
    }

    /// HTTP 504: generation exceeded the server's request timeout
    /// (`--request-timeout-secs`). The engine-side sequence has been
    /// cancelled; `completion_tokens` were generated before the deadline.
    pub fn request_timeout(timeout: std::time::Duration, prompt_tokens: u32, completion_tokens: u32) -> Self {
        let mut details = serde_json::Map::new();
        details.insert("prompt_tokens".into(), json!(prompt_tokens));
        details.insert("completion_tokens".into(), json!(completion_tokens));
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: timeout_message(timeout, completion_tokens),
            error_type: "timeout",
            details: Some(details),
            retry_after: None,
        }
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self::with_status(StatusCode::INTERNAL_SERVER_ERROR, msg)
    }

    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::with_status(StatusCode::BAD_REQUEST, msg)
    }

    pub fn service_unavailable(msg: impl Into<String>) -> Self {
        Self::with_status(StatusCode::SERVICE_UNAVAILABLE, msg)
    }

    pub fn too_many_requests(msg: impl Into<String>) -> Self {
        Self::with_status(StatusCode::TOO_MANY_REQUESTS, msg)
    }

    /// HTTP 409 with `error.type = "conflict"` (e.g. `/unload` while requests are active).
    pub fn conflict(msg: impl Into<String>) -> Self {
        Self { error_type: "conflict", ..Self::with_status(StatusCode::CONFLICT, msg) }
    }

    /// HTTP 403 with `error.type = "forbidden"` (admin guard: foreign Origin).
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self { error_type: "forbidden", ..Self::with_status(StatusCode::FORBIDDEN, msg) }
    }

    /// HTTP 415 (admin guard: Content-Type must be application/json).
    pub fn unsupported_media_type(msg: impl Into<String>) -> Self {
        Self { error_type: "unsupported_media_type", ..Self::with_status(StatusCode::UNSUPPORTED_MEDIA_TYPE, msg) }
    }

    /// HTTP 503 with a `Retry-After: <secs>` header (e.g. the model load
    /// exceeded `load_timeout`; the load keeps running in the background).
    pub fn service_unavailable_retry(msg: impl Into<String>, secs: u64) -> Self {
        Self { retry_after: Some(secs), ..Self::with_status(StatusCode::SERVICE_UNAVAILABLE, msg) }
    }
}

impl ServerError {
    /// Map a serving-engine submit error: overload -> 429, a prompt that
    /// does not fit `max_model_len` -> 400, anything else -> 500.
    pub fn from_engine(e: crabinfer_core::serving::engine_loop::EngineError) -> Self {
        use crabinfer_core::serving::engine_loop::EngineError;
        match e {
            EngineError::Overloaded => Self::too_many_requests("server is overloaded, try again later"),
            EngineError::PromptTooLong { .. } | EngineError::InvalidRequest(_) => Self::bad_request(e.to_string()),
            _ => Self::internal(format!("engine error: {e}")),
        }
    }
}

/// Human-readable timeout message shared by the HTTP 504 body and the
/// streaming error events.
pub fn timeout_message(timeout: std::time::Duration, completion_tokens: u32) -> String {
    let t = if timeout.subsec_nanos() == 0 {
        format!("{}s", timeout.as_secs())
    } else {
        format!("{:.3}s", timeout.as_secs_f64())
    };
    format!(
        "request timed out after {t} ({completion_tokens} tokens generated); raise --request-timeout-secs (0 = no timeout)"
    )
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let mut error = serde_json::Map::new();
        error.insert("message".into(), json!(self.message));
        error.insert("type".into(), json!(self.error_type));
        error.insert("code".into(), json!(self.status.as_u16()));
        if let Some(d) = self.details {
            error.extend(d);
        }
        let body = json!({ "error": error });
        let mut resp = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after {
            resp.headers_mut().insert(axum::http::header::RETRY_AFTER, secs.into());
        }
        resp
    }
}

impl From<crabinfer_core::CrabInferError> for ServerError {
    fn from(err: crabinfer_core::CrabInferError) -> Self {
        use crabinfer_core::CrabInferError;
        match &err {
            CrabInferError::ModelNotFound => ServerError::bad_request(err.to_string()),
            CrabInferError::InvalidConfig => ServerError::bad_request(err.to_string()),
            CrabInferError::ContextOverflow => ServerError::bad_request(err.to_string()),
            CrabInferError::OutOfMemory { .. } => ServerError::service_unavailable(err.to_string()),
            CrabInferError::ModelTooLarge { .. } => ServerError::bad_request(err.to_string()),
            _ => ServerError::internal(err.to_string()),
        }
    }
}
