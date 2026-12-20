//! Engine lifecycle admin endpoints (17-11): `POST /load` and `POST /unload`.
//!
//! Both sit behind [`admin_guard`] (Pitfall 9: the router is
//! `CorsLayer::permissive()` with no API key, so any web page could POST
//! here). A request with an `Origin` header is accepted only when the origin's
//! host is exactly `localhost`, `127.0.0.1` or `[::1]` (case-insensitive);
//! `Origin: null` (sandboxed iframes, `file://` pages) and unparseable values
//! are refused with 403. `Content-Type: application/json` is required (415),
//! which also forces a CORS preflight for browsers. Requests without an
//! `Origin` (curl, SDKs) are unaffected.

use crate::engine_slot::UnloadReason;
use crate::error::ServerError;
use crate::state::AppState;
use axum::extract::{Query, State};
use axum::http::header::{CONTENT_TYPE, ORIGIN};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;

/// `?wait=true` waits this long.
pub const DEFAULT_UNLOAD_WAIT_SECS: u64 = 300;
/// Upper bound on `?wait=<secs>`.
pub const MAX_UNLOAD_WAIT_SECS: u64 = 3600;

/// Host part of an `Origin` value (`scheme://host[:port]`), lowercased.
/// None for `null` and anything that is not a plain origin.
fn origin_host(origin: &str) -> Option<String> {
    let (scheme, authority) = origin.trim().split_once("://")?;
    let scheme_ok = !scheme.is_empty()
        && scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    // An origin has no userinfo, path, query or fragment.
    if !scheme_ok || authority.is_empty() || authority.contains(['/', '?', '#', '@', ' ']) {
        return None;
    }
    let (host, port): (&str, &str) = if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        (&authority[..end + 2], &rest[end + 1..])
    } else {
        match authority.find(':') {
            Some(i) => (&authority[..i], &authority[i..]),
            None => (authority, ""),
        }
    };
    if !port.is_empty() {
        let digits = port.strip_prefix(':')?;
        if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
    }
    if host.is_empty() {
        return None;
    }
    Some(host.to_ascii_lowercase())
}

/// Cross-origin and content-type guard for the admin endpoints.
pub fn admin_guard(headers: &HeaderMap) -> Result<(), ServerError> {
    if let Some(origin) = headers.get(ORIGIN) {
        let host = origin.to_str().ok().and_then(origin_host);
        let local = matches!(host.as_deref(), Some("localhost" | "127.0.0.1" | "[::1]"));
        if !local {
            return Err(ServerError::forbidden(format!(
                "admin endpoints accept only localhost origins (got Origin: {})",
                origin.to_str().unwrap_or("<non-ascii>")
            )));
        }
    }
    let ct = headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    let mime = ct.split(';').next().unwrap_or("").trim();
    if !mime.eq_ignore_ascii_case("application/json") {
        return Err(ServerError::unsupported_media_type("Content-Type: application/json required"));
    }
    Ok(())
}

#[derive(Debug, Deserialize, Default)]
pub struct UnloadQuery {
    /// `true` (300 s), `<secs>` (capped at 3600), `0`/`false`/absent = no wait.
    pub wait: Option<String>,
}

/// Parse `?wait=`.
pub fn parse_wait(v: Option<&str>) -> Result<Option<Duration>, ServerError> {
    let Some(v) = v.map(str::trim) else { return Ok(None) };
    match v.to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" => Ok(None),
        "true" | "yes" => Ok(Some(Duration::from_secs(DEFAULT_UNLOAD_WAIT_SECS))),
        s => s
            .parse::<u64>()
            .map(|n| Some(Duration::from_secs(n.min(MAX_UNLOAD_WAIT_SECS))))
            .map_err(|_| ServerError::bad_request(format!("invalid wait={v:?} (expected true or seconds)"))),
    }
}

fn slot_of(state: &AppState) -> Result<&Arc<crate::engine_slot::EngineSlot>, ServerError> {
    state
        .slot
        .as_ref()
        .ok_or_else(|| ServerError::bad_request("model load/unload requires --serving"))
}

/// POST /load: load the model (idempotent; joins a load in flight).
pub async fn load_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    admin_guard(&headers)?;
    let slot = slot_of(&state)?;
    let out = slot.load().await?;
    Ok(Json(json!({
        "status": "loaded",
        "model": state.model_id(),
        "already_loaded": out.already_loaded,
        "load_seconds": out.load_secs,
    })))
}

/// POST /unload[?wait=..]: 409 while requests hold the engine (unless they
/// finish within `wait`), else tear the engine down and report the gate.
pub async fn unload_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<UnloadQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, ServerError> {
    admin_guard(&headers)?;
    let slot = slot_of(&state)?;
    let wait = parse_wait(q.wait.as_deref())?;
    let out = slot.unload(wait, UnloadReason::Api).await?;
    Ok(Json(json!({
        "status": "unloaded",
        "already_unloaded": out.already_unloaded,
        "teardown_seconds": out.teardown_secs,
        "engines_live": out.engines_live_after,
        "cuda_context_active": out.cuda_context_active,
        "pinned_host_bytes": out.pinned_host_bytes,
        "gate": out.gate,
        "gate_ok": out.gate_ok,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderValue, StatusCode};

    fn h(origin: Option<&str>, ct: Option<&str>) -> HeaderMap {
        let mut m = HeaderMap::new();
        if let Some(o) = origin {
            m.insert(ORIGIN, HeaderValue::from_str(o).unwrap());
        }
        if let Some(c) = ct {
            m.insert(CONTENT_TYPE, HeaderValue::from_str(c).unwrap());
        }
        m
    }

    fn status(r: Result<(), ServerError>) -> StatusCode {
        r.err().map_or(StatusCode::OK, |e| e.status)
    }

    const JSON: Option<&str> = Some("application/json");

    #[test]
    fn admin_guard_no_origin_json_ok() {
        assert_eq!(status(admin_guard(&h(None, JSON))), StatusCode::OK);
        assert_eq!(status(admin_guard(&h(None, Some("application/json; charset=utf-8")))), StatusCode::OK);
        assert_eq!(status(admin_guard(&h(None, Some("Application/JSON")))), StatusCode::OK);
    }

    #[test]
    fn admin_guard_local_origins_ok() {
        for o in ["http://localhost:3000", "http://127.0.0.1", "http://[::1]:8080", "HTTP://LOCALHOST", "https://localhost"] {
            assert_eq!(status(admin_guard(&h(Some(o), JSON))), StatusCode::OK, "{o}");
        }
    }

    #[test]
    fn admin_guard_foreign_origins_403() {
        for o in [
            "http://evil.example",
            "http://localhost.evil.example",
            "http://127.0.0.1.evil.example",
            "null",
            "NULL",
            "",
            "localhost",
            "http://",
            "http://localhost:abc",
            "http://user@localhost",
            "http://localhost/path",
            "http://[::1",
            "http://[::2]",
            "file://",
        ] {
            let e = admin_guard(&h(Some(o), JSON)).expect_err(o);
            assert_eq!(e.status, StatusCode::FORBIDDEN, "{o}");
            assert_eq!(e.error_type, "forbidden");
        }
    }

    #[test]
    fn admin_guard_content_type_415() {
        for ct in [Some("text/plain"), None, Some("application/jsonx"), Some("application/x-www-form-urlencoded")] {
            let e = admin_guard(&h(None, ct)).expect_err("415");
            assert_eq!(e.status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{ct:?}");
        }
        // The origin check runs first.
        assert_eq!(status(admin_guard(&h(Some("http://evil.example"), Some("text/plain")))), StatusCode::FORBIDDEN);
    }

    #[test]
    fn admin_parse_wait() {
        assert_eq!(parse_wait(None).unwrap(), None);
        assert_eq!(parse_wait(Some("0")).unwrap(), None);
        assert_eq!(parse_wait(Some("false")).unwrap(), None);
        assert_eq!(parse_wait(Some("true")).unwrap(), Some(Duration::from_secs(300)));
        assert_eq!(parse_wait(Some("1")).unwrap(), Some(Duration::from_secs(1)));
        assert_eq!(parse_wait(Some("5")).unwrap(), Some(Duration::from_secs(5)));
        assert_eq!(parse_wait(Some("99999")).unwrap(), Some(Duration::from_secs(3600)));
        assert_eq!(parse_wait(Some("soon")).unwrap_err().status, StatusCode::BAD_REQUEST);
    }
}
