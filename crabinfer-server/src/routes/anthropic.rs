use crate::chat_template::apply_chat_template;
use crate::engine_slot::{EngineLease, LeasedStream, SseBody};
use crate::error::ServerError;
use crate::state::AppState;
use crate::types::anthropic::*;
use crate::types::common::ChatMessage;
use super::openai::resolve_architecture;
use super::timeout::{anthropic_stream_error, Deadline, TimedOut};
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::Json;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_stream::wrappers::ReceiverStream;

/// Build the templated chat messages for a request: normalized system prompt
/// (billing-header lines stripped when enabled) followed by the flattened
/// conversation. Shared by the streaming and non-streaming paths.
fn build_messages(req: &MessagesRequest, state: &AppState) -> Vec<ChatMessage> {
    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if let Some(ref system) = req.system {
        let (text, changed) =
            crate::prompt_normalize::normalize_system(system, state.normalize_agent_headers);
        if changed {
            state
                .metrics
                .prompt_normalized_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(text) = text {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(text.into()),
                tool_call_id: None,
                tool_calls: None,
                name: None,
                reasoning_content: None,
            });
        }
    }
    messages.extend(req.messages.iter().map(AnthropicMessage::to_chat_message));
    messages
}

/// Undoes `inc_request`'s running count when the request ends (drop), on
/// every path of `/v1/messages`; streams move it into their producer task.
struct RunningGuard(Arc<AppState>);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.0.metrics.dec_running();
    }
}

/// POST /v1/messages
pub async fn messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MessagesRequest>,
) -> Result<axum::response::Response, ServerError> {
    state.metrics.inc_request();
    let running = RunningGuard(state.clone());
    if state.features().vision && req.has_images() {
        state.metrics.inc_error();
        drop(running);
        return Err(ServerError::bad_request(super::responses::IMAGES_CHAT_ONLY));
    }

    if req.stream == Some(true) {
        return Ok(messages_stream(state, req, running).await?.into_response());
    }

    let messages = build_messages(&req, &state);

    // ── Serving engine path (continuous batching) ──
    if let Some(slot) = state.slot.as_ref() {
        let lease = slot.acquire().await.inspect_err(|_| state.metrics.inc_error())?;
        let r = serving_messages(&state, &lease.pool, &messages, &req).await;
        drop(running);
        return r;
    }

    // ── Legacy engine path ──
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| ServerError::internal("no engine available"))?;

    let _lock = state.inference_lock.lock().await;

    let architecture = resolve_architecture(&state);
    let prompt = apply_chat_template(&architecture, &messages);
    let temperature = req.temperature.unwrap_or(0.7);

    let engine = Arc::clone(engine);
    let max_tokens = req.max_tokens;
    let result = tokio::task::spawn_blocking(move || {
        engine.reset();
        engine.complete(prompt, max_tokens, temperature)
    })
    .await
    .map_err(|e| {
        state.metrics.inc_error();
        ServerError::internal(format!("task join error: {}", e))
    })?
    .map_err(|e| {
        state.metrics.inc_error();
        ServerError::from(e)
    })?;

    let input_tokens = estimate_tokens_anthropic(&messages);
    let output_tokens = (result.len() / 4).max(1) as u32;
    state.metrics.inc_success();
    state
        .metrics
        .add_tokens(input_tokens as u64, output_tokens as u64);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let response = MessagesResponse {
        id: format!("msg_{}", now),
        type_field: "message".to_string(),
        role: "assistant".to_string(),
        content: vec![ContentBlock {
            type_field: "text".to_string(),
            text: result,
        }],
        model: state.model_id(),
        stop_reason: "end_turn".to_string(),
        usage: AnthropicUsage {
            input_tokens,
            output_tokens,
        },
    };

    Ok(Json(response).into_response())
}

/// Non-streaming messages via the serving engine.
async fn serving_messages(
    state: &AppState,
    engine: &crabinfer_core::serving::worker_pool::WorkerPool,
    messages: &[ChatMessage],
    req: &MessagesRequest,
) -> Result<axum::response::Response, ServerError> {
    use crabinfer_core::serving::sequence::SamplingParams;

    let architecture = resolve_architecture(&state);
    let prompt = apply_chat_template(&architecture, messages);

    let prompt_tokens = engine
        .encode(&prompt)
        .map_err(|e| ServerError::internal(format!("tokenization failed: {e}")))?;
    let input_tokens = prompt_tokens.len() as u32;
    let pin_prefix_tokens = state.system_prefix.hint(&architecture, &messages, &prompt_tokens, |s| {
        engine.encode(s).map_err(|e| e.to_string())
    });

    let max_tokens = req.max_tokens as usize;
    let temperature = req.temperature.unwrap_or(0.7);
    let top_p = req.top_p.unwrap_or(0.9);

    // Parse optional LoRA adapter from model field (e.g., "model:adapter")
    let (_base_model, lora_adapter) = crabinfer_core::serving::lora::parse_model_adapter(&req.model);
    let lora_adapter = lora_adapter.map(|s| s.to_string());

    let params = SamplingParams {
        temperature,
        top_p,
        max_tokens,
        lora_adapter,
        cache_salt: req.cache_salt.clone(),
        pin_prefix_tokens,
        ..SamplingParams::default()
    };

    let mut rx = engine
        .submit(prompt_tokens, params)
        .map_err(ServerError::from_engine)?;

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut stop_reason = "end_turn".to_string();
    let deadline = Deadline::start(state.request_timeout);

    loop {
        let tok = match deadline.recv(&mut rx).await {
            Ok(Some(tok)) => tok,
            Ok(None) => break,
            Err(TimedOut) => {
                // Dropping rx cancels the sequence on the engine's next step.
                drop(rx);
                tracing::warn!(
                    "Messages request timed out after {:?} ({} tokens generated)",
                    deadline.timeout(),
                    generated_ids.len()
                );
                state.metrics.inc_error();
                return Err(ServerError::request_timeout(deadline.timeout(), input_tokens, generated_ids.len() as u32));
            }
        };
        if tok.finish_reason == Some(crabinfer_core::serving::sequence::FinishReason::Error) {
            state.metrics.inc_error();
            return Err(ServerError::internal("inference failed: model forward pass error (see server logs)"));
        }
        generated_ids.push(tok.token_id);
        if let Some(reason) = tok.finish_reason {
            stop_reason = finish_reason_to_anthropic(reason).to_string();
            break;
        }
    }

    let completion_text = engine.decode(&generated_ids).unwrap_or_default();
    let output_tokens = generated_ids.len() as u32;

    state.metrics.inc_success();
    state
        .metrics
        .add_tokens(input_tokens as u64, output_tokens as u64);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let response = MessagesResponse {
        id: format!("msg_{}", now),
        type_field: "message".to_string(),
        role: "assistant".to_string(),
        content: vec![ContentBlock {
            type_field: "text".to_string(),
            text: completion_text,
        }],
        model: state.model_id(),
        stop_reason,
        usage: AnthropicUsage {
            input_tokens,
            output_tokens,
        },
    };

    Ok(Json(response).into_response())
}

/// Streaming variant of messages
async fn messages_stream(
    state: Arc<AppState>,
    req: MessagesRequest,
    running: RunningGuard,
) -> Result<
    Sse<axum::response::sse::KeepAliveStream<SseBody>>,
    ServerError,
> {
    let messages = build_messages(&req, &state);

    // ── Serving engine path ──
    if let Some(slot) = state.slot.as_ref() {
        let lease = slot.acquire().await.inspect_err(|_| state.metrics.inc_error())?;
        return serving_messages_stream(state.clone(), lease, messages, req, running).await;
    }

    // ── Legacy engine path ──
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| ServerError::internal("no engine available"))?;

    let architecture = resolve_architecture(&state);
    let model_id = state.model_id();

    let prompt = apply_chat_template(&architecture, &messages);
    let max_tokens = req.max_tokens;
    let input_tokens = estimate_tokens_anthropic(&messages);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let msg_id = format!("msg_{}", now);

    let (tx, rx) = tokio::sync::mpsc::channel(32);
    let engine = Arc::clone(engine);

    tokio::spawn(async move {
        let _running = running;
        let _lock = state.inference_lock.lock().await;

        let engine_reset = Arc::clone(&engine);
        let _ = tokio::task::spawn_blocking(move || engine_reset.reset()).await;

        // 1. message_start
        let start_event = MessageStartEvent {
            type_field: "message_start".to_string(),
            message: MessageStartBody {
                id: msg_id.clone(),
                type_field: "message".to_string(),
                role: "assistant".to_string(),
                content: vec![],
                model: model_id.clone(),
                stop_reason: None,
                usage: AnthropicUsage {
                    input_tokens,
                    output_tokens: 0,
                },
            },
        };
        if let Ok(json) = serde_json::to_string(&start_event) {
            let _ = tx
                .send(Ok(Event::default().event("message_start").data(json)))
                .await;
        }

        // 2. content_block_start
        let block_start = ContentBlockStartEvent {
            type_field: "content_block_start".to_string(),
            index: 0,
            content_block: ContentBlock {
                type_field: "text".to_string(),
                text: String::new(),
            },
        };
        if let Ok(json) = serde_json::to_string(&block_start) {
            let _ = tx
                .send(Ok(Event::default().event("content_block_start").data(json)))
                .await;
        }

        // 3. content_block_delta (stream tokens)
        let prompt_clone = prompt.clone();
        let mut output_tokens = 0u32;
        loop {
            if output_tokens >= max_tokens {
                break;
            }

            let engine_tok = Arc::clone(&engine);
            let prompt_for_tok = prompt_clone.clone();

            let token_result =
                tokio::task::spawn_blocking(move || engine_tok.next_token(prompt_for_tok)).await;

            match token_result {
                Ok(Ok(Some(tok))) => {
                    if tok.is_end_of_sequence {
                        break;
                    }
                    output_tokens += 1;

                    let delta_event = ContentBlockDeltaEvent {
                        type_field: "content_block_delta".to_string(),
                        index: 0,
                        delta: TextDelta {
                            type_field: "text_delta".to_string(),
                            text: tok.text,
                        },
                    };
                    if let Ok(json) = serde_json::to_string(&delta_event) {
                        if tx
                            .send(Ok(Event::default()
                                .event("content_block_delta")
                                .data(json)))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                }
                Ok(Ok(None)) => break,
                Ok(Err(_)) | Err(_) => break,
            }
        }

        // 4. content_block_stop
        let block_stop = ContentBlockStopEvent {
            type_field: "content_block_stop".to_string(),
            index: 0,
        };
        if let Ok(json) = serde_json::to_string(&block_stop) {
            let _ = tx
                .send(Ok(Event::default().event("content_block_stop").data(json)))
                .await;
        }

        // 5. message_delta
        let msg_delta = MessageDeltaEvent {
            type_field: "message_delta".to_string(),
            delta: MessageDelta {
                stop_reason: "end_turn".to_string(),
            },
            usage: AnthropicUsage {
                input_tokens,
                output_tokens,
            },
        };
        if let Ok(json) = serde_json::to_string(&msg_delta) {
            let _ = tx
                .send(Ok(Event::default().event("message_delta").data(json)))
                .await;
        }

        // 6. message_stop
        let msg_stop = MessageStopEvent {
            type_field: "message_stop".to_string(),
        };
        if let Ok(json) = serde_json::to_string(&msg_stop) {
            let _ = tx
                .send(Ok(Event::default().event("message_stop").data(json)))
                .await;
        }
    });

    Ok(Sse::new(LeasedStream::new(ReceiverStream::new(rx), None)).keep_alive(KeepAlive::default()))
}

/// Streaming messages via the serving engine.
async fn serving_messages_stream(
    state: Arc<AppState>,
    lease: EngineLease,
    messages: Vec<ChatMessage>,
    req: MessagesRequest,
    running: RunningGuard,
) -> Result<
    Sse<axum::response::sse::KeepAliveStream<SseBody>>,
    ServerError,
> {
    use crabinfer_core::serving::sequence::SamplingParams;

    let engine = &lease.pool;
    let architecture = resolve_architecture(&state);
    let model_id = state.model_id();
    let prompt = apply_chat_template(&architecture, &messages);

    let prompt_tokens = engine
        .encode(&prompt)
        .map_err(|e| ServerError::internal(format!("tokenization failed: {e}")))?;
    let input_tokens = prompt_tokens.len() as u32;
    let pin_prefix_tokens = state.system_prefix.hint(&architecture, &messages, &prompt_tokens, |s| {
        engine.encode(s).map_err(|e| e.to_string())
    });

    let max_tokens = req.max_tokens as usize;
    let temperature = req.temperature.unwrap_or(0.7);
    let top_p = req.top_p.unwrap_or(0.9);

    // Parse optional LoRA adapter from model field
    let (_base_model, lora_adapter) = crabinfer_core::serving::lora::parse_model_adapter(&req.model);
    let lora_adapter = lora_adapter.map(|s| s.to_string());

    let params = SamplingParams {
        temperature,
        top_p,
        max_tokens,
        lora_adapter,
        cache_salt: req.cache_salt.clone(),
        pin_prefix_tokens,
        ..SamplingParams::default()
    };

    let mut rx = engine
        .submit(prompt_tokens, params)
        .map_err(ServerError::from_engine)?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let msg_id = format!("msg_{}", now);

    // The task keeps only the receiver and the tokenizer; the lease lives in the SSE body.
    let detok = lease.detokenizer();
    let (tx, sse_rx) = tokio::sync::mpsc::channel(32);

    tokio::spawn(async move {
        let _running = running;
        // 1. message_start
        let start_event = MessageStartEvent {
            type_field: "message_start".to_string(),
            message: MessageStartBody {
                id: msg_id.clone(),
                type_field: "message".to_string(),
                role: "assistant".to_string(),
                content: vec![],
                model: model_id.clone(),
                stop_reason: None,
                usage: AnthropicUsage {
                    input_tokens,
                    output_tokens: 0,
                },
            },
        };
        if let Ok(json) = serde_json::to_string(&start_event) {
            let _ = tx
                .send(Ok(Event::default().event("message_start").data(json)))
                .await;
        }

        // 2. content_block_start
        let block_start = ContentBlockStartEvent {
            type_field: "content_block_start".to_string(),
            index: 0,
            content_block: ContentBlock {
                type_field: "text".to_string(),
                text: String::new(),
            },
        };
        if let Ok(json) = serde_json::to_string(&block_start) {
            let _ = tx
                .send(Ok(Event::default().event("content_block_start").data(json)))
                .await;
        }

        // 3. content_block_delta (stream tokens from serving engine)
        let mut output_tokens = 0u32;
        let mut stop_reason = "end_turn".to_string();
        let deadline = Deadline::start(state.request_timeout);

        loop {
            let tok = match deadline.recv(&mut rx).await {
                Ok(Some(tok)) => tok,
                Ok(None) => break,
                Err(TimedOut) => {
                    // Cancel the engine-side sequence, then end the stream
                    // with an Anthropic error event (no message_delta).
                    drop(rx);
                    tracing::warn!(
                        "Streaming messages request timed out after {:?} ({output_tokens} tokens generated)",
                        deadline.timeout()
                    );
                    state.metrics.inc_error();
                    let _ = tx.send(Ok(anthropic_stream_error(deadline.timeout(), input_tokens, output_tokens))).await;
                    return;
                }
            };
            // An engine error carries a sentinel token, not output.
            let text = if tok.finish_reason == Some(crabinfer_core::serving::sequence::FinishReason::Error) {
                tracing::error!("streaming request failed: model forward pass error");
                String::new()
            } else {
                detok.decode(&[tok.token_id]).unwrap_or_default()
            };
            output_tokens += 1;

            let is_done = tok.finish_reason.is_some();
            if let Some(reason) = tok.finish_reason {
                stop_reason = finish_reason_to_anthropic(reason).to_string();
            }

            if !text.is_empty() {
                let delta_event = ContentBlockDeltaEvent {
                    type_field: "content_block_delta".to_string(),
                    index: 0,
                    delta: TextDelta {
                        type_field: "text_delta".to_string(),
                        text,
                    },
                };
                if let Ok(json) = serde_json::to_string(&delta_event) {
                    if tx
                        .send(Ok(Event::default()
                            .event("content_block_delta")
                            .data(json)))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            }

            if is_done {
                break;
            }
        }

        // 4. content_block_stop
        let block_stop = ContentBlockStopEvent {
            type_field: "content_block_stop".to_string(),
            index: 0,
        };
        if let Ok(json) = serde_json::to_string(&block_stop) {
            let _ = tx
                .send(Ok(Event::default().event("content_block_stop").data(json)))
                .await;
        }

        // 5. message_delta
        let msg_delta = MessageDeltaEvent {
            type_field: "message_delta".to_string(),
            delta: MessageDelta { stop_reason },
            usage: AnthropicUsage {
                input_tokens,
                output_tokens,
            },
        };
        if let Ok(json) = serde_json::to_string(&msg_delta) {
            let _ = tx
                .send(Ok(Event::default().event("message_delta").data(json)))
                .await;
        }

        // 6. message_stop
        let msg_stop = MessageStopEvent {
            type_field: "message_stop".to_string(),
        };
        if let Ok(json) = serde_json::to_string(&msg_stop) {
            let _ = tx
                .send(Ok(Event::default().event("message_stop").data(json)))
                .await;
        }
    });

    Ok(Sse::new(LeasedStream::new(ReceiverStream::new(sse_rx), Some(lease))).keep_alive(KeepAlive::default()))
}

/// Map FinishReason to Anthropic stop_reason string.
fn finish_reason_to_anthropic(
    reason: crabinfer_core::serving::sequence::FinishReason,
) -> &'static str {
    use crabinfer_core::serving::sequence::FinishReason;
    match reason {
        FinishReason::EndOfSequence => "end_turn",
        FinishReason::MaxTokens => "max_tokens",
        FinishReason::Stop => "end_turn",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Cancelled => "end_turn",
        FinishReason::Preempted => "end_turn",
        FinishReason::Error => "error",
    }
}

fn estimate_tokens_anthropic(messages: &[ChatMessage]) -> u32 {
    let total_chars: usize = messages.iter().map(|m| m.content_str().len() + m.role.len()).sum();
    (total_chars / 4).max(1) as u32
}
