use crate::chat_template::apply_chat_template;
use crate::engine_slot::{EngineLease, EngineSlot, LeasedStream, SseBody};
use crate::error::ServerError;
use crate::state::AppState;
use crate::types::openai::*;
use crabinfer_core::chat_template::ReasoningEffort;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::Json;
use std::sync::Arc;
use super::generation::{self, extract_guided_constraint, parse_tool_calls_from_output, prepare_messages};
use super::timeout::{openai_stream_error, Deadline, TimedOut};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio_stream::wrappers::ReceiverStream;

/// Hard cap on max_tokens to prevent runaway generation.
const MAX_TOKENS_CAP: usize = 16384;

/// GET /v1/models
pub async fn list_models(
    State(state): State<Arc<AppState>>,
) -> Json<ModelsResponse> {
    use crate::engine_slot::SlotPhase;
    // Serving mode: the same entry in every slot state (17-11).
    let (status, loaded, max_model_len) = match state.slot.as_ref() {
        Some(slot) => {
            let phase = slot.phase();
            let status = match phase {
                SlotPhase::Ready | SlotPhase::Draining => "loaded",
                SlotPhase::Loading => "loading",
                SlotPhase::Unloaded | SlotPhase::Unloading => "unloaded",
            };
            (Some(status.to_string()), Some(phase == SlotPhase::Ready), Some(state.max_model_len()))
        }
        None => (None, None, None),
    };
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelObject {
            id: state.model_id(),
            object: "model".to_string(),
            created: state.created_at,
            owned_by: "crabinfer".to_string(),
            status,
            loaded,
            max_model_len,
            vision: state.slot.as_ref().map(|_| state.features().vision),
        }],
    })
}

/// POST /v1/chat/completions
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, ServerError> {
    state.metrics.inc_request();

    if req.stream == Some(true) {
        return Ok(chat_completions_stream(state, req).await?.into_response());
    }

    // ── Serving engine path (continuous batching) ──
    if let Some(slot) = state.slot.as_ref() {
        let lease = acquire_lease(&state, slot).await?;
        return serving_chat_completions(&state, &lease.pool, &req).await;
    }

    // ── Legacy engine path ──
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| ServerError::internal("no engine available"))?;

    let _lock = state.inference_lock.lock().await;

    let architecture = resolve_architecture(&state);
    let prompt = apply_chat_template(&architecture, &req.messages);
    let max_tokens = req.max_tokens.unwrap_or(256);
    let temperature = req.temperature.unwrap_or(0.7);

    let engine = Arc::clone(engine);
    let result = tokio::task::spawn_blocking(move || {
        engine.reset();
        engine.complete(prompt, max_tokens, temperature)
    })
    .await
    .map_err(|e| {
        state.metrics.inc_error();
        state.metrics.dec_running();
        ServerError::internal(format!("task join error: {}", e))
    })?
    .map_err(|e| {
        state.metrics.inc_error();
        state.metrics.dec_running();
        ServerError::from(e)
    })?;

    let prompt_tokens = estimate_tokens(&req.messages);
    let completion_tokens = (result.len() / 4) as u32;
    state.metrics.inc_success();
    state.metrics.dec_running();
    state
        .metrics
        .add_tokens(prompt_tokens as u64, completion_tokens as u64);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", now),
        object: "chat.completion".to_string(),
        created: now,
        model: state.model_id(),
        choices: vec![Choice {
            index: 0,
            message: ChoiceMessage {
                role: "assistant".to_string(),
                content: Some(result),
                tool_calls: None,
                reasoning_content: None,
            },
            finish_reason: "stop".to_string(),
            logprobs: None,
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    };

    Ok(Json(response).into_response())
}

/// Non-streaming chat completions via the serving engine.
async fn serving_chat_completions(
    state: &AppState,
    engine: &crabinfer_core::serving::worker_pool::WorkerPool,
    req: &ChatCompletionRequest,
) -> Result<axum::response::Response, ServerError> {
    use crabinfer_core::serving::sequence::SamplingParams;

    let messages = prepare_messages(&req.messages, &req.tools, &req.tool_choice, &req.response_format);
    let thinking = request_thinking(state, engine, req)?;
    // A refused image (400) or tokenization failure ends the request here.
    let built = generation::build_prompt_with(state, engine, &messages, thinking.effort).inspect_err(|_| {
        state.metrics.inc_error();
        state.metrics.dec_running();
    })?;
    let prompt = &built.text;
    tracing::debug!("Chat prompt ({} chars): {:?}", prompt.len(), &prompt[..prompt.len().min(200)]);
    // Image tokens included (23-13: the pads are expanded).
    let prompt_token_count = built.tokens.len() as u32;
    tracing::debug!("Encoded {} tokens", prompt_token_count);
    let pin_prefix_tokens = built.pin_prefix_tokens;

    let max_tokens = (req.max_tokens.unwrap_or(256) as usize).min(MAX_TOKENS_CAP);
    let temperature = req.temperature.unwrap_or(0.7);
    let top_p = req.top_p.unwrap_or(0.9);

    let want_logprobs = req.logprobs == Some(true);
    let top_logprobs_n = req.top_logprobs.unwrap_or(0).min(20) as usize;

    let priority = req.priority.unwrap_or(0);
    let guided_constraint = extract_guided_constraint(&req.response_format);

    let params = SamplingParams {
        logprobs: want_logprobs,
        top_logprobs: top_logprobs_n,
        priority,
        cache_salt: req.cache_salt.clone(),
        ..generation::sampling_params(temperature, top_p, max_tokens, guided_constraint, &req.model, pin_prefix_tokens)
    };

    let request_start = Instant::now();

    let mut rx = built.submit(engine, params).inspect_err(|_| {
        state.metrics.inc_error();
        state.metrics.dec_running();
    })?;

    // Collect all generated tokens with timeout
    let mut token_logprobs: Vec<TokenLogprobInfo> = Vec::new();
    let deadline = Deadline::start(state.request_timeout);
    let mut ttft_recorded = false;

    let collected = generation::collect(&mut rx, &deadline, |tok| {
        // Record time to first token
        if !ttft_recorded {
            state.metrics.ttft.observe(request_start.elapsed().as_secs_f64());
            ttft_recorded = true;
        }
        if want_logprobs {
            let token_text = engine.decode(&[tok.token_id]).unwrap_or_default();
            let top = tok.top_logprobs.as_ref().map(|entries| {
                entries
                    .iter()
                    .map(|e| TopLogprobEntry {
                        token: engine.decode(&[e.token_id]).unwrap_or_default(),
                        logprob: e.logprob,
                    })
                    .collect()
            });
            token_logprobs.push(TokenLogprobInfo {
                token: token_text,
                logprob: tok.logprob.unwrap_or(0.0),
                top_logprobs: top,
            });
        }
    })
    .await;
    let collected = match collected {
        Ok(c) => c,
        Err(generation::CollectError::Engine(reason)) => {
            state.metrics.inc_error();
            state.metrics.dec_running();
            return Err(ServerError::internal(generation::engine_error_message(reason.as_deref())));
        }
        Err(generation::CollectError::TimedOut { generated }) => {
            // Dropping rx cancels the sequence on the engine's next step.
            drop(rx);
            return Err(timed_out(state, deadline, prompt_token_count, generated));
        }
    };
    let finish_reason_str = collected
        .finish
        .map(|r| finish_reason_to_openai(r).to_string())
        .unwrap_or_else(|| "stop".to_string());
    let generated_ids = collected.ids;

    // A thinking prompt: text before </think> is reasoning_content.
    let (completion_text, reasoning_content) = if thinking.open_think {
        let split = generation::split_reasoning(&generated_ids, thinking.end_id, |ids| {
            engine.decode(ids).unwrap_or_default()
        });
        (split.content, Some(split.reasoning).filter(|r| !r.is_empty()))
    } else {
        (engine.decode(&generated_ids).unwrap_or_default(), None)
    };
    let completion_tokens = generated_ids.len() as u32;

    state.metrics.inc_success();
    state.metrics.dec_running();
    state
        .metrics
        .add_tokens(prompt_token_count as u64, completion_tokens as u64);
    state.metrics.request_latency.observe(request_start.elapsed().as_secs_f64());

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let logprobs_obj = if want_logprobs {
        Some(ChoiceLogprobs {
            content: token_logprobs,
        })
    } else {
        None
    };

    // Post-process completion: tool calls or JSON mode
    let has_tools = req.tools.is_some();
    let is_json_mode = req
        .response_format
        .as_ref()
        .map(|f| f.type_field == "json_object" || f.type_field == "json_schema")
        .unwrap_or(false);

    let (content, tool_calls, final_finish_reason) = if has_tools {
        match parse_tool_calls_from_output(&completion_text) {
            Some(calls) => (None, Some(calls), "tool_calls".to_string()),
            None => (Some(maybe_clean_json(&completion_text, is_json_mode)), None, finish_reason_str),
        }
    } else {
        (Some(maybe_clean_json(&completion_text, is_json_mode)), None, finish_reason_str)
    };

    let response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", now),
        object: "chat.completion".to_string(),
        created: now,
        model: state.model_id(),
        choices: vec![Choice {
            index: 0,
            message: ChoiceMessage {
                role: "assistant".to_string(),
                content,
                tool_calls,
                reasoning_content,
            },
            finish_reason: final_finish_reason,
            logprobs: logprobs_obj,
        }],
        usage: Usage {
            prompt_tokens: prompt_token_count,
            completion_tokens,
            total_tokens: prompt_token_count + completion_tokens,
        },
    };

    Ok(Json(response).into_response())
}

/// Streaming variant of chat completions
async fn chat_completions_stream(
    state: Arc<AppState>,
    req: ChatCompletionRequest,
) -> Result<
    Sse<axum::response::sse::KeepAliveStream<SseBody>>,
    ServerError,
> {
    // ── Serving engine path ──
    if let Some(slot) = state.slot.as_ref() {
        let lease = acquire_lease(&state, slot).await?;
        return serving_chat_completions_stream(state.clone(), lease, req).await;
    }

    // ── Legacy engine path ──
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| ServerError::internal("no engine available"))?;

    let architecture = resolve_architecture(&state);
    let prompt = apply_chat_template(&architecture, &req.messages);
    let max_tokens = req.max_tokens.unwrap_or(256);
    let model_id = state.model_id();

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let chunk_id = format!("chatcmpl-{}", now);

    let (tx, rx) = tokio::sync::mpsc::channel(32);
    let engine = Arc::clone(engine);

    tokio::spawn(async move {
        let _lock = state.inference_lock.lock().await;

        let prompt_clone = prompt.clone();

        let engine_reset = Arc::clone(&engine);
        let _ = tokio::task::spawn_blocking(move || engine_reset.reset()).await;

        // Send initial chunk with role
        let initial_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: now,
            model: model_id.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".to_string()),
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&initial_chunk) {
            let _ = tx.send(Ok(Event::default().data(json))).await;
        }

        // Stream tokens
        let mut tokens_generated = 0u32;
        loop {
            if tokens_generated >= max_tokens {
                break;
            }

            let engine_tok = Arc::clone(&engine);
            let prompt_for_tok = prompt_clone.clone();

            let token_result = tokio::task::spawn_blocking(move || {
                engine_tok.next_token(prompt_for_tok)
            })
            .await;

            match token_result {
                Ok(Ok(Some(tok))) => {
                    if tok.is_end_of_sequence {
                        break;
                    }
                    tokens_generated += 1;

                    let chunk = ChatCompletionChunk {
                        id: chunk_id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created: now,
                        model: model_id.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: Delta {
                                role: None,
                                content: Some(tok.text),
                                tool_calls: None,
                                reasoning_content: None,
                            },
                            finish_reason: None,
                            logprobs: None,
                        }],
                        usage: None,
                    };
                    if let Ok(json) = serde_json::to_string(&chunk) {
                        if tx.send(Ok(Event::default().data(json))).await.is_err() {
                            break;
                        }
                    }
                }
                Ok(Ok(None)) => break,
                Ok(Err(_)) | Err(_) => break,
            }
        }

        // Send final chunk with finish_reason
        let final_chunk = ChatCompletionChunk {
            id: chunk_id,
            object: "chat.completion.chunk".to_string(),
            created: now,
            model: model_id,
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: Some("stop".to_string()),
                logprobs: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&final_chunk) {
            let _ = tx.send(Ok(Event::default().data(json))).await;
        }

        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Ok(Sse::new(LeasedStream::new(ReceiverStream::new(rx), None)).keep_alive(KeepAlive::default()))
}

/// Streaming chat completions via the serving engine.
async fn serving_chat_completions_stream(
    state: Arc<AppState>,
    lease: EngineLease,
    req: ChatCompletionRequest,
) -> Result<
    Sse<axum::response::sse::KeepAliveStream<SseBody>>,
    ServerError,
> {
    use crabinfer_core::serving::sequence::SamplingParams;

    let engine = &lease.pool;
    let messages = prepare_messages(&req.messages, &req.tools, &req.tool_choice, &req.response_format);
    let thinking = request_thinking(&state, engine, &req)?;
    let built = generation::build_prompt_with(&state, engine, &messages, thinking.effort).inspect_err(|_| {
        state.metrics.inc_error();
        state.metrics.dec_running();
    })?;
    let model_id = state.model_id();

    // Image tokens included (23-13: the pads are expanded).
    let prompt_token_count = built.tokens.len() as u32;
    let pin_prefix_tokens = built.pin_prefix_tokens;

    let max_tokens = (req.max_tokens.unwrap_or(256) as usize).min(MAX_TOKENS_CAP);
    let temperature = req.temperature.unwrap_or(0.7);
    let top_p = req.top_p.unwrap_or(0.9);

    let want_logprobs = req.logprobs == Some(true);
    let top_logprobs_n = req.top_logprobs.unwrap_or(0).min(20) as usize;
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let priority = req.priority.unwrap_or(0);
    let guided_constraint = extract_guided_constraint(&req.response_format);

    let params = SamplingParams {
        logprobs: want_logprobs,
        top_logprobs: top_logprobs_n,
        priority,
        cache_salt: req.cache_salt.clone(),
        ..generation::sampling_params(temperature, top_p, max_tokens, guided_constraint, &req.model, pin_prefix_tokens)
    };

    let request_start = Instant::now();

    let mut rx = built.submit(engine, params).inspect_err(|_| {
        state.metrics.inc_error();
        state.metrics.dec_running();
    })?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let chunk_id = format!("chatcmpl-{}", now);

    // The task keeps only the receiver and the tokenizer; the lease lives in the SSE body.
    let detok = lease.detokenizer();
    let (tx, sse_rx) = tokio::sync::mpsc::channel(32);

    tokio::spawn(async move {
        // Send initial chunk with role
        let initial_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: now,
            model: model_id.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".to_string()),
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&initial_chunk) {
            let _ = tx.send(Ok(Event::default().data(json))).await;
        }

        // Thinking prompt: deltas go to reasoning_content until </think>.
        let mut splitter = thinking.open_think.then(|| generation::ReasoningStream::new(thinking.end_id));
        // Stream tokens with timeout
        let deadline = Deadline::start(state.request_timeout);
        let mut timed_out = false;
        let mut finish_reason_str = None;
        let mut completion_tokens: u32 = 0;
        let mut ttft_recorded = false;
        let mut last_token_time = request_start;
        loop {
            match deadline.recv(&mut rx).await {
                Ok(Some(tok)) => {
                    let now_inst = Instant::now();
                    completion_tokens += 1;

                    // Record time to first token
                    if !ttft_recorded {
                        state.metrics.ttft.observe(request_start.elapsed().as_secs_f64());
                        ttft_recorded = true;
                    } else {
                        // Record inter-token latency
                        state.metrics.itl.observe(now_inst.duration_since(last_token_time).as_secs_f64());
                    }
                    last_token_time = now_inst;
                    // An engine error carries a sentinel token, not output.
                    let failed = tok.finish_reason == Some(crabinfer_core::serving::sequence::FinishReason::Error);
                    let text = if failed {
                        let msg = generation::engine_error_message(tok.error.as_deref());
                        tracing::error!("streaming request failed: {msg}");
                        // The reason reaches the client as an error event (23-13).
                        let body = serde_json::json!({"error": {"message": msg, "type": "server_error", "code": 500}});
                        let _ = tx.send(Ok(Event::default().data(body.to_string()))).await;
                        String::new()
                    } else {
                        detok.decode(&[tok.token_id]).unwrap_or_default()
                    };
                    let is_done = tok.finish_reason.is_some();
                    if let Some(reason) = tok.finish_reason {
                        finish_reason_str = Some(finish_reason_to_openai(reason).to_string());
                    }

                    // Build per-token logprobs for this chunk
                    let chunk_logprobs = if want_logprobs {
                        let top = tok.top_logprobs.as_ref().map(|entries| {
                            entries
                                .iter()
                                .map(|e| TopLogprobEntry {
                                    token: detok.decode(&[e.token_id]).unwrap_or_default(),
                                    logprob: e.logprob,
                                })
                                .collect()
                        });
                        Some(ChoiceLogprobs {
                            content: vec![TokenLogprobInfo {
                                token: text.clone(),
                                logprob: tok.logprob.unwrap_or(0.0),
                                top_logprobs: top,
                            }],
                        })
                    } else {
                        None
                    };

                    let mut split = match splitter.as_mut() {
                        Some(sp) => sp.push(tok.token_id, &text),
                        None => generation::ReasoningDelta { reasoning: None, content: Some(text).filter(|t| !t.is_empty()) },
                    };
                    if is_done {
                        if let Some(r) = splitter.as_mut().and_then(|sp| sp.finish().reasoning) {
                            split.reasoning = Some(split.reasoning.unwrap_or_default() + &r);
                        }
                    }
                    if split.reasoning.is_some() || split.content.is_some() || chunk_logprobs.is_some() {
                        let chunk = ChatCompletionChunk {
                            id: chunk_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created: now,
                            model: model_id.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: Delta {
                                    role: None,
                                    content: split.content,
                                    tool_calls: None,
                                    reasoning_content: split.reasoning,
                                },
                                finish_reason: None,
                                logprobs: chunk_logprobs,
                            }],
                            usage: None,
                        };
                        if let Ok(json) = serde_json::to_string(&chunk) {
                            if tx.send(Ok(Event::default().data(json))).await.is_err() {
                                break;
                            }
                        }
                    }

                    if is_done {
                        break;
                    }
                }
                Ok(None) => break, // Channel closed
                Err(TimedOut) => {
                    timed_out = true;
                    break;
                }
            }
        }
        // Cancel the engine-side sequence now (timeout or client gone).
        drop(rx);

        if timed_out {
            tracing::warn!(
                "Streaming request timed out after {:?} ({completion_tokens} tokens generated)",
                deadline.timeout()
            );
            state.metrics.inc_error();
            state.metrics.dec_running();
            let _ = tx.send(Ok(openai_stream_error(deadline.timeout(), prompt_token_count, completion_tokens))).await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            return;
        }

        // Update metrics
        state.metrics.inc_success();
        state.metrics.dec_running();
        state
            .metrics
            .add_tokens(prompt_token_count as u64, completion_tokens as u64);
        state.metrics.request_latency.observe(request_start.elapsed().as_secs_f64());

        // Send final chunk with finish_reason
        let final_chunk = ChatCompletionChunk {
            id: chunk_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: now,
            model: model_id.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                finish_reason: Some(finish_reason_str.unwrap_or_else(|| "stop".to_string())),
                logprobs: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&final_chunk) {
            let _ = tx.send(Ok(Event::default().data(json))).await;
        }

        // Send usage chunk if requested (OpenAI stream_options.include_usage)
        if include_usage {
            let usage_chunk = ChatCompletionChunk {
                id: chunk_id,
                object: "chat.completion.chunk".to_string(),
                created: now,
                model: model_id,
                choices: vec![],
                usage: Some(Usage {
                    prompt_tokens: prompt_token_count,
                    completion_tokens,
                    total_tokens: prompt_token_count + completion_tokens,
                }),
            };
            if let Ok(json) = serde_json::to_string(&usage_chunk) {
                let _ = tx.send(Ok(Event::default().data(json))).await;
            }
        }

        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Ok(Sse::new(LeasedStream::new(ReceiverStream::new(sse_rx), Some(lease))).keep_alive(KeepAlive::default()))
}

/// POST /v1/completions
///
/// OpenAI legacy text completion endpoint. Accepts a bare prompt string and
/// returns a single completion. Requires the serving engine (--serving) — without
/// it, returns HTTP 503. Streaming is not supported in v1; if `stream: true` is
/// passed, the request is processed non-streaming (we ignore the flag).
///
/// TODO: `prompt` as a JSON array (batch completion) is not supported in v1.
pub async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Result<axum::response::Response, ServerError> {
    use crabinfer_core::serving::sequence::SamplingParams;

    state.metrics.inc_request();

    let Some(slot) = state.slot.as_ref() else {
        state.metrics.inc_error();
        state.metrics.dec_running();
        return Err(ServerError::service_unavailable("Serving engine required for /v1/completions (start server with --serving)"));
    };

    if req.prompt.is_empty() {
        state.metrics.dec_running();
        return Err(ServerError::bad_request("prompt must not be empty"));
    }

    let lease = acquire_lease(&state, slot).await?;
    let engine = &lease.pool;
    let prompt_tokens = engine.encode(&req.prompt).map_err(|e| {
        state.metrics.inc_error();
        state.metrics.dec_running();
        ServerError::internal(format!("tokenization failed: {e}"))
    })?;
    let prompt_token_count = prompt_tokens.len() as u32;

    let max_tokens = (req.max_tokens.unwrap_or(16) as usize).min(MAX_TOKENS_CAP);
    let temperature = req.temperature.unwrap_or(1.0);
    let top_p = req.top_p.unwrap_or(1.0);

    // Optional LoRA adapter parsed from model field (matches chat path)
    let (_base_model, lora_adapter) = crabinfer_core::serving::lora::parse_model_adapter(&req.model);
    let lora_adapter = lora_adapter.map(|s| s.to_string());

    let params = SamplingParams {
        temperature,
        top_p,
        max_tokens,
        lora_adapter,
        cache_salt: req.cache_salt.clone(),
        ..SamplingParams::default()
    };

    let request_start = Instant::now();

    let mut rx = engine.submit(prompt_tokens, params).map_err(|e| {
        state.metrics.inc_error();
        state.metrics.dec_running();
        ServerError::from_engine(e)
    })?;

    // Collect generated tokens with timeout (mirrors chat path, simpler — no logprobs/tools)
    let mut generated_ids: Vec<u32> = Vec::new();
    let mut finish_reason_str = "stop".to_string();
    let deadline = Deadline::start(state.request_timeout);
    let mut ttft_recorded = false;

    loop {
        match deadline.recv(&mut rx).await {
            Ok(Some(tok)) => {
                if !ttft_recorded {
                    state.metrics.ttft.observe(request_start.elapsed().as_secs_f64());
                    ttft_recorded = true;
                }
                if tok.finish_reason == Some(crabinfer_core::serving::sequence::FinishReason::Error) {
                    state.metrics.inc_error();
                    state.metrics.dec_running();
                    return Err(ServerError::internal("inference failed: model forward pass error (see server logs)"));
                }
                generated_ids.push(tok.token_id);
                if let Some(reason) = tok.finish_reason {
                    finish_reason_str = finish_reason_to_openai(reason).to_string();
                    break;
                }
            }
            Ok(None) => break,
            Err(TimedOut) => {
                drop(rx);
                return Err(timed_out(&state, deadline, prompt_token_count, generated_ids.len()));
            }
        }
    }

    let completion_text = engine.decode(&generated_ids).unwrap_or_default();
    let completion_tokens = generated_ids.len() as u32;

    state.metrics.inc_success();
    state.metrics.dec_running();
    state.metrics.add_tokens(prompt_token_count as u64, completion_tokens as u64);
    state.metrics.request_latency.observe(request_start.elapsed().as_secs_f64());

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();

    let response = CompletionResponse {
        id: format!("cmpl-{}", now),
        object: "text_completion".to_string(),
        created: now,
        model: state.model_id(),
        choices: vec![CompletionChoice {
            text: completion_text,
            index: 0,
            finish_reason: finish_reason_str,
            logprobs: None,
        }],
        usage: Usage {
            prompt_tokens: prompt_token_count,
            completion_tokens,
            total_tokens: prompt_token_count + completion_tokens,
        },
    };

    Ok(Json(response).into_response())
}

/// Account for and build the HTTP 504 of a non-streaming request whose
/// deadline passed (the caller has dropped the engine receiver).
pub(crate) fn timed_out(state: &AppState, deadline: Deadline, prompt_tokens: u32, completion_tokens: usize) -> ServerError {
    tracing::warn!(
        "Request timed out after {:?} ({completion_tokens} tokens generated)",
        deadline.timeout()
    );
    state.metrics.inc_error();
    state.metrics.dec_running();
    ServerError::request_timeout(deadline.timeout(), prompt_tokens, completion_tokens as u32)
}

/// Map FinishReason to OpenAI finish_reason string.
pub fn finish_reason_to_openai(reason: crabinfer_core::serving::sequence::FinishReason) -> &'static str {
    use crabinfer_core::serving::sequence::FinishReason;
    match reason {
        FinishReason::EndOfSequence => "stop",
        FinishReason::MaxTokens => "length",
        FinishReason::Stop => "stop",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Cancelled => "stop",
        FinishReason::Preempted => "stop",
        FinishReason::Error => "error",
    }
}

/// Reasoning settings of one chat request.
pub(crate) struct Thinking {
    /// Effort the prompt is rendered with (qwen4 family only).
    pub effort: ReasoningEffort,
    /// The prompt ends with an open `<think>`: split the reply.
    pub open_think: bool,
    /// Id of the `</think>` token, if the vocab has one.
    pub end_id: Option<u32>,
}

/// [`resolve_reasoning`] for the qwen4 family; other families get the default
/// effort (unused by their templates) and no split, and never a 400.
fn request_thinking(
    state: &AppState,
    engine: &crabinfer_core::serving::worker_pool::WorkerPool,
    req: &ChatCompletionRequest,
) -> Result<Thinking, ServerError> {
    if !crate::chat_template::is_qwen4(&resolve_architecture(state)) {
        return Ok(Thinking { effort: ReasoningEffort::default(), open_think: false, end_id: None });
    }
    let effort = resolve_reasoning(req.reasoning_effort.as_deref(), req.chat_template_kwargs.as_ref()).map_err(|e| {
        state.metrics.inc_error();
        state.metrics.dec_running();
        e
    })?;
    Ok(Thinking {
        effort,
        open_think: effort.thinks(),
        end_id: engine.tokenizer().token_to_id(generation::THINK_END),
    })
}

/// Reasoning effort of a request (qwen4 family). Precedence: an explicit
/// `reasoning_effort` wins, then `chat_template_kwargs.reasoning_effort`, then
/// `chat_template_kwargs.enable_thinking` (false = off, true = high), else
/// high. Unlike the official template, conflicting settings (llama-server
/// sends `enable_thinking=true` by default) are not an error: the effort wins.
/// An unknown effort or a non-boolean `enable_thinking` is a 400.
pub(crate) fn resolve_reasoning(
    reasoning_effort: Option<&str>,
    chat_template_kwargs: Option<&serde_json::Value>,
) -> Result<ReasoningEffort, ServerError> {
    let parse = |field: &str, v: &str| {
        ReasoningEffort::parse(v).ok_or_else(|| {
            ServerError::bad_request(format!("unsupported {field} {v:?}; accepted values: {}", ReasoningEffort::ACCEPTED))
        })
    };
    if let Some(v) = reasoning_effort {
        return parse("reasoning_effort", v);
    }
    let kwargs = chat_template_kwargs.and_then(|k| k.as_object());
    match kwargs.and_then(|k| k.get("reasoning_effort")) {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::String(v)) => return parse("chat_template_kwargs.reasoning_effort", v),
        Some(other) => {
            return Err(ServerError::bad_request(format!(
                "chat_template_kwargs.reasoning_effort must be a string, got {other}"
            )))
        }
    }
    match kwargs.and_then(|k| k.get("enable_thinking")) {
        None | Some(serde_json::Value::Null) => Ok(ReasoningEffort::default()),
        Some(serde_json::Value::Bool(false)) => Ok(ReasoningEffort::Off),
        Some(serde_json::Value::Bool(true)) => Ok(ReasoningEffort::default()),
        Some(other) => Err(ServerError::bad_request(format!(
            "chat_template_kwargs.enable_thinking must be true, false or null, got {other}"
        ))),
    }
}

/// Resolve the chat template architecture string.
/// Uses the override from `--chat-template` if set, otherwise falls back to the model's architecture.
pub fn resolve_architecture(state: &AppState) -> String {
    state.chat_template.clone().unwrap_or_else(|| state.chat_arch())
}

/// Lease the serving engine for a request already counted by `inc_request`
/// (undoes the running count on failure: 503 while unloaded without
/// auto-load, load failure, load timeout).
pub(crate) async fn acquire_lease(state: &AppState, slot: &EngineSlot) -> Result<EngineLease, ServerError> {
    slot.acquire().await.map_err(|e| {
        state.metrics.inc_error();
        state.metrics.dec_running();
        e
    })
}

/// Approximate token count from messages (text.len() / 4)
fn estimate_tokens(messages: &[crate::types::common::ChatMessage]) -> u32 {
    let total_chars: usize = messages.iter().map(|m| m.content_str().len() + m.role.len()).sum();
    (total_chars / 4).max(1) as u32
}

/// Attempt to extract valid JSON from model output.
///
/// Handles common model quirks:
/// - Leading/trailing whitespace
/// - Markdown code fences (```json ... ```)
/// - Text before/after the JSON
fn extract_json_from_output(text: &str) -> Option<serde_json::Value> {
    let trimmed = text.trim();

    // Try direct parse first
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return Some(v);
    }

    // Try stripping markdown code fences
    if let Some(content) = strip_code_fence(trimmed) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(content.trim()) {
            return Some(v);
        }
    }

    // Try finding the first { ... } or [ ... ] block
    if let Some(json_str) = extract_first_json_block(trimmed) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
            return Some(v);
        }
    }

    None
}

/// Strip ```json ... ``` or ``` ... ``` fences.
fn strip_code_fence(text: &str) -> Option<&str> {
    let start_markers = ["```json\n", "```json\r\n", "```\n", "```\r\n"];
    for marker in &start_markers {
        if let Some(rest) = text.strip_prefix(marker) {
            if let Some(end) = rest.rfind("```") {
                return Some(&rest[..end]);
            }
        }
    }
    None
}

/// Find the first balanced JSON object or array in text.
fn extract_first_json_block(text: &str) -> Option<&str> {
    let open_pos = text.find(|c| c == '{' || c == '[')?;
    let open_char = text.as_bytes()[open_pos];
    let close_char = if open_char == b'{' { b'}' } else { b']' };

    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape_next = false;

    for (i, &ch) in text.as_bytes()[open_pos..].iter().enumerate() {
        if escape_next {
            escape_next = false;
            continue;
        }
        if ch == b'\\' && in_string {
            escape_next = true;
            continue;
        }
        if ch == b'"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if ch == open_char {
            depth += 1;
        } else if ch == close_char {
            depth -= 1;
            if depth == 0 {
                return Some(&text[open_pos..open_pos + i + 1]);
            }
        }
    }

    None
}

/// If JSON mode is active, try to extract and re-serialize clean JSON.
/// Falls back to the original text if extraction fails.
fn maybe_clean_json(text: &str, is_json_mode: bool) -> String {
    if !is_json_mode {
        return text.to_string();
    }
    match extract_json_from_output(text) {
        Some(v) => serde_json::to_string(&v).unwrap_or_else(|_| text.to_string()),
        None => text.to_string(),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::routes::generation::{build_response_format_prompt, build_tools_system_prompt, generate_tool_call_id};
    use crabinfer_core::serving::guided::GuidedConstraint;

    #[test]
    fn test_parse_tool_calls_single() {
        let text = r#"I'll look that up for you.
<tool_call>
{"name": "get_weather", "arguments": {"location": "San Francisco", "unit": "celsius"}}
</tool_call>"#;

        let calls = parse_tool_calls_from_output(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].type_field, "function");
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["location"], "San Francisco");
        assert_eq!(args["unit"], "celsius");
    }

    #[test]
    fn test_parse_tool_calls_multiple() {
        let text = r#"<tool_call>
{"name": "search", "arguments": {"query": "rust"}}
</tool_call>
<tool_call>
{"name": "calculate", "arguments": {"expression": "2+2"}}
</tool_call>"#;

        let calls = parse_tool_calls_from_output(text).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "search");
        assert_eq!(calls[1].function.name, "calculate");
    }

    #[test]
    fn test_parse_tool_calls_none() {
        let text = "Just a regular response with no tool calls.";
        assert!(parse_tool_calls_from_output(text).is_none());
    }

    #[test]
    fn test_parse_tool_calls_malformed_json() {
        let text = "<tool_call>\nnot valid json\n</tool_call>";
        assert!(parse_tool_calls_from_output(text).is_none());
    }

    #[test]
    fn test_parse_tool_calls_unclosed_tag() {
        let text = r#"<tool_call>{"name": "test", "arguments": {}}"#;
        assert!(parse_tool_calls_from_output(text).is_none());
    }

    #[test]
    fn test_build_tools_system_prompt_auto() {
        let tools = vec![ToolDefinition {
            type_field: "function".to_string(),
            function: FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get the current weather".to_string()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                })),
            },
        }];

        let prompt = build_tools_system_prompt(&tools, &None);
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("Get the current weather"));
        assert!(prompt.contains("<tool_call>"));
        assert!(prompt.contains("location"));
    }

    #[test]
    fn test_build_tools_system_prompt_required() {
        let tools = vec![ToolDefinition {
            type_field: "function".to_string(),
            function: FunctionDefinition {
                name: "search".to_string(),
                description: None,
                parameters: None,
            },
        }];

        let choice = Some(ToolChoice::String("required".to_string()));
        let prompt = build_tools_system_prompt(&tools, &choice);
        assert!(prompt.contains("MUST call at least one tool"));
    }

    #[test]
    fn test_build_tools_system_prompt_none() {
        let tools = vec![ToolDefinition {
            type_field: "function".to_string(),
            function: FunctionDefinition {
                name: "search".to_string(),
                description: None,
                parameters: None,
            },
        }];

        let choice = Some(ToolChoice::String("none".to_string()));
        let prompt = build_tools_system_prompt(&tools, &choice);
        assert!(prompt.contains("Do NOT call any tools"));
    }

    #[test]
    fn test_build_tools_system_prompt_specific() {
        let tools = vec![ToolDefinition {
            type_field: "function".to_string(),
            function: FunctionDefinition {
                name: "my_func".to_string(),
                description: None,
                parameters: None,
            },
        }];

        let choice = Some(ToolChoice::Specific(ToolChoiceSpecific {
            type_field: "function".to_string(),
            function: ToolChoiceFunction {
                name: "my_func".to_string(),
            },
        }));
        let prompt = build_tools_system_prompt(&tools, &choice);
        assert!(prompt.contains("MUST call the tool named \"my_func\""));
    }

    #[test]
    fn test_parse_tool_calls_string_arguments() {
        // Some models return arguments as a JSON string rather than an object
        let text = r#"<tool_call>
{"name": "test", "arguments": "{\"key\": \"value\"}"}
</tool_call>"#;

        let calls = parse_tool_calls_from_output(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.arguments, r#"{"key": "value"}"#);
    }

    #[test]
    fn test_tool_call_id_format() {
        let id = generate_tool_call_id();
        assert_eq!(id.len(), 19);
        // Should be valid hex
        assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    }

    // ── JSON mode / structured output tests ──

    #[test]
    fn test_extract_json_direct() {
        let text = r#"{"name": "Alice", "age": 30}"#;
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["name"], "Alice");
        assert_eq!(v["age"], 30);
    }

    #[test]
    fn test_extract_json_with_whitespace() {
        let text = "  \n{\"key\": \"value\"}\n  ";
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["key"], "value");
    }

    #[test]
    fn test_extract_json_from_code_fence() {
        let text = "```json\n{\"result\": 42}\n```";
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["result"], 42);
    }

    #[test]
    fn test_extract_json_from_code_fence_no_lang() {
        let text = "```\n{\"result\": 42}\n```";
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["result"], 42);
    }

    #[test]
    fn test_extract_json_from_surrounding_text() {
        let text = "Here is the result:\n{\"answer\": \"yes\"}\nDone.";
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["answer"], "yes");
    }

    #[test]
    fn test_extract_json_array() {
        let text = "[1, 2, 3]";
        let v = extract_json_from_output(text).unwrap();
        assert!(v.is_array());
        assert_eq!(v.as_array().unwrap().len(), 3);
    }

    #[test]
    fn test_extract_json_nested() {
        let text = r#"Output: {"user": {"name": "Bob", "items": [1, 2]}}"#;
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["user"]["name"], "Bob");
    }

    #[test]
    fn test_extract_json_no_json() {
        let text = "Just some regular text without any JSON.";
        assert!(extract_json_from_output(text).is_none());
    }

    #[test]
    fn test_maybe_clean_json_passthrough() {
        let text = "Hello world";
        assert_eq!(maybe_clean_json(text, false), "Hello world");
    }

    #[test]
    fn test_maybe_clean_json_active() {
        let text = "Result: {\"key\": \"value\"}  extra text";
        let cleaned = maybe_clean_json(text, true);
        assert_eq!(cleaned, r#"{"key":"value"}"#);
    }

    #[test]
    fn test_build_response_format_prompt_json_object() {
        let fmt = ResponseFormat {
            type_field: "json_object".to_string(),
            json_schema: None,
        };
        let prompt = build_response_format_prompt(&fmt).unwrap();
        assert!(prompt.contains("valid JSON"));
        assert!(prompt.contains("single JSON object"));
    }

    #[test]
    fn test_build_response_format_prompt_json_schema() {
        let fmt = ResponseFormat {
            type_field: "json_schema".to_string(),
            json_schema: Some(JsonSchemaSpec {
                name: "UserProfile".to_string(),
                description: Some("A user profile".to_string()),
                schema: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"}
                    },
                    "required": ["name", "age"]
                })),
                strict: Some(true),
            }),
        };
        let prompt = build_response_format_prompt(&fmt).unwrap();
        assert!(prompt.contains("UserProfile"));
        assert!(prompt.contains("A user profile"));
        assert!(prompt.contains("\"name\""));
        assert!(prompt.contains("strictly match"));
    }

    #[test]
    fn test_build_response_format_prompt_text() {
        let fmt = ResponseFormat {
            type_field: "text".to_string(),
            json_schema: None,
        };
        assert!(build_response_format_prompt(&fmt).is_none());
    }

    #[test]
    fn test_extract_json_with_string_containing_braces() {
        let text = r#"{"message": "Use {curly} braces"}"#;
        let v = extract_json_from_output(text).unwrap();
        assert_eq!(v["message"], "Use {curly} braces");
    }

    // ── Guided constraint extraction tests ──

    #[test]
    fn test_response_format_json_schema_creates_constraint() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"}
            },
            "required": ["name", "age"]
        });
        let fmt = Some(ResponseFormat {
            type_field: "json_schema".to_string(),
            json_schema: Some(JsonSchemaSpec {
                name: "UserProfile".to_string(),
                description: Some("A user profile".to_string()),
                schema: Some(schema.clone()),
                strict: Some(true),
            }),
        });
        let constraint = extract_guided_constraint(&fmt);
        match constraint {
            Some(GuidedConstraint::JsonSchema(v)) => {
                assert_eq!(v, schema, "Schema value should match input");
            }
            other => panic!("Expected GuidedConstraint::JsonSchema, got {:?}", other),
        }
    }

    #[test]
    fn test_response_format_text_no_constraint() {
        let fmt = Some(ResponseFormat {
            type_field: "text".to_string(),
            json_schema: None,
        });
        assert!(
            extract_guided_constraint(&fmt).is_none(),
            "text format should not produce a constraint"
        );
    }

    #[test]
    fn test_response_format_json_object_no_constraint() {
        let fmt = Some(ResponseFormat {
            type_field: "json_object".to_string(),
            json_schema: None,
        });
        assert!(
            extract_guided_constraint(&fmt).is_none(),
            "json_object format should not produce a constraint (prompt-only)"
        );
    }

    #[test]
    fn test_response_format_none_no_constraint() {
        let fmt: Option<ResponseFormat> = None;
        assert!(
            extract_guided_constraint(&fmt).is_none(),
            "None response_format should not produce a constraint"
        );
    }

    #[test]
    fn test_response_format_json_schema_no_schema_value() {
        // json_schema type but no actual schema provided -- should return None
        let fmt = Some(ResponseFormat {
            type_field: "json_schema".to_string(),
            json_schema: Some(JsonSchemaSpec {
                name: "Empty".to_string(),
                description: None,
                schema: None,
                strict: None,
            }),
        });
        assert!(
            extract_guided_constraint(&fmt).is_none(),
            "json_schema without schema value should not produce a constraint"
        );
    }

    #[test]
    fn test_cache_salt_field_exists_on_sampling_params() {
        // Marker test: catches accidental field renames in crabinfer-core.
        // If this fails to compile, cache_salt was renamed and all four
        // propagation sites need updating.
        use crabinfer_core::serving::sequence::SamplingParams;
        let params = SamplingParams {
            cache_salt: Some("test-salt".to_string()),
            ..Default::default()
        };
        assert_eq!(params.cache_salt.as_deref(), Some("test-salt"));
    }
}

/// 23-09 (QWN4-04): reasoning effort resolution and the reasoning/content split.
#[cfg(test)]
mod qwen4_reasoning_tests {
    use super::*;
    use crate::routes::generation::{split_reasoning, ReasoningDelta, ReasoningSplit, ReasoningStream};
    use serde_json::{json, Value};
    use ReasoningEffort::{High, Low, Off, XHigh};

    fn resolve(effort: Option<&str>, kwargs: Value) -> Result<ReasoningEffort, ServerError> {
        resolve_reasoning(effort, Some(&kwargs).filter(|k| !k.is_null()))
    }

    #[test]
    fn qwen4_reasoning_precedence() {
        // (reasoning_effort, enable_thinking) -> effort; explicit effort always wins.
        let table: [(Option<&str>, Value, ReasoningEffort); 12] = [
            (None, Value::Null, High),
            (None, json!({"enable_thinking": true}), High),
            (None, json!({"enable_thinking": false}), Off),
            (Some("high"), Value::Null, High),
            (Some("high"), json!({"enable_thinking": true}), High),
            (Some("high"), json!({"enable_thinking": false}), High),
            (Some("low"), Value::Null, Low),
            (Some("low"), json!({"enable_thinking": true}), Low),
            (Some("low"), json!({"enable_thinking": false}), Low),
            (Some("off"), Value::Null, Off),
            // The official template raises here (llama-server's default); crabinfer must not.
            (Some("off"), json!({"enable_thinking": true}), Off),
            (Some("off"), json!({"enable_thinking": false}), Off),
        ];
        for (effort, kwargs, want) in table {
            let got = resolve(effort, kwargs.clone()).unwrap_or_else(|e| panic!("{effort:?} {kwargs}: {}", e.message));
            assert_eq!(got, want, "{effort:?} {kwargs}");
        }
        assert_eq!(resolve(Some("xhigh"), Value::Null).unwrap(), XHigh);
        assert_eq!(resolve(Some("none"), Value::Null).unwrap(), Off);
        assert_eq!(resolve(Some("LOW"), Value::Null).unwrap(), Low);
        // chat_template_kwargs.reasoning_effort sits between the two.
        assert_eq!(resolve(None, json!({"reasoning_effort": "low", "enable_thinking": false})).unwrap(), Low);
        assert_eq!(resolve(Some("high"), json!({"reasoning_effort": "off"})).unwrap(), High);
        assert_eq!(resolve(None, json!({"enable_thinking": null})).unwrap(), High);
        assert_eq!(resolve(None, json!("not an object")).unwrap(), High);
        // Unknown values are a 400 that lists the accepted ones.
        for (effort, kwargs) in [
            (Some("max"), Value::Null),
            (None, json!({"reasoning_effort": "max"})),
            (None, json!({"reasoning_effort": 3})),
            (None, json!({"enable_thinking": "yes"})),
        ] {
            let e = resolve(effort, kwargs.clone()).expect_err("rejected");
            assert_eq!(e.status, axum::http::StatusCode::BAD_REQUEST, "{effort:?} {kwargs}");
        }
        let e = resolve(Some("max"), Value::Null).unwrap_err();
        assert!(e.message.contains("xhigh, high, low, off"), "{}", e.message);
        // medium (the OpenAI SDK default) maps to high instead of a 400.
        assert_eq!(resolve(Some("medium"), Value::Null).unwrap(), High);
        assert_eq!(resolve(None, json!({"reasoning_effort": "Medium"})).unwrap(), High);
    }

    /// Token ids are bytes; 999 is `</think>` (special: decode skips it).
    const END: u32 = 999;
    fn ids(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }
    fn decode(ids: &[u32]) -> String {
        ids.iter().filter(|&&i| i != END).map(|&i| i as u8 as char).collect()
    }
    fn tokens(reasoning: &str, content: Option<&str>) -> Vec<u32> {
        let mut v = ids(reasoning);
        if let Some(c) = content {
            v.push(END);
            v.extend(ids(c));
        }
        v
    }

    /// Feed (id, text) pairs through the stream splitter; concatenated fields.
    fn stream(pairs: &[(u32, String)], end_id: Option<u32>) -> (String, String, Vec<ReasoningDelta>) {
        let mut sp = ReasoningStream::new(end_id);
        let mut deltas: Vec<ReasoningDelta> = pairs.iter().map(|(id, t)| sp.push(*id, t)).collect();
        deltas.push(sp.finish());
        let r = deltas.iter().filter_map(|d| d.reasoning.clone()).collect();
        let c = deltas.iter().filter_map(|d| d.content.clone()).collect();
        (r, c, deltas)
    }
    fn per_token(v: &[u32]) -> Vec<(u32, String)> {
        v.iter().map(|&i| (i, decode(&[i]))).collect()
    }

    #[test]
    fn qwen4_reasoning_split_complete() {
        let v = tokens("\nLet me add: 2+2=4.\n", Some("\n\nThe answer is **4**."));
        let s = split_reasoning(&v, Some(END), decode);
        assert_eq!(
            s,
            ReasoningSplit { reasoning: "Let me add: 2+2=4.".into(), content: "The answer is **4**.".into(), closed: true }
        );
        // The stream yields the same fields, reasoning strictly before content.
        let (r, c, deltas) = stream(&per_token(&v), Some(END));
        assert_eq!((r.as_str(), c.as_str()), (s.reasoning.as_str(), s.content.as_str()));
        let first_content = deltas.iter().position(|d| d.content.is_some()).unwrap();
        assert!(deltas[first_content..].iter().all(|d| d.reasoning.is_none()));
        // Only the first </think> splits.
        let v = tokens("a", Some("b</think>c"));
        assert_eq!(split_reasoning(&v, Some(END), decode).content, "b</think>c");
    }

    #[test]
    fn qwen4_reasoning_split_missing_end() {
        // max_tokens hit while thinking: everything is reasoning, content "".
        let v = tokens("still thinking about it ", None);
        let s = split_reasoning(&v, Some(END), decode);
        assert_eq!(s, ReasoningSplit { reasoning: "still thinking about it".into(), content: String::new(), closed: false });
        let (r, c, _) = stream(&per_token(&v), Some(END));
        assert_eq!((r.as_str(), c.as_str()), ("still thinking about it", ""));
        // A partial tag at the very end is reasoning text.
        let (r, _, _) = stream(&[(1, "x </th".into())], Some(END));
        assert_eq!(r, "x </th");
    }

    #[test]
    fn qwen4_reasoning_split_text_tag_across_chunks() {
        // A tokenizer where </think> decodes as text, split over detokenizer chunks.
        let chunks = ["Hmm", " ok\n</", "thi", "nk>\n\nDo", "ne", " </think> x"];
        let pairs: Vec<(u32, String)> = chunks.iter().map(|c| (1, c.to_string())).collect();
        let (r, c, deltas) = stream(&pairs, Some(END));
        assert_eq!((r.as_str(), c.as_str()), ("Hmm ok", "Done </think> x"));
        // Nothing of the tag leaks into reasoning, and it is not held past the tag.
        assert!(deltas.iter().all(|d| !d.reasoning.as_deref().unwrap_or("").contains('<')));
        let text: String = chunks.concat();
        let s = split_reasoning(&ids(&text), None, decode);
        assert_eq!((s.reasoning.as_str(), s.content.as_str()), ("Hmm ok", "Done </think> x"));
        // A prefix that turns out not to be the tag is released as reasoning.
        let (r, c, _) = stream(&[(1, "a </thi".into()), (1, "s is".into()), (END, String::new()), (2, "b".into())], Some(END));
        assert_eq!((r.as_str(), c.as_str()), ("a </this is", "b"));
        // The id splits even when the held text is a tag prefix.
        let (r, c, _) = stream(&[(1, "z </".into()), (END, String::new()), (2, " y".into())], Some(END));
        assert_eq!((r.as_str(), c.as_str()), ("z </", "y"));
    }

    // ── end to end on the tiny qwen4exp fixture (byte-level vocab, CPU) ──

    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    fn fixture_state(dir: &std::path::Path) -> Arc<AppState> {
        use crabinfer_core::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};
        let spec = write_tiny_qwen4_gguf(dir, &TinyQwen4Params::dense_f32()).unwrap();
        let c = crate::ServerConfig {
            model_path: spec.gguf_path.to_string_lossy().into_owned(),
            serving: true,
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            max_model_len: Some(1024),
            dtype: "f32".into(),
            ..crate::ServerConfig::default()
        };
        let mut c = c;
        crate::resolve_hybrid_serving(&mut c).unwrap();
        crate::build_state(&c).unwrap()
    }

    async fn post(state: &Arc<AppState>, body: Value) -> (StatusCode, String) {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = crate::routes::create_router(state.clone()).oneshot(req).await.unwrap();
        let status = resp.status();
        (status, String::from_utf8_lossy(&to_bytes(resp.into_body(), 1 << 24).await.unwrap()).into_owned())
    }

    fn chat(extra: Value) -> Value {
        let mut b = json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.0});
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    }

    /// (reasoning_content, content) of the streamed deltas.
    fn stream_fields(sse: &str) -> (Option<String>, String) {
        let (mut r, mut c) = (None::<String>, String::new());
        for line in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
            let v: Value = serde_json::from_str(line).unwrap();
            let Some(d) = v["choices"].get(0).map(|ch| &ch["delta"]) else { continue };
            if let Some(t) = d["reasoning_content"].as_str() {
                r.get_or_insert_with(String::new).push_str(t);
            }
            if let Some(t) = d["content"].as_str() {
                c.push_str(t);
            }
        }
        (r, c)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn qwen4_reasoning_fixture_requests() {
        let d = tempfile::tempdir().unwrap();
        let state = fixture_state(d.path());
        assert_eq!(state.chat_arch(), "qwen4");
        let usage = |b: &str| -> Value { serde_json::from_str::<Value>(b).unwrap()["usage"].clone() };

        // Prompt lengths (byte vocab): off = low + the </think> token; enable_thinking=false = off.
        let (s, low) = post(&state, chat(json!({"reasoning_effort": "low"}))).await;
        assert_eq!(s, StatusCode::OK, "{low}");
        let (s, off) = post(&state, chat(json!({"reasoning_effort": "off"}))).await;
        assert_eq!(s, StatusCode::OK, "{off}");
        let (_, et_false) = post(&state, chat(json!({"chat_template_kwargs": {"enable_thinking": false}}))).await;
        let p = |b: &str| usage(b)["prompt_tokens"].as_u64().unwrap();
        assert_eq!(p(&off), p(&low) + 1);
        assert_eq!(p(&et_false), p(&off));
        // Thinking off: never reasoning_content.
        for b in [&off, &et_false] {
            let v: Value = serde_json::from_str(b).unwrap();
            assert!(v["choices"][0]["message"].get("reasoning_content").is_none(), "{b}");
        }
        // Conflicting settings are not an error (effort wins).
        let (s, conflict) = post(&state, chat(json!({"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": true}}))).await;
        assert_eq!(s, StatusCode::OK, "{conflict}");
        assert_eq!(p(&conflict), p(&off));
        // Unknown effort: 400.
        let (s, bad) = post(&state, chat(json!({"reasoning_effort": "max"}))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}");
        // medium is served as high (same prompt), not a 400.
        let (s, medium) = post(&state, chat(json!({"reasoning_effort": "medium"}))).await;
        assert_eq!(s, StatusCode::OK, "{medium}");
        let (_, high) = post(&state, chat(json!({"reasoning_effort": "high"}))).await;
        assert_eq!(p(&medium), p(&high));

        // Default (high): streamed fields equal the non-streaming message.
        let (_, ns) = post(&state, chat(json!({}))).await;
        let msg = serde_json::from_str::<Value>(&ns).unwrap()["choices"][0]["message"].clone();
        let (s, sse) = post(&state, chat(json!({"stream": true}))).await;
        assert_eq!(s, StatusCode::OK);
        let (r, c) = stream_fields(&sse);
        assert_eq!(r.as_deref(), msg["reasoning_content"].as_str(), "{ns}\n{sse}");
        assert_eq!(c, msg["content"].as_str().unwrap_or(""), "{ns}\n{sse}");
        eprintln!("qwen4_reasoning_fixture: high reply {msg}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn qwen4_reasoning_other_families_untouched() {
        let d = tempfile::tempdir().unwrap();
        crabinfer_core::serving::testing::tiny_llama::write_tiny_llama(d.path()).unwrap();
        let c = crate::ServerConfig {
            model_path: d.path().to_string_lossy().into_owned(),
            serving: true,
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            ..crate::ServerConfig::default()
        };
        let state = crate::build_state(&c).unwrap();
        assert_ne!(state.chat_arch(), "qwen4");
        // Fields a qwen4 request would use (even invalid ones) are ignored, never 400.
        let extra = json!({"reasoning_effort": "medium", "chat_template_kwargs": {"enable_thinking": "x"}});
        let (s, b) = post(&state, chat(extra.clone())).await;
        assert_eq!(s, StatusCode::OK, "{b}");
        assert!(!b.contains("reasoning_content"), "{b}");
        let mut st = extra;
        st["stream"] = json!(true);
        let (s, sse) = post(&state, chat(st)).await;
        assert_eq!(s, StatusCode::OK);
        assert!(!sse.contains("reasoning_content"), "{sse}");
    }

    // ── 23-13: image input on the tiny qwen4exp fixture + tiny mmproj (CPU) ──

    const SHAPES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/validation/assets/qwen4/shapes.png");

    /// Tiny qwen4 GGUF with the tiny mmproj next to it as `mmproj-tiny.gguf`.
    fn write_vision_fixture(dir: &std::path::Path) -> std::path::PathBuf {
        use crabinfer_core::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};
        use crabinfer_core::serving::testing::tiny_qwen4_mmproj::{write_tiny_qwen4_mmproj, TinyQwen4MmprojParams};
        let spec = write_tiny_qwen4_gguf(dir, &TinyQwen4Params::dense_f32()).unwrap();
        let mm = write_tiny_qwen4_mmproj(dir, &TinyQwen4MmprojParams::default()).unwrap();
        std::fs::rename(&mm, dir.join("mmproj-tiny.gguf")).unwrap();
        spec.gguf_path
    }

    fn vision_state(dir: &std::path::Path, max_image_pixels: Option<u64>) -> Arc<AppState> {
        let gguf = write_vision_fixture(dir);
        let mut c = crate::ServerConfig {
            model_path: gguf.to_string_lossy().into_owned(),
            serving: true,
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            max_model_len: Some(1024),
            dtype: "f32".into(),
            ..crate::ServerConfig::default()
        };
        if let Some(n) = max_image_pixels {
            c.max_image_pixels = n;
        }
        crate::resolve_hybrid_serving(&mut c).unwrap();
        crate::build_state(&c).unwrap()
    }

    fn image_msg(url: &str) -> Value {
        json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "Describe this image."}
        ]}])
    }

    fn shapes_url() -> String {
        crabinfer_core::serving::testing::tiny_qwen4_mmproj::file_data_url(std::path::Path::new(SHAPES), "image/png").unwrap()
    }

    fn built(state: &Arc<AppState>, messages: Value) -> Result<generation::BuiltPrompt, crate::error::ServerError> {
        let msgs: Vec<crate::types::common::ChatMessage> = serde_json::from_value(messages).unwrap();
        let lease = state.slot.as_ref().unwrap().try_admit().unwrap();
        generation::build_prompt_with(state, &lease.pool, &msgs, ReasoningEffort::Off)
    }

    async fn post_to(state: &Arc<AppState>, uri: &str, body: Value) -> (StatusCode, String) {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = crate::routes::create_router(state.clone()).oneshot(req).await.unwrap();
        let status = resp.status();
        (status, String::from_utf8_lossy(&to_bytes(resp.into_body(), 1 << 24).await.unwrap()).into_owned())
    }

    /// A data: PNG (shapes.png, 512x384) reaches the engine as one image of
    /// 192 tokens at its expanded pad run; the request succeeds, streaming
    /// too, and usage counts the image tokens.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn qwen4_image_data_png_request() {
        use crabinfer_core::serving::testing::tiny_qwen4_gguf::IMAGE_PAD_ID;
        let d = tempfile::tempdir().unwrap();
        let state = vision_state(d.path(), None);
        assert!(state.features().vision);
        let b = built(&state, image_msg(&shapes_url())).unwrap();
        let mm = b.multimodal.as_ref().expect("one image");
        assert_eq!(mm.images.len(), 1);
        let im = &mm.images[0];
        assert_eq!((im.grid_thw, im.n_tokens), ([1, 24, 32], 192));
        assert_eq!(im.patches.len(), 24 * 32 * crabinfer_core::serving::models::qwen4_vision::PATCH_DIM);
        assert!(b.tokens[im.span()].iter().all(|&t| t == IMAGE_PAD_ID));
        assert_eq!(b.tokens.iter().filter(|&&t| t == IMAGE_PAD_ID).count(), 192);
        let text_only = built(&state, json!([{"role": "user", "content": "Describe this image."}])).unwrap();
        assert!(text_only.multimodal.is_none());
        // + <|vision_start|> + 192 pads + <|vision_end|>
        assert_eq!(b.tokens.len(), text_only.tokens.len() + 194);

        let body = json!({"model": "m", "messages": image_msg(&shapes_url()), "max_tokens": 4, "temperature": 0.0, "reasoning_effort": "off"});
        let (s, r) = post(&state, body.clone()).await;
        assert_eq!(s, StatusCode::OK, "{r}");
        let v: Value = serde_json::from_str(&r).unwrap();
        assert_eq!(v["usage"]["prompt_tokens"].as_u64(), Some(b.tokens.len() as u64), "{r}");
        assert!(v["usage"]["completion_tokens"].as_u64().unwrap() > 0);
        let mut st = body;
        st["stream"] = json!(true);
        st["stream_options"] = json!({"include_usage": true});
        let (s, sse) = post(&state, st).await;
        assert_eq!(s, StatusCode::OK, "{sse}");
        assert!(!sse.contains("\"error\""), "{sse}");
        assert!(sse.contains(&format!("\"prompt_tokens\":{}", b.tokens.len())), "{sse}");
        // /v1/models tells clients the model takes images.
        let req = Request::builder().uri("/v1/models").body(Body::empty()).unwrap();
        let resp = crate::routes::create_router(state.clone()).oneshot(req).await.unwrap();
        let m: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(m["data"][0]["vision"], json!(true), "{m}");
    }

    /// --max-image-pixels caps the resized area (aspect kept): 3000x2000
    /// under 1 MP gives <= 1024 image tokens.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn qwen4_image_oversized_downscaled() {
        use crabinfer_core::serving::testing::tiny_qwen4_mmproj::synthetic_png_data_url;
        let d = tempfile::tempdir().unwrap();
        let state = vision_state(d.path(), Some(1_048_576));
        assert_eq!(state.max_image_pixels(), 1_048_576);
        let b = built(&state, image_msg(&synthetic_png_data_url(3000, 2000))).unwrap();
        let im = &b.multimodal.as_ref().unwrap().images[0];
        let (gh, gw) = (im.grid_thw[1], im.grid_thw[2]);
        let (h, w) = (gh * 16, gw * 16);
        assert!(im.n_tokens <= 1024, "{} tokens", im.n_tokens);
        assert!((h * w) as u64 <= 1_048_576, "{w}x{h}");
        assert!(w > h, "landscape stays landscape: {w}x{h}");
        let ratio = w as f64 / h as f64;
        assert!((ratio - 1.5).abs() < 0.1, "aspect {ratio}");
        eprintln!("qwen4_image_oversized: 3000x2000 -> {w}x{h}, {} tokens", im.n_tokens);
    }

    /// Unsupported inputs get a 400 with a clear message, never a silent drop.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn qwen4_image_rejections() {
        let d = tempfile::tempdir().unwrap();
        let state = vision_state(d.path(), None);
        let req = |url: &str| json!({"model": "m", "messages": image_msg(url), "max_tokens": 2, "temperature": 0.0});
        let cases = [
            ("https://example.com/cat.png", "only data: image URLs are supported"),
            ("http://example.com/cat.png", "only data: image URLs are supported"),
            ("data:image/png;base64,@@@*not base64*", "bad base64"),
            ("data:image/gif;base64,R0lGODlh", "unsupported image media type"),
            ("data:image/png;base64,aGVsbG8gd29ybGQ=", "undecodable"),
        ];
        for (url, want) in cases {
            for stream in [false, true] {
                let mut b = req(url);
                b["stream"] = json!(stream);
                let (s, r) = post(&state, b).await;
                assert_eq!(s, StatusCode::BAD_REQUEST, "{url} stream={stream}: {r}");
                assert!(r.contains(want), "{url}: want {want:?} in {r}");
            }
        }
        // Image parts on the other endpoints of a vision model: 400, not "[image]" text.
        let (s, r) = post_to(
            &state,
            "/v1/responses",
            json!({"model": "m", "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": shapes_url()}, {"type": "input_text", "text": "hi"}]}]}),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r.contains("/v1/chat/completions"), "{r}");
        let (s, r) = post_to(
            &state,
            "/v1/messages",
            json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                {"type": "text", "text": "hi"}]}]}),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r.contains("/v1/chat/completions"), "{r}");

        // The same qwen4 model without its mmproj: 400 naming the missing tower.
        let d2 = tempfile::tempdir().unwrap();
        let plain = fixture_state(d2.path());
        assert!(!plain.features().vision);
        let (s, r) = post(&plain, req(&shapes_url())).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r.contains("does not accept images") && r.contains("--mmproj"), "{r}");

        // A llama model: 400 (before 23-13 the image was silently dropped).
        let d3 = tempfile::tempdir().unwrap();
        crabinfer_core::serving::testing::tiny_llama::write_tiny_llama(d3.path()).unwrap();
        let c = crate::ServerConfig {
            model_path: d3.path().to_string_lossy().into_owned(),
            serving: true,
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            ..crate::ServerConfig::default()
        };
        let llama = crate::build_state(&c).unwrap();
        let (s, r) = post(&llama, req(&shapes_url())).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{r}");
        assert!(r.contains("this model does not accept images"), "{r}");
        // Text-only requests are unaffected.
        let (s, r) = post(&llama, chat(json!({}))).await;
        assert_eq!(s, StatusCode::OK, "{r}");
    }

    /// mmproj discovery: the single sibling `mmproj*.gguf`; several without
    /// --mmproj is an error; `--mmproj none` and explicit paths.
    #[test]
    fn qwen4_image_mmproj_discovery() {
        let d = tempfile::tempdir().unwrap();
        let gguf = write_vision_fixture(d.path());
        let cfg = |mmproj: Option<&str>| crate::ServerConfig {
            model_path: gguf.to_string_lossy().into_owned(),
            mmproj: mmproj.map(str::to_string),
            ..crate::ServerConfig::default()
        };
        let sibling = d.path().join("mmproj-tiny.gguf");
        assert_eq!(crate::resolve_mmproj(&cfg(None)).unwrap(), Some(sibling.clone()));
        assert_eq!(crate::resolve_mmproj(&cfg(Some("none"))).unwrap(), None);
        assert_eq!(crate::resolve_mmproj(&cfg(Some(sibling.to_str().unwrap()))).unwrap(), Some(sibling.clone()));
        let e = crate::resolve_mmproj(&cfg(Some("/nonexistent/mmproj.gguf"))).unwrap_err();
        assert!(e.contains("no such file"), "{e}");
        std::fs::copy(&sibling, d.path().join("mmproj-other-f32.gguf")).unwrap();
        let e = crate::resolve_mmproj(&cfg(None)).unwrap_err();
        assert!(e.contains("several mmproj files") && e.contains("--mmproj"), "{e}");
        assert_eq!(crate::resolve_mmproj(&cfg(Some(sibling.to_str().unwrap()))).unwrap(), Some(sibling.clone()));
        // The load fails fast on the ambiguity, before any weight load.
        let mut c = cfg(None);
        c.serving = true;
        c.cpu = true;
        let e = crate::build_state(&c).map(|_| ()).unwrap_err().to_string();
        assert!(e.contains("several mmproj files"), "{e}");
        // No mmproj next to the model: vision off, no error.
        let d2 = tempfile::tempdir().unwrap();
        use crabinfer_core::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};
        let spec = write_tiny_qwen4_gguf(d2.path(), &TinyQwen4Params::dense_f32()).unwrap();
        let c2 = crate::ServerConfig { model_path: spec.gguf_path.to_string_lossy().into_owned(), ..crate::ServerConfig::default() };
        assert_eq!(crate::resolve_mmproj(&c2).unwrap(), None);
        // --mmproj on a non-qwen4 model is refused.
        let d3 = tempfile::tempdir().unwrap();
        crabinfer_core::serving::testing::tiny_llama::write_tiny_llama(d3.path()).unwrap();
        let c3 = crate::ServerConfig {
            model_path: d3.path().to_string_lossy().into_owned(),
            mmproj: Some(sibling.to_string_lossy().into_owned()),
            ..crate::ServerConfig::default()
        };
        assert!(crate::resolve_mmproj(&c3).unwrap_err().contains("only Qwen4"));
    }

    /// --max-image-pixels: flag parse, TOML and the default.
    #[test]
    fn qwen4_image_max_pixels_config() {
        use crate::config::{apply_cli_overrides, parse_max_image_pixels, CliOverrides, CrabInferConfig};
        assert_eq!(crate::ServerConfig::default().max_image_pixels, 4_194_304);
        assert_eq!(CrabInferConfig::default().to_server_config().max_image_pixels, 4_194_304);
        let t: CrabInferConfig = toml::from_str("max_image_pixels = 1048576\nmmproj = \"none\"").unwrap();
        let mut sc = t.to_server_config();
        assert_eq!((sc.max_image_pixels, sc.mmproj.as_deref()), (1_048_576, Some("none")));
        apply_cli_overrides(&mut sc, &CliOverrides { max_image_pixels: Some(2_000_000), ..Default::default() });
        assert_eq!(sc.max_image_pixels, 2_000_000);
        assert_eq!(parse_max_image_pixels("1_048_576"), Ok(1_048_576));
        assert!(parse_max_image_pixels("1000").is_err());
        assert!(parse_max_image_pixels("4MP").is_err());
    }
}
