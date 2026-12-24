//! Shared generation core (17-06): prompt building, tool and response-format
//! injection, guided-constraint extraction, tool-call parsing and token
//! collection. Extracted from `routes/openai.rs` with no behaviour change for
//! `/v1/chat/completions`; `/v1/responses` (routes/responses.rs) runs on the
//! same functions, so both endpoints render tools and parse `<tool_call>`
//! output identically.

use crate::chat_template::apply_chat_template;
use crate::error::ServerError;
use crate::state::AppState;
use crate::types::common::ChatMessage;
use crate::types::openai::{FunctionCall, ResponseFormat, ToolCall, ToolChoice, ToolDefinition};
use crabinfer_core::chat_template::ReasoningEffort;
use crabinfer_core::serving::engine_loop::{GeneratedToken, TokenReceiver};
use crabinfer_core::serving::guided::GuidedConstraint;
use crabinfer_core::serving::sequence::{FinishReason, SamplingParams};
use crabinfer_core::serving::models::qwen4_vision::{self, PreparedImage};
use crabinfer_core::serving::models::MultimodalInput;
use crabinfer_core::serving::worker_pool::WorkerPool;
use std::sync::Arc;

use super::timeout::{Deadline, TimedOut};

// ---------------------------------------------------------------------------
// Prompt -> tokens -> sampling params -> collect
// ---------------------------------------------------------------------------

/// A templated, tokenized prompt.
pub(crate) struct BuiltPrompt {
    pub text: String,
    /// With images: `<|image_pad|>` already expanded (23-13), so
    /// `tokens.len()` counts the image tokens (`usage.prompt_tokens`).
    pub tokens: Vec<u32>,
    /// System-prefix pin hint (Phase 16), from the leading system messages.
    pub pin_prefix_tokens: Option<usize>,
    /// The request's images for the engine (None for text-only prompts).
    pub multimodal: Option<Arc<MultimodalInput>>,
}

impl BuiltPrompt {
    /// Submit the prompt (with its images, if any) to `engine`.
    pub fn submit(self, engine: &WorkerPool, params: SamplingParams) -> Result<TokenReceiver, ServerError> {
        engine.submit_with_multimodal(self.tokens, params, self.multimodal).map_err(ServerError::from_engine)
    }
}

// ---------------------------------------------------------------------------
// Request images (23-13, QWN4-07)
// ---------------------------------------------------------------------------

/// The qwen4 image placeholder token (`ple.image_token_id`; 248056 on the real model).
const IMAGE_PAD: &str = "<|image_pad|>";

/// Where a request image comes from. HTTP requests only carry `Url`s
/// (OpenAI `image_url` parts); `File` is for the in-process CLI.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ImageSource {
    Url(String),
    File(std::path::PathBuf),
}

/// The `image_url` parts of `messages`, in prompt order.
pub(crate) fn message_image_sources(messages: &[ChatMessage]) -> Vec<ImageSource> {
    messages.iter().flat_map(|m| m.image_urls()).map(|u| ImageSource::Url(u.url.clone())).collect()
}

/// Decode and preprocess one image (400 on anything the client got wrong).
fn prepare_request_image(k: usize, src: &ImageSource, max_pixels: u64) -> Result<PreparedImage, ServerError> {
    let bad = |e: &dyn std::fmt::Display| ServerError::bad_request(format!("image {k}: {e}"));
    let img = match src {
        ImageSource::Url(u) if u.trim_start().starts_with("data:") => qwen4_vision::decode_data_url(u.trim()).map_err(|e| bad(&e))?,
        ImageSource::Url(u) => {
            let scheme = u.split_once(':').map(|(s, _)| s).unwrap_or("").to_ascii_lowercase();
            let what = if scheme == "http" || scheme == "https" { format!("an {scheme} URL") } else { "not a data: URL".to_string() };
            return Err(bad(&format!(
                "only data: image URLs are supported ({what} was given); send the image inline as data:image/png;base64,... (png, jpeg or webp)"
            )));
        }
        ImageSource::File(p) => qwen4_vision::load_image_file(p).map_err(|e| bad(&e))?,
    };
    qwen4_vision::prepare_image(&img, max_pixels).map_err(|e| bad(&e))
}

/// Turn the prompt's single `<|image_pad|>` per image into the image's pads
/// and build the engine input. Errors (400): the model has no vision tower,
/// the template is not qwen4, an image is not a data URL / cannot be decoded,
/// or the placeholders do not match the images.
fn attach_images(
    state: &AppState,
    engine: &WorkerPool,
    architecture: &str,
    tokens: Vec<u32>,
    sources: &[ImageSource],
) -> Result<(Vec<u32>, Option<Arc<MultimodalInput>>), ServerError> {
    if sources.is_empty() {
        return Ok((tokens, None));
    }
    let features = state.features();
    if !features.vision {
        return Err(ServerError::bad_request(if features.hybrid_recurrent {
            "this model does not accept images: it was loaded without its vision tower \
             (put the mmproj-*.gguf next to the model or pass --mmproj PATH)"
                .to_string()
        } else {
            format!("this model does not accept images ({} has no vision tower; image input needs a Qwen4 model with its mmproj)", state.model_id())
        }));
    }
    if !crate::chat_template::is_qwen4(architecture) {
        return Err(ServerError::bad_request(format!(
            "image input needs the qwen4 chat template (the active template is {architecture:?})"
        )));
    }
    let max_pixels = state.max_image_pixels();
    let t0 = std::time::Instant::now();
    let images = sources
        .iter()
        .enumerate()
        .map(|(k, s)| prepare_request_image(k, s, max_pixels))
        .collect::<Result<Vec<_>, _>>()?;
    let pad = engine
        .tokenizer()
        .token_to_id(IMAGE_PAD)
        .ok_or_else(|| ServerError::internal("the tokenizer has no <|image_pad|> token"))?;
    for (k, im) in images.iter().enumerate() {
        tracing::info!(
            "image {k}: {}x{} -> {}x{} ({} tokens; cap {max_pixels} px)",
            im.source_size.0,
            im.source_size.1,
            im.resized_size.0,
            im.resized_size.1,
            im.n_tokens
        );
    }
    let (tokens, mm) = qwen4_vision::expand_image_pads(&tokens, pad, images).map_err(ServerError::bad_request)?;
    tracing::debug!("images prepared in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    Ok((tokens, Some(Arc::new(mm))))
}

/// Apply the chat template to already prepared messages (see
/// [`prepare_messages`]), tokenize, and compute the system-prefix pin hint.
pub(crate) fn build_prompt(
    state: &AppState,
    engine: &WorkerPool,
    messages: &[ChatMessage],
) -> Result<BuiltPrompt, ServerError> {
    build_prompt_with(state, engine, messages, ReasoningEffort::default())
}

/// [`build_prompt_images`] with the messages' own `image_url` parts.
pub(crate) fn build_prompt_with(
    state: &AppState,
    engine: &WorkerPool,
    messages: &[ChatMessage],
    effort: ReasoningEffort,
) -> Result<BuiltPrompt, ServerError> {
    build_prompt_images(state, engine, messages, effort, &message_image_sources(messages))
}

/// [`build_prompt`] with a reasoning effort (qwen4 family only; other
/// families render exactly as [`build_prompt`]) and the request's images
/// (`images` in prompt order, one per image part of `messages`).
pub(crate) fn build_prompt_images(
    state: &AppState,
    engine: &WorkerPool,
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    images: &[ImageSource],
) -> Result<BuiltPrompt, ServerError> {
    let architecture = super::openai::resolve_architecture(state);
    let (text, tokens) = if crate::chat_template::is_qwen4(&architecture) {
        let pieces = crate::chat_template::qwen4_pieces(messages, effort);
        let text = crabinfer_core::chat_template::qwen4_pieces_to_string(&pieces);
        let tokens = crate::chat_template::encode_qwen4_pieces(engine.tokenizer(), &pieces, |s| {
            engine.encode(s).map_err(|e| e.to_string())
        })
        .map_err(|e| ServerError::internal(format!("tokenization failed: {e}")))?;
        (text, tokens)
    } else {
        let text = apply_chat_template(&architecture, messages);
        let tokens = engine
            .encode(&text)
            .map_err(|e| ServerError::internal(format!("tokenization failed: {e}")))?;
        (text, tokens)
    };
    let (tokens, multimodal) = attach_images(state, engine, &architecture, tokens, images)?;
    let pin_prefix_tokens = state.system_prefix.hint(&architecture, messages, &tokens, |s| {
        engine.encode(s).map_err(|e| e.to_string())
    });
    Ok(BuiltPrompt { text, tokens, pin_prefix_tokens, multimodal })
}

/// The sampling fields every chat-style endpoint sets; callers add the rest
/// with struct-update syntax.
pub(crate) fn sampling_params(
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    guided_constraint: Option<GuidedConstraint>,
    model: &str,
    pin_prefix_tokens: Option<usize>,
) -> SamplingParams {
    // Optional LoRA adapter from the model field (e.g. "llama:my-adapter").
    let (_base_model, lora_adapter) = crabinfer_core::serving::lora::parse_model_adapter(model);
    SamplingParams {
        temperature,
        top_p,
        max_tokens,
        guided_constraint,
        lora_adapter: lora_adapter.map(|s| s.to_string()),
        pin_prefix_tokens,
        ..SamplingParams::default()
    }
}

/// Generated token ids of one finished request.
#[derive(Debug, Default)]
pub(crate) struct Collected {
    pub ids: Vec<u32>,
    /// None when the channel closed without a finish reason.
    pub finish: Option<FinishReason>,
}

/// Why [`collect`] stopped early.
#[derive(Debug)]
pub(crate) enum CollectError {
    /// The deadline passed; `generated` tokens had arrived. The caller drops
    /// the receiver, which cancels the sequence.
    TimedOut { generated: usize },
    /// The engine reported an error; the reason when it has one for the
    /// client (`GeneratedToken.error`, e.g. image input refused, 23-12).
    Engine(Option<String>),
}

/// Client-facing message for an engine error token.
pub(crate) fn engine_error_message(reason: Option<&str>) -> String {
    match reason {
        Some(r) => format!("inference failed: {r}"),
        None => "inference failed: model forward pass error (see server logs)".to_string(),
    }
}

/// Receive tokens until a finish reason, channel close, engine error or the
/// deadline. `on_token` sees every token (the error sentinel included) before
/// it is checked, in arrival order.
pub(crate) async fn collect(
    rx: &mut TokenReceiver,
    deadline: &Deadline,
    mut on_token: impl FnMut(&GeneratedToken),
) -> Result<Collected, CollectError> {
    let mut out = Collected::default();
    loop {
        match deadline.recv(rx).await {
            Ok(Some(tok)) => {
                on_token(&tok);
                if tok.finish_reason == Some(FinishReason::Error) {
                    return Err(CollectError::Engine(tok.error.clone()));
                }
                out.ids.push(tok.token_id);
                if let Some(reason) = tok.finish_reason {
                    out.finish = Some(reason);
                    return Ok(out);
                }
            }
            Ok(None) => return Ok(out),
            Err(TimedOut) => return Err(CollectError::TimedOut { generated: out.ids.len() }),
        }
    }
}

/// Incremental detokenization: emits only text that is final (a token that
/// ends inside a multi-byte character is held until the character is
/// complete). Decodes a short window, not the whole output, per token.
#[derive(Debug, Default)]
pub(crate) struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl IncrementalDecoder {
    /// Add one token; returns the newly final text (possibly empty).
    pub fn push(&mut self, id: u32, decode: impl Fn(&[u32]) -> String) -> String {
        self.ids.push(id);
        let prefix = decode(&self.ids[self.prefix_offset..self.read_offset]);
        let full = decode(&self.ids[self.prefix_offset..]);
        if full.ends_with('\u{FFFD}') || full.len() <= prefix.len() && full.starts_with(&prefix) {
            return String::new(); // incomplete character, or nothing new yet
        }
        // Normally `full` extends `prefix`; if the tokenizer re-merged the
        // window, emit what follows the longest common prefix.
        let common = if full.starts_with(&prefix) {
            prefix.len()
        } else {
            full.char_indices()
                .zip(prefix.chars())
                .find(|((_, a), b)| a != b)
                .map(|((i, _), _)| i)
                .unwrap_or(prefix.len().min(full.len()))
        };
        let common = (0..=common).rev().find(|&i| full.is_char_boundary(i)).unwrap_or(0);
        self.prefix_offset = self.read_offset;
        self.read_offset = self.ids.len();
        full[common..].to_string()
    }

    /// Whatever is still held (an incomplete character at the very end).
    pub fn finish(&self, decode: impl Fn(&[u32]) -> String) -> String {
        let prefix = decode(&self.ids[self.prefix_offset..self.read_offset]);
        let full = decode(&self.ids[self.prefix_offset..]);
        if full.len() > prefix.len() && full.starts_with(&prefix) {
            full[prefix.len()..].to_string()
        } else {
            String::new()
        }
    }
}

// ---------------------------------------------------------------------------
// Reasoning / content split (thinking models, qwen4 family)
// ---------------------------------------------------------------------------

/// End-of-reasoning tag. In the Qwen4 vocab it is a special token, which
/// `decode` skips, so the split goes by token id; the text match covers
/// tokenizers where the tag decodes as text.
pub(crate) const THINK_END: &str = "</think>";

/// A finished reply split at the first `</think>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReasoningSplit {
    /// Text before `</think>`, trimmed (all of the output if it never closed).
    pub reasoning: String,
    /// Text after `</think>`, leading whitespace removed ("" if it never closed).
    pub content: String,
    /// Whether `</think>` appeared.
    pub closed: bool,
}

/// Split generated `ids` (of a prompt that ended with an open `<think>`) at
/// the first `end_id` token, else at the first `</think>` in the decoded text.
pub(crate) fn split_reasoning(ids: &[u32], end_id: Option<u32>, decode: impl Fn(&[u32]) -> String) -> ReasoningSplit {
    let (reasoning, content, closed) = match end_id.and_then(|e| ids.iter().position(|&i| i == e)) {
        Some(k) => (decode(&ids[..k]), decode(&ids[k + 1..]), true),
        None => {
            let text = decode(ids);
            match text.find(THINK_END) {
                Some(i) => (text[..i].to_string(), text[i + THINK_END.len()..].to_string(), true),
                None => (text, String::new(), false),
            }
        }
    };
    ReasoningSplit { reasoning: reasoning.trim().to_string(), content: content.trim_start().to_string(), closed }
}

/// What one streamed token adds to each field (None = nothing).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ReasoningDelta {
    pub reasoning: Option<String>,
    pub content: Option<String>,
}

/// Streaming counterpart of [`split_reasoning`]: text goes to reasoning until
/// the `</think>` token (or text, even when split across chunks) and to
/// content after it. Leading whitespace of both fields and the reasoning's
/// trailing whitespace are dropped, so the concatenated deltas equal the
/// non-streaming split.
#[derive(Debug)]
pub(crate) struct ReasoningStream {
    end_id: Option<u32>,
    in_reasoning: bool,
    /// Reasoning text held back: trailing whitespace and/or a `</think>` prefix.
    pending: String,
    reasoning_started: bool,
    content_started: bool,
}

impl ReasoningStream {
    pub fn new(end_id: Option<u32>) -> Self {
        Self { end_id, in_reasoning: true, pending: String::new(), reasoning_started: false, content_started: false }
    }

    pub fn push(&mut self, token_id: u32, text: &str) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        if !self.in_reasoning {
            out.content = self.content(text);
            return out;
        }
        if Some(token_id) == self.end_id {
            // The held text is real reasoning (a partial tag that never completed).
            let held = std::mem::take(&mut self.pending);
            out.reasoning = self.reasoning(held.trim_end());
            self.in_reasoning = false;
            out.content = self.content(text.strip_prefix(THINK_END).unwrap_or(text));
            return out;
        }
        let buf = std::mem::take(&mut self.pending) + text;
        if let Some(i) = buf.find(THINK_END) {
            out.reasoning = self.reasoning(buf[..i].trim_end());
            self.in_reasoning = false;
            out.content = self.content(&buf[i + THINK_END.len()..]);
            return out;
        }
        // Hold a suffix that may start `</think>`, and the whitespace before it.
        let tag_hold = (1..THINK_END.len())
            .rev()
            .find(|&n| buf.len() >= n && buf.is_char_boundary(buf.len() - n) && THINK_END.starts_with(&buf[buf.len() - n..]))
            .unwrap_or(0);
        let body = &buf[..buf.len() - tag_hold];
        let emit = body.trim_end();
        self.pending = buf[emit.len()..].to_string();
        out.reasoning = self.reasoning(emit);
        out
    }

    /// Flush at the end of the stream (held reasoning, if `</think>` never came).
    pub fn finish(&mut self) -> ReasoningDelta {
        let held = std::mem::take(&mut self.pending);
        ReasoningDelta { reasoning: if self.in_reasoning { self.reasoning(held.trim_end()) } else { None }, content: None }
    }

    fn reasoning(&mut self, s: &str) -> Option<String> {
        let s = if self.reasoning_started { s } else { s.trim_start() };
        if s.is_empty() {
            return None;
        }
        self.reasoning_started = true;
        Some(s.to_string())
    }

    fn content(&mut self, s: &str) -> Option<String> {
        let s = if self.content_started { s } else { s.trim_start() };
        if s.is_empty() {
            return None;
        }
        self.content_started = true;
        Some(s.to_string())
    }
}

// ---------------------------------------------------------------------------
// Message preparation (tool & response_format injection)
// ---------------------------------------------------------------------------

/// Prepare messages for template application.
///
/// - Injects tool definitions as a system message if tools are provided
/// - Injects response_format constraints as a system message
/// - Converts `tool` role messages into user messages
/// - Converts assistant tool_calls into visible `<tool_call>` text
pub(crate) fn prepare_messages(
    messages: &[crate::types::common::ChatMessage],
    tools: &Option<Vec<ToolDefinition>>,
    tool_choice: &Option<ToolChoice>,
    response_format: &Option<ResponseFormat>,
) -> Vec<crate::types::common::ChatMessage> {
    use crate::types::common::ChatMessage;

    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 2);

    // Inject tools system message if tools are provided
    if let Some(ref tools) = tools {
        if !tools.is_empty() {
            let tools_prompt = build_tools_system_prompt(tools, tool_choice);
            out.push(ChatMessage {
                role: "system".to_string(),
                content: Some(tools_prompt.into()),
                tool_call_id: None,
                tool_calls: None,
                name: None,
                reasoning_content: None,
            });
        }
    }

    // Inject response_format constraint
    if let Some(ref fmt) = response_format {
        if let Some(prompt) = build_response_format_prompt(fmt) {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: Some(prompt.into()),
                tool_call_id: None,
                tool_calls: None,
                name: None,
                reasoning_content: None,
            });
        }
    }

    // Convert messages, handling special roles
    for msg in messages {
        match msg.role.as_str() {
            "tool" => {
                // Convert tool result into a user-visible message
                let tool_name = msg.name.as_deref().unwrap_or("tool");
                let tool_id = msg.tool_call_id.as_deref().unwrap_or("unknown");
                let result_text = msg.content_str();
                out.push(ChatMessage {
                    role: "user".to_string(),
                    content: Some(format!(
                        "[Tool result for {tool_name} (call_id: {tool_id})]:\n{result_text}"
                    ).into()),
                    tool_call_id: None,
                    tool_calls: None,
                    name: None,
                    reasoning_content: None,
                });
            }
            "assistant" if msg.tool_calls.is_some() => {
                // Convert assistant tool_calls into visible text
                let mut content = msg.content_str().to_string();
                if let Some(ref calls) = msg.tool_calls {
                    for call in calls {
                        content.push_str(&format!(
                            "\n<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>",
                            call.function.name, call.function.arguments
                        ));
                    }
                }
                out.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: Some(content.into()),
                    tool_call_id: None,
                    tool_calls: None,
                    name: None,
                    reasoning_content: msg.reasoning_content.clone(),
                });
            }
            _ => {
                out.push(msg.clone());
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Tool call parsing
// ---------------------------------------------------------------------------

/// Build a system prompt snippet describing available tools.
///
/// This is injected into the prompt when `tools` are provided, so the model
/// knows the function signatures and can produce structured tool calls.
pub(crate) fn build_tools_system_prompt(tools: &[ToolDefinition], tool_choice: &Option<ToolChoice>) -> String {
    let mut prompt = String::from(
        "You have access to the following tools. To call a tool, respond with a JSON object \
         wrapped in <tool_call> tags. You may call multiple tools.\n\n\
         Format:\n\
         <tool_call>\n\
         {\"name\": \"function_name\", \"arguments\": {\"arg1\": \"value1\"}}\n\
         </tool_call>\n\n\
         Available tools:\n",
    );

    for tool in tools {
        if tool.type_field != "function" {
            continue;
        }
        prompt.push_str(&format!("\n### {}\n", tool.function.name));
        if let Some(ref desc) = tool.function.description {
            prompt.push_str(&format!("{}\n", desc));
        }
        if let Some(ref params) = tool.function.parameters {
            prompt.push_str(&format!(
                "Parameters: {}\n",
                serde_json::to_string(params).unwrap_or_default()
            ));
        }
    }

    // Add guidance based on tool_choice
    match tool_choice {
        Some(ToolChoice::String(s)) if s == "required" => {
            prompt.push_str("\nYou MUST call at least one tool in your response.\n");
        }
        Some(ToolChoice::String(s)) if s == "none" => {
            prompt.push_str("\nDo NOT call any tools. Respond with text only.\n");
        }
        Some(ToolChoice::Specific(spec)) => {
            prompt.push_str(&format!(
                "\nYou MUST call the tool named \"{}\".\n",
                spec.function.name
            ));
        }
        _ => {} // "auto" or None — model decides
    }

    prompt
}

// ---------------------------------------------------------------------------
// Response format (JSON mode / structured output)
// ---------------------------------------------------------------------------

/// Extract a guided decoding constraint from the request's response_format.
///
/// Returns `Some(GuidedConstraint)` for `json_schema` type (token-level DFA masking).
/// Returns `None` for `json_object` (prompt-only), `text`, or missing format.
/// The prompt-based injection (`build_response_format_prompt`) still runs alongside
/// the token-level constraint for belt-and-suspenders reliability.
pub(crate) fn extract_guided_constraint(response_format: &Option<ResponseFormat>) -> Option<GuidedConstraint> {
    let fmt = response_format.as_ref()?;
    match fmt.type_field.as_str() {
        "json_schema" => {
            let spec = fmt.json_schema.as_ref()?;
            let schema = spec.schema.as_ref()?;
            Some(GuidedConstraint::JsonSchema(schema.clone()))
        }
        _ => None, // "text", "json_object", unknown -- no token-level constraint
    }
}

/// Build a system prompt for response_format constraints.
///
/// Returns `None` for "text" (no constraint) or unrecognized types.
pub(crate) fn build_response_format_prompt(fmt: &ResponseFormat) -> Option<String> {
    match fmt.type_field.as_str() {
        "json_object" => Some(
            "You must respond with valid JSON only. Do not include any text outside the JSON object. \
             Do not wrap the response in markdown code blocks. Output a single JSON object."
                .to_string(),
        ),
        "json_schema" => {
            let spec = fmt.json_schema.as_ref()?;
            let mut prompt = format!(
                "You must respond with valid JSON that conforms to the \"{}\" schema.\n\
                 Do not include any text outside the JSON object. \
                 Do not wrap the response in markdown code blocks.\n",
                spec.name
            );
            if let Some(ref desc) = spec.description {
                prompt.push_str(&format!("Description: {desc}\n"));
            }
            if let Some(ref schema) = spec.schema {
                prompt.push_str(&format!(
                    "JSON Schema:\n{}\n",
                    serde_json::to_string_pretty(schema).unwrap_or_default()
                ));
            }
            if spec.strict == Some(true) {
                prompt.push_str("Your response MUST strictly match every field, type, and constraint in the schema.\n");
            }
            Some(prompt)
        }
        _ => None, // "text" or unknown — no constraint
    }
}


// ---------------------------------------------------------------------------
// Tool call parsing
// ---------------------------------------------------------------------------

/// Try to parse tool calls from model output text.
///
/// Looks for `<tool_call>...</tool_call>` blocks containing JSON with
/// `name` and `arguments` fields. Returns `None` if no tool calls found.
pub(crate) fn parse_tool_calls_from_output(text: &str) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    let mut search_from = 0;

    loop {
        let start_tag = "<tool_call>";
        let end_tag = "</tool_call>";

        let start = match text[search_from..].find(start_tag) {
            Some(pos) => search_from + pos + start_tag.len(),
            None => break,
        };
        let end = match text[start..].find(end_tag) {
            Some(pos) => start + pos,
            None => break,
        };
        search_from = end + end_tag.len();

        let json_str = text[start..end].trim();
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str) {
            let name = parsed
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let arguments = parsed
                .get("arguments")
                .map(|v| {
                    if v.is_string() {
                        v.as_str().unwrap_or("{}").to_string()
                    } else {
                        serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string())
                    }
                })
                .unwrap_or_else(|| "{}".to_string());

            calls.push(ToolCall {
                id: format!("call_{}", generate_tool_call_id()),
                type_field: "function".to_string(),
                function: FunctionCall { name, arguments },
            });
        }
    }

    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

/// [`parse_tool_calls_from_output`], plus: a trailing `<tool_call>` that the
/// model left unclosed (it stopped at EOS right after the JSON, which Qwen2.5
/// does) counts as closed by the end of the output. The call is only accepted
/// when its JSON parses, so a truncated call is still not a call. Used by
/// `/v1/responses`; chat keeps the strict parser.
pub(crate) fn parse_tool_calls_lenient(text: &str) -> Option<Vec<ToolCall>> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let unclosed = text.rfind(OPEN).is_some_and(|i| !text[i..].contains(CLOSE));
    if !unclosed {
        return parse_tool_calls_from_output(text);
    }
    let closed = format!("{}\n{CLOSE}", text.trim_end());
    parse_tool_calls_from_output(&closed)
}

/// Unique id for a tool call (`call_` is prefixed by the caller):
/// unix millis (11 hex) + a process-wide counter (8 hex), so calls minted in
/// the same nanosecond burst never collide (the old `subsec_nanos` id could).
pub(crate) fn generate_tool_call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default();
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{millis:011x}{n:08x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_chars(table: &'static [&'static str]) -> impl Fn(&[u32]) -> String {
        move |ids: &[u32]| ids.iter().map(|&i| table[i as usize]).collect()
    }

    #[test]
    fn incremental_decoder_concatenates_to_full_text() {
        let table: &[&str] = &["he", "llo", " ", "wor", "ld"];
        let dec = decode_chars(table);
        let mut d = IncrementalDecoder::default();
        let mut s = String::new();
        for id in [0u32, 1, 2, 3, 4] {
            s.push_str(&d.push(id, &dec));
        }
        s.push_str(&d.finish(&dec));
        assert_eq!(s, "hello world");
    }

    #[test]
    fn incremental_decoder_holds_partial_utf8() {
        // Byte-level tokens: "é" = [0xC3, 0xA9] split over two tokens.
        let dec = |ids: &[u32]| {
            let bytes: Vec<u8> = ids.iter().map(|&i| [b'a', 0xC3, 0xA9][i as usize]).collect();
            String::from_utf8_lossy(&bytes).to_string()
        };
        let mut d = IncrementalDecoder::default();
        assert_eq!(d.push(0, dec), "a");
        assert_eq!(d.push(1, dec), "");
        assert_eq!(d.push(2, dec), "é");
        assert_eq!(d.finish(dec), "");
    }

    #[test]
    fn lenient_parser_accepts_trailing_unclosed_call() {
        let text = "<tool_call>\n{\"name\": \"exec_command\",\"arguments\":{\"cmd\":\"ls -l\"}}";
        assert!(parse_tool_calls_from_output(text).is_none(), "strict parser unchanged");
        let calls = parse_tool_calls_lenient(text).expect("lenient");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "exec_command");
        assert_eq!(calls[0].function.arguments, r#"{"cmd":"ls -l"}"#);
        // A closed call followed by an unclosed one: both.
        let two = "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": {}}";
        let names: Vec<String> = parse_tool_calls_lenient(two).unwrap().into_iter().map(|c| c.function.name).collect();
        assert_eq!(names, ["a", "b"]);
        // Truncated JSON is still not a call; plain text is not a call.
        assert!(parse_tool_calls_lenient("<tool_call>{\"name\": \"a\", \"argu").is_none());
        assert!(parse_tool_calls_lenient("<tool_call>").is_none());
        assert!(parse_tool_calls_lenient("no tools here").is_none());
        // Closed input is parsed exactly as the strict parser does.
        let closed = "<tool_call>{\"name\": \"x\", \"arguments\": {\"k\": 1}}</tool_call>";
        assert_eq!(parse_tool_calls_lenient(closed).unwrap()[0].function.arguments, r#"{"k":1}"#);
    }

    #[test]
    fn tool_call_ids_unique_in_a_burst() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..10_000 {
            let id = generate_tool_call_id();
            assert!(id.chars().all(|c| c.is_ascii_hexdigit()), "{id}");
            assert!(seen.insert(id));
        }
    }
}
