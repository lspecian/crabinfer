//! OpenAI Responses API request types and the stateless translation to chat (17-03, OPS-08).
//!
//! Codex CLI only speaks the Responses wire API. This module parses a Responses
//! request leniently (unknown fields are ignored, and unknown item/tool/part
//! types fall into `#[serde(other)]` variants). It then translates the request
//! into the server's existing chat representation, so the route (17-06) can
//! reuse `prepare_messages`, the chat template, the tool-call parser and the
//! guided-decoding constraint.
//!
//! The translation is pure and deterministic: the same request always yields
//! byte-identical messages, which keeps the prompt prefix stable for the prefix
//! cache.
//!
//! The server is stateless. `previous_response_id`, `conversation` and
//! `background: true` are refused with [`STATELESS_ERROR`].

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Deserializer};

use crate::types::common::{ChatMessage, FunctionCallMessage, MessageContent, ToolCallMessage};
use crate::types::openai::{
    FunctionDefinition, ToolChoice, ToolChoiceFunction, ToolChoiceSpecific, ToolDefinition,
};

/// Error text (used as a 400 message) for stateful requests.
pub const STATELESS_ERROR: &str = "stateless server: resend the full input";

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

/// `POST /v1/responses` body. No `deny_unknown_fields`: Codex sends
/// `client_metadata`, `service_tier` and others, which are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub input: ResponsesInput,
    #[serde(default, deserialize_with = "null_as_default")]
    pub tools: Vec<ToolDef>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub max_output_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub text: Option<TextConfig>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub conversation: Option<serde_json::Value>,
    #[serde(default)]
    pub background: Option<bool>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    pub reasoning: Option<serde_json::Value>,
    #[serde(default)]
    pub include: Option<serde_json::Value>,
    /// CrabInfer extension (17-06): constrain the whole output to this regex
    /// (token-level guided decoding). Takes precedence over `text.format`.
    #[serde(default)]
    pub guided_regex: Option<String>,
}

fn null_as_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// `input`: a plain string (one user message) or a list of items.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<InputItem>),
}

impl Default for ResponsesInput {
    fn default() -> Self {
        ResponsesInput::Items(Vec::new())
    }
}

/// `text` config: `format` ({type: text | json_object | json_schema, ...}) and `verbosity` (ignored).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct TextConfig {
    #[serde(default)]
    pub format: Option<serde_json::Value>,
    #[serde(default)]
    pub verbosity: Option<String>,
}

/// One input item. Items without `type` but with `role` are messages (Codex and
/// the OpenAI SDK both allow that); items with neither, and unknown types
/// (reasoning, compaction, web_search_call, local_shell_call, item_reference, ...)
/// become `Other` and are dropped. Wire shape: internally tagged by `type`.
#[derive(Debug, Clone)]
pub enum InputItem {
    Message { role: String, content: MessageContentIn },
    FunctionCall {
        name: String,
        arguments: String,
        call_id: String,
        /// Set by Codex for namespaced tools (if at all); informational.
        namespace: Option<String>,
    },
    FunctionCallOutput { call_id: String, output: OutputPayload },
    CustomToolCall { name: String, input: String, call_id: String },
    CustomToolCallOutput { call_id: String, output: OutputPayload },
    Other,
}

impl<'de> Deserialize<'de> for InputItem {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let mut v = serde_json::Value::deserialize(d)?;
        let Some(obj) = v.as_object_mut() else {
            return Ok(InputItem::Other);
        };
        if !obj.contains_key("type") {
            if !obj.contains_key("role") {
                return Ok(InputItem::Other);
            }
            obj.insert("type".into(), serde_json::Value::String("message".into()));
        }
        serde_json::from_value::<tagged::InputItemTagged>(v)
            .map(Into::into)
            .map_err(serde::de::Error::custom)
    }
}

mod tagged {
    //! The derived internally tagged representation of [`super::InputItem`].
    use super::{MessageContentIn, OutputPayload};
    use serde::Deserialize;

    #[derive(Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub(super) enum InputItemTagged {
        Message {
            role: String,
            #[serde(default)]
            content: MessageContentIn,
        },
        FunctionCall {
            name: String,
            #[serde(default)]
            arguments: String,
            call_id: String,
            #[serde(default)]
            namespace: Option<String>,
        },
        FunctionCallOutput {
            call_id: String,
            #[serde(default)]
            output: OutputPayload,
        },
        CustomToolCall {
            name: String,
            #[serde(default)]
            input: String,
            call_id: String,
        },
        CustomToolCallOutput {
            call_id: String,
            #[serde(default)]
            output: OutputPayload,
        },
        #[serde(other)]
        Other,
    }

    impl From<InputItemTagged> for super::InputItem {
        fn from(t: InputItemTagged) -> Self {
            use super::InputItem as I;
            match t {
                InputItemTagged::Message { role, content } => I::Message { role, content },
                InputItemTagged::FunctionCall { name, arguments, call_id, namespace } => {
                    I::FunctionCall { name, arguments, call_id, namespace }
                }
                InputItemTagged::FunctionCallOutput { call_id, output } => {
                    I::FunctionCallOutput { call_id, output }
                }
                InputItemTagged::CustomToolCall { name, input, call_id } => {
                    I::CustomToolCall { name, input, call_id }
                }
                InputItemTagged::CustomToolCallOutput { call_id, output } => {
                    I::CustomToolCallOutput { call_id, output }
                }
                InputItemTagged::Other => I::Other,
            }
        }
    }
}

/// Message content: a string or a list of parts.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContentIn {
    Text(String),
    Parts(Vec<ContentPartIn>),
}

impl Default for MessageContentIn {
    fn default() -> Self {
        MessageContentIn::Text(String::new())
    }
}

/// A content part. Text-like parts carry text; images become `[image]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPartIn {
    InputText { #[serde(default)] text: String },
    OutputText { #[serde(default)] text: String },
    Text { #[serde(default)] text: String },
    Refusal { #[serde(default)] refusal: String },
    InputImage,
    #[serde(other)]
    Other,
}

impl ContentPartIn {
    fn text(&self) -> Option<&str> {
        match self {
            ContentPartIn::InputText { text }
            | ContentPartIn::OutputText { text }
            | ContentPartIn::Text { text } => Some(text),
            ContentPartIn::Refusal { refusal } => Some(refusal),
            ContentPartIn::InputImage => Some("[image]"),
            ContentPartIn::Other => None,
        }
    }
}

/// Parts are joined with "\n" (Codex sends separate blocks as separate parts).
fn parts_text(parts: &[ContentPartIn]) -> String {
    parts.iter().filter_map(|p| p.text()).collect::<Vec<_>>().join("\n")
}

impl MessageContentIn {
    pub fn text(&self) -> String {
        match self {
            MessageContentIn::Text(s) => s.clone(),
            MessageContentIn::Parts(p) => parts_text(p),
        }
    }
}

/// `function_call_output.output`: a string, a list of content parts, or (older
/// clients) an object such as `{content, success}`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OutputPayload {
    Text(String),
    Parts(Vec<ContentPartIn>),
    Other(serde_json::Value),
}

impl Default for OutputPayload {
    fn default() -> Self {
        OutputPayload::Text(String::new())
    }
}

impl OutputPayload {
    pub fn text(&self) -> String {
        match self {
            OutputPayload::Text(s) => s.clone(),
            OutputPayload::Parts(p) => parts_text(p),
            OutputPayload::Other(v) => match v.get("content").and_then(|c| c.as_str()) {
                Some(s) => s.to_string(),
                None if v.is_null() => String::new(),
                None => v.to_string(),
            },
        }
    }
}

/// A tool definition. Hosted tools (web_search, local_shell, tool_search,
/// image_generation, file_search, ...) land in `Hosted` and are dropped.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDef {
    Function {
        name: String,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        parameters: Option<serde_json::Value>,
        #[serde(default)]
        strict: Option<bool>,
    },
    Custom {
        name: String,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        format: Option<serde_json::Value>,
    },
    Namespace {
        name: String,
        #[serde(default)]
        description: Option<String>,
        #[serde(default, deserialize_with = "null_as_default")]
        tools: Vec<ToolDef>,
    },
    #[serde(other)]
    Hosted,
}

// ---------------------------------------------------------------------------
// Translation
// ---------------------------------------------------------------------------

/// The chat-side view of a Responses request.
#[derive(Debug, Clone)]
pub struct TranslatedRequest {
    pub messages: Vec<ChatMessage>,
    /// Chat function tools (None when there are none or `tool_choice` is "none").
    pub tools: Option<Vec<ToolDefinition>>,
    /// Names of tools that were `custom` in the request: their calls go back
    /// out as `custom_tool_call` items with `input` = `arguments.input`.
    pub custom_tools: HashSet<String>,
    /// Member name -> namespace name for flattened namespace tools.
    pub tool_namespaces: HashMap<String, String>,
    /// None = generate until the context ends (never the chat default of 256).
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// `text.format` in the chat `response_format` shape
    /// (`{"type":"json_schema","json_schema":{name,schema,strict,description}}`
    /// or `{"type":"json_object"}`); deserializes into `openai::ResponseFormat`.
    pub guided_format: Option<serde_json::Value>,
}

fn msg(role: &str, text: String) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: Some(MessageContent::Text(text)),
        tool_call_id: None,
        tool_calls: None,
        name: None,
        reasoning_content: None,
    }
}

fn is_system_role(role: &str) -> bool {
    matches!(role, "developer" | "system")
}

impl ResponsesRequest {
    /// Any `input_image` part in the input messages (23-13: image input is
    /// served on /v1/chat/completions; here an image would become the text
    /// `[image]`).
    pub fn has_images(&self) -> bool {
        match &self.input {
            ResponsesInput::Text(_) => false,
            ResponsesInput::Items(items) => items.iter().any(|i| {
                matches!(i, InputItem::Message { content: MessageContentIn::Parts(p), .. }
                    if p.iter().any(|c| matches!(c, ContentPartIn::InputImage)))
            }),
        }
    }
}

/// Translate a Responses request into chat messages, tools and sampling params.
/// The `Err` text is meant for a 400 response.
pub fn translate_request(req: &ResponsesRequest) -> Result<TranslatedRequest, String> {
    if req.previous_response_id.as_deref().is_some_and(|s| !s.is_empty()) {
        return Err(format!("{STATELESS_ERROR} (previous_response_id is not supported)"));
    }
    if req.conversation.as_ref().is_some_and(|v| !v.is_null()) {
        return Err(format!("{STATELESS_ERROR} (conversation is not supported)"));
    }
    if req.background == Some(true) {
        return Err(format!("{STATELESS_ERROR} (background mode is not supported)"));
    }

    let messages = translate_input(req);
    let (tools, custom_tools, tool_namespaces) = translate_tools(&req.tools, &req.tool_choice);

    let max_tokens = match req.max_output_tokens {
        Some(n) if n > 0 => Some(u32::try_from(n).unwrap_or(u32::MAX)),
        _ => None,
    };

    Ok(TranslatedRequest {
        messages,
        tools,
        custom_tools,
        tool_namespaces,
        max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        guided_format: req.text.as_ref().and_then(|t| translate_text_format(t.format.as_ref())),
    })
}

fn translate_input(req: &ResponsesRequest) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::new();

    // Leading system block: instructions, then leading developer/system messages, merged.
    let mut system_parts: Vec<String> = Vec::new();
    if let Some(ins) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        system_parts.push(ins.to_string());
    }

    let items: &[InputItem] = match &req.input {
        ResponsesInput::Text(s) => {
            if !system_parts.is_empty() {
                out.push(msg("system", system_parts.join("\n\n")));
            }
            out.push(msg("user", s.clone()));
            return out;
        }
        ResponsesInput::Items(items) => items,
    };

    let mut idx = 0;
    while idx < items.len() {
        match &items[idx] {
            InputItem::Message { role, content } if is_system_role(role) => {
                let t = content.text();
                if !t.is_empty() {
                    system_parts.push(t);
                }
                idx += 1;
            }
            InputItem::Other => idx += 1, // dropped items don't end the leading block
            _ => break,
        }
    }
    if !system_parts.is_empty() {
        out.push(msg("system", system_parts.join("\n\n")));
    }

    // call_id -> tool name, for the tool message `name`.
    let mut call_names: HashMap<String, String> = HashMap::new();

    for item in &items[idx..] {
        match item {
            InputItem::Message { role, content } => {
                let role = if is_system_role(role) { "system" } else { role.as_str() };
                out.push(msg(role, content.text()));
            }
            InputItem::FunctionCall { name, arguments, call_id, .. } => {
                call_names.insert(call_id.clone(), name.clone());
                let args = if arguments.trim().is_empty() { "{}".to_string() } else { arguments.clone() };
                push_tool_call(&mut out, call_id, name, args);
            }
            InputItem::CustomToolCall { name, input, call_id } => {
                call_names.insert(call_id.clone(), name.clone());
                let args = serde_json::json!({ "input": input }).to_string();
                push_tool_call(&mut out, call_id, name, args);
            }
            InputItem::FunctionCallOutput { call_id, output }
            | InputItem::CustomToolCallOutput { call_id, output } => {
                out.push(ChatMessage {
                    role: "tool".to_string(),
                    content: Some(MessageContent::Text(output.text())),
                    tool_call_id: Some(call_id.clone()),
                    tool_calls: None,
                    name: call_names.get(call_id).cloned(),
                    reasoning_content: None,
                });
            }
            InputItem::Other => {}
        }
    }
    out
}

/// Append a tool call to the trailing assistant message (consecutive calls, or
/// an assistant text message directly followed by calls) or start a new one.
fn push_tool_call(out: &mut Vec<ChatMessage>, call_id: &str, name: &str, arguments: String) {
    let call = ToolCallMessage {
        id: call_id.to_string(),
        type_field: "function".to_string(),
        function: FunctionCallMessage { name: name.to_string(), arguments },
    };
    if let Some(last) = out.last_mut() {
        if last.role == "assistant" {
            last.tool_calls.get_or_insert_with(Vec::new).push(call);
            return;
        }
    }
    out.push(ChatMessage {
        role: "assistant".to_string(),
        content: None,
        tool_call_id: None,
        tool_calls: Some(vec![call]),
        name: None,
        reasoning_content: None,
    });
}

fn custom_tool_parameters() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": { "input": { "type": "string" } },
        "required": ["input"],
    })
}

type ToolsOut = (Option<Vec<ToolDefinition>>, HashSet<String>, HashMap<String, String>);

fn translate_tools(defs: &[ToolDef], tool_choice: &Option<serde_json::Value>) -> ToolsOut {
    let mut tools = Vec::new();
    let mut custom = HashSet::new();
    let mut namespaces = HashMap::new();
    let mut seen = HashSet::new();
    flatten_tools(defs, None, &mut tools, &mut custom, &mut namespaces, &mut seen);

    let none = tool_choice.as_ref().and_then(|v| v.as_str()) == Some("none");
    if none || tools.is_empty() {
        return (None, custom, namespaces);
    }
    (Some(tools), custom, namespaces)
}

fn flatten_tools(
    defs: &[ToolDef],
    ns: Option<&str>,
    tools: &mut Vec<ToolDefinition>,
    custom: &mut HashSet<String>,
    namespaces: &mut HashMap<String, String>,
    seen: &mut HashSet<String>,
) {
    for def in defs {
        let (name, description, parameters, is_custom) = match def {
            ToolDef::Function { name, description, parameters, .. } => {
                (name, description.clone(), parameters.clone(), false)
            }
            ToolDef::Custom { name, description, .. } => {
                (name, description.clone(), Some(custom_tool_parameters()), true)
            }
            ToolDef::Namespace { name, tools: members, .. } => {
                flatten_tools(members, Some(name), tools, custom, namespaces, seen);
                continue;
            }
            ToolDef::Hosted => continue,
        };
        // First definition of a name wins (deterministic).
        if !seen.insert(name.clone()) {
            continue;
        }
        if is_custom {
            custom.insert(name.clone());
        }
        if let Some(ns) = ns {
            namespaces.insert(name.clone(), ns.to_string());
        }
        tools.push(ToolDefinition {
            type_field: "function".to_string(),
            function: FunctionDefinition { name: name.clone(), description, parameters },
        });
    }
}

/// Map Responses `tool_choice` ("auto" | "none" | "required" |
/// `{type:"function", name}` | `{type:"custom", name}`) to the chat `ToolChoice`.
pub fn chat_tool_choice(v: &Option<serde_json::Value>) -> Option<ToolChoice> {
    match v.as_ref()? {
        serde_json::Value::String(s) => Some(ToolChoice::String(s.clone())),
        serde_json::Value::Object(o) => {
            let name = o
                .get("name")
                .or_else(|| o.get("function").and_then(|f| f.get("name")))
                .and_then(|n| n.as_str())?;
            Some(ToolChoice::Specific(ToolChoiceSpecific {
                type_field: "function".to_string(),
                function: ToolChoiceFunction { name: name.to_string() },
            }))
        }
        _ => None,
    }
}

/// `text.format` -> chat `response_format` JSON (None for "text" or unknown).
fn translate_text_format(format: Option<&serde_json::Value>) -> Option<serde_json::Value> {
    let f = format?;
    match f.get("type").and_then(|t| t.as_str())? {
        "json_schema" => {
            let mut spec = serde_json::Map::new();
            spec.insert(
                "name".into(),
                f.get("name").cloned().unwrap_or_else(|| serde_json::Value::String("response".into())),
            );
            for key in ["schema", "strict", "description"] {
                if let Some(v) = f.get(key) {
                    spec.insert(key.into(), v.clone());
                }
            }
            Some(serde_json::json!({ "type": "json_schema", "json_schema": spec }))
        }
        "json_object" => Some(serde_json::json!({ "type": "json_object" })),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn req(v: serde_json::Value) -> ResponsesRequest {
        serde_json::from_value(v).expect("request parses")
    }

    fn tr(v: serde_json::Value) -> TranslatedRequest {
        translate_request(&req(v)).expect("translates")
    }

    fn roles(t: &TranslatedRequest) -> Vec<&str> {
        t.messages.iter().map(|m| m.role.as_str()).collect()
    }

    #[test]
    fn string_input() {
        let t = tr(json!({"input": "hi"}));
        assert_eq!(roles(&t), ["user"]);
        assert_eq!(t.messages[0].content_str(), "hi");

        let t = tr(json!({"instructions": "be brief", "input": "hi"}));
        assert_eq!(roles(&t), ["system", "user"]);
        assert_eq!(t.messages[0].content_str(), "be brief");
    }

    #[test]
    fn developer_and_system() {
        let t = tr(json!({
            "instructions": "I",
            "input": [
                {"type": "message", "role": "developer", "content": "D1"},
                {"type": "reasoning", "summary": []},
                {"role": "system", "content": [{"type": "input_text", "text": "S2"}]},
                {"type": "message", "role": "user", "content": "U"},
                {"type": "message", "role": "developer", "content": "D3"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "A"}]}
            ]
        }));
        assert_eq!(roles(&t), ["system", "user", "system", "assistant"]);
        assert_eq!(t.messages[0].content_str(), "I\n\nD1\n\nS2");
        assert_eq!(t.messages[2].content_str(), "D3");
        assert_eq!(t.messages[3].content_str(), "A");
    }

    #[test]
    fn role_without_type_is_message() {
        let t = tr(json!({"input": [{"role": "user", "content": "x"}]}));
        assert_eq!(roles(&t), ["user"]);
    }

    #[test]
    fn content_parts() {
        let t = tr(json!({"input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "a"},
            {"type": "input_image", "image_url": "data:image/png;base64,xx", "detail": "auto"},
            {"type": "output_text", "text": "b"},
            {"type": "text", "text": "c"},
            {"type": "input_audio", "data": "zz"}
        ]}]}));
        assert_eq!(t.messages[0].content_str(), "a\n[image]\nb\nc");
    }

    #[test]
    fn function_call_pair() {
        let t = tr(json!({"input": [
            {"type": "message", "role": "user", "content": "go"},
            {"type": "function_call", "name": "f", "arguments": "{\"a\":1}", "call_id": "c1", "id": "fc_1", "status": "completed"},
            {"type": "function_call", "name": "g", "arguments": "{}", "call_id": "c2"},
            {"type": "function_call_output", "call_id": "c1", "output": "one"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "two"}]}
        ]}));
        assert_eq!(roles(&t), ["user", "assistant", "tool", "tool"]);
        let calls = t.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].type_field, "function");
        assert_eq!(calls[0].function.name, "f");
        assert_eq!(calls[0].function.arguments, "{\"a\":1}");
        assert_eq!(calls[1].id, "c2");
        assert_eq!(t.messages[2].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(t.messages[2].content_str(), "one");
        assert_eq!(t.messages[2].name.as_deref(), Some("f"));
        assert_eq!(t.messages[3].tool_call_id.as_deref(), Some("c2"));
        assert_eq!(t.messages[3].content_str(), "two");
    }

    #[test]
    fn assistant_text_then_call_is_one_message() {
        let t = tr(json!({"input": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "let me look"}]},
            {"type": "reasoning", "summary": [], "encrypted_content": "x"},
            {"type": "function_call", "name": "f", "arguments": "", "call_id": "c1"}
        ]}));
        assert_eq!(roles(&t), ["assistant"]);
        assert_eq!(t.messages[0].content_str(), "let me look");
        assert_eq!(t.messages[0].tool_calls.as_ref().unwrap()[0].function.arguments, "{}");
    }

    #[test]
    fn function_call_output_object_payload() {
        let t = tr(json!({"input": [
            {"type": "function_call_output", "call_id": "c1", "output": {"content": "legacy", "success": true}}
        ]}));
        assert_eq!(t.messages[0].content_str(), "legacy");
    }

    #[test]
    fn custom_tools() {
        let t = tr(json!({
            "tools": [{"type": "custom", "name": "apply_patch", "description": "patch",
                       "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}}],
            "input": [
                {"type": "custom_tool_call", "name": "apply_patch", "input": "*** Begin Patch", "call_id": "c9"},
                {"type": "custom_tool_call_output", "call_id": "c9", "output": "ok"}
            ]
        }));
        let tools = t.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].type_field, "function");
        assert_eq!(tools[0].function.name, "apply_patch");
        assert_eq!(
            tools[0].function.parameters.as_ref().unwrap(),
            &json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"]})
        );
        assert!(t.custom_tools.contains("apply_patch"));
        let call = &t.messages[0].tool_calls.as_ref().unwrap()[0];
        let args: serde_json::Value = serde_json::from_str(&call.function.arguments).unwrap();
        assert_eq!(args, json!({"input": "*** Begin Patch"}));
        assert_eq!(t.messages[1].role, "tool");
        assert_eq!(t.messages[1].tool_call_id.as_deref(), Some("c9"));
    }

    #[test]
    fn namespace_flatten() {
        let t = tr(json!({
            "tools": [
                {"type": "function", "name": "exec_command", "parameters": {"type": "object"}, "strict": false},
                {"type": "namespace", "name": "goals", "description": "d", "tools": [
                    {"type": "function", "name": "get_goal", "parameters": {"type": "object"}},
                    {"type": "function", "name": "exec_command", "parameters": {}}
                ]},
                {"type": "web_search", "external_web_access": false},
                {"type": "local_shell"},
                {"type": "tool_search"},
                {"type": "image_generation", "output_format": "png"},
                {"type": "file_search", "vector_store_ids": ["v"]}
            ],
            "input": "x"
        }));
        let names: Vec<_> = t.tools.as_ref().unwrap().iter().map(|t| t.function.name.as_str()).collect();
        assert_eq!(names, ["exec_command", "get_goal"]);
        assert_eq!(t.tool_namespaces.get("get_goal").map(String::as_str), Some("goals"));
        assert!(!t.tool_namespaces.contains_key("exec_command"));

        let t = tr(json!({"tools": [{"type": "function", "name": "f"}], "tool_choice": "none", "input": "x"}));
        assert!(t.tools.is_none());
        let t = tr(json!({"tools": [{"type": "web_search"}], "input": "x"}));
        assert!(t.tools.is_none());
    }

    #[test]
    fn tool_choice_mapping() {
        assert!(matches!(chat_tool_choice(&Some(json!("required"))), Some(ToolChoice::String(s)) if s == "required"));
        match chat_tool_choice(&Some(json!({"type": "function", "name": "f"}))) {
            Some(ToolChoice::Specific(s)) => assert_eq!(s.function.name, "f"),
            other => panic!("{other:?}"),
        }
        assert!(chat_tool_choice(&None).is_none());
    }

    #[test]
    fn dropped_items() {
        let body = json!({"input": [
            {"type": "message", "role": "developer", "content": "D"},
            {"type": "message", "role": "user", "content": "U"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "r"}], "encrypted_content": "e"},
            {"type": "compaction", "encrypted_content": "e"},
            {"type": "web_search_call", "status": "completed", "action": {"type": "search"}},
            {"type": "local_shell_call", "call_id": "x", "action": {"type": "exec", "command": ["ls"]}},
            {"type": "agent_message", "text": "?"},
            {"type": "brand_new_item_type", "whatever": 1},
            {"no_type_no_role": true},
            {"type": "message", "role": "assistant", "content": "A"}
        ]});
        let a = tr(body.clone());
        let b = tr(body);
        assert_eq!(roles(&a), ["system", "user", "assistant"]);
        assert_eq!(
            serde_json::to_string(&a.messages).unwrap(),
            serde_json::to_string(&b.messages).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&a.tools).unwrap(),
            serde_json::to_string(&b.tools).unwrap()
        );
    }

    #[test]
    fn stateless_refusals() {
        for body in [
            json!({"input": "x", "previous_response_id": "resp_1"}),
            json!({"input": "x", "conversation": "conv_1"}),
            json!({"input": "x", "conversation": {"id": "conv_1"}}),
            json!({"input": "x", "background": true}),
        ] {
            let err = translate_request(&req(body)).unwrap_err();
            assert!(err.contains(STATELESS_ERROR), "{err}");
        }
        assert!(translate_request(&req(json!({"input": "x", "background": false}))).is_ok());
        assert!(translate_request(&req(json!({"input": "x", "conversation": null}))).is_ok());
    }

    #[test]
    fn max_tokens_rules() {
        for v in [json!(null), json!(0), json!(-1)] {
            let t = tr(json!({"input": "x", "max_output_tokens": v}));
            assert_eq!(t.max_tokens, None);
        }
        assert_eq!(tr(json!({"input": "x"})).max_tokens, None);
        let t = tr(json!({"input": "x", "max_output_tokens": 100, "temperature": 0.5, "top_p": 0.9,
                          "store": false, "prompt_cache_key": "k", "reasoning": {"effort": "low"},
                          "include": ["reasoning.encrypted_content"], "client_metadata": {"a": "b"},
                          "service_tier": "auto", "text": {"verbosity": "low"}}));
        assert_eq!(t.max_tokens, Some(100));
        assert_eq!(t.temperature, Some(0.5));
        assert_eq!(t.top_p, Some(0.9));
        assert!(t.guided_format.is_none());
    }

    #[test]
    fn text_format() {
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]});
        let t = tr(json!({"input": "x", "text": {"format": {
            "type": "json_schema", "name": "out", "schema": schema, "strict": true}}}));
        let g = t.guided_format.clone().unwrap();
        let rf: crate::types::openai::ResponseFormat = serde_json::from_value(g).unwrap();
        assert_eq!(rf.type_field, "json_schema");
        let spec = rf.json_schema.unwrap();
        assert_eq!(spec.name, "out");
        assert_eq!(spec.schema.unwrap(), schema);
        assert_eq!(spec.strict, Some(true));

        let t = tr(json!({"input": "x", "text": {"format": {"type": "json_object"}}}));
        assert_eq!(t.guided_format, Some(json!({"type": "json_object"})));
        let t = tr(json!({"input": "x", "text": {"format": {"type": "text"}}}));
        assert!(t.guided_format.is_none());
    }

    #[test]
    fn null_tools_and_unknown_fields() {
        let t = tr(json!({"input": "x", "tools": null, "some_future_field": {"x": 1}}));
        assert!(t.tools.is_none());
    }

    const FIXTURE_FIRST: &str = include_str!("../../tests/fixtures/codex_responses_request.redacted.json");
    const FIXTURE_TOOL: &str =
        include_str!("../../tests/fixtures/codex_responses_request_tool_output.redacted.json");

    #[test]
    fn fixtures_parse() {
        let first: ResponsesRequest = serde_json::from_str(FIXTURE_FIRST).unwrap();
        let t = translate_request(&first).unwrap();
        assert_eq!(t.messages[0].role, "system");
        assert!(t.messages.iter().any(|m| m.role == "user"));
        let tools = t.tools.as_ref().expect("codex sends function tools");
        assert!(tools.iter().any(|t| t.function.name == "exec_command"));
        assert_eq!(t.max_tokens, None);

        let second: ResponsesRequest = serde_json::from_str(FIXTURE_TOOL).unwrap();
        let t = translate_request(&second).unwrap();
        let tool_idx = t.messages.iter().position(|m| m.role == "tool").expect("tool message");
        let prev = &t.messages[tool_idx - 1];
        assert_eq!(prev.role, "assistant");
        let call_id = &prev.tool_calls.as_ref().expect("assistant tool_calls")[0].id;
        assert_eq!(t.messages[tool_idx].tool_call_id.as_ref(), Some(call_id));
        assert_eq!(t.messages[tool_idx].name.as_deref(), Some("exec_command"));
    }
}
