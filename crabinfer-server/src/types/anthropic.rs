use super::common::ChatMessage;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    /// System prompt: a plain string or an array of text blocks.
    #[serde(default)]
    pub system: Option<SystemPrompt>,
    /// Per-request cache salt for tenant isolation. CrabInfer extension.
    #[serde(default)]
    pub cache_salt: Option<String>,
    // Accepted but unused Anthropic fields (so real clients do not 422).
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    #[serde(default)]
    pub thinking: Option<serde_json::Value>,
    #[serde(default)]
    pub top_k: Option<serde_json::Value>,
}

/// `system` field: plain string or array of text blocks.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<SystemBlock>),
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct SystemBlock {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub cache_control: Option<serde_json::Value>,
}

/// An Anthropic message: role plus string or block-array content.
#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicBlock>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
#[allow(dead_code)]
pub enum AnthropicBlock {
    #[serde(rename = "text")]
    Text {
        #[serde(default)]
        text: String,
    },
    #[serde(rename = "image")]
    Image {
        #[serde(default)]
        source: serde_json::Value,
    },
    #[serde(rename = "tool_use")]
    ToolUse {
        #[serde(default)]
        id: String,
        #[serde(default)]
        name: String,
        #[serde(default)]
        input: serde_json::Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        #[serde(default)]
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicContent>,
        #[serde(default)]
        is_error: Option<bool>,
    },
    #[serde(rename = "thinking")]
    Thinking {
        #[serde(default)]
        thinking: String,
        #[serde(default)]
        signature: Option<String>,
    },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking {},
    /// Any other block type (e.g. `tool_addition`); ignored when flattening.
    #[serde(other)]
    Unknown,
}

impl MessagesRequest {
    /// Any `image` block in the messages (23-13: image input is served on
    /// /v1/chat/completions; here an image would become the text `[image]`).
    pub fn has_images(&self) -> bool {
        self.messages.iter().any(|m| {
            matches!(&m.content, AnthropicContent::Blocks(b) if b.iter().any(|x| matches!(x, AnthropicBlock::Image { .. })))
        })
    }
}

impl AnthropicContent {
    /// Deterministically flatten to plain text. Blocks are joined by "\n".
    ///
    /// - text -> text
    /// - image -> "[image]"
    /// - tool_use -> "[tool_use name=<name>] <compact input json>"
    /// - tool_result -> "[tool_result] <flattened content>"
    /// - thinking / redacted_thinking / unknown -> dropped
    pub fn flatten(&self) -> String {
        match self {
            AnthropicContent::Text(s) => s.clone(),
            AnthropicContent::Blocks(blocks) => {
                let mut parts: Vec<String> = Vec::new();
                for b in blocks {
                    match b {
                        AnthropicBlock::Text { text } => parts.push(text.clone()),
                        AnthropicBlock::Image { .. } => parts.push("[image]".to_string()),
                        AnthropicBlock::ToolUse { name, input, .. } => {
                            let json = serde_json::to_string(input).unwrap_or_default();
                            parts.push(format!("[tool_use name={name}] {json}"));
                        }
                        AnthropicBlock::ToolResult { content, .. } => {
                            let inner = content.as_ref().map(|c| c.flatten()).unwrap_or_default();
                            parts.push(format!("[tool_result] {inner}"));
                        }
                        AnthropicBlock::Thinking { .. }
                        | AnthropicBlock::RedactedThinking {}
                        | AnthropicBlock::Unknown => {}
                    }
                }
                parts.join("\n")
            }
        }
    }
}

impl AnthropicMessage {
    pub fn to_chat_message(&self) -> ChatMessage {
        ChatMessage {
            role: self.role.clone(),
            content: Some(self.content.flatten().into()),
            tool_call_id: None,
            tool_calls: None,
            name: None,
            reasoning_content: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anthropic_cache_salt_deserialization() {
        let json = r#"{"model":"claude","messages":[],"max_tokens":100,"cache_salt":"tenant-bar"}"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.cache_salt.as_deref(), Some("tenant-bar"));
    }

    #[test]
    fn test_anthropic_cache_salt_default_none() {
        let json = r#"{"model":"claude","messages":[],"max_tokens":100}"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert!(req.cache_salt.is_none());
    }

    #[test]
    fn test_system_string_and_blocks() {
        let r: MessagesRequest = serde_json::from_str(
            r#"{"model":"m","messages":[],"max_tokens":1,"system":"hello"}"#).unwrap();
        assert!(matches!(r.system, Some(SystemPrompt::Text(ref s)) if s == "hello"));
        let r: MessagesRequest = serde_json::from_str(
            r#"{"model":"m","messages":[],"max_tokens":1,"system":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}]}"#).unwrap();
        match r.system {
            Some(SystemPrompt::Blocks(b)) => {
                assert_eq!(b.len(), 1);
                assert!(b[0].cache_control.is_some());
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn test_redacted_fixture_parses() {
        let raw = include_str!("../../tests/fixtures/claude_code_request.redacted.json");
        let r: MessagesRequest = serde_json::from_str(raw).unwrap();
        assert!(matches!(r.system, Some(SystemPrompt::Blocks(_))));
        assert_eq!(r.messages.len(), 1);
    }

    #[test]
    fn test_all_block_types_flatten_deterministically() {
        let json = r#"{"model":"m","max_tokens":1,"messages":[
            {"role":"user","content":"plain"},
            {"role":"user","content":[{"type":"text","text":"t1"},{"type":"image","source":{"type":"base64"}}]},
            {"role":"assistant","content":[{"type":"thinking","thinking":"x","signature":"s"},
                {"type":"tool_use","id":"1","name":"ls","input":{"b":1,"a":2}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"1","content":"out"},
                {"type":"tool_result","tool_use_id":"2","content":[{"type":"text","text":"blk"}]}]},
            {"role":"system","content":[{"type":"tool_addition","tool":{}},{"type":"weird"}]}
        ]}"#;
        let r: MessagesRequest = serde_json::from_str(json).unwrap();
        let t: Vec<String> = r.messages.iter().map(|m| m.content.flatten()).collect();
        assert_eq!(t[0], "plain");
        assert_eq!(t[1], "t1\n[image]");
        assert!(t[2].starts_with("[tool_use name=ls] {"));
        assert!(!t[2].contains('x') || t[2].contains("tool_use"));
        assert_eq!(t[3], "[tool_result] out\n[tool_result] blk");
        assert_eq!(t[4], "");
        let again: Vec<String> = r.messages.iter().map(|m| m.content.flatten()).collect();
        assert_eq!(t, again);
    }
}

// ---------------------------------------------------------------------------
// Non-streaming response
// ---------------------------------------------------------------------------

#[derive(Serialize)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub type_field: String,
    pub role: String,
    pub content: Vec<ContentBlock>,
    pub model: String,
    pub stop_reason: String,
    pub usage: AnthropicUsage,
}

#[derive(Serialize)]
pub struct ContentBlock {
    #[serde(rename = "type")]
    pub type_field: String,
    pub text: String,
}

#[derive(Serialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

// ---------------------------------------------------------------------------
// Streaming events
// ---------------------------------------------------------------------------

#[derive(Serialize)]
pub struct MessageStartEvent {
    #[serde(rename = "type")]
    pub type_field: String,
    pub message: MessageStartBody,
}

#[derive(Serialize)]
pub struct MessageStartBody {
    pub id: String,
    #[serde(rename = "type")]
    pub type_field: String,
    pub role: String,
    pub content: Vec<()>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Serialize)]
pub struct ContentBlockStartEvent {
    #[serde(rename = "type")]
    pub type_field: String,
    pub index: u32,
    pub content_block: ContentBlock,
}

#[derive(Serialize)]
pub struct ContentBlockDeltaEvent {
    #[serde(rename = "type")]
    pub type_field: String,
    pub index: u32,
    pub delta: TextDelta,
}

#[derive(Serialize)]
pub struct TextDelta {
    #[serde(rename = "type")]
    pub type_field: String,
    pub text: String,
}

#[derive(Serialize)]
pub struct ContentBlockStopEvent {
    #[serde(rename = "type")]
    pub type_field: String,
    pub index: u32,
}

#[derive(Serialize)]
pub struct MessageDeltaEvent {
    #[serde(rename = "type")]
    pub type_field: String,
    pub delta: MessageDelta,
    pub usage: AnthropicUsage,
}

#[derive(Serialize)]
pub struct MessageDelta {
    pub stop_reason: String,
}

#[derive(Serialize)]
pub struct MessageStopEvent {
    #[serde(rename = "type")]
    pub type_field: String,
}
