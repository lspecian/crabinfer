//! Chat template conversion: messages[] -> raw prompt per model architecture.
//!
//! Used by LocalProvider to convert ChatMessage sequences into architecture-specific
//! prompt strings that the inference engine expects.

use crate::provider::ChatMessage;

/// Convert a list of chat messages into a raw prompt string
/// using the appropriate template for the model architecture.
pub fn apply_chat_template(architecture: &str, messages: &[ChatMessage]) -> String {
    match architecture.to_lowercase().as_str() {
        "qwen2" | "qwen3" | "chatml" => chatml_template(messages),
        "phi3" => phi3_template(messages),
        "llama" | "llama3" => llama3_template(messages),
        "gemma3" | "gemma2" | "gemma" => gemma_template(messages),
        "qwen4" => apply_qwen4_template(messages, ReasoningEffort::default()),
        _ => fallback_template(messages),
    }
}

// ---------------------------------------------------------------------------
// Qwen4 (GGUF `qwen4exp`): reasoning-effort system turn and `<think>` prompt
// ---------------------------------------------------------------------------

/// Qwen4 reasoning effort: the values the official template accepts
/// (`xhigh`, `high`, `low`, `off`). The default is `high`, as in the template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    XHigh,
    #[default]
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    /// Values accepted by [`ReasoningEffort::parse`] (`none` is an alias of `off`).
    pub const ACCEPTED: &'static str = "xhigh, high, low, off (none = off, medium = high)";

    /// Case-insensitive; `none` maps to `off` (the OpenAI spelling). `medium`
    /// (the OpenAI SDKs' common default, which the Qwen4 template rejects)
    /// maps to `high`, the template's default, with a debug log. Anything
    /// else is `None`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "xhigh" => Some(Self::XHigh),
            "high" => Some(Self::High),
            "medium" => {
                tracing::debug!("reasoning effort \"medium\" is not a Qwen4 template value; using \"high\"");
                Some(Self::High)
            }
            "low" => Some(Self::Low),
            "off" | "none" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    /// Whether the generation prompt leaves `<think>` open (everything but `off`).
    pub fn thinks(self) -> bool {
        self != Self::Off
    }
}

/// What the Qwen4 template renders for one image content part. The processor
/// expands `<|image_pad|>` to the image's token count later (23-13).
pub const QWEN4_IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// One content part of a [`Qwen4Turn`], in message order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4Part {
    Text(String),
    Image,
}

/// A message as the Qwen4 template sees it: role, ordered content parts and
/// (assistant only) the reasoning of an earlier turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Turn {
    pub role: String,
    pub parts: Vec<Qwen4Part>,
    pub reasoning: Option<String>,
}

impl Qwen4Turn {
    pub fn text(role: &str, text: &str) -> Self {
        Self { role: role.to_string(), parts: vec![Qwen4Part::Text(text.to_string())], reasoning: None }
    }
}

/// A rendered piece of a Qwen4 prompt. `Template` text is the template's own
/// (its control tokens are real); `Body` is message text, which the reference
/// encoder never turns into control tokens; `Image` is [`QWEN4_IMAGE_MARKER`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4Piece {
    Template(String),
    Body(String),
    Image,
}

impl Qwen4Piece {
    pub fn as_str(&self) -> &str {
        match self {
            Qwen4Piece::Template(s) | Qwen4Piece::Body(s) => s,
            Qwen4Piece::Image => QWEN4_IMAGE_MARKER,
        }
    }
}

/// The flat prompt string of rendered pieces.
pub fn qwen4_pieces_to_string(pieces: &[Qwen4Piece]) -> String {
    pieces.iter().map(Qwen4Piece::as_str).collect()
}

/// Content parts as pieces; consecutive text parts are merged so a trim sees
/// the same string as the template's `render_content(...) | trim`.
fn qwen4_content_pieces(parts: &[Qwen4Part], trim: bool) -> Vec<Qwen4Piece> {
    let mut out: Vec<Qwen4Piece> = Vec::new();
    for p in parts {
        match (p, out.last_mut()) {
            (Qwen4Part::Text(t), Some(Qwen4Piece::Body(prev))) => prev.push_str(t),
            (Qwen4Part::Text(t), _) => out.push(Qwen4Piece::Body(t.clone())),
            (Qwen4Part::Image, _) => out.push(Qwen4Piece::Image),
        }
    }
    if trim {
        if let Some(Qwen4Piece::Body(s)) = out.first_mut() {
            *s = s.trim_start().to_string();
        }
        if let Some(Qwen4Piece::Body(s)) = out.last_mut() {
            *s = s.trim_end().to_string();
        }
    }
    out.retain(|p| !matches!(p, Qwen4Piece::Body(s) if s.is_empty()));
    out
}

/// Render the official Qwen4 chat template (golden/qwen4/chat_template.jinja)
/// with `add_generation_prompt=true` and `preserve_thinking=true` (its default):
///
/// - first a system turn `Reasoning effort is set to {effort}.`; user system
///   (and `developer`) messages follow as their own system turns, in order;
/// - user / system / tool turns in ChatML (`tool` adds a `\n` before `<|im_end|>`);
/// - assistant turns `<think>{reasoning}</think>{content}<|im_end|>` with
///   reasoning and content trimmed; a turn without reasoning renders
///   `<think></think>{content}` (in every effort, `off` included);
/// - generation prompt `<|im_start|>assistant\n<think>` (no trailing newline),
///   plus `</think>` when the effort is `off`.
///
/// Not rendered: the template's native tool section and tool-call format (the
/// server injects its own tool prompt as a system message), and its re-ordering
/// of tool-result runs.
pub fn render_qwen4(turns: &[Qwen4Turn], effort: ReasoningEffort) -> Vec<Qwen4Piece> {
    use Qwen4Piece::{Body, Template};
    let mut out = vec![Template(format!(
        "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n",
        effort.as_str()
    ))];
    for turn in turns {
        let role = if turn.role == "developer" { "system" } else { turn.role.as_str() };
        match role {
            "assistant" => {
                out.push(Template("<|im_start|>assistant\n<think>".to_string()));
                let reasoning = turn.reasoning.as_deref().unwrap_or("").trim();
                if !reasoning.is_empty() {
                    out.push(Body(reasoning.to_string()));
                }
                out.push(Template("</think>".to_string()));
                out.extend(qwen4_content_pieces(&turn.parts, true));
                out.push(Template("<|im_end|>\n".to_string()));
            }
            "tool" => {
                out.push(Template("<|im_start|>tool\n".to_string()));
                out.extend(qwen4_content_pieces(&turn.parts, false));
                out.push(Template("\n<|im_end|>\n".to_string()));
            }
            other => {
                // system, user (and any other role, which the template rejects;
                // rendering it ChatML-style keeps the server error-free).
                out.push(Template(format!("<|im_start|>{other}\n")));
                out.extend(qwen4_content_pieces(&turn.parts, false));
                out.push(Template("<|im_end|>\n".to_string()));
            }
        }
    }
    out.push(Template(
        if effort.thinks() { "<|im_start|>assistant\n<think>" } else { "<|im_start|>assistant\n<think></think>" }
            .to_string(),
    ));
    out
}

/// A plain [`ChatMessage`] as a [`Qwen4Turn`]. An assistant content that starts
/// with `<think>` carries its reasoning pre-rendered (`<think>{reasoning}</think>{content}`,
/// which is how crabinfer-server passes reasoning history without a field on
/// `ChatMessage`); image parts are already [`QWEN4_IMAGE_MARKER`] text.
pub fn qwen4_turn_from_message(msg: &ChatMessage) -> Qwen4Turn {
    if msg.role == "assistant" {
        if let Some(rest) = msg.content.strip_prefix("<think>") {
            let (reasoning, content) = match rest.find("</think>") {
                Some(i) => (&rest[..i], &rest[i + "</think>".len()..]),
                None => (rest, ""),
            };
            return Qwen4Turn {
                role: msg.role.clone(),
                parts: vec![Qwen4Part::Text(content.to_string())],
                reasoning: Some(reasoning.to_string()),
            };
        }
    }
    Qwen4Turn::text(&msg.role, &msg.content)
}

/// Qwen4 prompt for plain chat messages (see [`render_qwen4`]).
pub fn apply_qwen4_template(messages: &[ChatMessage], effort: ReasoningEffort) -> String {
    let turns: Vec<Qwen4Turn> = messages.iter().map(qwen4_turn_from_message).collect();
    qwen4_pieces_to_string(&render_qwen4(&turns, effort))
}

/// ChatML format (Qwen2, Qwen3, SmolLM2 and other `<|im_start|>` models)
/// <|im_start|>role\ncontent<|im_end|>\n
fn chatml_template(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role, msg.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

/// Phi-3 format
/// <|system|>\ncontent<|end|>\n<|user|>\ncontent<|end|>\n<|assistant|>\n
fn phi3_template(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let tag = match msg.role.as_str() {
            "system" => "system",
            "user" => "user",
            "assistant" => "assistant",
            other => other,
        };
        prompt.push_str(&format!("<|{}|>\n{}<|end|>\n", tag, msg.content));
    }
    prompt.push_str("<|assistant|>\n");
    prompt
}

/// Llama 3 format
/// <|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>
fn llama3_template(messages: &[ChatMessage]) -> String {
    let mut prompt = String::from("<|begin_of_text|>");
    for msg in messages {
        prompt.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.role, msg.content
        ));
    }
    prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    prompt
}

/// Gemma format
/// <start_of_turn>role\ncontent<end_of_turn>\n
fn gemma_template(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role.as_str() {
            "system" => "user", // Gemma has no system role; prepend to user
            "assistant" => "model",
            other => other,
        };
        prompt.push_str(&format!(
            "<start_of_turn>{}\n{}<end_of_turn>\n",
            role, msg.content
        ));
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

/// Fallback: simple "role: content" format
fn fallback_template(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!("{}: {}\n\n", msg.role, msg.content));
    }
    prompt.push_str("assistant: ");
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hello".to_string(),
            },
        ]
    }

    #[test]
    fn test_chatml() {
        let result = apply_chat_template("qwen2", &sample_messages());
        assert!(result.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(result.contains("<|im_start|>user\nHello<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_chatml_and_llama3_aliases() {
        assert_eq!(apply_chat_template("chatml", &sample_messages()), apply_chat_template("qwen2", &sample_messages()));
        assert_eq!(apply_chat_template("llama3", &sample_messages()), apply_chat_template("llama", &sample_messages()));
    }

    #[test]
    fn test_phi3() {
        let result = apply_chat_template("phi3", &sample_messages());
        assert!(result.contains("<|system|>\nYou are helpful.<|end|>"));
        assert!(result.contains("<|user|>\nHello<|end|>"));
        assert!(result.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn test_llama3() {
        let result = apply_chat_template("llama", &sample_messages());
        assert!(result.starts_with("<|begin_of_text|>"));
        assert!(result.contains("<|start_header_id|>system<|end_header_id|>"));
        assert!(result.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(result.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn test_gemma() {
        let result = apply_chat_template("gemma3", &sample_messages());
        assert!(result.contains("<start_of_turn>user\nYou are helpful.<end_of_turn>"));
        assert!(result.contains("<start_of_turn>user\nHello<end_of_turn>"));
        assert!(result.ends_with("<start_of_turn>model\n"));
    }

    // ── qwen4 (goldens: transformers 5.27.1 over the official compat tokenizer) ──

    const QWEN4_GOLDEN: &str = include_str!("serving/testing/golden/qwen4/template_golden.txt");

    /// Rendered string of golden case `name` (the quoted line after `===== name`).
    fn qwen4_golden(name: &str) -> String {
        let mut lines = QWEN4_GOLDEN.lines();
        lines.find(|l| *l == format!("===== {name}")).unwrap_or_else(|| panic!("no golden case {name}"));
        serde_json::from_str(lines.next().unwrap()).unwrap()
    }

    fn cm(role: &str, content: &str) -> ChatMessage {
        ChatMessage { role: role.to_string(), content: content.to_string() }
    }

    fn assert_qwen4(name: &str, messages: &[ChatMessage], effort: ReasoningEffort) {
        assert_eq!(apply_qwen4_template(messages, effort), qwen4_golden(name), "{name}");
    }

    #[test]
    fn qwen4_template_default_user() {
        assert_qwen4("default_user", &[cm("user", "Hello")], ReasoningEffort::default());
        // The "qwen4" family arm renders the default (high) too.
        assert_eq!(apply_chat_template("qwen4", &[cm("user", "Hello")]), qwen4_golden("default_user"));
    }

    #[test]
    fn qwen4_template_effort_off() {
        assert_qwen4("effort_off", &[cm("user", "Hello")], ReasoningEffort::Off);
    }

    #[test]
    fn qwen4_template_enable_thinking_false() {
        // enable_thinking=false resolves to effort off (server precedence).
        assert_qwen4("enable_thinking_false", &[cm("user", "Hello")], ReasoningEffort::Off);
    }

    #[test]
    fn qwen4_template_effort_low_with_system() {
        assert_qwen4(
            "effort_low_with_system",
            &[cm("system", "You are terse."), cm("user", "Hello")],
            ReasoningEffort::Low,
        );
    }

    #[test]
    fn qwen4_template_multi_turn() {
        let m = [cm("user", "Hi"), cm("assistant", "<think>greet</think>Hello!"), cm("user", "Bye")];
        assert_qwen4("multi_turn", &m, ReasoningEffort::High);
        // The same through structured turns.
        let turns = vec![
            Qwen4Turn::text("user", "Hi"),
            Qwen4Turn { reasoning: Some("greet".into()), ..Qwen4Turn::text("assistant", "Hello!") },
            Qwen4Turn::text("user", "Bye"),
        ];
        assert_eq!(qwen4_pieces_to_string(&render_qwen4(&turns, ReasoningEffort::High)), qwen4_golden("multi_turn"));
    }

    #[test]
    fn qwen4_template_multi_turn_off() {
        // An assistant turn without reasoning renders <think></think>{content}.
        let m = [cm("user", "Hi"), cm("assistant", "Hello!"), cm("user", "Bye")];
        assert_qwen4("multi_turn_off", &m, ReasoningEffort::Off);
    }

    #[test]
    fn qwen4_template_image_off() {
        let turns = vec![Qwen4Turn {
            role: "user".into(),
            parts: vec![Qwen4Part::Image, Qwen4Part::Text("Describe this image.".into())],
            reasoning: None,
        }];
        let pieces = render_qwen4(&turns, ReasoningEffort::Off);
        assert!(pieces.contains(&Qwen4Piece::Image));
        assert_eq!(qwen4_pieces_to_string(&pieces), qwen4_golden("image_off"));
        let m = [cm("user", &format!("{QWEN4_IMAGE_MARKER}Describe this image."))];
        assert_qwen4("image_off", &m, ReasoningEffort::Off);
    }

    #[test]
    fn qwen4_template_rules_beyond_goldens() {
        // No reasoning in high mode: still <think></think>; content and reasoning trimmed.
        let m = [cm("user", "Hi"), cm("assistant", "  Hello! \n"), cm("user", "Bye")];
        let p = apply_qwen4_template(&m, ReasoningEffort::High);
        assert!(p.contains("<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n"), "{p:?}");
        let m = [cm("user", "Hi"), cm("assistant", "<think>\n r \n</think>\n\nok"), cm("user", "Bye")];
        let p = apply_qwen4_template(&m, ReasoningEffort::Off);
        // Reasoning history survives in off mode (preserve_thinking default).
        assert!(p.contains("<think>r</think>ok<|im_end|>"), "{p:?}");
        // developer -> system, tool turns keep the template's extra newline, xhigh.
        let m = [cm("developer", "D"), cm("user", "U"), cm("tool", "T")];
        assert_eq!(
            apply_qwen4_template(&m, ReasoningEffort::XHigh),
            "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>system\nD<|im_end|>\n\
             <|im_start|>user\nU<|im_end|>\n<|im_start|>tool\nT\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        // Effort parsing mirrors the template's accepted values.
        assert_eq!(ReasoningEffort::parse("HIGH"), Some(ReasoningEffort::High));
        assert_eq!(ReasoningEffort::parse("none"), Some(ReasoningEffort::Off));
        assert_eq!(ReasoningEffort::parse("xhigh"), Some(ReasoningEffort::XHigh));
        assert_eq!(ReasoningEffort::parse("medium"), Some(ReasoningEffort::High));
        assert_eq!(ReasoningEffort::parse("max"), None);
        // Other families are untouched by the qwen4 arm.
        assert!(apply_chat_template("chatml", &[cm("user", "Hello")]).ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_fallback() {
        let result = apply_chat_template("unknown_arch", &sample_messages());
        assert!(result.contains("system: You are helpful."));
        assert!(result.contains("user: Hello"));
        assert!(result.ends_with("assistant: "));
    }
}
