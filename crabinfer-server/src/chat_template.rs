//! Chat template — delegates to crabinfer-core's canonical implementation.

use crate::types::common::ChatMessage;
use crabinfer_core::chat_template::{qwen4_pieces_to_string, render_qwen4, Qwen4Piece, ReasoningEffort};

/// Convert a list of chat messages into a raw prompt string
/// using the appropriate template for the model architecture.
/// The qwen4 family renders its default reasoning effort (high).
pub fn apply_chat_template(architecture: &str, messages: &[ChatMessage]) -> String {
    apply_chat_template_with(architecture, messages, ReasoningEffort::default())
}

/// [`apply_chat_template`] with a reasoning effort; only the qwen4 family uses it.
pub fn apply_chat_template_with(architecture: &str, messages: &[ChatMessage], effort: ReasoningEffort) -> String {
    if is_qwen4(architecture) {
        return qwen4_pieces_to_string(&qwen4_pieces(messages, effort));
    }
    let core_messages: Vec<crabinfer_core::provider::ChatMessage> = messages
        .iter()
        .map(|m| crabinfer_core::provider::ChatMessage {
            role: m.role.clone(),
            content: m.content_str().to_string(),
        })
        .collect();
    crabinfer_core::chat_template::apply_chat_template(architecture, &core_messages)
}

/// Whether `architecture` (a chat template family name) is the qwen4 family.
pub fn is_qwen4(architecture: &str) -> bool {
    architecture.eq_ignore_ascii_case("qwen4")
}

/// The qwen4 prompt as pieces (template text, message bodies, images), from
/// the structured messages: image parts keep their position and assistant
/// `reasoning_content` is rendered as history.
pub fn qwen4_pieces(messages: &[ChatMessage], effort: ReasoningEffort) -> Vec<Qwen4Piece> {
    let turns: Vec<_> = messages.iter().map(ChatMessage::qwen4_turn).collect();
    render_qwen4(&turns, effort)
}

/// Token ids of a qwen4 prompt.
///
/// The reference encoder never turns message text into control tokens, but
/// HF tokenizers splits added tokens out of any string. When no message body
/// contains a special-token literal (the normal case), the ids are those of
/// the flat string (`flat`, the server's cached encode), which equal the
/// transformers goldens. Otherwise the pieces are encoded one by one: template
/// text and images normally, bodies with special-token parsing off (a clone of
/// the tokenizer, built only for such prompts), so a literal `<think>` in user
/// text stays text. Remaining, bounded mismatch: in that rare path a body is
/// pre-tokenized apart from the template text around it (always a newline or a
/// control token, so in practice the same split), and non-special added tokens
/// are still parsed in bodies.
pub fn encode_qwen4_pieces(
    tokenizer: &tokenizers::Tokenizer,
    pieces: &[Qwen4Piece],
    flat: impl FnOnce(&str) -> Result<Vec<u32>, String>,
) -> Result<Vec<u32>, String> {
    let specials: Vec<String> = tokenizer
        .get_added_tokens_decoder()
        .values()
        .filter(|t| t.special)
        .map(|t| t.content.clone())
        .collect();
    let has_literal = pieces
        .iter()
        .any(|p| matches!(p, Qwen4Piece::Body(b) if specials.iter().any(|s| b.contains(s.as_str()))));
    if !has_literal {
        return flat(&qwen4_pieces_to_string(pieces));
    }
    encode_qwen4_segmented(tokenizer, pieces)
}

/// The piece-by-piece encode of [`encode_qwen4_pieces`] (bodies with
/// special-token parsing off).
pub(crate) fn encode_qwen4_segmented(tokenizer: &tokenizers::Tokenizer, pieces: &[Qwen4Piece]) -> Result<Vec<u32>, String> {
    let mut plain = tokenizer.clone();
    plain.set_encode_special_tokens(true);
    let enc = |t: &tokenizers::Tokenizer, s: &str| -> Result<Vec<u32>, String> {
        Ok(t.encode(s, false).map_err(|e| e.to_string())?.get_ids().to_vec())
    };
    let mut ids = Vec::new();
    let mut template = String::new();
    for p in pieces {
        match p {
            Qwen4Piece::Template(s) => template.push_str(s),
            Qwen4Piece::Image => template.push_str(p.as_str()),
            Qwen4Piece::Body(b) => {
                ids.extend(enc(tokenizer, &std::mem::take(&mut template))?);
                ids.extend(enc(&plain, b)?);
            }
        }
    }
    ids.extend(enc(tokenizer, &template)?);
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: "system".to_string(),
                content: Some("You are helpful.".into()),
                tool_call_id: None,
                tool_calls: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some("Hello".into()),
                tool_call_id: None,
                tool_calls: None,
                name: None,
                reasoning_content: None,
            },
        ]
    }

    // ── qwen4 ──

    const QWEN4_GOLDEN: &str = include_str!("../../crabinfer-core/src/serving/testing/golden/qwen4/template_golden.txt");

    fn msg(role: &str, content: crate::types::common::MessageContent) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(content),
            tool_call_id: None,
            tool_calls: None,
            name: None,
            reasoning_content: None,
        }
    }

    /// The 7 golden cases as server requests: (name, messages, effort).
    fn qwen4_cases() -> Vec<(&'static str, Vec<ChatMessage>, ReasoningEffort)> {
        use crate::types::common::MessageContent;
        use crate::types::openai::{ContentPart, ImageUrl};
        let u = |t: &str| msg("user", t.into());
        let hello = vec![u("Hello")];
        let assistant = |reasoning: Option<&str>| ChatMessage {
            reasoning_content: reasoning.map(str::to_string),
            ..msg("assistant", "Hello!".into())
        };
        let image = msg(
            "user",
            MessageContent::Parts(vec![
                ContentPart::ImageUrl { image_url: ImageUrl { url: "data:image/png;base64,AA==".into(), detail: "auto".into() } },
                ContentPart::Text { text: "Describe this image.".into() },
            ]),
        );
        vec![
            ("default_user", hello.clone(), ReasoningEffort::High),
            ("effort_off", hello.clone(), ReasoningEffort::Off),
            ("enable_thinking_false", hello.clone(), ReasoningEffort::Off),
            ("effort_low_with_system", vec![msg("system", "You are terse.".into()), u("Hello")], ReasoningEffort::Low),
            ("multi_turn", vec![u("Hi"), assistant(Some("greet")), u("Bye")], ReasoningEffort::High),
            ("multi_turn_off", vec![u("Hi"), assistant(None), u("Bye")], ReasoningEffort::Off),
            ("image_off", vec![image], ReasoningEffort::Off),
        ]
    }

    /// (rendered string, ids) of golden case `name`.
    fn qwen4_golden(name: &str) -> (String, Vec<u32>) {
        let mut lines = QWEN4_GOLDEN.lines();
        lines.find(|l| *l == format!("===== {name}")).unwrap_or_else(|| panic!("no golden case {name}"));
        let text = serde_json::from_str(lines.next().unwrap()).unwrap();
        let ids = serde_json::from_str(lines.next().unwrap().strip_prefix("ids: ").unwrap()).unwrap();
        (text, ids)
    }

    /// Server messages (structured parts, reasoning_content) render the goldens.
    #[test]
    fn qwen4_template_server_messages() {
        for (name, m, effort) in qwen4_cases() {
            assert_eq!(apply_chat_template_with("qwen4", &m, effort), qwen4_golden(name).0, "{name}");
        }
        // The plain entry point renders the default effort; other families ignore effort.
        let (_, m, _) = &qwen4_cases()[0];
        assert_eq!(apply_chat_template("qwen4", m), qwen4_golden("default_user").0);
        assert_eq!(
            apply_chat_template_with("qwen2", m, ReasoningEffort::Off),
            apply_chat_template("qwen2", m)
        );
    }

    /// The real tokenizer (QWN4-04): ids equal the transformers goldens for all
    /// 7 cases, through the server's encode path and through the piece-by-piece
    /// path; a literal `<think>` in user text stays text in the latter.
    #[test]
    #[ignore = "needs the real Qwen4 tokenizer.json (CRABINFER_QWEN4_TOKENIZER or the default model dir)"]
    fn real_qwen4_template_ids() {
        let path = std::env::var("CRABINFER_QWEN4_TOKENIZER").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap())
                .join("Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/tokenizer.json")
        });
        let tok = tokenizers::Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let flat = |s: &str| Ok(tok.encode(s, false).map_err(|e| e.to_string())?.get_ids().to_vec());
        for (name, m, effort) in qwen4_cases() {
            let (_, want) = qwen4_golden(name);
            let pieces = qwen4_pieces(&m, effort);
            assert_eq!(encode_qwen4_pieces(&tok, &pieces, flat).unwrap(), want, "{name}: server encode");
            assert_eq!(encode_qwen4_segmented(&tok, &pieces).unwrap(), want, "{name}: segmented encode");
            eprintln!("qwen4_template_ids {name}: {} ids ok", want.len());
        }
        // Control-token literal in user text (README-tokenizer mismatch).
        let think = tok.token_to_id("<think>").unwrap();
        let m = vec![msg("user", "What does <think> mean?".into())];
        let pieces = qwen4_pieces(&m, ReasoningEffort::High);
        let t0 = std::time::Instant::now();
        let ids = encode_qwen4_pieces(&tok, &pieces, flat).unwrap();
        let dt = t0.elapsed();
        let flat_ids = flat(&qwen4_pieces_to_string(&pieces)).unwrap();
        assert_eq!(flat_ids.iter().filter(|&&i| i == think).count(), 2, "flat re-tokenization makes it a control token");
        assert_eq!(ids.iter().filter(|&&i| i == think).count(), 1, "only the generation prompt's <think>");
        assert_eq!(*ids.last().unwrap(), think);
        assert_eq!(tok.decode(&ids, false).unwrap(), qwen4_pieces_to_string(&pieces));
        eprintln!("qwen4_template_literal_think: {} ids (flat {}), sanitized encode {:.1} ms", ids.len(), flat_ids.len(), dt.as_secs_f64() * 1e3);
    }

    #[test]
    fn test_chatml() {
        let result = apply_chat_template("qwen2", &sample_messages());
        assert!(result.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(result.contains("<|im_start|>user\nHello<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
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

    #[test]
    fn test_fallback() {
        let result = apply_chat_template("unknown_arch", &sample_messages());
        assert!(result.contains("system: You are helpful."));
        assert!(result.contains("user: Hello"));
        assert!(result.ends_with("assistant: "));
    }
}
