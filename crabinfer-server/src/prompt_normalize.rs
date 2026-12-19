//! Prompt normalization for agent clients.
//!
//! Claude Code prepends a per-request volatile line
//! (`x-anthropic-billing-header: cc_version=...; cc_entrypoint=...;`) to the
//! system prompt. Because it changes between requests, identical agent
//! prompts never share a KV prefix. We strip those lines before templating.

use crate::types::anthropic::SystemPrompt;

/// Line prefix (matched case-insensitively after trimming leading whitespace).
pub const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header:";

fn is_header_line(line: &str) -> bool {
    let t = line.trim_start();
    t.len() >= BILLING_HEADER_PREFIX.len()
        && t.is_char_boundary(BILLING_HEADER_PREFIX.len())
        && t[..BILLING_HEADER_PREFIX.len()].eq_ignore_ascii_case(BILLING_HEADER_PREFIX)
}

/// Remove billing-header lines. Kept lines are preserved byte-for-byte
/// (including their line endings). Returns `(text, changed)`.
pub fn strip_billing_header(text: &str) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for line in text.split_inclusive('\n') {
        if is_header_line(line) {
            changed = true;
        } else {
            out.push_str(line);
        }
    }
    (out, changed)
}

/// Produce the system text to template. Blocks are normalized individually,
/// empty ones dropped, and the rest joined with a blank line. When `enabled`
/// is false the text is joined verbatim and `changed` is false.
pub fn normalize_system(system: &SystemPrompt, enabled: bool) -> (Option<String>, bool) {
    let texts: Vec<&str> = match system {
        SystemPrompt::Text(s) => vec![s.as_str()],
        SystemPrompt::Blocks(b) => b.iter().map(|b| b.text.as_str()).collect(),
    };
    let mut changed = false;
    let mut parts: Vec<String> = Vec::new();
    for t in texts {
        let (s, c) = if enabled {
            strip_billing_header(t)
        } else {
            (t.to_string(), false)
        };
        changed |= c;
        if !s.trim().is_empty() || (!enabled && !s.is_empty()) {
            parts.push(s);
        }
    }
    if parts.is_empty() {
        (None, changed)
    } else {
        (Some(parts.join("\n\n")), changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::anthropic::SystemBlock;

    fn blk(t: &str) -> SystemBlock {
        SystemBlock { kind: "text".into(), text: t.into(), cache_control: None }
    }

    #[test]
    fn strips_header_at_start() {
        let (s, c) = strip_billing_header("x-anthropic-billing-header: cc_version=1; cch=abc;\nYou are X.\n");
        assert_eq!(s, "You are X.\n");
        assert!(c);
    }

    #[test]
    fn strips_indented_and_mixed_case() {
        let (s, c) = strip_billing_header("  X-Anthropic-Billing-Header: a=b;\r\nkeep  \r\nme");
        assert_eq!(s, "keep  \r\nme");
        assert!(c);
    }

    #[test]
    fn mid_line_mention_untouched() {
        let t = "please explain x-anthropic-billing-header: foo\n";
        let (s, c) = strip_billing_header(t);
        assert_eq!(s, t);
        assert!(!c);
    }

    #[test]
    fn non_ascii_does_not_panic() {
        let t = "ééééééééééééééééééééééééééééé\n";
        let (s, c) = strip_billing_header(t);
        assert_eq!(s, t);
        assert!(!c);
    }

    #[test]
    fn empty_block_dropped() {
        let sp = SystemPrompt::Blocks(vec![
            blk("x-anthropic-billing-header: cch=1;"),
            blk("Real prompt."),
        ]);
        let (s, c) = normalize_system(&sp, true);
        assert_eq!(s.as_deref(), Some("Real prompt."));
        assert!(c);
    }

    #[test]
    fn disabled_is_unchanged() {
        let sp = SystemPrompt::Blocks(vec![blk("x-anthropic-billing-header: cch=1;"), blk("P")]);
        let (s, c) = normalize_system(&sp, false);
        assert_eq!(s.as_deref(), Some("x-anthropic-billing-header: cch=1;\n\nP"));
        assert!(!c);
    }

    #[test]
    fn differing_nonce_gives_identical_output() {
        let a = SystemPrompt::Blocks(vec![blk("x-anthropic-billing-header: cch=11111;"), blk("P")]);
        let b = SystemPrompt::Blocks(vec![blk("x-anthropic-billing-header: cch=22222;"), blk("P")]);
        assert_eq!(normalize_system(&a, true), normalize_system(&b, true));
    }

    #[test]
    fn plain_text_system() {
        let (s, c) = normalize_system(&SystemPrompt::Text("hello".into()), true);
        assert_eq!(s.as_deref(), Some("hello"));
        assert!(!c);
    }
}
