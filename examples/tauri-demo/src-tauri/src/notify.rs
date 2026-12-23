//! When to post a "reply ready" notification. Pure so it is testable without a window.

/// Why a chat stream ended. `Backend::stream` returns `Eos`, `MaxTokens` or
/// `Stopped`; the command layer uses `Error` for the `Err` path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEnd {
    /// The model emitted end-of-sequence (finished by itself).
    Eos,
    /// The token budget ran out.
    MaxTokens,
    /// The user pressed Stop.
    Stopped,
    /// Generation failed.
    Error,
}

/// Notify only for replies that finished by themselves (EOS or max tokens)
/// while the user is not looking at the window (hidden or not focused).
/// Never for Stop (the user is present) or errors (shown inline).
pub fn should_notify(visible: bool, focused: bool, end: StreamEnd) -> bool {
    matches!(end, StreamEnd::Eos | StreamEnd::MaxTokens) && !(visible && focused)
}

/// Notification body: the trimmed reply, at most 100 characters (not bytes)
/// plus `…` when longer; `"Reply finished"` for an empty reply.
pub fn preview(text: &str) -> String {
    let t = text.trim();
    if t.is_empty() {
        return "Reply finished".to_string();
    }
    let mut chars = t.chars();
    let head: String = chars.by_ref().take(100).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_notify_truth_table() {
        use StreamEnd::*;
        // (visible, focused, end, expected)
        let cases = [
            (true, true, Eos, false),
            (true, false, Eos, true),
            (false, true, Eos, true),
            (false, false, Eos, true),
            (true, true, MaxTokens, false),
            (true, false, MaxTokens, true),
            (false, true, MaxTokens, true),
            (false, false, MaxTokens, true),
            (true, true, Stopped, false),
            (true, false, Stopped, false),
            (false, true, Stopped, false),
            (false, false, Stopped, false),
            (true, true, Error, false),
            (true, false, Error, false),
            (false, true, Error, false),
            (false, false, Error, false),
        ];
        for (visible, focused, end, expected) in cases {
            assert_eq!(
                should_notify(visible, focused, end),
                expected,
                "visible={visible} focused={focused} end={end:?}"
            );
        }
    }

    #[test]
    fn preview_empty_and_whitespace() {
        assert_eq!(preview(""), "Reply finished");
        assert_eq!(preview("  \n\t "), "Reply finished");
    }

    #[test]
    fn preview_short_text_is_trimmed() {
        assert_eq!(preview("  Hello there.\n"), "Hello there.");
    }

    #[test]
    fn preview_exactly_100_chars_has_no_ellipsis() {
        let s = "a".repeat(100);
        assert_eq!(preview(&s), s);
    }

    #[test]
    fn preview_101_chars_gets_ellipsis() {
        let s = "a".repeat(101);
        assert_eq!(preview(&s), format!("{}…", "a".repeat(100)));
    }

    #[test]
    fn preview_multibyte_does_not_panic() {
        let s = "é".repeat(150);
        let p = preview(&s);
        assert_eq!(p, format!("{}…", "é".repeat(100)));
        assert_eq!(p.chars().count(), 101);

        let e = "🦀".repeat(120);
        let p = preview(&e);
        assert_eq!(p, format!("{}…", "🦀".repeat(100)));
    }
}
