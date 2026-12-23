//! System-prefix pin hint (16-06, HKV-04).
//!
//! The engine can pin a shared prefix in the host KV tier, but it cannot know
//! where the system prompt ends in token space: that depends on the chat
//! template. The server renders the leading system message(s) alone with the
//! same template, tokenizes that, and sends the longest common token prefix
//! with the full prompt as `SamplingParams.pin_prefix_tokens`.
//!
//! The system-only render ends in the template's end-of-turn and generation
//! prompt, so the LCP with the full prompt stops at the system boundary. The
//! cost is one memoized tokenization per distinct system prompt (bounded LRU
//! keyed by architecture + sha256 of the render). The engine applies the
//! `--pin-prefix-max-tokens` bound and the block rounding.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::chat_template::apply_chat_template;
use crate::types::common::ChatMessage;

/// Distinct system prompts memoized per server.
pub const SYSTEM_PREFIX_MEMO_ENTRIES: usize = 32;

/// Hints shorter than this (one block) are never sent.
pub const MIN_HINT_TOKENS: usize = 16;

type Key = (String, [u8; 32]);

/// Memoized system-prefix tokenizer. One per AppState.
pub struct SystemPrefixCache {
    enabled: bool,
    /// Most recently used at the back.
    lru: Mutex<VecDeque<(Key, Arc<[u32]>)>>,
}

impl std::fmt::Debug for SystemPrefixCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SystemPrefixCache").field("enabled", &self.enabled).field("entries", &self.len()).finish()
    }
}

/// Length of the longest common prefix of `a` and `b`.
pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl SystemPrefixCache {
    /// `enabled` = `--auto-pin-prefix` (false: [`hint`](Self::hint) always returns None).
    pub fn new(enabled: bool) -> Self {
        Self { enabled, lru: Mutex::new(VecDeque::with_capacity(SYSTEM_PREFIX_MEMO_ENTRIES)) }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Memoized system renders.
    pub fn len(&self) -> usize {
        self.lru.lock().map(|l| l.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pin hint for a chat request: the number of leading prompt tokens that
    /// belong to the leading system message(s), or None (disabled, no system
    /// message, encoder error, or under one block).
    pub fn hint(
        &self,
        arch: &str,
        messages: &[ChatMessage],
        prompt_tokens: &[u32],
        encode: impl Fn(&str) -> Result<Vec<u32>, String>,
    ) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        let n_sys = messages.iter().take_while(|m| m.role == "system").count();
        if n_sys == 0 {
            return None;
        }
        let render = apply_chat_template(arch, &messages[..n_sys]);
        let key: Key = (arch.to_string(), Sha256::digest(render.as_bytes()).into());
        let sys = match self.lookup(&key) {
            Some(t) => t,
            None => {
                let t: Arc<[u32]> = match encode(&render) {
                    Ok(t) => t.into(),
                    Err(e) => {
                        tracing::debug!("system prefix hint: encode failed: {e}");
                        return None;
                    }
                };
                self.insert(key, t.clone());
                t
            }
        };
        Some(lcp(&sys, prompt_tokens)).filter(|&n| n >= MIN_HINT_TOKENS)
    }

    fn lookup(&self, key: &Key) -> Option<Arc<[u32]>> {
        let mut l = self.lru.lock().ok()?;
        let i = l.iter().position(|(k, _)| k == key)?;
        let e = l.remove(i)?;
        let t = e.1.clone();
        l.push_back(e);
        Some(t)
    }

    fn insert(&self, key: Key, tokens: Arc<[u32]>) {
        let Ok(mut l) = self.lru.lock() else { return };
        if let Some(i) = l.iter().position(|(k, _)| *k == key) {
            l.remove(i);
        }
        while l.len() >= SYSTEM_PREFIX_MEMO_ENTRIES {
            l.pop_front();
        }
        l.push_back((key, tokens));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(content.into()),
            tool_call_id: None,
            tool_calls: None,
            name: None,
            reasoning_content: None,
        }
    }

    /// Character-level fake encoder (one token per byte), like the fixture tokenizer.
    fn enc(s: &str) -> Result<Vec<u32>, String> {
        Ok(s.bytes().map(u32::from).collect())
    }

    fn prompt(arch: &str, m: &[ChatMessage]) -> Vec<u32> {
        enc(&apply_chat_template(arch, m)).unwrap()
    }

    const SYS: &str = "You are a careful assistant. Answer briefly and cite the docs when you can.";

    #[test]
    fn lcp_basic() {
        assert_eq!(lcp(&[1, 2, 3, 4], &[1, 2, 3, 9, 9]), 3);
        assert_eq!(lcp(&[], &[1, 2]), 0);
        assert_eq!(lcp(&[1, 2], &[]), 0);
        assert_eq!(lcp(&[5, 6], &[5, 6]), 2);
    }

    #[test]
    fn hint_system_boundary() {
        let c = SystemPrefixCache::new(true);
        for arch in ["llama", "qwen2", "phi3"] {
            let m = [msg("system", SYS), msg("user", "What is a KV cache?")];
            let p = prompt(arch, &m);
            let h = c.hint(arch, &m, &p, enc).unwrap_or_else(|| panic!("{arch}: no hint"));
            assert!(h > 0 && h <= p.len(), "{arch}: {h}");
            let sys = enc(&apply_chat_template(arch, &m[..1])).unwrap();
            assert_eq!(&p[..h], &sys[..h], "{arch}");
            // The hint covers the whole system text.
            let rendered: String = p[..h].iter().map(|&b| b as u8 as char).collect();
            assert!(rendered.contains(SYS), "{arch}: {rendered:?}");
            assert!(!rendered.contains("What is"), "{arch}: hint crosses into the user turn");
        }
    }

    #[test]
    fn hint_no_system() {
        let c = SystemPrefixCache::new(true);
        let m = [msg("user", "hello there, how are you doing today my friend?")];
        assert_eq!(c.hint("llama", &m, &prompt("llama", &m), enc), None);
        // A system message after the first user turn is not leading.
        let m = [msg("user", "hi"), msg("system", SYS)];
        assert_eq!(c.hint("llama", &m, &prompt("llama", &m), enc), None);
    }

    #[test]
    fn hint_multiple_leading_system() {
        let c = SystemPrefixCache::new(true);
        let s2 = "Second system block with tool rules that also stays fixed.";
        let m = [msg("system", SYS), msg("system", s2), msg("user", "go")];
        let p = prompt("qwen2", &m);
        let h = c.hint("qwen2", &m, &p, enc).unwrap();
        let one = [msg("system", SYS), msg("user", "go")];
        let h1 = c.hint("qwen2", &one, &prompt("qwen2", &one), enc).unwrap();
        assert!(h > h1, "both system messages must count: {h} vs {h1}");
        let rendered: String = p[..h].iter().map(|&b| b as u8 as char).collect();
        assert!(rendered.contains(s2));
    }

    #[test]
    fn hint_disabled() {
        let c = SystemPrefixCache::new(false);
        let m = [msg("system", SYS), msg("user", "q")];
        assert_eq!(c.hint("llama", &m, &prompt("llama", &m), enc), None);
        assert!(c.is_empty());
    }

    #[test]
    fn memo_hits() {
        let c = SystemPrefixCache::new(true);
        let calls = AtomicUsize::new(0);
        let counting = |s: &str| {
            calls.fetch_add(1, Ordering::Relaxed);
            enc(s)
        };
        for u in ["one", "two", "three"] {
            let m = [msg("system", SYS), msg("user", u)];
            assert!(c.hint("llama", &m, &prompt("llama", &m), counting).is_some());
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1, "system render must be tokenized once");
        // Another architecture is another key.
        let m = [msg("system", SYS), msg("user", "x")];
        c.hint("qwen2", &m, &prompt("qwen2", &m), counting);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        // Bounded.
        for i in 0..100 {
            let m = [msg("system", &format!("{SYS} variant {i}")), msg("user", "x")];
            c.hint("llama", &m, &prompt("llama", &m), enc);
        }
        assert_eq!(c.len(), SYSTEM_PREFIX_MEMO_ENTRIES);
    }
}
