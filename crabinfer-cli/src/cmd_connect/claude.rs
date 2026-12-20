//! Claude Code (17-RESEARCH Code Example 6).
//!
//! Print mode: `export` lines plus the settings snippet. `--write`: a dedicated
//! `$XDG_CONFIG_HOME/crabinfer/claude-code.settings.json` used with
//! `claude --settings <file>`, so the user's global settings stay untouched.
//! Only `--write --global` merges our env keys into `$CLAUDE_CONFIG_DIR/settings.json`
//! (or `~/.claude/settings.json`). ANTHROPIC_API_KEY is never set: it would
//! override a subscription and trigger an approval prompt.

use std::path::PathBuf;

use serde_json::{Map, Value};

use super::{json_pretty, ConnectOpts, Homes, Plan, Target, DUMMY_TOKEN};

pub const ATTRIBUTION_HINT: &str = "Attribution header: the server also strips the billing header (PNORM-01); \
set CLAUDE_CODE_ATTRIBUTION_HEADER=0 to omit it client-side.";

/// The env keys CrabInfer owns, in order.
pub fn env_entries(t: &Target) -> Vec<(&'static str, String)> {
    vec![
        ("ANTHROPIC_BASE_URL", t.base_url.clone()),
        ("ANTHROPIC_AUTH_TOKEN", DUMMY_TOKEN.to_string()),
        ("ANTHROPIC_MODEL", t.model.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", t.model.clone()),
        ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".to_string()),
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", t.context.to_string()),
        ("API_TIMEOUT_MS", "1200000".to_string()),
    ]
}

pub fn dedicated_path(h: &Homes) -> PathBuf {
    h.xdg_config.join("crabinfer").join("claude-code.settings.json")
}

pub fn global_path(h: &Homes) -> PathBuf {
    h.claude_dir.join("settings.json")
}

fn shell_quote(s: &str) -> String {
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "/:._-@".contains(c)) {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// Merge our env keys into a settings object (other keys and their order kept).
fn merge(mut root: Map<String, Value>, t: &Target) -> Result<Map<String, Value>, String> {
    let env = root.entry("env").or_insert_with(|| Value::Object(Map::new()));
    let env = env.as_object_mut().ok_or("settings.json: `env` is not an object")?;
    for (k, v) in env_entries(t) {
        env.insert(k.to_string(), Value::String(v));
    }
    Ok(root)
}

/// Parse an existing settings file as strict JSON (Claude Code rejects JSONC).
fn read_settings(path: &std::path::Path) -> Result<Option<Map<String, Value>>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    if text.trim().is_empty() {
        return Ok(Some(Map::new()));
    }
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(m)) => Ok(Some(m)),
        Ok(_) => Err(format!("{} is not a JSON object; not rewriting it", path.display())),
        Err(e) => Err(format!("{} is not valid JSON ({e}); not rewriting it", path.display())),
    }
}

pub fn claude_plans(t: &Target, h: &Homes, opts: &ConnectOpts) -> Result<Vec<Plan>, String> {
    let entries = env_entries(t);
    let dedicated = dedicated_path(h);
    let global = global_path(h);
    let mut env = Map::new();
    for (k, v) in &entries {
        env.insert(k.to_string(), Value::String(v.clone()));
    }
    let snippet = json_pretty(&Value::Object([("env".to_string(), Value::Object(env))].into_iter().collect()));

    if !opts.write {
        let exports: Vec<String> = entries.iter().map(|(k, v)| format!("export {k}={}", shell_quote(v))).collect();
        let text = format!(
            "Shell (this terminal only):\n{}\n\nOr a settings file (target: {}):\n{snippet}\
             Use it with: claude --settings {}\n\
             `--write` writes that file; `--write --global` merges the env keys into {} instead.\n\
             ANTHROPIC_API_KEY is deliberately not set (it would override a subscription).\n{ATTRIBUTION_HINT}",
            exports.join("\n"),
            dedicated.display(),
            dedicated.display(),
            global.display(),
        );
        return Ok(vec![Plan::Print(text)]);
    }

    let (path, note) = if opts.global {
        (
            global.clone(),
            Some(
                "NOTE: this redirects ALL Claude Code sessions on this machine to the local model. \
                 Restore with the backup printed above (if any), or remove the env keys listed here."
                    .to_string(),
            ),
        )
    } else {
        (dedicated.clone(), Some(format!("Use it with: claude --settings {}", dedicated.display())))
    };
    let existing = read_settings(&path)?.unwrap_or_default();
    let api_key_set = existing.get("env").and_then(|e| e.get("ANTHROPIC_API_KEY")).is_some();
    let merged = merge(existing, t)?;
    let mut note = note.unwrap_or_default();
    if api_key_set {
        note.push_str(
            "\nWARNING: env.ANTHROPIC_API_KEY is set in this file and overrides ANTHROPIC_AUTH_TOKEN; \
             it was left untouched (CrabInfer does not own it).",
        );
    }
    note.push('\n');
    note.push_str(ATTRIBUTION_HINT);
    Ok(vec![Plan::Write { path, new_contents: json_pretty(&Value::Object(merged)), note: Some(note) }])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Target {
        Target::new("http://127.0.0.1:8080", "qwen-test", 4096)
    }

    fn write_plan(plans: Vec<Plan>) -> (PathBuf, String) {
        match plans.into_iter().next().unwrap() {
            Plan::Write { path, new_contents, .. } => (path, new_contents),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn print_plan_contents() {
        let t = tempfile::tempdir().unwrap();
        let plans = claude_plans(&target(), &Homes::under(t.path()), &ConnectOpts::default()).unwrap();
        let Plan::Print(s) = &plans[0] else { panic!() };
        assert!(s.contains("export ANTHROPIC_BASE_URL=http://127.0.0.1:8080\n"), "{s}");
        assert!(!s.contains("8080/v1"));
        for k in [
            "ANTHROPIC_AUTH_TOKEN=crabinfer-local",
            "ANTHROPIC_MODEL=qwen-test",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen-test",
            "CLAUDE_CODE_ATTRIBUTION_HEADER=0",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS=4096",
            "API_TIMEOUT_MS=1200000",
        ] {
            assert!(s.contains(k), "{k} missing:\n{s}");
        }
        assert!(!s.contains("export ANTHROPIC_API_KEY"));
        assert!(s.contains(
            "the server also strips the billing header (PNORM-01); set CLAUDE_CODE_ATTRIBUTION_HEADER=0 to omit it client-side"
        ));
        assert!(s.contains("claude --settings"));
    }

    #[test]
    fn write_dedicated_file() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        let opts = ConnectOpts { write: true, ..Default::default() };
        let (path, contents) = write_plan(claude_plans(&target(), &h, &opts).unwrap());
        assert_eq!(path, t.path().join("xdg/crabinfer/claude-code.settings.json"));
        let v: Value = serde_json::from_str(&contents).unwrap();
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080");
        assert!(v["env"].get("ANTHROPIC_API_KEY").is_none());
    }

    #[test]
    fn write_global_merges_and_keeps_order() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        std::fs::create_dir_all(&h.claude_dir).unwrap();
        let seed = r#"{"theme":"dark","env":{"FOO":"1","ANTHROPIC_MODEL":"old","BAR":"2"},"zzz":true}"#;
        std::fs::write(global_path(&h), seed).unwrap();
        let opts = ConnectOpts { write: true, global: true, ..Default::default() };
        let (path, contents) = write_plan(claude_plans(&target(), &h, &opts).unwrap());
        assert_eq!(path, t.path().join("claude/settings.json"));
        let v: Value = serde_json::from_str(&contents).unwrap();
        let top: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(top, ["theme", "env", "zzz"]);
        let env: Vec<&String> = v["env"].as_object().unwrap().keys().collect();
        assert_eq!(&env[..3], ["FOO", "ANTHROPIC_MODEL", "BAR"], "existing keys keep their place");
        assert_eq!(v["env"]["FOO"], "1");
        assert_eq!(v["env"]["ANTHROPIC_MODEL"], "qwen-test");
        assert_eq!(v["env"]["API_TIMEOUT_MS"], "1200000");
        // Idempotent over its own output.
        std::fs::write(&path, &contents).unwrap();
        let (_, again) = write_plan(claude_plans(&target(), &h, &opts).unwrap());
        assert_eq!(again, contents);
    }

    #[test]
    fn invalid_json_refused() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        std::fs::create_dir_all(&h.claude_dir).unwrap();
        std::fs::write(global_path(&h), "{ // comment\n \"a\": 1, }").unwrap();
        let opts = ConnectOpts { write: true, global: true, ..Default::default() };
        let err = claude_plans(&target(), &h, &opts).unwrap_err();
        assert!(err.contains("not valid JSON"), "{err}");
    }

    #[test]
    fn existing_api_key_left_alone_with_warning() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        std::fs::create_dir_all(&h.claude_dir).unwrap();
        std::fs::write(global_path(&h), r#"{"env":{"ANTHROPIC_API_KEY":"sk-crabinfer-test-dummy"}}"#).unwrap();
        let opts = ConnectOpts { write: true, global: true, ..Default::default() };
        let plans = claude_plans(&target(), &h, &opts).unwrap();
        let Plan::Write { new_contents, note, .. } = &plans[0] else { panic!() };
        assert!(note.as_deref().unwrap().contains("ANTHROPIC_API_KEY is set"));
        let v: Value = serde_json::from_str(new_contents).unwrap();
        assert_eq!(v["env"]["ANTHROPIC_API_KEY"], "sk-crabinfer-test-dummy");
    }
}
