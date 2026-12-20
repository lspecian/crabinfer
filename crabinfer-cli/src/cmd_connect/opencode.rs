//! OpenCode (17-RESEARCH Code Example 7, Pitfall 11).
//!
//! Config: `$XDG_CONFIG_HOME/opencode/opencode.json` (or `.jsonc`). A file
//! with a top-level `providers` map gets the V2 shape
//! (`providers.crabinfer.{package, settings}`); anything else gets the V1
//! shape (`provider.crabinfer.{npm, options}`), which V2 binaries still accept.
//! The top-level `model` is changed only with `--set-default`. A file with
//! comments or trailing commas (JSONC) is not rewritten without `--force`:
//! the snippet is printed instead.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use super::{json_pretty, ConnectOpts, Homes, Plan, Target, DUMMY_TOKEN};

pub const SCHEMA: &str = "https://opencode.ai/config.json";

pub fn config_dir(h: &Homes) -> PathBuf {
    h.xdg_config.join("opencode")
}

/// The existing config file (`.json` first, then `.jsonc`), or the new `.json` path.
pub fn config_path(h: &Homes) -> PathBuf {
    let dir = config_dir(h);
    let json = dir.join("opencode.json");
    let jsonc = dir.join("opencode.jsonc");
    if !json.exists() && jsonc.exists() {
        jsonc
    } else {
        json
    }
}

fn models(t: &Target) -> Value {
    json!({ t.model.clone(): { "name": t.model, "limit": { "context": t.context, "output": t.output_limit } } })
}

pub fn v1_provider(t: &Target) -> Value {
    json!({
        "npm": "@ai-sdk/openai-compatible",
        "name": "CrabInfer (local)",
        "options": { "baseURL": t.v1_url(), "apiKey": DUMMY_TOKEN },
        "models": models(t),
    })
}

pub fn v2_provider(t: &Target) -> Value {
    json!({
        "name": "CrabInfer (local)",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": { "baseURL": t.v1_url(), "apiKey": DUMMY_TOKEN },
        "models": models(t),
    })
}

/// Strip `//` and `/* */` comments and trailing commas (string-aware).
pub fn strip_jsonc(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i];
        if in_str {
            out.push(c as char);
            if c == b'\\' && i + 1 < b.len() {
                out.push(b[i + 1] as char);
                i += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'"' => {
                in_str = true;
                out.push('"');
                i += 1;
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i += 2;
            }
            b',' => {
                // Trailing comma: next non-space char closes the container.
                let mut j = i + 1;
                while j < b.len() && (b[j] as char).is_whitespace() {
                    j += 1;
                }
                if !matches!(b.get(j), Some(b'}') | Some(b']')) {
                    out.push(',');
                }
                i += 1;
            }
            _ => {
                // Copy one UTF-8 char.
                let ch = text[i..].chars().next().expect("in bounds");
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    out
}

enum Parsed {
    Missing,
    Json(Map<String, Value>),
    /// Valid only as JSONC (comments / trailing commas).
    Jsonc(Map<String, Value>),
}

fn read_config(path: &Path) -> Result<Parsed, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Parsed::Missing),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    if text.trim().is_empty() {
        return Ok(Parsed::Json(Map::new()));
    }
    let as_obj = |v: Value| match v {
        Value::Object(m) => Ok(m),
        _ => Err(format!("{} is not a JSON object", path.display())),
    };
    if let Ok(v) = serde_json::from_str::<Value>(&text) {
        return Ok(Parsed::Json(as_obj(v)?));
    }
    match serde_json::from_str::<Value>(&strip_jsonc(&text)) {
        Ok(v) => Ok(Parsed::Jsonc(as_obj(v)?)),
        Err(e) => Err(format!("{} is not valid JSON or JSONC ({e}); not rewriting it", path.display())),
    }
}

/// Insert our provider (V1 or V2 by the file's shape) and maybe the default model.
fn apply(mut root: Map<String, Value>, t: &Target, set_default: bool, new_file: bool) -> Result<Map<String, Value>, String> {
    if new_file {
        root.insert("$schema".into(), Value::String(SCHEMA.into()));
    }
    let (key, provider) = if root.contains_key("providers") { ("providers", v2_provider(t)) } else { ("provider", v1_provider(t)) };
    let map = root.entry(key).or_insert_with(|| Value::Object(Map::new()));
    let map = map.as_object_mut().ok_or_else(|| format!("opencode config: `{key}` is not an object"))?;
    map.insert("crabinfer".into(), provider);
    if set_default {
        root.insert("model".into(), Value::String(format!("crabinfer/{}", t.model)));
    }
    Ok(root)
}

pub fn opencode_plans(t: &Target, h: &Homes, opts: &ConnectOpts) -> Result<Vec<Plan>, String> {
    let path = config_path(h);
    let model_ref = format!("crabinfer/{}", t.model);
    let snippet_for = |v2: bool| {
        let (k, p) = if v2 { ("providers", v2_provider(t)) } else { ("provider", v1_provider(t)) };
        json_pretty(&json!({ k: { "crabinfer": p } }))
    };
    let usage = format!("Use it with: opencode, model `{model_ref}` (`--set-default` makes it the default)");

    let parsed = read_config(&path);
    let v2 = matches!(&parsed, Ok(Parsed::Json(m) | Parsed::Jsonc(m)) if m.contains_key("providers"));
    if !opts.write {
        return Ok(vec![Plan::Print(format!(
            "Merge into {} (target: {}):\n{}{usage}",
            if v2 { "the V2 `providers` map" } else { "the `provider` map" },
            path.display(),
            snippet_for(v2)
        ))]);
    }
    let (root, new_file, jsonc) = match parsed? {
        Parsed::Missing => (Map::new(), true, false),
        Parsed::Json(m) => (m, false, false),
        Parsed::Jsonc(m) => {
            if !opts.force {
                return Ok(vec![Plan::Refused {
                    path,
                    reason: "has comments or trailing commas (JSONC); rewriting would drop them. \
                             Re-run with --force to rewrite it as plain JSON (a backup is kept)"
                        .into(),
                    snippet: snippet_for(v2),
                }]);
            }
            (m, false, true)
        }
    };
    let merged = apply(root, t, opts.set_default, new_file)?;
    let mut note = usage;
    if jsonc {
        note.push_str("\nNOTE: --force rewrote a JSONC file as plain JSON; its comments were dropped (see the backup).");
    }
    Ok(vec![Plan::Write { path, new_contents: json_pretty(&Value::Object(merged)), note: Some(note) }])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Target {
        Target::new("http://127.0.0.1:8080", "qwen-test", 4096)
    }
    fn wopts() -> ConnectOpts {
        ConnectOpts { write: true, ..Default::default() }
    }
    fn written(plans: Vec<Plan>) -> (PathBuf, Value) {
        match plans.into_iter().next().unwrap() {
            Plan::Write { path, new_contents, .. } => (path, serde_json::from_str(&new_contents).unwrap()),
            other => panic!("{other:?}"),
        }
    }
    fn seed(h: &Homes, name: &str, text: &str) -> PathBuf {
        let d = config_dir(h);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn new_file_v1() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        let (path, v) = written(opencode_plans(&target(), &h, &wopts()).unwrap());
        assert_eq!(path, t.path().join("xdg/opencode/opencode.json"));
        assert_eq!(v["$schema"], SCHEMA);
        let p = &v["provider"]["crabinfer"];
        assert_eq!(p["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(p["options"]["baseURL"], "http://127.0.0.1:8080/v1");
        assert_eq!(p["models"]["qwen-test"]["limit"]["context"], 4096);
        assert_eq!(p["models"]["qwen-test"]["limit"]["output"], 1024);
        assert!(v.get("model").is_none());
    }

    #[test]
    fn existing_v1_kept() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        seed(&h, "opencode.json", r#"{"theme":"x","model":"other/m","provider":{"other":{"npm":"y"}}}"#);
        let (_, v) = written(opencode_plans(&target(), &h, &wopts()).unwrap());
        assert_eq!(v["theme"], "x");
        assert_eq!(v["model"], "other/m", "model untouched without --set-default");
        assert_eq!(v["provider"]["other"]["npm"], "y");
        assert!(v["provider"]["crabinfer"].is_object());
        assert!(v.get("$schema").is_none(), "no schema forced into an existing file");
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["theme", "model", "provider"]);
    }

    #[test]
    fn v2_shape_when_providers_present() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        seed(&h, "opencode.json", r#"{"providers":{"a":{}}}"#);
        let (_, v) = written(opencode_plans(&target(), &h, &wopts()).unwrap());
        let p = &v["providers"]["crabinfer"];
        assert_eq!(p["package"], "@opencode/ai/providers/openai-compatible");
        assert_eq!(p["settings"]["baseURL"], "http://127.0.0.1:8080/v1");
        assert!(v.get("provider").is_none(), "V1 and V2 never mixed");
        assert!(v["providers"]["a"].is_object());
    }

    #[test]
    fn jsonc_refused_then_forced() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        let text = "{\n  // my comment\n  \"theme\": \"x\",\n}\n";
        let p = seed(&h, "opencode.jsonc", text);
        let plans = opencode_plans(&target(), &h, &wopts()).unwrap();
        match &plans[0] {
            Plan::Refused { path, snippet, .. } => {
                assert_eq!(path, &p);
                assert!(snippet.contains("\"crabinfer\""));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(std::fs::read_to_string(&p).unwrap(), text);
        let forced = opencode_plans(&target(), &h, &ConnectOpts { write: true, force: true, ..Default::default() }).unwrap();
        let Plan::Write { path, new_contents, note } = &forced[0] else { panic!("{forced:?}") };
        assert_eq!(path, &p);
        assert!(note.as_deref().unwrap().contains("comments were dropped"));
        let v: Value = serde_json::from_str(new_contents).unwrap();
        assert_eq!(v["theme"], "x");
    }

    #[test]
    fn set_default_and_xdg() {
        let t = tempfile::tempdir().unwrap();
        let mut h = Homes::under(t.path());
        h.xdg_config = t.path().join("custom-xdg");
        let (path, v) = written(opencode_plans(&target(), &h, &ConnectOpts { write: true, set_default: true, ..Default::default() }).unwrap());
        assert!(path.starts_with(t.path().join("custom-xdg/opencode")));
        assert_eq!(v["model"], "crabinfer/qwen-test");
    }

    #[test]
    fn idempotent() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        seed(&h, "opencode.json", r#"{"provider":{"other":{}}}"#);
        let Plan::Write { path, new_contents, .. } = opencode_plans(&target(), &h, &wopts()).unwrap().remove(0) else { panic!() };
        std::fs::write(&path, &new_contents).unwrap();
        let Plan::Write { new_contents: again, .. } = opencode_plans(&target(), &h, &wopts()).unwrap().remove(0) else { panic!() };
        assert_eq!(again, new_contents);
    }

    #[test]
    fn strip_jsonc_string_aware() {
        let s = strip_jsonc(r#"{"url": "http://x//y", /* c */ "a": [1, 2,], "b": "a,}" , }"#);
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["url"], "http://x//y");
        assert_eq!(v["a"], json!([1, 2]));
        assert_eq!(v["b"], "a,}");
    }
}
