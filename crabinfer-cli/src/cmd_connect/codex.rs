//! Codex CLI (17-RESEARCH Code Example 8, Pitfall 12).
//!
//! `$CODEX_HOME/config.toml` gets `[model_providers.crabinfer]`. The edit uses
//! `toml_edit`, so comments, key order and every other table survive, and
//! adding a provider changes nothing by default. `$CODEX_HOME/crabinfer.config.toml`
//! is the profile (`codex --profile crabinfer`). `--set-default` also sets
//! the top-level `model` / `model_provider` in config.toml.

use std::path::{Path, PathBuf};

use toml_edit::{value, DocumentMut, Item, Table};

use super::{ConnectOpts, Homes, Plan, Target};

pub fn config_path(h: &Homes) -> PathBuf {
    h.codex_home.join("config.toml")
}

pub fn profile_path(h: &Homes) -> PathBuf {
    h.codex_home.join("crabinfer.config.toml")
}

fn read_doc(path: &Path) -> Result<DocumentMut, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => t.parse::<DocumentMut>().map_err(|e| format!("{} is not valid TOML ({e}); not rewriting it", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(DocumentMut::new()),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

/// Get or create a sub-table (implicit when created, so no empty header is printed).
fn table_mut<'a>(parent: &'a mut Table, key: &str, ctx: &str) -> Result<&'a mut Table, String> {
    if !parent.contains_key(key) {
        let mut t = Table::new();
        t.set_implicit(true);
        parent.insert(key, Item::Table(t));
    }
    parent[key].as_table_mut().ok_or_else(|| format!("{ctx}: `{key}` is not a table"))
}

/// Set a key, keeping the existing entry's position and decoration when present.
fn set(t: &mut Table, key: &str, v: toml_edit::Value) {
    match t.get_mut(key).and_then(|i| i.as_value_mut()) {
        Some(old) => {
            let decor = old.decor().clone();
            *old = v;
            *old.decor_mut() = decor;
        }
        None => {
            t.insert(key, value(v));
        }
    }
}

/// config.toml with our provider table merged in.
pub fn merged_config(existing: DocumentMut, t: &Target, set_default: bool) -> Result<String, String> {
    let mut doc = existing;
    let root = doc.as_table_mut();
    if set_default {
        set(root, "model", t.model.as_str().into());
        set(root, "model_provider", "crabinfer".into());
    }
    let providers = table_mut(root, "model_providers", "config.toml")?;
    if !providers.contains_key("crabinfer") {
        providers.insert("crabinfer", Item::Table(Table::new()));
    }
    let cr = providers["crabinfer"].as_table_mut().ok_or("config.toml: `model_providers.crabinfer` is not a table")?;
    cr.set_implicit(false);
    set(cr, "name", "CrabInfer (local)".into());
    set(cr, "base_url", t.v1_url().as_str().into());
    set(cr, "wire_api", "responses".into());
    set(cr, "stream_idle_timeout_ms", 600_000i64.into());
    let caps = table_mut(cr, "capabilities", "config.toml")?;
    caps.set_implicit(false);
    set(caps, "remote_compaction", "unsupported".into());
    Ok(doc.to_string())
}

/// The profile file (`codex --profile crabinfer`).
pub fn merged_profile(existing: DocumentMut, t: &Target) -> String {
    let mut doc = existing;
    let root = doc.as_table_mut();
    set(root, "model", t.model.as_str().into());
    set(root, "model_provider", "crabinfer".into());
    set(root, "model_context_window", (t.context as i64).into());
    doc.to_string()
}

pub fn codex_plans(t: &Target, h: &Homes, opts: &ConnectOpts) -> Result<Vec<Plan>, String> {
    let config = config_path(h);
    let profile = profile_path(h);
    if !opts.write {
        let snippet = merged_config(DocumentMut::new(), t, false)?;
        let prof = merged_profile(DocumentMut::new(), t);
        return Ok(vec![Plan::Print(format!(
            "Merge into {} (target: {}):\n{snippet}\nProfile (target: {}):\n{prof}\n\
             Use it with: codex --profile crabinfer   (`--set-default` makes it the default provider)",
            config.display(),
            config.display(),
            profile.display(),
        ))]);
    }
    let cfg = merged_config(read_doc(&config)?, t, opts.set_default)?;
    let prof = merged_profile(read_doc(&profile)?, t);
    Ok(vec![
        Plan::Write { path: config, new_contents: cfg, note: None },
        Plan::Write { path: profile, new_contents: prof, note: Some("Use it with: codex --profile crabinfer".into()) },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Target {
        Target::new("http://127.0.0.1:8080", "qwen-test", 4096)
    }

    const SEED: &str = r#"# my codex config
model = "gpt-x" # keep me
approval_policy = "on-request"

[model_providers.other]
# other provider
name = "Other"
base_url = "http://10.0.0.1/v1"

[tui]
theme = "dark"
"#;

    #[test]
    fn preserves_everything_outside_our_table() {
        let out = merged_config(SEED.parse().unwrap(), &target(), false).unwrap();
        // Byte-for-byte: removing our block gives back the seed exactly
        // (toml_edit places it next to its sibling provider table).
        let start = out.find("[model_providers.crabinfer]").expect("our table");
        let end = out.find("[tui]").expect("following table");
        assert_eq!(format!("{}{}", &out[..start], &out[end..]), SEED, "outside our table changed:\n{out}");
        let v: toml::Value = toml::from_str(&out).unwrap();
        assert_eq!(v["model"].as_str(), Some("gpt-x"));
        assert_eq!(v["model_providers"]["other"]["name"].as_str(), Some("Other"));
        let cr = &v["model_providers"]["crabinfer"];
        assert_eq!(cr["wire_api"].as_str(), Some("responses"));
        assert_eq!(cr["base_url"].as_str(), Some("http://127.0.0.1:8080/v1"));
        assert_eq!(cr["stream_idle_timeout_ms"].as_integer(), Some(600_000));
        assert_eq!(cr["capabilities"]["remote_compaction"].as_str(), Some("unsupported"));
        assert!(v.get("model_provider").is_none());
    }

    #[test]
    fn set_default_changes_top_level_only() {
        let out = merged_config(SEED.parse().unwrap(), &target(), true).unwrap();
        let v: toml::Value = toml::from_str(&out).unwrap();
        assert_eq!(v["model"].as_str(), Some("qwen-test"));
        assert_eq!(v["model_provider"].as_str(), Some("crabinfer"));
        assert!(out.contains("# my codex config"));
        assert!(out.contains("# keep me"), "inline comment kept:\n{out}");
        assert!(out.contains("# other provider"));
    }

    #[test]
    fn new_config_has_no_empty_headers() {
        let out = merged_config(DocumentMut::new(), &target(), false).unwrap();
        assert!(!out.contains("[model_providers]\n"), "{out}");
        assert!(out.contains("[model_providers.crabinfer]"));
        assert!(out.contains("[model_providers.crabinfer.capabilities]"));
        toml::from_str::<toml::Value>(&out).unwrap();
    }

    #[test]
    fn profile_fields() {
        let out = merged_profile(DocumentMut::new(), &target());
        let v: toml::Value = toml::from_str(&out).unwrap();
        assert_eq!(v["model"].as_str(), Some("qwen-test"));
        assert_eq!(v["model_provider"].as_str(), Some("crabinfer"));
        assert_eq!(v["model_context_window"].as_integer(), Some(4096));
    }

    #[test]
    fn idempotent() {
        let once = merged_config(SEED.parse().unwrap(), &target(), true).unwrap();
        let twice = merged_config(once.parse().unwrap(), &target(), true).unwrap();
        assert_eq!(once, twice);
        let p1 = merged_profile(DocumentMut::new(), &target());
        assert_eq!(merged_profile(p1.parse().unwrap(), &target()), p1);
    }

    #[test]
    fn plans_paths_and_print() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        let plans = codex_plans(&target(), &h, &ConnectOpts { write: true, ..Default::default() }).unwrap();
        let paths: Vec<PathBuf> = plans
            .iter()
            .map(|p| match p {
                Plan::Write { path, .. } => path.clone(),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(paths, [t.path().join("codex/config.toml"), t.path().join("codex/crabinfer.config.toml")]);
        let printed = codex_plans(&target(), &h, &ConnectOpts::default()).unwrap();
        let Plan::Print(s) = &printed[0] else { panic!() };
        assert!(s.contains("codex --profile crabinfer"));
        assert!(s.contains("wire_api = \"responses\""));
    }

    #[test]
    fn invalid_toml_refused() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        std::fs::create_dir_all(&h.codex_home).unwrap();
        std::fs::write(config_path(&h), "this is = = not toml").unwrap();
        let err = codex_plans(&target(), &h, &ConnectOpts { write: true, ..Default::default() }).unwrap_err();
        assert!(err.contains("not valid TOML"), "{err}");
    }
}
