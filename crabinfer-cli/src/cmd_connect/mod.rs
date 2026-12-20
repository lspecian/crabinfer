//! `crabinfer connect` (17-08, OPS-07): point Claude Code, OpenCode or Codex
//! CLI at the local CrabInfer server.
//!
//! Default: print the setup and write nothing. `--write`: write it, always
//! through [`fsutil::backup_then_atomic_write`] (timestamped backup, atomic,
//! idempotent, mode kept) and editing only keys CrabInfer owns.
//!
//! Paths come from `$HOME`, `$CLAUDE_CONFIG_DIR`, `$CODEX_HOME` and
//! `$XDG_CONFIG_HOME`. When `CRABINFER_CONNECT_WRITE_ROOT` is set, nothing
//! outside it is written (exit 3).
//!
//! Exit codes: 0 ok, 1 refused (e.g. a JSONC file without --force) or a
//! config error, 2 server not reachable, 3 write outside the write root.

pub mod claude;
pub mod codex;
pub mod fsutil;
pub mod opencode;

use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Args, ValueEnum};

/// Default auth token written for clients (the server has no API key).
pub const DUMMY_TOKEN: &str = "crabinfer-local";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Client {
    ClaudeCode,
    Opencode,
    Codex,
    All,
}

#[derive(Debug, Clone, Args)]
pub struct ConnectArgs {
    /// Client to configure
    #[arg(value_enum)]
    pub client: Client,
    /// Server base URL (no /v1)
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    pub url: String,
    /// Model id (default: the server's first model from /v1/models)
    #[arg(long)]
    pub model: Option<String>,
    /// Context window in tokens (default: the server's max_model_len)
    #[arg(long)]
    pub context: Option<usize>,
    /// Do not contact the server (needs --model and --context)
    #[arg(long)]
    pub offline: bool,
    /// Write the configuration (default: print only, write nothing)
    #[arg(long)]
    pub write: bool,
    /// Claude Code: merge into the global settings.json instead of a dedicated file
    #[arg(long)]
    pub global: bool,
    /// Also make CrabInfer the client's default model/provider
    #[arg(long)]
    pub set_default: bool,
    /// OpenCode: rewrite a JSONC file (comments are dropped; a backup is kept)
    #[arg(long)]
    pub force: bool,
}

/// Options the generators see.
#[derive(Debug, Clone, Default)]
pub struct ConnectOpts {
    pub write: bool,
    pub global: bool,
    pub set_default: bool,
    pub force: bool,
}

/// Where client configs live (resolved once; generators never read the env).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Homes {
    pub home: PathBuf,
    /// `$CLAUDE_CONFIG_DIR` or `$HOME/.claude`
    pub claude_dir: PathBuf,
    /// `$CODEX_HOME` or `$HOME/.codex`
    pub codex_home: PathBuf,
    /// `$XDG_CONFIG_HOME` or `$HOME/.config`
    pub xdg_config: PathBuf,
    /// `$CRABINFER_CONNECT_WRITE_ROOT`: refuse writes outside it.
    pub write_root: Option<PathBuf>,
}

impl Homes {
    /// Resolve from an env lookup (tests pass a closure; the process env is never mutated).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Homes, String> {
        let nonempty = |k: &str| get(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = match nonempty("HOME") {
            Some(h) => h,
            None => dirs::home_dir().ok_or("cannot determine the home directory: set HOME")?,
        };
        Ok(Homes {
            claude_dir: nonempty("CLAUDE_CONFIG_DIR").unwrap_or_else(|| home.join(".claude")),
            codex_home: nonempty("CODEX_HOME").unwrap_or_else(|| home.join(".codex")),
            xdg_config: nonempty("XDG_CONFIG_HOME").unwrap_or_else(|| home.join(".config")),
            write_root: nonempty("CRABINFER_CONNECT_WRITE_ROOT"),
            home,
        })
    }

    pub fn from_env() -> Result<Homes, String> {
        Homes::from_lookup(|k| std::env::var(k).ok())
    }

    /// For tests: every path under `root`, write root = `root`.
    pub fn under(root: &Path) -> Homes {
        Homes {
            home: root.join("home"),
            claude_dir: root.join("claude"),
            codex_home: root.join("codex"),
            xdg_config: root.join("xdg"),
            write_root: Some(root.to_path_buf()),
        }
    }
}

/// What the clients are pointed at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// Base URL without `/v1`, no trailing slash.
    pub base_url: String,
    pub model: String,
    pub context: usize,
    /// Suggested max output: min(8192, context / 4).
    pub output_limit: usize,
}

impl Target {
    pub fn new(base_url: &str, model: &str, context: usize) -> Target {
        let base = base_url.trim_end_matches('/');
        let base = base.strip_suffix("/v1").unwrap_or(base).to_string();
        Target { base_url: base, model: model.to_string(), context, output_limit: (context / 4).clamp(1, 8192) }
    }
    pub fn v1_url(&self) -> String {
        format!("{}/v1", self.base_url)
    }
}

/// One step of a client's setup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Plan {
    /// Text for the user (snippets, commands, hints).
    Print(String),
    /// A file to write (only produced with --write).
    Write { path: PathBuf, new_contents: String, note: Option<String> },
    /// The file cannot be edited safely; the snippet to apply by hand.
    Refused { path: PathBuf, reason: String, snippet: String },
}

/// GET /health and /v1/models: (first model id, max_model_len).
pub fn probe(url: &str) -> Result<(String, Option<usize>), String> {
    let base = Target::new(url, "", 0).base_url;
    let unreachable = |e: &dyn std::fmt::Display| {
        format!("server not reachable at {base} ({e}); start it or pass --offline --model ID --context N")
    };
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(3))
        .no_proxy()
        .build()
        .map_err(|e| e.to_string())?;
    let health = client.get(format!("{base}/health")).send().map_err(|e| unreachable(&e))?;
    if !health.status().is_success() {
        return Err(unreachable(&format!("GET /health returned {}", health.status())));
    }
    let models: serde_json::Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| unreachable(&e))?
        .json()
        .map_err(|e| format!("bad /v1/models response from {base}: {e}"))?;
    let first = models["data"].get(0).ok_or_else(|| format!("{base}/v1/models lists no model"))?;
    let id = first["id"].as_str().ok_or_else(|| format!("{base}/v1/models: model without id"))?.to_string();
    let ctx = first["max_model_len"].as_u64().map(|n| n as usize);
    Ok((id, ctx))
}

/// Resolve the target from the server (or flags with --offline).
fn resolve_target(args: &ConnectArgs) -> Result<Target, (i32, String)> {
    if args.offline {
        let model = args.model.clone().ok_or((1, "--offline needs --model ID".to_string()))?;
        let ctx = args.context.ok_or((1, "--offline needs --context N".to_string()))?;
        return Ok(Target::new(&args.url, &model, ctx));
    }
    let (id, ctx) = probe(&args.url).map_err(|e| (2, e))?;
    let model = args.model.clone().unwrap_or(id);
    let ctx = args
        .context
        .or(ctx)
        .ok_or((1, "the server did not report max_model_len; pass --context N".to_string()))?;
    Ok(Target::new(&args.url, &model, ctx))
}

pub fn plans_for(client: Client, t: &Target, h: &Homes, opts: &ConnectOpts) -> Result<Vec<(&'static str, Vec<Plan>)>, String> {
    let mut out = Vec::new();
    if matches!(client, Client::ClaudeCode | Client::All) {
        out.push(("Claude Code", claude::claude_plans(t, h, opts)?));
    }
    if matches!(client, Client::Opencode | Client::All) {
        out.push(("OpenCode", opencode::opencode_plans(t, h, opts)?));
    }
    if matches!(client, Client::Codex | Client::All) {
        out.push(("Codex CLI", codex::codex_plans(t, h, opts)?));
    }
    Ok(out)
}

/// Run the subcommand; returns the process exit code.
pub fn run(args: ConnectArgs) -> i32 {
    let homes = match Homes::from_env() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    run_with(args, &homes)
}

pub fn run_with(args: ConnectArgs, homes: &Homes) -> i32 {
    let target = match resolve_target(&args) {
        Ok(t) => t,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            return code;
        }
    };
    let opts = ConnectOpts { write: args.write, global: args.global, set_default: args.set_default, force: args.force };
    let groups = match plans_for(args.client, &target, homes, &opts) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    println!("CrabInfer server: {} (model {}, context {})", target.base_url, target.model, target.context);
    if !opts.write {
        println!("Print mode: nothing is written. Re-run with --write to apply.");
    }
    let root = homes.write_root.as_deref();
    let mut code = 0;
    for (name, plans) in groups {
        println!("\n== {name} ==");
        for plan in plans {
            match plan {
                Plan::Print(s) => println!("{s}"),
                Plan::Refused { path, reason, snippet } => {
                    println!("refused: {}: {reason}", path.display());
                    println!("Add this by hand:\n{snippet}");
                    code = code.max(1);
                }
                Plan::Write { path, new_contents, note } => {
                    match fsutil::backup_then_atomic_write(&path, &new_contents, root) {
                        Ok(out) => {
                            if let Some(b) = &out.backup {
                                println!("backup: {}", b.display());
                            }
                            if out.changed {
                                println!("wrote: {}", out.written.display());
                            } else {
                                println!("unchanged: {}", out.written.display());
                            }
                            if let Some(n) = note {
                                println!("{n}");
                            }
                        }
                        Err(fsutil::WriteError::OutsideRoot(m)) => {
                            eprintln!("error: {m}");
                            return 3;
                        }
                        Err(fsutil::WriteError::Io(m)) => {
                            eprintln!("error: {m}");
                            return 1;
                        }
                    }
                }
            }
        }
    }
    code
}

/// `serde_json` pretty output with a trailing newline (2-space indent).
pub(crate) fn json_pretty(v: &serde_json::Value) -> String {
    let mut s = serde_json::to_string_pretty(v).expect("serializable");
    s.push('\n');
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn homes_from_lookup_defaults_and_overrides() {
        let env: HashMap<&str, &str> = [("HOME", "/h")].into();
        let h = Homes::from_lookup(|k| env.get(k).map(|s| s.to_string())).unwrap();
        assert_eq!(h.claude_dir, PathBuf::from("/h/.claude"));
        assert_eq!(h.codex_home, PathBuf::from("/h/.codex"));
        assert_eq!(h.xdg_config, PathBuf::from("/h/.config"));
        assert_eq!(h.write_root, None);
        let env: HashMap<&str, &str> = [
            ("HOME", "/h"),
            ("CLAUDE_CONFIG_DIR", "/c"),
            ("CODEX_HOME", "/x"),
            ("XDG_CONFIG_HOME", "/g"),
            ("CRABINFER_CONNECT_WRITE_ROOT", "/r"),
        ]
        .into();
        let h = Homes::from_lookup(|k| env.get(k).map(|s| s.to_string())).unwrap();
        assert_eq!(
            (h.claude_dir, h.codex_home, h.xdg_config, h.write_root),
            (PathBuf::from("/c"), PathBuf::from("/x"), PathBuf::from("/g"), Some(PathBuf::from("/r")))
        );
        // Empty values count as unset.
        let env: HashMap<&str, &str> = [("HOME", "/h"), ("CODEX_HOME", "")].into();
        assert_eq!(Homes::from_lookup(|k| env.get(k).map(|s| s.to_string())).unwrap().codex_home, PathBuf::from("/h/.codex"));
    }

    #[test]
    fn target_normalizes_url_and_limits() {
        let t = Target::new("http://127.0.0.1:8080/v1/", "m", 32768);
        assert_eq!(t.base_url, "http://127.0.0.1:8080");
        assert_eq!(t.v1_url(), "http://127.0.0.1:8080/v1");
        assert_eq!(t.output_limit, 8192);
        assert_eq!(Target::new("http://x:1", "m", 4096).output_limit, 1024);
    }

    #[test]
    fn under_tempdir_paths_all_inside() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        for p in [&h.home, &h.claude_dir, &h.codex_home, &h.xdg_config] {
            assert!(p.starts_with(t.path()));
        }
        let target = Target::new("http://127.0.0.1:8080", "m", 4096);
        let opts = ConnectOpts { write: true, global: true, set_default: true, force: true };
        for (_, plans) in plans_for(Client::All, &target, &h, &opts).unwrap() {
            for p in plans {
                if let Plan::Write { path, .. } | Plan::Refused { path, .. } = p {
                    assert!(path.starts_with(t.path()), "{}", path.display());
                }
            }
        }
    }

    #[test]
    fn print_mode_produces_no_writes() {
        let t = tempfile::tempdir().unwrap();
        let h = Homes::under(t.path());
        let target = Target::new("http://127.0.0.1:8080", "m", 4096);
        for (_, plans) in plans_for(Client::All, &target, &h, &ConnectOpts::default()).unwrap() {
            assert!(plans.iter().all(|p| matches!(p, Plan::Print(_))), "{plans:?}");
        }
    }
}
