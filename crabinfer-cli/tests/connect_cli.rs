//! `crabinfer connect` end to end (17-08, OPS-07): the real binary against a
//! live CPU server (tiny fixture, 127.0.0.1, ephemeral port).
//!
//! Safety: every run uses a fresh tempdir T. The child gets `env_clear()`
//! plus only PATH, HOME=$T/home, CLAUDE_CONFIG_DIR=$T/claude,
//! CODEX_HOME=$T/codex, XDG_CONFIG_HOME=$T/xdg and
//! CRABINFER_CONNECT_WRITE_ROOT=$T. The test process environment is never
//! modified. Seeds are synthetic, and the only keys are dummies.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use crabinfer_core::serving::testing::tiny_moe::write_tiny_moe;
use crabinfer_server::{build_state, routes, ServerConfig};
use serde_json::Value;

struct Live {
    url: String,
    model: String,
    ctx: usize,
}

/// One live server per test binary, on its own runtime thread.
fn live() -> &'static Live {
    static L: OnceLock<Live> = OnceLock::new();
    L.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
            rt.block_on(async move {
                let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("connect-fixture-{}", std::process::id()));
                write_tiny_moe(&dir).expect("fixture");
                let cfg = ServerConfig {
                    model_path: dir.to_string_lossy().to_string(),
                    serving: true,
                    cpu: true,
                    workers: 1,
                    enforce_eager: true,
                    block_size: 16,
                    max_num_seqs: 2,
                    max_num_batched_tokens: 256,
                    spec: Some("off".into()),
                    ..ServerConfig::default()
                };
                let st = build_state(&cfg).expect("build_state");
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                tx.send(Live { url: format!("http://{addr}"), model: st.model_id(), ctx: st.max_model_len() }).unwrap();
                axum::serve(listener, routes::create_router(st)).await.unwrap();
            });
        });
        rx.recv().expect("live server")
    })
}

struct Sandbox {
    dir: tempfile::TempDir,
}

impl Sandbox {
    fn new() -> Sandbox {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("home")).unwrap();
        Sandbox { dir }
    }
    fn t(&self) -> PathBuf {
        std::fs::canonicalize(self.dir.path()).unwrap()
    }
    fn p(&self, rel: &str) -> PathBuf {
        self.t().join(rel)
    }
    fn seed(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.p(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }
    /// Run `crabinfer connect <args>` with only the sandbox environment.
    fn run_with_root(&self, args: &[&str], root: &Path) -> Output {
        let t = self.t();
        let out = Command::new(env!("CARGO_BIN_EXE_crabinfer"))
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", t.join("home"))
            .env("CLAUDE_CONFIG_DIR", t.join("claude"))
            .env("CODEX_HOME", t.join("codex"))
            .env("XDG_CONFIG_HOME", t.join("xdg"))
            .env("CRABINFER_CONNECT_WRITE_ROOT", root)
            .arg("connect")
            .args(args)
            .output()
            .expect("run crabinfer");
        paths_guard(&t, &out);
        out
    }
    fn run(&self, args: &[&str]) -> Output {
        self.run_with_root(args, &self.t())
    }
    /// Every file under T with its bytes.
    fn snapshot(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        fn walk(d: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
            for e in std::fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    walk(&p, out);
                } else {
                    out.insert(p.clone(), std::fs::read(&p).unwrap());
                }
            }
        }
        let mut m = BTreeMap::new();
        walk(&self.t(), &mut m);
        m
    }
    fn backups(&self, dir: &str) -> Vec<PathBuf> {
        let d = self.p(dir);
        let mut v: Vec<PathBuf> = std::fs::read_dir(&d)
            .map(|r| r.map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().contains(".crabinfer-bak-")).collect())
            .unwrap_or_default();
        v.sort();
        v
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}
fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// Every path the command reports (wrote/backup/unchanged/refused lines and
/// `(target: ...)`) must lie inside T.
fn paths_guard(t: &Path, o: &Output) {
    let text = stdout(o);
    let mut n = 0;
    for line in text.lines() {
        for prefix in ["wrote: ", "backup: ", "unchanged: ", "refused: "] {
            if let Some(rest) = line.strip_prefix(prefix) {
                let path = rest.split(": ").next().unwrap();
                assert!(Path::new(path).starts_with(t), "{prefix}{path} outside {}", t.display());
                n += 1;
            }
        }
        let mut s = line;
        while let Some(i) = s.find("(target: ") {
            let rest = &s[i + 9..];
            let end = rest.find(')').unwrap();
            assert!(Path::new(&rest[..end]).starts_with(t), "target {} outside {}", &rest[..end], t.display());
            n += 1;
            s = &rest[end..];
        }
    }
    let _ = n;
}

fn json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

// covers: OPS-07
#[test]
fn paths_guard_sees_every_reported_path() {
    let s = Sandbox::new();
    let o = s.run(&["all", "--url", &live().url, "--write"]);
    assert!(o.status.success(), "{}", stderr(&o));
    let text = stdout(&o);
    let wrote: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("wrote: ")).collect();
    // claude dedicated file, opencode.json, codex config + profile.
    assert_eq!(wrote.len(), 4, "{text}");
    for w in wrote {
        assert!(Path::new(w).starts_with(s.t()) && Path::new(w).exists());
    }
}

// covers: OPS-07
#[test]
fn print_writes_nothing() {
    let s = Sandbox::new();
    s.seed("claude/settings.json", r#"{"theme":"dark"}"#);
    s.seed("codex/config.toml", "# c\nmodel = \"x\"\n");
    s.seed("xdg/opencode/opencode.json", r#"{"provider":{}}"#);
    let before = s.snapshot();
    let o = s.run(&["all", "--url", &live().url]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert_eq!(s.snapshot(), before, "print mode changed files");
    let text = stdout(&o);
    assert!(text.contains(&live().model), "{text}");
    assert!(text.contains(&format!("CLAUDE_CODE_MAX_CONTEXT_TOKENS={}", live().ctx)), "{text}");
    assert!(text.contains(&format!("model_context_window = {}", live().ctx)), "{text}");
    assert!(text.contains("Print mode: nothing is written"));
    assert!(!text.contains("wrote: "));
    assert!(text.contains("PNORM-01"), "attribution hint");
}

// covers: OPS-07
#[test]
fn write_claude_dedicated_and_global() {
    let s = Sandbox::new();
    let o = s.run(&["claude-code", "--url", &live().url, "--write"]);
    assert!(o.status.success(), "{}", stderr(&o));
    let dedicated = s.p("xdg/crabinfer/claude-code.settings.json");
    let v = json(&dedicated);
    assert_eq!(v["env"]["ANTHROPIC_MODEL"], live().model.as_str());
    assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], live().url.as_str());
    assert!(v["env"].get("ANTHROPIC_API_KEY").is_none());
    assert!(!s.p("claude/settings.json").exists(), "global settings untouched without --global");

    let seed = r#"{"theme":"dark","env":{"FOO":"1"}}"#;
    let global = s.seed("claude/settings.json", seed);
    let o = s.run(&["claude-code", "--url", &live().url, "--write", "--global"]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(stdout(&o).contains("ALL Claude Code sessions"), "loud note");
    let v = json(&global);
    assert_eq!(v["theme"], "dark");
    assert_eq!(v["env"]["FOO"], "1");
    assert_eq!(v["env"]["CLAUDE_CODE_ATTRIBUTION_HEADER"], "0");
    let b = s.backups("claude");
    assert_eq!(b.len(), 1, "{b:?}");
    assert_eq!(std::fs::read_to_string(&b[0]).unwrap(), seed);
    // A second identical run: no change, no new backup.
    let o = s.run(&["claude-code", "--url", &live().url, "--write", "--global"]);
    assert!(o.status.success());
    assert!(stdout(&o).contains("unchanged: "), "{}", stdout(&o));
    assert_eq!(s.backups("claude").len(), 1);
}

// covers: OPS-07
#[test]
fn write_opencode_v1_v2_jsonc() {
    // V1: other providers and keys kept.
    let s = Sandbox::new();
    let p = s.seed("xdg/opencode/opencode.json", r#"{"theme":"x","model":"other/m","provider":{"other":{"npm":"y"}}}"#);
    let o = s.run(&["opencode", "--url", &live().url, "--write"]);
    assert!(o.status.success(), "{}", stderr(&o));
    let v = json(&p);
    assert_eq!(v["provider"]["other"]["npm"], "y");
    assert_eq!(v["model"], "other/m");
    assert_eq!(v["provider"]["crabinfer"]["options"]["baseURL"], format!("{}/v1", live().url));
    assert_eq!(v["provider"]["crabinfer"]["models"][&live().model]["limit"]["context"], live().ctx);
    assert_eq!(s.backups("xdg/opencode").len(), 1);

    // V2.
    let s = Sandbox::new();
    let p = s.seed("xdg/opencode/opencode.json", r#"{"providers":{"a":{}}}"#);
    let o = s.run(&["opencode", "--url", &live().url, "--write", "--set-default"]);
    assert!(o.status.success(), "{}", stderr(&o));
    let v = json(&p);
    assert_eq!(v["providers"]["crabinfer"]["package"], "@opencode/ai/providers/openai-compatible");
    assert!(v.get("provider").is_none());
    assert_eq!(v["model"], format!("crabinfer/{}", live().model));

    // JSONC: refused, then --force.
    let s = Sandbox::new();
    let text = "{\n  // keep\n  \"theme\": \"x\",\n}\n";
    let p = s.seed("xdg/opencode/opencode.jsonc", text);
    let o = s.run(&["opencode", "--url", &live().url, "--write"]);
    assert_eq!(o.status.code(), Some(1), "{}", stdout(&o));
    assert_eq!(std::fs::read_to_string(&p).unwrap(), text);
    assert!(stdout(&o).contains("refused: "));
    assert!(stdout(&o).contains("\"crabinfer\""), "snippet printed");
    assert!(s.backups("xdg/opencode").is_empty());
    let o = s.run(&["opencode", "--url", &live().url, "--write", "--force"]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(stdout(&o).contains("comments were dropped"));
    let b = s.backups("xdg/opencode");
    assert_eq!(b.len(), 1);
    assert_eq!(std::fs::read_to_string(&b[0]).unwrap(), text);
    assert_eq!(json(&p)["theme"], "x");
}

// covers: OPS-07
#[test]
fn write_codex_preserves() {
    let s = Sandbox::new();
    let seed = "# my settings\nmodel = \"gpt-x\"\n\n[model_providers.other]\nname = \"Other\" # note\n";
    let cfg = s.seed("codex/config.toml", seed);
    let o = s.run(&["codex", "--url", &live().url, "--write"]);
    assert!(o.status.success(), "{}", stderr(&o));
    let out = std::fs::read_to_string(&cfg).unwrap();
    assert!(out.contains("# my settings") && out.contains("# note"), "{out}");
    let v: toml::Value = toml::from_str(&out).unwrap();
    assert_eq!(v["model"].as_str(), Some("gpt-x"));
    assert_eq!(v["model_providers"]["other"]["name"].as_str(), Some("Other"));
    assert_eq!(v["model_providers"]["crabinfer"]["wire_api"].as_str(), Some("responses"));
    assert_eq!(v["model_providers"]["crabinfer"]["base_url"].as_str(), Some(format!("{}/v1", live().url).as_str()));
    let prof: toml::Value = toml::from_str(&std::fs::read_to_string(s.p("codex/crabinfer.config.toml")).unwrap()).unwrap();
    assert_eq!(prof["model"].as_str(), Some(live().model.as_str()));
    assert_eq!(prof["model_provider"].as_str(), Some("crabinfer"));
    assert_eq!(prof["model_context_window"].as_integer(), Some(live().ctx as i64));
    let b = s.backups("codex");
    assert_eq!(b.len(), 1);
    assert_eq!(std::fs::read_to_string(&b[0]).unwrap(), seed);
    // Idempotent.
    let snap = s.snapshot();
    let o = s.run(&["codex", "--url", &live().url, "--write"]);
    assert!(o.status.success());
    assert_eq!(s.snapshot(), snap);
}

// covers: OPS-07
#[test]
fn offline_and_unreachable() {
    let s = Sandbox::new();
    let o = s.run(&["all", "--url", "http://127.0.0.1:9"]);
    assert_eq!(o.status.code(), Some(2), "{}", stderr(&o));
    assert!(stderr(&o).contains("not reachable"), "{}", stderr(&o));
    let o = s.run(&["all", "--url", "http://127.0.0.1:9", "--offline", "--model", "m", "--context", "4096"]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(stdout(&o).contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS=4096"));
    // --offline without --model/--context is a usage error, not a probe.
    let o = s.run(&["codex", "--offline"]);
    assert_eq!(o.status.code(), Some(1));
}

// covers: OPS-07
#[test]
fn write_root_refusal() {
    let s = Sandbox::new();
    let other = s.p("other");
    std::fs::create_dir_all(&other).unwrap();
    let before = s.snapshot();
    let o = s.run_with_root(&["codex", "--url", &live().url, "--write"], &other);
    assert_eq!(o.status.code(), Some(3), "{}{}", stdout(&o), stderr(&o));
    assert!(stderr(&o).contains("CRABINFER_CONNECT_WRITE_ROOT"), "{}", stderr(&o));
    assert_eq!(s.snapshot(), before, "nothing written");
    assert!(!s.p("codex").exists(), "no directories created either");
}
