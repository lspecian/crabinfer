//! `crabinfer run` / `crabinfer chat` for hybrid recurrent models (qwen4exp,
//! 23-10): the in-process serving engine (`crabinfer_server::inproc`)
//! instead of engine.rs, which cannot load them.

use crabinfer_core::chat_template::ReasoningEffort;
use crabinfer_server::inproc::{Event, InProcessChat, InprocParams, Stats};
use crabinfer_server::config::VisionArgs;
use crabinfer_server::types::common::ChatMessage;
use std::io::Write;
use std::path::PathBuf;

/// Whether `model` is a local GGUF file whose arch needs the serving engine.
pub fn is_hybrid_model(model: &str) -> bool {
    let p = std::path::Path::new(model);
    p.is_file()
        && crabinfer_server::gguf_architecture(p).is_some_and(|a| crabinfer_server::is_hybrid_arch(&a))
}

/// `--reasoning-effort` (None: the default, high). Exits on an unknown value.
pub fn parse_effort(v: Option<&str>) -> ReasoningEffort {
    match v {
        None => ReasoningEffort::default(),
        Some(s) => ReasoningEffort::parse(s).unwrap_or_else(|| {
            eprintln!("Error: --reasoning-effort {s:?}: accepted values: {}", ReasoningEffort::ACCEPTED);
            std::process::exit(2);
        }),
    }
}

/// Warn when `--reasoning-effort` was given for a model it does not apply to.
pub fn warn_effort_ignored(v: Option<&str>) {
    if let Some(s) = v {
        eprintln!("Warning: --reasoning-effort {s} is ignored (it applies to Qwen4 models only)");
    }
}

/// `--image` on a model without a vision tower.
pub const IMAGE_NEEDS_VISION: &str = "--image needs a vision model (Qwen4 with mmproj)";

/// Load `model` on the serving engine in this process (Metal unless `cpu`),
/// with `--mmproj` / `--max-image-pixels` from `vision` (23-13).
pub fn load(model: &str, context_length: u32, cpu: bool, vision: &VisionArgs) -> InProcessChat {
    let mut config = crabinfer_server::ServerConfig {
        model_path: model.to_string(),
        cpu,
        context_length,
        max_model_len: Some(context_length as usize),
        // One request at a time: one recurrent state slot is enough.
        max_num_seqs: 1,
        ..crabinfer_server::ServerConfig::default()
    };
    let mut o = crabinfer_server::config::CliOverrides::default();
    vision.apply(&mut o);
    crabinfer_server::config::apply_cli_overrides(&mut config, &o);
    eprintln!("Loading model (serving engine, in-process): {model}");
    match InProcessChat::load(config) {
        Ok(c) => {
            eprintln!(
                "Model: {} ({}, {} backend, loaded in {:.1}s{}{})",
                c.model_id(),
                c.chat_arch(),
                c.backend(),
                c.load_secs(),
                c.gpu_allocated_bytes().map(|b| format!(", GPU {} MB", b >> 20)).unwrap_or_default(),
                if c.vision() { ", vision" } else { "" }
            );
            c
        }
        Err(e) => {
            eprintln!("Failed to load model: {e}");
            std::process::exit(1);
        }
    }
}

/// Prints events: reasoning on stderr (dimmed on a terminal, `[thinking]`
/// otherwise; nothing with `hide_reasoning`), content on stdout. Collects
/// both for chat history.
pub struct Printer {
    hide_reasoning: bool,
    dim: bool,
    in_reasoning: bool,
    pub reasoning: String,
    pub content: String,
}

impl Printer {
    pub fn new(hide_reasoning: bool) -> Self {
        use std::io::IsTerminal;
        Self {
            hide_reasoning,
            dim: std::io::stderr().is_terminal(),
            in_reasoning: false,
            reasoning: String::new(),
            content: String::new(),
        }
    }

    pub fn on_event(&mut self, e: Event) {
        match e {
            Event::Reasoning(t) => {
                self.reasoning.push_str(&t);
                if self.hide_reasoning {
                    return;
                }
                let mut err = std::io::stderr().lock();
                if !self.in_reasoning {
                    self.in_reasoning = true;
                    let _ = write!(err, "{}", if self.dim { "\x1b[2m" } else { "[thinking] " });
                }
                let _ = write!(err, "{t}");
                let _ = err.flush();
            }
            Event::Content(t) => {
                self.end_reasoning();
                self.content.push_str(&t);
                let mut out = std::io::stdout().lock();
                let _ = write!(out, "{t}");
                let _ = out.flush();
            }
            Event::Done(_) => self.end_reasoning(),
        }
    }

    fn end_reasoning(&mut self) {
        if self.in_reasoning {
            self.in_reasoning = false;
            let mut err = std::io::stderr().lock();
            let _ = write!(err, "{}", if self.dim { "\x1b[0m\n" } else { "\n[/thinking]\n" });
            let _ = err.flush();
        }
    }
}

/// The stats line in `cmd_run::print_stats`' format.
pub fn print_stats(chat: &InProcessChat, s: &Stats, short: bool) {
    if short {
        eprintln!("[{} tokens, {:.1} tok/s, TTFT {:.0}ms]", s.completion_tokens, s.decode_tok_s, s.ttft_ms);
        return;
    }
    eprintln!(
        "\n[{} tokens, {:.1} tok/s, TTFT {:.0}ms, total {:.0}ms, peak {} MB, {} backend]",
        s.completion_tokens,
        s.decode_tok_s,
        s.ttft_ms,
        s.total_ms,
        chat.gpu_allocated_bytes().unwrap_or(0) >> 20,
        chat.backend(),
    );
    eprintln!(
        "[prompt {} tokens, load {:.1}s, finish {}]",
        s.prompt_tokens,
        s.load_secs,
        s.finish_reason.unwrap_or("none")
    );
}

/// `crabinfer run` options beyond sampling.
pub struct RunOpts<'a> {
    /// Apply the chat template (implied by `images`).
    pub chat: bool,
    pub effort: ReasoningEffort,
    pub hide_reasoning: bool,
    /// `--image` files, attached before the prompt text.
    pub images: &'a [PathBuf],
    pub vision: &'a VisionArgs,
}

/// `crabinfer run` on the serving engine: a raw completion, or with `chat`
/// (or images) a single user message through the chat template.
#[allow(clippy::too_many_arguments)]
pub fn run(
    model: &str,
    prompt: &str,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    context_length: u32,
    cpu: bool,
    opts: &RunOpts,
) {
    let engine = load(model, context_length, cpu, opts.vision);
    if !opts.images.is_empty() && !engine.vision() {
        eprintln!("Error: {}; no vision tower was loaded (put the mmproj-*.gguf next to the model or pass --mmproj PATH)", IMAGE_NEEDS_VISION);
        std::process::exit(2);
    }
    for p in opts.images {
        match engine.image_info(p) {
            Ok(((w, h), n)) => eprintln!("image attached: {} {w}x{h} -> {n} tokens", p.display()),
            Err(e) => {
                eprintln!("Error: --image {}: {e}", p.display());
                std::process::exit(2);
            }
        }
    }
    let params = InprocParams { max_tokens: max_tokens as usize, temperature, top_p, reasoning: opts.effort };
    let mut printer = Printer::new(opts.hide_reasoning);
    let res = if opts.chat || !opts.images.is_empty() {
        let msgs = [InProcessChat::message("user", prompt)];
        let images = if opts.images.is_empty() { vec![] } else { vec![opts.images.to_vec()] };
        engine.stream_chat_with_images(&msgs, &images, &params, |e| printer.on_event(e))
    } else {
        engine.stream_completion(prompt, &params, |e| printer.on_event(e))
    };
    match res {
        Ok(stats) => {
            println!();
            print_stats(&engine, &stats, false);
        }
        Err(e) => {
            eprintln!("\nGeneration failed: {e}");
            std::process::exit(1);
        }
    }
}

/// `crabinfer chat` REPL on the serving engine. The assistant history keeps
/// each turn's reasoning (`reasoning_content`), which the qwen4 template
/// renders for earlier turns.
pub fn chat_repl(
    model: &str,
    max_tokens: u32,
    temperature: f32,
    context_length: u32,
    cpu: bool,
    effort: ReasoningEffort,
    hide_reasoning: bool,
    vision: &VisionArgs,
) {
    let engine = load(model, context_length, cpu, vision);
    let params = InprocParams { max_tokens: max_tokens as usize, temperature, top_p: 0.9, reasoning: effort };
    eprintln!();
    eprintln!(
        "Reasoning effort: {}. Type a message to chat. Commands: /help, /reset, /quit{}",
        effort.as_str(),
        if engine.vision() { ", /image PATH" } else { "" }
    );
    eprintln!();

    let mut rl = match rustyline::DefaultEditor::new() {
        Ok(rl) => rl,
        Err(e) => {
            eprintln!("Failed to initialize line editor: {e}");
            std::process::exit(1);
        }
    };
    let mut history: Vec<ChatMessage> = Vec::new();
    // Image files of each history message (re-sent every turn: the template renders them).
    let mut history_images: Vec<Vec<PathBuf>> = Vec::new();
    // `/image PATH` files waiting for the next user message.
    let mut pending: Vec<PathBuf> = Vec::new();
    loop {
        let input = match rl.readline(">>> ") {
            Ok(line) => line,
            Err(rustyline::error::ReadlineError::Interrupted | rustyline::error::ReadlineError::Eof) => break,
            Err(e) => {
                eprintln!("Input error: {e}");
                break;
            }
        };
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/quit" | "/exit" => break,
            "/reset" => {
                history.clear();
                history_images.clear();
                pending.clear();
                eprintln!("[Conversation reset]");
                continue;
            }
            "/help" => {
                eprintln!("Commands:");
                eprintln!("  /image PATH — Attach an image (png, jpeg, webp) to the next message");
                eprintln!("  /reset  — Clear conversation history");
                eprintln!("  /quit   — Exit chat");
                eprintln!("  /exit   — Exit chat");
                eprintln!("  /help   — Show this help");
                continue;
            }
            _ => {}
        }
        if let Some(arg) = image_command(trimmed) {
            let _ = rl.add_history_entry(trimmed);
            match attach_image(&engine, arg) {
                Ok(p) => pending.push(p),
                Err(e) => eprintln!("{e}"),
            }
            continue;
        }
        let _ = rl.add_history_entry(trimmed);
        history.push(InProcessChat::message("user", trimmed));
        history_images.push(std::mem::take(&mut pending));

        let mut printer = Printer::new(hide_reasoning);
        match engine.stream_chat_with_images(&history, &history_images, &params, |e| printer.on_event(e)) {
            Ok(stats) => {
                println!();
                print_stats(&engine, &stats, true);
            }
            Err(e) => eprintln!("\nGeneration error: {e}"),
        }
        eprintln!();
        if !printer.content.is_empty() || !printer.reasoning.is_empty() {
            let mut m = InProcessChat::message("assistant", &printer.content);
            m.reasoning_content = Some(printer.reasoning).filter(|r| !r.is_empty());
            history.push(m);
            history_images.push(Vec::new());
        }
    }
}

/// The argument of a `/image PATH` command (None for anything else).
fn image_command(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("/image")?;
    (rest.is_empty() || rest.starts_with(char::is_whitespace)).then(|| rest.trim())
}

/// Check and describe a `/image` file: "image attached: WxH -> N tokens".
fn attach_image(engine: &InProcessChat, arg: &str) -> Result<PathBuf, String> {
    if arg.is_empty() {
        return Err("usage: /image PATH".into());
    }
    if !engine.vision() {
        return Err(format!("{IMAGE_NEEDS_VISION}: no vision tower was loaded (mmproj-*.gguf next to the model, or --mmproj PATH)"));
    }
    let p = PathBuf::from(shellexpand_home(arg));
    let ((w, h), n) = engine.image_info(&p).map_err(|e| format!("/image {arg}: {e}"))?;
    eprintln!("image attached: {w}x{h} -> {n} tokens");
    Ok(p)
}

/// `~/x` -> `$HOME/x` (the REPL gets raw text, not a shell word).
fn shellexpand_home(s: &str) -> String {
    match (s.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(home)) => format!("{home}/{rest}"),
        _ => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_flag_parses_like_the_server() {
        assert_eq!(parse_effort(None), ReasoningEffort::High);
        assert_eq!(parse_effort(Some("off")), ReasoningEffort::Off);
        assert_eq!(parse_effort(Some("none")), ReasoningEffort::Off);
        assert_eq!(parse_effort(Some("LOW")), ReasoningEffort::Low);
        assert_eq!(parse_effort(Some("medium")), ReasoningEffort::High);
    }

    #[test]
    fn image_command_parses() {
        assert_eq!(image_command("/image a.png"), Some("a.png"));
        assert_eq!(image_command("/image   ~/x y.jpg "), Some("~/x y.jpg"));
        assert_eq!(image_command("/image"), Some(""));
        assert_eq!(image_command("/images"), None);
        assert_eq!(image_command("describe /image x"), None);
    }

    #[test]
    fn hybrid_detection_reads_the_gguf_header() {
        use crabinfer_core::serving::testing::tiny_qwen4_gguf::{write_tiny_qwen4_gguf, TinyQwen4Params};
        let d = tempfile::tempdir().unwrap();
        let spec = write_tiny_qwen4_gguf(d.path(), &TinyQwen4Params::dense_f32()).unwrap();
        assert!(is_hybrid_model(&spec.gguf_path.to_string_lossy()));
        assert!(!is_hybrid_model(&spec.tokenizer_path.to_string_lossy()));
        assert!(!is_hybrid_model(&d.path().to_string_lossy()));
        assert!(!is_hybrid_model("/nonexistent/model.gguf"));
    }
}
