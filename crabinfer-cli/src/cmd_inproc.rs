//! `crabinfer run` / `crabinfer chat` for hybrid recurrent models (qwen4exp,
//! 23-10): the in-process serving engine (`crabinfer_server::inproc`)
//! instead of engine.rs, which cannot load them.

use crabinfer_core::chat_template::ReasoningEffort;
use crabinfer_server::inproc::{Event, InProcessChat, InprocParams, Stats};
use crabinfer_server::types::common::ChatMessage;
use std::io::Write;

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

/// Load `model` on the serving engine in this process (Metal unless `cpu`).
pub fn load(model: &str, context_length: u32, cpu: bool) -> InProcessChat {
    let config = crabinfer_server::ServerConfig {
        model_path: model.to_string(),
        cpu,
        context_length,
        max_model_len: Some(context_length as usize),
        // One request at a time: one recurrent state slot is enough.
        max_num_seqs: 1,
        ..crabinfer_server::ServerConfig::default()
    };
    eprintln!("Loading model (serving engine, in-process): {model}");
    match InProcessChat::load(config) {
        Ok(c) => {
            eprintln!(
                "Model: {} ({}, {} backend, loaded in {:.1}s{})",
                c.model_id(),
                c.chat_arch(),
                c.backend(),
                c.load_secs(),
                c.gpu_allocated_bytes().map(|b| format!(", GPU {} MB", b >> 20)).unwrap_or_default()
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

/// `crabinfer run` on the serving engine: a raw completion, or with `chat`
/// a single user message through the chat template.
#[allow(clippy::too_many_arguments)]
pub fn run(
    model: &str,
    prompt: &str,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    context_length: u32,
    cpu: bool,
    chat: bool,
    effort: ReasoningEffort,
    hide_reasoning: bool,
) {
    let engine = load(model, context_length, cpu);
    let params = InprocParams { max_tokens: max_tokens as usize, temperature, top_p, reasoning: effort };
    let mut printer = Printer::new(hide_reasoning);
    let res = if chat {
        let msgs = [InProcessChat::message("user", prompt)];
        engine.stream_chat(&msgs, &params, |e| printer.on_event(e))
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
) {
    let engine = load(model, context_length, cpu);
    let params = InprocParams { max_tokens: max_tokens as usize, temperature, top_p: 0.9, reasoning: effort };
    eprintln!();
    eprintln!("Reasoning effort: {}. Type a message to chat. Commands: /help, /reset, /quit", effort.as_str());
    eprintln!();

    let mut rl = match rustyline::DefaultEditor::new() {
        Ok(rl) => rl,
        Err(e) => {
            eprintln!("Failed to initialize line editor: {e}");
            std::process::exit(1);
        }
    };
    let mut history: Vec<ChatMessage> = Vec::new();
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
                eprintln!("[Conversation reset]");
                continue;
            }
            "/help" => {
                eprintln!("Commands:");
                eprintln!("  /reset  — Clear conversation history");
                eprintln!("  /quit   — Exit chat");
                eprintln!("  /exit   — Exit chat");
                eprintln!("  /help   — Show this help");
                continue;
            }
            _ => {}
        }
        let _ = rl.add_history_entry(trimmed);
        history.push(InProcessChat::message("user", trimmed));

        let mut printer = Printer::new(hide_reasoning);
        match engine.stream_chat(&history, &params, |e| printer.on_event(e)) {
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
        }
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
