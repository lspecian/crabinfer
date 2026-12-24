//! In-process chat on the serving engine (23-10, QWN4-04).
//!
//! `crabinfer run` / `crabinfer chat` use `engine.rs`, which cannot load a
//! hybrid recurrent model (qwen4exp) and must not learn to (iOS UniFFI uses
//! it). For those models the CLI loads the same serving engine `serve` does
//! and streams through it here, with no HTTP in between.
//!
//! Nothing is duplicated from the server: the config goes through
//! [`crate::resolve_hybrid_serving`] and [`crate::build_state`] (so the
//! 23-08 overrides, refusals, state reserve and memory sizing apply), the
//! prompt through `generation::prepare_messages` + `build_prompt_with` (the
//! qwen4 piece encoder), text through `IncrementalDecoder`, and the
//! reasoning split through the 23-09 `ReasoningStream`.

use std::sync::Arc;
use std::time::Instant;

use crabinfer_core::chat_template::ReasoningEffort;
use crabinfer_core::serving::sequence::{FinishReason, SamplingParams};

use crate::engine_slot::EngineLease;
use crabinfer_core::serving::models::MultimodalInput;
use std::path::PathBuf;

use crate::routes::generation::{self, ImageSource, IncrementalDecoder, ReasoningDelta, ReasoningStream};
use crate::state::AppState;
use crate::types::common::{ChatMessage, MessageContent};
use crate::types::openai::{ContentPart, ImageUrl};
use crate::ServerConfig;

/// Sampling settings of one in-process request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InprocParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// Reasoning effort (qwen4 family only; other families ignore it).
    pub reasoning: ReasoningEffort,
}

impl Default for InprocParams {
    fn default() -> Self {
        Self { max_tokens: 256, temperature: 0.7, top_p: 0.9, reasoning: ReasoningEffort::default() }
    }
}

/// Numbers of one finished request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stats {
    /// Image tokens included.
    pub prompt_tokens: usize,
    /// Expanded `<|image_pad|>` tokens of the prompt (23-13).
    pub image_tokens: usize,
    pub completion_tokens: usize,
    /// Submit to first generated token.
    pub ttft_ms: f64,
    /// (completion_tokens - 1) / (last token time - first token time); 0 with < 2 tokens.
    pub decode_tok_s: f64,
    /// Submit to last token.
    pub total_ms: f64,
    /// Model load time of this [`InProcessChat`].
    pub load_secs: f64,
    /// OpenAI finish reason (`stop`, `length`, ...); None if the stream closed without one.
    pub finish_reason: Option<&'static str>,
    /// Generated token ids, in order (the final EOS included when the engine reports it).
    pub token_ids: Vec<u32>,
}

/// A streamed piece of a reply.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Text before `</think>` (thinking prompts of the qwen4 family only).
    Reasoning(String),
    /// Reply text.
    Content(String),
    /// The request finished.
    Done(Stats),
}

/// A model loaded in this process on the serving engine.
pub struct InProcessChat {
    state: Arc<AppState>,
    load_secs: f64,
}

impl InProcessChat {
    /// Resolve `config` like `crabinfer serve` (hybrid overrides, serving
    /// implied, refused flags fail before the load) and load it eagerly.
    /// Blocking. HF repo ids are downloaded first on a private runtime.
    pub fn load(mut config: ServerConfig) -> Result<Self, String> {
        // One eager load for the life of the process (no lazy start, no idle unload).
        config.lazy = false;
        config.idle_unload_secs = None;
        crate::resolve_hybrid_serving(&mut config)?;
        // In-process always means the serving engine (the legacy engine is engine.rs).
        config.serving = true;
        if crabinfer_core::serving::hub_download::is_hf_repo_id(&config.model_path) {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("runtime: {e}"))?;
            rt.block_on(crate::resolve_model_source(&mut config))?;
        }
        let t0 = Instant::now();
        let state = crate::build_state(&config).map_err(|e| e.to_string())?;
        Ok(Self { state, load_secs: t0.elapsed().as_secs_f64() })
    }

    /// Seconds [`InProcessChat::load`] spent in `build_state`.
    pub fn load_secs(&self) -> f64 {
        self.load_secs
    }

    pub fn model_id(&self) -> String {
        self.state.model_id()
    }

    /// Chat template family in use (`--chat-template` override first).
    pub fn chat_arch(&self) -> String {
        crate::routes::openai::resolve_architecture(&self.state)
    }

    /// Whether the model renders with the qwen4 family (reasoning effort applies).
    pub fn is_qwen4(&self) -> bool {
        crate::chat_template::is_qwen4(&self.chat_arch())
    }

    /// Live GPU allocation (Metal `currentAllocatedSize`); None off Metal.
    pub fn gpu_allocated_bytes(&self) -> Option<usize> {
        let slot = self.state.slot.as_ref()?;
        slot.peek(|e| crabinfer_core::serving::gpu_memory::device_allocated_bytes(&e.device)).flatten()
    }

    /// `Metal`, `CUDA` or `CPU`.
    pub fn backend(&self) -> &'static str {
        let dev = self.state.slot.as_ref().and_then(|s| s.peek(|e| e.device.clone()));
        match dev {
            Some(d) if d.is_metal() => "Metal",
            Some(d) if d.is_cuda() => "CUDA",
            _ => "CPU",
        }
    }

    /// The shared server state (for tests and diagnostics).
    pub fn state(&self) -> &Arc<AppState> {
        &self.state
    }

    /// A text-only chat message (helper for callers without the server types at hand).
    pub fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(MessageContent::Text(content.to_string())),
            tool_call_id: None,
            tool_calls: None,
            name: None,
            reasoning_content: None,
        }
    }

    /// Template `messages` (the same prompt `/v1/chat/completions` builds)
    /// and stream the reply. For a qwen4 prompt that ends in an open `<think>`
    /// (every effort but off), text before `</think>` arrives as
    /// [`Event::Reasoning`], the rest as [`Event::Content`]. Ends with
    /// [`Event::Done`], whose stats are also returned.
    pub fn stream_chat(
        &self,
        messages: &[ChatMessage],
        params: &InprocParams,
        on_event: impl FnMut(Event),
    ) -> Result<Stats, String> {
        self.stream_chat_with_images(messages, &[], params, on_event)
    }

    /// [`stream_chat`](Self::stream_chat) with image files: `images[i]` are
    /// attached to `messages[i]` before its text (as the reference request
    /// puts the image part first). `images` is empty or one entry per
    /// message. The files go through the server's image path (decode,
    /// `--max-image-pixels` resize, pad expansion); `image_url` parts already
    /// in a message are kept (after the files).
    pub fn stream_chat_with_images(
        &self,
        messages: &[ChatMessage],
        images: &[Vec<PathBuf>],
        params: &InprocParams,
        mut on_event: impl FnMut(Event),
    ) -> Result<Stats, String> {
        if !images.is_empty() && images.len() != messages.len() {
            return Err(format!("{} image lists for {} messages", images.len(), messages.len()));
        }
        let mut msgs = Vec::with_capacity(messages.len());
        let mut sources = Vec::new();
        for (i, m) in messages.iter().enumerate() {
            let files = images.get(i).map(Vec::as_slice).unwrap_or(&[]);
            sources.extend(files.iter().cloned().map(ImageSource::File));
            sources.extend(m.image_urls().into_iter().map(|u| ImageSource::Url(u.url.clone())));
            if files.is_empty() {
                msgs.push(m.clone());
                continue;
            }
            let mut parts: Vec<ContentPart> = files
                .iter()
                .map(|p| ContentPart::ImageUrl { image_url: ImageUrl { url: format!("file:{}", p.display()), detail: "auto".into() } })
                .collect();
            match &m.content {
                Some(MessageContent::Text(t)) => parts.push(ContentPart::Text { text: t.clone() }),
                Some(MessageContent::Parts(ps)) => parts.extend(ps.iter().cloned()),
                None => {}
            }
            msgs.push(ChatMessage { content: Some(MessageContent::Parts(parts)), ..m.clone() });
        }
        let lease = self.lease()?;
        let qwen4 = self.is_qwen4();
        let effort = if qwen4 { params.reasoning } else { ReasoningEffort::default() };
        let msgs = generation::prepare_messages(&msgs, &None, &None, &None);
        let built =
            generation::build_prompt_images(&self.state, &lease.pool, &msgs, effort, &sources).map_err(|e| e.message)?;
        let splitter = (qwen4 && effort.thinks())
            .then(|| ReasoningStream::new(lease.pool.tokenizer().token_to_id(generation::THINK_END)));
        let sp = generation::sampling_params(params.temperature, params.top_p, params.max_tokens, None, "", built.pin_prefix_tokens);
        self.drive(lease, built.tokens, built.multimodal, sp, splitter, &mut on_event)
    }

    /// Whether the model accepts images (a vision tower is loaded).
    pub fn vision(&self) -> bool {
        self.state.features().vision
    }

    /// Size of an image file and its token count under this model's
    /// `--max-image-pixels`: `((width, height), image tokens)`.
    pub fn image_info(&self, path: &std::path::Path) -> Result<((usize, usize), usize), String> {
        use crabinfer_core::serving::models::qwen4_vision;
        let img = qwen4_vision::load_image_file(path).map_err(|e| e.to_string())?;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let (_, grid) = qwen4_vision::target_size(h, w, self.state.max_image_pixels()).map_err(|e| e.to_string())?;
        Ok(((w, h), qwen4_vision::n_image_tokens(grid)))
    }

    /// Stream a raw completion of `prompt` (no chat template; all text is
    /// [`Event::Content`]).
    pub fn stream_completion(&self, prompt: &str, params: &InprocParams, mut on_event: impl FnMut(Event)) -> Result<Stats, String> {
        let lease = self.lease()?;
        let tokens = lease.pool.encode(prompt).map_err(|e| format!("tokenization failed: {e}"))?;
        let sp = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            max_tokens: params.max_tokens,
            ..SamplingParams::default()
        };
        self.drive(lease, tokens, None, sp, None, &mut on_event)
    }

    fn lease(&self) -> Result<EngineLease, String> {
        let slot = self.state.slot.as_ref().ok_or("in-process chat needs the serving engine")?;
        slot.try_admit().ok_or_else(|| "the serving engine is not ready".to_string())
    }

    fn drive(
        &self,
        lease: EngineLease,
        prompt: Vec<u32>,
        multimodal: Option<Arc<MultimodalInput>>,
        sp: SamplingParams,
        splitter: Option<ReasoningStream>,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Stats, String> {
        let prompt_tokens = prompt.len();
        let image_tokens = multimodal.as_ref().map_or(0, |m| m.images.iter().map(|i| i.n_tokens).sum());
        let start = Instant::now();
        let mut rx = lease.pool.submit_with_multimodal(prompt, sp, multimodal).map_err(|e| e.to_string())?;
        let detok = lease.detokenizer();
        let decode = |ids: &[u32]| detok.decode(ids).unwrap_or_default();
        let end_id = splitter.as_ref().and_then(|_| lease.pool.tokenizer().token_to_id(generation::THINK_END));
        let mut router = TokenRouter { splitter, end_id };

        let mut dec = IncrementalDecoder::default();
        let mut stats = Stats { prompt_tokens, image_tokens, load_secs: self.load_secs, ..Stats::default() };
        let (mut first, mut last) = (None::<Instant>, None::<Instant>);
        // Blocking receive: the CLI is sync and the engine runs on its own threads.
        while let Some(tok) = rx.blocking_recv() {
            let now = Instant::now();
            if tok.finish_reason == Some(FinishReason::Error) {
                return Err(match tok.error {
                    Some(r) => format!("inference failed: {r}"),
                    None => "inference failed: model forward pass error (see the log)".into(),
                });
            }
            first.get_or_insert(now);
            last = Some(now);
            stats.token_ids.push(tok.token_id);
            let text = dec.push(tok.token_id, decode);
            router.token(tok.token_id, &text, on_event);
            if let Some(r) = tok.finish_reason {
                stats.finish_reason = Some(crate::routes::openai::finish_reason_to_openai(r));
                break;
            }
        }
        drop(rx);
        router.finish(&dec.finish(decode), on_event);
        drop(lease);

        stats.completion_tokens = stats.token_ids.len();
        if let (Some(f), Some(l)) = (first, last) {
            stats.ttft_ms = (f - start).as_secs_f64() * 1e3;
            stats.total_ms = (l - start).as_secs_f64() * 1e3;
            let span = (l - f).as_secs_f64();
            if stats.completion_tokens > 1 && span > 0.0 {
                stats.decode_tok_s = (stats.completion_tokens - 1) as f64 / span;
            }
        }
        on_event(Event::Done(stats.clone()));
        Ok(stats)
    }
}

/// Routes decoded text to [`Event::Reasoning`] / [`Event::Content`]: through
/// the 23-09 [`ReasoningStream`] for a thinking prompt, else all content.
struct TokenRouter {
    splitter: Option<ReasoningStream>,
    /// Id of `</think>` (thinking prompts only).
    end_id: Option<u32>,
}

/// Any id that is not `</think>`: text released for earlier tokens.
const NOT_END: u32 = u32::MAX;

impl TokenRouter {
    /// One generated token and the text the incremental decoder released for it.
    fn token(&mut self, id: u32, text: &str, on_event: &mut dyn FnMut(Event)) {
        if self.end_id == Some(id) {
            // Text the decoder releases at the tag (decode skips the tag
            // itself) belongs to earlier tokens: reasoning first, then the tag.
            if !text.is_empty() {
                self.push(NOT_END, text, on_event);
            }
            self.push(id, "", on_event);
        } else {
            self.push(id, text, on_event);
        }
    }

    /// End of stream: the decoder's held tail, then the splitter's held reasoning.
    fn finish(&mut self, tail: &str, on_event: &mut dyn FnMut(Event)) {
        if !tail.is_empty() {
            self.push(NOT_END, tail, on_event);
        }
        if let Some(s) = self.splitter.as_mut() {
            deliver(s.finish(), on_event);
        }
    }

    fn push(&mut self, id: u32, text: &str, on_event: &mut dyn FnMut(Event)) {
        let d = match self.splitter.as_mut() {
            Some(s) => s.push(id, text),
            None => ReasoningDelta { reasoning: None, content: Some(text.to_string()).filter(|t| !t.is_empty()) },
        };
        deliver(d, on_event);
    }
}

fn deliver(d: ReasoningDelta, on_event: &mut dyn FnMut(Event)) {
    if let Some(r) = d.reasoning {
        on_event(Event::Reasoning(r));
    }
    if let Some(c) = d.content {
        on_event(Event::Content(c));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crabinfer_core::serving::testing::tiny_qwen4_gguf::{
        load_qwen4_fixture_golden, write_tiny_qwen4_gguf, TinyQwen4Params,
    };

    fn fixture(dir: &std::path::Path) -> InProcessChat {
        let spec = write_tiny_qwen4_gguf(dir, &TinyQwen4Params::dense_f32()).unwrap();
        InProcessChat::load(ServerConfig {
            model_path: spec.gguf_path.to_string_lossy().into_owned(),
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            max_model_len: Some(1024),
            dtype: "f32".into(),
            ..ServerConfig::default()
        })
        .unwrap()
    }

    fn greedy(max_tokens: usize, reasoning: ReasoningEffort) -> InprocParams {
        InprocParams { max_tokens, temperature: 0.0, top_p: 1.0, reasoning }
    }

    /// Raw completion: the fixture's greedy tokens equal llama.cpp's (fixture_dense.json).
    #[test]
    fn inproc_qwen4_completion_matches_llama_golden() {
        let d = tempfile::tempdir().unwrap();
        let chat = fixture(d.path());
        assert!(chat.is_qwen4(), "{}", chat.chat_arch());
        assert!(chat.load_secs() > 0.0);
        let g = load_qwen4_fixture_golden("fixture_dense.json").unwrap();
        let mut events = Vec::new();
        let stats = chat
            .stream_completion(&g.prompt, &greedy(g.greedy_ids.len(), ReasoningEffort::Off), |e| events.push(e))
            .unwrap();
        assert_eq!(stats.prompt_tokens, g.prompt_ids.len());
        assert_eq!(stats.token_ids, g.greedy_ids, "greedy ids vs llama.cpp");
        assert_eq!(stats.completion_tokens, g.greedy_ids.len());
        assert!(matches!(events.last(), Some(Event::Done(s)) if *s == stats));
        assert!(events.iter().all(|e| !matches!(e, Event::Reasoning(_))));
        let text: String = events.iter().filter_map(|e| if let Event::Content(c) = e { Some(c.as_str()) } else { None }).collect();
        assert_eq!(Some(text), g.greedy_text, "streamed text vs llama.cpp greedy_text");
        assert!(stats.ttft_ms > 0.0 && stats.total_ms >= stats.ttft_ms);
    }

    /// Chat with thinking on: Reasoning events strictly before Content, and
    /// the fields equal the non-streaming `split_reasoning` of the same ids
    /// (what `/v1/chat/completions` returns). Thinking off: Content only.
    #[test]
    fn inproc_qwen4_chat_reasoning_then_content() {
        let d = tempfile::tempdir().unwrap();
        let chat = fixture(d.path());
        let lease = chat.lease().unwrap();
        let end_id = lease.pool.tokenizer().token_to_id(generation::THINK_END);
        assert!(end_id.is_some());
        let decode = |ids: &[u32]| lease.pool.decode(ids).unwrap_or_default();

        let msgs = [InProcessChat::message("user", "Hi")];
        for effort in [ReasoningEffort::High, ReasoningEffort::Low, ReasoningEffort::Off] {
            let mut events = Vec::new();
            let stats = chat.stream_chat(&msgs, &greedy(24, effort), |e| events.push(e)).unwrap();
            assert!(stats.completion_tokens > 0);
            let kinds: Vec<u8> = events
                .iter()
                .map(|e| match e {
                    Event::Reasoning(_) => 0,
                    Event::Content(_) => 1,
                    Event::Done(_) => 2,
                })
                .collect();
            assert_eq!(kinds.last(), Some(&2), "{effort:?}");
            assert!(kinds.windows(2).all(|w| w[0] <= w[1]), "{effort:?}: event order {kinds:?}");
            let r: String = events.iter().filter_map(|e| if let Event::Reasoning(t) = e { Some(t.as_str()) } else { None }).collect();
            let c: String = events.iter().filter_map(|e| if let Event::Content(t) = e { Some(t.as_str()) } else { None }).collect();
            if effort.thinks() {
                let split = generation::split_reasoning(&stats.token_ids, end_id, decode);
                assert_eq!((r.as_str(), c.as_str()), (split.reasoning.as_str(), split.content.as_str()), "{effort:?}");
                if !split.closed {
                    assert!(c.is_empty(), "no </think>: no content");
                }
                eprintln!("inproc_qwen4 {effort:?}: closed={} reasoning={r:?} content={c:?}", split.closed);
            } else {
                assert!(r.is_empty(), "thinking off: no reasoning, got {r:?}");
            }
        }
        // Low renders one token shorter than off (off closes the think block in the prompt).
        let p = |e| chat.stream_chat(&msgs, &greedy(1, e), |_| {}).unwrap().prompt_tokens;
        assert_eq!(p(ReasoningEffort::Off), p(ReasoningEffort::Low) + 1);
    }

    /// The router `drive` uses, on a scripted (id, text) stream with a
    /// `</think>` id (the tiny fixture's greedy output never emits it):
    /// reasoning events strictly before content, text the decoder released at
    /// the tag stays reasoning, and the fields equal `split_reasoning`.
    #[test]
    fn inproc_qwen4_router_reasoning_then_content() {
        const END: u32 = 999;
        let script: [(u32, &str); 6] = [(1, "\nthink"), (2, " more  "), (END, " done"), (3, "\n\n answer"), (4, " ok"), (5, "")];
        let mut events = Vec::new();
        let mut on = |e: Event| events.push(e);
        let mut r = TokenRouter { splitter: Some(ReasoningStream::new(Some(END))), end_id: Some(END) };
        for (id, t) in script {
            r.token(id, t, &mut on);
        }
        r.finish("!", &mut on);
        let kinds: Vec<bool> = events.iter().map(|e| matches!(e, Event::Content(_))).collect();
        assert!(kinds.windows(2).all(|w| w[0] <= w[1]), "order {events:?}");
        let rs: String = events.iter().filter_map(|e| if let Event::Reasoning(t) = e { Some(t.as_str()) } else { None }).collect();
        let cs: String = events.iter().filter_map(|e| if let Event::Content(t) = e { Some(t.as_str()) } else { None }).collect();
        assert_eq!((rs.as_str(), cs.as_str()), ("think more   done", "answer ok!"));
        // No splitter (raw completion / thinking off): everything is content.
        let mut events = Vec::new();
        let mut r = TokenRouter { splitter: None, end_id: None };
        r.token(1, "a", &mut |e| events.push(e));
        r.token(END, "b", &mut |e| events.push(e));
        r.finish("c", &mut |e| events.push(e));
        assert_eq!(events, vec![Event::Content("a".into()), Event::Content("b".into()), Event::Content("c".into())]);
    }

    /// 23-13: an image file through the CLI path equals the same image as a
    /// data URL through the server path (same prompt, same greedy ids), and
    /// the stats count the 192 image tokens.
    #[test]
    fn qwen4_image_inproc_file_equals_data_url() {
        use crabinfer_core::serving::testing::tiny_qwen4_mmproj::{file_data_url, write_tiny_qwen4_mmproj, TinyQwen4MmprojParams};
        let shapes = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/validation/assets/qwen4/shapes.png"));
        let d = tempfile::tempdir().unwrap();
        let spec = write_tiny_qwen4_gguf(d.path(), &TinyQwen4Params::dense_f32()).unwrap();
        let mm = write_tiny_qwen4_mmproj(d.path(), &TinyQwen4MmprojParams::default()).unwrap();
        std::fs::rename(&mm, d.path().join("mmproj-tiny.gguf")).unwrap();
        let chat = InProcessChat::load(ServerConfig {
            model_path: spec.gguf_path.to_string_lossy().into_owned(),
            cpu: true,
            enforce_eager: true,
            max_num_batched_tokens: 256,
            max_model_len: Some(1024),
            dtype: "f32".into(),
            ..ServerConfig::default()
        })
        .unwrap();
        assert!(chat.vision());
        assert_eq!(chat.image_info(&shapes).unwrap(), ((512, 384), 192));
        let p = greedy(6, ReasoningEffort::Off);
        let text = [InProcessChat::message("user", "Describe this image.")];
        let a = chat.stream_chat_with_images(&text, &[vec![shapes.clone()]], &p, |_| {}).unwrap();
        let plain = chat.stream_chat(&text, &p, |_| {}).unwrap();
        assert_eq!(a.image_tokens, 192);
        assert_eq!(a.prompt_tokens, plain.prompt_tokens + 194);
        let url = file_data_url(&shapes, "image/png").unwrap();
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe this image."}]}))
        .unwrap();
        let b = chat.stream_chat(&[msg], &p, |_| {}).unwrap();
        assert_eq!((a.prompt_tokens, &a.token_ids), (b.prompt_tokens, &b.token_ids), "file vs data URL");
        // Errors come back as messages: a missing file, an image list per message.
        let e = chat.stream_chat_with_images(&text, &[vec![d.path().join("missing.png")]], &p, |_| {}).unwrap_err();
        assert!(e.contains("cannot read image"), "{e}");
        let e = chat.stream_chat_with_images(&text, &[vec![], vec![]], &p, |_| {}).unwrap_err();
        assert!(e.contains("image lists"), "{e}");
    }
}
