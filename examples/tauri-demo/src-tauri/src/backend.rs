//! Tauri-independent backend: owns the crabinfer-core engine, download
//! manager and agent state. Commands in `commands.rs` are thin async wrappers
//! around this; integration tests drive it directly without a webview.
//!
//! Ported from the Electron demo's `inference-bridge.ts` / `agent-bridge.ts`,
//! which reached the same crabinfer-core APIs through `crabinfer-node`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crabinfer_core::catalog::{CatalogEntry, ModelCategory};
use crabinfer_core::download::{DownloadProgressListener, ModelDownloadManager};
use crabinfer_core::engine::{peek_model_metadata, CrabInferEngine};
use crabinfer_core::provider::ChatMessage as CoreChatMessage;
use serde::{Deserialize, Serialize};

use crate::notify::StreamEnd;

pub type Result<T> = std::result::Result<T, String>;

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

// ─── DTOs (camelCase, matching src/types/index.ts) ──────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceInfoDto {
    pub device_model: String,
    pub chip_name: String,
    pub chip_variant: String,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub has_metal_gpu: bool,
    pub has_neural_engine: bool,
    pub recommended_quant: String,
    pub max_model_size_b: u32,
    pub max_model_file_size_bytes: u64,
    pub recommended_context_length: u32,
}

impl From<crabinfer_core::DeviceInfo> for DeviceInfoDto {
    fn from(d: crabinfer_core::DeviceInfo) -> Self {
        Self {
            device_model: d.device_model,
            chip_name: d.chip_name,
            chip_variant: d.chip_variant,
            total_memory_bytes: d.total_memory_bytes,
            available_memory_bytes: d.available_memory_bytes,
            has_metal_gpu: d.has_metal_gpu,
            has_neural_engine: d.has_neural_engine,
            recommended_quant: d.recommended_quant,
            max_model_size_b: d.max_model_size_b,
            max_model_file_size_bytes: d.max_model_file_size_bytes,
            recommended_context_length: d.recommended_context_length,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModelDto {
    pub id: String,
    pub name: String,
    pub hf_repo: String,
    pub gguf_file: String,
    pub size_bytes: u64,
    pub param_count_b: f32,
    pub active_param_count_b: f32,
    pub quant: String,
    pub architecture: String,
    pub min_ram_gb: u32,
    pub category: String,
    pub is_moe: bool,
    pub requires_auth: bool,
    pub is_downloaded: bool,
}

fn category_name(c: &ModelCategory) -> &'static str {
    match c {
        ModelCategory::General => "General",
        ModelCategory::Code => "Code",
        ModelCategory::Reasoning => "Reasoning",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResponseStats {
    pub tokens_generated: u32,
    pub tokens_per_second: f64,
    pub time_to_first_token_ms: f64,
    pub total_time_ms: f64,
    pub peak_memory_bytes: u64,
    pub backend: String,
    pub provider: String,
    pub model: String,
}

/// What `load_model` loaded and why it chose that backend. `backend` is
/// exactly `"Metal"` or `"CPU"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadInfo {
    pub backend: String,
    pub architecture: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub catalog_id: String,
    pub bytes_downloaded: u64,
    pub bytes_total: u64,
    pub phase: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolExecution {
    pub tool_name: String,
    pub arguments: String,
    pub output: String,
    pub is_error: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentResponse {
    pub text: String,
    pub tool_executions: Vec<AgentToolExecution>,
    pub rounds: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentStatus {
    pub model_loaded: bool,
    pub tool_count: u32,
    pub mcp_server_count: u32,
    pub fact_count: u32,
    pub tool_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentFact {
    pub key: String,
    pub value: String,
}

// ─── Chat template selection ────────────────────────────────────────────────

/// Map a GGUF architecture to a crabinfer-core chat template name.
///
/// Mirrors the Electron bridge: many "llama"-architecture GGUFs (SmolLM2 etc.)
/// actually use ChatML, so unknown/llama defaults to ChatML instead of core's
/// llama3 template.
fn template_for(architecture: &str) -> &'static str {
    let arch = architecture.to_lowercase();
    if arch.contains("qwen") {
        "chatml"
    } else if arch.contains("phi") {
        "phi3"
    } else if arch.contains("gemma") {
        "gemma"
    } else {
        "chatml"
    }
}

fn apply_template(architecture: &str, messages: &[ChatMessage]) -> String {
    let core: Vec<CoreChatMessage> = messages
        .iter()
        .map(|m| CoreChatMessage { role: m.role.clone(), content: m.content.clone() })
        .collect();
    crabinfer_core::chat_template::apply_chat_template(template_for(architecture), &core)
}

/// Architectures known to produce correct output on Metal. Others (e.g. the
/// "llama" family used by SmolLM2, qwen3moe) fall back to CPU, as in Electron.
/// Set `CRABINFER_FORCE_METAL=1` to override.
const METAL_SAFE_ARCHS: &[&str] = &["qwen2", "qwen3"];

/// Decide Metal vs CPU for a model architecture. Returns `(use_metal, reason)`.
/// Order matters: without a Metal GPU nothing (not even the force flag) can
/// select Metal.
pub fn choose_backend(has_metal: bool, arch: &str, force_metal: bool) -> (bool, String) {
    if !has_metal {
        (false, "No Metal GPU detected".to_string())
    } else if force_metal {
        (true, "CRABINFER_FORCE_METAL=1".to_string())
    } else if METAL_SAFE_ARCHS.contains(&arch) {
        (true, format!("{arch} is Metal-validated"))
    } else {
        let name = if arch.is_empty() { "unknown architecture" } else { arch };
        (false, format!("{name} runs on CPU (not on the Metal-validated list)"))
    }
}

/// Short UI label for crabinfer-core's `compute_backend`, which is candle's
/// `Device` Debug string: `Metal(MetalDevice(DeviceId(N)))` for Metal (pinned
/// candle `metal_backend/device.rs`), `Cpu`, or `Cuda(...)`. engine.rs keeps
/// the raw string because iOS/UniFFI consumers read it; only the Tauri layer
/// normalises it.
pub fn backend_label(raw: &str) -> &'static str {
    if raw.starts_with("Metal") {
        "Metal"
    } else if raw.starts_with("Cuda") {
        "CUDA"
    } else {
        "CPU"
    }
}

// ─── Backend ────────────────────────────────────────────────────────────────

struct Loaded {
    engine: Arc<CrabInferEngine>,
    architecture: String,
    info: LoadInfo,
}

#[derive(Default)]
struct AgentState {
    conversation: Vec<ChatMessage>,
    facts: BTreeMap<String, String>,
}

#[derive(Default)]
pub struct Backend {
    loaded: Mutex<Option<Loaded>>,
    stop_requested: Arc<AtomicBool>,
    downloads: OnceLock<Arc<ModelDownloadManager>>,
    agent: Mutex<AgentState>,
}

impl Backend {
    pub fn new() -> Self {
        Self::default()
    }

    // Device / catalog ------------------------------------------------------

    pub fn version(&self) -> String {
        crabinfer_core::version()
    }

    pub fn device_info(&self) -> DeviceInfoDto {
        crabinfer_core::detect_device().into()
    }

    fn download_manager(&self) -> Result<Arc<ModelDownloadManager>> {
        if let Some(dm) = self.downloads.get() {
            return Ok(dm.clone());
        }
        let dm = Arc::new(ModelDownloadManager::new().map_err(err)?);
        Ok(self.downloads.get_or_init(|| dm).clone())
    }

    fn to_dto(&self, entries: Vec<CatalogEntry>) -> Result<Vec<CatalogModelDto>> {
        let dm = self.download_manager()?;
        Ok(entries
            .into_iter()
            .map(|e| CatalogModelDto {
                is_downloaded: dm.is_downloaded(e.id.clone()),
                category: category_name(&e.category).to_string(),
                id: e.id,
                name: e.name,
                hf_repo: e.hf_repo,
                gguf_file: e.gguf_file,
                size_bytes: e.size_bytes,
                param_count_b: e.param_count_b,
                active_param_count_b: e.active_param_count_b,
                quant: e.quant,
                architecture: e.architecture,
                min_ram_gb: e.min_ram_gb,
                is_moe: e.is_moe,
                requires_auth: e.requires_auth,
            })
            .collect())
    }

    pub fn catalog(&self) -> Result<Vec<CatalogModelDto>> {
        self.to_dto(crabinfer_core::model_catalog())
    }

    pub fn recommended(&self) -> Result<Vec<CatalogModelDto>> {
        self.to_dto(crabinfer_core::recommended_models(crabinfer_core::detect_device()))
    }

    pub fn is_downloaded(&self, catalog_id: &str) -> Result<bool> {
        Ok(self.download_manager()?.is_downloaded(catalog_id.to_string()))
    }

    pub fn model_path(&self, catalog_id: &str) -> Result<Option<String>> {
        Ok(self.download_manager()?.model_path(catalog_id.to_string()))
    }

    /// Blocking download with progress callback.
    pub fn download(
        &self,
        catalog_id: &str,
        on_progress: impl Fn(DownloadProgress) + Send + Sync + 'static,
    ) -> Result<()> {
        struct Listener<F> {
            id: String,
            f: F,
        }
        impl<F: Fn(DownloadProgress) + Send + Sync> DownloadProgressListener for Listener<F> {
            fn on_progress(&self, bytes_downloaded: u64, bytes_total: u64, phase: String) {
                (self.f)(DownloadProgress {
                    catalog_id: self.id.clone(),
                    bytes_downloaded,
                    bytes_total,
                    phase,
                });
            }
        }
        let entry = crabinfer_core::catalog_entry(catalog_id.to_string())
            .ok_or_else(|| format!("Model {catalog_id} not found in catalog"))?;
        let listener = Listener { id: catalog_id.to_string(), f: on_progress };
        self.download_manager()?
            .download(entry, Some(Box::new(listener)))
            .map(|_| ())
            .map_err(err)
    }

    // Inference -------------------------------------------------------------

    /// Blocking model load (call from a worker thread). Returns what was
    /// loaded and why that backend was chosen.
    ///
    /// The previous model is unloaded before the new one loads (to free
    /// memory), so on Err no model is loaded, even if one was before; the UI
    /// must re-query `is_loaded`.
    pub fn load_model(&self, model_path: &str) -> Result<LoadInfo> {
        let device = crabinfer_core::detect_device();
        let ctx_len = if device.recommended_context_length > 0 {
            device.recommended_context_length
        } else {
            2048
        };

        let arch = match peek_model_metadata(model_path, ctx_len) {
            Ok((info, _)) => info.architecture.to_lowercase(),
            Err(e) => {
                eprintln!("[tauri-demo] peek_model_metadata failed ({e}); using CPU");
                String::new()
            }
        };
        let force_metal = std::env::var("CRABINFER_FORCE_METAL").map_or(false, |v| v == "1");
        let (use_metal, reason) = choose_backend(device.has_metal_gpu, &arch, force_metal);

        // model_path stays empty and the explicit load_model() below keeps error
        // mapping in one place. (load_model is idempotent since CORE-01, so a
        // non-empty path would no longer double-load.)
        let engine = CrabInferEngine::new(crabinfer_core::EngineConfig {
            model_path: String::new(),
            max_tokens: 2048,
            temperature: 0.7,
            top_p: 1.0,
            context_length: ctx_len,
            use_metal,
            memory_limit_bytes: device.available_memory_bytes,
            metallib_path: String::new(),
        })
        .map_err(err)?;

        // Drop any previous model before loading the next to free memory.
        self.unload();
        engine.load_model(model_path.to_string()).map_err(err)?;

        let architecture = engine.model_info().map(|i| i.architecture).unwrap_or(arch);
        let info = LoadInfo {
            backend: if use_metal { "Metal" } else { "CPU" }.into(),
            architecture: architecture.clone(),
            reason,
        };
        eprintln!(
            "[tauri-demo] Model loaded: arch={architecture}, backend={} ({})",
            info.backend, info.reason
        );
        *self.loaded.lock().unwrap() =
            Some(Loaded { engine: Arc::new(engine), architecture, info: info.clone() });
        Ok(info)
    }

    /// What the current model loaded as, or None. Reads the Backend mutex
    /// only, never the engine's model mutex (same reasoning as `is_loaded`).
    pub fn load_info(&self) -> Option<LoadInfo> {
        self.loaded.lock().unwrap().as_ref().map(|l| l.info.clone())
    }

    pub fn unload(&self) {
        if let Some(l) = self.loaded.lock().unwrap().take() {
            l.engine.unload_model();
        }
    }

    /// `Loaded` is only stored after a successful `load_model`, so its presence
    /// is the loaded flag. Deliberately not `engine.is_model_loaded()`: that
    /// takes the engine's model mutex, which `next_token` holds for the whole
    /// prefill — the UI thread would stall on every status poll mid-generation.
    pub fn is_loaded(&self) -> bool {
        self.loaded.lock().unwrap().is_some()
    }

    fn current(&self) -> Result<(Arc<CrabInferEngine>, String)> {
        self.loaded
            .lock()
            .unwrap()
            .as_ref()
            .map(|l| (l.engine.clone(), l.architecture.clone()))
            .ok_or_else(|| "No model loaded".to_string())
    }

    /// Blocking non-streaming completion.
    pub fn complete(&self, messages: &[ChatMessage], max_tokens: u32) -> Result<String> {
        let (engine, arch) = self.current()?;
        let prompt = apply_template(&arch, messages);
        engine.complete(prompt, max_tokens, 0.7).map_err(err)
    }

    /// Request the in-flight stream to stop after the current token.
    pub fn stop(&self) {
        self.stop_requested.store(true, Ordering::SeqCst);
    }

    /// Blocking token-by-token generation. `on_token(text, done)` is called for
    /// every token and exactly once with `done = true` at the end (EOS, stop,
    /// max tokens, or error). The engine lock is not held across tokens, so
    /// `stop()` / `is_loaded()` stay responsive.
    ///
    /// Returns why the stream ended (`Eos`, `MaxTokens` or `Stopped`) and the
    /// full streamed text. An engine error is returned as `Err`; the command
    /// layer maps that to `StreamEnd::Error`.
    pub fn stream(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        mut on_token: impl FnMut(&str, bool),
    ) -> Result<(StreamEnd, String)> {
        let (engine, arch) = self.current()?;
        let prompt = apply_template(&arch, messages);
        self.stop_requested.store(false, Ordering::SeqCst);

        engine.reset();
        let mut text = String::new();
        let mut end = StreamEnd::MaxTokens;
        let mut failure: Option<String> = None;
        for i in 0..max_tokens {
            if self.stop_requested.load(Ordering::SeqCst) {
                end = StreamEnd::Stopped;
                break;
            }
            // Prompt is only consumed on the first call (prefill).
            let p = if i == 0 { prompt.clone() } else { String::new() };
            match engine.next_token(p) {
                Ok(Some(tok)) if !tok.is_end_of_sequence => {
                    text.push_str(&tok.text);
                    on_token(&tok.text, false);
                }
                Ok(_) => {
                    end = StreamEnd::Eos;
                    break;
                }
                Err(e) => {
                    failure = Some(err(e));
                    break;
                }
            }
        }
        let result = match failure {
            Some(e) => Err(e),
            None => Ok((end, text)),
        };
        // reset() records streaming stats for runs that ended by stop/max_tokens
        // and clears the KV cache for the next turn.
        engine.reset();
        self.stop_requested.store(false, Ordering::SeqCst);
        on_token("", true);
        result
    }

    pub fn last_stats(&self) -> Option<ResponseStats> {
        let (engine, arch) = self.current().ok()?;
        let s = engine.last_stats()?;
        Some(ResponseStats {
            tokens_generated: s.tokens_generated,
            tokens_per_second: s.tokens_per_second,
            time_to_first_token_ms: s.time_to_first_token_ms,
            total_time_ms: s.total_time_ms,
            peak_memory_bytes: s.peak_memory_bytes,
            backend: backend_label(&s.compute_backend).to_string(),
            provider: "local".into(),
            model: if arch.is_empty() { "loaded".into() } else { arch },
        })
    }

    // Agent (passthrough, same as the Electron demo) ------------------------

    pub fn agent_tools(&self) -> Vec<String> {
        Vec::new()
    }

    pub fn agent_status(&self) -> AgentStatus {
        AgentStatus {
            model_loaded: self.is_loaded(),
            tool_count: 0,
            mcp_server_count: 0,
            fact_count: self.agent.lock().unwrap().facts.len() as u32,
            tool_names: Vec::new(),
        }
    }

    fn agent_system_prompt(facts: &BTreeMap<String, String>) -> String {
        let mut parts = vec![
            "You are CrabInfer Assistant, a helpful AI running locally on the user's Mac.".to_string(),
            "Think step by step. Provide a clear and helpful response.".to_string(),
            "If you're unsure about something, ask the user for clarification.".to_string(),
            String::new(),
        ];
        if !facts.is_empty() {
            parts.push("## Remembered Facts".into());
            parts.extend(facts.iter().map(|(k, v)| format!("- {k}: {v}")));
            parts.push(String::new());
        }
        parts.join("\n")
    }

    /// Single-round agent turn (no tool execution — crabinfer-node does not
    /// expose the tool loop either, so the Electron demo is passthrough too).
    pub fn agent_run(&self, message: &str, _max_rounds: u32) -> Result<AgentResponse> {
        let messages = {
            let mut st = self.agent.lock().unwrap();
            st.conversation.push(ChatMessage { role: "user".into(), content: message.into() });
            let mut m = vec![ChatMessage {
                role: "system".into(),
                content: Self::agent_system_prompt(&st.facts),
            }];
            m.extend(st.conversation.iter().cloned());
            m
        };
        let text = self.complete(&messages, 2048)?;
        self.agent
            .lock()
            .unwrap()
            .conversation
            .push(ChatMessage { role: "assistant".into(), content: text.clone() });
        Ok(AgentResponse { text, tool_executions: Vec::new(), rounds: 1 })
    }

    pub fn agent_clear(&self) {
        self.agent.lock().unwrap().conversation.clear();
    }

    pub fn agent_conversation(&self) -> Vec<ChatMessage> {
        self.agent.lock().unwrap().conversation.clone()
    }

    pub fn add_fact(&self, key: String, value: String) {
        self.agent.lock().unwrap().facts.insert(key, value);
    }

    pub fn remove_fact(&self, key: &str) -> bool {
        self.agent.lock().unwrap().facts.remove(key).is_some()
    }

    pub fn facts(&self) -> Vec<AgentFact> {
        self.agent
            .lock()
            .unwrap()
            .facts
            .iter()
            .map(|(k, v)| AgentFact { key: k.clone(), value: v.clone() })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_label_maps_candle_debug_strings() {
        assert_eq!(backend_label("Metal(MetalDevice(DeviceId(1)))"), "Metal");
        assert_eq!(backend_label("Metal(MetalDevice(DeviceId(7)))"), "Metal");
        assert_eq!(backend_label("Cpu"), "CPU");
        assert_eq!(backend_label("Cuda(CudaDevice(DeviceId(0)))"), "CUDA");
        assert_eq!(backend_label(""), "CPU");
    }

    #[test]
    fn choose_backend_matrix() {
        let (m, r) = choose_backend(false, "qwen3", true);
        assert!(!m, "no GPU must win over force: {r}");
        assert_eq!(r, "No Metal GPU detected");

        let (m, r) = choose_backend(true, "qwen3", false);
        assert!(m, "{r}");
        let (m, r) = choose_backend(true, "qwen2", false);
        assert!(m, "{r}");

        let (m, r) = choose_backend(true, "llama", false);
        assert!(!m);
        assert!(r.contains("llama"), "{r}");

        let (m, r) = choose_backend(true, "qwen3moe", false);
        assert!(!m);
        assert!(r.contains("qwen3moe"), "{r}");

        let (m, r) = choose_backend(true, "", false);
        assert!(!m);
        assert!(r.contains("unknown architecture"), "{r}");

        let (m, r) = choose_backend(true, "llama", true);
        assert!(m);
        assert_eq!(r, "CRABINFER_FORCE_METAL=1");
    }

    #[test]
    fn load_error_leaves_unloaded() {
        let b = Backend::new();
        let r = b.load_model("/nonexistent/crabinfer-test.gguf");
        assert!(r.is_err());
        assert!(!r.unwrap_err().is_empty());
        assert!(!b.is_loaded());
        assert!(b.load_info().is_none());
    }

    #[test]
    fn load_garbage_gguf_errors() {
        let path = std::env::temp_dir()
            .join(format!("crabinfer-test-{}-garbage.gguf", std::process::id()));
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(31) % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let b = Backend::new();
        let r = b.load_model(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);
        assert!(r.is_err());
        assert!(!r.unwrap_err().is_empty());
        assert!(!b.is_loaded());
        assert!(b.load_info().is_none());
    }

    #[test]
    fn load_info_serializes_camel_case() {
        let v = serde_json::to_value(LoadInfo {
            backend: "Metal".into(),
            architecture: "qwen3".into(),
            reason: "qwen3 is Metal-validated".into(),
        })
        .unwrap();
        let obj = v.as_object().unwrap();
        let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
        keys.sort();
        assert_eq!(keys, ["architecture", "backend", "reason"]);
        assert_eq!(obj["backend"], "Metal");
    }
}
