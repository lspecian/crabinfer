//! Tauri commands — one per Electron IPC channel (`device:info` → `device_info`).
//!
//! Anything that touches the model or network runs on Tauri's blocking pool
//! via `spawn_blocking` so the main (UI) thread never stalls.

use std::sync::Arc;

use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_notification::NotificationExt;

use crate::backend::{
    AgentFact, AgentResponse, AgentStatus, Backend, CatalogModelDto, ChatMessage, DeviceInfoDto,
    LoadInfo, ResponseStats,
};
use crate::notify::StreamEnd;
use crate::settings::{AppSettings, SettingsStore};

type B<'a> = State<'a, Arc<Backend>>;
type R<T> = Result<T, String>;

async fn blocking<T, F>(f: F) -> R<T>
where
    T: Send + 'static,
    F: FnOnce() -> R<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())?
}

#[derive(Clone, serde::Serialize)]
struct StreamToken<'a> {
    text: &'a str,
    done: bool,
}

// ─── App / device ───────────────────────────────────────────────────────────

#[tauri::command]
pub fn app_version(b: B<'_>) -> String {
    b.version()
}

#[tauri::command]
pub async fn device_info(b: B<'_>) -> R<DeviceInfoDto> {
    let b = b.inner().clone();
    blocking(move || Ok(b.device_info())).await
}

// ─── Models ─────────────────────────────────────────────────────────────────

#[tauri::command]
pub async fn models_catalog(b: B<'_>) -> R<Vec<CatalogModelDto>> {
    let b = b.inner().clone();
    blocking(move || b.catalog()).await
}

#[tauri::command]
pub async fn models_recommended(b: B<'_>) -> R<Vec<CatalogModelDto>> {
    let b = b.inner().clone();
    blocking(move || b.recommended()).await
}

#[tauri::command]
pub fn models_is_downloaded(b: B<'_>, catalog_id: String) -> R<bool> {
    b.is_downloaded(&catalog_id)
}

#[tauri::command]
pub fn models_path(b: B<'_>, catalog_id: String) -> R<Option<String>> {
    b.model_path(&catalog_id)
}

#[tauri::command]
pub async fn models_download(app: AppHandle, b: B<'_>, catalog_id: String) -> R<()> {
    let b = b.inner().clone();
    blocking(move || {
        b.download(&catalog_id, move |p| {
            let _ = app.emit("models:download-progress", p);
        })
    })
    .await
}

// ─── Inference ──────────────────────────────────────────────────────────────

#[tauri::command]
pub async fn inference_load(app: AppHandle, b: B<'_>, model_path: String) -> R<LoadInfo> {
    let b = b.inner().clone();
    let res = blocking(move || b.load_model(&model_path)).await;
    // Refresh on error too: a failed load leaves nothing loaded.
    crate::tray::refresh(&app);
    res
}

/// The loaded model's backend choice, or `None` when nothing is loaded.
/// Lets the webview rebuild its backend badge after a reload.
#[tauri::command]
pub fn inference_backend(b: B<'_>) -> Option<LoadInfo> {
    b.load_info()
}

#[tauri::command]
pub async fn inference_unload(app: AppHandle, b: B<'_>) -> R<()> {
    let b = b.inner().clone();
    blocking(move || {
        b.unload();
        Ok(())
    })
    .await?;
    crate::tray::refresh(&app);
    Ok(())
}

#[tauri::command]
pub fn inference_is_loaded(b: B<'_>) -> bool {
    b.is_loaded()
}

#[tauri::command]
pub async fn inference_complete(
    b: B<'_>,
    messages: Vec<ChatMessage>,
    max_tokens: u32,
) -> R<String> {
    let b = b.inner().clone();
    blocking(move || b.complete(&messages, max_tokens)).await
}

#[tauri::command]
pub async fn inference_stream_start(
    app: AppHandle,
    b: B<'_>,
    messages: Vec<ChatMessage>,
    max_tokens: u32,
) -> R<()> {
    let b = b.inner().clone();
    let emit_app = app.clone();
    let res = blocking(move || {
        b.stream(&messages, max_tokens, |text, done| {
            let _ = emit_app.emit("inference:stream-token", StreamToken { text, done });
        })
    })
    .await;

    let (end, text) = match &res {
        Ok((end, text)) => (*end, text.as_str()),
        Err(_) => (StreamEnd::Error, ""),
    };
    let (visible, focused) = app
        .get_webview_window("main")
        .map(|w| (w.is_visible().unwrap_or(false), w.is_focused().unwrap_or(false)))
        .unwrap_or((false, false));
    if crate::notify::should_notify(visible, focused, end) {
        if let Err(e) = app
            .notification()
            .builder()
            .title("CrabInfer: reply ready")
            .body(crate::notify::preview(text))
            .show()
        {
            eprintln!("[tauri-demo] Failed to show notification: {e}");
        }
    }

    res.map(|_| ())
}

#[tauri::command]
pub fn inference_stop(b: B<'_>) {
    b.stop();
}

#[tauri::command]
pub fn inference_last_stats(b: B<'_>) -> Option<ResponseStats> {
    b.last_stats()
}

// ─── Agent ──────────────────────────────────────────────────────────────────

#[tauri::command]
pub fn agent_get_tools(b: B<'_>) -> Vec<String> {
    b.agent_tools()
}

#[tauri::command]
pub fn agent_get_status(b: B<'_>) -> AgentStatus {
    b.agent_status()
}

#[tauri::command]
pub async fn agent_run(
    app: AppHandle,
    b: B<'_>,
    message: String,
    max_rounds: Option<u32>,
) -> R<AgentResponse> {
    let b = b.inner().clone();
    let res = blocking(move || b.agent_run(&message, max_rounds.unwrap_or(10))).await?;
    for exec in &res.tool_executions {
        let _ = app.emit("agent:tool-executed", exec);
    }
    crate::tray::refresh(&app);
    Ok(res)
}

#[tauri::command]
pub fn agent_clear_conversation(app: AppHandle, b: B<'_>) {
    b.agent_clear();
    let _ = app.emit("agent:conversation-cleared", ());
    crate::tray::refresh(&app);
}

#[tauri::command]
pub fn agent_get_conversation(b: B<'_>) -> Vec<ChatMessage> {
    b.agent_conversation()
}

#[tauri::command]
pub fn agent_add_fact(app: AppHandle, b: B<'_>, key: String, value: String) {
    b.add_fact(key, value);
    crate::tray::refresh(&app);
}

#[tauri::command]
pub fn agent_remove_fact(app: AppHandle, b: B<'_>, key: String) -> bool {
    let removed = b.remove_fact(&key);
    crate::tray::refresh(&app);
    removed
}

#[tauri::command]
pub fn agent_get_facts(b: B<'_>) -> Vec<AgentFact> {
    b.facts()
}

// ─── Settings ───────────────────────────────────────────────────────────────

#[tauri::command]
pub async fn settings_get(s: State<'_, Arc<SettingsStore>>) -> R<AppSettings> {
    let s = s.inner().clone();
    // Keychain reads can block on a user prompt; keep them off the main thread.
    blocking(move || Ok(s.load())).await
}

#[tauri::command]
pub async fn settings_save(s: State<'_, Arc<SettingsStore>>, settings: AppSettings) -> R<()> {
    let s = s.inner().clone();
    blocking(move || s.save(&settings)).await
}
