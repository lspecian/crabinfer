//! CrabInfer Tauri demo — Rust backend for the React UI. Commands call
//! crabinfer-core directly; there is no Node/napi bridge.

pub mod backend;
pub mod notify;
mod commands;
pub mod settings;
mod tray;

use std::sync::Arc;

use tauri::{Manager, WindowEvent};

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .setup(|app| {
            let data_dir = app.path().app_data_dir()?;
            app.manage(Arc::new(backend::Backend::new()));
            app.manage(Arc::new(settings::SettingsStore::new(&data_dir)));
            tray::install(app.handle())?;
            Ok(())
        })
        // Hide instead of close — persistent background app, like Electron.
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::app_version,
            commands::device_info,
            commands::models_catalog,
            commands::models_recommended,
            commands::models_is_downloaded,
            commands::models_path,
            commands::models_download,
            commands::inference_load,
            commands::inference_unload,
            commands::inference_is_loaded,
            commands::inference_backend,
            commands::inference_complete,
            commands::inference_stream_start,
            commands::inference_stop,
            commands::inference_last_stats,
            commands::agent_get_tools,
            commands::agent_get_status,
            commands::agent_run,
            commands::agent_clear_conversation,
            commands::agent_get_conversation,
            commands::agent_add_fact,
            commands::agent_remove_fact,
            commands::agent_get_facts,
            commands::settings_get,
            commands::settings_save,
        ])
        .build(tauri::generate_context!())
        .expect("error while building CrabInfer Tauri demo");

    app.run(|handle, event| {
        // Dock icon click after the window was closed (hidden): bring it back.
        #[cfg(target_os = "macos")]
        if let tauri::RunEvent::Reopen { has_visible_windows, .. } = event {
            if !has_visible_windows {
                if let Some(w) = handle.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (handle, event);
    });
}
