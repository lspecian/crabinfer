//! Menu-bar tray + global shortcut (Cmd/Ctrl+Shift+Space), mirroring the
//! Electron demo's `createTray` / `updateTrayMenu` / `registerGlobalShortcut`.

use std::sync::Arc;

use tauri::image::Image;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, Wry};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

use crate::backend::Backend;

const TRAY_ID: &str = "crabinfer-tray";
const SHORTCUT: &str = "CommandOrControl+Shift+Space";

pub fn toggle_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        if w.is_visible().unwrap_or(false) {
            let _ = w.hide();
        } else {
            let _ = w.show();
            let _ = w.set_focus();
        }
    }
}

fn build_menu(app: &AppHandle) -> tauri::Result<Menu<Wry>> {
    let status = app.state::<Arc<Backend>>().agent_status();
    let disabled = |id: &str, label: String| MenuItem::with_id(app, id, label, false, None::<&str>);
    Menu::with_items(
        app,
        &[
            &disabled("title", "CrabInfer Assistant".into())?,
            &PredefinedMenuItem::separator(app)?,
            &disabled(
                "model",
                if status.model_loaded { "Model: loaded".into() } else { "No model loaded".into() },
            )?,
            &disabled("tools", format!("Tools: {}", status.tool_count))?,
            &disabled("mcp", format!("MCP servers: {}", status.mcp_server_count))?,
            &disabled("facts", format!("Facts: {}", status.fact_count))?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(app, "toggle", "Show / Hide", true, Some(SHORTCUT))?,
            &MenuItem::with_id(app, "clear", "Clear Conversation", true, None::<&str>)?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(app, "quit", "Quit", true, Some("CommandOrControl+Q"))?,
        ],
    )
}

/// Rebuild the tray menu so its status lines reflect current backend state.
pub fn refresh(app: &AppHandle) {
    if let (Some(tray), Ok(menu)) = (app.tray_by_id(TRAY_ID), build_menu(app)) {
        let _ = tray.set_menu(Some(menu));
    }
}

pub fn install(app: &AppHandle) -> tauri::Result<()> {
    let icon = Image::from_bytes(include_bytes!("../icons/tray-icon.png"))?;
    TrayIconBuilder::with_id(TRAY_ID)
        .icon_templated(icon)
        .tooltip("CrabInfer Assistant")
        .menu(&build_menu(app)?)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "toggle" => toggle_window(app),
            "clear" => {
                app.state::<Arc<Backend>>().agent_clear();
                let _ = app.emit("agent:conversation-cleared", ());
                refresh(app);
            }
            // exit() bypasses the hide-on-close handler.
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                toggle_window(tray.app_handle());
            }
        })
        .build(app)?;

    let shortcut_result = app.plugin(
        tauri_plugin_global_shortcut::Builder::new()
            .with_handler(|app, _shortcut, event| {
                if event.state() == ShortcutState::Pressed {
                    toggle_window(app);
                }
            })
            .build(),
    );
    match shortcut_result.and_then(|_| {
        app.global_shortcut()
            .register(SHORTCUT)
            .map_err(|e| tauri::Error::Anyhow(e.into()))
    }) {
        Ok(()) => {}
        Err(e) => eprintln!("[tauri-demo] Failed to register global shortcut {SHORTCUT}: {e}"),
    }
    Ok(())
}
