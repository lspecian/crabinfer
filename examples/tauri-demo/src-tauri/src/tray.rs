//! Menu-bar tray + global shortcut (Cmd/Ctrl+Shift+Space), mirroring the
//! Electron demo's `createTray` / `updateTrayMenu` / `registerGlobalShortcut`.

use std::sync::Arc;

use tauri::image::Image;
use tauri::menu::{IsMenuItem, Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, Wry};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

use crate::backend::Backend;

const TRAY_ID: &str = "crabinfer-tray";
const SHORTCUT: &str = "CommandOrControl+Shift+Space";

/// `Some("Shortcut unavailable: ...")` when the global shortcut failed to
/// register, so a DMG install shows the failure in the tray, not only on stderr.
pub struct ShortcutStatus(pub std::sync::Mutex<Option<String>>);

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
    let backend = app.state::<Arc<Backend>>();
    let status = backend.agent_status();
    let model_line = match backend.load_info() {
        Some(i) => format!("Model: {} ({})", i.architecture, i.backend),
        None => "No model loaded".into(),
    };
    let shortcut_error = app
        .try_state::<ShortcutStatus>()
        .and_then(|s| s.0.lock().ok().and_then(|g| g.clone()));
    let disabled = |id: &str, label: String| MenuItem::with_id(app, id, label, false, None::<&str>);

    let title = disabled("title", "CrabInfer Assistant".into())?;
    let model = disabled("model", model_line)?;
    let shortcut = shortcut_error.as_ref().map(|e| disabled("shortcut", e.clone())).transpose()?;
    let tools = disabled("tools", format!("Tools: {}", status.tool_count))?;
    let mcp = disabled("mcp", format!("MCP servers: {}", status.mcp_server_count))?;
    let facts = disabled("facts", format!("Facts: {}", status.fact_count))?;
    // Only advertise the accelerator when the global shortcut actually registered.
    let accel = if shortcut_error.is_none() { Some(SHORTCUT) } else { None };
    let toggle = MenuItem::with_id(app, "toggle", "Show / Hide", true, accel)?;
    let clear = MenuItem::with_id(app, "clear", "Clear Conversation", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, Some("CommandOrControl+Q"))?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let sep3 = PredefinedMenuItem::separator(app)?;

    let mut items: Vec<&dyn IsMenuItem<Wry>> = vec![&title, &sep1, &model];
    if let Some(s) = &shortcut {
        items.push(s);
    }
    items.extend([
        &tools as &dyn IsMenuItem<Wry>,
        &mcp,
        &facts,
        &sep2,
        &toggle,
        &clear,
        &sep3,
        &quit,
    ]);
    Menu::with_items(app, &items)
}

/// Rebuild the tray menu so its status lines reflect current backend state.
pub fn refresh(app: &AppHandle) {
    if let (Some(tray), Ok(menu)) = (app.tray_by_id(TRAY_ID), build_menu(app)) {
        let _ = tray.set_menu(Some(menu));
    }
}

pub fn install(app: &AppHandle) -> tauri::Result<()> {
    app.manage(ShortcutStatus(std::sync::Mutex::new(None)));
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
        Err(e) => {
            eprintln!("[tauri-demo] Failed to register global shortcut {SHORTCUT}: {e}");
            if let Ok(mut g) = app.state::<ShortcutStatus>().0.lock() {
                *g = Some(format!("Shortcut unavailable: {e}"));
            }
            refresh(app);
        }
    }
    Ok(())
}
