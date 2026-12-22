//! Settings persistence — replaces electron-store + safeStorage.
//!
//! Non-secret settings go to `<app data dir>/settings.json`. Provider API keys
//! are stored in the macOS Keychain (service `dev.crabinfer.tauri-demo`) and
//! never written to the JSON file. Stored keys are also pushed into
//! crabinfer-core's in-memory credential store so cloud providers can use them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const KEYCHAIN_SERVICE: &str = "dev.crabinfer.tauri-demo";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderSettings {
    #[serde(default)]
    pub api_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppSettings {
    pub routing_policy: String,
    pub privacy_mode: bool,
    pub data_sovereignty: bool,
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderSettings>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            routing_policy: "LocalFirst".into(),
            privacy_mode: false,
            data_sovereignty: false,
            providers: BTreeMap::new(),
        }
    }
}

pub struct SettingsStore {
    path: PathBuf,
}

fn keychain(provider: &str) -> Option<keyring::Entry> {
    keyring::Entry::new(KEYCHAIN_SERVICE, provider).ok()
}

impl SettingsStore {
    pub fn new(dir: &Path) -> Self {
        Self { path: dir.join("settings.json") }
    }

    pub fn load(&self) -> AppSettings {
        let mut s: AppSettings = std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        for (name, p) in s.providers.iter_mut() {
            p.api_key = keychain(name).and_then(|e| e.get_password().ok()).unwrap_or_default();
            if !p.api_key.is_empty() {
                crabinfer_core::set_credential(name.clone(), p.api_key.clone());
            }
        }
        s
    }

    pub fn save(&self, settings: &AppSettings) -> Result<(), String> {
        let mut on_disk = settings.clone();
        for (name, p) in on_disk.providers.iter_mut() {
            if let Some(entry) = keychain(name) {
                if p.api_key.is_empty() {
                    let _ = entry.delete_credential();
                    crabinfer_core::remove_credential(name.clone());
                } else {
                    entry.set_password(&p.api_key).map_err(|e| e.to_string())?;
                    crabinfer_core::set_credential(name.clone(), p.api_key.clone());
                }
            }
            p.api_key.clear();
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let json = serde_json::to_string_pretty(&on_disk).map_err(|e| e.to_string())?;
        std::fs::write(&self.path, json).map_err(|e| e.to_string())
    }
}
