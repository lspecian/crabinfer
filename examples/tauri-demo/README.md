# CrabInfer Tauri Demo

CrabInfer's desktop demo: a Tauri v2 app (it replaced the earlier Electron demo) with a
React 18 + Tailwind UI and a Rust backend that calls `crabinfer-core` directly.
There is no Node runtime and no napi bridge.

```
React UI (src/)  ──invoke/listen──▶  Tauri commands (src-tauri/src/commands.rs)
                                         │  spawn_blocking
                                         ▼
                                   Backend (src-tauri/src/backend.rs)
                                         │
                                         ▼
                                   crabinfer-core (Metal on Apple Silicon)
```

- `src/api.ts` sets up `window.crabinfer` on top of `@tauri-apps/api` `invoke` and `listen`,
  so the components and hooks were carried over unchanged from the Electron demo.
- Each former Electron IPC channel has a matching command: `models:download` became `models_download`, and so on.
  Events keep their old names: `inference:stream-token` (`{ text, done }`),
  `models:download-progress`, `agent:tool-executed` and `agent:conversation-cleared`.
- Generation runs on Tauri's blocking pool. `inference_stop` sets a cancellation
  flag that the token loop checks after each token.
- Settings are saved to `<app data dir>/settings.json`, which is `~/Library/Application Support/dev.crabinfer.tauri-demo/` on macOS.
  Provider API keys are stored in the macOS Keychain and are never written to that JSON file.
- The tray menu, hide-on-close and the `Cmd+Shift+Space` global shortcut work as they do in Electron.

## Install the release DMG (Apple Silicon, macOS 13+)

Tagged releases attach `CrabInfer_<tag>_aarch64.dmg` (for example `CrabInfer_v1.2-rc1_aarch64.dmg`).
The app is **not signed with an Apple Developer ID and not notarized** (Developer ID signing is
tracked as SIGN-01 and planned). It is ad-hoc signed, so macOS blocks the first launch and you have
to allow it once.

1. Download the DMG from the project's GitHub release. Optionally check it:
   `shasum -a 256 CrabInfer_<tag>_aarch64.dmg` and compare with the line in `SHA256SUMS`
   attached to the same release.
2. Open the DMG, drag **CrabInfer** to **Applications**, eject the DMG.
3. Open CrabInfer. macOS says it can't verify that the app is free of malware. Click **Done**
   (not Move to Trash).
4. Open **System Settings > Privacy & Security**, scroll to Security, find "CrabInfer was
   blocked..." and click **Open Anyway**, then **Open**, and confirm with your password or Touch ID.
   macOS remembers the exception. Since macOS 15, Control-click > Open no longer bypasses
   this check, so the Settings route is the only one in the GUI.
5. If there is no Open Anyway button, or macOS says the app "is damaged and can't be opened",
   remove the quarantine flag and open it again:

   ```sh
   xattr -dr com.apple.quarantine /Applications/CrabInfer.app
   ```

   Only do this for a DMG downloaded from this project's release and checked against `SHA256SUMS`.

After each update macOS may ask again whether CrabInfer may use its saved API keys in the
Keychain (ad-hoc signatures change with every build, so the old Keychain permission does not carry
over). Click **Always Allow**.

The exact dialog wording above is to be confirmed in the v1.2 click-through.

## Prerequisites

- macOS on Apple Silicon, with Xcode command line tools, Rust stable and Node 20 or later.
- candle comes from the rev pin in the root `Cargo.toml` through the `crabinfer-core` path
  dependency; no candle checkout is needed. `src-tauri/` is its **own Cargo workspace** (not a
  member of the repo-root workspace) with its own `Cargo.lock`; `scripts/check-candle-pin.sh`
  checks that both lockfiles resolve the same candle rev.

## Run

```sh
cd examples/tauri-demo
npm install              # installs the pinned @tauri-apps/cli as well
npm run tauri dev        # Vite dev server + debug app with hot reload
```

To build the app bundle:

```sh
npm run tauri build -- --debug   # fast; target/debug/bundle/macos/CrabInfer.app
npm run tauri build              # release (thin LTO); target/release/bundle/...
```

`cargo tauri …` works the same way if you have `tauri-cli` installed.

- `CI=true npx tauri build --bundles app,dmg` skips the AppleScript that lays out the DMG window in
  Finder, which is useful in non-interactive shells (SSH, agents).
- The bundle is ad-hoc signed (`bundle.macOS.signingIdentity: "-"` in `src-tauri/tauri.conf.json`).
- Tagged releases build the DMG in `.github/workflows/release.yml` (job `build-tauri`). Tags that
  contain `-` (for example `v1.2-rc1`) are published as prereleases.

Models come from the shared CrabInfer store at
`~/Library/Application Support/CrabInfer/models/`, the same store the Electron and Swift apps use.
Use **Download** in the UI, or reuse models that are already there.

## Backend test (no GUI)

`src-tauri/tests/stream_e2e.rs` runs the same code path the commands use: it loads a local GGUF,
streams tokens, checks `stop()` cancellation and reads the stats. It is marked `#[ignore]` because it needs a real model.

```sh
cd examples/tauri-demo/src-tauri
cargo test --test stream_e2e -- --ignored --nocapture --test-threads=1
# CRABINFER_TEST_MODEL=/path/to/model.gguf to use a different model
```

## Behaviour carried over from Electron

- Metal is used only for `qwen2` and `qwen3` GGUFs. Other architectures, such as SmolLM2's
  `llama`, run on the CPU. Set `CRABINFER_FORCE_METAL=1` to force Metal.
- `llama` and unknown architectures use the ChatML template, not core's llama3 template.
- The agent is **passthrough**: one LLM round, facts kept in memory, no tool
  execution. This matches the Electron demo, where crabinfer-node does not wire up the tool loop.

## Desktop features

- A native notification is posted when a chat reply finishes by itself (not when you press Stop)
  while the window is hidden or another app is active. In `npm run tauri dev` notifications are
  attributed to Terminal, so test them on the bundled app. If no banner appears, check
  System Settings > Notifications > CrabInfer and your Focus settings.
- Each reply shows its stats: tok/s, time to first token, tokens generated, peak RSS (the
  process's peak resident memory since launch) and the backend (Metal or CPU).
- The backend badge shows which backend the loaded model uses and why (for example
  "qwen3 is Metal-validated" or "llama runs on CPU").
- Model load and download errors are shown inline instead of failing silently.
