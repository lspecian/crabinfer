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

## Prerequisites

- macOS on Apple Silicon, with Xcode command line tools, Rust stable and Node 20 or later.
- The candle fork (`lspecian/candle`, branch `ios-metal-fix`) checked out as `../candle`, a sibling of
  this repo, the same as for the root workspace. `src-tauri/` is its **own Cargo workspace** (not a
  member of the repo-root workspace), so it repeats the root's candle `[patch]` with paths
  relative to itself.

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
- Native notifications for agent replies are not ported yet.
