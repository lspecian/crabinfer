# Tauri desktop app (phase 24, TAURI-01..05)

Date: 2026-12-23
Branch: v1.2-impl
Commits: local bundle and tests at `50947aec7a926d76d7f89d903dc764355d78076f`; green dry run at `9044ec4476fbcdb74c7413612e3cad6293a7e317` (50947ae plus the `--bundles app,dmg` fix to `release.yml`, no app code change)
Host: Apple M4 Max, macOS 27.2.1 (26B131)

The automated checks below were run on that host and on GitHub-hosted `macos-26` runners. The click-through at the end is for the owner to fill in, using the app installed from the RC DMG.

## Pins
| | Value | Notes |
|---|---|---|
| candle | `cc239bac21d30d26ca300a145390cce8b8d8f592` (lspecian/candle) | `scripts/check-candle-pin.sh`: `candle pin OK` (root and `examples/tauri-demo/src-tauri/Cargo.lock` agree) |
| App identifier | `dev.crabinfer.tauri-demo` | product name `CrabInfer`, binary `Contents/MacOS/crabinfer-tauri-demo` |
| Signing | ad-hoc (`signingIdentity: "-"`), hardened runtime on | no Developer ID, no notarization (SIGN-01 is out of scope) |
| Target | aarch64-apple-darwin only | no Intel or universal build |

## How to reproduce
```
cd examples/tauri-demo
npm ci && npm run build
cd src-tauri
cargo test --locked --lib                                                            # 11 unit tests
cargo test --locked --test stream_e2e -- --ignored --nocapture --test-threads=1      # real models (see below)
cd ..
CI=true npx tauri build --ci --bundles app,dmg -- --locked                           # local bundle
APP=src-tauri/target/release/bundle/macos/CrabInfer.app
codesign --verify --deep --strict --verbose=2 "$APP"
codesign -dv "$APP" 2>&1 | grep Signature=adhoc
lipo -archs "$APP"/Contents/MacOS/*
spctl -a -vv "$APP"                                                                  # expected: rejected
hdiutil verify src-tauri/target/release/bundle/dmg/*.dmg
open -n "$APP"; sleep 15; pgrep -f 'CrabInfer.app/Contents/MacOS'; osascript -e 'quit app "CrabInfer"'

# from the repo root
bash scripts/check-release-dmg.sh && bash scripts/check-runner-labels.sh && bash scripts/check-candle-pin.sh
actionlint .github/workflows/*.yml
gh workflow run release.yml --ref v1.2-impl                                          # dry run, nothing is released
gh run download <run-id> -n desktop-dmg -D <dir>
hdiutil attach -nobrowse -readonly -mountpoint <mnt> <dir>/CrabInfer_v0.0.0-dryrun_aarch64.dmg
```
The e2e test uses `~/Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km` (Qwen3-0.6B Q4_K_M) and `.../smollm2-360m-q8` (SmolLM2-360M-Instruct Q8_0).

## Automated evidence
| Req | What | Evidence | Result |
|---|---|---|---|
| TAURI-01, 03, 04 | Unit tests | `cargo test --locked --lib`: 11 passed (6 `notify::`, 5 `backend::` incl. `load_error_leaves_unloaded`, `load_garbage_gguf_errors`) | pass |
| TAURI-01, 03, 04 | stream_e2e, Qwen3-0.6B Q4_K_M | `LoadInfo { backend: "Metal", architecture: "qwen3", reason: "qwen3 is Metal-validated" }`, loaded in 0.83 s; turn 1 MaxTokens 64 tok, 236.5 tok/s, TTFT 23 ms, peak RSS 618 MB; turn 2 248.3 tok/s, TTFT 13 ms, peak RSS 620 MB; stop: Stopped after 5 tokens; Eos case: `Eos`; max-tokens 8: MaxTokens after exactly 8 tokens | pass |
| TAURI-03, 04 | stream_e2e, SmolLM2-360M Q8_0 | `LoadInfo { backend: "CPU", architecture: "llama", reason: "llama runs on CPU (not on the Metal-validated list)" }`; MaxTokens 64 tok, 82.2 tok/s, TTFT 164 ms, peak RSS 1004 MB, backend CPU | pass |
| TAURI-05 | Local bundle | `CrabInfer.app` 19.89 MiB (binary 20,722,528 bytes), `CrabInfer_0.1.0_aarch64.dmg` 7.31 MiB (7,661,489 bytes); `codesign --verify --deep --strict`: `valid on disk`, `satisfies its Designated Requirement`; `codesign -dv`: `flags=0x10002(adhoc,runtime)`, `Signature=adhoc`, `TeamIdentifier=not set`; `lipo -archs`: `arm64`; `hdiutil verify`: checksum VALID | pass |
| TAURI-05 | Gatekeeper assessment (local) | `spctl -a -vv`: `CrabInfer.app: rejected` (exit 3), as expected for ad-hoc signing | expected |
| TAURI-05 | Launch smoke (local) | `open -n`; process `.../CrabInfer.app/Contents/MacOS/crabinfer-tauri-demo` alive after 15 s; quit via AppleScript, process gone. Hardened runtime + ad-hoc did not crash on launch, `hardenedRuntime` left on | pass |
| TAURI-05 | Static workflow checks | `check-release-dmg.sh`: `release DMG wiring OK`; `check-runner-labels.sh`: `runner labels OK`; `actionlint .github/workflows/*.yml`: clean | pass |
| TAURI-05 | Dry run, first try (50947ae) | https://github.com/lspecian/crabinfer/actions/runs/51422630132: build-tauri ran its steps on attempt 3 and failed in "Verify signature, architecture and image" with `CrabInfer.app: No such file or directory`. The cause was that with `--bundles dmg` alone the bundler deletes `bundle/macos/CrabInfer.app` after making the image (`Cleaning .../CrabInfer.app`). Fixed in 9044ec4 (`--bundles app,dmg`, guarded by `check-release-dmg.sh`). Attempts 1 and 2 were runner-less cancels | fixed |
| TAURI-05 | Dry run, `workflow_dispatch` on v1.2-impl (9044ec4) | https://github.com/lspecian/crabinfer/actions/runs/51442625818, conclusion `success` on attempt 4. Desktop DMG (aarch64), XCFramework, Rust x4, Node x4: success. GitHub Release (create-release), Docker, Publish npm, Publish crates.io: skipped. Retries: attempt 1 had XCFramework and Rust x86_64-apple-darwin runner-less; attempts 2 and 3 had Rust x86_64-apple-darwin runner-less (0 steps); attempt 4 all green. `gh release list` unchanged (only v1.1), no tag pushed | pass |
| TAURI-05 | Dry-run DMG artifact | `desktop-dmg` -> `CrabInfer_v0.0.0-dryrun_aarch64.dmg`, 7,676,558 bytes, SHA256 `27fe67fca3bf06aaf912b6c295a7719a204227482fda8576e3cb4e1811edcf95`; `hdiutil verify` VALID; mounted read-only: `CrabInfer.app` and `Applications -> /Applications` present; app `valid on disk`, `satisfies its Designated Requirement`, `flags=0x10002(adhoc,runtime)`, `Signature=adhoc`, `TeamIdentifier=not set`; `lipo -archs` `arm64`; `CFBundleShortVersionString` 0.0.0 | pass |
| TAURI-05 | PR #2 CI | 50947ae: https://github.com/lspecian/crabinfer/actions/runs/51422646867 green on attempt 3 (Check Tauri Demo App and Build & Test macOS-ARM64 runner-less on attempt 1, macOS-ARM64 again on attempt 2). 9044ec4: https://github.com/lspecian/crabinfer/actions/runs/51442639741 green on attempt 1. "Check release DMG wiring" (Linux job) and "Run backend unit tests (no model)" (Check Tauri Demo App) both success | pass |

## RC release (filled by 24-06)
| Item | Value |
|---|---|
| Tag | |
| Run URL | |
| `isPrerelease` | |
| Assets | |
| SHA256 of the DMG | |

## Click-through checklist (TAURI-02)
Run this on the **app installed from the RC DMG**, downloaded with Safari so the file is quarantined and Gatekeeper is exercised. Do not use `tauri dev` or the local bundle: notifications and Gatekeeper only behave like they will for users in the installed app.

| Environment | Value |
|---|---|
| Date | |
| macOS version (`sw_vers`) | |
| Chip | |
| Build / tag | |
| How the DMG was downloaded | Safari (quarantine set) / other: |

| ID | Step | Expected | Result | Notes |
|---|---|---|---|---|
| I1 | Open the DMG, drag CrabInfer to Applications, open it from Applications. When Gatekeeper blocks it, go to System Settings > Privacy & Security and click "Open Anyway", then confirm. | The first open is blocked, "Open Anyway" appears, and after confirming the app opens. Later opens work without a prompt. Write down the exact dialog text. | | |
| L1 | Download (if needed) and load Qwen3-0.6B Q4_K_M. | Badge shows `qwen3 · Metal`. | | |
| L2 | Load SmolLM2-360M (llama architecture). | Badge shows CPU, with the reason (llama is not on the Metal-validated list). | | |
| L3 | Load a bad file (for example a renamed text file as `.gguf`) or a model too large for this Mac. | An inline, dismissible error appears in the sidebar. Afterwards the UI shows no model loaded and the app still works. | | |
| C1 | Load Qwen3-0.6B and send a prompt. | The reply streams. The stats bar shows tok/s, TTFT, peak RSS, backend and token count. Write down the Activity Monitor "Memory" value for CrabInfer next to the peak RSS shown. | | |
| S1 | Start a long reply and press Stop mid-reply, with CrabInfer focused or not. | Generation stops within a few tokens, stats are still shown, and **no** notification appears. | | |
| N1 | Ask for a long reply, then press Cmd+Tab to Finder right away. | When the reply ends, a banner appears. Clicking it brings CrabInfer to the front. If no banner shows but the notification is in Notification Center, record that (Pitfall 7: an app that is hidden but still frontmost may deliver silently); it is recorded, not a failure. | | |
| N2 | Send a prompt and keep the CrabInfer window focused until the reply ends. | No notification. | | |
| D1 | Download a small model that is not downloaded yet. | A progress bar moves, the download completes, and the model loads. | | |
| D2 | Turn Wi-Fi off, then start downloading a small model that is not downloaded yet. | An error is shown, the row recovers (can be retried), and nothing stays stuck as "downloading". | | |
| G1 | In Settings, change a setting and enter an API key. Quit (tray > Quit) and relaunch. | Both are kept after the relaunch. Note whether a Keychain prompt appeared and what it said. | | |
| T1 | Use the tray icon: left-click it twice, open its menu, use Clear, then Quit. | Left-click toggles the window. The menu shows the loaded model and backend. Clear clears the chat. Quit quits the app. | | |
| K1 | From another app, press Cmd+Shift+Space twice. | The CrabInfer window appears, then hides again. | | |
| W1 | Close the window with the red button, then click the CrabInfer Dock icon. | The app keeps running after the close, and the Dock click shows the window again. | | |
| R1 | Load SmolLM2-360M (CPU) and ask for a very long answer (for example "Write a detailed 3000-word essay on the history of the printing press"). | The reply runs past 120 s and completes or hits the token limit, with no "timed out" error. | | |

## Not verified
- The signed and notarized flow (Developer ID, stapling): SIGN-01, out of scope for v1.2.
- Intel or universal builds: only aarch64 is built.
- Gatekeeper wording on macOS versions before 15: only the macOS the owner uses for the click-through is recorded.
