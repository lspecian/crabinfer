# iOS SDK refresh (phase 19, IOS-01..06)

Date: 2026-12-23
Branch: v1.2-p19

Everything below ran on the iOS simulator on an M4 Max host. Nothing was run on a physical iPhone or iPad (see "Not verified").

> **Update (19-02c):** the candle pin moved to `91dc258305bed5fc26ea3ab1e61afed4532324e4`, which keeps GGUF token embeddings quantized. That lowers the memory estimates: Qwen3-0.6B Q4_K_M is now about 2.2-2.3 GB at ctx 2048, not the 2861 MB quoted below, and qwen3-1.7b is offered on 6 and 8 GB phones. `./build.sh`, `scripts/ios-swift-test.sh --skip-build` (9/9) and `scripts/ios-sim-smoke.sh` (pass) were rerun on that pin. The current device/model table is in [the iOS quickstart](../guides/ios-quickstart.md). The other numbers below are from the original b332035e runs.

## Pins
| | Value | Notes |
|---|---|---|
| candle | `b332035e6a50d2134c9a3de75627b9c39ecf7c96` (lspecian/candle `v1.2-rebase`) | read from Cargo.toml by build.sh; metallib sources come from the same rev via cargo metadata |
| UniFFI | 0.28.3 | no bump needed, generated Swift compiles in Swift 5 mode (UNIFFI-01 not pulled forward) |
| Xcode | 27.3 (27C47), Metal Toolchain 27C47 | the toolchain is a separate download (`xcodebuild -downloadComponent MetalToolchain`) |
| Simulator | iPhone 17, iOS 27.2 (24B8117) | the newest installed runtime that has a device with that name |
| Minimum iOS | 17.0 | build.sh, build-metallibs.sh, Package.swift and the demo project agree; see below |

### Why iOS 17 and not 16
gemv, mlx_sort and scaled_dot_product_attention compile only as metal3.1, which needs iOS 17 at runtime. candle loads gemv on the normal decode path: `call_mlx_gemm` dispatches to `call_mlx_gemv` whenever `m == 1` or `n == 1`, which is every single-token float matmul. The demo log confirms it: `[Candle] OK loaded metallib: gemv.metallib` appears during a plain Qwen3-0.6B Q4_K_M chat. iOS 16 could not run the engine, so the minimum was raised instead of documenting a partial iOS 16 mode.

## How to reproduce
```
./build.sh                                   # xcframework (2 slices), bindings, 16+16 metallibs
scripts/ios-swift-test.sh [--skip-build]     # Swift package XCTest on the simulator (9 tests)
scripts/ios-sim-smoke.sh [--skip-build]      # demo app: build, install, stream, cancel, OOM, background/foreground
cargo test -p crabinfer-core --locked --test ios_engine_e2e -- --ignored --nocapture   # host, real model
```
The model defaults to `~/Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km` (Qwen3-0.6B Q4_K_M, 378 MB). Logs: `target/xcode/ios-swift-test.log`, `target/xcode/ios-sim-smoke/{stdout,stderr,xcodebuild}.log`.

## Results
| Req | What | Evidence | Result |
|---|---|---|---|
| IOS-01 | One-command rebuild of xcframework + bindings | `./build.sh`: slices `ios-arm64`, `ios-arm64-simulator`; 16 metallibs per SDK; clean-tree rebuild verified (19-01) | pass |
| IOS-02 | Demo builds and streams on the simulator | Debug simulator build, unsigned, `** BUILD SUCCEEDED **`; smoke `stream ok tokens=10 backend=Metal(...)`; 4 smoke runs passed (1 full, 3 `--skip-build`) | pass (simulator) |
| IOS-03 | Cancel stops within a few tokens | SDK `engine.cancel()`: 1 token after cancel; Swift Task cancel: 0 delivered, engine stopped at 6; demo Stop button path: `after_cancel=1` in every run | pass (simulator) |
| IOS-04 | Memory pre-flight refuses a model that won't fit | 64 MB `memoryLimitBytes`: `OutOfMemory`, model not loaded, main engine unaffected (SDK test and demo) | pass via `memory_limit_bytes` only; the simulator has no per-app limit |
| IOS-05 | Background stops GPU work, foreground resumes | demo backgrounded mid-generation by launching Settings: `suspend` reached idle, token counter frozen (e.g. 71 at suspend, 71 at foreground after 3 s), same pid, new reply streamed after resume, no crash report | pass (simulator) |
| IOS-06 | Device/model table matches the ~6 GB ceiling | structural estimate and tiers (19-02b, 19-02c); quickstart table (19-05), every iPhone/iPad row marked not yet verified on a physical device | documented, not verified on a device |

### Simulator facts
| Item | Value |
|---|---|
| Compute backend in the simulator | Metal (`Metal(MetalDevice(DeviceId(n)))`) |
| Metallibs | 16 bundled from `generated/metallibs/iphonesimulator` by a relative Run Script phase; 9 loaded in a chat session (affine, binary, cast, gemv, indexing, mlx_gemm, quantized, reduce, unary); no `[Candle] Compiling`, `metallib not found` or `FAILED to load metallib` lines |
| Tokens after cancel | SDK test 1 (recorded 5, final 6); demo 1 in all 4 runs |
| OOM message | `Out of memory: Model needs about 2861 MB but only 64 MB is available to this app (EngineConfig.memory_limit_bytes). Choose a smaller model or quantization; see the iOS quickstart device table. Try a smaller model, reduce context_length, or call unload_model() first.` |
| `os_proc_available_memory` in the simulator | 0 (`iOS memory budget: no source available, skipping pre-flight` without a limit; `os_proc_available=0 MB, memory_limit=64 MB` with one) |
| Structural estimate, Qwen3-0.6B Q4_K_M, ctx 2048 | peak 2861 MB, steady 1774 MB |
| Background tokens frozen | yes, in every run (suspend returned idle, generating was true at suspend) |
| Crash reports | none new under `~/Library/Logs/DiagnosticReports` |

## Sizes
| Artifact | Bytes | Size |
|---|---|---|
| `libcrabinfer_core.a` aarch64-apple-ios (pre-link static lib) | 366,935,848 | 350M |
| `libcrabinfer_core.a` aarch64-apple-ios-sim (pre-link static lib) | 365,683,160 | 349M |
| Linked app executable, Release, iphoneos (unsigned, arm64) | 19,465,424 | 19M |
| Linked app executable, Release, iphoneos, after `strip -x` | 15,184,608 | 15M |
| Whole `CrabInferDemo.app`, Release, iphoneos | | 29M (of which metallibs 10M) |
| Linked app executable, Release, iphonesimulator (arm64) | 19,333,568 | 18M |
| Linked app executable, Release, iphonesimulator, after `strip -x` | 15,054,344 | 15M |
| Whole `CrabInferDemo.app`, Release, iphonesimulator | | 29M (of which metallibs 10M) |

The 350 MB static library dead-strips to a 19 MB executable (15 MB with local symbols stripped). The unsigned `-sdk iphoneos` build (`CODE_SIGNING_ALLOWED=NO`, `generic/platform=iOS`) succeeded. The Release simulator build needs `ARCHS=arm64` with the generic destination, because the xcframework has no x86_64 simulator slice. No IPA, App Thinning or App Store size is possible without a Developer ID.

## Not verified
- No physical iPhone or iPad run. Not verified: jetsam limits, the real per-app memory ceiling and what `os_proc_available_memory` returns on device, the pre-flight against that value, background-GPU enforcement (the simulator allows GPU work in the background; these runs prove our code stops it, not that iOS would), on-device tok/s, thermal behaviour.
- No signed or thinned IPA size.
- Simulator tok/s is not representative and is not recorded.
- iOS 16 is not supported (see above); iOS 17 itself was not tested, only the iOS 27.2 simulator.

## Notes
- The demo is Chat-only for v1.2. The `Assistant/` sources (agent, intents, background tasks, Handoff) were never in the target and stay on disk for v1.3.
- `.github/workflows/release.yml` still builds its own xcframework (with a macOS slice) instead of calling `build.sh`.
- The smoke's first reply (`Hi! ` + U+FFFD) ends in a replacement character, probably an emoji whose bytes span two tokens being decoded per token. Cosmetic, not investigated.
