# Add LLM Inference to Your iOS App

Run GGUF language models locally on iPhone and iPad with Metal GPU acceleration. This guide covers building the SDK from source, choosing a model that fits the device, streaming tokens in SwiftUI, stopping a generation, and handling memory and backgrounding.

> **Status (v1.2): simulator-validated only.** The SDK is tested on the iOS simulator (iPhone 17, iOS 27.2) on an Apple Silicon Mac. Nothing in this guide has been run on a physical iPhone or iPad yet. The memory limits and model recommendations below are not yet verified on a physical device. See [docs/validation/ios-sdk-v1.2.md](../validation/ios-sdk-v1.2.md) for what was tested and what was not.

## Prerequisites

- An Apple Silicon Mac with Xcode. Xcode 27.3 is the only version that has been verified. The Swift package needs swift-tools 5.9 and the iOS 17 SDK; older Xcode versions might work but are untested.
- The Metal Toolchain. Since Xcode 26 it is a separate download, and `./build.sh` stops with an error if it is missing:
  ```bash
  xcodebuild -downloadComponent MetalToolchain
  ```
- Rust with the two iOS targets:
  ```bash
  rustup target add aarch64-apple-ios aarch64-apple-ios-sim
  ```
- iOS 17.0 or later on the device or simulator. iOS 16 is not supported: candle's `gemv` kernel, which runs on every decode step, is a Metal 3.1 shader that iOS 16 cannot load.
- A GGUF model file. You can download one from the catalog in Step 4.

## Step 1: Build the SDK from source

There is no published Swift package release or prebuilt binary yet, so you build the SDK from a clone of the repository:

```bash
git clone git@github.com:lspecian/crabinfer.git
cd crabinfer
./build.sh
```

One run of `./build.sh` produces:

| Output | Location |
|---|---|
| `CrabInferCore.xcframework`, with an `ios-arm64` (device) slice and an `ios-arm64-simulator` slice | repository root |
| UniFFI Swift bindings | `crabinfer-swift/Sources/CrabInfer/Generated/` |
| Precompiled Metal shader libraries, one set per SDK | `generated/metallibs/iphoneos/` and `generated/metallibs/iphonesimulator/` |

There is no macOS slice and no x86_64 simulator slice. The Swift package is iOS-only, so build and test it with `xcodebuild` against an iOS destination, not with `swift build`. To skip the metallib step, run `./build.sh --skip-metallibs`.

### Add the package to your app

In Xcode, choose **File > Add Package Dependencies... > Add Local...** and select the `crabinfer-swift` directory inside your clone. Then add the `CrabInfer` library to your app target. The package finds the xcframework at `../CrabInferCore.xcframework`, so keep it inside the clone.

The demo app (`examples/ios-demo`) takes a different route. It links `CrabInferCore.xcframework` directly and compiles the generated bindings into the app, so its code uses the raw `CrabInferEngine` type instead of the `CrabInfer.Engine` wrapper this guide uses.

### Bundle the metallibs

Without precompiled metallibs, candle compiles its shaders at runtime on first use, which is slow. Copy the set that matches the platform you are building for into the app bundle. The demo does this with a Run Script build phase named "Copy CrabInfer metallibs". Adjust `SRC` to point at your clone:

```sh
SRC="$SRCROOT/path/to/crabinfer/generated/metallibs/$PLATFORM_NAME"
DST="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/metallibs"
if ls "$SRC"/*.metallib >/dev/null 2>&1; then
  mkdir -p "$DST" && cp "$SRC"/*.metallib "$DST"/
else
  echo "warning: no metallibs in $SRC (run ./build.sh); runtime shader compilation will be used"
fi
```

`$PLATFORM_NAME` is `iphoneos` or `iphonesimulator`, so each build gets the matching set. The demo target sets `ENABLE_USER_SCRIPT_SANDBOXING = NO` so that the script can read from outside the project. Pass the directory to the engine as `metallibPath` (Step 5).

### App size

The roughly 350 MB `libcrabinfer_core.a` is a static library before linking. In the demo, the linked Release executable is about 19 MB (about 15 MB after `strip -x`), and the whole `.app` is about 29 MB, 10 MB of which is metallibs. These numbers come from an unsigned build. No signed or thinned App Store size has been measured. See the validation record.

## Step 2: Detect device capabilities

```swift
import CrabInfer

let device = CrabInfer.getDevice()
print("""
  \(device.chipName) (\(device.chipVariant)), \(device.model)
  RAM: \(String(format: "%.1f", device.totalMemoryGB)) GB
  Metal GPU: \(device.hasMetalGPU ? "yes" : "no")
  Recommended: \(device.recommendedQuant), up to \(device.maxModelSizeB)B params
  Engine file-size cap: \(device.maxModelFileSizeBytes / 1_000_000) MB
  Context: \(device.recommendedContextLength) tokens
""")
```

On iOS, the recommendation and the catalog filter (`CrabInfer.catalogForDevice()`, `CrabInfer.recommendedModels()`) use the same memory estimate and budget as the engine's load-time check, so they do not offer a model the engine would refuse.

## Step 3: Choose a model that fits

iOS terminates an app that uses more than its per-app memory limit (jetsam), however much RAM the device has. The SDK plans against a budget of `min(0.55 x RAM, 6 GiB)` at a context of 2048 tokens. It compares that budget with an estimate of the model's peak memory, which includes the quantized weights, the KV cache, the load and decode transients, the tokenizer and runtime overhead. A model whose file fits can still be refused, because the peak is well above the file size.

| Device class | RAM | Approx. per-app limit (reported) | SDK budget | Engine file-size cap | Largest suggested model (catalog id) | Status |
|---|---|---|---|---|---|---|
| 4 GB iPhones (e.g. iPhone 12, iPhone 13) | 4 GB | ~2-2.5 GB | ~2.1 GB | 1.2 GB (borderline) | SmolLM2-360M Q8_0 (`smollm2-360m-q8`) | Not yet verified on a physical device |
| 6 GB iPhones (e.g. iPhone 14, iPhone 15) | 6 GB | ~3-4 GB | ~3.2 GB | 2.0 GB | Qwen3-1.7B Q4_K_M (`qwen3-1.7b-q4km`) | Not yet verified on a physical device |
| 8 GB iPhones (e.g. iPhone 15 Pro, iPhone 16 series, iPhone 17) and 8 GB iPads | 8 GB | ~6 GB | ~4.2 GB (phones), ~4.4 GB (iPads) | 2.8 GB | Qwen3-1.7B Q4_K_M (`qwen3-1.7b-q4km`) | Not yet verified on a physical device |
| M-series iPads with 12-16 GB (and any other iOS device with more than ~9 GB) | 12-16 GB | ~6 GB without the entitlement | 6 GiB | 4.0 GB | Qwen3-1.7B Q4_K_M (`qwen3-1.7b-q4km`). Larger models need the increased-memory-limit entitlement, which the SDK does not request. | Not yet verified on a physical device |
| Mac (Apple Silicon) | 8-192 GB | n/a | n/a | n/a | The Swift package is iOS-only. On a Mac, use the Rust crate, CLI, server, Node.js binding or Tauri: see the [server](server-quickstart.md), [Electron/Node.js](electron-quickstart.md) and [Tauri](../../examples/tauri-demo/README.md) guides. | Tested on the host (desktop paths) |

Notes on the table:

- **4 GB is borderline.** The 1.2 GB file cap leaves little headroom under a per-app limit of roughly 2-2.5 GB. Qwen3-0.6B Q4_K_M has an estimated peak of about 2.3 GB at ctx 2048, which is just over the ~2.1 GB budget, so the catalog offers only SmolLM2-360M there.
- **7B and 8B Q4 models do not fit under the ~6 GB per-app ceiling of an 8 GB iPhone.** The engine refuses them on every iOS device class, and no 7B/8B model is offered on iOS.
- **Qwen3-4B (`qwen3-4b-q4km`) is not offered on iOS, not even on iPads.** Its estimated peak at ctx 2048 is about 6.2 GB, 66 MB over the 6 GiB budget, mostly because of a decode-time transient.
- On 6 GB phones, Qwen3-1.7B fits with little room to spare: an estimated peak of about 3.1 GB against a ~3.2 GB budget.

### How the limit is enforced

- The per-app ceiling (~6 GB on 8 GB phones and on iPads) is a figure reported by the developer community, not an Apple specification. Nobody has checked it on a device for this SDK.
- The `com.apple.developer.kernel.increased-memory-limit` entitlement can raise the limit on some devices. The SDK does not request it and does not assume it.
- Two checks run when a model loads. The first is the file-size cap in the table: a larger file is refused with `CrabInferError.ModelTooLarge` before anything is read. It is a coarse first filter and is never the binding limit for a catalog model.
- The real guard is the second check, a memory pre-flight. On iOS, `loadModel` reads `os_proc_available_memory()`, lowers it to `Config.memoryLimitBytes` if you set a smaller limit, and compares it with the estimated peak. If the model will not fit, it throws `CrabInferError.OutOfMemory` and leaves the engine without a model. The message has this form:

  ```
  Out of memory: Model needs about <N> MB but only <M> MB is available to this app (<source>). Choose a smaller model or quantization; see the iOS quickstart device table. Try a smaller model, reduce context_length, or call unload_model() first.
  ```

  `<source>` is `iOS per-app limit (os_proc_available_memory)`, `EngineConfig.memory_limit_bytes` or `device available memory`.
- The simulator does not enforce jetsam, and `os_proc_available_memory()` returns 0 there, so without a `memoryLimitBytes` the simulator skips the check. A model that runs in the simulator tells you nothing about whether it fits on a device.
- A larger context than 2048 raises the KV cache and the peak. Recheck with `CrabInfer.estimateMemory(modelPath:contextLength:)` before you raise `contextLength`.

## Step 4: Download a model

```swift
let downloads = try CrabInfer.Downloads()

// Best catalog model per category for this device, or a specific id:
let model = CrabInfer.recommendedModels().first
    ?? CrabInfer.catalogModel(id: "smollm2-360m-q8")!
print("\(model.name): \(model.formattedSize), \(model.formattedParams) params")

let downloaded = try await downloads.download(model) { bytesDone, bytesTotal, phase in
    // Called off the main thread: hop to the main actor before updating UI.
    let percent = bytesTotal > 0 ? Int(Double(bytesDone) / Double(bytesTotal) * 100) : 0
    print("\(phase): \(percent)%")
}
print("Model saved to: \(downloaded.modelPath)")

// Later launches:
let path = downloads.modelPath(model.id)  // nil if not downloaded
```

`download` fetches both the GGUF file and its `tokenizer.json` into the same directory.

You can also use your own GGUF file. The engine needs a `tokenizer.json` next to it, in the same directory or one level up, and fails with `CrabInferError.TokenizationFailed` without one. Check the file with `CrabInfer.estimateMemory(modelPath:)` first: the catalog's fit check does not cover files from outside the catalog, though the load-time check still applies.

## Step 5: Load and run inference

```swift
let metallibs = Bundle.main.resourcePath.map { $0 + "/metallibs" } ?? ""

let config = CrabInfer.Config(
    modelPath: downloaded.modelPath,  // a non-empty path loads the model in init
    contextLength: 2048,
    metallibPath: metallibs
)

// Throws CrabInferError.OutOfMemory if the model will not fit (see Step 8).
let engine = try CrabInfer.Engine(config: config)

let info = try engine.modelInfo()
print("\(info.name): \(info.formattedParams) params, \(info.quantization)")

let response = try await engine.complete("What is Swift?", maxTokens: 200)
print(response)
```

To switch models later, call `engine.unload()` and then `try engine.loadModel(path:)`. Unload first so that the old model is not still resident while the new one loads.

### Streaming tokens

```swift
engine.reset()  // start a new, unrelated conversation with an empty KV cache

for try await token in engine.stream("Explain quantum computing simply") {
    print(token.text, terminator: "")
}
print()
```

`stream` returns a `TokenStream`, which conforms to `AsyncSequence`. Each token is produced by a blocking Rust call on a background task and is delivered off the main actor, so hop to the main actor before touching UI. The engine keeps its KV cache between calls, so call `reset()` before a new conversation.

### Stopping a generation

There are two ways to stop a generation. Both end it within a token or so: in the simulator tests, one more token was produced after the cancel.

```swift
// 1. Call cancel(). It is lock-free, safe on the main thread, and does nothing when idle.
engine.cancel()

// 2. Cancel the Swift Task that iterates the stream
//    (`output` is a main-actor String you display).
let generation = Task {
    for try await token in engine.stream(prompt) {
        await MainActor.run { output += token.text }
    }
}
// later, for example from a Stop button:
generation.cancel()
```

When you stop a generation either way, the stream ends with `nil`, the engine clears its stream state, and `lastStats` is recorded. The next `stream` call starts fresh. `cancel()` also stops a running `complete()`.

## Step 6: A minimal chat view

```swift
import SwiftUI
import CrabInfer

struct ChatView: View {
    let engine: CrabInfer.Engine

    @State private var messages: [(role: String, text: String)] = []
    @State private var input = ""
    @State private var generation: Task<Void, Never>?

    var body: some View {
        VStack {
            ScrollView {
                ForEach(Array(messages.enumerated()), id: \.offset) { _, msg in
                    HStack {
                        if msg.role == "user" { Spacer() }
                        Text(msg.text)
                            .padding(10)
                            .background(msg.role == "user" ? Color.blue : Color.gray.opacity(0.2))
                            .foregroundColor(msg.role == "user" ? .white : .primary)
                            .cornerRadius(12)
                        if msg.role == "assistant" { Spacer() }
                    }
                    .padding(.horizontal)
                }
            }

            HStack {
                TextField("Message", text: $input)
                    .textFieldStyle(.roundedBorder)
                if generation == nil {
                    Button("Send") { send() }
                        .disabled(input.isEmpty)
                } else {
                    Button("Stop") { engine.cancel() }
                }
            }
            .padding()
        }
    }

    private func send() {
        let text = input
        input = ""
        messages.append((role: "user", text: text))
        messages.append((role: "assistant", text: ""))
        let idx = messages.count - 1

        generation = Task {
            do {
                for try await token in engine.stream(text) {
                    messages[idx].text += token.text
                }
            } catch {
                messages[idx].text += "\n[\(error)]"
            }
            generation = nil
        }
    }
}
```

The view is main-actor isolated, so the loop body resumes on the main actor and can update `messages` directly. `examples/ios-demo` is a fuller version, with a model sheet, stop sequences and a device info bar.

## Step 7: Backgrounding

iOS does not allow GPU work in the background. A Metal command buffer submitted after the app leaves the foreground fails and can get the app killed. Stop inference before the app goes to the background and start it again when the app returns.

The simplest way is `EngineLifecycle`:

```swift
let lifecycle = CrabInfer.EngineLifecycle(engine: engine)
lifecycle.onSuspend = { idle in print("suspended, idle=\(idle)") }
lifecycle.onResume = { print("resumed") }
// Keep strong references to both the engine and the lifecycle: the lifecycle holds the engine weakly.
```

The lifecycle object:

- suspends the engine on `willResignActive` or `didEnterBackground`, once per foreground period. Suspending cancels the in-flight generation and waits up to `suspendTimeoutMs` (default 1500) for the GPU to go idle;
- resumes it on `didBecomeActive`;
- on `didReceiveMemoryWarning`, calls `cancel()` at once and then runs `reduceMemory()` off the main thread.

If you prefer to drive it yourself from SwiftUI's scene phase, this is what the demo does:

```swift
.onChange(of: scenePhase) { _, phase in
    switch phase {
    case .background: engine.suspend(timeoutMs: 1500)
    case .active:     engine.resume()
    default:          break  // .inactive: Control Center, alerts, app-switcher peeks
    }
}
```

`EngineLifecycle` already suspends on `.inactive`. The demo waits for `.background`, so that pulling down Control Center does not stop a reply. Choose whichever behaviour suits your app.

While the engine is suspended, `stream`, `nextToken`, `complete` and `loadModel` throw `CrabInferError.Suspended` ("Engine is suspended because the app is in the background. Call resume() when the app returns to the foreground."). After `resume()`, call `reset()` and start a new stream. The interrupted reply is not continued.

Never run inference from a `BGProcessingTask` or any other background task. Use background tasks only for model downloads.

In the simulator, the demo was backgrounded in the middle of a generation: the token count stayed frozen and the reply resumed on return. The simulator does not block background GPU work, so this shows that the SDK stops its own GPU work. It does not show how iOS on a device enforces the rule.

## Step 8: Memory pressure and refusal

Catch the refusal when you load a model, and fall back to a smaller one:

```swift
func loadBestFitting(_ candidates: [String], into engine: CrabInfer.Engine) throws -> String {
    for path in candidates {  // largest first
        do {
            try engine.loadModel(path: path)
            return path
        } catch CrabInferError.OutOfMemory(let message) {
            print("Skipping \(path): \(message)")
        }
    }
    throw CrabInferError.OutOfMemory(message: "No candidate model fits this device")
}
```

The simulator does not enforce a per-app limit. To test the refusal path there, set `memoryLimitBytes`:

```swift
let tight = CrabInfer.Config(modelPath: path, memoryLimitBytes: 64 * 1024 * 1024)
do {
    _ = try CrabInfer.Engine(config: tight)
} catch CrabInferError.OutOfMemory(let message) {
    print(message)  // "... only 64 MB is available to this app (EngineConfig.memory_limit_bytes) ..."
}
```

`memoryLimitBytes` can also lower the budget on a device, for example to leave room for the rest of your app.

At runtime, attach `EngineLifecycle` (Step 7) so that a memory warning cancels the generation and frees caches. You can also poll the pressure level:

```swift
switch engine.memoryState {
case .normal:   break
case .warning:  engine.reduceMemory()  // free caches
case .critical, .terminal:
    engine.cancel()
    engine.unload()                    // drop the model to keep the app alive
}
```

`reduceMemory()` can wait behind an in-flight token, so call it off the main thread. `cancel()` is always safe on the main thread.

Long prompts need extra scratch memory during prefill that the load-time estimate does not cover. Keep prompts well under the context length on small devices.

## Step 9: Generation statistics

```swift
if let stats = engine.lastStats {
    print("""
      Tokens: \(stats.tokensGenerated)
      Speed: \(String(format: "%.1f", stats.tokensPerSecond)) tok/s
      TTFT: \(String(format: "%.0f", stats.timeToFirstTokenMs)) ms
      Backend: \(stats.computeBackend)
      Peak memory: \(String(format: "%.0f", stats.peakMemoryMB)) MB
    """)
}
```

Speeds measured in the simulator do not reflect device performance. No on-device tok/s has been measured yet.

## Testing and the demo

- `examples/ios-demo`: a Chat-only demo app with a model catalog and downloads, streaming, a Stop button that calls `cancel()`, and scene-phase suspend/resume. The Assistant tab (agent, Siri intents, background tasks, Handoff) is not part of the v1.2 demo.
- `scripts/ios-swift-test.sh [--skip-build]`: runs the Swift package XCTest suite on the simulator: bindings, streaming, cancel, the OOM refusal and suspend/resume. The real-model tests use a local Qwen3-0.6B download by default. Set `CRABINFER_TEST_MODEL` to another GGUF path (with `tokenizer.json` next to it), or to an empty string to skip them.
- `scripts/ios-sim-smoke.sh [--skip-build]`: builds, installs and drives the demo app in the simulator, covering streaming, Stop, the OOM refusal and a background/foreground cycle.
- [docs/validation/ios-sdk-v1.2.md](../validation/ios-sdk-v1.2.md): what was verified (simulator only), sizes, and what is still open.

## Next steps

- **Smart routing:** fall back to a cloud or self-hosted provider when a model is too large for the device. See the [Smart Routing Guide](smart-routing.md).
- **Server:** run a larger model on a Mac and connect to it from the app. See the [Server Quickstart](server-quickstart.md).
