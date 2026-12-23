// SmokeRunner.swift
// CrabInferDemo
//
// Automated smoke mode for scripts/ios-sim-smoke.sh. It runs only when the
// environment variable CRABINFER_SMOKE_MODEL_ID is set (the script passes it
// as SIMCTL_CHILD_CRABINFER_SMOKE_MODEL_ID). It drives the same view-model
// methods the UI uses and prints one "SMOKE ..." line per step to stdout.
//
// Background check: nothing here relies on a timer while the app is in the
// background (the process may be suspended). The scene-phase handlers call
// didSuspend / didResume, and the token counter is compared across them.

import Foundation
import Darwin

@MainActor
final class SmokeRunner {
    private unowned let vm: InferenceViewModel
    private let modelId: String
    private var resumeContinuation: CheckedContinuation<Void, Never>?
    private var resumed = false
    private var suspendedTokens: Int?

    private init(vm: InferenceViewModel, modelId: String) {
        self.vm = vm
        self.modelId = modelId
    }

    static func startIfRequested(vm: InferenceViewModel) {
        guard vm.smoke == nil,
              let id = ProcessInfo.processInfo.environment["CRABINFER_SMOKE_MODEL_ID"],
              !id.isEmpty else { return }
        setvbuf(stdout, nil, _IONBF, 0)
        let runner = SmokeRunner(vm: vm, modelId: id)
        vm.smoke = runner
        Task { @MainActor in await runner.run() }
    }

    // MARK: - Output

    private func say(_ line: String) {
        print("SMOKE \(line)")
        fflush(stdout)
    }

    private func fail(_ step: String, _ detail: String) -> Never {
        say("\(step) FAIL \(detail)")
        say("DONE fail \(step)")
        exit(1)
    }

    private func oneLine(_ text: String, limit: Int = 60) -> String {
        let flat = text.replacingOccurrences(of: "\n", with: " ")
        return String(flat.prefix(limit))
    }

    /// Poll (on the main actor, so the UI path keeps running) until `done`.
    private func waitUntil(timeout: TimeInterval, _ done: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while !done() {
            if Date() > deadline { return false }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return true
    }

    // MARK: - Steps

    func run() async {
        say("start model=\(modelId) pid=\(getpid())")

        // 1. Load from Documents/models/<id>/
        vm.refreshDownloadedModels()
        guard vm.downloadedModelIds.contains(modelId) else {
            fail("load", "no model.gguf + tokenizer.json in Documents/models/\(modelId)")
        }
        await vm.loadModel(id: modelId)
        guard vm.isModelLoaded else {
            fail("load", vm.lastLoadError ?? vm.modelStatus)
        }
        say("load ok status=\(oneLine(vm.modelStatus, limit: 120))")

        // 2. Stream a short reply
        var start = vm.producedTokens.value
        await vm.sendMessage("Say hello in five words.")
        let streamed = vm.producedTokens.value - start
        let reply = vm.messages.last?.content ?? ""
        let backend = vm.messages.last?.stats?.computeBackend ?? "unknown"
        guard streamed >= 4 else { fail("stream", "tokens=\(streamed)") }
        say("stream ok tokens=\(streamed) backend=\(backend) text=\(oneLine(reply))")

        // 3. Stop -> cancel() during a long generation
        start = vm.producedTokens.value
        let long = Task { @MainActor in
            await self.vm.sendMessage("Write a long story about a crab.")
        }
        let gotFive = await waitUntil(timeout: 120) { self.vm.producedTokens.value - start >= 5 }
        guard gotFive else { fail("cancel", "fewer than 5 tokens within 120 s") }
        vm.stopGenerating()
        let recorded = vm.producedTokens.value - start
        await long.value
        let final = vm.producedTokens.value - start
        let afterCancel = final - recorded
        guard afterCancel <= 3 else { fail("cancel", "after_cancel=\(afterCancel)") }
        say("cancel ok recorded=\(recorded) final=\(final) after_cancel=\(afterCancel)")

        // 4. Oversized load is refused with a clear message (separate engine)
        let modelPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("models/\(modelId)/model.gguf").path
        let oom: Result<Void, Error> = await Task.detached {
            do {
                let config = EngineConfig(
                    modelPath: "", maxTokens: 16, temperature: 0.7, topP: 0.9,
                    contextLength: 2048, useMetal: true,
                    memoryLimitBytes: 64 * 1024 * 1024, metallibPath: ""
                )
                let small = try CrabInferEngine(config: config)
                try small.loadModel(modelPath: modelPath)
                return .success(())
            } catch {
                return .failure(error)
            }
        }.value
        switch oom {
        case .success:
            fail("oom", "64 MB limit load succeeded")
        case .failure(let error):
            guard case CrabInferError.OutOfMemory(let msg) = error else {
                fail("oom", "expected OutOfMemory, got \(error)")
            }
            say("oom ok msg=\(oneLine(msg, limit: 400))")
        }
        guard vm.isModelLoaded else { fail("oom", "main engine lost its model") }

        // 5. Background / foreground: keep generating until the script
        // backgrounds the app; the scene-phase handlers do the rest.
        // The model may end a reply (EOS) before the background transition
        // arrives, so start a new reply until the suspend has happened.
        start = vm.producedTokens.value
        let bg = Task { @MainActor in
            for _ in 0..<20 where self.suspendedTokens == nil {
                await self.vm.sendMessage(
                    "Count from 1 to 1000, one number per line, with no other text.",
                    maxTokens: 1500
                )
            }
        }
        let gotThree = await waitUntil(timeout: 120) { self.vm.producedTokens.value - start >= 3 }
        guard gotThree else { fail("background", "generation did not start") }
        say("ready_for_background")

        if !resumed {
            await withCheckedContinuation { self.resumeContinuation = $0 }
        }
        await bg.value

        start = vm.producedTokens.value
        await vm.sendMessage("Name one color.")
        let resumedTokens = vm.producedTokens.value - start
        guard resumedTokens >= 1 else { fail("resume_stream", "tokens=\(resumedTokens)") }
        say("resume_stream ok tokens=\(resumedTokens) text=\(oneLine(vm.messages.last?.content ?? ""))")

        say("DONE pass")
        exit(0)
    }

    // MARK: - Scene-phase hooks (called by InferenceViewModel)

    func didSuspend(idle: Bool, generating: Bool, tokens: Int) {
        suspendedTokens = tokens
        say("background suspended idle=\(idle) generating=\(generating) tokens=\(tokens)")
    }

    func didResume(tokensAfter: Int) {
        guard suspendedTokens != nil else { return }
        say("foreground tokens_after=\(tokensAfter)")
        say("foreground resumed pid=\(getpid())")
        resumed = true
        if let c = resumeContinuation {
            resumeContinuation = nil
            c.resume()
        }
    }
}
