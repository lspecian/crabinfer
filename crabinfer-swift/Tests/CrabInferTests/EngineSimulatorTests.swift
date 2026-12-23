import XCTest
import UIKit
@testable import CrabInfer

/// Real-model tests for the Swift SDK on the iOS simulator.
///
/// Needs a small local GGUF with `tokenizer.json` next to it:
///   CRABINFER_TEST_MODEL     path to the .gguf (skipped when unset or missing)
///   CRABINFER_TEST_METALLIBS directory with the iphonesimulator metallibs
///                            (optional; empty = runtime shader compilation)
/// xcodebuild forwards `TEST_RUNNER_<NAME>` from its own environment as
/// `<NAME>`; `scripts/ios-swift-test.sh` sets both.
///
/// Simulator runs are functional smoke tests only: no jetsam, background GPU
/// submission is not blocked, and tok/s is not representative.
final class EngineSimulatorTests: XCTestCase {

    private static let longPrompt =
        "Write a long, detailed story about a crab who builds a lighthouse. Use many paragraphs."

    private var modelPath: String!
    private var metallibPath = ""

    override func setUpWithError() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["CRABINFER_TEST_MODEL"], !path.isEmpty else {
            throw XCTSkip("CRABINFER_TEST_MODEL not set")
        }
        guard FileManager.default.isReadableFile(atPath: path) else {
            throw XCTSkip("CRABINFER_TEST_MODEL not readable from the simulator: \(path)")
        }
        modelPath = path
        if let libs = env["CRABINFER_TEST_METALLIBS"], !libs.isEmpty,
           FileManager.default.fileExists(atPath: libs) {
            metallibPath = libs
        }
    }

    // MARK: - Helpers

    private func makeEngine(memoryLimitBytes: UInt64 = 0) throws -> CrabInfer.Engine {
        let config = CrabInfer.Config(
            modelPath: "",
            maxTokens: 256,
            temperature: 0,
            contextLength: 2048,
            useMetal: true,
            memoryLimitBytes: memoryLimitBytes,
            metallibPath: metallibPath
        )
        return try CrabInfer.Engine(config: config)
    }

    private func loadedEngine() throws -> CrabInfer.Engine {
        let engine = try makeEngine()
        try engine.loadModel(path: modelPath)
        XCTAssertTrue(engine.isModelLoaded)
        return engine
    }

    private func logBackend(_ engine: CrabInfer.Engine, _ test: String = #function) {
        let backend = engine.lastStats?.computeBackend ?? "none"
        print("CRABINFER_BACKEND=\(backend) test=\(test)")
    }

    /// Stream up to `limit` tokens; returns (count, text).
    @discardableResult
    private func streamTokens(_ engine: CrabInfer.Engine, _ prompt: String, limit: Int) async throws -> (Int, String) {
        var count = 0
        var text = ""
        for try await token in engine.stream(prompt) {
            count += 1
            text += token.text
            if count >= limit { break }
        }
        return (count, text)
    }

    /// Poll until `counter` reaches `target` or the consuming task ends.
    private func waitForCount(_ counter: Counter, _ target: Int, timeout: TimeInterval = 180) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while counter.value < target && !counter.finished {
            if Date() > deadline {
                XCTFail("timed out waiting for \(target) tokens (got \(counter.value))")
                return
            }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
    }

    private func waitUntil(timeout: TimeInterval = 5, _ condition: () -> Bool) async throws -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            if Date() > deadline { return false }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        return true
    }

    private func startCountingStream(_ engine: CrabInfer.Engine, _ counter: Counter) -> Task<Int, Error> {
        Task.detached {
            defer { counter.finish() }
            var n = 0
            for try await _ in engine.stream(Self.longPrompt) {
                n += 1
                counter.set(n)
            }
            return n
        }
    }

    // MARK: - Tests

    func testStreamsTokens() async throws {
        let engine = try loadedEngine()
        engine.reset()
        let (count, text) = try await streamTokens(engine, "Say hello in five words.", limit: 24)
        // Close the stream so lastStats covers it.
        engine.reset()
        logBackend(engine)
        print("CRABINFER_STREAM tokens=\(count) text=\(text.debugDescription)")
        XCTAssertGreaterThanOrEqual(count, 4)
        XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        let generated = engine.lastStats?.tokensGenerated ?? 0
        XCTAssertGreaterThan(generated, 0)
    }

    func testCancelStopsWithinThreeTokens() async throws {
        let engine = try loadedEngine()
        engine.reset()
        let counter = Counter()
        let task = startCountingStream(engine, counter)

        try await waitForCount(counter, 5)
        XCTAssertFalse(counter.finished, "stream ended before the cancel point")
        let recorded = counter.value
        engine.cancel()
        let final = try await task.value
        logBackend(engine)
        print("CRABINFER_CANCEL recorded=\(recorded) final=\(final) after_cancel=\(final - recorded)")

        XCTAssertTrue(counter.finished)
        XCTAssertLessThanOrEqual(final - recorded, 3)
        XCTAssertLessThan(final, 256, "stream ran to maxTokens instead of stopping")

        engine.reset()
        let (count, _) = try await streamTokens(engine, "Name four colors.", limit: 4)
        XCTAssertEqual(count, 4, "a new stream after cancel must work")
    }

    func testTaskCancellationStopsEngine() async throws {
        let engine = try loadedEngine()
        engine.reset()
        let counter = Counter()
        let task = startCountingStream(engine, counter)

        try await waitForCount(counter, 5)
        XCTAssertFalse(counter.finished, "stream ended before the cancel point")
        let recorded = counter.value
        task.cancel()
        let final = try await task.value

        let statsAfter = engine.lastStats?.tokensGenerated
        try await Task.sleep(nanoseconds: 500_000_000)
        let statsLater = engine.lastStats?.tokensGenerated
        logBackend(engine)
        print("CRABINFER_TASK_CANCEL recorded=\(recorded) final=\(final) stats_tokens=\(statsAfter.map(String.init) ?? "nil") stats_tokens_500ms=\(statsLater.map(String.init) ?? "nil")")

        XCTAssertLessThanOrEqual(final - recorded, 3)
        XCTAssertNotNil(statsAfter, "Rust stream was not closed after Task cancellation")
        XCTAssertEqual(statsAfter, statsLater, "engine kept generating after Task cancellation")
        if let statsAfter {
            XCTAssertLessThanOrEqual(Int(statsAfter), recorded + 3)
        }

        // The cancelled stream left a clean engine: a new stream works even
        // without reset().
        let (count, _) = try await streamTokens(engine, "Name four animals.", limit: 4)
        XCTAssertEqual(count, 4, "a new stream after Task cancellation must work")
        engine.reset()
    }

    func testOversizedModelRefused() async throws {
        let limit: UInt64 = 64 * 1024 * 1024
        let small = try makeEngine(memoryLimitBytes: limit)
        var message = ""
        XCTAssertThrowsError(try small.loadModel(path: modelPath)) { error in
            guard case CrabInferError.OutOfMemory(let msg) = error else {
                XCTFail("expected CrabInferError.OutOfMemory, got \(error)")
                return
            }
            message = msg
        }
        print("CRABINFER_OOM message=\(message.debugDescription)")
        XCTAssertTrue(message.contains("MB"), message)
        // 19-02b pre-flight wording
        XCTAssertTrue(message.contains("Model needs about"), message)
        XCTAssertTrue(message.contains("only 64 MB is available to this app"), message)
        XCTAssertTrue(message.contains("EngineConfig.memory_limit_bytes"), message)
        XCTAssertFalse(message.contains(".."), message)
        XCTAssertFalse(small.isModelLoaded)

        // No crash, no leaked state: an unlimited engine loads the same model.
        let engine = try loadedEngine()
        engine.reset()
        let (count, _) = try await streamTokens(engine, "Say hi.", limit: 2)
        engine.reset()
        logBackend(engine)
        XCTAssertEqual(count, 2)
        XCTAssertFalse(small.isModelLoaded)
    }

    @MainActor
    func testSuspendResume() async throws {
        let engine = try loadedEngine()
        engine.reset()
        let (first, _) = try await streamTokens(engine, Self.longPrompt, limit: 3)
        XCTAssertEqual(first, 3)

        XCTAssertTrue(engine.suspend(timeoutMs: 2000), "engine was not idle within 2 s")
        XCTAssertTrue(engine.isSuspended)
        XCTAssertThrowsError(try engine.nextToken(prompt: Self.longPrompt)) { error in
            guard case CrabInferError.Suspended = error else {
                XCTFail("expected CrabInferError.Suspended, got \(error)")
                return
            }
        }
        engine.resume()
        XCTAssertFalse(engine.isSuspended)
        engine.reset()
        let (afterResume, _) = try await streamTokens(engine, "Name four fruits.", limit: 4)
        XCTAssertEqual(afterResume, 4)
        engine.reset()

        // EngineLifecycle drives the same calls from UIApplication notifications.
        let lifecycle = CrabInfer.EngineLifecycle(suspendTimeoutMs: 2000)
        var suspendResult: Bool?
        var resumed = false
        lifecycle.onSuspend = { suspendResult = $0 }
        lifecycle.onResume = { resumed = true }
        lifecycle.attach(to: engine)
        defer {
            lifecycle.detach()
            engine.resume()
        }

        NotificationCenter.default.post(name: UIApplication.willResignActiveNotification, object: nil)
        let suspended = try await waitUntil { engine.isSuspended }
        XCTAssertTrue(suspended, "willResignActive did not suspend the engine")
        XCTAssertEqual(suspendResult, true)
        // didEnterBackground after willResignActive must not suspend twice.
        suspendResult = nil
        NotificationCenter.default.post(name: UIApplication.didEnterBackgroundNotification, object: nil)
        XCTAssertNil(suspendResult)
        XCTAssertTrue(engine.isSuspended)

        NotificationCenter.default.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        let active = try await waitUntil { !engine.isSuspended }
        XCTAssertTrue(active, "didBecomeActive did not resume the engine")
        XCTAssertTrue(resumed)

        engine.reset()
        let (afterLifecycle, _) = try await streamTokens(engine, "Name four trees.", limit: 4)
        engine.reset()
        logBackend(engine)
        XCTAssertEqual(afterLifecycle, 4)
    }
}

/// Lock-protected token counter shared between the consuming task and the test.
private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var _value = 0
    private var _finished = false

    var value: Int { lock.lock(); defer { lock.unlock() }; return _value }
    var finished: Bool { lock.lock(); defer { lock.unlock() }; return _finished }

    func set(_ v: Int) { lock.lock(); _value = v; lock.unlock() }
    func finish() { lock.lock(); _finished = true; lock.unlock() }
}
