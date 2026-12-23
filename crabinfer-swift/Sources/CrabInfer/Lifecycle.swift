#if canImport(UIKit)
import Foundation
import UIKit

extension CrabInfer {

    /// Ties a `CrabInfer.Engine` to the iOS app lifecycle.
    ///
    /// iOS does not allow GPU work in the background: a Metal command buffer
    /// submitted after the app leaves the foreground fails and can get the app
    /// killed. `EngineLifecycle` therefore:
    ///
    /// - suspends the engine on `willResignActive` / `didEnterBackground`
    ///   (once per foreground period; the call cancels in-flight generation and
    ///   waits up to `suspendTimeoutMs` for the GPU to go idle),
    /// - resumes it on `didBecomeActive`,
    /// - on `didReceiveMemoryWarning`, cancels generation immediately and then
    ///   runs `reduceMemory()` off the main thread.
    ///
    /// While suspended, `stream`/`nextToken`/`complete` throw
    /// `CrabInferError.Suspended`. After resume, call `reset()` and start a
    /// new stream.
    ///
    /// Do not run inference from a `BGProcessingTask` or any other background
    /// task: use background tasks only for model downloads, never inference.
    ///
    /// Usage:
    /// ```swift
    /// let lifecycle = CrabInfer.EngineLifecycle()
    /// lifecycle.attach(to: engine)
    /// ```
    ///
    /// The lifecycle holds the engine weakly; keep a strong reference to both.
    public final class EngineLifecycle {
        private weak var engine: Engine?
        private var observers: [NSObjectProtocol] = []
        private let center: NotificationCenter
        private var isSuspendedByLifecycle = false

        /// Maximum time `suspend` waits for in-flight GPU work to finish.
        public var suspendTimeoutMs: UInt32

        /// Called after a lifecycle-triggered suspend with `suspend`'s result
        /// (`true` if the engine was idle within the timeout). Main thread.
        public var onSuspend: ((Bool) -> Void)?

        /// Called after a lifecycle-triggered resume. Main thread.
        public var onResume: (() -> Void)?

        /// Called after a memory warning was handled (cancel issued,
        /// `reduceMemory()` scheduled). Main thread.
        public var onMemoryWarning: (() -> Void)?

        public init(
            suspendTimeoutMs: UInt32 = 1500,
            notificationCenter: NotificationCenter = .default
        ) {
            self.suspendTimeoutMs = suspendTimeoutMs
            self.center = notificationCenter
        }

        /// Convenience: create and attach in one step.
        public convenience init(engine: Engine, suspendTimeoutMs: UInt32 = 1500) {
            self.init(suspendTimeoutMs: suspendTimeoutMs)
            attach(to: engine)
        }

        deinit {
            removeObservers()
        }

        /// Start observing app lifecycle notifications for `engine`.
        /// Replaces any previously attached engine.
        public func attach(to engine: Engine) {
            detach()
            self.engine = engine
            isSuspendedByLifecycle = false

            let suspendNames: [Notification.Name] = [
                UIApplication.willResignActiveNotification,
                UIApplication.didEnterBackgroundNotification,
            ]
            for name in suspendNames {
                observers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                    self?.handleSuspend()
                })
            }
            observers.append(center.addObserver(
                forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main
            ) { [weak self] _ in
                self?.handleResume()
            })
            observers.append(center.addObserver(
                forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: .main
            ) { [weak self] _ in
                self?.handleMemoryWarning()
            })
        }

        /// Stop observing. Does not resume a suspended engine.
        public func detach() {
            removeObservers()
            engine = nil
        }

        private func removeObservers() {
            for token in observers {
                center.removeObserver(token)
            }
            observers.removeAll()
        }

        private func handleSuspend() {
            guard let engine, !isSuspendedByLifecycle else { return }
            isSuspendedByLifecycle = true
            let idle = engine.suspend(timeoutMs: suspendTimeoutMs)
            onSuspend?(idle)
        }

        private func handleResume() {
            guard let engine else { return }
            // Resume also when the engine was suspended elsewhere: the app is
            // in the foreground again, so GPU work is allowed.
            guard isSuspendedByLifecycle || engine.isSuspended else { return }
            isSuspendedByLifecycle = false
            engine.resume()
            onResume?()
        }

        private func handleMemoryWarning() {
            guard let engine else { return }
            // cancel() is lock-free, so it is safe on the main thread.
            engine.cancel()
            // reduceMemory() can wait on engine locks held by an in-flight
            // token, so keep it off the main thread.
            Task.detached(priority: .utility) {
                engine.reduceMemory()
            }
            onMemoryWarning?()
        }
    }
}
#endif
