import SwiftUI

// v1.2 ships the Chat tab only. The Assistant/ sources (agent, intents,
// background tasks, Handoff) stay on disk but are not part of the target.
@main
struct CrabInferDemoApp: App {
    @StateObject private var vm = InferenceViewModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(vm: vm)
                .task {
                    SmokeRunner.startIfRequested(vm: vm)
                }
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background:
                vm.appDidEnterBackground()
            case .active:
                vm.appDidBecomeActive()
            default:
                // .inactive (Control Center, alerts, app-switcher peeks)
                // must not stop a generation.
                break
            }
        }
    }
}
