// swift-tools-version: 5.9
import PackageDescription

// iOS only: CrabInferCore.xcframework (built by ../build.sh) ships an
// ios-arm64 device slice and an ios-arm64-simulator slice, no macOS slice.
// Build and test with xcodebuild against an iOS simulator, not `swift build`.
// iOS 17 minimum: candle's gemv kernel (used on every decode step) and the
// sort/SDPA kernels are metal3.1, which iOS 16 cannot load.
let package = Package(
    name: "CrabInfer",
    platforms: [
        .iOS(.v17),
    ],
    products: [
        .library(
            name: "CrabInfer",
            targets: ["CrabInfer"]
        ),
    ],
    targets: [
        // The Swift wrapper around the Rust core
        .target(
            name: "CrabInfer",
            dependencies: ["CrabInferCore"],
            path: "Sources/CrabInfer"
        ),
        // The XCFramework containing the compiled Rust library
        .binaryTarget(
            name: "CrabInferCore",
            path: "../CrabInferCore.xcframework"
        ),
        .testTarget(
            name: "CrabInferTests",
            dependencies: ["CrabInfer"],
            path: "Tests/CrabInferTests"
        ),
    ],
    // UniFFI 0.28 output is not Swift 6 strict-concurrency clean
    swiftLanguageVersions: [.v5]
)
