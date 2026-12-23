import XCTest
@testable import CrabInfer

// Inside an XCTestCase (an NSObject), `version()` resolves to NSObject's
// class method, so reach the generated free function from file scope.
private func coreVersion() -> String { version() }

/// Model-free smoke tests for the UniFFI bindings.
///
/// The first call into the bindings runs UniFFI's contract-version and
/// checksum checks, so a mismatch between the generated Swift and the
/// static library in CrabInferCore.xcframework fails here instead of in an app.
final class BindingsSmokeTests: XCTestCase {

    func testVersionIsSemver() throws {
        let v = coreVersion()
        XCTAssertFalse(v.isEmpty)
        let regex = try NSRegularExpression(pattern: #"^\d+\.\d+\.\d+"#)
        let range = NSRange(v.startIndex..., in: v)
        XCTAssertNotNil(regex.firstMatch(in: v, range: range), "version() = \(v)")
        XCTAssertEqual(CrabInfer.sdkVersion, v)
    }

    func testDetectDeviceReportsMemory() {
        let info = detectDevice()
        XCTAssertGreaterThan(info.totalMemoryBytes, 0)
    }

    func testModelCatalogIsNonEmpty() {
        XCTAssertFalse(modelCatalog().isEmpty)
        XCTAssertFalse(CrabInfer.catalog().isEmpty)
    }

    func testWrapperGetDevice() {
        let device = CrabInfer.getDevice()
        XCTAssertGreaterThan(device.totalMemoryGB, 0)
        XCTAssertFalse(device.model.isEmpty)
    }
}
