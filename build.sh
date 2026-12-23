#!/bin/bash
set -euo pipefail

# CrabInfer iOS SDK build
#
# One command, from the current tree and the candle rev Cargo.toml pins:
#   1. static libs for iOS device (aarch64-apple-ios) and simulator
#      (aarch64-apple-ios-sim), features metal,providers (same as release.yml)
#   2. UniFFI Swift bindings, copied into crabinfer-swift
#   3. CrabInferCore.xcframework with exactly two slices (ios-arm64,
#      ios-arm64-simulator). Device and simulator are never lipo'd together.
#   4. precompiled metallibs for iphoneos and iphonesimulator (build-metallibs.sh)
#
# Usage: ./build.sh [--skip-metallibs]

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET_DIR="$PROJECT_DIR/target"
OUT_DIR="$PROJECT_DIR/generated"
SWIFT_OUT="$PROJECT_DIR/crabinfer-swift/Sources/CrabInfer/Generated"
HEADER_DIR="$OUT_DIR/include"
XCFRAMEWORK_DIR="$PROJECT_DIR/CrabInferCore.xcframework"
FEATURES="metal,providers"

# Minimum iOS deployment target (matches Package.swift and the demo project).
# iOS 17: gemv, mlx_sort and scaled_dot_product_attention are metal3.1
# shaders, and candle loads gemv on every decode step (call_mlx_gemm with
# m == 1 or n == 1 dispatches to call_mlx_gemv), so iOS 16 cannot run the
# engine's normal path.
export IPHONEOS_DEPLOYMENT_TARGET=17.0

SKIP_METALLIBS=0
for arg in "$@"; do
    case "$arg" in
        --skip-metallibs) SKIP_METALLIBS=1 ;;
        -h|--help)
            echo "Usage: $0 [--skip-metallibs]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $arg" >&2
            echo "Usage: $0 [--skip-metallibs]" >&2
            exit 1
            ;;
    esac
done

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

step() {
    echo ""
    echo "==> $*"
}

echo "CrabInfer iOS SDK build"
echo "======================="

# --- Prerequisites -------------------------------------------------------------

step "Checking prerequisites"
command -v cargo >/dev/null 2>&1 || fail "Rust/Cargo not found. Install from https://rustup.rs"
command -v rustup >/dev/null 2>&1 || fail "rustup not found. Install from https://rustup.rs"
command -v xcrun >/dev/null 2>&1 || fail "Xcode command line tools not found. Run: xcode-select --install"
command -v xcodebuild >/dev/null 2>&1 || fail "xcodebuild not found. Install Xcode"

for target in aarch64-apple-ios aarch64-apple-ios-sim; do
    if ! rustup target list --installed | grep -qx "$target"; then
        echo "  installing $target"
        rustup target add "$target"
    else
        echo "  [ok] $target"
    fi
done

cd "$PROJECT_DIR"

CANDLE_REV="$(cargo tree --locked -p crabinfer-core -i candle-core --depth 0 \
    --no-default-features --features "$FEATURES" 2>/dev/null \
    | sed -nE 's/.*[?&]rev=([0-9a-f]{7,40}).*/\1/p' | head -n1)"
[[ -n "$CANDLE_REV" ]] || CANDLE_REV="unknown (local override?)"
UNIFFI_VERSION="$(awk '/^name = "uniffi"$/ { getline; gsub(/version = |"/, ""); print; exit }' Cargo.lock)"
echo "  candle rev:     $CANDLE_REV"
echo "  uniffi version: ${UNIFFI_VERSION:-unknown}"

# --- Static libraries ---------------------------------------------------------

# --lib: only the staticlib (the bins do not link for iOS)
for target in aarch64-apple-ios aarch64-apple-ios-sim; do
    step "Building crabinfer-core for $target (features: $FEATURES)"
    RUSTFLAGS="-C target-feature=+neon" cargo build \
        --locked --release --lib -p crabinfer-core \
        --no-default-features --features "$FEATURES" \
        --target "$target"
done

IOS_LIB="$TARGET_DIR/aarch64-apple-ios/release/libcrabinfer_core.a"
SIM_LIB="$TARGET_DIR/aarch64-apple-ios-sim/release/libcrabinfer_core.a"
[[ -f "$IOS_LIB" ]] || fail "iOS device library not found at $IOS_LIB"
[[ -f "$SIM_LIB" ]] || fail "iOS simulator library not found at $SIM_LIB"

# --- Swift bindings -------------------------------------------------------------

step "Generating Swift bindings (UniFFI library mode)"
mkdir -p "$OUT_DIR"
# Remove stale bindings so renamed outputs (old crabinfer.swift / crabinferFFI.*)
# cannot survive a rebuild.
rm -rf "$OUT_DIR"/*.swift "$OUT_DIR"/*.h "$OUT_DIR"/*.modulemap "$HEADER_DIR"
rm -rf "$SWIFT_OUT"
mkdir -p "$SWIFT_OUT"

# uniffi-bindgen runs on the host and reads metadata from the iOS library
cargo run --locked -p crabinfer-core \
    --no-default-features --features "$FEATURES" \
    --bin uniffi-bindgen -- generate \
    --library "$IOS_LIB" \
    --language swift \
    --out-dir "$OUT_DIR"

[[ -f "$OUT_DIR/crabinfer_core.swift" ]] || fail "UniFFI did not generate $OUT_DIR/crabinfer_core.swift"
[[ -f "$OUT_DIR/crabinfer_coreFFI.h" ]] || fail "UniFFI did not generate $OUT_DIR/crabinfer_coreFFI.h"
[[ -f "$OUT_DIR/crabinfer_coreFFI.modulemap" ]] || fail "UniFFI did not generate $OUT_DIR/crabinfer_coreFFI.modulemap"

# Only .swift goes into the Swift target; the header and module map ship in
# the xcframework (a second copy in the target clashes with it).
cp "$OUT_DIR"/*.swift "$SWIFT_OUT/"

# --- XCFramework ----------------------------------------------------------------

step "Creating CrabInferCore.xcframework"
mkdir -p "$HEADER_DIR"
cp "$OUT_DIR/crabinfer_coreFFI.h" "$HEADER_DIR/"
# The module name must match what the generated Swift imports (crabinfer_coreFFI)
cp "$OUT_DIR/crabinfer_coreFFI.modulemap" "$HEADER_DIR/module.modulemap"

rm -rf "$XCFRAMEWORK_DIR"
xcodebuild -create-xcframework \
    -library "$IOS_LIB" -headers "$HEADER_DIR" \
    -library "$SIM_LIB" -headers "$HEADER_DIR" \
    -output "$XCFRAMEWORK_DIR"

step "Verifying xcframework"
SLICES="$(plutil -extract AvailableLibraries json -o - "$XCFRAMEWORK_DIR/Info.plist" \
    | python3 -c "import json,sys; print(' '.join(sorted(l['LibraryIdentifier'] for l in json.load(sys.stdin))))")"
[[ "$SLICES" == "ios-arm64 ios-arm64-simulator" ]] \
    || fail "expected slices 'ios-arm64 ios-arm64-simulator', got '$SLICES'"
echo "  [ok] slices: $SLICES"

for slice in ios-arm64 ios-arm64-simulator; do
    lib="$XCFRAMEWORK_DIR/$slice/libcrabinfer_core.a"
    [[ -f "$lib" ]] || fail "missing $lib"
    info="$(lipo -info "$lib")"
    [[ "$info" == *"Non-fat file"*"architecture: arm64"* ]] \
        || fail "$slice is not a single-arch arm64 archive: $info"
    modmap="$XCFRAMEWORK_DIR/$slice/Headers/module.modulemap"
    [[ -f "$modmap" ]] || fail "missing $modmap"
    grep -q 'module crabinfer_coreFFI' "$modmap" \
        || fail "$modmap does not declare module crabinfer_coreFFI"
    echo "  [ok] $slice: single-arch arm64, module crabinfer_coreFFI"
done

# --- Metallibs ------------------------------------------------------------------

if [[ $SKIP_METALLIBS -eq 0 ]]; then
    step "Pre-compiling Metal shaders"
    "$PROJECT_DIR/build-metallibs.sh"
else
    step "Skipping metallibs (--skip-metallibs)"
fi

# --- Summary ----------------------------------------------------------------------

count_metallibs() {
    if [[ -d "$1" ]]; then
        find "$1" -name '*.metallib' | wc -l | xargs
    else
        echo 0
    fi
}

echo ""
echo "Build complete"
echo "=============="
echo "  candle rev:     $CANDLE_REV"
echo "  uniffi version: ${UNIFFI_VERSION:-unknown}"
echo "  features:       $FEATURES"
echo "  ios-arm64 .a:           $(du -h "$IOS_LIB" | cut -f1 | xargs) (static lib, pre-link; the shipped app is smaller after dead-strip, measured in 19-04)"
echo "  ios-arm64-simulator .a: $(du -h "$SIM_LIB" | cut -f1 | xargs) (static lib, pre-link; the shipped app is smaller after dead-strip, measured in 19-04)"
echo "  metallibs iphoneos:        $(count_metallibs "$OUT_DIR/metallibs/iphoneos")"
echo "  metallibs iphonesimulator: $(count_metallibs "$OUT_DIR/metallibs/iphonesimulator")"
echo ""
echo "Outputs"
echo "  XCFramework:    $XCFRAMEWORK_DIR"
echo "  Swift bindings: $SWIFT_OUT"
echo "  Headers:        $HEADER_DIR"
echo "  Metallibs:      $OUT_DIR/metallibs/{iphoneos,iphonesimulator}"
echo ""
echo "Use the Swift package: crabinfer-swift/Package.swift"
