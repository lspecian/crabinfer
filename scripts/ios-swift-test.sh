#!/bin/bash
set -euo pipefail

# Run the CrabInfer Swift package XCTest suite on an iOS simulator.
#
# Usage: scripts/ios-swift-test.sh [--skip-build]
#
# Environment:
#   SIM_NAME              simulator device name (default "iPhone 17")
#   SIM_OS                iOS runtime version (default: newest installed runtime
#                         that has a $SIM_NAME device)
#   CRABINFER_TEST_MODEL  GGUF for the real-model tests (default: local
#                         Qwen3-0.6B Q4_K_M). Set it to an empty value to run
#                         model-free; the model tests are then skipped.
#
# With a model path, any skipped EngineSimulatorTests case fails the run, so a
# silent skip cannot pass. Simulator results are functional smoke only: no
# jetsam, background GPU submission is not blocked, tok/s not representative.

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PKG_DIR="$PROJECT_DIR/crabinfer-swift"
LOG_DIR="$PROJECT_DIR/target/xcode"
LOG="$LOG_DIR/ios-swift-test.log"
DERIVED="$PROJECT_DIR/target/xcode/swift-pkg"

DEFAULT_MODEL="$HOME/Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km/Qwen3-0.6B-Q4_K_M.gguf"
CRABINFER_TEST_MODEL="${CRABINFER_TEST_MODEL-$DEFAULT_MODEL}"
SIM_NAME="${SIM_NAME:-iPhone 17}"
SIM_OS="${SIM_OS:-}"
METALLIBS="$PROJECT_DIR/generated/metallibs/iphonesimulator"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        -h|--help)
            sed -n '4,18p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

fail() {
    echo "ERROR: $*" >&2
    echo "IOS_SWIFT_TEST result=fail backend=unknown sim=\"$SIM_NAME $SIM_OS\""
    exit 1
}

if [[ -z "$SIM_OS" ]]; then
    SIM_OS="$(xcrun simctl list devices available -j | SIM_NAME="$SIM_NAME" python3 -I -c '
import json, os, re, sys
name = os.environ["SIM_NAME"]
data = json.load(sys.stdin)["devices"]
best = None
for runtime, devices in data.items():
    m = re.search(r"SimRuntime\.iOS-(\d+(?:-\d+)*)$", runtime)
    if not m or not any(d.get("name") == name for d in devices):
        continue
    ver = tuple(int(x) for x in m.group(1).split("-"))
    if best is None or ver > best:
        best = ver
if best:
    print(".".join(str(x) for x in best))
')"
    [[ -n "$SIM_OS" ]] || fail "no installed iOS runtime has a device named \"$SIM_NAME\""
fi

echo "CrabInfer Swift simulator tests"
echo "  simulator: $SIM_NAME (iOS $SIM_OS)"
if [[ -n "$CRABINFER_TEST_MODEL" ]]; then
    [[ -f "$CRABINFER_TEST_MODEL" ]] || fail "model not found: $CRABINFER_TEST_MODEL"
    [[ -f "$(dirname "$CRABINFER_TEST_MODEL")/tokenizer.json" ]] \
        || fail "tokenizer.json missing next to $CRABINFER_TEST_MODEL"
    echo "  model:     $CRABINFER_TEST_MODEL"
else
    echo "  model:     (none, model tests will be skipped)"
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    "$PROJECT_DIR/build.sh"
fi
[[ -d "$PROJECT_DIR/CrabInferCore.xcframework" ]] || fail "CrabInferCore.xcframework missing; run ./build.sh"
if [[ ! -d "$METALLIBS" ]]; then
    echo "  note: $METALLIBS missing, tests use runtime shader compilation"
    METALLIBS=""
fi

cd "$PKG_DIR"
SCHEME="$(xcodebuild -list -json 2>/dev/null | python3 -I -c '
import json, sys
d = json.load(sys.stdin)
info = d.get("workspace") or d.get("project") or {}
schemes = info.get("schemes", [])
print("CrabInfer" if "CrabInfer" in schemes else (schemes[0] if schemes else ""))
')"
[[ -n "$SCHEME" ]] || fail "could not resolve an xcodebuild scheme in $PKG_DIR"
echo "  scheme:    $SCHEME"

mkdir -p "$LOG_DIR"
# xcodebuild forwards TEST_RUNNER_<NAME> from its environment into the test
# process as <NAME>; these must be environment variables, not build settings.
set +e
TEST_RUNNER_CRABINFER_TEST_MODEL="$CRABINFER_TEST_MODEL" \
TEST_RUNNER_CRABINFER_TEST_METALLIBS="$METALLIBS" \
    xcodebuild test \
        -scheme "$SCHEME" \
        -destination "platform=iOS Simulator,name=$SIM_NAME,OS=$SIM_OS" \
        -derivedDataPath "$DERIVED" 2>&1 | tee "$LOG"
XCODE_RC=${PIPESTATUS[0]}
set -e

# "Metal(MetalDevice(DeviceId(3)))" -> "Metal"
BACKEND="$(grep -o 'CRABINFER_BACKEND=[^ ]*' "$LOG" | cut -d= -f2 | sed 's/(.*//' | sort -u | paste -sd, - || true)"
[[ -n "$BACKEND" ]] || BACKEND="none"

RESULT=pass
if [[ "$XCODE_RC" -ne 0 ]] || ! grep -q '\*\* TEST SUCCEEDED \*\*' "$LOG"; then
    echo "ERROR: xcodebuild test failed (exit $XCODE_RC)" >&2
    RESULT=fail
fi

SKIPPED="$(grep -E "Test [Cc]ase .*EngineSimulatorTests.* skipped" "$LOG" || true)"
PASSED_MODEL="$(grep -cE "Test [Cc]ase .*EngineSimulatorTests.* passed" "$LOG" || true)"
if [[ -n "$CRABINFER_TEST_MODEL" ]]; then
    if [[ -n "$SKIPPED" ]]; then
        echo "ERROR: model tests were skipped although a model path was provided:" >&2
        echo "$SKIPPED" >&2
        RESULT=fail
    fi
    if [[ "$PASSED_MODEL" -lt 5 ]]; then
        echo "ERROR: expected 5 passed EngineSimulatorTests, saw $PASSED_MODEL" >&2
        RESULT=fail
    fi
fi

echo ""
grep -E "^CRABINFER_(CANCEL|TASK_CANCEL|OOM|STREAM)|iOS memory budget: os_proc" "$LOG" || true
echo "IOS_SWIFT_TEST result=$RESULT backend=$BACKEND sim=\"$SIM_NAME $SIM_OS\""
[[ "$RESULT" == pass ]]
