#!/bin/bash
set -euo pipefail

# End-to-end smoke test of examples/ios-demo on an iOS simulator.
#
# Usage: scripts/ios-sim-smoke.sh [--skip-build]
#
# Environment:
#   SIM_NAME   simulator device name (default "iPhone 17"); the newest iOS
#              runtime that has a device with this name is used
#   MODEL_ID   demo catalog id the model is seeded under (default qwen3-0.6b-q4)
#   MODEL_DIR  host directory with one *.gguf and tokenizer.json (default
#              ~/Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km)
#
# Steps: ./build.sh, xcodebuild (Debug, simulator, unsigned), install, seed
# Documents/models/$MODEL_ID, launch in smoke mode, background the app by
# launching Settings, wait 3 s, bring it back, then check the SMOKE markers,
# the metallib log lines and the crash-report directory. Exits non-zero on
# any failure. Simulator only: no jetsam, no background-GPU enforcement,
# tok/s not representative.

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEMO_PROJECT="$PROJECT_DIR/examples/ios-demo/CrabInferDemo.xcodeproj"
DERIVED="$PROJECT_DIR/target/xcode/ios-demo"
APP="$DERIVED/Build/Products/Debug-iphonesimulator/CrabInferDemo.app"
LOG_DIR="$PROJECT_DIR/target/xcode/ios-sim-smoke"
LOG_OUT="$LOG_DIR/stdout.log"
LOG_ERR="$LOG_DIR/stderr.log"
BUILD_LOG="$LOG_DIR/xcodebuild.log"
BUNDLE_ID="com.crabinfer.demo"

SIM_NAME="${SIM_NAME:-iPhone 17}"
MODEL_ID="${MODEL_ID:-qwen3-0.6b-q4}"
MODEL_DIR="${MODEL_DIR:-$HOME/Library/Application Support/CrabInfer/models/qwen3-0.6b-q4km}"
OVERALL_TIMEOUT=300

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        -h|--help)
            sed -n '4,20p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

SIM_DESC="$SIM_NAME"
fail() {
    echo "ERROR: $*" >&2
    if [[ -f "$LOG_OUT" ]]; then
        echo "--- last SMOKE lines ---" >&2
        grep "^SMOKE" "$LOG_OUT" | tail -10 >&2 || true
    fi
    echo "IOS_SIM_SMOKE result=fail sim=\"$SIM_DESC\" model=$MODEL_ID reason=\"$*\""
    exit 1
}

mkdir -p "$LOG_DIR"
START_MARKER="$LOG_DIR/.start"
touch "$START_MARKER"
START_EPOCH=$(date +%s)

# --- model files ---------------------------------------------------------
shopt -s nullglob
GGUFS=("$MODEL_DIR"/*.gguf)
shopt -u nullglob
[[ ${#GGUFS[@]} -eq 1 ]] || fail "expected exactly one .gguf in $MODEL_DIR, found ${#GGUFS[@]}"
GGUF="${GGUFS[0]}"
[[ -f "$MODEL_DIR/tokenizer.json" ]] || fail "tokenizer.json missing in $MODEL_DIR"

# --- simulator: newest iOS runtime that has a device named SIM_NAME ------
read -r UDID SIM_OS < <(xcrun simctl list devices available -j | SIM_NAME="$SIM_NAME" python3 -I -c '
import json, os, re, sys
name = os.environ["SIM_NAME"]
best = None
for runtime, devices in json.load(sys.stdin)["devices"].items():
    m = re.search(r"SimRuntime\.iOS-(\d+(?:-\d+)*)$", runtime)
    if not m:
        continue
    ver = tuple(int(x) for x in m.group(1).split("-"))
    for d in devices:
        if d.get("name") == name and (best is None or ver > best[0]):
            best = (ver, d["udid"])
if best:
    print(best[1], ".".join(str(x) for x in best[0]))
') || true
[[ -n "${UDID:-}" ]] || fail "no installed iOS runtime has a device named \"$SIM_NAME\""
SIM_DESC="$SIM_NAME $SIM_OS"

echo "CrabInfer iOS demo simulator smoke"
echo "  simulator: $SIM_NAME (iOS $SIM_OS, $UDID)"
echo "  model:     $GGUF -> Documents/models/$MODEL_ID"

# --- build ---------------------------------------------------------------
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    "$PROJECT_DIR/build.sh"
    set +e
    xcodebuild build \
        -project "$DEMO_PROJECT" \
        -scheme CrabInferDemo \
        -configuration Debug \
        -sdk iphonesimulator \
        -destination "platform=iOS Simulator,id=$UDID" \
        -derivedDataPath "$DERIVED" \
        CODE_SIGNING_ALLOWED=NO CODE_SIGN_IDENTITY="" >"$BUILD_LOG" 2>&1
    rc=$?
    set -e
    tail -3 "$BUILD_LOG"
    [[ $rc -eq 0 ]] || fail "xcodebuild failed (see $BUILD_LOG)"
fi
[[ -d "$APP" ]] || fail "app not built: $APP (run without --skip-build)"

N_SRC=$(find "$PROJECT_DIR/generated/metallibs/iphonesimulator" -name '*.metallib' 2>/dev/null | wc -l | xargs)
N_APP=$(find "$APP/metallibs" -name '*.metallib' 2>/dev/null | wc -l | xargs)
echo "  metallibs: $N_APP in app, $N_SRC in generated/metallibs/iphonesimulator"
[[ "$N_APP" -gt 0 && "$N_APP" -eq "$N_SRC" ]] || fail "app bundles $N_APP metallibs, expected $N_SRC"

# --- boot, install, seed -------------------------------------------------
xcrun simctl boot "$UDID" 2>/dev/null || true
xcrun simctl bootstatus "$UDID" -b >/dev/null
xcrun simctl terminate "$UDID" "$BUNDLE_ID" 2>/dev/null || true
xcrun simctl install "$UDID" "$APP"
DATA="$(xcrun simctl get_app_container "$UDID" "$BUNDLE_ID" data)"
[[ -d "$DATA" ]] || fail "no data container for $BUNDLE_ID"
DEST="$DATA/Documents/models/$MODEL_ID"
mkdir -p "$DEST"
if ! cmp -s "$GGUF" "$DEST/model.gguf" 2>/dev/null; then
    cp "$GGUF" "$DEST/model.gguf"
fi
cp "$MODEL_DIR/tokenizer.json" "$DEST/tokenizer.json"

# --- launch in smoke mode ------------------------------------------------
rm -f "$LOG_OUT" "$LOG_ERR"
LAUNCH_OUT="$(SIMCTL_CHILD_CRABINFER_SMOKE_MODEL_ID="$MODEL_ID" xcrun simctl launch \
    --terminate-running-process --stdout="$LOG_OUT" --stderr="$LOG_ERR" \
    "$UDID" "$BUNDLE_ID")"
PID="$(echo "$LAUNCH_OUT" | awk -F': ' '/'"$BUNDLE_ID"'/ {print $2}' | tr -d '[:space:]')"
[[ "$PID" =~ ^[0-9]+$ ]] || fail "could not parse PID from: $LAUNCH_OUT"
echo "  launched:  pid $PID"

# wait_for <regex>: block until the stdout log has a matching line
wait_for() {
    local pattern="$1"
    while ! grep -qE "$pattern" "$LOG_OUT" 2>/dev/null; do
        if grep -qE "^SMOKE (DONE fail|.* FAIL )" "$LOG_OUT" 2>/dev/null; then
            fail "app reported a failure while waiting for '$pattern'"
        fi
        if ! kill -0 "$PID" 2>/dev/null && ! grep -qE "$pattern" "$LOG_OUT" 2>/dev/null; then
            fail "app process $PID exited while waiting for '$pattern'"
        fi
        if (( $(date +%s) - START_EPOCH > OVERALL_TIMEOUT )); then
            fail "timeout (${OVERALL_TIMEOUT}s) waiting for '$pattern'"
        fi
        sleep 0.2
    done
}

field() { # field <line-regex> <key>: value of key=<value> on the first matching line
    grep -E "$1" "$LOG_OUT" | head -1 | grep -oE "(^| )$2=[^ ]*" | head -1 | cut -d= -f2
}

wait_for "^SMOKE ready_for_background"
echo "  generating; backgrounding (launch com.apple.Preferences)"
xcrun simctl launch "$UDID" com.apple.Preferences >/dev/null
wait_for "^SMOKE background suspended"
sleep 3
echo "  foregrounding $BUNDLE_ID"
FG_OUT="$(xcrun simctl launch "$UDID" "$BUNDLE_ID")"
FG_PID="$(echo "$FG_OUT" | awk -F': ' '/'"$BUNDLE_ID"'/ {print $2}' | tr -d '[:space:]')"
wait_for "^SMOKE foreground tokens_after="
wait_for "^SMOKE foreground resumed pid="
wait_for "^SMOKE DONE"
# give the process a moment to exit and flush stderr
for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$PID" 2>/dev/null || break; sleep 0.3; done

# --- checks ----------------------------------------------------------------
grep -q "^SMOKE DONE pass" "$LOG_OUT" || fail "SMOKE DONE pass missing"
grep -q "^SMOKE oom ok" "$LOG_OUT" || fail "SMOKE oom ok missing"

AFTER_CANCEL="$(field '^SMOKE cancel ok' after_cancel)"
[[ -n "$AFTER_CANCEL" && "$AFTER_CANCEL" -le 3 ]] || fail "after_cancel=$AFTER_CANCEL (want <= 3)"

SUSP_TOKENS="$(field '^SMOKE background suspended' tokens)"
SUSP_GENERATING="$(field '^SMOKE background suspended' generating)"
SUSP_IDLE="$(field '^SMOKE background suspended' idle)"
TOKENS_AFTER="$(field '^SMOKE foreground tokens_after=' tokens_after)"
[[ "$SUSP_GENERATING" == "true" ]] || fail "generation had already ended when the app was backgrounded"
[[ "$SUSP_IDLE" == "true" ]] || fail "suspend() did not reach idle within its timeout"
[[ -n "$TOKENS_AFTER" && "$TOKENS_AFTER" == "$SUSP_TOKENS" ]] \
    || fail "tokens changed while backgrounded: $SUSP_TOKENS at suspend, $TOKENS_AFTER at foreground"

APP_PID="$(field '^SMOKE foreground resumed pid=' pid)"
[[ "$APP_PID" == "$PID" ]] || fail "foreground pid $APP_PID != launch pid $PID (relaunched, not resumed)"
if [[ -n "$FG_PID" && "$FG_PID" != "$PID" ]]; then
    fail "simctl foreground launch reported pid $FG_PID, launch pid was $PID"
fi

BACKEND="$(grep -E '^SMOKE stream ok' "$LOG_OUT" | head -1 | grep -oE 'backend=[^ ]*' | cut -d= -f2 | sed 's/(.*//')"

METALLIB_STATUS=ok
N_LOADED=$(grep -c "\[Candle\] OK loaded metallib" "$LOG_ERR" 2>/dev/null || true)
N_FALLBACK=$(grep -cE "\[Candle\] Compiling|metallib not found|FAILED to load metallib" "$LOG_ERR" 2>/dev/null || true)
if [[ "${N_LOADED:-0}" -eq 0 || "${N_FALLBACK:-0}" -ne 0 ]]; then
    METALLIB_STATUS=warn
fi

CRASHES="$(find "$HOME/Library/Logs/DiagnosticReports" -name 'CrabInferDemo*' -newer "$START_MARKER" 2>/dev/null || true)"
[[ -z "$CRASHES" ]] || fail "new crash report(s): $CRASHES"

echo ""
grep "^SMOKE" "$LOG_OUT"
echo ""
echo "  metallibs: $N_LOADED loaded, $N_FALLBACK fallback lines (stderr)"
echo "  background: tokens $SUSP_TOKENS at suspend, $TOKENS_AFTER at foreground, same pid $PID"
echo "  logs:      $LOG_DIR"

if [[ "$METALLIB_STATUS" != ok ]]; then
    echo "IOS_SIM_SMOKE result=warn sim=\"$SIM_DESC\" model=$MODEL_ID backend=$BACKEND after_cancel=$AFTER_CANCEL reason=\"metallib fallback or none loaded\""
    exit 3
fi
echo "IOS_SIM_SMOKE result=pass sim=\"$SIM_DESC\" model=$MODEL_ID backend=$BACKEND after_cancel=$AFTER_CANCEL"
