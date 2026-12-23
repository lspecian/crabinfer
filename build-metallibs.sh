#!/bin/bash
set -euo pipefail

# Pre-compile candle's Metal shaders into .metallib binaries for iOS.
#
# Precompiled metallibs mean the app never compiles shaders at runtime on iOS.
# Runtime compilation goes through the Metal compiler XPC service, and when
# that service is killed under memory pressure the app panics with
# XPC_ERROR_CONNECTION_INTERRUPTED.
#
# The shader sources come from the candle-metal-kernels checkout that Cargo
# resolves for this workspace, so they always match the rev Cargo.toml pins.
# The script never reads a sibling candle checkout next to this repo.
#
# Output:
#   generated/metallibs/iphoneos/<name>.metallib          (device)
#   generated/metallibs/iphonesimulator/<name>.metallib   (simulator)
#
# Bundle the directory that matches the SDK you build for into the app and
# call MetalDevice::set_metallib_dir() at startup.
#
# Usage: ./build-metallibs.sh

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$PROJECT_DIR/generated/metallibs"

# Minimum deployment target (must match build.sh and Package.swift).
# 17.0 because gemv (on the decode path), mlx_sort and
# scaled_dot_product_attention need metal3.1, which iOS 16 cannot load.
DEPLOYMENT_TARGET="17.0"
# Fallback minimum for shaders that need a newer Metal language version
METAL31_DEPLOYMENT_TARGET="17.0"

SDKS=(iphoneos iphonesimulator)

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

cd "$PROJECT_DIR"

command -v cargo >/dev/null 2>&1 || fail "cargo not found. Install Rust from https://rustup.rs"
command -v xcrun >/dev/null 2>&1 || fail "xcrun not found. Run: xcode-select --install"
command -v python3 >/dev/null 2>&1 || fail "python3 not found"

# --- Resolve the pinned candle-metal-kernels source ---------------------------

METADATA_JSON="$(mktemp -t crabinfer-metadata)"
trap 'rm -f "$METADATA_JSON"' EXIT
cargo metadata --format-version 1 --locked > "$METADATA_JSON" \
    || fail "cargo metadata --locked failed (is Cargo.lock in sync with Cargo.toml?)"

KERNELS_INFO="$(python3 - "$METADATA_JSON" <<'PY'
import json, os, sys
meta = json.load(open(sys.argv[1]))
pkgs = [p for p in meta["packages"] if p["name"] == "candle-metal-kernels"]
if not pkgs:
    sys.exit(1)
p = pkgs[0]
print(os.path.dirname(p["manifest_path"]))
print(p.get("source") or "path")
PY
)" || fail "candle-metal-kernels not found in cargo metadata"

KERNELS_DIR="$(echo "$KERNELS_INFO" | sed -n 1p)"
KERNELS_SOURCE="$(echo "$KERNELS_INFO" | sed -n 2p)"
CHECKOUTS_DIR="${CARGO_HOME:-$HOME/.cargo}/git/checkouts"

case "$KERNELS_DIR" in
    "$CHECKOUTS_DIR"/*) ;;
    *)
        if [[ -f "$PROJECT_DIR/.cargo/config.toml" ]]; then
            echo "WARNING: candle-metal-kernels resolves to $KERNELS_DIR"
            echo "WARNING: a local .cargo/config.toml override is active; metallibs will"
            echo "WARNING: be built from that checkout, not from the pinned git rev."
        else
            fail "candle-metal-kernels resolves to $KERNELS_DIR, which is not under $CHECKOUTS_DIR and no .cargo/config.toml override is active"
        fi
        ;;
esac

# Rev from the package source (git+https://...?rev=<rev>#<full-sha>)
CANDLE_REV="${KERNELS_SOURCE##*#}"
if [[ "$CANDLE_REV" == "$KERNELS_SOURCE" ]]; then
    CANDLE_REV="local ($KERNELS_SOURCE)"
fi

METAL_SRC="$KERNELS_DIR/src/metal_src"
SOURCE_RS="$KERNELS_DIR/src/source.rs"
[[ -d "$METAL_SRC" ]] || fail "Metal source directory not found: $METAL_SRC"
[[ -f "$SOURCE_RS" ]] || fail "source.rs not found: $SOURCE_RS"

# --- Check the Metal toolchain is installed -------------------------------------

if ! xcrun -sdk iphoneos metal --version >/dev/null 2>&1; then
    xcrun -sdk iphoneos metal --version 2>&1 | sed 's/^/  /' >&2 || true
    fail "the Metal compiler is not usable. On Xcode 26+ install it with: xcodebuild -downloadComponent MetalToolchain"
fi

# --- Shader list from source.rs ---------------------------------------------------

SHADERS=()
while IFS= read -r name; do
    SHADERS+=("$name")
done < <(grep -oE '=> "[A-Za-z0-9_]+\.metallib"' "$SOURCE_RS" | sed -E 's/=> "(.*)\.metallib"/\1/')

[[ ${#SHADERS[@]} -gt 0 ]] || fail "no '=> \"<name>.metallib\"' entries found in $SOURCE_RS"

for shader in "${SHADERS[@]}"; do
    [[ -f "$METAL_SRC/$shader.metal" ]] \
        || fail "source.rs lists $shader.metallib but $METAL_SRC/$shader.metal does not exist"
done

echo "Metal shader pre-compilation"
echo "============================"
echo "candle rev: $CANDLE_REV"
echo "Source:     $METAL_SRC"
echo "Output:     $OUT_DIR/{iphoneos,iphonesimulator}"
echo "Shaders:    ${#SHADERS[@]} (from source.rs)"
echo ""

# Remove legacy flat metallibs and previous per-SDK outputs
rm -f "$OUT_DIR"/*.metallib "$OUT_DIR"/*.air
for sdk in "${SDKS[@]}"; do
    rm -rf "${OUT_DIR:?}/$sdk"
    mkdir -p "$OUT_DIR/$sdk"
done

# Shaders using bfloat16 need Metal 3.1. Everything else starts at Metal 3.0;
# a shader that fails on 3.0 is retried on 3.1 and reported.
BFLOAT16_SHADERS=" mlx_sort scaled_dot_product_attention "

METAL31_USED=()
IOS17_ONLY=()
ERR_LOG="$(mktemp -t crabinfer-metal)"
trap 'rm -f "$METADATA_JSON" "$ERR_LOG"' EXIT

# compile_one <sdk> <shader> <std> <min-version>; returns compiler status
compile_one() {
    local sdk="$1" shader="$2" std="$3" minver="$4"
    local air="$OUT_DIR/$sdk/$shader.air"
    local lib="$OUT_DIR/$sdk/$shader.metallib"
    local minflag
    if [[ "$sdk" == "iphoneos" ]]; then
        minflag="-mios-version-min=$minver"
    else
        minflag="-mios-simulator-version-min=$minver"
    fi
    # -ffast-math matches candle's default CANDLE_METAL_ENABLE_FAST_MATH=true
    xcrun -sdk "$sdk" metal -c "$METAL_SRC/$shader.metal" -o "$air" \
        -std="$std" -ffast-math "$minflag" >"$ERR_LOG" 2>&1 || return 1
    xcrun -sdk "$sdk" metallib "$air" -o "$lib" >"$ERR_LOG" 2>&1 || { rm -f "$air"; return 1; }
    rm -f "$air"
}

for sdk in "${SDKS[@]}"; do
    echo "[$sdk]"
    for shader in "${SHADERS[@]}"; do
        printf "  %-45s" "$shader.metal"
        if [[ "$BFLOAT16_SHADERS" == *" $shader "* ]]; then
            std="metal3.1"
        else
            std="metal3.0"
        fi
        minver="$DEPLOYMENT_TARGET"
        note=""
        ok=0

        # Attempt 1: preferred standard at the deployment target
        if compile_one "$sdk" "$shader" "$std" "$minver"; then
            ok=1
        fi
        # Attempt 2: a metal3.0 shader that fails is retried with metal3.1
        if [[ $ok -eq 0 && "$std" == "metal3.0" ]]; then
            std="metal3.1"
            if compile_one "$sdk" "$shader" "$std" "$minver"; then
                ok=1
                note=" (retried with metal3.1)"
                METAL31_USED+=("$sdk/$shader")
            fi
        fi
        # Attempt 3: metal3.1 rejected at the deployment target, retry with the fallback minimum
        if [[ $ok -eq 0 ]]; then
            minver="$METAL31_DEPLOYMENT_TARGET"
            if compile_one "$sdk" "$shader" "$std" "$minver"; then
                ok=1
                note=" ($std, min iOS $minver)"
                IOS17_ONLY+=("$sdk/$shader")
            fi
        fi
        if [[ $ok -eq 0 ]]; then
            echo "FAIL"
            echo "" >&2
            echo "Compiler output for $shader.metal ($sdk, $std, min iOS $minver):" >&2
            cat "$ERR_LOG" >&2
            fail "failed to compile $shader.metal for $sdk"
        fi
        size=$(du -h "$OUT_DIR/$sdk/$shader.metallib" | cut -f1 | xargs)
        echo "OK ($size)$note"
    done
    echo ""
done

echo "Results"
for sdk in "${SDKS[@]}"; do
    count=$(find "$OUT_DIR/$sdk" -name '*.metallib' | wc -l | xargs)
    echo "  $sdk: $count metallibs"
    [[ "$count" -eq "${#SHADERS[@]}" ]] || fail "$sdk has $count metallibs, expected ${#SHADERS[@]}"
done
if [[ ${#METAL31_USED[@]} -gt 0 ]]; then
    echo "  Needed metal3.1 retry: ${METAL31_USED[*]}"
fi
if [[ ${#IOS17_ONLY[@]} -gt 0 ]]; then
    echo "  Compiled with iOS $METAL31_DEPLOYMENT_TARGET minimum (need iOS $METAL31_DEPLOYMENT_TARGET at runtime): ${IOS17_ONLY[*]}"
fi
echo ""
echo "Bundle generated/metallibs/<sdk>/ into your iOS app and call:"
echo '  device.as_metal_device()?.set_metallib_dir("/path/to/metallibs")'
