#!/usr/bin/env bash
# Qwen4-35B-A3B gate model files: verify (sizes + sha256) or fetch (public HF).
#
#   MODE=verify bash scripts/qwen4-model.sh        # default
#   SKIP_GGUF_SHA=1 bash scripts/qwen4-model.sh    # sizes for all, sha256 for the small files only
#   MODE=fetch bash scripts/qwen4-model.sh         # download missing files, then verify
#
# MODEL_DIR defaults to ~/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km.
# Files (Phase 23 spike, docs/validation/qwen4-35b-a3b-spike.md):
#   Qwen4-35B-A3B-Q4_K_M.gguf      bartowski/Qwen4-35B-A3B-GGUF (sha256 = HF LFS oid)
#   mmproj-Qwen4-35B-A3B-f16.gguf  bartowski/Qwen4-35B-A3B-GGUF (sha256 = HF LFS oid)
#   tokenizer.json                 Qwen/Qwen4-35B-A3B tokenizer-compat/tokenizer.json (sha256 = HF LFS oid)
#
# Prints key=value lines and ends with sha256_verified=yes|no|size-only.
# Exit 1 on any mismatch or missing file. No token is needed: all repos are public.
# bash 3.2 compatible (macOS /bin/bash).
set -euo pipefail

MODE="${MODE:-verify}"
MODEL_DIR="${MODEL_DIR:-$HOME/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km}"
SKIP_GGUF_SHA="${SKIP_GGUF_SHA:-0}"

GGUF_NAME="Qwen4-35B-A3B-Q4_K_M.gguf"
GGUF_BYTES=37308182816
GGUF_SHA=e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7
GGUF_URL="https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf"

MMPROJ_NAME="mmproj-Qwen4-35B-A3B-f16.gguf"
MMPROJ_BYTES=899283168
MMPROJ_SHA=96366d806953a079b225b2357bda77c5bed90712d0147e2815f6747667c7bbad
MMPROJ_URL="https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-f16.gguf"

TOK_NAME="tokenizer.json"
TOK_BYTES=13305274
TOK_SHA=acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
TOK_URL="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json"

sha256_of() {
  # openssl is several times faster than shasum on Apple Silicon for the 37 GB file.
  openssl dgst -sha256 -r "$1" | awk '{print $1}'
}

FAIL=0
SIZE_ONLY=0

# check KEY NAME BYTES SHA SKIP_SHA
check() {
  local key="$1" name="$2" want_bytes="$3" want_sha="$4" skip_sha="$5"
  local path="$MODEL_DIR/$name"
  echo "${key}_path=$path"
  if [ ! -f "$path" ]; then
    echo "${key}_present=no"
    FAIL=1
    return 0
  fi
  local bytes
  bytes=$(stat -f %z "$path")
  echo "${key}_bytes=$bytes"
  if [ "$bytes" != "$want_bytes" ]; then
    echo "${key}_bytes_expected=$want_bytes"
    FAIL=1
    return 0
  fi
  if [ "$skip_sha" = "1" ]; then
    echo "${key}_sha256=skipped"
    SIZE_ONLY=1
    return 0
  fi
  local sha
  sha=$(sha256_of "$path")
  echo "${key}_sha256=$sha"
  if [ "$sha" != "$want_sha" ]; then
    echo "${key}_sha256_expected=$want_sha"
    FAIL=1
  fi
}

verify() {
  echo "model_dir=$MODEL_DIR"
  check gguf "$GGUF_NAME" "$GGUF_BYTES" "$GGUF_SHA" "$SKIP_GGUF_SHA"
  check mmproj "$MMPROJ_NAME" "$MMPROJ_BYTES" "$MMPROJ_SHA" 0
  check tokenizer "$TOK_NAME" "$TOK_BYTES" "$TOK_SHA" 0
  if [ "$FAIL" != "0" ]; then
    echo "sha256_verified=no"
    exit 1
  fi
  if [ "$SIZE_ONLY" = "1" ]; then
    echo "sha256_verified=size-only"
  else
    echo "sha256_verified=yes"
  fi
}

# fetch_one NAME URL BYTES
fetch_one() {
  local name="$1" url="$2" want_bytes="$3"
  local path="$MODEL_DIR/$name"
  if [ -f "$path" ] && [ "$(stat -f %z "$path")" = "$want_bytes" ]; then
    echo "fetch_${name}=present"
    return 0
  fi
  echo "fetch_${name}=downloading"
  # -C - resumes a partial file; a generic user agent, no token.
  curl -fL --retry 3 -A "crabinfer-model-fetch" -C - -o "$path" "$url"
}

case "$MODE" in
  verify)
    verify
    ;;
  fetch)
    mkdir -p "$MODEL_DIR"
    fetch_one "$GGUF_NAME" "$GGUF_URL" "$GGUF_BYTES"
    fetch_one "$MMPROJ_NAME" "$MMPROJ_URL" "$MMPROJ_BYTES"
    fetch_one "$TOK_NAME" "$TOK_URL" "$TOK_BYTES"
    verify
    ;;
  *)
    echo "unknown MODE=$MODE (verify|fetch)" >&2
    exit 2
    ;;
esac
