#!/usr/bin/env bash
# MCI-01: fail if a retired or moving macOS runner label appears in workflows.
set -u
cd "$(dirname "$0")/.."
if grep -rnE '(runs-on:|os:)[[:space:]]*macos-(1[0-4]|latest)\b' "${1:-.github/workflows}"; then
  echo "ERROR: use the pinned label macos-26 (no macos-14 or macos-latest)" >&2
  exit 1
fi
echo "runner labels OK"
