#!/usr/bin/env bash
# TAURI-05: map the release tag to a strict X.Y.Z app version (Tauri requires
# semver) and a DMG label carrying the full tag.
#   push v1.2-rc1        -> appver=1.2.0  label=v1.2-rc1
#   push v1.2.3          -> appver=1.2.3  label=v1.2.3
#   workflow_dispatch    -> appver=0.0.0  label=v0.0.0-dryrun
# Writes appver=/label= to $GITHUB_OUTPUT and echoes both lines.
set -euo pipefail

if [ -z "${GITHUB_OUTPUT:-}" ]; then
  echo "ERROR: GITHUB_OUTPUT is not set" >&2
  exit 1
fi

if [ "${GITHUB_EVENT_NAME:-}" = "push" ]; then
  LABEL="${GITHUB_REF_NAME:-}"
else
  LABEL="v0.0.0-dryrun"
fi

CORE="${LABEL#v}"
CORE="${CORE%%-*}"
MA="" MI="" PA="" REST=""
IFS=. read -r MA MI PA REST <<<"$CORE" || true
APPVER="${MA}.${MI:-0}.${PA:-0}"

if [ -n "$REST" ] || ! [[ "$APPVER" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
  echo "ERROR: tag '$LABEL' does not normalise to X.Y.Z semver (got '$APPVER')" >&2
  exit 1
fi

{
  echo "appver=$APPVER"
  echo "label=$LABEL"
} >>"$GITHUB_OUTPUT"
echo "appver=$APPVER"
echo "label=$LABEL"
