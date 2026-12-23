#!/usr/bin/env bash
# TAURI-05: fail if the release DMG wiring in release.yml (or the ad-hoc
# signing in tauri.conf.json) is removed or weakened.
# Usage: scripts/check-release-dmg.sh [release.yml] [tauri.conf.json]
set -u
cd "$(dirname "$0")/.."
WF="${1:-.github/workflows/release.yml}"
CONF="${2:-examples/tauri-demo/src-tauri/tauri.conf.json}"
FAILS=0

fail() {
  echo "ERROR: $*" >&2
  FAILS=$((FAILS + 1))
}

for f in "$WF" "$CONF"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: $f not found" >&2
    exit 1
  fi
done

# Print one top-level job block (2-space indented key up to the next job key).
job_block() {
  awk -v job="  $1:" '
    $0 == job { on = 1; print; next }
    on && /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { exit }
    on && /^[^[:space:]#]/ { exit }
    on { print }
  ' "$WF"
}

# fixed-string check inside a text blob
has() { grep -qF -- "$2" <<<"$1"; }

# ─── build-tauri job ───────────────────────────────────────────────
BT=$(job_block build-tauri)
if [ -z "$BT" ]; then
  fail "job 'build-tauri:' missing in $WF"
else
  for needle in 'runs-on: macos-26' 'tauri build' '--bundles app,dmg' 'Signature=adhoc' 'name: desktop-dmg'; do
    has "$BT" "$needle" || fail "build-tauri job lacks '$needle'"
  done
fi

# ─── create-release job ────────────────────────────────────────────
CR=$(job_block create-release)
if [ -z "$CR" ]; then
  fail "job 'create-release:' missing in $WF"
else
  NEEDS=$(grep -E '^[[:space:]]+needs:' <<<"$CR" | head -n 1)
  has "$NEEDS" 'build-tauri' || fail "create-release needs: does not include build-tauri"
  grep -qE "^[[:space:]]+if: github\.event_name == 'push'[[:space:]]*$" <<<"$CR" \
    || fail "create-release lost \"if: github.event_name == 'push'\" (dry runs must not release)"
fi

N=$(grep -cF 'artifacts/desktop-dmg/*.dmg' "$WF")
[ "$N" -ge 2 ] || fail "artifacts/desktop-dmg/*.dmg must appear in SHA256SUMS and files: (found $N)"

grep -qF "prerelease: \${{ contains(github.ref_name, '-') }}" "$WF" \
  || fail "prerelease: \${{ contains(github.ref_name, '-') }} missing"
grep -qF 'make_latest:' "$WF" || fail "make_latest: missing"
grep -qF 'fail_on_unmatched_files: true' "$WF" || fail "fail_on_unmatched_files: true missing"

# ─── registry publishers never run for prerelease tags ─────────────
for job in build-docker publish-npm publish-crate; do
  B=$(job_block "$job")
  if [ -z "$B" ]; then
    fail "job '$job:' missing in $WF"
    continue
  fi
  IFLINE=$(grep -E '^    if:' <<<"$B" | head -n 1)
  has "$IFLINE" "!contains(github.ref_name, '-')" \
    || fail "$job if: lacks !contains(github.ref_name, '-')"
done

# ─── no paid signing / notarization / tauri-action (SIGN-01 deferred) ─
for banned in 'tauri-apps/tauri-action' 'APPLE_CERTIFICATE' 'APPLE_ID' 'APPLE_TEAM_ID' 'notarytool'; do
  if grep -qF -- "$banned" "$WF"; then
    fail "'$banned' found in $WF (no Developer ID / notarization / tauri-action)"
  fi
done

# ─── ad-hoc signing ────────────────────────────────────────────────
grep -qF '"signingIdentity": "-"' "$CONF" || fail "$CONF lacks \"signingIdentity\": \"-\""

# ─── version mapping self-test (scripts/release-version.sh) ────────
# check_ver EVENT REF EXPECTED_APPVER EXPECTED_LABEL
check_ver() {
  local out rc got_ver got_label
  out=$(mktemp)
  GITHUB_OUTPUT="$out" GITHUB_EVENT_NAME="$1" GITHUB_REF_NAME="$2" \
    bash scripts/release-version.sh >/dev/null 2>&1
  rc=$?
  got_ver=$(sed -n 's/^appver=//p' "$out")
  got_label=$(sed -n 's/^label=//p' "$out")
  rm -f "$out"
  if [ "$rc" -ne 0 ] || [ "$got_ver" != "$3" ] || [ "$got_label" != "$4" ]; then
    fail "release-version.sh $1 '$2': got rc=$rc appver='$got_ver' label='$got_label', want '$3' / '$4'"
  fi
}
# check_ver_fails REF
check_ver_fails() {
  local out rc
  out=$(mktemp)
  GITHUB_OUTPUT="$out" GITHUB_EVENT_NAME=push GITHUB_REF_NAME="$1" \
    bash scripts/release-version.sh >/dev/null 2>&1
  rc=$?
  rm -f "$out"
  [ "$rc" -ne 0 ] || fail "release-version.sh accepted invalid tag '$1'"
}

check_ver push v1.2-rc1 1.2.0 v1.2-rc1
check_ver push v1.2.0 1.2.0 v1.2.0
check_ver push v1.2 1.2.0 v1.2
check_ver push v1.2.3 1.2.3 v1.2.3
check_ver push v1.2.0-rc.1 1.2.0 v1.2.0-rc.1
check_ver workflow_dispatch v1.2-impl 0.0.0 v0.0.0-dryrun
check_ver_fails v01.2
check_ver_fails vfoo
check_ver_fails v1.2.3.4

if [ "$FAILS" -gt 0 ]; then
  echo "release DMG wiring: $FAILS check(s) failed" >&2
  exit 1
fi
echo "release DMG wiring OK"
