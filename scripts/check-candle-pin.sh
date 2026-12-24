#!/usr/bin/env bash
# FORK-02 guard: every candle-* crate must come from ONE pinned git rev of the
# lspecian/candle fork, appear once per lockfile, and no local [patch] may leak into CI.
#
# Usage: scripts/check-candle-pin.sh [lockfile...]   (default: root + tauri lockfiles)
set -euo pipefail

cd "$(dirname "$0")/.."

fail=0
err() { echo "ERROR: $*" >&2; fail=1; }

# 1. Pinned rev from root Cargo.toml [workspace.dependencies].
revs=$(grep -E '^candle-[a-z-]+ *= *\{.*git *=.*rev *=' Cargo.toml | sed -E 's/.*rev *= *"([^"]*)".*/\1/' | sort -u)
count=$(grep -cE '^candle-[a-z-]+ *= *\{.*git *=.*rev *=' Cargo.toml || true)
if [ "$count" -ne 5 ]; then
  err "expected 5 rev-pinned candle-* lines in Cargo.toml [workspace.dependencies], found $count"
fi
if [ "$(printf '%s\n' "$revs" | grep -c .)" -ne 1 ]; then
  err "candle-* workspace deps carry different revs: $(echo $revs)"
fi
REV=$(printf '%s\n' "$revs" | head -n1)
if ! printf '%s' "$REV" | grep -Eq '^[0-9a-f]{40}$'; then
  err "candle rev is not a full 40-char SHA: '$REV'"
fi
EXPECTED="git+https://github.com/lspecian/candle?rev=$REV#$REV"

# 2. Lockfile checks.
if [ "$#" -gt 0 ]; then
  locks=("$@")
else
  locks=(Cargo.lock examples/tauri-demo/src-tauri/Cargo.lock)
fi
for lock in "${locks[@]}"; do
  if [ ! -f "$lock" ]; then err "$lock not found"; continue; fi
  pkgs=$(awk '
    /^\[\[package\]\]/ { if (n != "") print n, (s == "" ? "<none>" : s); n=""; s="" }
    /^name = "candle-/ { n=$3; gsub(/"/, "", n) }
    /^source = / { s=$3; gsub(/"/, "", s) }
    END { if (n != "") print n, (s == "" ? "<none>" : s) }
  ' "$lock")
  if [ -z "$pkgs" ]; then err "$lock: no candle-* packages found"; continue; fi
  dups=$(printf '%s\n' "$pkgs" | awk '{print $1}' | sort | uniq -d)
  if [ -n "$dups" ]; then err "$lock: duplicate candle packages: $(echo $dups)"; fi
  bad=$(printf '%s\n' "$pkgs" | awk -v e="$EXPECTED" '$2 != e')
  if [ -n "$bad" ]; then
    err "$lock: candle packages not from the pinned source ($EXPECTED):"
    printf '%s\n' "$bad" >&2
  fi
done

# 3. Local override must never reach CI.
if [ -f .cargo/config.toml ] && grep -q '\[patch' .cargo/config.toml; then
  if [ -n "${CI:-}" ]; then
    err ".cargo/config.toml contains [patch] while CI is set"
  else
    echo "WARNING: local candle override active (.cargo/config.toml); builds do not use the pinned rev" >&2
  fi
fi

# 4. cargo metadata cross-check (unique candle-* package ids per name).
if [ "$#" -eq 0 ] && [ ! -f .cargo/config.toml ]; then
  if command -v python3 >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1; then
    if meta=$(cargo metadata --format-version 1 --locked 2>/dev/null); then
      if ! printf '%s' "$meta" | python3 -I -c '
import json, sys, collections
d = json.load(sys.stdin)
c = collections.defaultdict(set)
for p in d["packages"]:
    if p["name"].startswith("candle-"):
        c[p["name"]].add(p["id"])
bad = {k: sorted(v) for k, v in c.items() if len(v) > 1}
if bad:
    print("duplicate candle package ids in cargo metadata:", bad, file=sys.stderr)
    sys.exit(1)
'; then fail=1; fi
    else
      err "cargo metadata --locked failed"
    fi
  else
    echo "note: python3/cargo missing, skipping cargo metadata cross-check"
  fi
fi

if [ "$fail" -ne 0 ]; then exit 1; fi
echo "candle pin OK: $REV (${locks[*]})"
