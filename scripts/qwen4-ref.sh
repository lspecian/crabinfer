#!/usr/bin/env bash
# llama.cpp references for the real Qwen4-35B-A3B tests (plan 23-07).
#
#   MODE=check bash scripts/qwen4-ref.sh               # default: references present, build matches
#   MODE=regen bash scripts/qwen4-ref.sh               # re-run llama.cpp for every reference
#   MODE=regen ONLY=long bash scripts/qwen4-ref.sh     # just the long prompt (simple_long.txt + prompts.json entry)
#   MODE=regen ONLY=simple|evalcb bash scripts/qwen4-ref.sh
#
# MODEL defaults to the gate GGUF in ~/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/.
# REF_DIR (default ~/.crabinfer/qwen4-ref/ref) keeps the stderr logs and raw dumps (not committed).
# Regen loads the 37 GB model; run one regen at a time and not alongside a real-model cargo test.
#
# Files written into crabinfer-core/src/serving/testing/golden/qwen4/:
#   simple_p{0,1,2}.txt   llama-simple -m "$MODEL" -n 64 "$p"  (stdout: the prompt, then 64 greedy tokens)
#   simple_long.txt       llama-simple -m "$MODEL" -n 32 "$(cat long_prompt.txt)"
#   prompts.json          the "long" entry: n_tokens, ids_sha256 (sha256 of the ids joined with ","), text_sha256
#   evalcb_summary.json   llama-eval-callback -p "The capital of France is" -n 1 -c 256 -> qwen4_evalcb_extract.py
#
# Prints key=value lines; exit 1 on a missing reference or a build mismatch (check),
# or on any failed llama.cpp run (regen). bash 3.2 compatible (macOS /bin/bash).
set -euo pipefail

MODE="${MODE:-check}"
ONLY="${ONLY:-all}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
G="$ROOT/crabinfer-core/src/serving/testing/golden/qwen4"
MODEL="${MODEL:-$HOME/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/Qwen4-35B-A3B-Q4_K_M.gguf}"
REF_DIR="${REF_DIR:-$HOME/.crabinfer/qwen4-ref/ref}"
LONG_MIN_TOKENS=2600

fail() { echo "error: $*" >&2; exit 1; }

command -v llama-cli >/dev/null || fail "llama-cli not on PATH (brew install llama.cpp)"
BUILD_LINE="$(llama-cli --version 2>&1 | grep -E '^version:' | head -1 || true)"
[ -n "$BUILD_LINE" ] || fail "llama-cli --version printed no version line"
echo "llama_build=$BUILD_LINE"
# The build of record is the one quoted in golden/qwen4/README.md.
RECORDED="$(grep -oE 'version: [0-9.]+ \(build [0-9]+, commit [0-9a-f]+\)' "$G/README.md" | head -1 || true)"
[ -n "$RECORDED" ] || fail "no 'version: ... (build N, commit X)' line in $G/README.md"
echo "recorded_build=$RECORDED"

check() {
  local missing=0 f
  for f in simple_p0.txt simple_p1.txt simple_p2.txt long_prompt.txt simple_long.txt prompts.json evalcb_summary.json; do
    if [ -s "$G/$f" ]; then echo "ref_ok=$f"; else echo "ref_missing=$f"; missing=1; fi
  done
  [ "$missing" = 0 ] || fail "references missing (MODE=regen to recreate)"
  python3 -I - "$G" "$LONG_MIN_TOKENS" <<'PY'
import hashlib, json, sys
g, lo = sys.argv[1], int(sys.argv[2])
d = json.load(open(f"{g}/prompts.json"))
p = [x for x in d["prompts"] if x.get("name") == "long"]
assert p, "prompts.json has no 'long' entry"
p = p[0]
text = open(f"{g}/long_prompt.txt", encoding="utf-8").read().rstrip("\n")
sha = hashlib.sha256(text.encode()).hexdigest()
assert p["text_sha256"] == sha, f"long_prompt.txt changed since the reference run ({sha} != {p['text_sha256']}); MODE=regen ONLY=long"
assert p["n_tokens"] >= lo, f"long prompt has {p['n_tokens']} tokens (< {lo})"
print(f"long_tokens={p['n_tokens']}")
PY
  if [ "$BUILD_LINE" = "$RECORDED" ]; then
    echo "build_match=yes"
  else
    echo "build_match=no"
    fail "llama.cpp is '$BUILD_LINE' but the references were made with '$RECORDED': MODE=regen, then record both builds in README.md"
  fi
}

regen_simple() {
  local i=0 p
  for p in "Write a short story about a lighthouse keeper." "Explain how a hash map works, step by step." "The capital of France is"; do
    echo "regen=simple_p$i"
    llama-simple -m "$MODEL" -n 64 "$p" > "$REF_DIR/simple_p$i.txt" 2> "$REF_DIR/simple_p$i.err" || fail "llama-simple p$i (see $REF_DIR/simple_p$i.err)"
    cp "$REF_DIR/simple_p$i.txt" "$G/simple_p$i.txt"
    i=$((i + 1))
  done
}

regen_long() {
  local text ids
  text="$(cat "$G/long_prompt.txt")"
  echo "regen=simple_long"
  llama-simple -m "$MODEL" -n 32 "$text" > "$REF_DIR/simple_long.txt" 2> "$REF_DIR/simple_long.err" || fail "llama-simple long (see $REF_DIR/simple_long.err)"
  cp "$REF_DIR/simple_long.txt" "$G/simple_long.txt"
  ids="$(llama-tokenize -m "$MODEL" -p "$text" --ids --log-disable 2>/dev/null | tail -1)"
  printf '%s\n' "$ids" > "$REF_DIR/long_ids.json"
  python3 -I - "$G" "$REF_DIR/long_ids.json" "$LONG_MIN_TOKENS" <<'PY'
import hashlib, json, sys
g, ids_path, lo = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = json.load(open(ids_path))
assert len(ids) >= lo, f"long prompt has {len(ids)} tokens (< {lo}); make long_prompt.txt longer"
text = open(f"{g}/long_prompt.txt", encoding="utf-8").read().rstrip("\n")
entry = {
    "name": "long",
    "text_file": "long_prompt.txt",
    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    "n_tokens": len(ids),
    "ids_sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
    "ids_head": ids[:8],
    "ids_tail": ids[-8:],
    "ref": "simple_long.txt",
    "n_predict": 32,
}
path = f"{g}/prompts.json"
d = json.load(open(path))
d["prompts"] = [p for p in d["prompts"] if p.get("name") != "long"] + [entry]
with open(path, "w") as f:
    json.dump(d, f, indent=2)
    f.write("\n")
print(f"long_tokens={len(ids)}")
PY
}

regen_evalcb() {
  echo "regen=evalcb"
  llama-eval-callback -m "$MODEL" -p "The capital of France is" -n 1 -c 256 > "$REF_DIR/evalcb.txt" 2>&1 || fail "llama-eval-callback (see $REF_DIR/evalcb.txt)"
  python3 -I "$ROOT/scripts/qwen4_evalcb_extract.py" --in "$REF_DIR/evalcb.txt" --out "$G/evalcb_summary.json" --llama-build "$BUILD_LINE"
}

case "$MODE" in
  check) check ;;
  regen)
    [ -f "$MODEL" ] || fail "model not found: $MODEL (MODE=fetch bash scripts/qwen4-model.sh)"
    command -v llama-simple >/dev/null || fail "llama-simple not on PATH"
    mkdir -p "$REF_DIR"
    case "$ONLY" in
      all) regen_simple; regen_long; regen_evalcb ;;
      simple) regen_simple ;;
      long) regen_long ;;
      evalcb) regen_evalcb ;;
      *) fail "ONLY=$ONLY (expected all, simple, long or evalcb)" ;;
    esac
    [ "$BUILD_LINE" = "$RECORDED" ] || echo "note=regenerated with '$BUILD_LINE' (README records '$RECORDED'): update README.md"
    check
    ;;
  *) fail "MODE=$MODE (expected check or regen)" ;;
esac
