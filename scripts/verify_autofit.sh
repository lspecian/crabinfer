#!/usr/bin/env bash
# verify_autofit.sh: --auto-fit predicted VRAM vs the measured per-process VRAM (17-07, OPS-05/OPS-06).
#
# For each --model: `crabinfer plan <model> --json` (records the recommended
# row), start the server with `--serving --auto-fit`, wait for /health, send one
# chat, then compare /metrics crabinfer_autofit_predicted_vram_bytes with the
# server PID's used_memory from nvidia-smi --query-compute-apps.
# PASS per model: |predicted - measured| <= max(15% of measured, 300 MiB), the
# chat returned 200 and the log shows no out-of-memory.
#
# Usage:
#   scripts/verify_autofit.sh --bin target/debug/crabinfer-server [--cli target/debug/crabinfer] \
#       --model Qwen/Qwen2.5-0.5B-Instruct [--model ...] [--extra "--flag v"] [--port 18480] \
#       [--doc docs/validation/autofit-3060.md] [--evidence-out docs/validation/autofit-3060.evidence.json]
#   scripts/verify_autofit.sh --self-test
#
# Run GPU work under `flock /tmp/crabinfer-gpu.lock` on shared machines.
# --doc replaces the <!-- verdict:begin --> .. <!-- verdict:end --> block (commit,
# tree_clean, per-model numbers, one line `AUTOFIT: PASS` or `AUTOFIT: FAIL (<reason>)`).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="" CLI="" PORT=18480 DOC="" EVIDENCE="" SELF_TEST=0 EXTRA=""
MODELS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2 ;;
    --cli) CLI="$2"; shift 2 ;;
    --model) MODELS+=("$2"); shift 2 ;;
    --extra) EXTRA="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --doc) DOC="$2"; shift 2 ;;
    --evidence-out) EVIDENCE="$2"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Tolerance math, report writers and self-test (stdlib Python).
py() {
  python3 -I - "$@" <<'PY'
import json, os, subprocess, sys, tempfile

MIB = 1 << 20
BEGIN, END = "<!-- verdict:begin -->", "<!-- verdict:end -->"

def tolerance(measured):
    return max(0.15 * measured, 300 * MIB)

def judge(m):
    """m: {predicted, measured, chat_ok, oom} (bytes). Returns (pass, reason)."""
    if m.get("oom"):
        return False, "out of memory"
    if not m.get("chat_ok"):
        return False, "chat failed"
    p, x = m.get("predicted"), m.get("measured")
    if not p or not x:
        return False, "missing predicted or measured VRAM"
    d = abs(p - x)
    if d > tolerance(x):
        return False, f"|predicted - measured| {d / MIB:.0f} MiB > tolerance {tolerance(x) / MIB:.0f} MiB"
    return True, ""

def git(repo, *a):
    return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()

def summarize(models, commit, clean):
    out = []
    for m in models:
        ok, why = judge(m)
        out.append(dict(m, pass_=ok, reason=why))
    fails = [f"{m['id']}: {m['reason']}" for m in out if not m["pass_"]]
    if not out:
        fails = ["no models run"]
    verdict = "PASS" if not fails else "FAIL"
    ev = {
        "commit": commit, "tree_clean": clean,
        "models": [{"id": m["id"], "row": m.get("row"), "predicted": m.get("predicted"),
                    "measured": m.get("measured"), "tolerance": tolerance(m["measured"]) if m.get("measured") else None,
                    "chat_ok": m.get("chat_ok"), "oom": m.get("oom"), "pass": m["pass_"],
                    "reason": m["reason"], "server_chosen": m.get("chosen")} for m in out],
        "verdict": verdict,
    }
    if fails:
        ev["reason"] = "; ".join(fails)
    return ev

def block(ev):
    mib = lambda b: "-" if b is None else f"{b / MIB:.0f}"
    lines = [BEGIN, "", f"- commit: `{ev['commit']}` (tree_clean: {str(ev['tree_clean']).lower()})",
             "- tolerance: max(15% of measured, 300 MiB)", "",
             "| model | auto-fit row (server) | predicted MiB | measured MiB | diff MiB | tolerance MiB | result |",
             "|---|---|---|---|---|---|---|"]
    for m in ev["models"]:
        diff = "-" if not (m["predicted"] and m["measured"]) else f"{(m['predicted'] - m['measured']) / MIB:+.0f}"
        res = "PASS" if m["pass"] else f"FAIL ({m['reason']})"
        lines.append(f"| `{m['id']}` | {m.get('server_chosen') or '-'} | {mib(m['predicted'])} | {mib(m['measured'])} | {diff} | {mib(m['tolerance'])} | {res} |")
    lines += ["", "AUTOFIT: PASS" if ev["verdict"] == "PASS" else f"AUTOFIT: FAIL ({ev.get('reason', '')})", "", END]
    return "\n".join(lines)

def write_doc(path, ev):
    b = block(ev)
    text = open(path).read() if os.path.exists(path) else f"# Auto-fit on the RTX 3060\n\n{BEGIN}\n{END}\n"
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        text = head + b + rest.split(END, 1)[1]
    else:
        text = text.rstrip("\n") + "\n\n" + b + "\n"
    open(path, "w").write(text)

def self_test():
    G = 1 << 30
    assert tolerance(1 * G) == 300 * MIB
    assert tolerance(4 * G) == 0.15 * 4 * G
    assert judge({"predicted": 2000 * MIB, "measured": 2184 * MIB, "chat_ok": True})[0]
    assert not judge({"predicted": 1000 * MIB, "measured": 1400 * MIB, "chat_ok": True})[0]   # 400 > 300
    assert judge({"predicted": 3400 * MIB, "measured": 4000 * MIB, "chat_ok": True})[0]       # 600 = 15% of 4000
    assert not judge({"predicted": 3300 * MIB, "measured": 4000 * MIB, "chat_ok": True})[0]
    assert judge({"predicted": 2000 * MIB, "measured": 2000 * MIB, "chat_ok": True, "oom": True}) == (False, "out of memory")
    assert not judge({"predicted": 2000 * MIB, "measured": 2000 * MIB, "chat_ok": False})[0]
    assert not judge({"predicted": 0, "measured": 2000 * MIB, "chat_ok": True})[0]
    good = {"id": "a", "row": {"max_model_len": 32768}, "predicted": 2000 * MIB, "measured": 2100 * MIB, "chat_ok": True, "oom": False, "chosen": "ctx 32768"}
    bad = dict(good, id="b", predicted=500 * MIB)
    with tempfile.TemporaryDirectory() as d:
        doc, evp = os.path.join(d, "x.md"), os.path.join(d, "x.json")
        open(doc, "w").write(f"# t\n\nbefore\n\n{BEGIN}\nold\n{END}\n\nafter\n")
        ev = summarize([good], "abc", True)
        write_doc(doc, ev); json.dump(ev, open(evp, "w"))
        t = open(doc).read()
        assert t.count(BEGIN) == 1 and "old" not in t and "before" in t and "after" in t
        assert [l for l in t.splitlines() if l.startswith("AUTOFIT:")] == ["AUTOFIT: PASS"]
        e = json.load(open(evp))
        assert e["verdict"] == "PASS" and e["tree_clean"] and e["commit"] == "abc" and e["models"][0]["pass"]
        ev = summarize([good, bad], "abc", False)
        write_doc(doc, ev)
        v = [l for l in open(doc).read().splitlines() if l.startswith("AUTOFIT:")]
        assert len(v) == 1 and v[0].startswith("AUTOFIT: FAIL (b: ") and ev["verdict"] == "FAIL", v
        assert summarize([], "abc", True)["verdict"] == "FAIL"
        write_doc(os.path.join(d, "new.md"), summarize([good], "abc", True))
        assert "AUTOFIT: PASS" in open(os.path.join(d, "new.md")).read()
    print("self-test: ok")

cmd = sys.argv[1]
if cmd == "self-test":
    self_test()
elif cmd == "finish":
    results, repo, doc, evp = sys.argv[2:6]
    models = [json.loads(l) for l in open(results) if l.strip()]
    commit = git(repo, "rev-parse", "HEAD")
    clean = git(repo, "status", "--porcelain", "--", "crabinfer-core", "crabinfer-server", "crabinfer-cli", "scripts") == ""
    ev = summarize(models, commit, clean)
    if doc:
        write_doc(doc, ev)
    if evp:
        with open(evp, "w") as f:
            json.dump(ev, f, indent=2); f.write("\n")
    print(block(ev))
    sys.exit(0 if ev["verdict"] == "PASS" else 1)
elif cmd == "record":
    # record <results> <id> <plan_json_file> <predicted> <measured_mib> <chat_ok> <oom> <chosen>
    results, mid, planf, pred, meas, chat, oom, chosen = sys.argv[2:10]
    row = None
    try:
        p = json.load(open(planf))
        row = (p[0] if isinstance(p, list) else p).get("recommended")
    except Exception as e:
        row = {"error": str(e)}
    rec = {"id": mid, "row": row, "predicted": int(float(pred)) if pred else 0,
           "measured": int(meas) * MIB if meas else 0, "chat_ok": chat == "1", "oom": oom == "1", "chosen": chosen}
    open(results, "a").write(json.dumps(rec) + "\n")
    ok, why = judge(rec)
    print(f"{mid}: predicted {rec['predicted'] / MIB:.0f} MiB, measured {rec['measured'] / MIB:.0f} MiB -> {'PASS' if ok else 'FAIL ' + why}")
PY
}

if [[ $SELF_TEST == 1 ]]; then
  py self-test
  exit 0
fi

[[ -n "$BIN" && ${#MODELS[@]} -gt 0 ]] || { echo "need --bin and at least one --model (or --self-test)" >&2; exit 2; }
[[ -n "$CLI" ]] || CLI="$(dirname "$BIN")/crabinfer"
WORK="$(mktemp -d)"
SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT
RESULTS="$WORK/results.jsonl"
: >"$RESULTS"

metric() { curl -sf "http://127.0.0.1:$PORT/metrics" | awk -v n="$1" '$1 == n { print $2 }'; }
proc_mib() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', *' -v p="$1" '$1 == p { print $2 }'; }

for MODEL in "${MODELS[@]}"; do
  log="$WORK/server.log"
  # Plan on the idle GPU (the server's own VRAM would hide the row). `crabinfer plan`
  # reads the local cache only, so an uncached model is planned once the server fetched it.
  planned=0
  "$CLI" plan "$MODEL" --json >"$WORK/plan.json" 2>"$WORK/plan.err" && planned=1
  # shellcheck disable=SC2086
  "$BIN" --model "$MODEL" --serving --auto-fit --port "$PORT" $EXTRA >"$log" 2>&1 &
  SERVER_PID=$!
  ready=0
  for _ in $(seq 1 1200); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
  done
  if [[ $planned == 0 ]]; then
    "$CLI" plan "$MODEL" --json >"$WORK/plan.json" 2>"$WORK/plan.err" || echo "{}" >"$WORK/plan.json"
  fi
  chat_ok=0 pred="" meas="" chosen=""
  if [[ $ready == 1 ]]; then
    code=$(curl -s -o "$WORK/chat.json" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'content-type: application/json' \
      -d '{"model":"x","messages":[{"role":"user","content":"Write two sentences about crabs."}],"max_tokens":32,"temperature":0}' || true)
    [[ "$code" == 200 ]] && chat_ok=1
    pred=$(metric crabinfer_autofit_predicted_vram_bytes || true)
    meas=$(proc_mib "$SERVER_PID" || true)
  fi
  chosen=$(grep -o 'auto-fit: [^(]*' "$log" | head -1 | sed 's/^auto-fit: //; s/, *$//; s/ *$//' || true)
  oom=0
  grep -qiE 'out of memory|CUDA_ERROR_OUT_OF_MEMORY' "$log" && oom=1
  py record "$RESULTS" "$MODEL" "$WORK/plan.json" "$pred" "$meas" "$chat_ok" "$oom" "$chosen"
  [[ $ready == 1 ]] || { echo "--- server log tail ($MODEL)"; tail -5 "$log"; }
  kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
done

py finish "$RESULTS" "$REPO" "$DOC" "$EVIDENCE"
