#!/usr/bin/env bash
# Speculative decoding validation on a real GPU (3060 / H100), Phase 15.
#
# 1. Start the server with --spec off and collect greedy completions for a
#    built-in prompt set (4 repetitive / code-edit prompts, 4 free-text),
#    with per-token logprobs (top 2) as the reference.
# 2. Restart with --spec <mode> (plus --draft-model if given), collect the
#    same completions (no logprobs: logprob requests are never speculated),
#    and scrape /metrics before/after.
# 3. Per prompt: EQUAL, or first_divergence=<char>/<token> with
#    gap=<lp1-lp2> = the spec-off top-2 logprob gap at the first divergent
#    token (a near-tie when gap < 1e-3; RESEARCH Pitfall 6: verify runs the
#    target at GEMM M = sum(k+1) rows, plain decode at M = batch).
# 4. Metrics: offered / accepted / emitted per source, verify steps, skipped
#    per reason, switches, crabinfer_cuda_graph_replays_total delta,
#    crabinfer_spec_mtp_enabled.
# 5. --ab: scripts/ab_bench.py tok/s A/B, arm A = --spec <mode>, arm B =
#    --spec off, with a noise arm.
#
# Exit 1 if any divergence has gap >= GAP_TOL (1e-3), if a fixed source
# (ngram|mtp|model) accepted 0 tokens, if a server fails to start, or if
# ab_bench fails (leak check / aborted arm).
#
# Usage:
#   scripts/verify_spec.sh --bin PATH --model PATH [--draft-model PATH]
#       [--spec auto|ngram|mtp|model] [--port 18090] [--prompts N=8]
#       [--max-tokens 64] [--extra-args "..."] [--ab]
#       [--ab-prompts rep|free|all | --ab-prompts-file F] [--ab-rounds 2]
#       [--ab-requests 5] [--out DIR]
#   --ab-prompts picks the built-in repetitive (prompts 0-3), free-text
#   (4-7) or all 8 prompts for the A/B (default: ab_bench's single prompt).
#   scripts/verify_spec.sh --self-test
#
# Env: GAP_TOL (1e-3), AB_RAM_TOL_MIB (256; 4096 on shared dev boxes),
#      HEALTH_TIMEOUT (300 s).
# Requires: curl, python3 (stdlib only). Wrap GPU runs in
#   flock /tmp/crabinfer-gpu.lock scripts/verify_spec.sh ...
# Portable to macOS (Metal, 22-03): no /proc, nvidia-smi or GNU date needed.
# --bin/--model are word-split into the server command (and by ab_bench's
# shlex), so use paths without spaces (symlink the model if needed).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN=""; MODEL=""; DRAFT=""; SPEC="auto"; PORT="18090"; NPROMPTS=8; MAXTOK=64
EXTRA=""; AB=0; AB_PROMPTS=""; AB_SET=""; AB_ROUNDS=2; AB_REQUESTS=5; OUT=""; SELF_TEST=0
GAP_TOL="${GAP_TOL:-1e-3}"
AB_RAM_TOL_MIB="${AB_RAM_TOL_MIB:-256}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-300}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --draft-model) DRAFT="$2"; shift 2;;
    --spec) SPEC="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --prompts) NPROMPTS="$2"; shift 2;;
    --max-tokens) MAXTOK="$2"; shift 2;;
    --extra-args) EXTRA="$2"; shift 2;;
    --ab) AB=1; shift;;
    --ab-prompts-file) AB_PROMPTS="$2"; shift 2;;
    --ab-prompts) AB_SET="$2"; shift 2;;
    --ab-rounds) AB_ROUNDS="$2"; shift 2;;
    --ab-requests) AB_REQUESTS="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --self-test) SELF_TEST=1; shift;;
    -h|--help) sed -n 2,33p "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

HELPER_DIR=$(mktemp -d)
HELPER="$HELPER_DIR/spec_helper.py"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
  rm -rf "$HELPER_DIR"
}
trap cleanup EXIT

cat >"$HELPER" <<'PY'
import json, sys, urllib.request

PROMPTS = [
    # Repetitive / code-edit-like (n-gram territory).
    "Repeat this Python function exactly, but rename `total` to `acc` everywhere:\n\n"
    "def sum_list(values):\n    total = 0\n    for v in values:\n        total += v\n    return total\n",
    "Continue this CSV with 6 more rows in the same format:\n"
    "id,name,qty,price\n1,apple,3,0.50\n2,banana,5,0.25\n3,cherry,7,0.10\n4,date,2,1.20\n",
    "Write the numbers from 1 to 40 separated by commas.",
    "Copy this text twice: The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog.",
    # Free text.
    "Explain the theory of relativity in simple terms.",
    "Write a short story about a lighthouse keeper.",
    "What are the main causes of inflation?",
    "Describe how a bicycle works.",
]


def post(port, prompt, max_tokens, logprobs):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 2
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def cmd_collect(port, n, max_tokens, logprobs, out):
    res = []
    for p in PROMPTS[:int(n)]:
        res.append(post(port, p, int(max_tokens), logprobs == "1"))
    with open(out, "w") as f:
        json.dump(res, f)


def parse_metrics(text):
    """{'name{labels}': value} for every sample line."""
    m = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                m[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return m


SOURCES = ["ngram", "mtp", "model"]
REASONS = ["sampling", "guided_unsupported", "logprobs", "lookahead_alloc", "batch_cap"]


def metric_delta(before, after, key):
    return after.get(key, 0.0) - before.get(key, 0.0)


def metrics_report(before_text, after_text):
    b, a = parse_metrics(before_text), parse_metrics(after_text)
    rep = {}
    for s in SOURCES:
        for name in ["draft_tokens_offered", "draft_tokens_accepted", "emitted_tokens", "drafts"]:
            rep[f"{name}.{s}"] = metric_delta(b, a, f'crabinfer_spec_{name}_total{{source="{s}"}}')
    for r in sorted({k.split('"')[1] for k in a if k.startswith("crabinfer_spec_skipped_total{")} | set(REASONS)):
        rep[f"skipped.{r}"] = metric_delta(b, a, f'crabinfer_spec_skipped_total{{reason="{r}"}}')
    for t in ["none"] + SOURCES:
        rep[f"switches_to.{t}"] = metric_delta(b, a, f'crabinfer_spec_source_switches_total{{to="{t}"}}')
    rep["verify_steps"] = metric_delta(b, a, "crabinfer_spec_verify_steps_total")
    rep["verify_seconds"] = metric_delta(b, a, "crabinfer_spec_verify_seconds_total")
    rep["graph_replays"] = metric_delta(b, a, "crabinfer_cuda_graph_replays_total")
    rep["graphs_captured"] = a.get("crabinfer_cuda_graphs_captured", 0.0)
    rep["graphs_enabled"] = a.get("crabinfer_cuda_graphs_enabled", 0.0)
    rep["mtp_enabled"] = a.get("crabinfer_spec_mtp_enabled", 0.0)
    return rep


def first_divergence(ref_text, got_text, ref_tokens):
    """(char_idx, token_idx, exact_map) or None when equal.
    ref_tokens: list of token strings of the reference completion."""
    if ref_text == got_text:
        return None
    n = min(len(ref_text), len(got_text))
    c = next((i for i in range(n) if ref_text[i] != got_text[i]), n)
    pos, tok_idx = 0, None
    for j, t in enumerate(ref_tokens):
        if pos + len(t) > c:
            tok_idx = j
            break
        pos += len(t)
    if tok_idx is None:
        tok_idx = len(ref_tokens)
    return c, tok_idx, "".join(ref_tokens) == ref_text


def top2_gap(lp_entry):
    tops = sorted((t["logprob"] for t in (lp_entry.get("top_logprobs") or [])), reverse=True)
    if len(tops) < 2:
        return None
    return tops[0] - tops[1]


def compare(off_json, spec_json, gap_tol):
    off, spec = json.load(open(off_json)), json.load(open(spec_json))
    rows, worst = [], 0
    for i, (o, s) in enumerate(zip(off, spec)):
        ot = o["choices"][0]["message"].get("content") or ""
        st = s["choices"][0]["message"].get("content") or ""
        lps = ((o["choices"][0].get("logprobs") or {}).get("content")) or []
        toks = [e["token"] for e in lps]
        d = first_divergence(ot, st, toks)
        n_tok = s.get("usage", {}).get("completion_tokens", 0)
        if d is None:
            rows.append(f"prompt={i} EQUAL tokens={n_tok}")
            continue
        c, j, exact = d
        if j < len(lps):
            g = top2_gap(lps[j])
            top = sorted(lps[j].get("top_logprobs") or [], key=lambda t: -t["logprob"])
            alt = top[1]["token"] if len(top) > 1 else None
            start = sum(len(t) for t in toks[:j])
            spec_took_top2 = alt is not None and st[start:].startswith(alt)
        else:
            g, alt, spec_took_top2 = None, None, False
        # A divergence past the reference's end (length only) has no gap.
        near = g is not None and g < gap_tol
        if not near:
            worst = 1
        gs = f"{g:.6f}" if g is not None else "n/a"
        rows.append(
            f"prompt={i} first_divergence=char:{c}/token:{j} gap={gs} "
            f"{'NEAR-TIE' if near else 'FAIL'} spec_took_top2={spec_took_top2} "
            f"token_map={'exact' if exact else 'approx'} off_tok={toks[j] if j < len(toks) else None!r} alt={alt!r}"
        )
    return rows, worst


def cmd_compare(off_json, spec_json, gap_tol):
    rows, worst = compare(off_json, spec_json, float(gap_tol))
    for r in rows:
        print(r)
    sys.exit(worst)


def cmd_write_prompts(kind, out):
    sel = {"rep": PROMPTS[:4], "free": PROMPTS[4:], "all": PROMPTS}[kind]
    with open(out, "w") as f:
        for p in sel:
            f.write(json.dumps({"prompt": p}) + "\n")


def cmd_metrics(before, after, spec):
    rep = metrics_report(open(before).read(), open(after).read())
    for k, v in rep.items():
        print(f"{k}={v:g}")
    acc = {s: rep[f"draft_tokens_accepted.{s}"] for s in SOURCES}
    off = {s: rep[f"draft_tokens_offered.{s}"] for s in SOURCES}
    for s in SOURCES:
        if off[s]:
            print(f"acceptance.{s}={acc[s] / off[s]:.3f}")
    if spec in SOURCES and acc[spec] == 0:
        print(f"FAIL: fixed source {spec} accepted 0 tokens")
        sys.exit(1)


def self_test():
    before = (
        'crabinfer_spec_draft_tokens_offered_total{source="ngram"} 10\n'
        'crabinfer_spec_draft_tokens_accepted_total{source="ngram"} 4\n'
        'crabinfer_spec_skipped_total{reason="sampling"} 1\n'
        "crabinfer_spec_verify_steps_total 3\n"
        "crabinfer_cuda_graph_replays_total 100\n"
        "# HELP x y\n"
    )
    after = (
        'crabinfer_spec_draft_tokens_offered_total{source="ngram"} 30\n'
        'crabinfer_spec_draft_tokens_accepted_total{source="ngram"} 19\n'
        'crabinfer_spec_draft_tokens_accepted_total{source="mtp"} 0\n'
        'crabinfer_spec_skipped_total{reason="sampling"} 4\n'
        'crabinfer_spec_source_switches_total{to="ngram"} 2\n'
        "crabinfer_spec_verify_steps_total 9\n"
        "crabinfer_cuda_graph_replays_total 160\n"
        "crabinfer_cuda_graphs_captured 6\n"
        "crabinfer_spec_mtp_enabled 0\n"
    )
    r = metrics_report(before, after)
    assert r["draft_tokens_offered.ngram"] == 20, r
    assert r["draft_tokens_accepted.ngram"] == 15, r
    assert r["skipped.sampling"] == 3, r
    assert r["switches_to.ngram"] == 2, r
    assert r["verify_steps"] == 6 and r["graph_replays"] == 60, r
    assert r["graphs_captured"] == 6 and r["mtp_enabled"] == 0, r
    assert parse_metrics("a{b=\"c\"} 1.5\n#x\n") == {'a{b="c"}': 1.5}
    # Divergence mapping and the gap rule.
    toks = ["Hello", ",", " world", "!"]
    assert first_divergence("Hello, world!", "Hello, world!", toks) is None
    assert first_divergence("Hello, world!", "Hello, there", toks) == (7, 2, True)
    assert first_divergence("Hello", "Hello world", ["Hello"]) == (5, 1, True)
    entry = {"top_logprobs": [{"token": "a", "logprob": -0.5}, {"token": "b", "logprob": -0.5004}]}
    assert abs(top2_gap(entry) - 0.0004) < 1e-9
    assert top2_gap({"top_logprobs": [{"token": "a", "logprob": -0.1}]}) is None
    import os, tempfile
    d = tempfile.mkdtemp()
    def resp(text, lps=None):
        ch = {"message": {"content": text}}
        if lps is not None:
            ch["logprobs"] = {"content": lps}
        return {"choices": [ch], "usage": {"completion_tokens": 4}}
    lp = lambda t, a, b: {"token": t, "logprob": a, "top_logprobs": [{"token": t, "logprob": a}, {"token": "X", "logprob": b}]}
    off = [resp("ab", [lp("a", -0.1, -3.0), lp("b", -0.2, -0.2003)]), resp("cd", [lp("c", -0.1, -2.0), lp("d", -0.1, -2.0)])]
    spec_near = [resp("ab"), resp("cX")]
    json.dump(off, open(os.path.join(d, "off.json"), "w"))
    json.dump(spec_near, open(os.path.join(d, "spec.json"), "w"))
    rows, worst = compare(os.path.join(d, "off.json"), os.path.join(d, "spec.json"), 1e-3)
    assert worst == 1 and "FAIL" in rows[1] and rows[0].startswith("prompt=0 EQUAL"), rows
    spec_tie = [resp("aX"), resp("cd")]
    json.dump(spec_tie, open(os.path.join(d, "spec.json"), "w"))
    rows, worst = compare(os.path.join(d, "off.json"), os.path.join(d, "spec.json"), 1e-3)
    assert worst == 0 and "NEAR-TIE" in rows[0] and "spec_took_top2=True" in rows[0], rows
    print("SELF-TEST OK")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "collect":
        cmd_collect(*sys.argv[2:7])
    elif c == "compare":
        cmd_compare(*sys.argv[2:5])
    elif c == "metrics":
        cmd_metrics(*sys.argv[2:5])
    elif c == "write-prompts":
        cmd_write_prompts(*sys.argv[2:4])
    elif c == "self-test":
        self_test()
    else:
        sys.exit(f"unknown helper command {c}")
PY

py() { python3 -I "$HELPER" "$@"; }

if [[ $SELF_TEST -eq 1 ]]; then
  bash -n "$0"
  py self-test
  d=$(mktemp -d); py write-prompts rep "$d/p.jsonl"; [[ $(wc -l <"$d/p.jsonl") -eq 4 ]]; rm -rf "$d"
  echo "SELF-TEST OK (script)"
  exit 0
fi

[[ -x "$BIN" ]] || { echo "need --bin (executable)" >&2; exit 2; }
[[ -e "$MODEL" ]] || { echo "need --model PATH" >&2; exit 2; }
case "$SPEC" in auto|ngram|mtp|model) ;; *) echo "--spec must be auto|ngram|mtp|model" >&2; exit 2;; esac
case "$AB_SET" in ""|rep|free|all) ;; *) echo "--ab-prompts must be rep|free|all" >&2; exit 2;; esac
[[ "$SPEC" != "model" || -n "$DRAFT" ]] || { echo "--spec model needs --draft-model" >&2; exit 2; }
(( NPROMPTS >= 1 && NPROMPTS <= 8 )) || { echo "--prompts must be 1..8" >&2; exit 2; }

[[ -n "$OUT" ]] || OUT=$(mktemp -d)
mkdir -p "$OUT"
DRAFT_ARGS=""
[[ -n "$DRAFT" ]] && DRAFT_ARGS="--draft-model $DRAFT"
BASE_CMD="$BIN --model $MODEL --serving $EXTRA"

# Portable (22-03): macOS has no /proc or nvidia-smi; Linux output unchanged.
if [[ "$(uname -s)" == "Darwin" ]]; then
  load() { echo "load=$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1, $2, $3}') gpu_util=n/a"; }
else
  load() { echo "load=$(cut -d' ' -f1-3 /proc/loadavg) gpu_util=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"; }
fi
# Wall clock in seconds with sub-second precision (BSD date has no
# nanoseconds format).
now() { python3 -c 'import time; print(time.time())'; }

start_server() { # $1 = name, rest = extra args
  local name="$1"; shift
  # shellcheck disable=SC2086
  $BASE_CMD --port "$PORT" "$@" >"$OUT/server_$name.log" 2>&1 &
  SERVER_PID=$!
  local t=0
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server ($name) exited during startup"; tail -20 "$OUT/server_$name.log"; SERVER_PID=""; return 1
    fi
    sleep 1; t=$((t + 1))
    (( t < HEALTH_TIMEOUT )) || { echo "server ($name) not healthy after ${HEALTH_TIMEOUT}s"; return 1; }
  done
}

stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  sleep 2
}

FAIL=0
echo "== verify_spec: spec=$SPEC model=$MODEL draft=${DRAFT:-none} prompts=$NPROMPTS max_tokens=$MAXTOK"
echo "commit=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo ?) $(load)"

# 1. Reference: --spec off, with logprobs (top 2).
start_server off --spec off || exit 1
curl -sf "http://127.0.0.1:$PORT/metrics" >"$OUT/off_metrics_before.txt"
T0=$(now)
py collect "$PORT" "$NPROMPTS" "$MAXTOK" 1 "$OUT/off.json"
T1=$(now)
curl -sf "http://127.0.0.1:$PORT/metrics" >"$OUT/off_metrics_after.txt"
stop_server

# 2. Speculative run.
# shellcheck disable=SC2086
start_server "$SPEC" --spec "$SPEC" $DRAFT_ARGS || exit 1
if [[ -n "$DRAFT" ]]; then
  grep -aE "draft|Draft" "$OUT/server_$SPEC.log" | grep -aiE "load|vocab|reject" | head -3 || true
fi
curl -sf "http://127.0.0.1:$PORT/metrics" >"$OUT/spec_metrics_before.txt"
T2=$(now)
py collect "$PORT" "$NPROMPTS" "$MAXTOK" 0 "$OUT/spec.json"
T3=$(now)
curl -sf "http://127.0.0.1:$PORT/metrics" >"$OUT/spec_metrics_after.txt"
stop_server
echo "wall: off(logprobs)=$(python3 -c "print(round($T1 - $T0, 2))")s spec=$(python3 -c "print(round($T3 - $T2, 2))")s (sequential, prefill included)"

# 3. Equality / first divergence + gap.
echo "-- equality (gap tolerance $GAP_TOL)"
py compare "$OUT/off.json" "$OUT/spec.json" "$GAP_TOL" || FAIL=1

# 4. Metrics over the spec run.
echo "-- metrics (spec run deltas)"
py metrics "$OUT/spec_metrics_before.txt" "$OUT/spec_metrics_after.txt" "$SPEC" || FAIL=1
echo "-- metrics (off run deltas, reference)"
py metrics "$OUT/off_metrics_before.txt" "$OUT/off_metrics_after.txt" off | grep -E "^(graph_replays|verify_steps|graphs_captured)=" || true

# 5. Throughput A/B.
if [[ $AB -eq 1 ]]; then
  echo "-- ab_bench: A = --spec $SPEC, B = --spec off  $(load)"
  AB_ARGS=(--arm-a "$BASE_CMD --port {port} --spec $SPEC $DRAFT_ARGS"
           --arm-b "$BASE_CMD --port {port} --spec off"
           --noise-arm --rounds "$AB_ROUNDS" --requests "$AB_REQUESTS" --max-tokens "$MAXTOK"
           --port "$((PORT + 1))" --ram-tol-mib "$AB_RAM_TOL_MIB" --health-timeout "$HEALTH_TIMEOUT"
           --json-out "$OUT/ab.json"
           --metrics crabinfer_cuda_graph_replays_total,crabinfer_spec_verify_steps_total)
  if [[ -n "$AB_SET" ]]; then
    AB_PROMPTS="$OUT/ab_prompts_$AB_SET.jsonl"
    py write-prompts "$AB_SET" "$AB_PROMPTS"
  fi
  [[ -n "$AB_PROMPTS" ]] && AB_ARGS+=(--prompts-file "$AB_PROMPTS")
  if python3 "$REPO_DIR/scripts/ab_bench.py" "${AB_ARGS[@]}" >"$OUT/ab.log" 2>&1; then
    AB_RC=0
  else
    AB_RC=$?
  fi
  grep -E "^arm |^metrics arm|A vs B|LEAK|FAIL|abort" "$OUT/ab.log" || tail -5 "$OUT/ab.log"
  echo "ab_bench exit=$AB_RC (note: delta = (B - A) / A, so 'B faster' = spec slower)"
  (( AB_RC == 0 )) || FAIL=1
fi

echo "artifacts: $OUT"
if [[ $FAIL -eq 0 ]]; then echo "RESULT: PASS"; else echo "RESULT: FAIL"; fi
exit $FAIL
