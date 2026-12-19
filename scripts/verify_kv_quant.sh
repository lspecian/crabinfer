#!/usr/bin/env bash
# End-to-end KV / long-context checks on a real GPU (Phase 13).
#
# Checks (select with --check NAME; later plans add more):
#   chunked  An ~8K-token prompt gives the same greedy output with
#            --max-num-batched-tokens 512 (16 prefill chunks, each attending to
#            the cached context) and 8192 (single-shot prefill). PASS iff both
#            arms return 200 and the texts are byte-identical, or at least the
#            first 32 of 64 tokens are identical (divergence index and top-1/top-2
#            logprob margins of both arms are printed).
#
# The caller holds the GPU lock: flock /tmp/crabinfer-gpu.lock scripts/verify_kv_quant.sh ...
#
# Usage: verify_kv_quant.sh --check chunked [--model GGUF] [--server-bin PATH]
#        [--port 18093] [--tokens 64]
#   Without --server-bin, crabinfer-server is built (release, --no-default-features
#   --features cuda) and target/release/crabinfer-server is used.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHECK=""
MODEL="$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf"
BIN=""
PORT="18093"
TOKENS="64"
MIN_PREFIX="32"   # frozen as chunked_identical_prefix.fp16 in 13-05
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --server-bin) BIN="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --tokens) TOKENS="$2"; shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[[ -n "$CHECK" ]] || { echo "need --check NAME (chunked)" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 2; }

if [[ -z "$BIN" ]]; then
  ( cd "$ROOT" && cargo build --release -p crabinfer-server --no-default-features --features cuda )
  BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/crabinfer-server"
fi
[[ -x "$BIN" ]] || { echo "server binary not executable: $BIN" >&2; exit 2; }

WORK=$(mktemp -d)
SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

start_server() {
  local log="$1"; shift
  "$BIN" --model "$MODEL" --serving --port "$PORT" "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then return 0; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  echo "server failed to start ($*)"; tail -30 "$log"; exit 1
}

stop_server() {
  local pid="$SERVER_PID"
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  SERVER_PID=""
  if kill -0 "$pid" 2>/dev/null; then echo "server $pid did not exit"; exit 1; fi
}

# write_request REPS MAX_TOKENS OUT: deterministic prompt of REPS numbered
# copies of the README head (repo text), greedy, logprobs with top-2.
write_request() {
  python3 - "$ROOT/README.md" "$1" "$2" "$3" <<'EOF'
import json, sys
readme, reps, max_tokens, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
para = "".join(open(readme, encoding="utf-8").read().splitlines(True)[:40])
body = "".join(f"Section {i}.\n{para}\n" for i in range(reps))
prompt = body + "\nSummarize the sections above in one sentence."
json.dump({"model": "x", "messages": [{"role": "user", "content": prompt}],
           "max_tokens": max_tokens, "temperature": 0, "logprobs": True, "top_logprobs": 2},
          open(out, "w"))
EOF
}

# post REQ OUT: prints the HTTP status, response body in OUT.
post() {
  curl -s -o "$2" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' -d @"$1"
}

prompt_tokens() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens"])' "$1"; }

check_chunked() {
  # Prefix caching off: the sizing probes share the prompt, and a prefix hit
  # would turn arm B into "cached prefix + short suffix" instead of a
  # single-shot prefill.
  local common=(--dtype f32 --max-model-len 8192 --enforce-eager --disable-prefix-cache)
  local lo=7600 hi=8100

  echo "== arm B (--max-num-batched-tokens 8192): sizing the prompt to [$lo, $hi] tokens"
  start_server "$WORK/b.log" "${common[@]}" --max-num-batched-tokens 8192
  local reps=12 n=0 code
  for _ in $(seq 1 8); do
    write_request "$reps" 1 "$WORK/probe.json"
    code=$(post "$WORK/probe.json" "$WORK/probe.out")
    [[ "$code" == 200 ]] || { echo "probe HTTP $code: $(head -c 300 "$WORK/probe.out")"; exit 1; }
    n=$(prompt_tokens "$WORK/probe.out")
    echo "  reps=$reps prompt_tokens=$n"
    (( n >= lo && n <= hi )) && break
    reps=$(python3 -c "import sys; r,n=int(sys.argv[1]),int(sys.argv[2]); print(max(1, int(r * 7850 / n)))" "$reps" "$n")
  done
  (( n >= lo && n <= hi )) || { echo "could not size prompt into [$lo, $hi] (last $n)"; exit 1; }
  write_request "$reps" "$TOKENS" "$WORK/req.json"
  local code_b; code_b=$(post "$WORK/req.json" "$WORK/b.out")
  stop_server

  echo "== arm A (--max-num-batched-tokens 512)"
  start_server "$WORK/a.log" "${common[@]}" --max-num-batched-tokens 512
  local code_a; code_a=$(post "$WORK/req.json" "$WORK/a.out")
  stop_server

  python3 - "$WORK/a.out" "$code_a" "$WORK/b.out" "$code_b" "$TOKENS" "$MIN_PREFIX" <<'EOF'
import hashlib, json, sys
a_path, a_code, b_path, b_code, tokens, min_prefix = sys.argv[1:7]
tokens, min_prefix = int(tokens), int(min_prefix)
arms = []
for name, bt, path, code in (("A", 512, a_path, a_code), ("B", 8192, b_path, b_code)):
    if code != "200":
        print(f"arm {name}: HTTP {code}: {open(path).read()[:300]}")
        print("VERDICT: FAIL (non-200)")
        sys.exit(1)
    r = json.load(open(path))
    ch = r["choices"][0]
    text = ch["message"].get("content") or ""
    lp = (ch.get("logprobs") or {}).get("content") or []
    arms.append(dict(name=name, bt=bt, text=text, lp=lp, usage=r.get("usage", {})))
a, b = arms
ta, tb = [x["token"] for x in a["lp"]], [x["token"] for x in b["lp"]]
prefix = 0
while prefix < min(len(ta), len(tb)) and ta[prefix] == tb[prefix]:
    prefix += 1
identical = a["text"] == b["text"]
print(f"\n{'arm':<4} {'batched_tokens':<15} {'prompt_tokens':<14} {'completion_tokens':<18} {'sha256(text)':<18} identical_prefix")
for x in arms:
    u = x["usage"]
    print(f"{x['name']:<4} {x['bt']:<15} {u.get('prompt_tokens','?'):<14} {u.get('completion_tokens','?'):<18} "
          f"{hashlib.sha256(x['text'].encode()).hexdigest()[:16]:<18} {prefix}/{len(x['lp'])} (max_tokens {tokens})")
print(f"\ntext (A): {a['text'][:200]!r}")
if not identical:
    print(f"text (B): {b['text'][:200]!r}")
    for x in arms:
        if prefix < len(x["lp"]):
            e = x["lp"][prefix]
            top = e.get("top_logprobs") or []
            margin = (top[0]["logprob"] - top[1]["logprob"]) if len(top) >= 2 else float("nan")
            print(f"arm {x['name']} @ token {prefix}: chose {e['token']!r} lp={e['logprob']:.4f} "
                  f"top={[(t['token'], round(t['logprob'], 4)) for t in top]} top1-top2 margin={margin:.4f}")
if identical:
    print("VERDICT: PASS (identical)")
    sys.exit(0)
if prefix >= min_prefix:
    print(f"VERDICT: PASS (prefix {prefix}/{tokens})")
    sys.exit(0)
print(f"VERDICT: FAIL (prefix {prefix}/{tokens} < {min_prefix})")
sys.exit(1)
EOF
}

case "$CHECK" in
  chunked) check_chunked;;
  *) echo "unknown check: $CHECK" >&2; exit 2;;
esac
