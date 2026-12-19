#!/usr/bin/env bash
# Verify admission-time prefix cache reuse on a real GPU (PNORM-01 / plan 11-05).
#
# 1. Start the server with prefix caching on; send the same ~1500-token prompt
#    twice (greedy, max_tokens 32). PASS iff crabinfer_prefix_cache_hit_tokens_total
#    rises by >= 1024 after request 2 and both completions are identical.
# 2. Restart with --disable-prefix-cache; the completion must equal the cached
#    runs (KV is genuinely reused, not recomputed differently).
# Request wall time for 1 vs 2 is printed for information only.
#
# Usage: verify_prefix_reuse.sh --bin PATH --model PATH [--port 18081] [--fraction 0.5]
#        [--max-num-batched-tokens N]   (small N exercises chunked prefill of the suffix)
set -euo pipefail

BIN=""; MODEL=""; PORT="18081"; FRACTION="0.5"; EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --fraction) FRACTION="$2"; shift 2;;
    --max-num-batched-tokens) EXTRA+=(--max-num-batched-tokens "$2"); shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[[ -x "$BIN" && -e "$MODEL" ]] || { echo "need --bin and --model" >&2; exit 2; }

WORK=$(mktemp -d)
SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

# Deterministic filler prompt, roughly 1500 tokens for a BPE tokenizer.
python3 - "$WORK/req.json" <<'EOF'
import json, sys
colors = ["red", "green", "blue", "amber", "violet", "silver", "orange", "teal"]
lines = [f"Record {i}: the box with label {i * 7 % 101} is {colors[i % len(colors)]}." for i in range(110)]
prompt = "Here is an inventory list.\n" + "\n".join(lines) + "\nWhich color is the box in record 42? Answer briefly."
json.dump({"model": "x", "messages": [{"role": "user", "content": prompt}],
           "max_tokens": 32, "temperature": 0}, open(sys.argv[1], "w"))
EOF

start_server() {
  local log="$1"; shift
  "$BIN" --model "$MODEL" --serving --gpu-memory-utilization "$FRACTION" --port "$PORT" ${EXTRA[@]+"${EXTRA[@]}"} "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then return 0; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  echo "server failed to start"; tail -30 "$log"; exit 1
}
stop_server() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""; }

metric() {
  curl -sf "http://127.0.0.1:$PORT/metrics" | awk -v n="$1" '$1 == n { print $2 }'
}

# Prints "<seconds> <prompt_tokens>" and writes the completion text to $1.
complete() {
  local out="$1" t0 t1
  t0=$(date +%s.%N)
  curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' \
    -d @"$WORK/req.json" >"$out.json"
  t1=$(date +%s.%N)
  python3 -c 'import json,sys; v=json.load(open(sys.argv[1])); open(sys.argv[2],"w").write(v["choices"][0]["message"]["content"]); print(v.get("usage",{}).get("prompt_tokens","?"))' "$out.json" "$out" >"$out.ptok"
  echo "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}') $(cat "$out.ptok")"
}

FAIL=0

echo "== prefix cache ON"
start_server "$WORK/on.log"
h0=$(metric crabinfer_prefix_cache_hit_tokens_total)
r1=$(complete "$WORK/c1")
h1=$(metric crabinfer_prefix_cache_hit_tokens_total)
r2=$(complete "$WORK/c2")
h2=$(metric crabinfer_prefix_cache_hit_tokens_total)
hits=$(metric crabinfer_prefix_cache_hits_total); misses=$(metric crabinfer_prefix_cache_misses_total)
stop_server

echo "prompt_tokens=${r1#* }"
echo "hit_tokens_total: before=$h0 after_req1=$h1 after_req2=$h2 (hits=$hits misses=$misses)"
echo "wall time (info): req1=${r1%% *}s req2=${r2%% *}s"
echo "completion 1: $(cat "$WORK/c1")"
echo "completion 2: $(cat "$WORK/c2")"
d=$(( ${h2%.*} - ${h1%.*} ))
if (( d >= 1024 )); then echo "hit tokens rose by $d: OK"; else echo "hit tokens rose by $d (< 1024): FAIL"; FAIL=1; fi
if cmp -s "$WORK/c1" "$WORK/c2"; then echo "cold == warm: OK"; else echo "cold != warm: FAIL"; FAIL=1; fi

echo "== prefix cache OFF (--disable-prefix-cache)"
start_server "$WORK/off.log" --disable-prefix-cache
r3=$(complete "$WORK/c3")
h3=$(metric crabinfer_prefix_cache_hit_tokens_total)
stop_server
echo "completion (no cache): $(cat "$WORK/c3")"
echo "hit_tokens_total (no cache): $h3; wall time (info): ${r3%% *}s"
if cmp -s "$WORK/c2" "$WORK/c3"; then echo "warm == no-cache: OK"; else echo "warm != no-cache: FAIL"; FAIL=1; fi

[[ $FAIL -eq 0 ]] && { echo PASS; exit 0; } || { echo FAIL; exit 1; }
