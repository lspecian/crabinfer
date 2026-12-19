#!/usr/bin/env bash
# Verify the multi-worker KV budget on a real GPU: VRAM growth must stay within
# fraction * total (+ slack) for workers=1 and workers=3, and the per-worker
# block count must shrink ~1/3 when going from 1 to 3 workers.
#
# Usage: verify_kv_budget.sh --bin PATH --model PATH [--fraction 0.5] [--port 18080]
set -euo pipefail

BIN=""; MODEL=""; FRACTION="0.5"; PORT="18080"
SLACK_MIB=300   # CUDA context + cuBLAS workspace + graph pools not in the budget
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --fraction) FRACTION="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[[ -x "$BIN" && -f "$MODEL" ]] || { echo "need --bin and --model" >&2; exit 2; }

vram() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ' '; }
LOG_DIR=$(mktemp -d)
SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$LOG_DIR"; }
trap cleanup EXIT

declare -A BLOCKS DELTA
TOTAL=0; FAIL=0
for W in 1 3; do
  base_line=$(vram); BASE=${base_line%%,*}; TOTAL=${base_line##*,}
  LOG="$LOG_DIR/w$W.log"
  "$BIN" --model "$MODEL" --serving --workers "$W" --gpu-memory-utilization "$FRACTION" --port "$PORT" >"$LOG" 2>&1 &
  SERVER_PID=$!
  ok=0
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  [[ $ok -eq 1 ]] || { echo "server (workers=$W) failed to start"; tail -20 "$LOG"; exit 1; }
  curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"x","messages":[{"role":"user","content":"Say hi"}],"max_tokens":8,"temperature":0}' >/dev/null
  line=$(vram); USED=${line%%,*}
  DELTA[$W]=$((USED - BASE))
  kvline=$(grep -a "KV budget:" "$LOG" | head -1 || true)
  [[ -n "$kvline" ]] || { echo "no 'KV budget:' log line for workers=$W"; FAIL=1; }
  BLOCKS[$W]=$(echo "$kvline" | sed -n 's/.*blocks_per_worker=\([0-9]*\).*/\1/p')
  kill "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null || true; SERVER_PID=""
  for _ in $(seq 1 30); do
    cur=$(vram); cur=${cur%%,*}
    (( cur <= BASE + 20 )) && break
    sleep 1
  done
done

LIMIT=$(awk -v t="$TOTAL" -v f="$FRACTION" -v s="$SLACK_MIB" 'BEGIN{printf "%d", t*f+s}')
printf "\n%-8s %-18s %-18s %-8s\n" workers vram_delta_MiB blocks_per_worker verdict
for W in 1 3; do
  v=PASS
  (( ${DELTA[$W]} <= LIMIT )) || { v=FAIL; FAIL=1; }
  printf "%-8s %-18s %-18s %-8s\n" "$W" "${DELTA[$W]}" "${BLOCKS[$W]:-?}" "$v"
done
echo "limit = fraction($FRACTION) * total(${TOTAL}MiB) + slack(${SLACK_MIB}MiB) = ${LIMIT}MiB"

# The KV budget is split once, and the activation reserve scales with workers
# (each worker runs its own forward), so total KV at W=3 must not exceed W=1,
# and per-worker blocks at W=3 must be <= 1/3 of W=1 (never the full count).
b1=${BLOCKS[1]:-0}; b3=${BLOCKS[3]:-0}
if (( b1 > 0 && b3 > 0 )); then
  if (( 3 * b3 <= b1 )) && (( b3 >= 16 )); then
    echo "KV split: OK (3 x $b3 = $((3*b3)) <= $b1 at W=1)"
  else
    echo "KV split: FAIL (3 x $b3 vs $b1 at W=1)"; FAIL=1
  fi
else
  echo "missing block counts"; FAIL=1
fi
[[ $FAIL -eq 0 ]] && { echo PASS; exit 0; } || { echo FAIL; exit 1; }
