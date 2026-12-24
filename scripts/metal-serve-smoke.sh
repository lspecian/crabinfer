#!/usr/bin/env bash
# End-to-end Metal serving smoke for `crabinfer serve --serving` (Phase 20, MTL-01..04).
#
# LOCAL ONLY: needs a real Apple GPU and the owner's local model cache. Not run in CI.
#
# Small mode (default, SmolLM2-360M Q8_0 GGUF, llama arch):
#   - Metal run: greedy chat x3 (Paris, identical), greedy completion, 4 concurrent chats,
#     a >512-token chunked prompt, log checks (Metal backend, F16 default, KV budget from the
#     working set, kv_mode=fp16) and /metrics checks (working set > 0, KV and GPU allocation
#     within the working set).
#   - Memory pressure: a tight --gpu-memory-utilization just above the weights (smaller KV
#     pool, still answers, gpu_allocated <= working_set x U) and one below the weights
#     (refused with both sizes).
#   - CPU run: same greedy requests with --cpu, printed side by side with Metal.
#   - Negative controls: --expert-offload, --host-kv-cache-mib 512, --swap-space 4 and
#     --dtype bf16 must exit non-zero before the weight load; --host-kv-cache-mib 0 starts.
# LARGE=1 mode (e.g. Llama-3.1-70B Q4_K_M): default flags, chat + logs + /metrics, swap and
#   memory_pressure before/after, server RSS, then a --gpu-memory-utilization 0.3 refusal.
#
# Env: MODEL, PORT (default 18480), LARGE=0|1, LOG_DIR (default mktemp -d),
#      BIN (default target/release/crabinfer), SKIP_BUILD=1 to skip the release build.
# Ends with a key=value summary block.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-/Users/lspecian/Library/Application Support/CrabInfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf}"
PORT="${PORT:-18480}"
LARGE="${LARGE:-0}"
LOG_DIR="${LOG_DIR:-$(mktemp -d)}"
BIN="${BIN:-target/release/crabinfer}"
BASE="http://127.0.0.1:${PORT}"
GIB=1073741824
if [ "$LARGE" = "1" ]; then READY_TIMEOUT=900; else READY_TIMEOUT=120; fi

mkdir -p "$LOG_DIR"
echo "metal-serve-smoke: model=$MODEL port=$PORT large=$LARGE logs=$LOG_DIR"

command -v jq >/dev/null || { echo "FAIL: jq is required"; exit 1; }
[ -f "$MODEL" ] || [ -d "$MODEL" ] || { echo "FAIL: model not found: $MODEL"; exit 1; }

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  cargo build --release --locked -p crabinfer-cli
fi
[ -x "$BIN" ] || { echo "FAIL: binary not found: $BIN"; exit 1; }

# --- process management: kill only the PIDs this script started -------------------------
PIDS=()
SERVER_PID=""
cleanup() {
  for p in "${PIDS[@]:-}"; do
    [ -n "$p" ] && kill "$p" 2>/dev/null || true
  done
  for p in "${PIDS[@]:-}"; do
    [ -n "$p" ] && wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

fail() { echo "FAIL: $*"; exit 1; }

port_busy() { curl -s -o /dev/null --max-time 2 "$BASE/" ; }

launch() { # launch <name> <extra args...>: start in background, sets SERVER_PID
  local name="$1"; shift
  port_busy && fail "port $PORT is already in use by another process (set PORT=...)"
  RUST_LOG=info "$BIN" serve --serving --model "$MODEL" --port "$PORT" "$@" \
    >"$LOG_DIR/$name.log" 2>&1 &
  SERVER_PID=$!
  PIDS+=("$SERVER_PID")
}

start_server() { # start_server <name> <extra args...>: wait for /ready or fail
  local name="$1"
  launch "$@"
  local t=0
  while [ "$t" -lt "$READY_TIMEOUT" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -20 "$LOG_DIR/$name.log"
      fail "$name: server exited before ready"
    fi
    if curl -sf -o /dev/null --max-time 2 "$BASE/ready"; then
      echo "[$name] ready after ${t}s (pid $SERVER_PID)"
      return 0
    fi
    sleep 1; t=$((t + 1))
  done
  fail "$name: not ready after ${READY_TIMEOUT}s"
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  # Wait for the port to free up before the next start.
  local t=0
  while port_busy && [ "$t" -lt 20 ]; do sleep 0.5; t=$((t + 1)); done
}

expect_refusal() { # expect_refusal <name> <timeout_s> <fragment> <extra args...>
  local name="$1" timeout="$2" fragment="$3"; shift 3
  launch "$name" "$@"
  local t=0 rc
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    if [ "$t" -ge "$((timeout * 2))" ]; then
      stop_server
      fail "$name: still running after ${timeout}s (expected a refusal)"
    fi
    if curl -sf -o /dev/null --max-time 1 "$BASE/ready"; then
      stop_server
      fail "$name: server became ready (expected a refusal)"
    fi
    sleep 0.5; t=$((t + 1))
  done
  set +e; wait "$SERVER_PID"; rc=$?; set -e
  SERVER_PID=""
  [ "$rc" -ne 0 ] || fail "$name: exited 0 (expected non-zero)"
  local log="$LOG_DIR/$name.log"
  grep -q -- "$fragment" "$log" || { tail -5 "$log"; fail "$name: log lacks '$fragment'"; }
  if grep -q "Loading paged-attention model" "$log" && [ "$name" != "too-low" ] && [ "$name" != "large-refusal" ]; then
    fail "$name: refused only after the weight load started"
  fi
  local msg
  msg=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -m1 -- "$fragment" | sed 's/^.*Server error: //')
  echo "[$name] refused (exit $rc, $((t / 2))s): $msg"
  REFUSAL_MSGS+=("$name: $msg")
}
REFUSAL_MSGS=()

# --- requests ---------------------------------------------------------------------------
MODEL_ID=""
model_id() { curl -sf "$BASE/v1/models" | jq -r '.data[0].id'; }

chat() { # chat <content> [max_tokens] -> prints the assistant content
  local body
  body=$(jq -nc --arg m "$MODEL_ID" --arg c "$1" --argjson n "${2:-16}" \
    '{model:$m,messages:[{role:"user",content:$c}],temperature:0,max_tokens:$n}')
  curl -sf --max-time 600 "$BASE/v1/chat/completions" -H 'content-type: application/json' -d "$body" \
    | jq -r '.choices[0].message.content'
}

chat_raw() { # chat_raw <content> <max_tokens> <outfile>: writes the JSON, prints HTTP code
  local body
  body=$(jq -nc --arg m "$MODEL_ID" --arg c "$1" --argjson n "$2" \
    '{model:$m,messages:[{role:"user",content:$c}],temperature:0,max_tokens:$n}')
  curl -s --max-time 600 -o "$3" -w '%{http_code}' "$BASE/v1/chat/completions" \
    -H 'content-type: application/json' -d "$body"
}

completion() { # completion <prompt> [max_tokens]
  local body
  body=$(jq -nc --arg m "$MODEL_ID" --arg p "$1" --argjson n "${2:-8}" \
    '{model:$m,prompt:$p,temperature:0,max_tokens:$n}')
  curl -sf --max-time 600 "$BASE/v1/completions" -H 'content-type: application/json' -d "$body" \
    | jq -r '.choices[0].text'
}

metric() { # metric <name> -> value (first unlabelled sample)
  curl -sf "$BASE/metrics" | awk -v n="$1" '$1 == n { printf "%.0f\n", $2; exit }'
}
gib() { awk -v b="$1" 'BEGIN { printf "%.3f", b / 1073741824 }'; }

PARIS_Q="What is the capital of France? Answer with one word."
COUNT_P="1, 2, 3, 4,"

clean_log() { sed 's/\x1b\[[0-9;]*m//g' "$1"; }

check_logs() { # check_logs <name>
  local log="$LOG_DIR/$1.log"
  clean_log "$log" | grep -q "Kernel backend: Metal" || fail "$1: no 'Kernel backend: Metal' in log"
  clean_log "$log" | grep -q "Auto-selecting serving dtype: F16" || fail "$1: no 'Auto-selecting serving dtype: F16' in log"
  KV_LINE=$(clean_log "$log" | grep -m1 "KV budget:" | sed 's/^.*KV budget:/KV budget:/')
  [ -n "$KV_LINE" ] || fail "$1: no 'KV budget:' line"
  echo "$KV_LINE" | grep -q "source=metal-working-set" || fail "$1: KV budget not from the working set: $KV_LINE"
  echo "$KV_LINE" | grep -q "kv_mode=fp16" || fail "$1: KV budget kv_mode is not fp16: $KV_LINE"
  echo "[$1] $KV_LINE"
}

read_metrics() { # sets M_* globals and checks the allocation bounds
  M_WS=$(metric crabinfer_gpu_working_set_bytes)
  M_GPU=$(metric crabinfer_gpu_allocated_bytes)
  M_KV=$(metric crabinfer_kv_allocated_bytes)
  M_KVB=$(metric crabinfer_kv_budget_bytes)
  M_BLOCKS=$(metric crabinfer_kv_cache_blocks_total)
  M_PRE=$(metric crabinfer_preemptions_total)
  M_W=$(metric crabinfer_model_weights_vram_bytes)
  [ "${M_WS:-0}" -gt 0 ] || fail "crabinfer_gpu_working_set_bytes is not > 0"
  [ "$M_KV" -le "$M_WS" ] || fail "kv_allocated $M_KV > working_set $M_WS"
  [ "$M_GPU" -le "$M_WS" ] || fail "gpu_allocated $M_GPU > working_set $M_WS"
  echo "  working_set=$(gib "$M_WS") GiB gpu_allocated=$(gib "$M_GPU") GiB weights=$(gib "$M_W") GiB"
  echo "  kv_allocated=$(gib "$M_KV") GiB kv_budget=$(gib "$M_KVB") GiB kv_blocks_total=$M_BLOCKS preemptions=$M_PRE"
}

mem_snapshot() { # mem_snapshot <label>
  local swap mp
  swap=$(sysctl -n vm.swapusage)
  mp=$(memory_pressure | tail -1)
  echo "[$1] vm.swapusage: $swap"
  echo "[$1] memory_pressure: $mp"
}
swap_used_mib() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'; }

# =========================================================================================
if [ "$LARGE" = "1" ]; then
  mem_snapshot before
  SWAP_BEFORE=$(swap_used_mib)
  start_server large
  MODEL_ID=$(model_id)
  check_logs large
  A=$(chat "$PARIS_Q")
  echo "[large] chat: $A"
  echo "$A" | grep -qi paris || fail "large: chat answer lacks Paris: $A"
  read_metrics
  RSS_KIB=$(ps -o rss= -p "$SERVER_PID" | tr -d ' ')
  echo "[large] server rss=$(gib $((RSS_KIB * 1024))) GiB"
  mem_snapshot after
  SWAP_AFTER=$(swap_used_mib)
  SWAP_GROWTH=$(awk -v a="$SWAP_AFTER" -v b="$SWAP_BEFORE" 'BEGIN { printf "%.0f", a - b }')
  [ "$SWAP_GROWTH" -le 1024 ] || fail "large: swap grew by ${SWAP_GROWTH} MiB (> 1 GiB)"
  memory_pressure | tail -1 | grep -qi critical && fail "large: memory pressure critical"
  stop_server
  expect_refusal large-refusal 900 "Metal working-set budget" --gpu-memory-utilization 0.3

  cat <<EOF

=== metal-serve-smoke summary (LARGE) ===
model=$MODEL
backend=metal
dtype=F16
chat=$A
kv_budget_line=$KV_LINE
working_set_gib=$(gib "$M_WS")
gpu_allocated_gib=$(gib "$M_GPU")
weights_gib=$(gib "$M_W")
kv_allocated_gib=$(gib "$M_KV")
kv_blocks_total=$M_BLOCKS
server_rss_gib=$(gib $((RSS_KIB * 1024)))
swap_used_before_mib=$SWAP_BEFORE
swap_used_after_mib=$SWAP_AFTER
refusal_0.3=${REFUSAL_MSGS[0]}
result=PASS
EOF
  exit 0
fi

# ----------------------------------------------------------------------------- Metal run
SMALL_FLAGS=(--max-num-seqs 8 --max-model-len 4096 --max-num-batched-tokens 256)
start_server metal "${SMALL_FLAGS[@]}"
MODEL_ID=$(model_id)
echo "[metal] model id: $MODEL_ID"

# 1. greedy chat x3, identical
M_CHAT1=$(chat "$PARIS_Q"); M_CHAT2=$(chat "$PARIS_Q"); M_CHAT3=$(chat "$PARIS_Q")
echo "[metal] chat: $M_CHAT1"
echo "$M_CHAT1" | grep -qi paris || fail "metal chat lacks Paris: $M_CHAT1"
[ "$M_CHAT1" = "$M_CHAT2" ] && [ "$M_CHAT1" = "$M_CHAT3" ] \
  || fail "metal greedy chat not deterministic: '$M_CHAT1' / '$M_CHAT2' / '$M_CHAT3'"

# 2. greedy completion
M_COMP=$(completion "$COUNT_P")
echo "[metal] completion: $M_COMP"
echo "$M_COMP" | grep -q 5 || fail "metal completion lacks 5: $M_COMP"

# 3. four concurrent chats
CQ=("What is the capital of Italy?" "Name a primary color." "What is 2 plus 2?" "Say hello in Spanish.")
CPIDS=()
for i in 0 1 2 3; do
  ( code=$(chat_raw "${CQ[$i]}" 24 "$LOG_DIR/conc$i.json"); echo "$code" >"$LOG_DIR/conc$i.code" ) &
  CPIDS+=($!)
done
for p in "${CPIDS[@]}"; do wait "$p"; done
for i in 0 1 2 3; do
  code=$(cat "$LOG_DIR/conc$i.code")
  content=$(jq -r '.choices[0].message.content // ""' "$LOG_DIR/conc$i.json")
  [ "$code" = "200" ] || fail "concurrent request $i: HTTP $code"
  [ -n "$content" ] || fail "concurrent request $i: empty content"
  echo "[metal] concurrent $i: ${CQ[$i]} -> $(echo "$content" | tr '\n' ' ' | cut -c1-60)"
done

# 4. long prompt (> 256 batched tokens -> chunked; context > 512 -> V2 decode)
PARA="The history of cartography spans thousands of years, from clay tablets and painted walls to printed atlases and satellite imagery. Mapmakers have always balanced accuracy, scale and purpose, choosing what to show and what to leave out."
LONG=""
for _ in $(seq 1 16); do LONG="$LONG $PARA"; done
LONG="$LONG What is the capital of France?"
code=$(chat_raw "$LONG" 24 "$LOG_DIR/long.json")
[ "$code" = "200" ] || fail "long prompt: HTTP $code"
LONG_TOKENS=$(jq -r '.usage.prompt_tokens' "$LOG_DIR/long.json")
LONG_ANS=$(jq -r '.choices[0].message.content' "$LOG_DIR/long.json")
[ -n "$LONG_ANS" ] || fail "long prompt: empty answer"
[ "$LONG_TOKENS" -gt 512 ] || fail "long prompt only $LONG_TOKENS tokens (need > 512)"
echo "[metal] long prompt ($LONG_TOKENS tokens): $(echo "$LONG_ANS" | tr '\n' ' ' | cut -c1-80)"

# 5. logs, 6. metrics
check_logs metal
METAL_KV_LINE="$KV_LINE"
echo "[metal] /metrics after requests:"
read_metrics
W="$M_W"; WS="$M_WS"; METAL_BLOCKS="$M_BLOCKS"
METAL_GPU="$M_GPU"; METAL_KV="$M_KV"; METAL_PRE="$M_PRE"
[ "$W" -gt 0 ] || fail "crabinfer_model_weights_vram_bytes is 0 on Metal"
stop_server

# ------------------------------------------------------------------- memory pressure runs
# (a) tight budget: just above the weights, default seqs/len (the demand cap does not bind)
U_TIGHT=$(awk -v w="$W" -v ws="$WS" 'BEGIN { u = (w + 512 * 1048576) / ws; printf "%.4f", int(u * 10000 + 0.999999) / 10000 }')
start_server tight --gpu-memory-utilization "$U_TIGHT"
MODEL_ID=$(model_id)
TIGHT_KV_LINE=$(clean_log "$LOG_DIR/tight.log" | grep -m1 "KV budget:" | sed 's/^.*KV budget:/KV budget:/')
echo "[tight] U=$U_TIGHT $TIGHT_KV_LINE"
T_CHAT=$(chat "$PARIS_Q")
echo "[tight] chat: $T_CHAT"
echo "$T_CHAT" | grep -qi paris || fail "tight chat lacks Paris: $T_CHAT"
read_metrics
TIGHT_BLOCKS="$M_BLOCKS"; TIGHT_GPU="$M_GPU"; TIGHT_KV="$M_KV"
TIGHT_LIMIT=$(awk -v ws="$WS" -v u="$U_TIGHT" 'BEGIN { printf "%.0f", ws * u }')
echo "  limit working_set x U = $(gib "$TIGHT_LIMIT") GiB"
[ "$TIGHT_BLOCKS" -lt "$METAL_BLOCKS" ] || fail "tight: kv blocks $TIGHT_BLOCKS not < $METAL_BLOCKS"
[ "$TIGHT_GPU" -le "$TIGHT_LIMIT" ] \
  || fail "tight: gpu_allocated $(gib "$TIGHT_GPU") GiB > working_set x U $(gib "$TIGHT_LIMIT") GiB"
stop_server

# (b) too low: below the weights -> refused after the load, naming both sizes
U_LOW=$(awk -v w="$W" -v ws="$WS" 'BEGIN { printf "%.4f", w / ws / 2 }')
expect_refusal too-low 60 "Metal working-set budget" --gpu-memory-utilization "$U_LOW"

# ------------------------------------------------------------------------------- CPU run
start_server cpu --cpu "${SMALL_FLAGS[@]}"
MODEL_ID=$(model_id)
C_CHAT=$(chat "$PARIS_Q")
C_COMP=$(completion "$COUNT_P")
stop_server
echo
printf '%-12s | %-30s | %-30s\n' request metal cpu
printf '%-12s | %-30s | %-30s\n' chat "$(echo "$M_CHAT1" | tr '\n' ' ')" "$(echo "$C_CHAT" | tr '\n' ' ')"
printf '%-12s | %-30s | %-30s\n' completion "$(echo "$M_COMP" | tr '\n' ' ')" "$(echo "$C_COMP" | tr '\n' ' ')"
echo
echo "$C_CHAT" | grep -qi paris || fail "cpu chat lacks Paris: $C_CHAT"

# ------------------------------------------------------------------------ negative controls
expect_refusal neg-expert-offload 30 "not supported on Metal" --expert-offload
expect_refusal neg-host-kv 30 "host KV tier" --host-kv-cache-mib 512
expect_refusal neg-swap-space 30 "host KV tier" --swap-space 4
expect_refusal neg-dtype-bf16 30 "not supported on Metal" --dtype bf16
start_server pos-host-kv-0 --host-kv-cache-mib 0 "${SMALL_FLAGS[@]}"
stop_server
echo "[pos-host-kv-0] --host-kv-cache-mib 0 started fine"

cat <<EOF

=== metal-serve-smoke summary ===
model=$MODEL
backend=metal
dtype=F16
metal_chat=$(echo "$M_CHAT1" | tr '\n' ' ')
metal_chat_deterministic_x3=yes
metal_completion=$(echo "$M_COMP" | tr '\n' ' ')
cpu_chat=$(echo "$C_CHAT" | tr '\n' ' ')
cpu_completion=$(echo "$C_COMP" | tr '\n' ' ')
concurrent_4=ok
long_prompt_tokens=$LONG_TOKENS
long_prompt_answer=$(echo "$LONG_ANS" | tr '\n' ' ')
kv_budget_line=$METAL_KV_LINE
working_set_gib=$(gib "$WS")
weights_gib=$(gib "$W")
gpu_allocated_gib=$(gib "$METAL_GPU")
kv_allocated_gib=$(gib "$METAL_KV")
kv_blocks_total=$METAL_BLOCKS
preemptions_total=$METAL_PRE
tight_utilization=$U_TIGHT
tight_kv_budget_line=$TIGHT_KV_LINE
tight_kv_blocks_total=$TIGHT_BLOCKS
tight_kv_allocated_gib=$(gib "$TIGHT_KV")
tight_gpu_allocated_gib=$(gib "$TIGHT_GPU")
tight_limit_gib=$(gib "$TIGHT_LIMIT")
too_low_utilization=$U_LOW
EOF
for m in "${REFUSAL_MSGS[@]}"; do echo "refusal=$m"; done
echo "positive_control_host_kv_0=started"
echo "result=PASS"
