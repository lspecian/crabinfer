#!/usr/bin/env bash
# Real-server `--kv int8` smoke on Metal (Phase 22, MKV-01 / MKV-02 opt-in half).
#
# LOCAL ONLY: needs a real Apple GPU and a local SmolLM2-360M Q8_0 GGUF. Not run in CI.
#
# Checks (each prints `check=<name> result=PASS|FAIL|INFO <numbers>`):
#   1. int8_f32          --kv int8 --dtype f32: "KV cache: mode int8" with >= 1.85x vs fp16,
#                        /metrics crabinfer_kv_cache_dtype{dtype="int8"} 1, greedy Paris,
#                        a ~700-token prompt chunked at --max-num-batched-tokens 256, and
#                        4 concurrent requests.
#   2. int8_f16_default  --kv int8, no --dtype: F16 auto log line and Paris.
#   3. blocks_ratio      --kv-cache-memory-bytes 268435456 --dtype f32, fp16 vs int8:
#                        blocks_per_worker ratio >= 1.85, gpu_allocated <= working_set.
#   4. default_is_float  no --kv, then --kv auto: KV mode is float, the gauge is not int8.
#   5. k8v4_refused      --kv k8v4 exits non-zero within 60 s naming Metal and "--kv int8".
#   6. int8_vs_fp16_answer  4 greedy prompts under fp16 and int8 KV (INFO only: int8 is lossy;
#                        the quality gate is 22-04).
# Exits non-zero if any of checks 1-5 FAILs.
#
# Usage: scripts/metal-kv-int8-smoke.sh [--bin PATH] [--model PATH] [--port N] [--skip-build]
# Env: LOG_DIR (default mktemp -d).
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="target/release/crabinfer-server"
MODEL="/Users/lspecian/Library/Application Support/CrabInfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf"
PORT=18170
SKIP_BUILD=0
BIN_SET=0
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN="$2"; BIN_SET=1; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
LOG_DIR="${LOG_DIR:-$(mktemp -d)}"
BASE="http://127.0.0.1:${PORT}"
READY_TIMEOUT=180
mkdir -p "$LOG_DIR"
echo "metal-kv-int8-smoke: bin=$BIN model=$MODEL port=$PORT logs=$LOG_DIR"

command -v jq >/dev/null || { echo "jq is required"; exit 1; }
[ -f "$MODEL" ] || [ -d "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }
if [ "$BIN_SET" = "0" ] && [ "$SKIP_BUILD" = "0" ]; then
  cargo build --release -p crabinfer-server --locked
fi
[ -x "$BIN" ] || { echo "binary not found: $BIN"; exit 1; }

# --- process management: one server at a time, always killed ---------------------------
SERVER_PID=""
kill_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  local t=0
  while kill -0 "$SERVER_PID" 2>/dev/null && [ "$t" -lt 40 ]; do sleep 0.25; t=$((t + 1)); done
  kill -9 "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
cleanup() {
  kill_server
  if pgrep -f "[c]rabinfer-server --serving.*--port $PORT" >/dev/null; then
    echo "WARNING: a crabinfer-server on port $PORT is still running"
  fi
}
trap cleanup EXIT INT TERM

port_busy() { curl -s -o /dev/null --max-time 2 "$BASE/"; }

FAILS=0
report() { # report <name> <PASS|FAIL|INFO> <details...>
  local name="$1" res="$2"; shift 2
  echo "check=$name result=$res $*"
  [ "$res" = "FAIL" ] && FAILS=$((FAILS + 1))
  return 0
}

launch() { # launch <name> <args...>
  local name="$1"; shift
  if port_busy; then echo "port $PORT is in use by another process (use --port)"; exit 1; fi
  RUST_LOG=info "$BIN" --serving --model "$MODEL" --port "$PORT" "$@" >"$LOG_DIR/$name.log" 2>&1 &
  SERVER_PID=$!
}

start_server() { # start_server <name> <args...>; returns 1 if it never got ready
  local name="$1"
  launch "$@"
  local t=0
  while [ "$t" -lt "$READY_TIMEOUT" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -20 "$LOG_DIR/$name.log"
      wait "$SERVER_PID" 2>/dev/null || true
      SERVER_PID=""
      return 1
    fi
    if curl -sf -o /dev/null --max-time 2 "$BASE/ready"; then
      echo "[$name] ready after ${t}s (pid $SERVER_PID)"
      MODEL_ID=$(curl -sf "$BASE/v1/models" | jq -r '.data[0].id')
      return 0
    fi
    sleep 1; t=$((t + 1))
  done
  kill_server
  return 1
}

clean_log() { sed 's/\x1b\[[0-9;]*m//g' "$LOG_DIR/$1.log"; }
kv_cache_line() { clean_log "$1" | grep -m1 "KV cache: mode" | sed 's/^.*KV cache:/KV cache:/' || true; }
kv_budget_line() { clean_log "$1" | grep -m1 "KV budget:" | sed 's/^.*KV budget:/KV budget:/' || true; }
ratio_of() { sed -n 's/.*(\([0-9.]*\)x vs fp16).*/\1/p' <<<"$1"; }
field_of() { sed -n "s/.*[ ]$1=\\([^ ]*\\).*/\\1/p" <<<"$2"; }
ge() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'; }

MODEL_ID=""
completion_json() { # completion_json <prompt> <max_tokens> <outfile> -> HTTP code
  local body
  body=$(jq -nc --arg m "$MODEL_ID" --arg p "$1" --argjson n "$2" \
    '{model:$m,prompt:$p,temperature:0,max_tokens:$n}')
  curl -s --max-time 600 -o "$3" -w '%{http_code}' "$BASE/v1/completions" \
    -H 'content-type: application/json' -d "$body"
}
completion() { # completion <prompt> [max_tokens] -> text
  local f="$LOG_DIR/req.$$.json" code
  code=$(completion_json "$1" "${2:-16}" "$f" || true)
  [ "$code" = "200" ] && jq -r '.choices[0].text' "$f" || echo "<HTTP $code>"
}
metrics() { curl -sf "$BASE/metrics"; }
metric() { metrics | awk -v n="$1" '$1 == n { printf "%.0f\n", $2; exit }'; }
gauge_dtype() { metrics | sed -n 's/^crabinfer_kv_cache_dtype{dtype="\([^"]*\)"} 1.*/\1/p' | head -1; }

PARIS_P="The capital of France is"
ANSWER_PROMPTS=("The capital of France is" "1, 2, 3, 4," "The largest planet in the solar system is" "Water boils at a temperature of")

has_paris() { grep -q "Paris" <<<"$1"; }
js() { printf '%s' "$1" | jq -Rs .; }

# --- 1. int8_f32 --------------------------------------------------------------------------
if start_server int8_f32 --kv int8 --dtype f32 --max-num-batched-tokens 256; then
  line=$(kv_cache_line int8_f32); ratio=$(ratio_of "$line"); g=$(gauge_dtype)
  bpb=$(metric crabinfer_kv_bytes_per_block)
  paris=$(completion "$PARIS_P" 16)
  # ~700-token prompt: chunked prefill at 256 tokens/step runs the int8 gather path.
  long="Read the notes, then answer. "
  for i in $(seq 1 46); do long+="Note $i: the quick brown fox jumps over the lazy dog. "; done
  long+="Question: which animal jumps over the dog? Answer:"
  lcode=$(completion_json "$long" 16 "$LOG_DIR/long.json" || true)
  ltok=$(jq -r '.usage.prompt_tokens // 0' "$LOG_DIR/long.json" 2>/dev/null || echo 0)
  ltext=$(jq -r '.choices[0].text // ""' "$LOG_DIR/long.json" 2>/dev/null || echo "")
  # 4 concurrent requests.
  cpids=(); for i in 0 1 2 3; do
    completion_json "${ANSWER_PROMPTS[$i]}" 16 "$LOG_DIR/conc.$i.json" >"$LOG_DIR/conc.$i.code" &
    cpids+=($!)
  done
  for p in "${cpids[@]}"; do wait "$p" || true; done
  conc_ok=0; for i in 0 1 2 3; do
    [ "$(cat "$LOG_DIR/conc.$i.code")" = "200" ] && [ -n "$(jq -r '.choices[0].finish_reason // empty' "$LOG_DIR/conc.$i.json")" ] && conc_ok=$((conc_ok + 1))
  done
  res=PASS
  grep -q "KV cache: mode int8" <<<"$line" || res=FAIL
  { [ -n "$ratio" ] && ge "$ratio" 1.85; } || res=FAIL
  [ "$g" = "int8" ] || res=FAIL
  has_paris "$paris" || res=FAIL
  { [ "$lcode" = "200" ] && [ "$ltok" -ge 600 ] && [ "$ltok" -gt 256 ] && [ -n "${ltext// /}" ]; } || res=FAIL
  [ "$conc_ok" = "4" ] || res=FAIL
  echo "[int8_f32] $line"
  echo "[int8_f32] $(kv_budget_line int8_f32)"
  echo "[int8_f32] paris=$(js "$paris") long_prompt_tokens=$ltok long_text=$(js "$ltext")"
  report int8_f32 "$res" "ratio=${ratio}x gauge=$g bytes_per_block=$bpb paris=$(has_paris "$paris" && echo yes || echo no) long_http=$lcode long_prompt_tokens=$ltok concurrent_ok=$conc_ok/4"
  kill_server
else
  report int8_f32 FAIL "server did not start"
fi

# --- 2. int8_f16_default -----------------------------------------------------------------
if start_server int8_f16 --kv int8; then
  f16=$(clean_log int8_f16 | grep -c "Auto-selecting serving dtype: F16" || true)
  line=$(kv_cache_line int8_f16); ratio=$(ratio_of "$line")
  paris=$(completion "$PARIS_P" 16)
  res=PASS
  [ "$f16" -ge 1 ] || res=FAIL
  grep -q "KV cache: mode int8" <<<"$line" || res=FAIL
  has_paris "$paris" || res=FAIL
  echo "[int8_f16] $line"
  echo "[int8_f16] paris=$(js "$paris")"
  report int8_f16_default "$res" "f16_auto_log=$f16 ratio=${ratio}x paris=$(has_paris "$paris" && echo yes || echo no)"
  kill_server
else
  report int8_f16_default FAIL "server did not start"
fi

# --- 3. blocks_ratio + 6. answers ----------------------------------------------------------
PIN=268435456
declare -a ANS_FP16 ANS_INT8
blocks=()
alloc_ok=1
for mode in fp16 int8; do
  if start_server "pin_$mode" --kv "$mode" --dtype f32 --kv-cache-memory-bytes "$PIN"; then
    bl=$(kv_budget_line "pin_$mode"); b=$(field_of blocks_per_worker "$bl")
    mb=$(metric crabinfer_kv_cache_blocks_total); ws=$(metric crabinfer_gpu_working_set_bytes)
    ga=$(metric crabinfer_gpu_allocated_bytes); bpb=$(metric crabinfer_kv_bytes_per_block)
    echo "[pin_$mode] $bl"
    echo "[pin_$mode] $(kv_cache_line "pin_$mode")"
    echo "[pin_$mode] metrics: kv_cache_blocks_total=$mb kv_bytes_per_block=$bpb gpu_allocated=$ga gpu_working_set=$ws gauge=$(gauge_dtype)"
    { [ -n "$ga" ] && [ -n "$ws" ] && [ "$ga" -le "$ws" ]; } || alloc_ok=0
    blocks+=("${b:-0}")
    for i in 0 1 2 3; do
      a=$(completion "${ANSWER_PROMPTS[$i]}" 16)
      if [ "$mode" = fp16 ]; then ANS_FP16[$i]="$a"; else ANS_INT8[$i]="$a"; fi
    done
    kill_server
  else
    blocks+=(0); alloc_ok=0
  fi
done
fb=${blocks[0]}; ib=${blocks[1]}
bratio=$(awk -v a="$ib" -v b="$fb" 'BEGIN { if (b > 0) printf "%.3f", a / b; else print 0 }')
res=PASS
{ [ "$fb" -gt 0 ] && ge "$bratio" 1.85; } || res=FAIL
[ "$alloc_ok" = 1 ] || res=FAIL
report blocks_ratio "$res" "pin_bytes=$PIN fp16_blocks=$fb int8_blocks=$ib ratio=${bratio}x gpu_allocated_le_working_set=$alloc_ok"

# --- 4. default_is_float -------------------------------------------------------------------
res=PASS; details=""
for variant in default auto; do
  if [ "$variant" = default ]; then args=(); else args=(--kv auto); fi
  if start_server "float_$variant" "${args[@]+"${args[@]}"}"; then
    line=$(kv_cache_line "float_$variant"); bl=$(kv_budget_line "float_$variant")
    km=$(field_of kv_mode "$bl"); g=$(gauge_dtype)
    echo "[float_$variant] $line"
    echo "[float_$variant] $bl"
    grep -q "KV cache: mode none" <<<"$line" || res=FAIL
    { [ "$km" != "int8" ] && [ -n "$km" ]; } || res=FAIL
    { [ -n "$g" ] && [ "$g" != "int8" ]; } || res=FAIL
    details+="$variant: core_mode=$(sed -n 's/KV cache: mode \([^,]*\),.*/\1/p' <<<"$line") budget_kv_mode=$km gauge=$g; "
    kill_server
  else
    res=FAIL; details+="$variant: did not start; "
  fi
done
report default_is_float "$res" "$details"

# --- 5. k8v4_refused -------------------------------------------------------------------------
launch k8v4 --kv k8v4 --dtype f32
t=0; rc=0; became_ready=0
while kill -0 "$SERVER_PID" 2>/dev/null && [ "$t" -lt 120 ]; do
  if curl -sf -o /dev/null --max-time 1 "$BASE/ready"; then became_ready=1; break; fi
  sleep 0.5; t=$((t + 1))
done
if kill -0 "$SERVER_PID" 2>/dev/null; then
  kill_server; rc=0
else
  set +e; wait "$SERVER_PID"; rc=$?; set -e; SERVER_PID=""
fi
msg=$(clean_log k8v4 | grep -m1 -i "error" | sed 's/^.*Server error: //' || true)
res=PASS
[ "$became_ready" = 0 ] || res=FAIL
[ "$rc" -ne 0 ] || res=FAIL
clean_log k8v4 | grep -q "Metal" || res=FAIL
clean_log k8v4 | grep -q -- "--kv int8" || res=FAIL
echo "[k8v4] $msg"
report k8v4_refused "$res" "exit=$rc seconds=$((t / 2)) message=$(js "$msg")"

# --- 6. int8_vs_fp16_answer (informational) ----------------------------------------------------
same=0
for i in 0 1 2 3; do
  f="${ANS_FP16[$i]:-}"; q="${ANS_INT8[$i]:-}"
  [ "$f" = "$q" ] && same=$((same + 1))
  echo "[answers] prompt=$(js "${ANSWER_PROMPTS[$i]}") fp16=$(js "$f") int8=$(js "$q")"
done
report int8_vs_fp16_answer INFO "identical=$same/4"

kill_server
if pgrep -f "[c]rabinfer-server --serving.*--port $PORT" >/dev/null; then
  echo "a crabinfer-server on port $PORT survived"; exit 1
fi
echo "summary: fails=$FAILS logs=$LOG_DIR"
[ "$FAILS" -eq 0 ]
