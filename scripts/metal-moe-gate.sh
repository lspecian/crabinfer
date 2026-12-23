#!/usr/bin/env bash
# Metal MoE gate bench for `crabinfer serve --serving` on Qwen3-30B-A3B GGUF (Phase 21, MMOE-01/03).
#
# LOCAL ONLY: needs a real Apple GPU, a quiet machine and the owner's local model cache.
# Never referenced from CI.
#
# MODE=bench (default; 21-05 adds prepare and gate):
#   1. quiet_check: pgrep for other GPU/CPU-heavy jobs (cargo test/build, metal-local.sh, other
#      crabinfer servers or test binaries, llama.cpp, mlx_lm, kv_quality, xcodebuild). Polls every
#      30 s up to QUIET_WAIT; still busy -> contended=1. Re-checked before every timed run.
#   2. release build (unless SKIP_BUILD=1), start the server with --max-model-len MAX_MODEL_LEN.
#   3. log checks: "Kernel backend: Metal", executor=IndexedGguf on every GGUF block (Grouped 0);
#      expectations swap with CRABINFER_MOE_EXECUTOR=grouped.
#   4. one discarded warm-up chat.
#   5. timing: /v1/chat/completions stream:true, temperature 0, max_tokens GEN_TOKENS; SSE delta
#      timestamps -> decode_tok_s = (n-1)/(t_last-t_first); short and ~1k-token prompts, RUNS each,
#      median reported.
#   6. cross-check: crabinfer_inter_token_latency_seconds _sum/_count delta per request
#      (itl_tok_s = dcount/dsum); >10% apart -> timing_mismatch=1. Fallback when the histogram
#      does not move: two non-streaming requests (64 and 320 tokens), (n2-n1)/(t2-t1).
#   7. /metrics: crabinfer_moe_host_syncs_total == 0 (IndexedGguf), executor_calls{indexed_gguf} > 0,
#      crabinfer_moe_nonfinite_total == 0.
#   8. llama.cpp sanity: 32 greedy tokens on raw /v1/completions vs llama-simple (server stopped);
#      llama_prefix_match_chars < 16 -> FAIL.
#   9. key=value summary block, result=PASS|FAIL.
#
# Env: MODE, MODEL, EXPECTED_BYTES, PORT (18481), LOG_DIR (mktemp -d), BIN (target/release/crabinfer),
#      SKIP_BUILD=1, QUIET_WAIT (1800 s), RUNS (3), GEN_TOKENS (256), MAX_MODEL_LEN (8192),
#      SKIP_LLAMA=1 (skip step 8; the summary then reports llama_prefix_match_chars=skipped and FAILs).
#      CRABINFER_MOE_EXECUTOR and CANDLE_METAL_COMPUTE_PER_BUFFER pass through to the server.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-bench}"
MODEL="${MODEL:-/Users/lspecian/Library/Application Support/CrabInfer/models/qwen3-coder-30b-a3b-q4km/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf}"
EXPECTED_BYTES="${EXPECTED_BYTES:-}"
PORT="${PORT:-18481}"
LOG_DIR="${LOG_DIR:-$(mktemp -d)}"
BIN="${BIN:-target/release/crabinfer}"
QUIET_WAIT="${QUIET_WAIT:-1800}"
RUNS="${RUNS:-3}"
GEN_TOKENS="${GEN_TOKENS:-256}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
BASE="http://127.0.0.1:${PORT}"
REQ_EXECUTOR="${CRABINFER_MOE_EXECUTOR:-}"
export CRABINFER_MOE_EXECUTOR CANDLE_METAL_COMPUTE_PER_BUFFER 2>/dev/null || true

mkdir -p "$LOG_DIR"
SERVER_LOG="$LOG_DIR/server.log"
echo "metal-moe-gate: mode=$MODE model=$MODEL port=$PORT logs=$LOG_DIR"

# --- summary state ------------------------------------------------------------------------
MODEL_BYTES=""; EXECUTOR="${REQ_EXECUTOR:-auto}"
TOK_S_SHORT_MEDIAN=""; TOK_S_SHORT_RUNS=""; ITL_TOK_S_SHORT=""; TIMING_MISMATCH=0
TOK_S_1K_MEDIAN=""; TOK_S_1K_RUNS=""; ITL_TOK_S_1K=""; PROMPT_TOKENS_1K=""
TTFT_SHORT_MS=""; TTFT_1K_MS=""; HOST_SYNCS=""; INDEXED_CALLS=""; GROUPED_CALLS=""; NONFINITE=""
LLAMA_MATCH=""; CONTENDED=0; LAYERS_INDEXED=""; LAYERS_GROUPED=""; BLOCK_COUNT=""
TIMING_METHOD="sse+itl"; FAILS=()
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD -- crabinfer-core crabinfer-server crabinfer-cli 2>/dev/null || GIT_SHA="${GIT_SHA}-dirty"
CANDLE_REV=$(sed -nE 's/^candle-core = .*rev = "([0-9a-f]+)".*/\1/p' Cargo.toml | head -1)

emit_summary() {
  local result="PASS"
  [ "${#FAILS[@]}" -eq 0 ] || result="FAIL"
  cat <<EOF

=== metal-moe-gate summary ===
mode=$MODE
model=$MODEL
model_bytes=$MODEL_BYTES
git_sha=$GIT_SHA
candle_rev=$CANDLE_REV
executor=$EXECUTOR
block_count=$BLOCK_COUNT
layers_indexed_gguf=$LAYERS_INDEXED
layers_grouped=$LAYERS_GROUPED
gen_tokens=$GEN_TOKENS
max_model_len=$MAX_MODEL_LEN
compute_per_buffer=${CANDLE_METAL_COMPUTE_PER_BUFFER:-default}
timing_method=$TIMING_METHOD
tok_s_short_median=$TOK_S_SHORT_MEDIAN
tok_s_short_runs=$TOK_S_SHORT_RUNS
itl_tok_s_short=$ITL_TOK_S_SHORT
ttft_short_ms=$TTFT_SHORT_MS
tok_s_1k_median=$TOK_S_1K_MEDIAN
tok_s_1k_runs=$TOK_S_1K_RUNS
itl_tok_s_1k=$ITL_TOK_S_1K
prompt_tokens_1k=$PROMPT_TOKENS_1K
ttft_1k_ms=$TTFT_1K_MS
timing_mismatch=$TIMING_MISMATCH
host_syncs_total=$HOST_SYNCS
indexed_calls=$INDEXED_CALLS
grouped_calls=$GROUPED_CALLS
nonfinite=$NONFINITE
llama_prefix_match_chars=$LLAMA_MATCH
contended=$CONTENDED
EOF
  for f in "${FAILS[@]:-}"; do [ -n "$f" ] && echo "failure=$f"; done
  echo "result=$result"
}

# Hard failure: print the summary so far and stop.
fail() { echo "FAIL: $*"; FAILS+=("$*"); emit_summary; exit 1; }
# Soft failure: record, keep measuring.
soft_fail() { echo "FAIL: $*"; FAILS+=("$*"); }

[ "$MODE" = "bench" ] || fail "MODE=$MODE not implemented (bench only; prepare/gate land in 21-05)"
command -v jq >/dev/null || fail "jq is required"
command -v python3 >/dev/null || fail "python3 is required"
[ -f "$MODEL" ] || fail "model not found: $MODEL"
MODEL_BYTES=$(stat -f %z "$MODEL")
if [ -n "$EXPECTED_BYTES" ] && [ "$MODEL_BYTES" != "$EXPECTED_BYTES" ]; then
  fail "incomplete model file ($MODEL_BYTES bytes, expected $EXPECTED_BYTES)"
fi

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
trap cleanup EXIT
trap 'echo "metal-moe-gate: interrupted"; exit 130' INT TERM

# --- quiet machine check (pgrep only) -------------------------------------------------------
BUSY_RE='cargo (test|build|bench|run)|metal-local\.sh|crabinfer serve|crabinfer-server|llama-(bench|cli|simple|server)|mlx_lm|kv_quality|target/(debug|release)/deps/crabinfer|xcodebuild'

own_pids() { # this script's ancestors, itself, its descendants and the server it started
  local table; table=$(ps -axo pid=,ppid=)
  local p=$$
  while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
    echo "$p"
    p=$(echo "$table" | awk -v c="$p" '$1 == c { print $2; exit }')
  done
  echo "$table" | awk -v root=$$ '
    { parent[$1] = $2 }
    END {
      for (pid in parent) {
        q = pid; n = 0
        while (q != "" && q != 0 && q != 1 && n < 64) { if (q == root) { print pid; break } q = parent[q]; n++ }
      }
    }'
  for s in "${PIDS[@]:-}"; do [ -n "$s" ] && echo "$s"; done
}

busy_list() {
  local own; own=" $(own_pids | tr '\n' ' ') "
  pgrep -fl -- "$BUSY_RE" 2>/dev/null | while read -r pid rest; do
    case "$own" in *" $pid "*) continue ;; esac
    case "$rest" in pgrep*|*metal-moe-gate*) continue ;; esac
    echo "$pid $rest" | cut -c1-200
  done || true
}

quiet_check() { # quiet_check <label>: wait until quiet or QUIET_WAIT; sets CONTENDED=1 if still busy.
  # Once a check has given up (CONTENDED=1) the run is contended anyway: later checks only record.
  local label="$1" waited=0 busy limit="$QUIET_WAIT"
  [ "$CONTENDED" = "1" ] && limit=0
  while :; do
    busy=$(busy_list)
    if [ -z "$busy" ]; then
      [ "$waited" -gt 0 ] && echo "[quiet:$label] quiet after ${waited}s"
      return 0
    fi
    if [ "$waited" -ge "$limit" ]; then
      echo "[quiet:$label] still busy after ${waited}s, marking contended:"
      echo "$busy" | sed 's/^/    /'
      CONTENDED=1
      return 0
    fi
    [ "$waited" -eq 0 ] && { echo "[quiet:$label] busy, waiting (up to ${QUIET_WAIT}s):"; echo "$busy" | sed 's/^/    /'; }
    sleep 30; waited=$((waited + 30))
  done
}

# --- GGUF block count (header walk; no Python packages needed) -----------------------------
gguf_block_count() {
  python3 -I -c '
import struct, sys
f = open(sys.argv[1], "rb")
def rd(fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def rstr():
    return f.read(rd("Q")).decode("utf-8", "replace")
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def skip(t):
    if t == 8: f.seek(rd("Q"), 1)
    elif t == 9:
        et, n = rd("I"), rd("Q")
        if et in SZ: f.seek(SZ[et] * n, 1)
        else:
            for _ in range(n): skip(et)
    else: f.seek(SZ[t], 1)
assert f.read(4) == b"GGUF"
rd("I"); rd("Q"); nkv = rd("Q")
arch, kv = None, {}
for _ in range(nkv):
    k = rstr(); t = rd("I")
    if t == 8 and k == "general.architecture": arch = rstr()
    elif k.endswith(".block_count") and t in FMT: kv[k] = rd(FMT[t])
    else: skip(t)
print(kv.get(f"{arch}.block_count", ""))
' "$1"
}

# --- server -------------------------------------------------------------------------------
port_busy() { curl -s -o /dev/null --max-time 2 "$BASE/" ; }

start_server() {
  port_busy && fail "port $PORT is already in use by another process (set PORT=...)"
  RUST_LOG=info "$BIN" serve --serving --model "$MODEL" --port "$PORT" --max-model-len "$MAX_MODEL_LEN" \
    >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  PIDS+=("$SERVER_PID")
  local t=0
  while [ "$t" -lt "$READY_TIMEOUT" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -30 "$SERVER_LOG"
      fail "server exited before ready"
    fi
    if curl -sf -o /dev/null --max-time 2 "$BASE/ready"; then
      echo "[server] ready after ${t}s (pid $SERVER_PID)"
      return 0
    fi
    sleep 1; t=$((t + 1))
  done
  tail -30 "$SERVER_LOG"
  fail "server not ready after ${READY_TIMEOUT}s"
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  local t=0
  while port_busy && [ "$t" -lt 40 ]; do sleep 0.5; t=$((t + 1)); done
}

clean_log() { sed 's/\x1b\[[0-9;]*m//g' "$1"; }
metrics_snapshot() { curl -sf --max-time 10 "$BASE/metrics"; }
metric_raw() { # metric_raw <exact sample name incl. labels> (from stdin)
  awk -v n="$1" '$1 == n { print $2; exit }'
}

# --- timing helper (stdlib urllib; one JSON line on stdout) --------------------------------
STREAM_PY='
import json, sys, time, urllib.request
base, model, max_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
prompt = open(sys.argv[4], encoding="utf-8").read()
body = json.dumps({
    "model": model, "messages": [{"role": "user", "content": prompt}],
    "temperature": 0, "max_tokens": max_tokens, "stream": True,
    "stream_options": {"include_usage": True},
}).encode()
req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                             headers={"content-type": "application/json"})
t0 = time.perf_counter()
times, parts, usage, finish = [], [], None, None
with urllib.request.urlopen(req, timeout=1800) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            break
        c = json.loads(d)
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            content = (ch.get("delta") or {}).get("content")
            if content:
                times.append(time.perf_counter())
                parts.append(content)
n = len(times)
out = {"n": n, "finish": finish,
       "usage_completion_tokens": usage.get("completion_tokens") if usage else None,
       "prompt_tokens": usage.get("prompt_tokens") if usage else None,
       "ttft_ms": round((times[0] - t0) * 1000, 1) if n else None,
       "decode_s": (times[-1] - times[0]) if n > 1 else None,
       "decode_tok_s": round((n - 1) / (times[-1] - times[0]), 2) if n > 1 else None,
       "text": "".join(parts)}
print(json.dumps(out))
'

median() { tr ' ' '\n' | grep -v '^$' | sort -g | awk '{ a[NR] = $1 } END { if (NR == 0) print ""; else if (NR % 2) print a[(NR + 1) / 2]; else printf "%.2f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }
fmt2() { awk -v x="$1" 'BEGIN { printf "%.2f", x }'; }

# timed_runs <label> <prompt_file>: RUNS streamed requests; sets R_MEDIAN R_RUNS R_ITL R_TTFT R_PTOK
timed_runs() {
  local label="$1" pfile="$2" i
  local toks="" itls="" ttfts="" ptok=""
  for i in $(seq 1 "$RUNS"); do
    quiet_check "$label-run$i"
    local m0 m1 s0 c0 s1 c1 js tok n u ttft itl
    m0=$(metrics_snapshot)
    s0=$(echo "$m0" | metric_raw crabinfer_inter_token_latency_seconds_sum)
    c0=$(echo "$m0" | metric_raw crabinfer_inter_token_latency_seconds_count)
    js=$(python3 -I -c "$STREAM_PY" "$BASE" "$MODEL_ID" "$GEN_TOKENS" "$pfile") \
      || { soft_fail "$label run $i: streaming request failed"; continue; }
    echo "$js" > "$LOG_DIR/$label-run$i.json"
    m1=$(metrics_snapshot)
    s1=$(echo "$m1" | metric_raw crabinfer_inter_token_latency_seconds_sum)
    c1=$(echo "$m1" | metric_raw crabinfer_inter_token_latency_seconds_count)
    tok=$(echo "$js" | jq -r '.decode_tok_s // empty')
    n=$(echo "$js" | jq -r '.n')
    u=$(echo "$js" | jq -r '.usage_completion_tokens // empty')
    ttft=$(echo "$js" | jq -r '.ttft_ms // empty')
    ptok=$(echo "$js" | jq -r '.prompt_tokens // empty')
    [ -n "$tok" ] || { soft_fail "$label run $i: fewer than 2 content deltas (n=$n)"; continue; }
    if [ -n "$u" ]; then
      awk -v a="$n" -v b="$u" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= 1) }' \
        || soft_fail "$label run $i: content deltas $n vs usage.completion_tokens $u (> ±1)"
    fi
    itl=$(awk -v s0="$s0" -v s1="$s1" -v c0="$c0" -v c1="$c1" \
      'BEGIN { dc = c1 - c0; ds = s1 - s0; if (dc > 0 && ds > 0) printf "%.2f", dc / ds }')
    if [ -z "$itl" ]; then
      TIMING_METHOD="sse+two-request-delta"
    elif awk -v a="$tok" -v b="$itl" 'BEGIN { r = (a - b) / b; if (r < 0) r = -r; exit !(r > 0.10) }'; then
      TIMING_MISMATCH=1
      echo "[$label] run $i timing mismatch: sse=$tok itl=$itl"
    fi
    echo "[$label] run $i: sse_tok_s=$tok itl_tok_s=${itl:-n/a} n=$n usage=${u:-n/a} ttft_ms=$ttft prompt_tokens=${ptok:-?} finish=$(echo "$js" | jq -r '.finish')"
    toks="$toks $tok"; itls="$itls ${itl:-}"; ttfts="$ttfts $ttft"
  done
  R_RUNS=$(echo "$toks" | sed 's/^ //' | tr ' ' ',')
  R_MEDIAN=$(echo "$toks" | median)
  R_ITL=$(echo "$itls" | median)
  R_TTFT=$(echo "$ttfts" | median)
  R_PTOK="$ptok"
}

# Two-request delta fallback (only when the ITL histogram does not move per token).
two_request_delta() {
  local body t1 t2 n1 n2 j
  for n in 64 320; do
    body=$(jq -nc --arg m "$MODEL_ID" --rawfile c "$LOG_DIR/prompt-short.txt" --argjson n "$n" \
      '{model:$m,messages:[{role:"user",content:$c}],temperature:0,max_tokens:$n}')
    local s e
    s=$(python3 -I -c 'import time; print(time.perf_counter())')
    j=$(curl -sf --max-time 1800 "$BASE/v1/chat/completions" -H 'content-type: application/json' -d "$body")
    e=$(python3 -I -c 'import time; print(time.perf_counter())')
    if [ "$n" = 64 ]; then n1=$(echo "$j" | jq -r '.usage.completion_tokens'); t1=$(awk -v s="$s" -v e="$e" 'BEGIN { print e - s }')
    else n2=$(echo "$j" | jq -r '.usage.completion_tokens'); t2=$(awk -v s="$s" -v e="$e" 'BEGIN { print e - s }'); fi
  done
  echo "[two-request] n1=$n1 t1=$t1 n2=$n2 t2=$t2"
  awk -v a="$n1" -v b="$n2" -v x="$t1" -v y="$t2" 'BEGIN { if (b > a && y > x) printf "%.2f", (b - a) / (y - x) }'
}

# =========================================================================================
quiet_check preflight

BLOCK_COUNT=$(gguf_block_count "$MODEL" || true)
[ -n "$BLOCK_COUNT" ] || fail "could not read <arch>.block_count from the GGUF header"
echo "[gguf] block_count=$BLOCK_COUNT"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  cargo build --release --locked -p crabinfer-cli
fi
[ -x "$BIN" ] || fail "binary not found: $BIN"

start_server
MODEL_ID=$(curl -sf "$BASE/v1/models" | jq -r '.data[0].id')
echo "[server] model id: $MODEL_ID"

# --- 3. log checks ---------------------------------------------------------------------------
clean_log "$SERVER_LOG" | grep -q "Kernel backend: Metal" || soft_fail "no 'Kernel backend: Metal' in the server log"
LAYERS_INDEXED=$(clean_log "$SERVER_LOG" | grep -c "executor=IndexedGguf" || true)
LAYERS_GROUPED=$(clean_log "$SERVER_LOG" | grep -c "executor=Grouped" || true)
if [ "$REQ_EXECUTOR" = "grouped" ]; then
  EXECUTOR="Grouped"
  [ "$LAYERS_GROUPED" = "$BLOCK_COUNT" ] || soft_fail "executor=Grouped on $LAYERS_GROUPED layers, expected $BLOCK_COUNT"
  [ "$LAYERS_INDEXED" = "0" ] || soft_fail "executor=IndexedGguf on $LAYERS_INDEXED layers, expected 0 (forced grouped)"
else
  EXECUTOR="IndexedGguf"
  [ "$LAYERS_INDEXED" = "$BLOCK_COUNT" ] || soft_fail "executor=IndexedGguf on $LAYERS_INDEXED layers, expected $BLOCK_COUNT"
  [ "$LAYERS_GROUPED" = "0" ] || soft_fail "executor=Grouped on $LAYERS_GROUPED layers, expected 0"
fi
echo "[log] IndexedGguf layers=$LAYERS_INDEXED Grouped layers=$LAYERS_GROUPED (block_count=$BLOCK_COUNT)"
clean_log "$SERVER_LOG" | grep -m1 "MoE layer 0: executor=" || true

# --- prompts -----------------------------------------------------------------------------------
SHORT_PROMPT="Write a short story about a lighthouse keeper."
printf '%s' "$SHORT_PROMPT" > "$LOG_DIR/prompt-short.txt"
FILLER="The history of cartography spans thousands of years, from clay tablets and painted walls to printed atlases and satellite imagery. Mapmakers have always balanced accuracy, scale and purpose, choosing what to show and what to leave out."
count_chat_tokens() { # count_chat_tokens <file>
  jq -nc --arg m "$MODEL_ID" --rawfile c "$1" '{model:$m,messages:[{role:"user",content:$c}]}' \
    | curl -sf "$BASE/v1/tokenize" -H 'content-type: application/json' -d @- | jq -r '.count'
}
build_long_prompt() { # build_long_prompt <target_tokens> <outfile>
  local target="$1" out="$2" c1 c2 per reps
  printf '%s %s' "$FILLER" "$SHORT_PROMPT" > "$out"; c1=$(count_chat_tokens "$out")
  printf '%s %s %s' "$FILLER" "$FILLER" "$SHORT_PROMPT" > "$out"; c2=$(count_chat_tokens "$out")
  per=$((c2 - c1)); [ "$per" -gt 0 ] || fail "tokenize: filler adds no tokens"
  reps=$(( (target - (c1 - per)) / per )); [ "$reps" -ge 1 ] || reps=1
  : > "$out"
  for _ in $(seq 1 "$reps"); do printf '%s ' "$FILLER" >> "$out"; done
  printf '%s' "$SHORT_PROMPT" >> "$out"
  echo "[prompt] ${target}-token target: $reps filler paragraphs -> $(count_chat_tokens "$out") chat tokens"
}
build_long_prompt 1000 "$LOG_DIR/prompt-1k.txt"

# --- 4. warm-up (discarded) ---------------------------------------------------------------------
python3 -I -c "$STREAM_PY" "$BASE" "$MODEL_ID" 32 "$LOG_DIR/prompt-short.txt" > "$LOG_DIR/warmup.json" \
  || fail "warm-up request failed"
echo "[warmup] $(jq -c '{n, decode_tok_s, ttft_ms}' "$LOG_DIR/warmup.json")"

# --- 5./6. timing + cross-check ------------------------------------------------------------------
timed_runs short "$LOG_DIR/prompt-short.txt"
TOK_S_SHORT_MEDIAN="$R_MEDIAN"; TOK_S_SHORT_RUNS="$R_RUNS"; ITL_TOK_S_SHORT="$R_ITL"; TTFT_SHORT_MS="$R_TTFT"
timed_runs 1k "$LOG_DIR/prompt-1k.txt"
TOK_S_1K_MEDIAN="$R_MEDIAN"; TOK_S_1K_RUNS="$R_RUNS"; ITL_TOK_S_1K="$R_ITL"; TTFT_1K_MS="$R_TTFT"; PROMPT_TOKENS_1K="$R_PTOK"
if [ "$TIMING_METHOD" = "sse+two-request-delta" ]; then
  echo "[timing] ITL histogram did not move per token; using the two-request delta"
  ITL_TOK_S_SHORT=$(two_request_delta)
  [ -n "$ITL_TOK_S_SHORT" ] || soft_fail "two-request delta failed"
  if [ -n "$ITL_TOK_S_SHORT" ] && awk -v a="$TOK_S_SHORT_MEDIAN" -v b="$ITL_TOK_S_SHORT" \
      'BEGIN { r = (a - b) / b; if (r < 0) r = -r; exit !(r > 0.10) }'; then
    TIMING_MISMATCH=1
  fi
fi
[ -n "$TOK_S_SHORT_MEDIAN" ] || soft_fail "no short-context timing"
[ -n "$TOK_S_1K_MEDIAN" ] || soft_fail "no 1k-context timing"
[ "$TIMING_MISMATCH" = "0" ] || soft_fail "SSE and ITL timings differ by more than 10%"

# --- 7. /metrics after the runs -------------------------------------------------------------------
M=$(metrics_snapshot)
HOST_SYNCS=$(echo "$M" | metric_raw crabinfer_moe_host_syncs_total)
INDEXED_CALLS=$(echo "$M" | metric_raw 'crabinfer_moe_executor_calls_total{executor="indexed_gguf"}')
GROUPED_CALLS=$(echo "$M" | metric_raw 'crabinfer_moe_executor_calls_total{executor="grouped"}')
NONFINITE=$(echo "$M" | metric_raw crabinfer_moe_nonfinite_total)
echo "[metrics] host_syncs_total=$HOST_SYNCS indexed_gguf_calls=$INDEXED_CALLS grouped_calls=$GROUPED_CALLS nonfinite=$NONFINITE"
[ "${NONFINITE:-x}" = "0" ] || soft_fail "crabinfer_moe_nonfinite_total=$NONFINITE (expected 0)"
if [ "$EXECUTOR" = "IndexedGguf" ]; then
  [ "${HOST_SYNCS:-x}" = "0" ] || soft_fail "crabinfer_moe_host_syncs_total=$HOST_SYNCS (expected 0 with IndexedGguf)"
  [ "${INDEXED_CALLS:-0}" -gt 0 ] 2>/dev/null || soft_fail "executor_calls{indexed_gguf}=$INDEXED_CALLS (expected > 0)"
else
  [ "${HOST_SYNCS:-0}" -gt 0 ] 2>/dev/null || soft_fail "grouped control: host_syncs_total=$HOST_SYNCS (expected > 0)"
fi

# --- 8. llama.cpp sanity ---------------------------------------------------------------------------
OURS=$(jq -nc --arg m "$MODEL_ID" --arg p "$SHORT_PROMPT" '{model:$m,prompt:$p,temperature:0,max_tokens:32}' \
  | curl -sf --max-time 600 "$BASE/v1/completions" -H 'content-type: application/json' -d @- \
  | jq -r '.choices[0].text')
printf '%s' "$OURS" > "$LOG_DIR/ours-completion.txt"
stop_server
if [ "${SKIP_LLAMA:-0}" = "1" ]; then
  LLAMA_MATCH="skipped"; soft_fail "llama.cpp sanity skipped (SKIP_LLAMA=1)"
elif ! command -v llama-simple >/dev/null; then
  LLAMA_MATCH="missing"; soft_fail "llama-simple not installed (brew install llama.cpp)"
else
  llama-simple -m "$MODEL" -n 32 "$SHORT_PROMPT" >"$LOG_DIR/llama-simple.out" 2>"$LOG_DIR/llama-simple.err" \
    || soft_fail "llama-simple failed (see $LOG_DIR/llama-simple.err)"
  LLAMA_MATCH=$(python3 -I -c '
import sys
prompt = sys.argv[1]
ours = open(sys.argv[2], encoding="utf-8").read()
out = open(sys.argv[3], encoding="utf-8", errors="replace").read()
i = out.find(prompt)
theirs = out[i + len(prompt):] if i >= 0 else out
n = 0
for a, b in zip(ours, theirs):
    if a != b:
        break
    n += 1
open(sys.argv[4], "w", encoding="utf-8").write(theirs)
print(n)
' "$SHORT_PROMPT" "$LOG_DIR/ours-completion.txt" "$LOG_DIR/llama-simple.out" "$LOG_DIR/llama-completion.txt")
  echo "[llama] crabinfer: $(tr '\n' ' ' < "$LOG_DIR/ours-completion.txt" | cut -c1-160)"
  echo "[llama] llama.cpp: $(tr '\n' ' ' < "$LOG_DIR/llama-completion.txt" | cut -c1-160)"
  [ "$LLAMA_MATCH" -ge 16 ] 2>/dev/null || soft_fail "llama_prefix_match_chars=$LLAMA_MATCH (< 16: loader mapping suspect)"
fi

emit_summary
[ "${#FAILS[@]}" -eq 0 ]
