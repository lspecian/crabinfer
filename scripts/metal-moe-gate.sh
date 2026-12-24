#!/usr/bin/env bash
# Metal MoE gate for `crabinfer serve --serving` on Qwen3-30B-A3B GGUF (Phase 21, MMOE-01/02/03).
#
# LOCAL ONLY: needs a real Apple GPU, a quiet machine and the owner's local model cache.
# Never referenced from CI.
#
# Quiet machine (every mode, before every timed run and every arm):
#   pgrep for other GPU/CPU-heavy jobs (BUSY_RE: cargo test/build/bench/run, rustc, metal-*,
#   crabinfer servers/test binaries, verify_spec, llama.cpp, mlx_lm, kv_quality, xcodebuild) that
#   are not this script's own processes, AND 1-minute load average < LOAD_MAX. Polls every 30 s
#   up to QUIET_WAIT; still busy -> contended=1. Timed runs sample the load average every second;
#   a run whose load rose above LOAD_ABORT is discarded and retried (up to 4*RUNS attempts).
#   OrbStack / Chrome CPU is recorded with every run. Nothing is ever killed except this script's
#   own children.
#
# MODE=bench (default): 21-01b bench.
#   release build (unless SKIP_BUILD=1), server, log checks (executor per layer), warm-up, chat SSE
#   timing (short, ~1k) cross-checked against crabinfer_inter_token_latency_seconds, /metrics
#   (host syncs, executor calls, nonfinite), 32-token llama-simple prefix sanity.
#
# MODE=prepare (21-05): no server, no GPU.
#   21-04 prerequisite (gate reachable|skipped: not needed, no ^STOP:), size == EXPECTED_BYTES and
#   no partial siblings, sha256 vs the Hugging Face LFS oid (cached in SHA_CACHE), GGUF arch
#   (qwen3moe, rope.freq_base, context_length), tokenizer.json (downloaded into a new scratch dir
#   if missing, validated, copied next to the model). Token ids vs llama-tokenize are checked in
#   MODE=gate through /v1/tokenize.
#
# MODE=gate (21-05): prepare, then sequential arms (never two GPU users from this script at once):
#   pre-gate regression (cargo test --workspace, metal-local.sh, check-candle-pin.sh; SKIP_PREGATE=1
#   skips), Arm R in-process IndexedGguf vs Grouped (real_qwen3moe_30b_indexed_vs_grouped),
#   Arm A IndexedGguf server (short/1k/4k timing, tokenizer ids, 3x64 raw completions, /metrics),
#   Arm B Grouped control server (CRABINFER_MOE_EXECUTOR=grouped; syncs per MoE step),
#   Arm C llama.cpp (llama-simple x3 with first divergence, llama-bench tg128), optional MLX,
#   then verdict=PASS|FAIL.
#
# Env: MODE, MODEL, EXPECTED_BYTES, PORT (18481), LOG_DIR (mktemp -d), BIN (target/release/crabinfer),
#      SKIP_BUILD=1, QUIET_WAIT (1800 s; 3600 in gate), LOAD_MAX (8), LOAD_ABORT (12), RUNS (3),
#      GEN_TOKENS (256), MAX_MODEL_LEN (8192), SKIP_LLAMA=1, SKIP_PREGATE=1, SHA_CACHE,
#      SKIP_SHA=1 (prepare: sha256_verified=unavailable), MLX_VENV (optional MLX arm),
#      MLX_MODEL (mlx-community/Qwen3-30B-A3B-4bit-DWQ).
#      CRABINFER_MOE_EXECUTOR and CANDLE_METAL_COMPUTE_PER_BUFFER pass through to the server.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-bench}"
MODEL="${MODEL:-/Users/lspecian/Library/Application Support/CrabInfer/models/qwen3-coder-30b-a3b-q4km/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf}"
EXPECTED_BYTES="${EXPECTED_BYTES:-}"
PORT="${PORT:-18481}"
LOG_DIR="${LOG_DIR:-$(mktemp -d)}"
BIN="${BIN:-target/release/crabinfer}"
if [ "$MODE" = "gate" ]; then QUIET_WAIT="${QUIET_WAIT:-3600}"; else QUIET_WAIT="${QUIET_WAIT:-1800}"; fi
LOAD_MAX="${LOAD_MAX:-8}"
LOAD_ABORT="${LOAD_ABORT:-12}"
RUNS="${RUNS:-3}"
GEN_TOKENS="${GEN_TOKENS:-256}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
SHA_CACHE="${SHA_CACHE:-$LOG_DIR/gate-model.sha256}"
MLX_MODEL="${MLX_MODEL:-mlx-community/Qwen3-30B-A3B-4bit-DWQ}"
BASE="http://127.0.0.1:${PORT}"
REQ_EXECUTOR="${CRABINFER_MOE_EXECUTOR:-}"
export CRABINFER_MOE_EXECUTOR CANDLE_METAL_COMPUTE_PER_BUFFER 2>/dev/null || true
PHASE21_DIR=".planning/phases/21-metal-moe"
HF_TREE="https://huggingface.co/api/models/Qwen/Qwen3-30B-A3B-GGUF/tree/main"
HF_TOKENIZER_BASE="https://huggingface.co/Qwen/Qwen3-30B-A3B/resolve/main"

mkdir -p "$LOG_DIR"
SERVER_LOG="$LOG_DIR/server.log"
echo "metal-moe-gate: mode=$MODE model=$MODEL port=$PORT logs=$LOG_DIR"

# The three gate prompts (raw completions, llama-simple, in-process test).
GATE_PROMPTS=(
  "Write a short story about a lighthouse keeper."
  "Explain how a hash map works, step by step."
  "The capital of France is"
)
SHORT_PROMPT="${GATE_PROMPTS[0]}"

# --- summary state ------------------------------------------------------------------------
MODEL_BYTES=""; EXECUTOR="${REQ_EXECUTOR:-auto}"
TOK_S_SHORT_MEDIAN=""; TOK_S_SHORT_RUNS=""; ITL_TOK_S_SHORT=""; TIMING_MISMATCH=0
TOK_S_1K_MEDIAN=""; TOK_S_1K_RUNS=""; ITL_TOK_S_1K=""; PROMPT_TOKENS_1K=""
TOK_S_4K_MEDIAN=""; TOK_S_4K_RUNS=""; ITL_TOK_S_4K=""; PROMPT_TOKENS_4K=""; TTFT_4K_MS=""
TTFT_SHORT_MS=""; TTFT_1K_MS=""; HOST_SYNCS=""; INDEXED_CALLS=""; GROUPED_CALLS=""; NONFINITE=""
GPU_ALLOCATED=""; MOE_STEPS=""
LLAMA_MATCH=""; CONTENDED=0; LAYERS_INDEXED=""; LAYERS_GROUPED=""; BLOCK_COUNT=""
TIMING_METHOD="sse+itl"; FAILS=(); WARNS=(); RUN_LOG=()
# prepare
PREP_RESULT=""; SHA256_VERIFIED=""; SHA256_VALUE=""; GGUF_ARCH=""; ROPE_FREQ_BASE=""; CONTEXT_LENGTH=""
TOKENIZER_CHECK=""; TOKENIZER_VOCAB=""; PREREQ_2104=""
# gate
REF_RESULT=""; AGREE_AB=""; NEAR_TIES=""; MAX_DLP=""; MIN_GAP=""; FIRST_DIV=""; REF_SYNCS_A=""; REF_SYNCS_B=""
SYNCS_PER_STEP_GROUPED=""; GROUPED_HOST_SYNCS=""; GROUPED_LAYERS=""; TOK_S_GROUPED=""; GROUPED_NONFINITE=""
FIRST_DIV_LLAMA=""; LLAMA_BENCH_TG128=""; LLAMA_BENCH_PP512=""; MLX_TOK_S=""; PREGATE=""; VERDICT=""; VERDICT_REASON=""
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD -- crabinfer-core crabinfer-server crabinfer-cli 2>/dev/null || GIT_SHA="${GIT_SHA}-dirty"
CANDLE_REV=$(sed -nE 's/^candle-core = .*rev = "([0-9a-f]+)".*/\1/p' Cargo.toml | head -1)

emit_prepare_lines() {
  cat <<EOF
prereq_21_04=$PREREQ_2104
model_bytes=$MODEL_BYTES
sha256_verified=$SHA256_VERIFIED
sha256=$SHA256_VALUE
gguf_arch=$GGUF_ARCH
block_count=$BLOCK_COUNT
rope_freq_base=$ROPE_FREQ_BASE
context_length=$CONTEXT_LENGTH
tokenizer_vocab=$TOKENIZER_VOCAB
tokenizer_check=$TOKENIZER_CHECK
EOF
}

emit_summary() {
  local result="PASS"
  [ "${#FAILS[@]}" -eq 0 ] || result="FAIL"
  echo
  echo "=== metal-moe-gate summary ==="
  echo "mode=$MODE"
  echo "model=$MODEL"
  if [ "$MODE" = "prepare" ]; then
    emit_prepare_lines
  else
    cat <<EOF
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
load_max=$LOAD_MAX
load_abort=$LOAD_ABORT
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
EOF
    if [ "$MODE" = "gate" ]; then
      emit_prepare_lines | grep -v '^model_bytes=\|^block_count='
      cat <<EOF
pregate=$PREGATE
tok_s_4k_median=$TOK_S_4K_MEDIAN
tok_s_4k_runs=$TOK_S_4K_RUNS
itl_tok_s_4k=$ITL_TOK_S_4K
prompt_tokens_4k=$PROMPT_TOKENS_4K
ttft_4k_ms=$TTFT_4K_MS
moe_steps_total=$MOE_STEPS
gpu_allocated_bytes=$GPU_ALLOCATED
ref_result=$REF_RESULT
agree_ab_tokens=$AGREE_AB
near_ties=$NEAR_TIES
max_abs_dlogprob=$MAX_DLP
min_top2_gap=$MIN_GAP
first_div=$FIRST_DIV
ref_host_syncs_indexed=$REF_SYNCS_A
ref_host_syncs_grouped=$REF_SYNCS_B
grouped_layers=$GROUPED_LAYERS
grouped_host_syncs_total=$GROUPED_HOST_SYNCS
syncs_per_decode_step_grouped=$SYNCS_PER_STEP_GROUPED
tok_s_grouped=$TOK_S_GROUPED
grouped_nonfinite=$GROUPED_NONFINITE
first_div_llama=$FIRST_DIV_LLAMA
llama_bench_tg128=$LLAMA_BENCH_TG128
llama_bench_pp512=$LLAMA_BENCH_PP512
mlx_tok_s=$MLX_TOK_S
EOF
    else
      echo "llama_prefix_match_chars=$LLAMA_MATCH"
    fi
    echo "contended=$CONTENDED"
    for r in "${RUN_LOG[@]:-}"; do [ -n "$r" ] && echo "run=$r"; done
  fi
  for w in "${WARNS[@]:-}"; do [ -n "$w" ] && echo "warning=$w"; done
  for f in "${FAILS[@]:-}"; do [ -n "$f" ] && echo "failure=$f"; done
  if [ "$MODE" = "gate" ]; then
    echo "verdict=${VERDICT:-FAIL}"
    [ -z "$VERDICT_REASON" ] || echo "verdict_reason=$VERDICT_REASON"
  fi
  echo "result=$result"
}

# Hard failure: print the summary so far and stop.
fail() {
  echo "FAIL: $*"; FAILS+=("$*")
  [ "$MODE" = "gate" ] && { VERDICT=FAIL; VERDICT_REASON="aborted: $*"; }
  emit_summary; exit 1
}
# Soft failure: record, keep measuring.
soft_fail() { echo "FAIL: $*"; FAILS+=("$*"); }
warn() { echo "WARNING: $*"; WARNS+=("$*"); }

case "$MODE" in bench|prepare|gate) ;; *) fail "MODE=$MODE unknown (bench|prepare|gate)" ;; esac
command -v jq >/dev/null || fail "jq is required"
command -v python3 >/dev/null || fail "python3 is required"
[ -f "$MODEL" ] || fail "model not found: $MODEL"
MODEL_BYTES=$(stat -f %z "$MODEL")
if [ "$MODE" = "bench" ] && [ -n "$EXPECTED_BYTES" ] && [ "$MODEL_BYTES" != "$EXPECTED_BYTES" ]; then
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

# --- quiet machine check (pgrep + load average) ---------------------------------------------
BUSY_RE='cargo (test|build|bench|run)|rustc|metal-|crabinfer serve|crabinfer-server|verify_spec|llama-(bench|cli|simple|server)|mlx_lm|kv_quality|target/(debug|release)/deps/crabinfer|xcodebuild'

own_pids() { # this script's ancestors, itself, its descendants and the server it started
  local table; table=$(ps -axo pid=,ppid=)
  local p=$$
  while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
    echo "$p"
    p=$(echo "$table" | awk -v c="$p" '$1 == c { print $2 }')  # no early exit: avoids SIGPIPE on echo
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

loadavg1() { sysctl -n vm.loadavg | awk '{ print $2 }'; }
gt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 > b + 0) }'; }
lt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 < b + 0) }'; }

bg_state() { # OrbStack / Chrome / VS Code CPU% (ps decaying average), one line
  ps -Ao pcpu=,comm= | awk '
    /OrbStack/ { o += $1 } /Google Chrome/ { c += $1 } /Code Helper|Visual Studio Code/ { v += $1 }
    END { printf "orbstack_cpu=%.0f chrome_cpu=%.0f vscode_cpu=%.0f", o, c, v }'
}

# quiet_check <label> [strict=1]: wait until no foreign busy process AND load < LOAD_MAX, or
# QUIET_WAIT. Sets QUIET_OK. strict=1: giving up marks the run contended.
QUIET_OK=1
quiet_check() {
  local label="$1" strict="${2:-1}" waited=0 busy load limit="$QUIET_WAIT"
  # bench: once a check has given up the run is contended anyway; later checks only record.
  [ "$MODE" = "bench" ] && [ "$CONTENDED" = "1" ] && limit=0
  while :; do
    busy=$(busy_list); load=$(loadavg1)
    if [ -z "$busy" ] && lt "$load" "$LOAD_MAX"; then
      [ "$waited" -gt 0 ] && echo "[quiet:$label] quiet after ${waited}s (load $load)"
      QUIET_OK=1
      return 0
    fi
    if [ "$waited" -ge "$limit" ]; then
      echo "[quiet:$label] still busy after ${waited}s (load $load, max $LOAD_MAX)${strict:+, strict=$strict}:"
      [ -z "$busy" ] || echo "$busy" | sed 's/^/    /'
      QUIET_OK=0
      [ "$strict" = "1" ] && CONTENDED=1
      return 0
    fi
    if [ "$waited" -eq 0 ] || [ $((waited % 600)) -eq 0 ]; then
      echo "[quiet:$label] waiting (load $load, need < $LOAD_MAX; up to ${limit}s; $(bg_state)):"
      [ -z "$busy" ] || echo "$busy" | sed 's/^/    /'
    fi
    sleep 30; waited=$((waited + 30))
  done
}

# --- GGUF header metadata (no Python packages needed) ---------------------------------------
gguf_meta() { # prints arch=, block_count=, rope_freq_base=, context_length=, bos_token_id=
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
    elif t in FMT: kv[k] = rd(FMT[t])
    else: skip(t)
g = lambda s: kv.get(str(arch) + "." + s, "")
print("arch=" + (arch or ""))
print("block_count=" + str(g("block_count")))
print("rope_freq_base=" + str(g("rope.freq_base")))
print("context_length=" + str(g("context_length")))
print("bos_token_id=" + str(kv.get("tokenizer.ggml.bos_token_id", "")))
' "$1"
}
meta_get() { echo "$GGUF_META" | sed -n "s/^$1=//p"; }

# --- server -------------------------------------------------------------------------------
port_busy() { curl -s -o /dev/null --max-time 2 "$BASE/" ; }

start_server() { # start_server [executor]: executor "grouped" forces Grouped for this server only
  local exe="${1:-$REQ_EXECUTOR}"
  port_busy && fail "port $PORT is already in use by another process (set PORT=...)"
  if [ -n "$exe" ]; then
    CRABINFER_MOE_EXECUTOR="$exe" RUST_LOG=info "$BIN" serve --serving --model "$MODEL" --port "$PORT" \
      --max-model-len "$MAX_MODEL_LEN" >"$SERVER_LOG" 2>&1 &
  else
    env -u CRABINFER_MOE_EXECUTOR RUST_LOG=info "$BIN" serve --serving --model "$MODEL" --port "$PORT" \
      --max-model-len "$MAX_MODEL_LEN" >"$SERVER_LOG" 2>&1 &
  fi
  SERVER_PID=$!
  PIDS+=("$SERVER_PID")
  local t=0
  while [ "$t" -lt "$READY_TIMEOUT" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -30 "$SERVER_LOG"
      fail "server exited before ready"
    fi
    if curl -sf -o /dev/null --max-time 2 "$BASE/ready"; then
      echo "[server] ready after ${t}s (pid $SERVER_PID, executor=${exe:-auto})"
      MODEL_ID=$(curl -sf "$BASE/v1/models" | jq -r '.data[0].id')
      echo "[server] model id: $MODEL_ID"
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

# layer_check <expected executor>: sets LAYERS_INDEXED / LAYERS_GROUPED from the server log
layer_check() {
  clean_log "$SERVER_LOG" | grep -q "Kernel backend: Metal" || soft_fail "no 'Kernel backend: Metal' in the server log"
  LAYERS_INDEXED=$(clean_log "$SERVER_LOG" | grep -c "executor=IndexedGguf" || true)
  LAYERS_GROUPED=$(clean_log "$SERVER_LOG" | grep -c "executor=Grouped" || true)
  if [ "$1" = "Grouped" ]; then
    [ "$LAYERS_GROUPED" = "$BLOCK_COUNT" ] || soft_fail "executor=Grouped on $LAYERS_GROUPED layers, expected $BLOCK_COUNT"
    [ "$LAYERS_INDEXED" = "0" ] || soft_fail "executor=IndexedGguf on $LAYERS_INDEXED layers, expected 0 (forced grouped)"
  else
    [ "$LAYERS_INDEXED" = "$BLOCK_COUNT" ] || soft_fail "executor=IndexedGguf on $LAYERS_INDEXED layers, expected $BLOCK_COUNT"
    [ "$LAYERS_GROUPED" = "0" ] || soft_fail "executor=Grouped on $LAYERS_GROUPED layers, expected 0"
  fi
  echo "[log] IndexedGguf layers=$LAYERS_INDEXED Grouped layers=$LAYERS_GROUPED (block_count=$BLOCK_COUNT)"
  clean_log "$SERVER_LOG" | grep -m1 "MoE layer 0: executor=" || true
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

# timed_runs <label> <prompt_file>: RUNS clean streamed requests; sets R_MEDIAN R_RUNS R_ITL R_TTFT R_PTOK.
# A run whose 1-minute load average rose above LOAD_ABORT (start, 1 s samples, end) is discarded
# and retried, up to 4 * RUNS attempts.
timed_runs() {
  local label="$1" pfile="$2" clean=0 attempt=0 max_attempts=$((RUNS * 4))
  local toks="" itls="" ttfts="" ptok=""
  while [ "$clean" -lt "$RUNS" ] && [ "$attempt" -lt "$max_attempts" ]; do
    attempt=$((attempt + 1))
    quiet_check "$label-try$attempt"
    local m0 m1 s0 c0 s1 c1 js tok n u ttft itl l0 l1 lmax sampler sf bgs qok="$QUIET_OK"
    sf="$LOG_DIR/$label-try$attempt.load"
    bgs=$(bg_state)
    m0=$(metrics_snapshot)
    s0=$(echo "$m0" | metric_raw crabinfer_inter_token_latency_seconds_sum)
    c0=$(echo "$m0" | metric_raw crabinfer_inter_token_latency_seconds_count)
    l0=$(loadavg1)
    ( while :; do loadavg1; sleep 1; done ) >"$sf" 2>/dev/null &
    sampler=$!; PIDS+=("$sampler")
    js=$(python3 -I -c "$STREAM_PY" "$BASE" "$MODEL_ID" "$GEN_TOKENS" "$pfile") || js=""
    kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true
    l1=$(loadavg1)
    lmax=$( { echo "$l0"; cat "$sf"; echo "$l1"; } | grep -v '^$' | sort -g | tail -1)
    [ -n "$js" ] || { soft_fail "$label try $attempt: streaming request failed"; continue; }
    echo "$js" > "$LOG_DIR/$label-try$attempt.json"
    m1=$(metrics_snapshot)
    s1=$(echo "$m1" | metric_raw crabinfer_inter_token_latency_seconds_sum)
    c1=$(echo "$m1" | metric_raw crabinfer_inter_token_latency_seconds_count)
    tok=$(echo "$js" | jq -r '.decode_tok_s // empty')
    n=$(echo "$js" | jq -r '.n')
    u=$(echo "$js" | jq -r '.usage_completion_tokens // empty')
    ttft=$(echo "$js" | jq -r '.ttft_ms // empty')
    ptok=$(echo "$js" | jq -r '.prompt_tokens // empty')
    [ -n "$tok" ] || { soft_fail "$label try $attempt: fewer than 2 content deltas (n=$n)"; continue; }
    itl=$(awk -v s0="$s0" -v s1="$s1" -v c0="$c0" -v c1="$c1" \
      'BEGIN { dc = c1 - c0; ds = s1 - s0; if (dc > 0 && ds > 0) printf "%.2f", dc / ds }')
    if gt "$lmax" "$LOAD_ABORT"; then
      echo "[$label] try $attempt DISCARDED: load $l0 -> $l1 (max $lmax > $LOAD_ABORT); sse_tok_s=$tok itl_tok_s=${itl:-n/a}"
      RUN_LOG+=("$label try$attempt status=discarded sse_tok_s=$tok itl_tok_s=${itl:-n/a} load_start=$l0 load_end=$l1 load_max=$lmax $bgs")
      continue
    fi
    if [ -n "$u" ]; then
      awk -v a="$n" -v b="$u" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= 1) }' \
        || soft_fail "$label try $attempt: content deltas $n vs usage.completion_tokens $u (> ±1)"
    fi
    if [ -z "$itl" ]; then
      TIMING_METHOD="sse+two-request-delta"
    elif awk -v a="$tok" -v b="$itl" 'BEGIN { r = (a - b) / b; if (r < 0) r = -r; exit !(r > 0.10) }'; then
      TIMING_MISMATCH=1
      echo "[$label] try $attempt timing mismatch: sse=$tok itl=$itl"
    fi
    clean=$((clean + 1))
    local st="clean"; [ "$qok" = "1" ] || st="contended"
    echo "[$label] run $clean (try $attempt, $st): sse_tok_s=$tok itl_tok_s=${itl:-n/a} n=$n usage=${u:-n/a} ttft_ms=$ttft prompt_tokens=${ptok:-?} load $l0 -> $l1 (max $lmax) $bgs finish=$(echo "$js" | jq -r '.finish')"
    RUN_LOG+=("$label try$attempt status=$st sse_tok_s=$tok itl_tok_s=${itl:-n/a} n=$n ttft_ms=$ttft prompt_tokens=${ptok:-?} load_start=$l0 load_end=$l1 load_max=$lmax $bgs")
    toks="$toks $tok"; itls="$itls ${itl:-}"; ttfts="$ttfts $ttft"
  done
  if [ "$clean" -lt "$RUNS" ]; then
    CONTENDED=1
    soft_fail "$label: only $clean clean runs of $RUNS after $attempt attempts (load > $LOAD_ABORT)"
  fi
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
  echo "[two-request] n1=$n1 t1=$t1 n2=$n2 t2=$t2" >&2
  awk -v a="$n1" -v b="$n2" -v x="$t1" -v y="$t2" 'BEGIN { if (b > a && y > x) printf "%.2f", (b - a) / (y - x) }'
}

# --- prompts -----------------------------------------------------------------------------------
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


warmup() { # warmup <tokens>
  python3 -I -c "$STREAM_PY" "$BASE" "$MODEL_ID" "$1" "$LOG_DIR/prompt-short.txt" > "$LOG_DIR/warmup-$2.json" \
    || fail "warm-up request failed"
  echo "[warmup] $(jq -c '{n, decode_tok_s, ttft_ms}' "$LOG_DIR/warmup-$2.json")"
}

read_moe_metrics() { # sets HOST_SYNCS INDEXED_CALLS GROUPED_CALLS NONFINITE MOE_STEPS GPU_ALLOCATED
  local m; m=$(metrics_snapshot)
  HOST_SYNCS=$(echo "$m" | metric_raw crabinfer_moe_host_syncs_total)
  INDEXED_CALLS=$(echo "$m" | metric_raw 'crabinfer_moe_executor_calls_total{executor="indexed_gguf"}')
  GROUPED_CALLS=$(echo "$m" | metric_raw 'crabinfer_moe_executor_calls_total{executor="grouped"}')
  NONFINITE=$(echo "$m" | metric_raw crabinfer_moe_nonfinite_total)
  MOE_STEPS=$(echo "$m" | metric_raw crabinfer_moe_steps_total)
  GPU_ALLOCATED=$(echo "$m" | metric_raw crabinfer_gpu_allocated_bytes)
  echo "[metrics] host_syncs_total=$HOST_SYNCS indexed_gguf_calls=$INDEXED_CALLS grouped_calls=$GROUPED_CALLS nonfinite=$NONFINITE moe_steps=$MOE_STEPS gpu_allocated_bytes=$GPU_ALLOCATED"
}

# =========================================================================================
# MODE=prepare
# =========================================================================================
tokenizer_vocab() { # prints model.vocab + added_tokens count, or fails
  python3 -I -c '
import json, sys
t = json.load(open(sys.argv[1], encoding="utf-8"))
print(len(t["model"]["vocab"]) + len(t.get("added_tokens") or []))
' "$1"
}

do_prepare() {
  echo "[prepare] 1. 21-04 prerequisite"
  local s="$PHASE21_DIR/21-04-SUMMARY.md"
  [ -f "$s" ] || { PREREQ_2104=missing; fail "21-04 summary missing ($s)"; }
  if grep -q '^STOP:' "$s"; then PREREQ_2104=stopped; fail "21-04 stopped"; fi
  grep -qE 'gate reachable|skipped: not needed' "$s" \
    || { PREREQ_2104=unresolved; fail "21-04 not resolved (no 'gate reachable' or 'skipped: not needed')"; }
  PREREQ_2104=$(grep -m1 -oE 'gate reachable: [0-9.]+ tok/s|gate reachable|skipped: not needed' "$s")
  echo "[prepare] 21-04: $PREREQ_2104"

  echo "[prepare] 2. size"
  [ -n "$EXPECTED_BYTES" ] || fail "EXPECTED_BYTES is required"
  local partial; partial=$(ls -a "$(dirname "$MODEL")" | grep -E '\.(part|incomplete|aria2)$' || true)
  if [ "$MODEL_BYTES" != "$EXPECTED_BYTES" ] || [ -n "$partial" ]; then
    fail "gate model incomplete ($MODEL_BYTES bytes, expected $EXPECTED_BYTES; partial siblings: ${partial:-none})"
  fi
  echo "[prepare] $MODEL_BYTES bytes, no partial siblings"

  echo "[prepare] 3. sha256"
  local expected="" actual="" mtime c_sha c_bytes c_mtime
  mtime=$(stat -f %m "$MODEL")
  if [ "${SKIP_SHA:-0}" = "1" ]; then
    SHA256_VERIFIED=unavailable; echo "[prepare] SKIP_SHA=1"
  else
    expected=$(curl -sf --max-time 30 "$HF_TREE" 2>/dev/null \
      | jq -r --arg f "$(basename "$MODEL")" '.[] | select(.path == $f) | .lfs.oid // empty' 2>/dev/null || true)
    if [ -f "$SHA_CACHE" ] && read -r c_sha c_bytes c_mtime < "$SHA_CACHE" \
        && [ "$c_bytes" = "$MODEL_BYTES" ] && [ "$c_mtime" = "$mtime" ]; then
      actual="$c_sha"; echo "[prepare] sha256 from cache $SHA_CACHE"
    else
      echo "[prepare] hashing $MODEL_BYTES bytes (shasum -a 256)..."
      actual=$(shasum -a 256 "$MODEL" | awk '{ print $1 }')
    fi
    SHA256_VALUE="$actual"
    if [ -z "$expected" ]; then
      SHA256_VERIFIED=unavailable; echo "[prepare] Hugging Face API unreachable: local sha256 $actual not verified"
    elif [ "$actual" = "$expected" ]; then
      SHA256_VERIFIED=yes
      echo "$actual $MODEL_BYTES $mtime" > "$SHA_CACHE"
    else
      SHA256_VERIFIED=mismatch
      fail "sha256 mismatch (local $actual, Hugging Face lfs.oid $expected)"
    fi
  fi
  echo "sha256_verified=$SHA256_VERIFIED"

  echo "[prepare] 4. GGUF arch"
  GGUF_META=$(gguf_meta "$MODEL") || fail "could not read the GGUF header"
  GGUF_ARCH=$(meta_get arch); BLOCK_COUNT=$(meta_get block_count)
  ROPE_FREQ_BASE=$(meta_get rope_freq_base); CONTEXT_LENGTH=$(meta_get context_length)
  BOS_ID=$(meta_get bos_token_id)
  [ "$GGUF_ARCH" = "qwen3moe" ] || fail "general.architecture=$GGUF_ARCH (expected qwen3moe)"
  [ -n "$BLOCK_COUNT" ] || fail "could not read qwen3moe.block_count"
  awk -v r="$ROPE_FREQ_BASE" 'BEGIN { exit !(r == 1000000) }' || warn "rope.freq_base=$ROPE_FREQ_BASE (1e6 expected for the base model)"
  [ "$CONTEXT_LENGTH" = "40960" ] || warn "context_length=$CONTEXT_LENGTH (40960 expected)"
  echo "[prepare] arch=$GGUF_ARCH block_count=$BLOCK_COUNT rope.freq_base=$ROPE_FREQ_BASE context_length=$CONTEXT_LENGTH bos=$BOS_ID"

  echo "[prepare] 5. tokenizer"
  local mdir; mdir=$(dirname "$MODEL")
  if [ ! -f "$mdir/tokenizer.json" ]; then
    local dl; dl=$(mktemp -d "${TMPDIR:-/tmp}/p21-05-tokenizer.XXXXXX")
    echo "[prepare] downloading tokenizer.json into new dir $dl"
    curl -fL --max-time 300 -o "$dl/tokenizer.json" "$HF_TOKENIZER_BASE/tokenizer.json" || fail "tokenizer.json download failed"
    curl -fL --max-time 300 -o "$dl/tokenizer_config.json" "$HF_TOKENIZER_BASE/tokenizer_config.json" \
      || warn "tokenizer_config.json download failed"
    local v; v=$(tokenizer_vocab "$dl/tokenizer.json") || fail "downloaded tokenizer.json is not valid JSON"
    [ "$v" -ge 150000 ] && [ "$v" -le 153000 ] || fail "downloaded tokenizer.json has $v entries (~151k expected)"
    cp "$dl/tokenizer.json" "$mdir/tokenizer.json"
    [ -f "$dl/tokenizer_config.json" ] && [ ! -f "$mdir/tokenizer_config.json" ] && cp "$dl/tokenizer_config.json" "$mdir/"
  fi
  TOKENIZER_VOCAB=$(tokenizer_vocab "$mdir/tokenizer.json") || fail "tokenizer.json next to the model is not valid JSON"
  [ "$TOKENIZER_VOCAB" -ge 150000 ] && [ "$TOKENIZER_VOCAB" -le 153000 ] \
    || fail "tokenizer.json has $TOKENIZER_VOCAB entries (~151k expected)"
  # Ids vs llama-tokenize need our tokenizer at runtime: MODE=gate checks them through /v1/tokenize.
  TOKENIZER_CHECK=skipped
  echo "[prepare] tokenizer.json: $TOKENIZER_VOCAB entries"
  if [ "${#FAILS[@]}" -eq 0 ]; then PREP_RESULT=PASS; else PREP_RESULT=FAIL; fi
}

# =========================================================================================
# MODE=bench (21-01b)
# =========================================================================================
bench_main() {
  quiet_check preflight
  GGUF_META=$(gguf_meta "$MODEL") || fail "could not read the GGUF header"
  BLOCK_COUNT=$(meta_get block_count)
  [ -n "$BLOCK_COUNT" ] || fail "could not read <arch>.block_count from the GGUF header"
  echo "[gguf] block_count=$BLOCK_COUNT"

  if [ "${SKIP_BUILD:-0}" != "1" ]; then
    cargo build --release --locked -p crabinfer-cli
  fi
  [ -x "$BIN" ] || fail "binary not found: $BIN"

  start_server
  if [ "$REQ_EXECUTOR" = "grouped" ]; then EXECUTOR="Grouped"; else EXECUTOR="IndexedGguf"; fi
  layer_check "$EXECUTOR"

  printf '%s' "$SHORT_PROMPT" > "$LOG_DIR/prompt-short.txt"
  build_long_prompt 1000 "$LOG_DIR/prompt-1k.txt"
  warmup 32 bench

  timed_runs short "$LOG_DIR/prompt-short.txt"
  TOK_S_SHORT_MEDIAN="$R_MEDIAN"; TOK_S_SHORT_RUNS="$R_RUNS"; ITL_TOK_S_SHORT="$R_ITL"; TTFT_SHORT_MS="$R_TTFT"
  timed_runs 1k "$LOG_DIR/prompt-1k.txt"
  TOK_S_1K_MEDIAN="$R_MEDIAN"; TOK_S_1K_RUNS="$R_RUNS"; ITL_TOK_S_1K="$R_ITL"; TTFT_1K_MS="$R_TTFT"; PROMPT_TOKENS_1K="$R_PTOK"
  timing_fallback
  [ -n "$TOK_S_SHORT_MEDIAN" ] || soft_fail "no short-context timing"
  [ -n "$TOK_S_1K_MEDIAN" ] || soft_fail "no 1k-context timing"
  [ "$TIMING_MISMATCH" = "0" ] || soft_fail "SSE and ITL timings differ by more than 10%"

  read_moe_metrics
  metrics_checks "$EXECUTOR"

  local ours
  ours=$(raw_completion "$SHORT_PROMPT" 32)
  printf '%s' "$ours" > "$LOG_DIR/ours-completion.txt"
  stop_server
  if [ "${SKIP_LLAMA:-0}" = "1" ]; then
    LLAMA_MATCH="skipped"; soft_fail "llama.cpp sanity skipped (SKIP_LLAMA=1)"
  elif ! command -v llama-simple >/dev/null; then
    LLAMA_MATCH="missing"; soft_fail "llama-simple not installed (brew install llama.cpp)"
  else
    llama-simple -m "$MODEL" -n 32 "$SHORT_PROMPT" >"$LOG_DIR/llama-simple.out" 2>"$LOG_DIR/llama-simple.err" \
      || soft_fail "llama-simple failed (see $LOG_DIR/llama-simple.err)"
    LLAMA_MATCH=$(llama_compare "$SHORT_PROMPT" "$LOG_DIR/ours-completion.txt" "$LOG_DIR/llama-simple.out" "$LOG_DIR/llama-completion.txt" | sed -n 's/^chars=//p')
    echo "[llama] crabinfer: $(tr '\n' ' ' < "$LOG_DIR/ours-completion.txt" | cut -c1-160)"
    echo "[llama] llama.cpp: $(tr '\n' ' ' < "$LOG_DIR/llama-completion.txt" | cut -c1-160)"
    [ "$LLAMA_MATCH" -ge 16 ] 2>/dev/null || soft_fail "llama_prefix_match_chars=$LLAMA_MATCH (< 16: loader mapping suspect)"
  fi

  emit_summary
  [ "${#FAILS[@]}" -eq 0 ]
}

timing_fallback() {
  if [ "$TIMING_METHOD" = "sse+two-request-delta" ]; then
    echo "[timing] ITL histogram did not move per token; using the two-request delta"
    ITL_TOK_S_SHORT=$(two_request_delta)
    [ -n "$ITL_TOK_S_SHORT" ] || soft_fail "two-request delta failed"
    if [ -n "$ITL_TOK_S_SHORT" ] && awk -v a="$TOK_S_SHORT_MEDIAN" -v b="$ITL_TOK_S_SHORT" \
        'BEGIN { r = (a - b) / b; if (r < 0) r = -r; exit !(r > 0.10) }'; then
      TIMING_MISMATCH=1
    fi
  fi
}

metrics_checks() { # metrics_checks <executor>
  [ "${NONFINITE:-x}" = "0" ] || soft_fail "crabinfer_moe_nonfinite_total=$NONFINITE (expected 0)"
  if [ "$1" = "IndexedGguf" ]; then
    [ "${HOST_SYNCS:-x}" = "0" ] || soft_fail "crabinfer_moe_host_syncs_total=$HOST_SYNCS (expected 0 with IndexedGguf)"
    [ "${INDEXED_CALLS:-0}" -gt 0 ] 2>/dev/null || soft_fail "executor_calls{indexed_gguf}=$INDEXED_CALLS (expected > 0)"
  else
    [ "${HOST_SYNCS:-0}" -gt 0 ] 2>/dev/null || soft_fail "grouped control: host_syncs_total=$HOST_SYNCS (expected > 0)"
  fi
}

raw_completion() { # raw_completion <prompt> <max_tokens>: greedy text from /v1/completions
  jq -nc --arg m "$MODEL_ID" --arg p "$1" --argjson n "$2" '{model:$m,prompt:$p,temperature:0,max_tokens:$n}' \
    | curl -sf --max-time 600 "$BASE/v1/completions" -H 'content-type: application/json' -d @- \
    | jq -j '.choices[0].text'
}

# llama_compare <prompt> <ours file> <llama-simple stdout> <theirs out file>: chars=<common prefix>
llama_compare() {
  python3 -I -c '
import sys
prompt = sys.argv[1]
ours = open(sys.argv[2], encoding="utf-8").read()
out = open(sys.argv[3], encoding="utf-8", errors="replace").read()
i = out.find(prompt)
theirs = out[i + len(prompt):] if i >= 0 else out
if theirs.endswith("\n") and not ours.endswith("\n"):
    theirs = theirs[:-1]  # llama-simple ends its output with a newline
n = 0
for a, b in zip(ours, theirs):
    if a != b:
        break
    n += 1
open(sys.argv[4], "w", encoding="utf-8").write(theirs)
print("chars=%d" % n)
' "$@"
}

llama_ids() { # llama_ids <file>: token ids (JSON list, no spaces) of the file's text via llama-tokenize
  llama-tokenize -m "$MODEL" -f "$1" --ids --log-disable 2>/dev/null | tail -1 | tr -d ' '
}

# =========================================================================================
# MODE=gate (21-05)
# =========================================================================================
gate_main() {
  do_prepare
  [ "$PREP_RESULT" = "PASS" ] || fail "prepare failed"
  echo "[gate] host: $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB; $(bg_state); load $(loadavg1)"
  [ -z "${CANDLE_METAL_COMPUTE_PER_BUFFER:-}" ] || echo "[gate] CANDLE_METAL_COMPUTE_PER_BUFFER=$CANDLE_METAL_COMPUTE_PER_BUFFER"

  # --- pre-gate regression (correctness, not timing) ---
  if [ "${SKIP_PREGATE:-0}" = "1" ]; then
    PREGATE=skipped; warn "pre-gate regression skipped (SKIP_PREGATE=1)"
  else
    quiet_check pregate 0
    echo "[pregate] cargo test --workspace --locked"
    cargo test --workspace --locked >"$LOG_DIR/pregate-workspace.txt" 2>&1 \
      || { tail -30 "$LOG_DIR/pregate-workspace.txt"; fail "pre-gate: cargo test --workspace --locked failed ($LOG_DIR/pregate-workspace.txt)"; }
    local ws; ws=$(awk '/^test result:/ { p += $4; f += $6; i += $8 } END { printf "%d passed, %d failed, %d ignored", p, f, i }' "$LOG_DIR/pregate-workspace.txt")
    echo "[pregate] workspace: $ws"
    quiet_check pregate-metal 0
    echo "[pregate] scripts/metal-local.sh"
    bash scripts/metal-local.sh >"$LOG_DIR/pregate-metal-local.txt" 2>&1 \
      || { tail -30 "$LOG_DIR/pregate-metal-local.txt"; fail "pre-gate: scripts/metal-local.sh failed ($LOG_DIR/pregate-metal-local.txt)"; }
    local ml; ml=$(awk '/^test result:/ { p += $4; f += $6 } END { printf "%d passed, %d failed", p, f }' "$LOG_DIR/pregate-metal-local.txt")
    echo "[pregate] metal-local: $ml"
    bash scripts/check-candle-pin.sh >"$LOG_DIR/pregate-candle-pin.txt" 2>&1 \
      || { cat "$LOG_DIR/pregate-candle-pin.txt"; fail "pre-gate: scripts/check-candle-pin.sh failed"; }
    PREGATE="pass (workspace: $ws; metal-local: $ml; candle pin ok)"
  fi

  # --- builds (before any timed arm) ---
  if [ "${SKIP_BUILD:-0}" != "1" ]; then
    cargo build --release --locked -p crabinfer-cli
  fi
  [ -x "$BIN" ] || fail "binary not found: $BIN"
  cargo test -p crabinfer-core --release --features metal,providers --locked --lib --no-run >"$LOG_DIR/arm-r-build.txt" 2>&1 \
    || { tail -30 "$LOG_DIR/arm-r-build.txt"; fail "Arm R: release test build failed"; }

  # --- Arm R: in-process IndexedGguf vs Grouped ---
  quiet_check arm-r 0
  echo "[arm R] real_qwen3moe_30b_indexed_vs_grouped (two copies on Metal)"
  local rc=0
  CRABINFER_TEST_MODEL="$MODEL" cargo test -p crabinfer-core --release --features metal,providers --locked --lib \
    real_qwen3moe_30b_indexed_vs_grouped -- --ignored --nocapture --test-threads=1 >"$LOG_DIR/arm-r.txt" 2>&1 || rc=$?
  rkv() { sed -n "s/^$1=//p" "$LOG_DIR/arm-r.txt" | tail -1; }
  AGREE_AB=$(rkv agree_ab_tokens); NEAR_TIES=$(rkv near_ties); MAX_DLP=$(rkv max_abs_dlogprob)
  MIN_GAP=$(rkv min_top2_gap); FIRST_DIV=$(rkv first_div)
  REF_SYNCS_A=$(rkv ref_host_syncs_indexed); REF_SYNCS_B=$(rkv ref_host_syncs_grouped)
  if [ "$rc" = "0" ] && grep -q "test result: ok. 1 passed" "$LOG_DIR/arm-r.txt" && [ -n "$AGREE_AB" ]; then
    REF_RESULT=PASS
  else
    REF_RESULT=FAIL
    grep -E "panicked|assert" "$LOG_DIR/arm-r.txt" | head -5 || true
    soft_fail "Arm R: real_qwen3moe_30b_indexed_vs_grouped failed (rc=$rc; $LOG_DIR/arm-r.txt)"
  fi
  echo "[arm R] ref_result=$REF_RESULT agree=$AGREE_AB near_ties=$NEAR_TIES max_abs_dlogprob=$MAX_DLP min_top2_gap=$MIN_GAP first_div=$FIRST_DIV"

  # --- Arm A: IndexedGguf server (Auto) ---
  SERVER_LOG="$LOG_DIR/server-a.log"
  quiet_check arm-a-start 0
  start_server ""
  EXECUTOR="IndexedGguf"
  layer_check IndexedGguf
  local a_indexed="$LAYERS_INDEXED" a_grouped="$LAYERS_GROUPED"

  printf '%s' "$SHORT_PROMPT" > "$LOG_DIR/prompt-short.txt"
  build_long_prompt 1000 "$LOG_DIR/prompt-1k.txt"
  build_long_prompt 4000 "$LOG_DIR/prompt-4k.txt"

  # Token ids of the raw gate prompts: ours (/v1/tokenize) vs llama-tokenize, BOS stripped.
  TOKENIZER_CHECK=ok
  local i p ours theirs
  for i in 0 1 2; do
    p="${GATE_PROMPTS[$i]}"
    printf '%s' "$p" > "$LOG_DIR/gate-prompt-$i.txt"
    ours=$(jq -nc --arg m "$MODEL_ID" --arg p "$p" '{model:$m,prompt:$p}' \
      | curl -sf "$BASE/v1/tokenize" -H 'content-type: application/json' -d @- | jq -c '.tokens')
    theirs=$(llama_ids "$LOG_DIR/gate-prompt-$i.txt")
    if python3 -I -c '
import json, sys
bos = sys.argv[3]
def strip(s):
    v = json.loads(s)
    return v[1:] if v and bos and str(v[0]) == bos else v
sys.exit(0 if strip(sys.argv[1]) == strip(sys.argv[2]) else 1)' "$ours" "$theirs" "${BOS_ID:-}"; then
      echo "[tokenizer] prompt $i ids match: $ours"
    else
      TOKENIZER_CHECK=mismatch
      soft_fail "tokenizer ids differ on prompt $i: ours $ours, llama-tokenize $theirs"
    fi
  done

  warmup 32 a
  timed_runs short "$LOG_DIR/prompt-short.txt"
  TOK_S_SHORT_MEDIAN="$R_MEDIAN"; TOK_S_SHORT_RUNS="$R_RUNS"; ITL_TOK_S_SHORT="$R_ITL"; TTFT_SHORT_MS="$R_TTFT"
  timed_runs 1k "$LOG_DIR/prompt-1k.txt"
  TOK_S_1K_MEDIAN="$R_MEDIAN"; TOK_S_1K_RUNS="$R_RUNS"; ITL_TOK_S_1K="$R_ITL"; TTFT_1K_MS="$R_TTFT"; PROMPT_TOKENS_1K="$R_PTOK"
  timed_runs 4k "$LOG_DIR/prompt-4k.txt"
  TOK_S_4K_MEDIAN="$R_MEDIAN"; TOK_S_4K_RUNS="$R_RUNS"; ITL_TOK_S_4K="$R_ITL"; TTFT_4K_MS="$R_TTFT"; PROMPT_TOKENS_4K="$R_PTOK"
  timing_fallback
  [ -n "$TOK_S_SHORT_MEDIAN" ] || soft_fail "no short-context timing"
  [ -n "$TOK_S_1K_MEDIAN" ] || soft_fail "no 1k-context timing"
  [ -n "$TOK_S_4K_MEDIAN" ] || soft_fail "no 4k-context timing"
  [ "$TIMING_MISMATCH" = "0" ] || soft_fail "SSE and ITL timings differ by more than 10%"

  for i in 0 1 2; do
    raw_completion "${GATE_PROMPTS[$i]}" 64 > "$LOG_DIR/ours-p$i.txt" || soft_fail "raw completion $i failed"
    echo "[arm A] raw p$i: $(tr '\n' ' ' < "$LOG_DIR/ours-p$i.txt" | cut -c1-120)"
  done
  read_moe_metrics
  metrics_checks IndexedGguf
  local a_syncs="$HOST_SYNCS" a_nonfinite="$NONFINITE" a_indexed_calls="$INDEXED_CALLS" a_grouped_calls="$GROUPED_CALLS"
  local a_steps="$MOE_STEPS" a_gpu="$GPU_ALLOCATED"
  stop_server

  # --- Arm B: Grouped control server ---
  SERVER_LOG="$LOG_DIR/server-b.log"
  quiet_check arm-b 0
  start_server grouped
  layer_check Grouped
  GROUPED_LAYERS="$LAYERS_GROUPED"
  warmup 16 b
  quiet_check arm-b-run 0
  local mb0 mb1 js sy0 sy1 st0 st1
  mb0=$(metrics_snapshot)
  js=$(python3 -I -c "$STREAM_PY" "$BASE" "$MODEL_ID" "$GEN_TOKENS" "$LOG_DIR/prompt-short.txt") || soft_fail "Arm B request failed"
  mb1=$(metrics_snapshot)
  echo "${js:-{\}}" > "$LOG_DIR/arm-b-run.json"
  sy0=$(echo "$mb0" | metric_raw crabinfer_moe_host_syncs_total); sy1=$(echo "$mb1" | metric_raw crabinfer_moe_host_syncs_total)
  st0=$(echo "$mb0" | metric_raw crabinfer_moe_steps_total); st1=$(echo "$mb1" | metric_raw crabinfer_moe_steps_total)
  SYNCS_PER_STEP_GROUPED=$(awk -v a="$sy0" -v b="$sy1" -v c="$st0" -v d="$st1" 'BEGIN { if (d > c) printf "%.2f", (b - a) / (d - c) }')
  TOK_S_GROUPED=$(echo "${js:-{\}}" | jq -r '.decode_tok_s // empty')
  GROUPED_HOST_SYNCS="$sy1"
  GROUPED_NONFINITE=$(echo "$mb1" | metric_raw crabinfer_moe_nonfinite_total)
  echo "[arm B] grouped layers=$GROUPED_LAYERS host_syncs_total=$sy1 (delta $((sy1 - sy0)) over $((st1 - st0)) MoE steps) syncs/step=$SYNCS_PER_STEP_GROUPED tok_s=$TOK_S_GROUPED nonfinite=$GROUPED_NONFINITE"
  [ "${GROUPED_HOST_SYNCS:-0}" -gt 0 ] 2>/dev/null || soft_fail "grouped control: host_syncs_total=$GROUPED_HOST_SYNCS (expected > 0)"
  [ "${GROUPED_NONFINITE:-x}" = "0" ] || soft_fail "grouped control: nonfinite=$GROUPED_NONFINITE"
  stop_server

  # Arm A values are the reported ones.
  LAYERS_INDEXED="$a_indexed"; LAYERS_GROUPED="$a_grouped"; HOST_SYNCS="$a_syncs"; NONFINITE="$a_nonfinite"
  INDEXED_CALLS="$a_indexed_calls"; GROUPED_CALLS="$a_grouped_calls"; MOE_STEPS="$a_steps"; GPU_ALLOCATED="$a_gpu"

  # --- Arm C: llama.cpp (our server is stopped) ---
  if [ "${SKIP_LLAMA:-0}" = "1" ] || ! command -v llama-simple >/dev/null; then
    FIRST_DIV_LLAMA=skipped; LLAMA_BENCH_TG128=skipped; warn "llama.cpp arm skipped"
  else
    local parts=() chars tok_o tok_t ntok
    for i in 0 1 2; do
      p="${GATE_PROMPTS[$i]}"
      quiet_check "arm-c-simple$i" 0
      llama-simple -m "$MODEL" -n 64 "$p" >"$LOG_DIR/llama-simple-p$i.out" 2>"$LOG_DIR/llama-simple-p$i.err" \
        || soft_fail "llama-simple failed on prompt $i ($LOG_DIR/llama-simple-p$i.err)"
      chars=$(llama_compare "$p" "$LOG_DIR/ours-p$i.txt" "$LOG_DIR/llama-simple-p$i.out" "$LOG_DIR/llama-p$i.txt" | sed -n 's/^chars=//p')
      # Token divergence: re-tokenize prompt + text on both sides, drop the prompt ids, common prefix.
      { printf '%s' "$p"; cat "$LOG_DIR/ours-p$i.txt"; } > "$LOG_DIR/ours-full-p$i.txt"
      { printf '%s' "$p"; cat "$LOG_DIR/llama-p$i.txt"; } > "$LOG_DIR/llama-full-p$i.txt"
      tok_o=$(llama_ids "$LOG_DIR/ours-full-p$i.txt"); tok_t=$(llama_ids "$LOG_DIR/llama-full-p$i.txt")
      ntok=$(python3 -I -c '
import json, sys
a, b, p = json.loads(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3])
a, b = a[len(p):], b[len(p):]
n = 0
for x, y in zip(a, b):
    if x != y:
        break
    n += 1
print("%d/%d" % (n, min(len(a), len(b))))' "$tok_o" "$tok_t" "$(llama_ids "$LOG_DIR/gate-prompt-$i.txt")")
      echo "[arm C] p$i first divergence: chars=$chars tokens=$ntok"
      echo "    crabinfer: $(tr '\n' ' ' < "$LOG_DIR/ours-p$i.txt" | cut -c1-160)"
      echo "    llama.cpp: $(tr '\n' ' ' < "$LOG_DIR/llama-p$i.txt" | cut -c1-160)"
      parts+=("p$i:chars=$chars,tokens=$ntok")
      [ "${ntok%%/*}" -ge 16 ] 2>/dev/null || warn "llama.cpp divergence on prompt $i before 16 tokens ($ntok)"
    done
    FIRST_DIV_LLAMA=$(IFS=';'; echo "${parts[*]}")
    if command -v llama-bench >/dev/null; then
      quiet_check arm-c-bench 0
      local lb0 lb1; lb0=$(loadavg1)
      llama-bench -m "$MODEL" -p 512 -n 128 -r 3 -ngl 99 -o json >"$LOG_DIR/llama-bench.json" 2>"$LOG_DIR/llama-bench.err" \
        || warn "llama-bench failed ($LOG_DIR/llama-bench.err)"
      lb1=$(loadavg1)
      LLAMA_BENCH_TG128=$(jq -r '.[] | select(.n_gen == 128 and .n_prompt == 0) | .avg_ts' "$LOG_DIR/llama-bench.json" 2>/dev/null | head -1 | awk '{ printf "%.2f", $1 }')
      LLAMA_BENCH_PP512=$(jq -r '.[] | select(.n_prompt == 512 and .n_gen == 0) | .avg_ts' "$LOG_DIR/llama-bench.json" 2>/dev/null | head -1 | awk '{ printf "%.2f", $1 }')
      echo "[arm C] llama-bench tg128=$LLAMA_BENCH_TG128 pp512=$LLAMA_BENCH_PP512 (load $lb0 -> $lb1)"
      RUN_LOG+=("llama-bench tg128=$LLAMA_BENCH_TG128 pp512=$LLAMA_BENCH_PP512 load_start=$lb0 load_end=$lb1 $(bg_state)")
    fi
  fi

  # --- optional MLX reference ---
  if [ -n "${MLX_VENV:-}" ] && [ -x "$MLX_VENV/bin/mlx_lm.generate" ]; then
    quiet_check mlx 0
    HF_HUB_OFFLINE=1 "$MLX_VENV/bin/mlx_lm.generate" --model "$MLX_MODEL" --prompt "$SHORT_PROMPT" \
      --max-tokens 256 --temp 0 >"$LOG_DIR/mlx.txt" 2>&1 || warn "mlx_lm.generate failed ($LOG_DIR/mlx.txt)"
    MLX_TOK_S=$(grep -m1 -oE 'Generation: [0-9]+ tokens, [0-9.]+ tokens-per-sec' "$LOG_DIR/mlx.txt" | awk '{ print $4 }')
    echo "[mlx] $MLX_MODEL decode $MLX_TOK_S tok/s"
  else
    MLX_TOK_S=skipped
  fi

  # --- verdict ---
  local reasons=()
  [ "$REF_RESULT" = "PASS" ] || reasons+=("reference agreement failed (agree_ab_tokens=$AGREE_AB, first_div=$FIRST_DIV)")
  if [ -z "$TOK_S_SHORT_MEDIAN" ] || ! awk -v a="$TOK_S_SHORT_MEDIAN" 'BEGIN { exit !(a >= 40) }'; then
    reasons+=("tok_s_short_median=${TOK_S_SHORT_MEDIAN:-none} < 40")
  fi
  [ "$CONTENDED" = "0" ] || reasons+=("contended=1")
  [ "$TIMING_MISMATCH" = "0" ] || reasons+=("timing_mismatch=1")
  [ "${HOST_SYNCS:-x}" = "0" ] || reasons+=("IndexedGguf host_syncs_total=$HOST_SYNCS")
  [ "${GROUPED_HOST_SYNCS:-0}" -gt 0 ] 2>/dev/null || reasons+=("Grouped host_syncs_total=$GROUPED_HOST_SYNCS")
  [ "${NONFINITE:-x}" = "0" ] && [ "${GROUPED_NONFINITE:-x}" = "0" ] || reasons+=("nonfinite A=$NONFINITE B=$GROUPED_NONFINITE")
  [ "${#FAILS[@]}" -eq 0 ] || reasons+=("${#FAILS[@]} failure line(s)")
  if [ "${#reasons[@]}" -eq 0 ]; then
    VERDICT=PASS
  else
    VERDICT=FAIL; VERDICT_REASON=$(IFS=';'; echo "${reasons[*]}")
  fi
  emit_summary
  [ "$VERDICT" = "PASS" ]
}

case "$MODE" in
  prepare)
    do_prepare
    emit_summary
    [ "$PREP_RESULT" = "PASS" ]
    ;;
  bench) bench_main ;;
  gate) gate_main ;;
esac
