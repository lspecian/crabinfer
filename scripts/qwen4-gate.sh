#!/usr/bin/env bash
# Phase 23 gate for Qwen4-35B-A3B (bartowski Q4_K_M) on the M4 Max (23-14, QWN4-06).
#
# LOCAL ONLY: needs a real Apple GPU, the 37 GB gate GGUF, its mmproj, the llama.cpp references
# (scripts/qwen4-ref.sh) and Homebrew llama.cpp. Never referenced from CI or scripts/metal-local.sh.
#
# MODE=prepare (no GPU): model files (MODE=verify scripts/qwen4-model.sh: sizes + sha256 of GGUF,
#   mmproj, tokenizer.json), references (MODE=check scripts/qwen4-ref.sh: present, llama.cpp build ==
#   README), GGUF header (arch=qwen4exp, block_count=41, nextn_predict_layers=1), release build of
#   crabinfer (unless SKIP_BUILD=1), and the real-model tests built without running (--no-run).
#   Last summary line prepare=PASS|FAIL.
#
# MODE=gate: prepare, then strictly sequential arms (this script never has two GPU users at once):
#   0. git_sha (-dirty if the tree is dirty), candle pin (scripts/check-candle-pin.sh), machine.
#   1. Pre-gate regression: cpu-only core lib, server lib, scripts/metal-local.sh.
#   2. Arm R: cargo test real_qwen4 (23-07 per-layer + greedy + long-context vs llama.cpp, 23-11 mmproj).
#   3. Arm S: crabinfer serve --model --max-model-len (no --serving): load_s, RSS, /v1/tokenize ids vs
#      golden prompts.json, /metrics 1/0/0, decode tok/s at short / ~1k / ~4k (median of RUNS, SSE
#      timing cross-checked with the ITL histogram), TTFT and 4k prefill throughput.
#   4. Arm C: MODE=all scripts/qwen4-smoke.sh (refusals, chat, concurrency, shared prefix, CLI, images).
#   5. Arm L: llama-bench on the same file (our server stopped): pp512, tg128, tg128 @ d1024 / d4096.
#   6. verdict=PASS|FAIL. tok/s has no target in Phase 23: any recorded value passes.
#
# Quiet machine (copied from scripts/metal-moe-gate.sh): pgrep for other heavy jobs (BUSY_RE) that are
#   not this script's own processes AND 1-minute load average < LOAD_MAX. Timed arms wait up to
#   QUIET_WAIT (3600 s in gate mode); correctness arms wait up to CHECK_WAIT (300 s) and only record.
#   Once a timed check has given up (contended=1), later timed checks wait at most CONTENDED_WAIT.
#   Timed runs sample the load every second; a run whose load rose above LOAD_ABORT is discarded and
#   retried (up to 4*RUNS attempts). If fewer than RUNS clean runs remain, the median is taken over
#   every run and labelled tok_s_<ctx>_basis=contended. Nothing is ever killed except this script's
#   own children. The real-model lock (LOCK_DIR) is held from Arm R through Arm L.
#
# Env: MODE (prepare|gate), MODEL, MMPROJ (sibling mmproj-*.gguf), RUNS (3), GEN_TOKENS (256),
#      MAX_MODEL_LEN (8192), LOAD_MAX (8), LOAD_ABORT (12), QUIET_WAIT (3600 gate / 600 prepare),
#      CHECK_WAIT (300), CONTENDED_WAIT (120), OUT ($HOME/.crabinfer/qwen4-gate/<timestamp>),
#      SKIP_BUILD=1, SKIP_GGUF_SHA=1 (prepare: size-only for the GGUF), PORT (18494; OrbStack holds
#      18080), SMOKE_PORT (18490), BIN (target/release/crabinfer), READY_TIMEOUT (900),
#      LOCK_DIR (/private/tmp/claude-501/qwen4-real.lock; empty = no lock),
#      SKIP_PREGATE=1 / SKIP_ARMS=R,S,C,L (development only: skipped arms make the verdict FAIL).
# Output: progress lines, then a key=value summary block; last lines verdict=..., Phase 23 gate: ...
# bash 3.2 compatible (macOS /bin/bash).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-gate}"
MODEL="${MODEL:-$HOME/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/Qwen4-35B-A3B-Q4_K_M.gguf}"
MMPROJ="${MMPROJ:-$(dirname "$MODEL")/mmproj-Qwen4-35B-A3B-f16.gguf}"
RUNS="${RUNS:-3}"
GEN_TOKENS="${GEN_TOKENS:-256}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
LOAD_MAX="${LOAD_MAX:-8}"
LOAD_ABORT="${LOAD_ABORT:-12}"
if [ "$MODE" = "gate" ]; then QUIET_WAIT="${QUIET_WAIT:-3600}"; else QUIET_WAIT="${QUIET_WAIT:-600}"; fi
CHECK_WAIT="${CHECK_WAIT:-300}"
CONTENDED_WAIT="${CONTENDED_WAIT:-120}"
OUT="${OUT:-$HOME/.crabinfer/qwen4-gate/$(date +%Y%m%d-%H%M%S)}"
PORT="${PORT:-18494}"
SMOKE_PORT="${SMOKE_PORT:-18490}"
BIN="${BIN:-target/release/crabinfer}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
LOCK_DIR="${LOCK_DIR-/private/tmp/claude-501/qwen4-real.lock}"
GOLDEN=crabinfer-core/src/serving/testing/golden/qwen4
BASE="http://127.0.0.1:${PORT}"

mkdir -p "$OUT"
SERVER_LOG="$OUT/server.log"
echo "qwen4-gate: mode=$MODE model=$MODEL out=$OUT"

FAILS=(); WARNS=(); RUN_LOG=(); SUMMARY=()
CONTENDED=0
VERDICT=""; VERDICT_REASON=""
PREP_RESULT=""
# kv <key> <value>: record a summary line (printed again in the summary block)
kv() { SUMMARY+=("$1=$2"); echo "$1=$2"; }
soft_fail() { echo "FAIL: $*"; FAILS+=("$*"); }
warn() { echo "WARNING: $*"; WARNS+=("$*"); }

emit_summary() {
  echo
  echo "=== qwen4-gate summary ==="
  echo "mode=$MODE"
  echo "model=$MODEL"
  echo "out=$OUT"
  local s
  for s in "${SUMMARY[@]:-}"; do [ -n "$s" ] && echo "$s"; done
  if [ "$MODE" = "gate" ]; then
    echo "contended=$CONTENDED"
    for s in "${RUN_LOG[@]:-}"; do [ -n "$s" ] && echo "run=$s"; done
  fi
  for s in "${WARNS[@]:-}"; do [ -n "$s" ] && echo "warning=$s"; done
  for s in "${FAILS[@]:-}"; do [ -n "$s" ] && echo "failure=$s"; done
  if [ "$MODE" = "prepare" ]; then
    echo "prepare=${PREP_RESULT:-FAIL}"
  else
    echo "verdict=${VERDICT:-FAIL}"
    [ -z "$VERDICT_REASON" ] || echo "verdict_reason=$VERDICT_REASON"
    if [ "${VERDICT:-FAIL}" = "PASS" ]; then echo "Phase 23 gate: PASS"
    else echo "Phase 23 gate: FAIL (${VERDICT_REASON:-aborted})"; fi
  fi
}

# Hard stop: print what we have and exit 1.
abort() {
  echo "ABORT: $*"; FAILS+=("$*")
  [ "$MODE" = "gate" ] && { VERDICT=FAIL; VERDICT_REASON="aborted: $*"; }
  [ "$MODE" = "prepare" ] && PREP_RESULT=FAIL
  emit_summary; exit 1
}

case "$MODE" in prepare|gate) ;; *) echo "MODE=$MODE unknown (prepare|gate)"; exit 2 ;; esac
command -v jq >/dev/null || abort "jq is required"
command -v python3 >/dev/null || abort "python3 is required"
[ -f "$MODEL" ] || abort "model not found: $MODEL"

# --- process management: stop only what this script started ---------------------------------
PIDS=()
SERVER_PID=""
HAVE_LOCK=0
cleanup() {
  local p
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && wait "$p" 2>/dev/null || true; done
  if [ "$HAVE_LOCK" = "1" ]; then rmdir "$LOCK_DIR" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'echo "qwen4-gate: interrupted"; exit 130' INT TERM

take_lock() {
  [ -n "$LOCK_DIR" ] || return 0
  [ "$HAVE_LOCK" = "1" ] && return 0
  local t=0
  until mkdir "$LOCK_DIR" 2>/dev/null; do
    [ "$t" -ge 7200 ] && abort "real-model lock $LOCK_DIR held for 2 h"
    [ $((t % 300)) -eq 0 ] && echo "[lock] waiting for $LOCK_DIR"
    sleep 5; t=$((t + 5))
  done
  HAVE_LOCK=1
  echo "[lock] took $LOCK_DIR"
}
release_lock() {
  if [ "$HAVE_LOCK" = "1" ]; then rmdir "$LOCK_DIR" 2>/dev/null || true; HAVE_LOCK=0; echo "[lock] released $LOCK_DIR"; fi
}

# --- quiet machine check (from scripts/metal-moe-gate.sh) -------------------------------------
BUSY_RE='cargo (test|build|bench|run)|rustc|metal-|crabinfer serve|crabinfer-server|verify_spec|llama-(bench|cli|simple|server|eval-callback|mtmd-cli)|mlx_lm|kv_quality|target/(debug|release)/deps/crabinfer|xcodebuild'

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
  local s
  for s in "${PIDS[@]:-}"; do [ -n "$s" ] && echo "$s"; done
}

busy_list() {
  local own; own=" $(own_pids | tr '\n' ' ') "
  pgrep -fl -- "$BUSY_RE" 2>/dev/null | while read -r pid rest; do
    case "$pid" in ''|*[!0-9]*) continue ;; esac   # continuation lines of multi-line command lines
    case "$own" in *" $pid "*) continue ;; esac
    case "$rest" in pgrep*|*qwen4-gate*) continue ;; esac
    echo "$pid $rest" | cut -c1-160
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

# quiet_check <label> [strict=1]: wait until no foreign busy process AND load < LOAD_MAX.
# strict=1 (timed arms): up to QUIET_WAIT (CONTENDED_WAIT once contended); giving up sets contended=1.
# strict=0 (correctness arms): up to CHECK_WAIT, record only. Sets QUIET_OK.
QUIET_OK=1
quiet_check() {
  local label="$1" strict="${2:-1}" waited=0 busy load limit
  if [ "$strict" = "1" ]; then
    limit="$QUIET_WAIT"; [ "$CONTENDED" = "1" ] && limit="$CONTENDED_WAIT"
  else
    limit="$CHECK_WAIT"
  fi
  while :; do
    busy=$(busy_list); load=$(loadavg1)
    if [ -z "$busy" ] && lt "$load" "$LOAD_MAX"; then
      [ "$waited" -gt 0 ] && echo "[quiet:$label] quiet after ${waited}s (load $load)"
      QUIET_OK=1
      return 0
    fi
    if [ "$waited" -ge "$limit" ]; then
      echo "[quiet:$label] still busy after ${waited}s (load $load, max $LOAD_MAX, strict=$strict; $(bg_state)):"
      [ -z "$busy" ] || echo "$busy" | sed 's/^/    /' | head -8
      QUIET_OK=0
      if [ "$strict" = "1" ]; then CONTENDED=1; fi
      return 0
    fi
    if [ "$waited" -eq 0 ] || [ $((waited % 600)) -eq 0 ]; then
      echo "[quiet:$label] waiting (load $load, need < $LOAD_MAX; up to ${limit}s; $(bg_state)):"
      [ -z "$busy" ] || echo "$busy" | sed 's/^/    /' | head -8
    fi
    sleep 30; waited=$((waited + 30))
  done
}

# --- GGUF header metadata (stdlib only) -------------------------------------------------------
gguf_meta() { # prints arch=, block_count=, nextn_predict_layers=, context_length=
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
print("nextn_predict_layers=" + str(g("nextn_predict_layers")))
print("context_length=" + str(g("context_length")))
' "$1"
}
meta_get() { echo "$GGUF_META" | sed -n "s/^$1=//p"; }
kv_of() { sed -n "s/^$1=//p" "$2" | tail -1; }  # kv_of <key> <file>

# =========================================================================================
# MODE=prepare
# =========================================================================================
do_prepare() {
  local f0=${#FAILS[@]} out
  echo "[prepare] 1. model files (scripts/qwen4-model.sh MODE=verify)"
  out="$OUT/prepare-model.txt"
  if MODE=verify MODEL_DIR="$(dirname "$MODEL")" SKIP_GGUF_SHA="${SKIP_GGUF_SHA:-0}" bash scripts/qwen4-model.sh >"$out" 2>&1; then :; else
    cat "$out"; soft_fail "prepare: qwen4-model.sh verify failed ($out)"
  fi
  kv gguf_bytes "$(kv_of gguf_bytes "$out")"
  kv gguf_sha256 "$(kv_of gguf_sha256 "$out")"
  kv mmproj_bytes "$(kv_of mmproj_bytes "$out")"
  kv mmproj_sha256 "$(kv_of mmproj_sha256 "$out")"
  kv tokenizer_sha256 "$(kv_of tokenizer_sha256 "$out")"
  kv sha256_verified "$(kv_of sha256_verified "$out")"
  case "$(kv_of sha256_verified "$out")" in
    yes) ;;
    size-only) warn "SKIP_GGUF_SHA=1: GGUF checked by size only" ;;
    *) soft_fail "prepare: sha256_verified=$(kv_of sha256_verified "$out")" ;;
  esac
  [ -f "$MMPROJ" ] || soft_fail "prepare: mmproj not found: $MMPROJ"

  echo "[prepare] 2. llama.cpp references (scripts/qwen4-ref.sh MODE=check)"
  out="$OUT/prepare-ref.txt"
  if MODE=check MODEL="$MODEL" bash scripts/qwen4-ref.sh >"$out" 2>&1; then kv ref_check ok; else
    cat "$out"; kv ref_check fail; soft_fail "prepare: qwen4-ref.sh check failed ($out)"
  fi
  kv llama_build "$(kv_of llama_build "$out")"
  kv llama_build_match "$(kv_of build_match "$out")"
  kv long_tokens "$(kv_of long_tokens "$out")"
  command -v llama-bench >/dev/null || soft_fail "prepare: llama-bench not on PATH (brew install llama.cpp)"

  echo "[prepare] 3. GGUF header"
  GGUF_META=$(gguf_meta "$MODEL") || abort "could not read the GGUF header"
  kv gguf_arch "$(meta_get arch)"
  kv block_count "$(meta_get block_count)"
  kv nextn_predict_layers "$(meta_get nextn_predict_layers)"
  kv context_length "$(meta_get context_length)"
  [ "$(meta_get arch)" = "qwen4exp" ] || soft_fail "prepare: general.architecture=$(meta_get arch) (expected qwen4exp)"
  [ "$(meta_get block_count)" = "41" ] || soft_fail "prepare: block_count=$(meta_get block_count) (expected 41: 40 trunk + 1 MTP)"
  [ "$(meta_get nextn_predict_layers)" = "1" ] || soft_fail "prepare: nextn_predict_layers=$(meta_get nextn_predict_layers) (expected 1)"

  echo "[prepare] 4. builds"
  if [ "${SKIP_BUILD:-0}" != "1" ]; then
    if cargo build -p crabinfer-cli --release --locked >"$OUT/prepare-build.txt" 2>&1; then kv build ok; else
      tail -30 "$OUT/prepare-build.txt"; kv build fail; soft_fail "prepare: release build failed ($OUT/prepare-build.txt)"
    fi
  else
    kv build skipped
  fi
  [ -x "$BIN" ] || soft_fail "prepare: binary not found: $BIN"
  # The Arm R test binary (same profile and features as the gate command), built, not run.
  if cargo test -p crabinfer-core --features metal,providers --locked --lib --no-run >"$OUT/prepare-test-build.txt" 2>&1; then
    kv test_build ok
  else
    tail -30 "$OUT/prepare-test-build.txt"; kv test_build fail; soft_fail "prepare: real-model test build failed ($OUT/prepare-test-build.txt)"
  fi
  if [ "${#FAILS[@]}" -eq "$f0" ]; then PREP_RESULT=PASS; else PREP_RESULT=FAIL; fi
  kv prepare_result "$PREP_RESULT"
}

# =========================================================================================
# Arm S helpers: server, SSE timing, prompts
# =========================================================================================
port_busy() { curl -s -o /dev/null --max-time 2 "$BASE/"; }
metrics_snapshot() { curl -sf --max-time 10 "$BASE/metrics" || true; }
metric_raw() { awk -v n="$1" '$1 == n { print $2; exit }'; }
LOAD_S=""
start_server() { # no --serving and no other model flags: qwen4exp implies the serving engine
  port_busy && abort "port $PORT is already in use by another process (set PORT=...)"
  local t0; t0=$(python3 -I -c 'import time; print(time.time())')
  RUST_LOG=info "$BIN" serve --model "$MODEL" --max-model-len "$MAX_MODEL_LEN" --host 127.0.0.1 --port "$PORT" \
    >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  PIDS+=("$SERVER_PID")
  local t=0
  while [ "$t" -lt "$((READY_TIMEOUT * 4))" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -30 "$SERVER_LOG"; SERVER_PID=""; abort "server exited before ready ($SERVER_LOG)"
    fi
    if curl -sf -o /dev/null --max-time 2 "$BASE/ready"; then
      LOAD_S=$(python3 -I -c "import time; print(round(time.time() - $t0, 2))")
      MODEL_ID=$(curl -sf "$BASE/v1/models" | jq -r '.data[0].id')
      echo "[server] ready after ${LOAD_S}s (pid $SERVER_PID, model id $MODEL_ID)"
      return 0
    fi
    sleep 0.25; t=$((t + 1))
  done
  tail -30 "$SERVER_LOG"; abort "server not ready after ${READY_TIMEOUT}s"
}
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  local t=0
  while port_busy && [ "$t" -lt 40 ]; do sleep 0.5; t=$((t + 1)); done
}
rss_mb() { echo $(( $(ps -o rss= -p "$1" | tr -d ' ') / 1024 )); }

STREAM_PY='
import json, sys, time, urllib.request
base, body_file = sys.argv[1], sys.argv[2]
body = json.load(open(body_file, encoding="utf-8"))
body["stream"] = True
body["stream_options"] = {"include_usage": True}
req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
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
print(json.dumps({"n": n, "finish": finish,
    "usage_completion_tokens": usage.get("completion_tokens") if usage else None,
    "prompt_tokens": usage.get("prompt_tokens") if usage else None,
    "ttft_ms": round((times[0] - t0) * 1000, 1) if n else None,
    "decode_tok_s": round((n - 1) / (times[-1] - times[0]), 2) if n > 1 else None,
    "text": "".join(parts)}))
'

median() { tr ' ' '\n' | grep -v '^$' | sort -g | awk '{ a[NR] = $1 } END { if (NR == 0) print ""; else if (NR % 2) print a[(NR + 1) / 2]; else printf "%.2f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2 }'; }

# chat body: greedy, thinking off, the user text from a file
chat_body_file() { # chat_body_file <text file> <max_tokens> <out>
  jq -nc --arg m "$MODEL_ID" --rawfile u "$1" --argjson n "$2" \
    '{model:$m, temperature:0, max_tokens:$n, chat_template_kwargs:{enable_thinking:false},
      messages:[{role:"user",content:$u}]}' > "$3"
}
count_chat_tokens() { # /v1/tokenize of the file as one user message (template applied)
  jq -nc --arg m "$MODEL_ID" --rawfile c "$1" '{model:$m,messages:[{role:"user",content:$c}]}' \
    | curl -sf "$BASE/v1/tokenize" -H 'content-type: application/json' -d @- | jq -r '.count' || true
}

# build_ctx_prompt <source text file> <lo> <hi> <out>: the leading part of the source, cut at a
# paragraph or sentence boundary, whose chat token count (/v1/tokenize, template applied, with the
# continuation instruction) is closest to (lo+hi)/2. Binary search over the cut points (the count is
# monotonic in the prefix). Fails the arm if the closest count is outside [lo, hi].
INSTR="Continue the text above in several long paragraphs."
CUT_PY='
import re, sys
src, k, out, instr = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
t = open(src, encoding="utf-8").read().rstrip("\n")
cuts = sorted({m.end() for m in re.finditer(r"[.!?](?=\s)", t)} | {m.start() for m in re.finditer(r"\n\n", t)} | {len(t)})
if k < 0:
    print(len(cuts)); sys.exit(0)
open(out, "w", encoding="utf-8").write(t[: cuts[k]].rstrip() + "\n\n" + instr)
'
build_ctx_prompt() {
  local src="$1" lo="$2" hi="$3" out="$4" n lo_k hi_k mid c target best_k best_c d_lo d_hi c_lo
  target=$(( (lo + hi) / 2 ))
  n=$(python3 -I -c "$CUT_PY" "$src" -1 /dev/null "")
  # smallest k with count >= target
  lo_k=0; hi_k=$((n - 1))
  while [ "$lo_k" -lt "$hi_k" ]; do
    mid=$(( (lo_k + hi_k) / 2 ))
    python3 -I -c "$CUT_PY" "$src" "$mid" "$out.try" "$INSTR"
    c=$(count_chat_tokens "$out.try"); [ -n "$c" ] || abort "tokenize failed while building $out"
    if [ "$c" -lt "$target" ]; then lo_k=$((mid + 1)); else hi_k=$mid; fi
  done
  python3 -I -c "$CUT_PY" "$src" "$lo_k" "$out.try" "$INSTR"; c=$(count_chat_tokens "$out.try")
  best_k=$lo_k; best_c=$c; cp "$out.try" "$out"
  if [ "$lo_k" -gt 0 ]; then
    python3 -I -c "$CUT_PY" "$src" "$((lo_k - 1))" "$out.try" "$INSTR"; c_lo=$(count_chat_tokens "$out.try")
    d_hi=$(( best_c > target ? best_c - target : target - best_c )); d_lo=$(( target - c_lo ))
    if [ "$d_lo" -lt "$d_hi" ]; then best_k=$((lo_k - 1)); best_c=$c_lo; cp "$out.try" "$out"; fi
  fi
  rm -f "$out.try"
  echo "[prompt] $(basename "$out"): cut $best_k of $n boundaries -> $best_c chat tokens (range $lo-$hi)"
  BUILT_TOKENS="$best_c"
  if [ "$best_c" -lt "$lo" ] || [ "$best_c" -gt "$hi" ]; then
    soft_fail "prompt $(basename "$out"): $best_c tokens outside $lo-$hi"
    return 1
  fi
  return 0
}

# timed_runs <label> <body file>: RUNS streamed requests; sets R_MEDIAN R_RUNS R_ITL R_TTFT R_PTOK R_BASIS.
timed_runs() {
  local label="$1" bf="$2" clean=0 attempt=0 max_attempts=$((RUNS * 4)) unquiet=0
  local toks="" itls="" ttfts="" all_toks="" all_itls="" all_ttfts="" ptok=""
  while [ "$clean" -lt "$RUNS" ] && [ "$attempt" -lt "$max_attempts" ]; do
    attempt=$((attempt + 1))
    quiet_check "$label-try$attempt" 1
    local m0 m1 s0 c0 s1 c1 js tok n u ttft itl l0 l1 lmax sampler sf bgs qok="$QUIET_OK"
    sf="$OUT/$label-try$attempt.load"
    bgs=$(bg_state)
    m0=$(metrics_snapshot)
    s0=$(echo "$m0" | metric_raw crabinfer_inter_token_latency_seconds_sum)
    c0=$(echo "$m0" | metric_raw crabinfer_inter_token_latency_seconds_count)
    l0=$(loadavg1)
    ( while :; do loadavg1; sleep 1; done ) >"$sf" 2>/dev/null &
    sampler=$!; PIDS+=("$sampler")
    js=$(python3 -I -c "$STREAM_PY" "$BASE" "$bf") || js=""
    kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true
    l1=$(loadavg1)
    lmax=$( { echo "$l0"; cat "$sf"; echo "$l1"; } | grep -v '^$' | sort -g | tail -1)
    [ -n "$js" ] || { soft_fail "$label try $attempt: streaming request failed"; continue; }
    echo "$js" > "$OUT/$label-try$attempt.json"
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
    all_toks="$all_toks $tok"; all_itls="$all_itls ${itl:-}"; all_ttfts="$all_ttfts $ttft"
    if gt "$lmax" "$LOAD_ABORT"; then
      echo "[$label] try $attempt DISCARDED: load $l0 -> $l1 (max $lmax > $LOAD_ABORT); sse_tok_s=$tok itl_tok_s=${itl:-n/a}"
      RUN_LOG+=("$label try$attempt status=discarded sse_tok_s=$tok itl_tok_s=${itl:-n/a} n=$n ttft_ms=$ttft prompt_tokens=${ptok:-?} load_start=$l0 load_end=$l1 load_max=$lmax $bgs")
      continue
    fi
    if [ -n "$u" ]; then
      awk -v a="$n" -v b="$u" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= 1) }' \
        || soft_fail "$label try $attempt: content deltas $n vs usage.completion_tokens $u (> +-1)"
    fi
    if [ -n "$itl" ] && awk -v a="$tok" -v b="$itl" 'BEGIN { r = (a - b) / b; if (r < 0) r = -r; exit !(r > 0.10) }'; then
      TIMING_MISMATCH=1
      echo "[$label] try $attempt timing mismatch: sse=$tok itl=$itl"
    fi
    clean=$((clean + 1))
    local st="clean"; [ "$qok" = "1" ] || { st="contended"; unquiet=$((unquiet + 1)); }
    echo "[$label] run $clean (try $attempt, $st): sse_tok_s=$tok itl_tok_s=${itl:-n/a} n=$n usage=${u:-n/a} ttft_ms=$ttft prompt_tokens=${ptok:-?} load $l0 -> $l1 (max $lmax) $bgs finish=$(echo "$js" | jq -r '.finish')"
    RUN_LOG+=("$label try$attempt status=$st sse_tok_s=$tok itl_tok_s=${itl:-n/a} n=$n ttft_ms=$ttft prompt_tokens=${ptok:-?} load_start=$l0 load_end=$l1 load_max=$lmax $bgs")
    toks="$toks $tok"; itls="$itls ${itl:-}"; ttfts="$ttfts $ttft"
  done
  # basis: quiet = every kept run passed its quiet check; unquiet = kept runs below LOAD_ABORT but
  # started without a quiet machine; contended = fewer than RUNS runs stayed below LOAD_ABORT.
  R_BASIS=quiet; [ "$unquiet" -eq 0 ] || R_BASIS="unquiet ($unquiet of $clean runs)"
  if [ "$clean" -lt "$RUNS" ]; then
    CONTENDED=1
    warn "$label: only $clean clean runs of $RUNS after $attempt attempts (load > $LOAD_ABORT); median over all runs, labelled contended"
    toks="$all_toks"; itls="$all_itls"; ttfts="$all_ttfts"; R_BASIS=contended
  fi
  R_RUNS=$(echo "$toks" | sed 's/^ //' | tr ' ' ',')
  R_MEDIAN=$(echo "$toks" | median)
  R_ITL=$(echo "$itls" | median)
  R_TTFT=$(echo "$ttfts" | median)
  R_PTOK="$ptok"
}

# =========================================================================================
# MODE=gate
# =========================================================================================
gate_main() {
  # --- 0. provenance ---
  local sha; sha=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
  [ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] || sha="${sha}-dirty"
  kv git_sha "$sha"
  kv git_branch "$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  kv candle_rev "$(sed -nE 's/^candle-core = .*rev = "([0-9a-f]+)".*/\1/p' Cargo.toml | head -1)"
  if bash scripts/check-candle-pin.sh >"$OUT/candle-pin.txt" 2>&1; then kv candle_pin ok; else
    cat "$OUT/candle-pin.txt"; kv candle_pin fail; soft_fail "check-candle-pin.sh failed"
  fi
  kv machine "$(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
  kv macos "$(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  kv loadavg_1m_start "$(loadavg1)"
  kv bg_start "$(bg_state)"
  kv gen_tokens "$GEN_TOKENS"
  kv max_model_len "$MAX_MODEL_LEN"
  kv runs "$RUNS"
  kv load_max "$LOAD_MAX"
  kv load_abort "$LOAD_ABORT"

  do_prepare
  kv prepare "$PREP_RESULT"
  [ "$PREP_RESULT" = "PASS" ] || abort "prepare failed"

  # --- 1. pre-gate regression ---
  local f
  if [ "${SKIP_PREGATE:-0}" = "1" ]; then
    kv pregate skipped; warn "pre-gate regression skipped (SKIP_PREGATE=1)"
  else
    local pg_ok=1 cpu srv ml
    quiet_check pregate 0
    echo "[pregate] cpu-only core lib"
    f="$OUT/pregate-core-cpu.txt"
    cargo test -p crabinfer-core --no-default-features --features cpu-only,providers,test-fixtures --locked --lib >"$f" 2>&1 \
      || { tail -20 "$f"; pg_ok=0; soft_fail "pre-gate: cpu-only core lib failed ($f)"; }
    cpu=$(awk '/^test result:/ { p += $4; x += $6; i += $8 } END { printf "%d passed, %d failed, %d ignored", p, x, i }' "$f")
    echo "[pregate] core cpu-only: $cpu"
    echo "[pregate] server lib"
    f="$OUT/pregate-server.txt"
    cargo test -p crabinfer-server --locked --lib >"$f" 2>&1 \
      || { tail -20 "$f"; pg_ok=0; soft_fail "pre-gate: server lib failed ($f)"; }
    srv=$(awk '/^test result:/ { p += $4; x += $6; i += $8 } END { printf "%d passed, %d failed, %d ignored", p, x, i }' "$f")
    echo "[pregate] server: $srv"
    quiet_check pregate-metal 0
    echo "[pregate] scripts/metal-local.sh"
    f="$OUT/pregate-metal-local.txt"
    bash scripts/metal-local.sh >"$f" 2>&1 \
      || { tail -20 "$f"; pg_ok=0; soft_fail "pre-gate: scripts/metal-local.sh failed ($f)"; }
    ml=$(awk '/^test result:/ { p += $4; x += $6 } END { printf "%d passed, %d failed", p, x }' "$f")
    echo "[pregate] metal-local: $ml"
    if [ "$pg_ok" = "1" ]; then kv pregate "pass (core cpu-only: $cpu; server: $srv; metal-local: $ml)"
    else kv pregate "fail (core cpu-only: $cpu; server: $srv; metal-local: $ml)"; fi
  fi

  # --- 2. Arm R: real model vs llama.cpp, in process ---
  take_lock
  local rc=0
  if arm_on R; then
  quiet_check arm-r 0
  kv loadavg_1m_arm_r "$(loadavg1)"
  echo "[arm R] cargo test real_qwen4 (23-07 + 23-11 mmproj)"
  f="$OUT/arm-r.txt"
  local t0 t1
  t0=$(date +%s)
  CRABINFER_TEST_MODEL="$MODEL" CRABINFER_TEST_MMPROJ="$MMPROJ" CRABINFER_REQUIRE_METAL=1 \
    cargo test -p crabinfer-core --features metal,providers --locked --lib real_qwen4 -- --ignored --nocapture --test-threads=1 \
    >"$f" 2>&1 || rc=$?
  t1=$(date +%s)
  local failed_tests res
  failed_tests=$(awk '/^failures:$/ { on = 1; next } on && /^    serving::/ { print $1 } on && /^test result:/ { on = 0 }' "$f" | sort -u | tr '\n' ' ')
  res=$(grep -m1 '^test result:' "$f" || echo "no test result")
  kv ref_tests "$(echo "$res" | sed 's/^test result: //; s/; finished in.*//') (rc=$rc, ${failed_tests:-none failed})"
  kv ref_wall_s "$((t1 - t0))"
  rk() { { grep "^qwen4_$1=" "$f" || true; } | tail -1 | sed "s/^qwen4_$1=//"; }
  # per-layer
  local lay_ok=1 gr_ok=1
  case "$failed_tests" in *real_qwen4_layers_vs_llamacpp*) lay_ok=0 ;; esac
  [ -n "$(rk layers_worst_rel_sum)" ] || lay_ok=0
  if [ "$lay_ok" = "1" ]; then kv ref_layers PASS; else kv ref_layers FAIL; fi
  kv ref_layers_max_rel_sum "$(rk layers_worst_rel_sum)"
  kv ref_layers_max_rel_edge "$(rk layers_worst_rel_edge)"
  kv ref_layers_top1 "$(rk layers_top1)"
  grep -E '^  (ok|FAIL|fail) +[A-Za-z_.0-9-]+: sum ours' "$f" > "$OUT/arm-r-nodes.txt" || true
  # greedy + long context
  case "$failed_tests" in *real_qwen4_greedy_vs_llamacpp*|*real_qwen4_long_context_vs_llamacpp*) gr_ok=0 ;; esac
  local tag fd gap parts="" gaps="" tfs="" ties=0 tie_list="" mins="" ag
  for tag in p0 p1 p2 long; do
    fd=$(rk "${tag}_first_div"); gap=$(rk "${tag}_gap_at_div")
    [ -n "$fd" ] || gr_ok=0
    parts="${parts:+$parts,}$tag:${fd:-missing}"
    gaps="${gaps:+$gaps,}$tag:${gap:--}"
    tfs="${tfs:+$tfs,}$tag:$(rk "${tag}_tf_agree")"
    if [ -n "$fd" ] && [ "$fd" != "none" ]; then
      ties=$((ties + 1)); tie_list="${tie_list:+$tie_list, }$tag@$fd gap $gap"
      # the 23-07 rule: a first divergence must be a near tie (top-2 gap < 0.1)
      lt "$gap" 0.1 || { gr_ok=0; soft_fail "Arm R: $tag first divergence at $fd with top-2 gap $gap (>= 0.1)"; }
    fi
    ag=$({ grep "^qwen4_greedy_$tag:" "$f" || true; } | tail -1 | sed -n 's/.*min_gap=\([0-9.]*\)@\([0-9]*\).*/\1@\2/p')
    [ -z "$ag" ] || mins="$mins $tag:$ag"
  done
  if [ "$gr_ok" = "1" ]; then kv ref_greedy PASS; else kv ref_greedy FAIL; fi
  kv first_div "$parts"
  kv gap_at_div "$gaps"
  kv near_ties "$ties${tie_list:+ ($tie_list)}"
  kv min_top2_gap "$(echo "$mins" | tr ' ' '\n' | grep -v '^$' | sort -t: -k2 -g | head -1)"
  kv min_top2_gap_per_prompt "$(echo "$mins" | sed 's/^ //' | tr ' ' ',')"
  kv ref_tf_agree "$tfs"
  kv ref_long_ref_rank "$({ grep '^qwen4_greedy_long:' "$f" || true; } | tail -1 | sed -n 's/.*ref_rank:gap=\([^ ]*\).*/\1/p')"
  kv ref_long_qsa_calls "$(rk long_qsa_calls) (decode $(rk long_qsa_decode_calls), full top-k $(rk long_qsa_full_topk_calls))"
  kv qwen4_load_s_inproc "$(rk load_s)"
  kv qwen4_gpu_alloc_bytes "$(rk gpu_alloc_bytes)"
  kv qwen4_gpu_alloc_now_bytes "$(rk gpu_alloc_now_bytes)"
  kv qwen4_rss_delta_mb "$(rk rss_delta_mb)"
  kv qwen4_moe_executor "$(rk moe_executor)"
  kv ref_mmproj_f32 "$(grep -m1 -oE 'real_qwen4_mmproj_encode F32: load [0-9.]+s; encode [^;]*' "$f" || true)"
  kv ref_mmproj_f16 "$(grep -m1 -oE 'real_qwen4_mmproj_encode F16: load [0-9.]+s; encode [^;]*' "$f" || true)"
  kv ref_mmproj_f16_vs_f32 "$(grep -m1 -oE 'F16 vs F32: max abs diff .*' "$f" || true)"
  kv ref_mmproj_4mp "$(grep -m1 -oE 'real_qwen4_mmproj_encode_4mp F16: .*' "$f" || true)"
  [ "$rc" = "0" ] || soft_fail "Arm R: real_qwen4 tests failed (rc=$rc: ${failed_tests:-see $f})"
  else rc=skipped; kv arm_r skipped; fi

  # --- 3. Arm S: serve ---
  if arm_on S; then
  quiet_check arm-s-start 0
  start_server
  kv load_s "$LOAD_S"
  kv rss_mb "$(rss_mb "$SERVER_PID")"
  kv gpu_allocated_bytes "$(metrics_snapshot | metric_raw crabinfer_gpu_allocated_bytes)"
  kv vision "$(curl -sf "$BASE/v1/models" | jq -r '.data[0].vision')"
  sed 's/\x1b\[[0-9;]*m//g' "$SERVER_LOG" | grep -E "implied|clamped|qwen4 state|prefix cache|weights on the GPU|Vision tower|spec" \
    | sed 's/^.*INFO //; s/^.*WARN /WARN /' | head -12 | sed 's/^/[log] /' || true

  # tokenizer: /v1/tokenize ids of the raw prompts == golden prompts.json ids (llama-tokenize)
  local i name text ours want tk="ok"
  for i in 0 1 2; do
    name="p$i"
    text=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print([p for p in d["prompts"] if p["name"]==sys.argv[2]][0]["text"], end="")' "$GOLDEN/prompts.json" "$name")
    want=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps([p for p in d["prompts"] if p["name"]==sys.argv[2]][0]["ids"], separators=(",",":")))' "$GOLDEN/prompts.json" "$name")
    ours=$(jq -nc --arg m "$MODEL_ID" --arg p "$text" '{model:$m,prompt:$p}' \
      | curl -sf "$BASE/v1/tokenize" -H 'content-type: application/json' -d @- | jq -c '.tokens') || ours="(tokenize failed)"
    if [ "$ours" = "$want" ]; then echo "[tokenizer] $name ids match ($(echo "$want" | jq length) ids)"
    else tk=mismatch; soft_fail "tokenizer ids differ on $name: ours $ours, golden $want"; fi
  done
  kv tokenizer_check "$tk"

  # /metrics capability gauges
  local M got pair
  M=$(metrics_snapshot)
  for pair in "hybrid_recurrent 1" "prefix_cache_enabled 0" "spec_enabled 0"; do
    set -- $pair
    got=$(echo "$M" | metric_raw "crabinfer_$1")
    kv "$1" "${got:-missing}"
    [ "$got" = "$2" ] || soft_fail "/metrics crabinfer_$1 = ${got:-missing}, expected $2"
  done

  # prompts: short (the 23-10 smoke story prompt), ~1k and ~4k from long_prompt.txt
  printf '%s' "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. Use many paragraphs." > "$OUT/prompt-short.txt"
  kv prompt_tokens_short_tokenize "$(count_chat_tokens "$OUT/prompt-short.txt")"
  BUILT_TOKENS=""
  local have1k=1 have4k=1
  build_ctx_prompt "$GOLDEN/long_prompt.txt" 950 1050 "$OUT/prompt-1k.txt" || have1k=0
  kv prompt_tokens_1k "$BUILT_TOKENS"
  python3 -I -c 'import sys; t = open(sys.argv[1], encoding="utf-8").read().rstrip("\n"); open(sys.argv[2], "w", encoding="utf-8").write(t + "\n\n" + t)' \
    "$GOLDEN/long_prompt.txt" "$OUT/long-x2.txt"
  build_ctx_prompt "$OUT/long-x2.txt" 3900 4100 "$OUT/prompt-4k.txt" || have4k=0
  kv prompt_tokens_4k "$BUILT_TOKENS"
  chat_body_file "$OUT/prompt-short.txt" "$GEN_TOKENS" "$OUT/short.body.json"
  chat_body_file "$OUT/prompt-1k.txt" "$GEN_TOKENS" "$OUT/1k.body.json"
  chat_body_file "$OUT/prompt-4k.txt" "$GEN_TOKENS" "$OUT/4k.body.json"

  # warm-up (discarded)
  chat_body_file "$OUT/prompt-short.txt" 32 "$OUT/warm.body.json"
  python3 -I -c "$STREAM_PY" "$BASE" "$OUT/warm.body.json" > "$OUT/warmup.json" || soft_fail "warm-up request failed"
  echo "[warmup] $(jq -c '{n, decode_tok_s, ttft_ms}' "$OUT/warmup.json" 2>/dev/null || echo none)"

  TIMING_MISMATCH=0
  timed_runs short "$OUT/short.body.json"
  kv tok_s_short_median "$R_MEDIAN"; kv tok_s_short_runs "$R_RUNS"; kv tok_s_short_basis "$R_BASIS"
  kv itl_tok_s_short "$R_ITL"; kv ttft_ms_short "$R_TTFT"; kv prompt_tokens_short "$R_PTOK"
  if [ "$have1k" = "1" ]; then
    timed_runs 1k "$OUT/1k.body.json"
    kv tok_s_1k_median "$R_MEDIAN"; kv tok_s_1k_runs "$R_RUNS"; kv tok_s_1k_basis "$R_BASIS"
    kv itl_tok_s_1k "$R_ITL"; kv ttft_ms_1k "$R_TTFT"; kv prompt_tokens_1k_usage "$R_PTOK"
  else
    kv tok_s_1k_median ""
  fi
  if [ "$have4k" = "1" ]; then
    timed_runs 4k "$OUT/4k.body.json"
    kv tok_s_4k_median "$R_MEDIAN"; kv tok_s_4k_runs "$R_RUNS"; kv tok_s_4k_basis "$R_BASIS"
    kv itl_tok_s_4k "$R_ITL"; kv ttft_ms_4k "$R_TTFT"; kv prompt_tokens_4k_usage "$R_PTOK"
    kv pp_tok_s_4k "$(awk -v p="$R_PTOK" -v t="$R_TTFT" 'BEGIN { if (p > 0 && t > 0) printf "%.1f", p / (t / 1000) }')"
  else
    kv tok_s_4k_median ""
  fi
  kv timing_mismatch "$TIMING_MISMATCH"
  kv gpu_allocated_bytes_after "$(metrics_snapshot | metric_raw crabinfer_gpu_allocated_bytes)"
  kv rss_mb_after "$(rss_mb "$SERVER_PID")"
  stop_server
  else kv arm_s skipped; fi

  # --- 4. Arm C: chat + image + refusals (scripts/qwen4-smoke.sh MODE=all) ---
  if arm_on C; then
  quiet_check arm-c 0
  kv loadavg_1m_arm_c "$(loadavg1)"
  echo "[arm C] MODE=all scripts/qwen4-smoke.sh"
  f="$OUT/smoke.txt"
  local src=0
  MODE=all MODEL="$MODEL" BIN="$BIN" OUT="$OUT/smoke" PORT="$SMOKE_PORT" LOCK_DIR="" bash scripts/qwen4-smoke.sh >"$f" 2>&1 || src=$?
  local k
  for k in smoke smoke_image refuse_spec refuse_int8 crabinfer_hybrid_recurrent crabinfer_prefix_cache_enabled crabinfer_spec_enabled \
           chat_off chat_high concurrent_equal concurrent_div_p1 concurrent_div_p2 shared_prefix_equal prefix_cache_hits_total \
           prefix_cache_hits_total_restart cli_run cli_chat legacy_run \
           img_load_s img_vision gpu_allocated_bytes_vision img_shapes img_shapes_prompt_tokens img_shapes_ttft_ms img_shapes_gen \
           img_math img_math_prompt_tokens img_math_ttft_ms img_math_gen img_http_400 \
           img_long_gpu img_long_gpu_prompt_tokens img_long_gpu_ttft_ms img_long_gpu_gen \
           img_long_host img_long_host_prompt_tokens img_long_host_ttft_ms img_long_host_gen cli_image; do
    case "$k" in smoke|smoke_image|refuse_*|chat_*|concurrent_*|shared_*|cli_*|img_*|legacy_run) kv "$k" "$(kv_of "$k" "$f")" ;;
      *) kv "smoke_$k" "$(kv_of "$k" "$f")" ;; esac
  done
  kv smoke_refuse_spec_msg "$(kv_of refuse_spec_msg "$f")"
  kv smoke_refuse_int8_msg "$(kv_of refuse_int8_msg "$f")"
  kv smoke_tok_s "short $(kv_of tok_s_short "$f"), 2k $(kv_of tok_s_2k "$f"), 4k $(kv_of tok_s_4k "$f") (smoke, one run each)"
  kv smoke_contended "$(kv_of contended "$f")"
  kv smoke_rc "$src"
  [ "$(kv_of smoke "$f")" = "PASS" ] || soft_fail "Arm C: smoke=$(kv_of smoke "$f") ($f)"
  [ "$(kv_of smoke_image "$f")" = "PASS" ] || soft_fail "Arm C: smoke_image=$(kv_of smoke_image "$f") ($f)"
  else kv arm_c skipped; fi

  # --- 5. Arm L: llama.cpp on the same file (our server is stopped) ---
  if ! arm_on L; then
    kv arm_l skipped
  elif command -v llama-bench >/dev/null; then
    quiet_check arm-l 1
    local lb0 lb1 lq="$QUIET_OK"
    lb0=$(loadavg1)
    llama-bench -m "$MODEL" -p 512 -n 128 -r 3 -o json >"$OUT/llama-bench.json" 2>"$OUT/llama-bench.err" \
      || warn "llama-bench pp512/tg128 failed ($OUT/llama-bench.err)"
    quiet_check arm-l-depth 1
    llama-bench -m "$MODEL" -p 0 -n 128 -d 1024,4096 -r 3 -o json >"$OUT/llama-bench-depth.json" 2>"$OUT/llama-bench-depth.err" \
      || warn "llama-bench depth failed ($OUT/llama-bench-depth.err)"
    lb1=$(loadavg1)
    local tg pp tg1k tg4k
    tg=$(jq -r '.[] | select(.n_gen == 128 and .n_prompt == 0) | .avg_ts' "$OUT/llama-bench.json" 2>/dev/null | head -1 | awk '{ printf "%.2f", $1 }')
    pp=$(jq -r '.[] | select(.n_prompt == 512 and .n_gen == 0) | .avg_ts' "$OUT/llama-bench.json" 2>/dev/null | head -1 | awk '{ printf "%.2f", $1 }')
    tg1k=$(jq -r '.[] | select(.n_gen == 128 and .n_depth == 1024) | .avg_ts' "$OUT/llama-bench-depth.json" 2>/dev/null | head -1 | awk '{ printf "%.2f", $1 }')
    tg4k=$(jq -r '.[] | select(.n_gen == 128 and .n_depth == 4096) | .avg_ts' "$OUT/llama-bench-depth.json" 2>/dev/null | head -1 | awk '{ printf "%.2f", $1 }')
    kv llama_bench_tg128 "$tg"
    kv llama_bench_pp512 "$pp"
    kv llama_bench_tg128_d1024 "$tg1k"
    kv llama_bench_tg128_d4096 "$tg4k"
    kv llama_bench_load "$lb0->$lb1 (quiet=$lq)"
    RUN_LOG+=("llama-bench tg128=$tg pp512=$pp tg128@d1024=$tg1k tg128@d4096=$tg4k load_start=$lb0 load_end=$lb1 $(bg_state)")
    local r
    r=$(awk -v a="$(kv_of_summary tok_s_short_median)" -v b="$tg" 'BEGIN { if (a > 0 && b > 0) printf "%.3f", a / b }'); kv ratio_vs_llama "$r"
    r=$(awk -v a="$(kv_of_summary tok_s_1k_median)" -v b="$tg1k" 'BEGIN { if (a > 0 && b > 0) printf "%.3f", a / b }'); kv ratio_vs_llama_1k "$r"
    r=$(awk -v a="$(kv_of_summary tok_s_4k_median)" -v b="$tg4k" 'BEGIN { if (a > 0 && b > 0) printf "%.3f", a / b }'); kv ratio_vs_llama_4k "$r"
    r=$(awk -v a="$(kv_of_summary pp_tok_s_4k)" -v b="$pp" 'BEGIN { if (a > 0 && b > 0) printf "%.3f", a / b }'); kv ratio_prefill_vs_pp512 "$r"
  else
    kv llama_bench_tg128 missing; warn "llama-bench not on PATH"
  fi
  release_lock
  kv loadavg_1m_end "$(loadavg1)"

  # --- 6. verdict (no tok/s threshold) ---
  local reasons=() key want
  [ "$PREP_RESULT" = "PASS" ] || reasons+=("prepare")
  case "$(kv_of_summary pregate)" in pass*) ;; *) reasons+=("pregate") ;; esac
  [ "$(kv_of_summary ref_layers)" = "PASS" ] || reasons+=("ref_layers")
  [ "$(kv_of_summary ref_greedy)" = "PASS" ] || reasons+=("ref_greedy")
  [ "$rc" = "0" ] || reasons+=("ref_tests")
  [ "$(kv_of_summary tokenizer_check)" = "ok" ] || reasons+=("tokenizer_check")
  for pair in "hybrid_recurrent 1" "prefix_cache_enabled 0" "spec_enabled 0"; do
    set -- $pair
    [ "$(kv_of_summary "$1")" = "$2" ] || reasons+=("$1")
  done
  [ "$(kv_of_summary smoke)" = "PASS" ] || reasons+=("smoke")
  [ "$(kv_of_summary smoke_image)" = "PASS" ] || reasons+=("smoke_image")
  for key in tok_s_short_median tok_s_1k_median tok_s_4k_median; do
    [ -n "$(kv_of_summary "$key")" ] || reasons+=("$key")
  done
  if [ "${#reasons[@]}" -eq 0 ]; then VERDICT=PASS
  else VERDICT=FAIL; VERDICT_REASON=$(IFS=','; echo "${reasons[*]}"); fi
  [ "$CONTENDED" = "0" ] || warn "contended=1: at least one timed check could not get a quiet machine (recorded, no effect on the verdict)"
  emit_summary
  [ "$VERDICT" = "PASS" ]
}
# SKIP_ARMS (development only, e.g. SKIP_ARMS=R,C): skipped arms leave their keys empty -> verdict FAIL
arm_on() { case ",${SKIP_ARMS:-}," in *",$1,"*) echo "[arm $1] skipped (SKIP_ARMS)"; warn "arm $1 skipped (SKIP_ARMS)"; return 1 ;; esac; return 0; }
# last value of a key recorded with kv
kv_of_summary() {
  local s v=""
  for s in "${SUMMARY[@]:-}"; do case "$s" in "$1="*) v="${s#*=}" ;; esac; done
  printf '%s' "$v"
}

case "$MODE" in
  prepare)
    do_prepare
    emit_summary
    [ "$PREP_RESULT" = "PASS" ]
    ;;
  gate) gate_main ;;
esac
