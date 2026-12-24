#!/usr/bin/env bash
# Qwen4-35B-A3B serve + CLI smoke (Phase 23, 23-10: QWN4-04 / QWN4-05).
#
# LOCAL ONLY: needs a real Apple GPU and the 37 GB bartowski Q4_K_M file. Not run in CI.
#
#  1. Negative controls: `serve --spec ngram` and `serve --kv int8` exit non-zero before
#     any weight load, naming QWN4-09 / QWN4-05.
#  2. `serve --model $MODEL` (no --serving: qwen4exp implies it); load_s = start -> /ready.
#  3. /metrics: crabinfer_hybrid_recurrent 1, crabinfer_prefix_cache_enabled 0,
#     crabinfer_spec_enabled 0.
#  4. golden/qwen4/chat_off.req.json -> content contains "Paris";
#     chat_high.req.json -> reasoning_content non-empty, content contains "391".
#  5. Two different prompts concurrently == the same prompts one at a time (greedy tokens via
#     logprobs; a first divergence passes only at a near tie, top-2 gap < NEAR_TIE = 0.1). Shared prefix
#     (Pitfall 4): A then B with a >= 64-token common system prompt; restart; B alone:
#     same text, and crabinfer_prefix_cache_hits_total stays 0.
#  6. Decode speed (recorded, no gate): warm streamed chat (thinking off) of GEN_TOKENS
#     tokens, timed from SSE content deltas, ITL histogram cross-check; short prompt, a
#     ~1.9k-token prompt (last dense QSA context) and a ~4k one (QSA selection active). loadavg_1m at start/end; contended=1 > LOAD_MAX.
#  7. CLI: `run` (raw completion) contains "Paris"; `chat --reasoning-effort off` answers 4.
#  8. Regression: `run` on a small non-qwen4 GGUF still goes through engine.rs.
#
# MODE=image (23-13, QWN4-07; the mmproj-*.gguf next to the model is loaded by default):
#  I1. serve: img_shapes.req.json-shaped request (shapes.png base64-encoded here, thinking off,
#      temperature 0, max_tokens 512): content must mention blue, red, circle, yellow and
#      left/right -> img_shapes=ok; prompt_tokens (reference 221) and TTFT (image prefill).
#  I2. mathv-1327.jpg (~/.crabinfer/qwen4-ref/img, not in the repo) if present: square and
#      circle -> img_math=ok, else img_math=skipped.
#  I3. A long image prompt (shapes.png + ~2.7k tokens of text, past the 2,051-token dense QSA
#      bound) on the default GPU decode path and, after a restart, CRABINFER_QWEN4_QSA=host:
#      same keywords -> img_long_gpu=ok / img_long_host=ok.
#  I4. CLI: `run --image shapes.png --prompt "Describe this image." --reasoning-effort off`
#      -> cli_image=ok.
#  Last line smoke_image=PASS|FAIL.
#
# Env: MODE (text | image | all; default text), MODEL, PORT (18490), BIN (./target/release/crabinfer), OUT (scratch dir),
#      MAX_MODEL_LEN (32768), GEN_TOKENS (256), LOAD_MAX (8), LEGACY_MODEL,
#      LOCK_DIR (/private/tmp/claude-501/qwen4-real.lock; empty = no lock), READY_TIMEOUT (900),
#      NEAR_TIE (0.1).
# Output: key=value lines, last line smoke=PASS|FAIL.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-text}"
case "$MODE" in text|image|all) ;; *) echo "smoke=FAIL"; echo "error=MODE must be text, image or all (got $MODE)"; exit 1 ;; esac
want() { [ "$MODE" = all ] || [ "$MODE" = "$1" ]; }
SHAPES=docs/validation/assets/qwen4/shapes.png
MATH_IMG="${MATH_IMG:-$HOME/.crabinfer/qwen4-ref/img/mathv-1327.jpg}"

MODEL="${MODEL:-$HOME/Library/Application Support/CrabInfer/models/qwen4-35b-a3b-q4km/Qwen4-35B-A3B-Q4_K_M.gguf}"
PORT="${PORT:-18490}"
BIN="${BIN:-./target/release/crabinfer}"
OUT="${OUT:-${TMPDIR:-/tmp}/p23-10}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GEN_TOKENS="${GEN_TOKENS:-256}"
LOAD_MAX="${LOAD_MAX:-8}"
READY_TIMEOUT="${READY_TIMEOUT:-900}"
LEGACY_MODEL="${LEGACY_MODEL:-$HOME/Library/Application Support/CrabInfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf}"
LOCK_DIR="${LOCK_DIR-/private/tmp/claude-501/qwen4-real.lock}"
GOLDEN=crabinfer-core/src/serving/testing/golden/qwen4
BASE="http://127.0.0.1:${PORT}"

mkdir -p "$OUT"
command -v jq >/dev/null || { echo "smoke=FAIL"; echo "error=jq is required"; exit 1; }
command -v python3 >/dev/null || { echo "smoke=FAIL"; echo "error=python3 is required"; exit 1; }
[ -f "$MODEL" ] || { echo "smoke=FAIL"; echo "error=model not found: $MODEL"; exit 1; }
[ -x "$BIN" ] || { echo "smoke=FAIL"; echo "error=binary not found: $BIN"; exit 1; }

FAILS=()
RESULTS=()
kv() { RESULTS+=("$1=$2"); echo "$1=$2"; }
fail() { FAILS+=("$1"); echo "FAIL: $1"; }

# --- process management: stop only what this script started -------------------------------
SERVER_PID=""
HAVE_LOCK=0
cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [ "$HAVE_LOCK" = "1" ]; then rmdir "$LOCK_DIR" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM

if [ -n "$LOCK_DIR" ]; then
  t=0
  until mkdir "$LOCK_DIR" 2>/dev/null; do
    [ "$t" -ge 3600 ] && { echo "smoke=FAIL"; echo "error=real-model lock $LOCK_DIR held for 1 h"; exit 1; }
    [ $((t % 60)) -eq 0 ] && echo "[lock] waiting for $LOCK_DIR"
    sleep 5; t=$((t + 5))
  done
  HAVE_LOCK=1
fi

strip_ansi() { perl -pe 's/\e\[[0-9;]*m//g'; }
port_busy() { curl -s -o /dev/null --max-time 2 "$BASE/"; }
loadavg1() { sysctl -n vm.loadavg | awk '{ print $2 }'; }
gt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 > b + 0) }'; }
metrics() { curl -sf --max-time 10 "$BASE/metrics"; }
metric() { metrics | awk -v n="$1" '$1 == n { print $2; exit }'; }

launch() { # launch <log> <args...>: start serve in the background, sets SERVER_PID
  local log="$1"; shift
  port_busy && { echo "smoke=FAIL"; echo "error=port $PORT already in use (set PORT=...)"; exit 1; }
  RUST_LOG=info "$BIN" serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" "$@" >"$log" 2>&1 &
  SERVER_PID=$!
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  local t=0
  while port_busy && [ "$t" -lt 40 ]; do sleep 0.5; t=$((t + 1)); done
}

READY_S=""
start_server() { # start_server <name>: launch and wait for /ready; sets READY_S (not in a subshell: SERVER_PID)
  local name="$1" t0 t
  READY_S=""
  t0=$(python3 -I -c 'import time; print(time.time())')
  launch "$OUT/$name.log" --max-model-len "$MAX_MODEL_LEN"
  t=0
  while [ "$t" -lt "$((READY_TIMEOUT * 2))" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      tail -20 "$OUT/$name.log" >&2
      SERVER_PID=""
      return 1
    fi
    if curl -sf -o /dev/null --max-time 2 "$BASE/ready"; then
      READY_S=$(python3 -I -c "import time; print(round(time.time() - $t0, 2))")
      return 0
    fi
    sleep 0.5; t=$((t + 1))
  done
  return 1
}

expect_refusal() { # expect_refusal <key> <fragment> <args...>
  local key="$1" fragment="$2" log t=0 rc; shift 2
  log="$OUT/$key.log"
  launch "$log" "$@"
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    if [ "$t" -ge 120 ] || curl -sf -o /dev/null --max-time 1 "$BASE/ready"; then
      stop_server
      kv "$key" "fail:still-running"; fail "$key: not refused within 60 s"
      return 0
    fi
    sleep 0.5; t=$((t + 1))
  done
  set +e; wait "$SERVER_PID"; rc=$?; set -e
  SERVER_PID=""
  if [ "$rc" -ne 0 ] && grep -q -- "$fragment" "$log" && ! grep -q "Loading paged-attention model" "$log"; then
    kv "$key" ok
    echo "${key}_msg=$(strip_ansi < "$log" | grep -m1 -- "$fragment" | sed 's/^.*Error: //')"
  else
    kv "$key" "fail:rc=$rc"; fail "$key: exit $rc, log: $(tail -2 "$log" | tr '\n' ' ')"
  fi
}

MODEL_ID=""
post_chat() { # post_chat <body json> -> response json
  curl -sf --max-time 1800 "$BASE/v1/chat/completions" -H 'content-type: application/json' -d "$1"
}
chat_body() { # chat_body <system or ""> <user> <max_tokens>: greedy, thinking off
  jq -nc --arg m "$MODEL_ID" --arg s "$1" --arg u "$2" --argjson n "$3" \
    '{model:$m, temperature:0, max_tokens:$n, chat_template_kwargs:{enable_thinking:false},
      messages:((if $s == "" then [] else [{role:"system",content:$s}] end) + [{role:"user",content:$u}])}'
}
content_of() { jq -r '.choices[0].message.content // ""'; }

# --- SSE timing helper (stdlib urllib; one JSON line) -------------------------------------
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

timed() { # timed <label> <body file>: prints tok_s_<label>, ttft_ms_<label>, itl, load
  local label="$1" bf="$2" s0 c0 s1 c1 l0 l1 js tok itl
  s0=$(metric crabinfer_inter_token_latency_seconds_sum); c0=$(metric crabinfer_inter_token_latency_seconds_count)
  l0=$(loadavg1)
  js=$(python3 -I -c "$STREAM_PY" "$BASE" "$bf") || js=""
  l1=$(loadavg1)
  s1=$(metric crabinfer_inter_token_latency_seconds_sum); c1=$(metric crabinfer_inter_token_latency_seconds_count)
  [ -n "$js" ] || { fail "timed $label: streaming request failed"; return 0; }
  echo "$js" > "$OUT/timed-$label.json"
  tok=$(echo "$js" | jq -r '.decode_tok_s // empty')
  itl=$(awk -v s0="$s0" -v s1="$s1" -v c0="$c0" -v c1="$c1" \
    'BEGIN { dc = c1 - c0; ds = s1 - s0; if (dc > 0 && ds > 0) printf "%.2f", dc / ds }')
  kv "tok_s_$label" "${tok:-n/a}"
  kv "itl_tok_s_$label" "${itl:-n/a}"
  kv "ttft_ms_$label" "$(echo "$js" | jq -r '.ttft_ms // "n/a"')"
  kv "gen_tokens_$label" "$(echo "$js" | jq -r '"\(.n) (usage \(.usage_completion_tokens), finish \(.finish))"')"
  kv "prompt_tokens_$label" "$(echo "$js" | jq -r '.prompt_tokens // "n/a"')"
  kv "loadavg_1m_$label" "$l0->$l1"
  if gt "$l0" "$LOAD_MAX" || gt "$l1" "$LOAD_MAX"; then CONTENDED=1; fi
}
CONTENDED=0

echo "qwen4-smoke: model=$MODEL port=$PORT bin=$BIN out=$OUT"
kv git_sha "$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crabinfer-core crabinfer-server crabinfer-cli || echo -dirty)"
kv loadavg_1m_start "$(loadavg1)"
kv mode "$MODE"

if want text; then
# 1. negative controls ------------------------------------------------------------------------
expect_refusal refuse_spec "QWN4-09" --spec ngram
expect_refusal refuse_int8 "QWN4-05" --kv int8

# 2. server -----------------------------------------------------------------------------------
if ! start_server serve1; then
  fail "serve1: not ready"; echo "smoke=FAIL"; exit 1
fi
kv load_s "$READY_S"
kv server_rss_mb "$(( $(ps -o rss= -p "$SERVER_PID" | tr -d ' ') / 1024 ))"
kv gpu_allocated_bytes "$(metric crabinfer_gpu_allocated_bytes)"
MODEL_ID=$(curl -sf "$BASE/v1/models" | jq -r '.data[0].id')
strip_ansi < "$OUT/serve1.log" | grep -E "implied|clamped|qwen4 state|prefix cache|weights on the GPU" | sed 's/^/[log] /' || true

# 3. metrics -----------------------------------------------------------------------------------
M=$(metrics)
for pair in "crabinfer_hybrid_recurrent 1" "crabinfer_prefix_cache_enabled 0" "crabinfer_spec_enabled 0"; do
  set -- $pair
  got=$(echo "$M" | awk -v n="$1" '$1 == n { print $2; exit }')
  if [ "$got" = "$2" ]; then kv "$1" "$got"; else kv "$1" "${got:-missing}"; fail "$1 = ${got:-missing}, expected $2"; fi
done

# 4. chat off / high --------------------------------------------------------------------------
R=$(jq -c --arg m "$MODEL_ID" '. + {model:$m}' "$GOLDEN/chat_off.req.json" | { read -r b; post_chat "$b"; }) || R=""
echo "$R" > "$OUT/chat_off.json"
C=$(echo "$R" | content_of)
echo "chat_off_content=$(echo "$C" | tr '\n' ' ')"
if echo "$C" | grep -q "Paris"; then kv chat_off ok; else kv chat_off fail; fail "chat_off: no Paris in: $C"; fi

R=$(jq -c --arg m "$MODEL_ID" '. + {model:$m}' "$GOLDEN/chat_high.req.json" | { read -r b; post_chat "$b"; }) || R=""
echo "$R" > "$OUT/chat_high.json"
C=$(echo "$R" | content_of)
RC=$(echo "$R" | jq -r '.choices[0].message.reasoning_content // ""')
echo "chat_high_content=$(echo "$C" | tr '\n' ' ' | cut -c1-200)"
echo "chat_high_reasoning_chars=${#RC} finish=$(echo "$R" | jq -r '.choices[0].finish_reason') usage=$(echo "$R" | jq -c '.usage')"
if [ -n "$RC" ] && echo "$C" | grep -q "391"; then kv chat_high ok; else kv chat_high fail; fail "chat_high: reasoning ${#RC} chars, content: $C"; fi

# Concurrency gate (23-10b, same near-tie rule as 23-07's llama.cpp agreement): per prompt the
# concurrent greedy tokens must equal the sequential ones, or first diverge at a step where the
# sequential run's top-2 logprob gap is < NEAR_TIE (0.1 nats). Reason: a multi-row batch runs
# candle's quantized mm kernel where one row runs mv (different reduction order), which moves
# logits by ~0.03-0.06 nats and can flip a near tie (23-10). One line per prompt:
#   concurrent_div_pN=none | step K: sequential 'a' (top-2 gap G, concurrent's rank R), concurrent 'b' -> near_tie|fail
DIV_PY='
import json, sys, threading, urllib.request
base, model, near_tie, prompts = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
def req(p):
    b = {"model": model, "temperature": 0, "max_tokens": 64, "logprobs": True, "top_logprobs": 5,
         "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": p}]}
    r = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(b).encode(),
                               headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1800))["choices"][0]["logprobs"]["content"]
conc = [None] * len(prompts)
def go(i): conc[i] = req(prompts[i])
ts = [threading.Thread(target=go, args=(i,)) for i in range(len(prompts))]
[t.start() for t in ts]; [t.join() for t in ts]
seq = [req(p) for p in prompts]
verdict = "ok"
for i, (a, b) in enumerate(zip(seq, conc)):
    k = next((k for k, (x, y) in enumerate(zip(a, b)) if x["token"] != y["token"]), None)
    if k is None and len(a) == len(b):
        print(f"concurrent_div_p{i+1}=none")
        continue
    if k is None:
        print(f"concurrent_div_p{i+1}=length {len(a)} vs {len(b)} -> fail")
        verdict = "fail"
        continue
    t = a[k]["top_logprobs"]
    ta, tb, gap = a[k]["token"], b[k]["token"], t[0]["logprob"] - t[1]["logprob"]
    rank = next((j + 1 for j, c in enumerate(t) if c["token"] == tb), ">5")
    ok = gap < near_tie
    tag = "near_tie" if ok else "fail"
    print(f"concurrent_div_p{i+1}=step {k}: sequential {ta!r} (top-2 gap {gap:.4f}, concurrent rank {rank}), "
          f"concurrent {tb!r} -> {tag}")
    if not ok:
        verdict = "fail"
    elif verdict == "ok":
        verdict = "near_tie"
print(f"concurrent_verdict={verdict}")
'
# 5. concurrency --------------------------------------------------------------------------------
NEAR_TIE="${NEAR_TIE:-0.1}"
P1="Name three primary colors and explain in a few sentences why they are called primary."
P2="Write a short paragraph about why the sky looks blue during the day."
DIV_OUT=$(python3 -I -c "$DIV_PY" "$BASE" "$MODEL_ID" "$NEAR_TIE" "$P1" "$P2") || DIV_OUT="concurrent_verdict=error"
echo "$DIV_OUT" | grep '^concurrent_div_'
VERDICT=$(echo "$DIV_OUT" | awk -F= '$1 == "concurrent_verdict" { print $2 }')
case "$VERDICT" in
  ok) kv concurrent_equal ok ;;
  near_tie) kv concurrent_equal "near_tie (first divergence at a top-2 gap < $NEAR_TIE)" ;;
  *) kv concurrent_equal "fail:${VERDICT:-error}"; fail "concurrent != sequential beyond a near tie (see concurrent_div_*)" ;;
esac

SYS="You are a careful assistant for a small public library. Answer every question in one or two plain sentences. \
The library opens at nine in the morning and closes at six in the evening on weekdays, opens at ten on Saturdays, \
and is closed on Sundays and public holidays. Members may borrow up to eight books for three weeks, renew twice \
online, and pay no fines for children's books. The reading room on the second floor is silent; group study rooms \
can be booked at the front desk for two hours at a time."
QA="When does the library open on Saturdays?"
QB="How many books can a member borrow at once?"
PREFIX_TOK=$(curl -sf "$BASE/v1/tokenize" -H 'content-type: application/json' -d "$(jq -nc --arg m "$MODEL_ID" --arg p "$SYS" '{model:$m,prompt:$p}')" 2>/dev/null | jq -r '.count // empty' 2>/dev/null || true)
kv shared_prefix_system_tokens "${PREFIX_TOK:-n/a}"
HITS0=$(metric crabinfer_prefix_cache_hits_total)
post_chat "$(chat_body "$SYS" "$QA" 48)" > "$OUT/prefix_a.json"
post_chat "$(chat_body "$SYS" "$QB" 48)" > "$OUT/prefix_b1.json"
HITS1=$(metric crabinfer_prefix_cache_hits_total)
kv prefix_cache_hits_total "${HITS0:-?}->${HITS1:-?}"
[ "${HITS1:-0}" = "0" ] || fail "prefix cache hits $HITS1 (expected 0)"

# 6a. decode speed on this (warm) server -------------------------------------------------------
STORY="Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. Use many paragraphs."
chat_body "" "$STORY" 32 > "$OUT/warm.body.json"
python3 -I -c "$STREAM_PY" "$BASE" "$OUT/warm.body.json" >/dev/null || true
chat_body "" "$STORY" "$GEN_TOKENS" > "$OUT/short.body.json"
timed short "$OUT/short.body.json"
# ~1.9k-token prompt: the last context on the dense QSA path (bound 2,051 tokens).
python3 -I - "$GOLDEN/long_prompt.txt" "$OUT/long2k.txt" <<'PY'
import sys
w = open(sys.argv[1], encoding="utf-8").read().split()
open(sys.argv[2], "w", encoding="utf-8").write(" ".join(w[: int(len(w) * 0.7)]) + "\n\nContinue the story above in several long paragraphs.")
PY
jq -nc --arg m "$MODEL_ID" --rawfile u "$OUT/long2k.txt" --argjson n 128 \
  '{model:$m, temperature:0, max_tokens:$n, chat_template_kwargs:{enable_thinking:false}, messages:[{role:"user",content:$u}]}' \
  > "$OUT/2k.body.json"
timed 2k "$OUT/2k.body.json"
# ~4k-token prompt from the 2,704-token long prompt (QSA selection path past 2,051 tokens).
python3 -I - "$GOLDEN/long_prompt.txt" "$OUT/long4k.txt" <<'PY'
import sys
t = open(sys.argv[1], encoding="utf-8").read()
words = t.split()
# ~1.5x the 2,704-token text, cut at a word boundary, plus an instruction.
out = t + "\n\n" + " ".join(words[: len(words) // 2])
open(sys.argv[2], "w", encoding="utf-8").write(out + "\n\nContinue the story above in several long paragraphs.")
PY
jq -nc --arg m "$MODEL_ID" --rawfile u "$OUT/long4k.txt" --argjson n 128 \
  '{model:$m, temperature:0, max_tokens:$n, chat_template_kwargs:{enable_thinking:false}, messages:[{role:"user",content:$u}]}' \
  > "$OUT/4k.body.json"
timed 4k "$OUT/4k.body.json"
kv gpu_allocated_bytes_after "$(metric crabinfer_gpu_allocated_bytes)"
kv server_rss_mb_after "$(( $(ps -o rss= -p "$SERVER_PID" | tr -d ' ') / 1024 ))"

# 5b. restart, B alone ---------------------------------------------------------------------------
stop_server
if start_server serve2; then
  kv load_s_restart "$READY_S"
  post_chat "$(chat_body "$SYS" "$QB" 48)" > "$OUT/prefix_b2.json"
  X1=$(content_of < "$OUT/prefix_b1.json"); X2=$(content_of < "$OUT/prefix_b2.json")
  echo "prefix_b=$(echo "$X2" | tr '\n' ' ')"
  if [ -n "$X1" ] && [ "$X1" = "$X2" ]; then kv shared_prefix_equal ok
  else kv shared_prefix_equal fail; fail "shared prefix: [$X1] vs fresh [$X2]"; fi
  kv prefix_cache_hits_total_restart "$(metric crabinfer_prefix_cache_hits_total)"
else
  kv shared_prefix_equal fail; fail "serve2: not ready"
fi
stop_server

# 7. CLI -------------------------------------------------------------------------------------------
set +e
"$BIN" run --model "$MODEL" --prompt "The capital of France is" --max-tokens 16 --temperature 0 \
  >"$OUT/cli_run.out" 2>"$OUT/cli_run.err"; rc=$?
set -e
echo "cli_run_text=$(tr '\n' ' ' < "$OUT/cli_run.out")"
echo "cli_run_stats=$(grep -m1 'tok/s' "$OUT/cli_run.err" || true)"
if [ "$rc" = 0 ] && grep -q Paris "$OUT/cli_run.out"; then kv cli_run ok; else kv cli_run "fail:rc=$rc"; fail "cli run: rc=$rc"; fi

set +e
printf 'What is 2+2? Answer with a number.\n/quit\n' \
  | "$BIN" chat --model "$MODEL" --reasoning-effort off --max-tokens 32 --temperature 0 \
  >"$OUT/cli_chat.out" 2>"$OUT/cli_chat.err"; rc=$?
set -e
echo "cli_chat_text=$(tr '\n' ' ' < "$OUT/cli_chat.out")"
if [ "$rc" = 0 ] && grep -q 4 "$OUT/cli_chat.out" && ! grep -q '\[thinking\]' "$OUT/cli_chat.err"; then kv cli_chat ok
else kv cli_chat "fail:rc=$rc"; fail "cli chat: rc=$rc"; fi

# 8. legacy engine.rs regression ----------------------------------------------------------------
if [ -f "$LEGACY_MODEL" ]; then
  set +e
  "$BIN" run --model "$LEGACY_MODEL" --prompt "The capital of France is" --max-tokens 8 --temperature 0 \
    >"$OUT/legacy.out" 2>"$OUT/legacy.err"; rc=$?
  set -e
  if [ "$rc" = 0 ] && [ -s "$OUT/legacy.out" ] && ! grep -q "serving engine, in-process" "$OUT/legacy.err"; then
    kv legacy_run ok; echo "legacy_text=$(tr '\n' ' ' < "$OUT/legacy.out")"
  else kv legacy_run "fail:rc=$rc"; fail "legacy run: rc=$rc"; fi
else
  kv legacy_run "skipped: no model"
fi

fi # want text

# --- MODE=image (23-13, QWN4-07) -----------------------------------------------------------------
IMG_FAILS=0
if want image; then
IMG_FAIL0=${#FAILS[@]}
# has_keywords <text> <word>... : every word (case-insensitive), plus "left" or "right".
has_keywords() {
  local t w; t=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]'); shift
  for w in "$@"; do case "$t" in *"$w"*) ;; *) echo "missing:$w"; return 1 ;; esac; done
  case "$t" in *left*|*right*) ;; *) echo "missing:left|right"; return 1 ;; esac
}
# image_body <out> <image file> <media type> <text file> <max_tokens>: image part first, then text.
image_body() {
  local out="$1" img="$2" media="$3" txt="$4" n="$5"
  base64 < "$img" | tr -d '\n' > "$out.b64"
  jq -nc --arg m "$MODEL_ID" --arg media "$media" --rawfile b "$out.b64" --rawfile t "$txt" --argjson n "$n" \
    '{model:$m, temperature:0, max_tokens:$n, seed:1, chat_template_kwargs:{enable_thinking:false},
      messages:[{role:"user", content:[{type:"image_url", image_url:{url:("data:" + $media + ";base64," + $b)}},
                                       {type:"text", text:$t}]}]}' > "$out"
}
# image_check <key> <body file> <words...>: streamed (TTFT = image prefill + first token).
image_check() {
  local key="$1" bf="$2" js text miss; shift 2
  js=$(python3 -I -c "$STREAM_PY" "$BASE" "$bf") || js=""
  [ -n "$js" ] || { kv "$key" "fail:request"; fail "$key: streaming request failed"; return 0; }
  echo "$js" > "$OUT/$key.json"
  text=$(echo "$js" | jq -r '.text')
  printf '%s\n' "$text" > "$OUT/$key.txt"
  kv "${key}_prompt_tokens" "$(echo "$js" | jq -r '.prompt_tokens // "n/a"')"
  kv "${key}_ttft_ms" "$(echo "$js" | jq -r '.ttft_ms // "n/a"')"
  kv "${key}_gen" "$(echo "$js" | jq -r '"\(.n) tokens, \(.decode_tok_s) tok/s, finish \(.finish)"')"
  echo "${key}_text=$(echo "$text" | tr '\n' ' ' | cut -c1-600)"
  if miss=$(has_keywords "$text" "$@"); then kv "$key" ok; else kv "$key" "fail:$miss"; fail "$key: $miss"; fi
}

printf 'Describe this image.' > "$OUT/describe.txt"
python3 -I - "$GOLDEN/long_prompt.txt" "$OUT/long_image.txt" <<'PY'
import sys
t = open(sys.argv[1], encoding="utf-8").read()
open(sys.argv[2], "w", encoding="utf-8").write(
    t + "\n\nIgnore the story above. Describe the image instead: the background colour, and the shapes on the "
    "left and on the right with their colours.")
PY

if start_server img1; then
  kv img_load_s "$READY_S"
  MODEL_ID=$(curl -sf "$BASE/v1/models" | jq -r '.data[0].id')
  kv img_vision "$(curl -sf "$BASE/v1/models" | jq -r '.data[0].vision')"
  strip_ansi < "$OUT/img1.log" | grep -E "Vision tower|vision tower|image" | sed 's/^/[log] /' | head -5 || true
  kv gpu_allocated_bytes_vision "$(metric crabinfer_gpu_allocated_bytes)"
  image_body "$OUT/img_shapes.body.json" "$SHAPES" image/png "$OUT/describe.txt" 512
  image_check img_shapes "$OUT/img_shapes.body.json" blue red circle yellow
  if [ -f "$MATH_IMG" ]; then
    image_body "$OUT/img_math.body.json" "$MATH_IMG" image/jpeg "$OUT/describe.txt" 512
    image_check img_math "$OUT/img_math.body.json" square circle
  else
    kv img_math skipped
  fi
  image_body "$OUT/img_long.body.json" "$SHAPES" image/png "$OUT/long_image.txt" 256
  image_check img_long_gpu "$OUT/img_long.body.json" blue red circle yellow
  # http(s) image URLs are refused (400), never silently dropped.
  code=$(curl -s -o "$OUT/img_http.json" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'content-type: application/json' \
    -d "$(jq -nc --arg m "$MODEL_ID" '{model:$m, max_tokens:8, messages:[{role:"user", content:[{type:"image_url", image_url:{url:"https://example.com/a.png"}}, {type:"text", text:"hi"}]}]}')")
  if [ "$code" = 400 ]; then kv img_http_400 ok; else kv img_http_400 "fail:$code"; fail "http image URL: HTTP $code"; fi
  stop_server
else
  kv img_shapes "fail:not-ready"; fail "img1: not ready"
fi

# I3b. the host QSA decode path (CRABINFER_QWEN4_QSA=host) on the same long image prompt.
export CRABINFER_QWEN4_QSA=host
if start_server img2; then
  image_check img_long_host "$OUT/img_long.body.json" blue red circle yellow
  stop_server
else
  kv img_long_host "fail:not-ready"; fail "img2 (host QSA): not ready"
fi
unset CRABINFER_QWEN4_QSA

# I4. CLI ------------------------------------------------------------------------------------------
set +e
"$BIN" run --model "$MODEL" --image "$SHAPES" --prompt "Describe this image." --reasoning-effort off \
  --max-tokens 256 --temperature 0 >"$OUT/cli_image.out" 2>"$OUT/cli_image.err"; rc=$?
set -e
echo "cli_image_text=$(tr '\n' ' ' < "$OUT/cli_image.out" | cut -c1-600)"
echo "cli_image_stats=$(grep -E 'image attached|tok/s|prompt' "$OUT/cli_image.err" | tr '\n' ' ' || true)"
if [ "$rc" = 0 ] && miss=$(has_keywords "$(cat "$OUT/cli_image.out")" blue red circle yellow); then kv cli_image ok
else kv cli_image "fail:rc=$rc ${miss:-}"; fail "cli image: rc=$rc ${miss:-}"; fi
IMG_FAILS=$(( ${#FAILS[@]} - IMG_FAIL0 ))
if [ "$IMG_FAILS" -eq 0 ]; then echo "smoke_image=PASS"; else echo "smoke_image=FAIL"; fi
fi # want image

kv loadavg_1m_end "$(loadavg1)"
kv contended "$CONTENDED"
if [ "${#FAILS[@]}" -eq 0 ]; then echo "smoke=PASS"; else printf 'fail_reason=%s\n' "${FAILS[@]}"; echo "smoke=FAIL"; exit 1; fi
