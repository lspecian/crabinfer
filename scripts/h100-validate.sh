#!/usr/bin/env bash
# Runtime validation of the four v1.0 claims that were never measured on hardware:
#   graph  - CUDA graph capture works and speeds up decode (vs --enforce-eager)
#   bf16   - --dtype auto resolves to BF16 on Ampere+/Hopper and serves correctly
#   marlin - GPTQ INT4 layers activate the Marlin kernel and decode fast
#   embed  - nomic-embed-text-v1.5 gives semantically sensible 768-d vectors
#   spec   - speculative decoding (15-08): scripts/verify_spec.sh --ab per mode in
#            SPEC_MODES; h100 = XiaomiMiMo/MiMo-7B-RL bf16 (FP32 lm_head) with
#            --spec mtp then --spec auto; local = SmolLM2-360M GGUF --spec ngram
#
# Profiles:
#   (default) h100   : Qwen3-8B class models, expects a >=40 GB card (Vast.ai H100)
#   --local          : small models that fit a 6 GB card (RTX 3060 pre-validation)
#
# Usage:
#   scripts/h100-validate.sh [--local] [--results DIR] [--bin PATH] [--skip-build]
#                            [--only graph,bf16,marlin,embed,spec] [--report PATH]
#   scripts/h100-validate.sh --self-test   (no GPU, no model: lint + spec parser)
#
# Model overrides (env): GRAPH_MODEL BF16_MODEL MARLIN_MODEL EMBED_MODEL SPEC_MODEL
# spec env: SPEC_MODES ("mtp auto" | local "ngram"), SPEC_REVISION (pinned sha
#   for the default MiMo-7B-RL, else main; HF ids are fetched with curl into
#   SPEC_CACHE first), SPEC_EXTRA (h100: "--chat-template chatml"), SPEC_MAX_TOKENS, SPEC_AB_PROMPTS (rep|free|all), SPEC_AB_ROUNDS,
#   SPEC_AB_REQUESTS, HF_TOKEN. GPTQ alternative (15-07 checkpoint):
#   SPEC_MODEL=Siddharth63/MiMo-7B-Base-4bit-Autoround-GPTQ-sym
#   SPEC_REVISION=81c8e4fb88638793c550f1976d705ddd81e4a4ea
#   SPEC_EXTRA="--quantization gptq --chat-template chatml"
# --only takes one check or a comma list. --only spec writes
# docs/validation/<profile>-spec-v1.1.md by default.
# Requires: nvidia-smi, curl, python3, cargo (unless --bin/--skip-build).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="h100"
RESULTS=""
BIN=""
SKIP_BUILD=0
ONLY=""
REPORT=""
SELF_TEST=0""
BASE_PORT="${BASE_PORT:-18200}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"
# Host-RAM leak tolerance for ab_bench (loosen on shared dev boxes: AB_RAM_TOL_MIB=4096)
AB_RAM_TOL_MIB="${AB_RAM_TOL_MIB:-256}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local) PROFILE="local"; shift;;
    --results) RESULTS="$2"; shift 2;;
    --bin) BIN="$2"; shift 2;;
    --skip-build) SKIP_BUILD=1; shift;;
    --only) ONLY="$2"; shift 2;;
    --report) REPORT="$2"; shift 2;;
    --self-test) SELF_TEST=1; shift;;
    -h|--help) sed -n 2,36p "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

for c in ${ONLY//,/ }; do
  case "$c" in graph|bf16|marlin|embed|spec) ;; *) echo "--only takes a comma list of graph|bf16|marlin|embed|spec" >&2; exit 2;; esac
done

if [[ "$PROFILE" == "h100" ]]; then
  GRAPH_MODEL="${GRAPH_MODEL:-Qwen/Qwen3-8B}"
  BF16_MODEL="${BF16_MODEL:-Qwen/Qwen3-8B}"
  MARLIN_MODEL="${MARLIN_MODEL:-JunHowie/Qwen3-8B-GPTQ-Int4}"
  EMBED_MODEL="${EMBED_MODEL:-nomic-ai/nomic-embed-text-v1.5}"
  MARLIN_BASELINE_TOKS="0.23"   # v1.0 H100 naive dequant+matmul baseline
  # MiMo-7B-RL bf16 (15.7 GB, 1 MTP layer). No --half-lm-head / --embeddings-on-host:
  # the FP32 lm_head removes the BF16 exact ties seen on the 3060 (15-07).
  SPEC_MODEL="${SPEC_MODEL:-XiaomiMiMo/MiMo-7B-RL}"
  SPEC_MODES="${SPEC_MODES:-mtp auto}"
  SPEC_EXTRA="${SPEC_EXTRA---chat-template chatml}"
  SPEC_MAX_TOKENS="${SPEC_MAX_TOKENS:-128}"
  SPEC_AB_PROMPTS="${SPEC_AB_PROMPTS:-all}"
else
  GRAPH_MODEL="${GRAPH_MODEL:-$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf}"
  # 135M keeps the download tiny; override with Qwen/Qwen2.5-0.5B-Instruct if desired.
  BF16_MODEL="${BF16_MODEL:-HuggingFaceTB/SmolLM2-135M-Instruct}"
  MARLIN_MODEL="${MARLIN_MODEL:-Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4}"
  EMBED_MODEL="${EMBED_MODEL:-nomic-ai/nomic-embed-text-v1.5}"
  MARLIN_BASELINE_TOKS=""
  SPEC_MODEL="${SPEC_MODEL:-$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf}"
  SPEC_MODES="${SPEC_MODES:-ngram}"
  SPEC_EXTRA="${SPEC_EXTRA-}"
  SPEC_MAX_TOKENS="${SPEC_MAX_TOKENS:-64}"
  SPEC_AB_PROMPTS="${SPEC_AB_PROMPTS:-rep}"
fi
# Pin the default checkpoint (HF commit of XiaomiMiMo/MiMo-7B-RL as of 2026-12-19).
if [[ -z "${SPEC_REVISION:-}" && "$SPEC_MODEL" == "XiaomiMiMo/MiMo-7B-RL" ]]; then
  SPEC_REVISION="732bc55e9159c2f11dd049a700af0a3dbf916668"
fi
SPEC_REVISION="${SPEC_REVISION:-main}"
SPEC_LABEL="$SPEC_MODEL"; [[ -e "$SPEC_MODEL" ]] || SPEC_LABEL="${SPEC_MODEL}@${SPEC_REVISION}"
SPEC_CACHE="${SPEC_CACHE:-$HOME/.cache/crabinfer-validate/models}"
SPEC_AB_ROUNDS="${SPEC_AB_ROUNDS:-2}"
SPEC_AB_REQUESTS="${SPEC_AB_REQUESTS:-5}"
# 15-07 RTX 3060 baseline (MiMo-7B-Base GPTQ, --spec mtp, depth 1)
SPEC_BASELINE="acceptance 0.822, 1.80 tokens/verify step, 1.14x tok/s (docs/validation/spec-mimo-3060-v1.1.md)"

# ---------------------------------------------------------------- spec helpers
# spec_summarize VERIFY_LOG AB_JSON MODE -> key=value lines (no GPU needed)
spec_summarize() {
  python3 -I - "$1" "$2" "$3" <<'PY'
import json, os, re, sys
log, abj, mode = sys.argv[1], sys.argv[2], sys.argv[3]
kv, rows = {}, []
text = open(log, errors="replace").read() if os.path.exists(log) else ""
for line in text.splitlines():
    m = re.match(r"^([a-z_]+(?:\.[a-z_]+)?)=(-?[0-9.eE+]+)$", line.strip())
    if m:
        kv.setdefault(m.group(1), float(m.group(2)))  # first block = spec-run deltas
    if line.startswith("prompt="):
        rows.append(line)
out = {}
src = ["ngram", "mtp", "model"]
offered = {s: kv.get(f"draft_tokens_offered.{s}", 0.0) for s in src}
accepted = {s: kv.get(f"draft_tokens_accepted.{s}", 0.0) for s in src}
emitted = {s: kv.get(f"emitted_tokens.{s}", 0.0) for s in src}
steps = kv.get("verify_steps", 0.0)
focus = mode if mode in src else max(src, key=lambda s: offered[s])
out["source"] = focus
out["offered"] = int(offered[focus]); out["accepted"] = int(accepted[focus])
out["acceptance"] = f"{accepted[focus] / offered[focus]:.3f}" if offered[focus] else "n/a"
tot_acc = sum(accepted.values())
out["accepted_total"] = int(tot_acc)
out["by_source"] = ",".join(f"{s}:{int(accepted[s])}/{int(offered[s])}" for s in src if offered[s])
em = sum(emitted.values())
out["tokens_per_step"] = (f"{em / steps:.2f}" if em else f"{1 + tot_acc / steps:.2f}") if steps else "n/a"
out["verify_steps"] = int(steps)
out["mtp_enabled"] = int(kv.get("mtp_enabled", 0))
out["graph_replays"] = int(kv.get("graph_replays", 0))
out["prompts"] = len(rows)
out["equal"] = sum(" EQUAL " in r + " " for r in rows)
near = [r for r in rows if "NEAR-TIE" in r]
out["near_tie"] = len(near)
out["exact_tie"] = sum(bool(re.search(r"gap=0\.0+ ", r)) for r in near)
out["diverge_fail"] = sum(" FAIL " in r + " " for r in rows)
a = b = None
try:
    d = json.load(open(abj)) if os.path.exists(abj) else None
except ValueError:
    d = None
if d is not None:
    s = d.get("summaries", {})
    a, b = s.get("A", {}).get("median"), s.get("B", {}).get("median")
    out["ab_verdict"] = str(d.get("verdict", "n/a")).replace(" ", "_")
    n = d.get("noise_pct")
    out["ab_noise_pct"] = f"{n:.1f}" if isinstance(n, (int, float)) else "n/a"
out["tps_spec"] = f"{a:.1f}" if a else "n/a"
out["tps_off"] = f"{b:.1f}" if b else "n/a"
out["speedup"] = f"{a / b:.2f}x" if a and b else "n/a"
out["result"] = "PASS" if "RESULT: PASS" in text else "FAIL"
for k, v in out.items():
    print(f"{k}={v}")
PY
}

if [[ "$SELF_TEST" -eq 1 ]]; then
  bash -n "$0"
  "$REPO_DIR/scripts/verify_spec.sh" --self-test
  d="$(mktemp -d)"
  cat >"$d/verify.log" <<'LOG'
== verify_spec: spec=mtp model=/m prompts=3 max_tokens=64
-- equality (gap tolerance 1e-3)
prompt=0 EQUAL tokens=64
prompt=1 EQUAL tokens=64
prompt=2 first_divergence=char:10/token:3 gap=0.000000 NEAR-TIE spec_took_top2=True token_map=exact off_tok='a' alt='b'
-- metrics (spec run deltas)
draft_tokens_offered.ngram=0
draft_tokens_accepted.ngram=0
emitted_tokens.ngram=0
draft_tokens_offered.mtp=259
draft_tokens_accepted.mtp=213
emitted_tokens.mtp=466
verify_steps=259
graph_replays=0
mtp_enabled=1
acceptance.mtp=0.822
-- metrics (off run deltas, reference)
graph_replays=999
verify_steps=0
RESULT: PASS
LOG
  printf '%s' '{"summaries":{"A":{"median":45.6},"B":{"median":40.0},"A'"'"'":{"median":45.0}},"verdict":"B slower","noise_pct":1.3}' >"$d/ab.json"
  got="$(spec_summarize "$d/verify.log" "$d/ab.json" mtp | tr '
' ' ')"
  for want_kv in source=mtp offered=259 accepted=213 acceptance=0.822 tokens_per_step=1.80                  verify_steps=259 mtp_enabled=1 graph_replays=0 prompts=3 equal=2 near_tie=1 exact_tie=1                  diverge_fail=0 tps_spec=45.6 tps_off=40.0 speedup=1.14x ab_verdict=B_slower result=PASS; do
    [[ " $got " == *" $want_kv "* ]] || { echo "spec_summarize self-test: missing $want_kv in: $got" >&2; exit 1; }
  done
  got="$(spec_summarize "$d/missing.log" "$d/missing.json" auto | tr '
' ' ')"
  [[ " $got " == *" result=FAIL "* && " $got " == *" speedup=n/a "* ]] || { echo "spec_summarize empty-input case: $got" >&2; exit 1; }
  rm -rf "$d"
  want_t() { local ONLY="$1"; [[ -z "$ONLY" || ",$ONLY," == *",$2,"* ]]; }
  want_t "" spec && want_t spec spec && want_t graph,spec spec && ! want_t graph,bf16 spec && ! want_t specx spec \
    || { echo "--only list self-test failed" >&2; exit 1; }
  echo "SELF-TEST OK (h100-validate)"
  exit 0
fi

TS="$(date -u +%Y%m%dT%H%M%SZ)"
[[ -n "$RESULTS" ]] || RESULTS="./validation-results/${PROFILE}-${TS}"
mkdir -p "$RESULTS"
RESULTS="$(cd "$RESULTS" && pwd)"
if [[ -z "$REPORT" && "$ONLY" == "spec" ]]; then REPORT="$REPO_DIR/docs/validation/${PROFILE}-spec-v1.1.md"; fi
[[ -n "$REPORT" ]] || REPORT="$REPO_DIR/docs/validation/${PROFILE}-validation-v1.1.md"
mkdir -p "$(dirname "$REPORT")"

SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT INT TERM

log() { echo "[h100-validate] $*" >&2; }

# ---------------------------------------------------------------- build
if [[ -z "$BIN" ]]; then
  BIN="$REPO_DIR/target/release/crabinfer-server"
  if [[ "$SKIP_BUILD" -eq 0 ]]; then
    log "building crabinfer-server (cuda)"
    export PATH="/usr/local/cuda/bin:$PATH"
    (cd "$REPO_DIR" && cargo build --release -p crabinfer-server --no-default-features --features cuda) \
      >"$RESULTS/build.log" 2>&1 || { log "build failed, see $RESULTS/build.log"; exit 1; }
  fi
fi
[[ -x "$BIN" ]] || { log "server binary not found: $BIN"; exit 1; }

# ---------------------------------------------------------------- helpers
declare -a ROWS=()          # "check|status|summary"
declare -A DETAILS=()
add_row() { ROWS+=("$1|$2|$3"); }

start_server() { # name port args...
  local name="$1" port="$2"; shift 2
  stop_server
  "$BIN" "$@" --port "$port" --serving >"$RESULTS/${name}.server.log" 2>&1 &
  SERVER_PID=$!
  local waited=0
  until curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "$name: server exited early"; SERVER_PID=""; return 1
    fi
    sleep 2; waited=$((waited + 2))
    if [[ "$waited" -ge "$HEALTH_TIMEOUT" ]]; then log "$name: health timeout"; return 1; fi
  done
}

metric() { # port name -> value or empty
  curl -sf "http://127.0.0.1:$1/metrics" | awk -v n="$2" '$1==n {print $2; exit}'
}

# complete port model_field max_tokens -> prints "completion_tokens seconds text_len"
complete() {
  python3 -I - "$1" "$2" "$3" <<'PY'
import json, sys, time, urllib.request
port, model, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = json.dumps({"model": model, "prompt": "Explain the theory of relativity in simple terms.",
                   "max_tokens": n, "temperature": 0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                             {"Content-Type": "application/json"})
t = time.time()
r = json.load(urllib.request.urlopen(req, timeout=300))
dt = time.time() - t
text = r["choices"][0].get("text", "")
print(r["usage"]["completion_tokens"], f"{dt:.3f}", len(text))
PY
}

# probe port max_tokens -> prints the greedy completion of a factual prompt (quality check)
probe() {
  python3 -I - "$1" "$2" <<'PY'
import json, sys, urllib.request
port, n = sys.argv[1], int(sys.argv[2])
body = json.dumps({"model": "m", "prompt": "The capital of France is",
                   "max_tokens": n, "temperature": 0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                             {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req, timeout=300))["choices"][0].get("text", ""))
PY
}

# chat port max_tokens -> prints "completion_tokens seconds" (chat template applied)
chat() {
  python3 -I - "$1" "$2" <<'PY'
import json, sys, time, urllib.request
port, n = sys.argv[1], int(sys.argv[2])
body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "Explain the theory of relativity in simple terms."}],
                   "max_tokens": n, "temperature": 0}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
t = time.time()
r = json.load(urllib.request.urlopen(req, timeout=300))
print(r["usage"]["completion_tokens"], f"{time.time()-t:.3f}")
PY
}

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

want() { [[ -z "$ONLY" || ",$ONLY," == *",$1,"* ]]; }

# ---------------------------------------------------------------- checks
check_graph() {
  local port=$((BASE_PORT + 1)) detail="" status="PASS" summary=""
  log "graph: unit tests"
  local test_ok="PASS"
  if ! (cd "$REPO_DIR" && PATH="/usr/local/cuda/bin:$PATH" cargo test -p crabinfer-core \
        --no-default-features --features cuda,providers --lib cuda_graph) \
        >"$RESULTS/graph.unit.log" 2>&1; then test_ok="FAIL"; status="FAIL"; fi
  if ! (cd "$REPO_DIR" && PATH="/usr/local/cuda/bin:$PATH" cargo test -p crabinfer-core \
        --no-default-features --features cuda,providers --lib cuda_kernel_tests) \
        >>"$RESULTS/graph.unit.log" 2>&1; then test_ok="FAIL"; status="FAIL"; fi
  detail+="- cuda_graph / cuda_kernel_tests unit tests: **$test_ok** (graph.unit.log)\n"

  log "graph: gauges"
  local enabled="" captured="" replays=""
  if start_server graph "$port" --model "$GRAPH_MODEL"; then
    chat "$port" 48 >"$RESULTS/graph.warm.txt" 2>&1 || true
    enabled="$(metric "$port" crabinfer_cuda_graphs_enabled)"
    captured="$(metric "$port" crabinfer_cuda_graphs_captured)"
    replays="$(metric "$port" crabinfer_cuda_graph_replays_total)"
    curl -sf "http://127.0.0.1:$port/metrics" >"$RESULTS/graph.metrics.txt" || true
  else
    status="FAIL"; detail+="- server failed to start (graph.server.log)\n"
  fi
  stop_server
  detail+="- gauges: crabinfer_cuda_graphs_enabled=${enabled:-n/a}, crabinfer_cuda_graphs_captured=${captured:-n/a}, replays_total=${replays:-n/a}\n"
  if [[ "${enabled%.*}" != "1" || -z "$captured" || "${captured%.*}" -le 0 ]]; then status="FAIL"; fi
  if [[ -z "$replays" || "${replays%.*}" -le 0 ]]; then status="FAIL"; detail+="- replays_total must be > 0 after a 32-token decode\n"; fi

  log "graph: A/B throughput (graphs vs --enforce-eager)"
  local tokA="n/a" tokB="n/a"
  if python3 "$REPO_DIR/scripts/ab_bench.py" \
      --arm-a "$BIN --model $GRAPH_MODEL --serving --port {port}" \
      --arm-b "$BIN --model $GRAPH_MODEL --serving --port {port} --enforce-eager" \
      --rounds 2 --requests 5 --max-tokens 64 --port $((BASE_PORT + 2)) \
      --health-timeout "$HEALTH_TIMEOUT" --ram-tol-mib "$AB_RAM_TOL_MIB" --json-out "$RESULTS/graph.ab.json" \
      >"$RESULTS/graph.ab.log" 2>&1; then
    :
  else
    detail+="- ab_bench exited non-zero (see graph.ab.log; may indicate leak or failure)\n"
    status="FAIL"
  fi
  if [[ -f "$RESULTS/graph.ab.json" ]]; then
    read -r tokA tokB < <(python3 -I - "$RESULTS/graph.ab.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
arms = d.get("summaries", {})
def med(name):
    v = arms.get(name, {}).get("median")
    return f"{v:.1f}" if isinstance(v, (int, float)) and v else "n/a"
print(med("A"), med("B"))
PY
    ) || true
  fi
  detail+="- decode tok/s: graphs on = ${tokA}, --enforce-eager = ${tokB}\n"
  summary="captured=${captured:-n/a}, graphs ${tokA} tok/s vs eager ${tokB} tok/s"
  add_row "graph" "$status" "$summary"
  DETAILS[graph]="$detail"
}

check_bf16() {
  local port=$((BASE_PORT + 3)) status="PASS" detail="" summary=""
  log "bf16: --dtype auto"
  local before after dtype_line toks="n/a"
  before="$(vram_used)"
  if start_server bf16 "$port" --model "$BF16_MODEL" --dtype auto; then
    dtype_line="$(grep -m1 "Serving dtype" "$RESULTS/bf16.server.log" | sed 's/\x1b\[[0-9;]*m//g; s/^.*Serving dtype/Serving dtype/' || true)"
    local out; out="$(complete "$port" m 32 2>"$RESULTS/bf16.complete.err" || true)"
    after="$(vram_used)"
    detail+="- startup: \`${dtype_line:-no 'Serving dtype' line}\`\n"
    detail+="- completion: \`${out:-FAILED}\` (completion_tokens seconds text_chars)\n"
    detail+="- VRAM used: ${before} MiB before -> ${after} MiB with model loaded\n"
    if ! grep -q "Serving dtype: BF16\|Serving dtype: Bf16\|Serving dtype: BFloat16" <<<"$dtype_line"; then status="FAIL"; fi
    read -r ntok _ nchars <<<"${out:-0 0 0}"
    if [[ "${ntok:-0}" -le 0 || "${nchars:-0}" -le 0 ]]; then status="FAIL"; fi
    summary="${dtype_line:-no dtype line}; ${ntok:-0} tokens; VRAM ${after} MiB"
  else
    status="FAIL"; summary="server failed to start"; detail+="- server failed (bf16.server.log)\n"
  fi
  stop_server
  add_row "bf16" "$status" "$summary"
  DETAILS[bf16]="$detail"
}

check_marlin() {
  local port=$((BASE_PORT + 4)) status="PASS" detail="" summary=""
  log "marlin: gptq"
  if start_server marlin "$port" --model "$MARLIN_MODEL" --quantization gptq; then
    local line count out
    line="$(grep -m1 "Activated Marlin" "$RESULTS/marlin.server.log" | sed 's/\x1b\[[0-9;]*m//g' || true)"
    count="$(sed -n 's/.*Marlin fused kernel for \([0-9][0-9]*\).*/\1/p' <<<"$line")"
    complete "$port" m 8 >/dev/null 2>&1 || true   # warm up
    local sample
    sample="$(probe "$port" 12 2>>"$RESULTS/marlin.complete.err" || true)"
    printf '%s\n' "$sample" >"$RESULTS/marlin.probe.txt"
    out="$(complete "$port" m 128 2>>"$RESULTS/marlin.complete.err" || true)"
    local ntok secs nchars tps="n/a"
    read -r ntok secs nchars <<<"${out:-0 0 0}"
    if [[ "${ntok:-0}" -gt 0 ]]; then tps="$(python3 -I -c "print(f'{$ntok/$secs:.2f}')")"; fi
    detail+="- activation: \`${line:-none}\` (count=${count:-0})\n"
    detail+="- 128-token completion: ${ntok:-0} tokens in ${secs:-?}s = ${tps} tok/s (includes prefill)\n"
    if [[ -n "$MARLIN_BASELINE_TOKS" ]]; then
      detail+="- v1.0 H100 naive baseline: ${MARLIN_BASELINE_TOKS} tok/s\n"
      if [[ "$tps" != "n/a" ]] && python3 -I -c "import sys; sys.exit(0 if $tps > 10*$MARLIN_BASELINE_TOKS else 1)"; then :; else status="FAIL"; fi
    fi
    detail+="- quality probe \"The capital of France is\" -> \"$(tr '\n' ' ' <<<"$sample")\" (must contain Paris)\n"
    if ! grep -q "Paris" <<<"$sample"; then status="FAIL"; fi
    if [[ "${count:-0}" -le 0 ]]; then status="FAIL"; fi
    if [[ "${ntok:-0}" -le 0 || "${nchars:-0}" -le 0 ]]; then status="FAIL"; fi
    local verdict="incoherent"; grep -q "Paris" <<<"$sample" && verdict="Paris"
    summary="marlin layers=${count:-0}; ${tps} tok/s; probe=${verdict}"
  else
    status="FAIL"; summary="server failed to start"; detail+="- server failed (marlin.server.log)\n"
  fi
  stop_server
  add_row "marlin" "$status" "$summary"
  DETAILS[marlin]="$detail"
}

check_embed() {
  local port=$((BASE_PORT + 5)) status="PASS" detail="" summary=""
  log "embed: nomic"
  if start_server embed "$port" --model "$EMBED_MODEL"; then
    local res
    res="$(python3 -I - "$port" <<'PY' 2>"$RESULTS/embed.err" || true
import json, math, sys, urllib.request
port = sys.argv[1]
texts = ["A cat sits on the mat.", "A kitten is sitting on a rug.",
         "Quarterly tax filing deadlines for corporations."]
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings",
    json.dumps({"model": "m", "input": texts}).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=300))
v = [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
def cos(a, b):
    return sum(x*y for x, y in zip(a, b)) / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))
print(len(v[0]), f"{cos(v[0], v[1]):.4f}", f"{cos(v[0], v[2]):.4f}")
PY
)"
    local dim sim dis
    read -r dim sim dis <<<"${res:-0 0 0}"
    local margin; margin="$(python3 -I -c "print(f'{${sim:-0}-${dis:-0}:.4f}')")"
    detail+="- dim=${dim}, cos(similar)=${sim}, cos(dissimilar)=${dis}, margin=${margin}\n"
    detail+="- pass criteria: dim == 768 and margin >= 0.1\n"
    if [[ "${dim:-0}" -ne 768 ]] || ! python3 -I -c "import sys; sys.exit(0 if $margin >= 0.1 else 1)"; then status="FAIL"; fi
    summary="dim=${dim}, similar=${sim}, dissimilar=${dis}, margin=${margin}"
  else
    status="FAIL"; summary="server failed to start"; detail+="- server failed (embed.server.log)\n"
  fi
  stop_server
  add_row "embed" "$status" "$summary"
  DETAILS[embed]="$detail"
}

# spec_fetch REPO REV -> prints a local snapshot dir (curl from the HF API; resumable)
spec_fetch() {
  local repo="$1" rev="$2" dir listing auth=()
  dir="$SPEC_CACHE/${repo//\//--}@${rev}"
  [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  mkdir -p "$dir"
  listing="$(curl -sfL "${auth[@]}" "https://huggingface.co/api/models/$repo/tree/$rev" | python3 -I -c '
import json, sys
for f in json.load(sys.stdin):
    p = f.get("path", "")
    if f.get("type") == "file" and (p.endswith((".json", ".safetensors", ".txt", ".model", ".jinja"))):
        print(p, f.get("size", 0))
' 2>/dev/null)" || { log "spec: cannot list $repo@$rev"; return 1; }
  [[ -n "$listing" ]] || { log "spec: empty listing for $repo@$rev"; return 1; }
  local p sz
  while read -r p sz; do
    if [[ -f "$dir/$p" && "$(stat -c %s "$dir/$p")" == "$sz" ]]; then continue; fi
    log "spec: downloading $repo/$p ($((sz / 1000000)) MB)"
    curl -sfL --retry 3 -C - "${auth[@]}" -o "$dir/$p.part" "https://huggingface.co/$repo/resolve/$rev/$p" \
      || { log "spec: download failed: $p"; return 1; }
    mv "$dir/$p.part" "$dir/$p"
  done <<<"$listing"
  echo "$dir"
}

check_spec() {
  local port=$((BASE_PORT + 10)) status="PASS" detail="" summary="" model="$SPEC_MODEL"
  log "spec: model ${SPEC_MODEL} (modes: ${SPEC_MODES})"
  if [[ ! -e "$model" ]]; then
    if [[ "$model" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
      model="$(spec_fetch "$SPEC_MODEL" "$SPEC_REVISION")" || model=""
    else
      model=""
    fi
  fi
  if [[ -z "$model" ]]; then
    add_row "spec" "FAIL" "model unavailable: ${SPEC_MODEL}"
    DETAILS[spec]="- could not resolve or download \`${SPEC_MODEL}\`@${SPEC_REVISION}\n"
    return 0
  fi
  detail+="- model: \`${SPEC_LABEL}\` -> \`${model}\`\n"
  detail+="- server extra args: \`${SPEC_EXTRA:-none}\`; max_tokens=${SPEC_MAX_TOKENS}; A/B prompts=${SPEC_AB_PROMPTS}, rounds=${SPEC_AB_ROUNDS} x ${SPEC_AB_REQUESTS} requests\n"
  [[ "$PROFILE" == "h100" ]] && detail+="- 3060 baseline: ${SPEC_BASELINE}\n"
  local mode parts=()
  for mode in $SPEC_MODES; do
    local out="$RESULTS/spec.$mode" mstatus="PASS" rc=0 vram_pid="" peak="n/a"
    mkdir -p "$out"
    log "spec: verify_spec.sh --spec $mode --ab"
    if command -v nvidia-smi >/dev/null; then
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 >"$out/vram.txt" 2>/dev/null &
      vram_pid=$!
    fi
    HEALTH_TIMEOUT="$HEALTH_TIMEOUT" AB_RAM_TOL_MIB="$AB_RAM_TOL_MIB" \
      "$REPO_DIR/scripts/verify_spec.sh" --bin "$BIN" --model "$model" --spec "$mode" \
        --port "$port" --max-tokens "$SPEC_MAX_TOKENS" --extra-args "$SPEC_EXTRA" \
        --ab --ab-prompts "$SPEC_AB_PROMPTS" --ab-rounds "$SPEC_AB_ROUNDS" \
        --ab-requests "$SPEC_AB_REQUESTS" --out "$out" >"$RESULTS/spec.$mode.log" 2>&1 || rc=$?
    if [[ -n "$vram_pid" ]]; then
      kill "$vram_pid" 2>/dev/null || true; wait "$vram_pid" 2>/dev/null || true
      peak="$(sort -n "$out/vram.txt" 2>/dev/null | tail -1 | tr -dc 0-9)"; peak="${peak:-n/a}"
    fi
    declare -A S=()
    local k v
    for k in source offered accepted acceptance accepted_total by_source tokens_per_step verify_steps \
             mtp_enabled graph_replays prompts equal near_tie exact_tie diverge_fail ab_verdict \
             ab_noise_pct tps_spec tps_off speedup; do S[$k]="n/a"; done
    S[result]="FAIL"; S[accepted]=0; S[diverge_fail]=0
    while IFS='=' read -r k v; do [[ -n "$k" ]] && S[$k]="$v"; done \
      < <(spec_summarize "$RESULTS/spec.$mode.log" "$out/ab.json" "$mode" 2>>"$RESULTS/spec.$mode.log" || true)
    [[ "$rc" -eq 0 && "${S[result]}" == "PASS" ]] || mstatus="FAIL"
    if [[ "$mode" == "mtp" && "${S[mtp_enabled]}" != "1" ]]; then mstatus="FAIL"; fi
    if [[ "$mode" != "auto" && "${S[accepted]:-0}" -le 0 ]]; then mstatus="FAIL"; fi
    local flag=""
    if [[ "$mode" == "mtp" && "${S[acceptance]}" != "n/a" && "${S[diverge_fail]}" == "0" ]] \
       && python3 -I -c "import sys; sys.exit(0 if ${S[acceptance]} < 0.30 else 1)"; then
      flag=" LOW ACCEPTANCE (<0.30 with equal output: RESEARCH Pitfall 5, MTP hidden tap / concat order / norm)"
    fi
    [[ "$mstatus" == "FAIL" ]] && status="FAIL"
    detail+="\n### --spec ${mode}: ${mstatus}${flag}\n\n"
    detail+="- verify_spec exit=${rc} (log: spec.${mode}.log, artifacts: spec.${mode}/)\n"
    detail+="- drafts (${S[source]}): accepted/offered = ${S[accepted]}/${S[offered]} = **${S[acceptance]}**; all sources ${S[by_source]:-none}; verify steps ${S[verify_steps]}, ${S[tokens_per_step]} tokens/step; mtp_enabled=${S[mtp_enabled]}; graph replays ${S[graph_replays]}\n"
    detail+="- equality vs --spec off: ${S[equal]}/${S[prompts]} EQUAL, ${S[near_tie]} near-tie (${S[exact_tie]} exact gap 0), ${S[diverge_fail]} FAIL (gap >= GAP_TOL)\n"
    detail+="- tok/s A/B: spec ${S[tps_spec]} vs off ${S[tps_off]} = **${S[speedup]}** (ab_bench verdict with B = --spec off: ${S[ab_verdict]:-n/a}, A-vs-A' noise ${S[ab_noise_pct]:-n/a}%)\n"
    detail+="- peak GPU memory during the run: ${peak} MiB\n"
    detail+="\n\`\`\`\n$(grep -aE '^prompt=' "$RESULTS/spec.$mode.log" 2>/dev/null | sed 's/\\/\\\\/g')\n\`\`\`\n"
    parts+=("${mode} ${mstatus}: acc ${S[acceptance]} (${S[accepted]}/${S[offered]}), eq ${S[equal]}/${S[prompts]}+${S[near_tie]}tie, ${S[tps_spec]} vs ${S[tps_off]} tok/s ${S[speedup]}${flag:+, LOW-ACC}")
    unset S
  done
  summary="$(IFS=';'; echo "${parts[*]}")"
  summary="${summary//;/; }"
  add_row "spec" "$status" "$summary"
  DETAILS[spec]="$detail"
}

# ---------------------------------------------------------------- run
want graph  && check_graph
want bf16   && check_bf16
want marlin && check_marlin
want embed  && check_embed
want spec   && check_spec

# ---------------------------------------------------------------- report
GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
CUDAV="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -1)"
COMMIT="$(cd "$REPO_DIR" && git rev-parse --short HEAD 2>/dev/null || echo unknown)"
{
  echo "# CrabInfer runtime validation (${PROFILE} profile)"
  echo
  echo "- Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "- Commit: ${COMMIT}"
  echo "- GPU: ${GPU}"
  echo "- Driver: ${DRIVER}, CUDA: ${CUDAV}"
  echo "- Models: graph=\`${GRAPH_MODEL}\`, bf16=\`${BF16_MODEL}\`, marlin=\`${MARLIN_MODEL}\`, embed=\`${EMBED_MODEL}\`, spec=\`${SPEC_LABEL}\`"
  echo "- Raw logs: \`${RESULTS}\`"
  echo
  echo "| Check | Result | Numbers |"
  echo "|-------|--------|---------|"
  for r in "${ROWS[@]}"; do
    IFS='|' read -r c s n <<<"$r"
    echo "| ${c} | ${s} | ${n} |"
  done
  echo
  for r in "${ROWS[@]}"; do
    IFS='|' read -r c _ _ <<<"$r"
    echo "## ${c}"
    echo
    printf '%b\n' "${DETAILS[$c]:-}"
  done
} >"$REPORT"

log "report written to $REPORT"
FAILS=0
for r in "${ROWS[@]}"; do [[ "$r" == *"|FAIL|"* ]] && FAILS=$((FAILS + 1)); done
exit $((FAILS > 0 ? 1 : 0))
