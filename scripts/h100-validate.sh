#!/usr/bin/env bash
# Runtime validation of the four v1.0 claims that were never measured on hardware:
#   graph  - CUDA graph capture works and speeds up decode (vs --enforce-eager)
#   bf16   - --dtype auto resolves to BF16 on Ampere+/Hopper and serves correctly
#   marlin - GPTQ INT4 layers activate the Marlin kernel and decode fast
#   embed  - nomic-embed-text-v1.5 gives semantically sensible 768-d vectors
#
# Profiles:
#   (default) h100   : Qwen3-8B class models, expects a >=40 GB card (Vast.ai H100)
#   --local          : small models that fit a 6 GB card (RTX 3060 pre-validation)
#
# Usage:
#   scripts/h100-validate.sh [--local] [--results DIR] [--bin PATH] [--skip-build]
#                            [--only graph|bf16|marlin|embed] [--report PATH]
#
# Model overrides (env): GRAPH_MODEL BF16_MODEL MARLIN_MODEL EMBED_MODEL
# Requires: nvidia-smi, curl, python3, cargo (unless --bin/--skip-build).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="h100"
RESULTS=""
BIN=""
SKIP_BUILD=0
ONLY=""
REPORT=""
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
    -h|--help) sed -n 2,20p "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

case "$ONLY" in ""|graph|bf16|marlin|embed) ;; *) echo "--only must be graph|bf16|marlin|embed" >&2; exit 2;; esac

if [[ "$PROFILE" == "h100" ]]; then
  GRAPH_MODEL="${GRAPH_MODEL:-Qwen/Qwen3-8B}"
  BF16_MODEL="${BF16_MODEL:-Qwen/Qwen3-8B}"
  MARLIN_MODEL="${MARLIN_MODEL:-JunHowie/Qwen3-8B-GPTQ-Int4}"
  EMBED_MODEL="${EMBED_MODEL:-nomic-ai/nomic-embed-text-v1.5}"
  MARLIN_BASELINE_TOKS="0.23"   # v1.0 H100 naive dequant+matmul baseline
else
  GRAPH_MODEL="${GRAPH_MODEL:-$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf}"
  # 135M keeps the download tiny; override with Qwen/Qwen2.5-0.5B-Instruct if desired.
  BF16_MODEL="${BF16_MODEL:-HuggingFaceTB/SmolLM2-135M-Instruct}"
  MARLIN_MODEL="${MARLIN_MODEL:-Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4}"
  EMBED_MODEL="${EMBED_MODEL:-nomic-ai/nomic-embed-text-v1.5}"
  MARLIN_BASELINE_TOKS=""
fi

TS="$(date -u +%Y%m%dT%H%M%SZ)"
[[ -n "$RESULTS" ]] || RESULTS="./validation-results/${PROFILE}-${TS}"
mkdir -p "$RESULTS"
RESULTS="$(cd "$RESULTS" && pwd)"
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

want() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }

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

# ---------------------------------------------------------------- run
want graph  && check_graph
want bf16   && check_bf16
want marlin && check_marlin
want embed  && check_embed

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
  echo "- Models: graph=\`${GRAPH_MODEL}\`, bf16=\`${BF16_MODEL}\`, marlin=\`${MARLIN_MODEL}\`, embed=\`${EMBED_MODEL}\`"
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
