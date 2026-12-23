#!/usr/bin/env bash
# KV-cache quantization quality gate (phase 13; KVQ-02 int8, KVQ-04 k8v4).
#
# Method and frozen thresholds: docs/validation/kv-quality.md. Thresholds are
# read at evaluation time from docs/validation/kv-quality-thresholds.json and
# are never hard-coded here.
#
# For each gate model and each valid N it runs:
#   1. validity (16K model only, fp16 only, cached): greedy "The capital of France is"
#      contains "Paris" and harness fp16 PPL at N=2048 < 40; else its cells are BLOCKED
#   2. kv_quality harness: --ref fp16 --modes bf16[,<mode>]   (bf16 = noise floor)
#   3. needle (kv_needle.py) through the server with --kv-cache-dtype <mode>,
#      plus the fp16 needle baseline (cached in OUT_DIR)
#   4. chunked vs unchunked greedy (--max-num-batched-tokens 512 vs >= prompt) at ~7.8K
#   5. evaluation against the thresholds JSON, per cell, and the frozen verdict line
#
# Exit codes: 0 PASS, 1 FAIL, 2 PASS (8K only) with the 16K cell BLOCKED/not run,
#             4 PASS-RELAXED (k8v4 only), 3 usage/infrastructure error.
#
# GPU locking: either wrap the whole script in `flock /tmp/crabinfer-gpu.lock`, or set
# KVQ_GPU_LOCK=/tmp/crabinfer-gpu.lock: the script then builds unlocked and takes the
# lock once, before the first GPU step, holding it until it exits (every server's whole
# lifetime and every harness run are inside the lock; servers are killed on exit).
#
# Usage: kv_quality_gate.sh --mode <fp16|bf16|int8|k8v4> [--models smollm2-gguf,smollm2-st,qwen2.5-0.5b]
#        [--n 8192,16384] [--out-dir /tmp/crabinfer-kvq/<mode>] [--port 18095] [--skip-build]
#        [--only harness,needle,chunked]
# Env:   KVQ_FEATURES (default "cuda", "metal" with KVQ_DEVICE=metal; e.g. "cuda,flash-attn"),
#        KVQ_MODEL_<NAME> path overrides (NAME upper-cased, '-' and '.' -> '_'), KVQ_GPU_LOCK,
#        KVQ_CORPUS (corpus file; default <out-dir>/../corpus.txt, written by kv_needle.py).
#        KVQ_DEVICE   cuda (default) | metal. metal: harness --device metal, builds with
#                     --features metal, bf16 activations run as f16 (GGUF stays f32), the
#                     harness modes drop bf16 (Metal refuses BF16 KV), and every model's
#                     chunked check runs (no 6 GB skip). --mode bf16 is refused on metal.
#        KVQ_NF_SOURCE same (default: bf16 noise floor measured in the same harness run) | cpu:
#                     the bf16-vs-fp16 noise floor is measured by the same harness binary on
#                     --device cpu (same model, activation dtype, N, chunk and corpus) into
#                     harness-nf-<model>-<N>.json, in the background while the GPU steps run,
#                     and merged as modes.bf16 into harness-<model>-<N>.json before evaluation
#                     (the device run is kept as harness-<model>-<N>.metal.json). A failed or
#                     missing NF run makes the cell BLOCKED (no NF), never NF = 0.
#                     Required with KVQ_DEVICE=metal when the harness step runs.
#                     KVQ_NF_MODEL_<NAME> overrides the model path of the CPU NF run only (e.g.
#                     an F16 copy of a BF16 checkpoint: the CPU keeps BF16 weights as BF16, while
#                     Metal casts them to F16, so the copy gives the CPU the same activations).
#                     A valid NF JSON from an earlier run is reused when its .meta (model,
#                     dtype, N, corpus sha) matches; the commit that measured it is kept in
#                     the JSON and in gate-result.json's noise_floor_source (an NF is CPU
#                     work, so a later Metal-only fix does not invalidate it).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
THRESHOLDS="$ROOT/docs/validation/kv-quality-thresholds.json"
MODE=""
MODELS="smollm2-gguf,smollm2-st,qwen2.5-0.5b"
NS="8192,16384"
OUT_DIR=""
PORT="18095"
SKIP_BUILD=0
ONLY="harness,needle,chunked"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2;;
    --models) MODELS="$2"; shift 2;;
    --n) NS="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --skip-build) SKIP_BUILD=1; shift;;
    --only) ONLY="$2"; shift 2;;
    -h|--help) sed -n '2,46p' "$0"; exit 0;;
    *) echo "unknown arg $1" >&2; exit 3;;
  esac
done
case "$MODE" in fp16|bf16|int8|k8v4) ;; *) echo "need --mode fp16|bf16|int8|k8v4" >&2; exit 3;; esac
[[ -f "$THRESHOLDS" ]] || { echo "missing $THRESHOLDS" >&2; exit 3; }
OUT_DIR=${OUT_DIR:-/tmp/crabinfer-kvq/$MODE}
mkdir -p "$OUT_DIR"/bin "$OUT_DIR"/logs
DEVICE=${KVQ_DEVICE:-cuda}
NF_SOURCE=${KVQ_NF_SOURCE:-same}
case "$DEVICE" in cuda|metal) ;; *) echo "KVQ_DEVICE must be cuda or metal (got $DEVICE)" >&2; exit 3;; esac
case "$NF_SOURCE" in same|cpu) ;; *) echo "KVQ_NF_SOURCE must be same or cpu (got $NF_SOURCE)" >&2; exit 3;; esac
FEATURES=${KVQ_FEATURES:-$DEVICE}
want() { [[ ",$ONLY," == *",$1,"* ]]; }
if [[ "$DEVICE" == metal ]]; then
  [[ "$MODE" != bf16 ]] || { echo "--mode bf16: BF16 KV is refused on Metal" >&2; exit 3; }
  if want harness && [[ "$NF_SOURCE" != cpu ]]; then
    echo "KVQ_DEVICE=metal cannot measure the bf16 noise floor on the device; set KVQ_NF_SOURCE=cpu" >&2; exit 3
  fi
fi
# sha256 prefix (sha256sum on Linux and recent macOS, shasum -a 256 otherwise).
sha16() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-16; }

# ── Model registry: name -> path | activation dtype | max model len | extra server flags ──
model_path() {
  local key; key="KVQ_MODEL_$(echo "$1" | tr 'a-z.-' 'A-Z__')"
  if [[ -n "${!key:-}" ]]; then echo "${!key}"; return; fi
  case "$1" in
    smollm2-gguf) echo "$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf";;
    smollm2-st)   echo "$HOME/.crabinfer/models/smollm2-360m-instruct-st";;
    qwen2.5-0.5b) echo "$HOME/.crabinfer/models/qwen2.5-0.5b-instruct";;
    qwen3-0.6b)   echo "$HOME/.crabinfer/models/qwen3-0.6b";;
    *) echo "";;
  esac
}
model_dtype_cuda() { case "$1" in smollm2-gguf) echo f32;; *) echo bf16;; esac; }
# Metal serves bf16 checkpoints as f16 (the server's Metal auto dtype); GGUF stays f32.
model_dtype()  { local d; d=$(model_dtype_cuda "$1"); if [[ "$DEVICE" == metal && "$d" == bf16 ]]; then echo f16; else echo "$d"; fi; }
model_maxlen() { case "$1" in smollm2-gguf|smollm2-st) echo 8192;; *) echo 16384;; esac; }
model_flags()  { case "$1" in smollm2-gguf) echo "--enforce-eager";; *) echo "";; esac; }
# Chunked check feasibility on a 6 GB GPU: the single-shot arm materializes logits for
# every prompt token (7.7K x 151936 vocab x 4 B = 4.7 GB for Qwen) and OOMs.
model_chunked_skip() {
  if [[ "$DEVICE" == metal ]]; then echo ""; return; fi   # unified memory: the single-shot arm fits
  case "$1" in
    qwen2.5-0.5b|qwen3-0.6b) echo "single-shot ~7.7K prefill OOMs on 6 GB (full-vocab logits for every prompt token: 7.7K x 151936 x 4 B = 4.7 GB)";;
    *) echo "";;
  esac
}
is_16k_model() { [[ "$(model_maxlen "$1")" -ge 16384 ]]; }


# ── Build once, then run copies (concurrent source edits cannot change a running gate) ──
HARNESS="$OUT_DIR/bin/kv_quality"
SERVER="$OUT_DIR/bin/crabinfer-server"
if [[ $SKIP_BUILD -eq 0 ]]; then
  (
    cd "$ROOT"
    export CARGO_PROFILE_RELEASE_LTO=${CARGO_PROFILE_RELEASE_LTO:-off}
    export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-16}
    cargo build --release -p crabinfer-core --no-default-features --features "$FEATURES,providers" --example kv_quality
    cargo build --release -p crabinfer-server --no-default-features --features "$FEATURES"
  )
  TGT="${CARGO_TARGET_DIR:-$ROOT/target}/release"
  cp "$TGT/examples/kv_quality" "$HARNESS"
  cp "$TGT/crabinfer-server" "$SERVER"
  git -C "$ROOT" rev-parse --short HEAD > "$OUT_DIR/bin/commit"
  echo "$FEATURES" > "$OUT_DIR/bin/features"
fi
[[ -x "$HARNESS" && -x "$SERVER" ]] || { echo "binaries missing in $OUT_DIR/bin (drop --skip-build)" >&2; exit 3; }
export KVQ_GIT_COMMIT; KVQ_GIT_COMMIT=$(cat "$OUT_DIR/bin/commit" 2>/dev/null || echo unknown)

# ── GPU lock for the rest of the run (released when the script exits) ──
if [[ -n "${KVQ_GPU_LOCK:-}" ]]; then
  command -v flock >/dev/null 2>&1 || { echo "KVQ_GPU_LOCK set but flock is not installed" >&2; exit 3; }
  exec 9>>"$KVQ_GPU_LOCK"
  echo "waiting for GPU lock $KVQ_GPU_LOCK"
  flock 9
  echo "GPU lock held"
fi

# ── Corpus snapshot, shared by every mode run under the same parent dir (the cached
# fp16 needle baseline must see the same haystacks as the mode under test) ──
CORPUS="${KVQ_CORPUS:-$OUT_DIR/../corpus.txt}"
[[ -f "$CORPUS" ]] || python3 "$ROOT/scripts/kv_needle.py" --write-corpus "$CORPUS" >/dev/null
sha16 "$CORPUS" > "$OUT_DIR/corpus.sha256"

# ── Server lifecycle (one at a time; always killed on exit) ──
SERVER_PID=""
NF_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
  if [[ -n "$NF_PID" ]] && kill -0 "$NF_PID" 2>/dev/null; then pkill -P "$NF_PID" 2>/dev/null || true; kill "$NF_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM   # a signal must end the run, not resume it without its server

start_server() {  # start_server LOG MODEL KV EXTRA...
  local log="$1" model="$2" kv="$3"; shift 3
  local path; path=$(model_path "$model")
  # shellcheck disable=SC2046
  "$SERVER" --model "$path" --serving --port "$PORT" --dtype "$(model_dtype "$model")" \
    --kv-cache-dtype "$kv" --max-model-len "$(model_maxlen "$model")" $(model_flags "$model") "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then return 0; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  echo "server failed to start ($model kv=$kv $*)"; tail -20 "$log"; SERVER_PID=""; return 1
}
stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}


# ── 1. Validity (fp16 only), cached per model ──
validity_run() {  # model
  local m="$1" out="$OUT_DIR/../validity-$1.json" ok=1 reason="" text="" ppl=""
  start_server "$OUT_DIR/logs/validity-$m.log" "$m" fp16 --disable-prefix-cache || { reason="server failed to start"; ok=0; }
  if [[ $ok -eq 1 ]]; then
    text=$(curl -s "http://127.0.0.1:$PORT/v1/completions" -H 'content-type: application/json' \
      -d '{"model":"x","prompt":"The capital of France is","max_tokens":16,"temperature":0}' \
      | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["choices"][0].get("text",""))' 2>/dev/null || true)
  fi
  stop_server
  if [[ $ok -eq 1 ]]; then
    "$HARNESS" --model "$(model_path "$m")" --device "$DEVICE" --dtype "$(model_dtype "$m")" --ref fp16 --modes "" \
      --n 2048 --corpus "$CORPUS" --out "$OUT_DIR/logs/validity-ppl-$m.json" >/dev/null 2>"$OUT_DIR/logs/validity-ppl-$m.log" || true
    ppl=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ref"]["ppl"])' "$OUT_DIR/logs/validity-ppl-$m.json" 2>/dev/null || echo "")
  fi
  python3 - "$out" "$m" "$ok" "$reason" "$text" "$ppl" "$THRESHOLDS" <<'EOF'
import json, sys
out, m, ok, reason, text, ppl, thr = sys.argv[1:8]
v = json.load(open(thr))["validity"]
ppl_v = float(ppl) if ppl else None
paris = v["expect"] in text
ppl_ok = ppl_v is not None and ppl_v < v["max_ppl"]
valid = ok == "1" and paris and ppl_ok
if not valid and not reason:
    reason = "; ".join(r for r in [
        None if paris else f"greedy completion lacks {v['expect']!r}: {text[:80]!r}",
        None if ppl_ok else f"fp16 PPL at N={v['n']} = {ppl_v} (limit < {v['max_ppl']})"] if r)
json.dump({"model": m, "valid": valid, "reason": reason, "completion": text, "ppl_2048": ppl_v}, open(out, "w"), indent=2)
print(f"validity {m}: {'VALID' if valid else 'INVALID'} completion={text[:60]!r} ppl_2048={ppl_v} {reason}")
EOF
}

IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
IFS=',' read -r -a N_LIST <<< "$NS"
for m in "${MODEL_LIST[@]}"; do
  p=$(model_path "$m")
  [[ -e "$p" ]] || { echo "model $m not found at $p (set KVQ_MODEL_*)"; exit 3; }
  if is_16k_model "$m" && [[ ! -f "$OUT_DIR/../validity-$m.json" ]]; then
    echo "== validity: $m"
    validity_run "$m"
  fi
done

model_valid() {
  local f="$OUT_DIR/../validity-$1.json"
  [[ ! -f "$f" ]] && return 0
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["valid"] else 1)' "$f"
}

# ── 2. Harness ──
cand_modes() {
  if [[ "$NF_SOURCE" == cpu ]]; then echo "$MODE"; return; fi   # bf16 comes from the CPU NF run
  case "$MODE" in fp16) echo "bf16,fp16";; bf16) echo "bf16";; *) echo "bf16,$MODE";; esac
}
# ── 2a. CPU noise floor (KVQ_NF_SOURCE=cpu): one background job, sequential cells ──
nf_model_path() {  # KVQ_NF_MODEL_<NAME> or the gate model
  local key; key="KVQ_NF_MODEL_$(echo "$1" | tr 'a-z.-' 'A-Z__')"
  if [[ -n "${!key:-}" ]]; then echo "${!key}"; else model_path "$1"; fi
}
nf_meta() {  # model n -> identity of an NF measurement (the measuring commit is in the JSON)
  echo "model=$(nf_model_path "$1") dtype=$(model_dtype "$1") n=$2 corpus=$(cat "$OUT_DIR/corpus.sha256")"
}
nf_cells() {  # prints "model n" for every harness cell
  for m in "${MODEL_LIST[@]}"; do
    model_valid "$m" || continue
    for n in "${N_LIST[@]}"; do if (( n <= $(model_maxlen "$m") )); then echo "$m $n"; fi; done
  done
}
nf_run_all() {
  local m n out meta
  while read -r m n; do
    out="$OUT_DIR/harness-nf-$m-$n.json"; meta=$(nf_meta "$m" "$n")
    if [[ -f "$out.meta" && "$(sed 's/ commit=.*//' "$out.meta")" == "$meta" ]] && python3 -c 'import json,sys; sys.exit(0 if "bf16" in json.load(open(sys.argv[1])).get("modes", {}) else 1)' "$out" 2>/dev/null; then
      echo "== nf (cpu): $m N=$n reused ($out)"; continue
    fi
    rm -f "$out" "$out.meta"
    echo "== nf (cpu): $m N=$n dtype=$(model_dtype "$m") start $(date '+%H:%M:%S')"
    if "$HARNESS" --model "$(nf_model_path "$m")" --device cpu --dtype "$(model_dtype "$m")" \
        --ref fp16 --modes bf16 --n "$n" --corpus "$CORPUS" --out "$out" \
        >/dev/null 2>"$OUT_DIR/logs/harness-nf-$m-$n.log"; then
      echo "$meta" > "$out.meta"
      echo "== nf (cpu): $m N=$n done $(date '+%H:%M:%S')"
    else
      echo "== nf (cpu): $m N=$n FAILED: $(tail -1 "$OUT_DIR/logs/harness-nf-$m-$n.log")"
      rm -f "$out"
    fi
  done < <(nf_cells)
}
if want harness && [[ "$NF_SOURCE" == cpu ]]; then
  nf_run_all > "$OUT_DIR/logs/nf-cpu.txt" 2>&1 &
  NF_PID=$!
  echo "== nf (cpu): background job $NF_PID, progress in $OUT_DIR/logs/nf-cpu.txt"
fi

if want harness; then
  for m in "${MODEL_LIST[@]}"; do
    model_valid "$m" || { echo "== harness: $m BLOCKED (invalid)"; continue; }
    for n in "${N_LIST[@]}"; do
      (( n <= $(model_maxlen "$m") )) || continue
      out="$OUT_DIR/harness-$m-$n.json"
      echo "== harness: $m N=$n modes=$(cand_modes)"
      if ! "$HARNESS" --model "$(model_path "$m")" --device "$DEVICE" --dtype "$(model_dtype "$m")" \
          --ref fp16 --modes "$(cand_modes)" --n "$n" --corpus "$CORPUS" --out "$out" \
          >/dev/null 2>"$OUT_DIR/logs/harness-$m-$n.log"; then
        echo "   harness failed: $(tail -1 "$OUT_DIR/logs/harness-$m-$n.log")"
        echo "{\"error\": $(tail -1 "$OUT_DIR/logs/harness-$m-$n.log" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read().strip()))')}" > "$out"
      fi
      # The device run is kept as .<device>.json; harness-$m-$n.json is rebuilt by the NF merge.
      if [[ "$NF_SOURCE" == cpu ]]; then mv "$out" "$OUT_DIR/harness-$m-$n.$DEVICE.json"; fi
    done
  done
fi

# ── 3. Needle ──
needle_lengths() {  # model -> lengths for the requested N list
  python3 - "$THRESHOLDS" "$(model_maxlen "$1")" "$NS" <<'EOF'
import json, sys
L = json.load(open(sys.argv[1]))["needle"]["lengths"]
maxlen, ns = int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
out = []
if 8192 in ns: out.append(L["8k"])
if 16384 in ns and maxlen >= 16384: out.append(L["16k"])
print(",".join(str(x) for x in out))
EOF
}
needle_run() {  # model kv out
  local m="$1" kv="$2" out="$3" lens; lens=$(needle_lengths "$m")
  [[ -n "$lens" ]] || return 0
  start_server "$OUT_DIR/logs/needle-$m-$kv.log" "$m" "$kv" --disable-prefix-cache || {
    echo "{\"error\": \"server failed to start (kv=$kv)\"}" > "$out"; return 0; }
  python3 "$ROOT/scripts/kv_needle.py" --url "http://127.0.0.1:$PORT" --corpus "$CORPUS" \
    --lengths "$lens" --label "$m/$kv" --out "$out" > "$OUT_DIR/logs/needle-$m-$kv.txt" 2>&1 \
    || echo "{\"error\": $(tail -1 "$OUT_DIR/logs/needle-$m-$kv.txt" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read().strip()))')}" > "$out"
  stop_server
  tail -4 "$OUT_DIR/logs/needle-$m-$kv.txt" | sed 's/^/   /'
}
if want needle; then
  for m in "${MODEL_LIST[@]}"; do
    model_valid "$m" || { echo "== needle: $m BLOCKED (invalid)"; continue; }
    fp="$OUT_DIR/../needle-$m-fp16.json"   # fp16 baseline shared across mode runs
    if [[ ! -f "$fp" ]] || python3 -c 'import json,sys; sys.exit(0 if "error" in json.load(open(sys.argv[1])) else 1)' "$fp"; then
      echo "== needle: $m fp16 (baseline)"
      needle_run "$m" fp16 "$fp"
    fi
    if [[ "$MODE" != fp16 ]]; then
      echo "== needle: $m $MODE"
      needle_run "$m" "$MODE" "$OUT_DIR/needle-$m-$MODE.json"
    else
      cp "$fp" "$OUT_DIR/needle-$m-fp16.json"
    fi
  done
fi

# ── 4. Chunked vs unchunked ──
chunked_request() {  # model reps max_tokens out
  python3 - "$CORPUS" "$2" "$3" "$4" <<'EOF'
import json, sys
corpus, chars, max_tokens, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
text = open(corpus, encoding="utf-8").read()[:chars]
text = text[: text.rfind("\n") + 1] or text
prompt = text + "\nSummarize the files above in one paragraph."
json.dump({"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
           "temperature": 0, "logprobs": True, "top_logprobs": 2}, open(out, "w"))
EOF
}
post_chat() { curl -s -o "$2" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @"$1"; }
chunked_run() {  # model kv out
  local m="$1" kv="$2" out="$3" w="$OUT_DIR/logs/chunked-$1-$2"
  local tokens; tokens=$(python3 -c 'import json; print(json.load(open("'"$THRESHOLDS"'"))["chunked_tokens"])')
  local small; small=$(python3 -c 'import json; print(json.load(open("'"$THRESHOLDS"'"))["chunked_small_batch"])')
  mkdir -p "$w"
  # Single-shot arm: 8192 >= the ~7.6-7.9K prompt. Not max-model-len: a 16K token
  # budget inflates the activation reserve and can starve the KV budget on 6 GB.
  start_server "$w/b.log" "$m" "$kv" --disable-prefix-cache --max-num-batched-tokens 8192 || {
    echo "{\"error\": \"server failed to start\"}" > "$out"; return 0; }
  # Size the prompt to ~7.6-7.9K tokens with the last 512-chunk >= 17 tokens.
  local chars=20000 n=0 code
  for _ in $(seq 1 10); do
    chunked_request "$m" "$chars" 1 "$w/probe.json"
    code=$(post_chat "$w/probe.json" "$w/probe.out")
    [[ "$code" == 200 ]] || { echo "{\"error\": \"probe HTTP $code\"}" > "$out"; stop_server; return 0; }
    n=$(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["usage"]["prompt_tokens"] if r["usage"].get("completion_tokens") else -1)' "$w/probe.out")
    (( n > 0 )) || { echo "{\"error\": \"probe generated no tokens (server timeout?)\"}" > "$out"; stop_server; return 0; }
    if (( n >= 7600 && n <= 7900 && n % small >= 17 )); then break; fi
    chars=$(python3 -c "import sys; c,n=int(sys.argv[1]),int(sys.argv[2]); t=7750+(0 if n%512>=17 else 40); print(max(1000,int(c*t/n)))" "$chars" "$n")
  done
  (( n >= 7600 && n <= 7900 && n % small >= 17 )) || { echo "{\"error\": \"could not size prompt (last $n)\"}" > "$out"; stop_server; return 0; }
  chunked_request "$m" "$chars" "$tokens" "$w/req.json"
  local code_b; code_b=$(post_chat "$w/req.json" "$w/b.out")
  stop_server
  start_server "$w/a.log" "$m" "$kv" --disable-prefix-cache --max-num-batched-tokens "$small" || {
    echo "{\"error\": \"server failed to start (small batch)\"}" > "$out"; return 0; }
  local code_a; code_a=$(post_chat "$w/req.json" "$w/a.out")
  stop_server
  python3 - "$w/a.out" "$code_a" "$w/b.out" "$code_b" "$n" "$out" <<'EOF'
import json, sys
a_path, a_code, b_path, b_code, n, out = sys.argv[1:7]
res = {"prompt_tokens": int(n)}
arms = {}
for name, path, code in (("chunked", a_path, a_code), ("single", b_path, b_code)):
    if code != "200":
        res["error"] = f"{name}: HTTP {code}: {open(path).read()[:200]}"
        json.dump(res, open(out, "w"), indent=2); sys.exit(0)
    ch = json.load(open(path))["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content") or []
    arms[name] = {"tokens": [x["token"] for x in lp], "text": ch["message"].get("content") or "",
                  "finish_reason": ch.get("finish_reason")}
    if not lp:
        # A timed-out request comes back as 200 with no tokens: not a comparison.
        res["error"] = f"{name}: no tokens generated (finish_reason {ch.get('finish_reason')})"
        json.dump(res, open(out, "w"), indent=2); print(f"   {res['error']}"); sys.exit(0)
ta, tb = arms["chunked"]["tokens"], arms["single"]["tokens"]
prefix = 0
while prefix < min(len(ta), len(tb)) and ta[prefix] == tb[prefix]:
    prefix += 1
res.update({"identical_prefix": prefix, "len_chunked": len(ta), "len_single": len(tb),
            "identical_text": arms["chunked"]["text"] == arms["single"]["text"],
            "text_chunked": arms["chunked"]["text"][:300], "text_single": arms["single"]["text"][:300]})
json.dump(res, open(out, "w"), indent=2)
print(f"   prompt {n} tokens, identical prefix {prefix} (lens {len(ta)}/{len(tb)})")
EOF
}
if want chunked; then
  for m in "${MODEL_LIST[@]}"; do
    model_valid "$m" || { echo "== chunked: $m BLOCKED (invalid)"; continue; }
    skip=$(model_chunked_skip "$m")
    if [[ -n "$skip" && -z "${KVQ_FORCE_CHUNKED:-}" ]]; then
      echo "== chunked: $m SKIPPED ($skip)"
      python3 -c 'import json,sys; json.dump({"skipped": sys.argv[1]}, open(sys.argv[2], "w"))' "$skip" "$OUT_DIR/chunked-$m-$MODE.json"
      continue
    fi
    echo "== chunked: $m kv=$MODE"
    chunked_run "$m" "$MODE" "$OUT_DIR/chunked-$m-$MODE.json"
  done
fi

# ── 4b. Merge the CPU noise floor (KVQ_NF_SOURCE=cpu) ──
if want harness && [[ "$NF_SOURCE" == cpu ]]; then
  if [[ -n "$NF_PID" ]]; then
    echo "== nf (cpu): waiting for background job $NF_PID"
    wait "$NF_PID" || true
    NF_PID=""
    sed 's/^/   /' "$OUT_DIR/logs/nf-cpu.txt"
  fi
  while read -r m n; do
    python3 - "$OUT_DIR/harness-$m-$n.$DEVICE.json" "$OUT_DIR/harness-nf-$m-$n.json" \
        "$OUT_DIR/harness-$m-$n.json" "$(model_dtype "$m")" "$n" "$(cat "$OUT_DIR/corpus.sha256")" "$(nf_model_path "$m")" <<'EOF'
import json, sys
dev_path, nf_path, out, dtype, n, sha, nf_model = sys.argv[1:8]
def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None
h, nf = load(dev_path), load(nf_path)
if h is None:
    h = {"error": f"missing {dev_path}"}
if "error" not in h:
    bf = ((nf or {}).get("modes") or {}).get("bf16")
    if bf is None or int((nf or {}).get("n", -1)) != int(n) or (nf or {}).get("dtype") != dtype:
        h["nf_error"] = f"CPU noise floor missing or mismatched ({nf_path})"
        h["modes"].pop("bf16", None)
    else:
        h["modes"]["bf16"] = bf
        h["noise_floor_source"] = (f"cpu harness bf16 vs fp16, dtype {dtype}, N {n}, corpus {sha}, "
                                   f"commit {nf.get('git_commit')}, file {nf_path.rsplit('/', 1)[-1]}, model {nf_model.rstrip('/').rsplit('/', 1)[-1]}")
        h["noise_floor_ref_ppl_cpu"] = nf["ref"]["ppl"]
json.dump(h, open(out, "w"), indent=2)
print(f"   nf merge {out.rsplit('/', 1)[-1]}: {h.get('noise_floor_source') or h.get('nf_error') or h.get('error')}")
EOF
  done < <(nf_cells)
fi

# ── 5. Evaluate ──
set +e
export KVQ_EVAL_DEVICE="$DEVICE" KVQ_EVAL_NF_SOURCE="$NF_SOURCE"
python3 - "$THRESHOLDS" "$OUT_DIR" "$MODE" "$MODELS" "$NS" <<'EOF'
import json, os, sys
thr_path, out_dir, mode, models, ns = sys.argv[1:6]
T = json.load(open(thr_path))
models = [m for m in models.split(",") if m]
ns = [int(x) for x in ns.split(",") if x]
codes = T["verdicts"]
gate_mode = T.get("self_test_modes", {}).get(mode, mode)
tiers = ["strict", "relaxed"] if gate_mode == "k8v4" else ["int8"]
def tier_metrics(tier):
    return T["modes"]["k8v4"][tier] if gate_mode == "k8v4" else T["modes"]["int8"]
def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None
def maxlen(m):
    return 8192 if m in ("smollm2-gguf", "smollm2-st") else 16384
def needle_len(n):
    return T["needle"]["lengths"]["8k" if n == 8192 else "16k"]

def limit(spec, nf, kind):
    lim = spec["limit"]
    k = spec.get("nf_mult")
    if kind == "top1":
        if k is not None and nf is not None:
            lim = min(lim, 1 - k * nf)
        if "hard_min" in spec:
            lim = max(lim, spec["hard_min"])
    else:
        if k is not None and nf is not None:
            lim = max(lim, k * nf)
        if "hard_max" in spec:
            lim = min(lim, spec["hard_max"])
    return lim

cells = []
for m in models:
    val = load(os.path.join(out_dir, "..", f"validity-{m}.json"))
    for n in ns:
        if n > maxlen(m):
            continue
        cell = {"model": m, "n": n, "checks": [], "status": "PASS",
                "device": os.environ.get("KVQ_EVAL_DEVICE", "cuda")}
        cells.append(cell)
        if val is not None and not val.get("valid", False):
            cell["status"] = "BLOCKED"; cell["reason"] = val.get("reason", "invalid model"); continue
        h = load(os.path.join(out_dir, f"harness-{m}-{n}.json"))
        if os.environ.get("KVQ_EVAL_NF_SOURCE", "same") == "same":
            cell["noise_floor_source"] = "same device"
        else:
            cell["noise_floor_source"] = (h or {}).get("noise_floor_source") or "none"
        # A missing noise floor is never NF = 0: the cell cannot be evaluated.
        if h and "error" not in h and T["noise_floor_mode"] not in h.get("modes", {}):
            cell["status"] = "BLOCKED"
            cell["reason"] = "no NF: " + h.get("nf_error", f"modes.{T['noise_floor_mode']} missing in harness output")
            continue
        def add(name, ok, value, lim, tier=None, gated=True):
            cell["checks"].append({"check": name, "tier": tier, "value": value, "limit": lim, "pass": bool(ok), "gated": gated})
        if not h or "error" in h:
            add("harness", False, (h or {}).get("error", "missing"), None)
        else:
            nfm = h["modes"].get(T["noise_floor_mode"], {})
            nf = {"ppl": abs(nfm.get("ppl_rel_delta", 0.0)), "top1": 1 - nfm.get("top1_agreement", 1.0),
                  "kl": nfm.get("mean_kl", 0.0)}
            cell["noise_floor"] = nf
            cm = h["modes"].get(mode)
            if cm is None:
                add("harness", False, f"mode {mode} missing in harness output", None)
            else:
                cell["metrics"] = cm
                for tier in tiers:
                    tm = tier_metrics(tier)
                    l_ppl = limit(tm["ppl_rel_delta"], nf["ppl"], "ppl")
                    l_top = limit(tm["top1_agreement"], nf["top1"], "top1")
                    l_kl = limit(tm["mean_kl"], nf["kl"], "kl")
                    add("ppl_rel_delta", abs(cm["ppl_rel_delta"]) <= l_ppl, cm["ppl_rel_delta"], l_ppl, tier)
                    add("top1_agreement", cm["top1_agreement"] >= l_top, cm["top1_agreement"], l_top, tier)
                    add("mean_kl", cm["mean_kl"] <= l_kl, cm["mean_kl"], l_kl, tier)
        # needle
        L = str(needle_len(n))
        fp = load(os.path.join(out_dir, "..", f"needle-{m}-fp16.json"))
        nm = load(os.path.join(out_dir, f"needle-{m}-{mode}.json"))
        if fp is None and nm is None:
            pass  # needle not run for this gate invocation
        elif not fp or "error" in fp or not nm or "error" in nm:
            add("needle", False, (fp or {}).get("error") or (nm or {}).get("error") or "missing", None)
        elif fp.get("corpus_sha16") and nm.get("corpus_sha16") and fp["corpus_sha16"] != nm["corpus_sha16"]:
            add("needle", False, "corpus mismatch vs cached fp16 needle (delete it and rerun)", None)
        else:
            key = lambda c: (c["length"], c["depth"], c["seed"])
            fpc = {key(c): c["pass"] for c in fp["cases"] if str(c["length"]) == L}
            mc = {key(c): c["pass"] for c in nm["cases"] if str(c["length"]) == L}
            fp_pass = sum(fpc.values())
            informative = fp_pass >= T["needle"]["min_fp16_pass_per_cell"]
            missed = [k for k, v in fpc.items() if v and not mc.get(k, False)]
            cell["needle"] = {"length": int(L), "fp16_pass": fp_pass, "mode_pass": sum(mc.values()),
                              "cases": len(fpc), "informative": informative, "missed": missed}
            if informative:
                add("needle", not missed, f"{sum(mc.values())}/{len(mc)} (fp16 {fp_pass}/{len(fpc)})", "every fp16 pass")
            else:
                add("needle", True, f"uninformative: fp16 {fp_pass}/{len(fpc)}", f">= {T['needle']['min_fp16_pass_per_cell']} fp16 passes", gated=False)
        # chunked check (8K cell of each model)
        if n == 8192:
            c = load(os.path.join(out_dir, f"chunked-{m}-{mode}.json"))
            if c is not None:
                gated = mode in T["chunked_gated_modes"]
                cip = T["chunked_identical_prefix"]
                req = cip.get(mode, cip.get(gate_mode))
                if "skipped" in c:
                    add("chunked", True, "SKIPPED: " + c["skipped"], req, gated=False)
                elif "error" in c:
                    add("chunked", False, c["error"], req, gated=gated)
                else:
                    k = min(req, c["len_chunked"], c["len_single"])
                    # If either arm stopped before `req` tokens, both must stop at the same place.
                    early = min(c["len_chunked"], c["len_single"]) < req
                    ok = c["identical_prefix"] >= k and (not early or c["len_chunked"] == c["len_single"])
                    add("chunked", ok, f"prefix {c['identical_prefix']} (lens {c['len_chunked']}/{c['len_single']})", req, gated=gated)

# Cell status per tier
def cell_ok(cell, tier):
    if cell["status"] == "BLOCKED":
        return None
    return all(ch["pass"] for ch in cell["checks"] if ch["gated"] and ch["tier"] in (None, tier))
any_needle_informative = any(c.get("needle", {}).get("informative") for c in cells)
needle_ran = any("needle" in c or any(ch["check"] == "needle" for ch in c["checks"]) for c in cells)

def verdict_for(tier):
    vals = [cell_ok(c, tier) for c in cells]
    if any(v is False for v in vals) or not any(v for v in vals):
        return False, False
    if needle_ran and not any_needle_informative:
        return False, False
    has16 = any(c["n"] >= 16384 and cell_ok(c, tier) for c in cells)
    return True, has16

ok, has16 = verdict_for(tiers[0])
sc = "SC4" if gate_mode == "k8v4" else "SC3"
if ok:
    verdict, code = ("Verdict: PASS", codes["PASS"]) if has16 else (f"Verdict: PASS (8K only), {sc} partial", codes["PASS_8K_ONLY"])
elif len(tiers) > 1 and verdict_for(tiers[1])[0]:
    verdict, code = "Verdict: PASS-RELAXED", codes["PASS_RELAXED"]
else:
    verdict, code = "Verdict: FAIL", codes["FAIL"]

print(f"\nKV quality gate: mode={mode} (thresholds: {gate_mode}, version {T['version']})")
print(f"{'model':<14} {'N':>6} {'check':<16} {'tier':<8} {'value':<34} {'limit':<22} result")
for c in cells:
    if c["status"] == "BLOCKED":
        print(f"{c['model']:<14} {c['n']:>6} {'-':<16} {'-':<8} {'BLOCKED: ' + c.get('reason','')[:60]}")
        continue
    for ch in c["checks"]:
        v = ch["value"]; v = f"{v:.6g}" if isinstance(v, float) else str(v)
        l = ch["limit"]; l = f"{l:.6g}" if isinstance(l, float) else str(l)
        res = ("PASS" if ch["pass"] else "FAIL") + ("" if ch["gated"] else " (info)")
        print(f"{c['model']:<14} {c['n']:>6} {ch['check']:<16} {str(ch['tier'] or '-'):<8} {v[:34]:<34} {l[:22]:<22} {res}")
if needle_ran and not any_needle_informative:
    print("needle: no informative cell (fp16 passes < min per cell everywhere) -> FAIL")
if not has16 and ok:
    print("16K: no valid 16K cell (BLOCKED or not requested)")
print(verdict)
# Per-cell status reflects the gated checks of the strict tier (it used to stay
# "PASS" for any non-BLOCKED cell, even one whose checks failed).
for c in cells:
    if c["status"] != "BLOCKED":
        c["status"] = "PASS" if cell_ok(c, tiers[0]) else "FAIL"
json.dump({"mode": mode, "thresholds_version": T["version"], "verdict": verdict, "exit_code": code,
           "cells": cells, "needle_informative": any_needle_informative},
          open(os.path.join(out_dir, "gate-result.json"), "w"), indent=2)
sys.exit(code)
EOF
rc=$?
exit $rc
