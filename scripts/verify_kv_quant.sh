#!/usr/bin/env bash
# End-to-end KV / long-context checks on a real GPU (Phase 13).
#
# Checks (select with --check NAME; later plans add more):
#   chunked  An ~8K-token prompt gives the same greedy output with
#            --max-num-batched-tokens 512 (16 prefill chunks, each attending to
#            the cached context) and 8192 (single-shot prefill), both with
#            --kv MODE. PASS iff both arms return 200 and the texts are
#            byte-identical, or at least the first chunked_identical_prefix[MODE]
#            (thresholds JSON: fp16 32, int8 32, k8v4 16) of 64 tokens are
#            identical (divergence index and top-1/top-2 logprob margins of both
#            arms are printed).
#   blocks   (13-06) Startup KV blocks at the same --gpu-memory-utilization 0.5:
#            fp16 arm, then --kv MODE. PASS iff blocks(MODE)/blocks(fp16) >= 1.85
#            (int8) / 2.3 (k8v4), allocated <= budget and one completion
#            succeeds in both arms.
#   vram     (13-06) Equal block count, measured VRAM: fp16 with
#            --kv-cache-memory-bytes 1 GiB gives n blocks; MODE with
#            n * bytes_per_block(MODE) must give n blocks too. PASS iff the
#            nvidia-smi used-MiB drop (fp16 - MODE, idle after /health) is >= 85%
#            of n * (bpb_fp16 - bpb_MODE), and both arms serve a completion.
#
# The caller holds the GPU lock: flock /tmp/crabinfer-gpu.lock scripts/verify_kv_quant.sh ...
#
# Usage: verify_kv_quant.sh --check chunked|blocks|vram [--kv MODE (default int8)]
#        [--model PATH] [--model-dtype f32] [--server-bin PATH]
#        [--server-features cuda] [--expect-fa2] [--gpu-util 0.8 (chunked)] [--port 18093] [--tokens 64]
#   Without --server-bin, crabinfer-server is built (release, --no-default-features
#   --features <server-features>) into ${CARGO_TARGET_DIR:-target}/release.
#   --expect-fa2 (chunked): every arm must raise
#   crabinfer_attention_fa2_varlen_calls_total and log "FA2 varlen prefill active".
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHECK=""
MODEL="$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf"
BIN=""
PORT="18093"
TOKENS="64"
KV="int8"
MODEL_DTYPE="f32"
FEATURES="cuda"
EXPECT_FA2=0
# chunked: headroom for the single-shot ~8K prefill (full-vocab logits for every
# prompt token); at the server default 0.9 a 6 GB GPU OOMs for fp16 and int8 alike.
CHUNKED_GPU_UTIL="0.8"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --server-bin) BIN="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --tokens) TOKENS="$2"; shift 2;;
    --kv) KV="$2"; shift 2;;
    --model-dtype) MODEL_DTYPE="$2"; shift 2;;
    --server-features) FEATURES="$2"; shift 2;;
    --expect-fa2) EXPECT_FA2=1; shift;;
    --gpu-util) CHUNKED_GPU_UTIL="$2"; shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[[ -n "$CHECK" ]] || { echo "need --check NAME (chunked|blocks|vram)" >&2; exit 2; }
[[ -e "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 2; }
# Frozen in 13-05 (docs/validation/kv-quality-thresholds.json).
THRESHOLDS="$ROOT/docs/validation/kv-quality-thresholds.json"
MIN_PREFIX=$(python3 -c 'import json,sys; t=json.load(open(sys.argv[1]))["chunked_identical_prefix"]; print(t.get(sys.argv[2], t["fp16"]))' "$THRESHOLDS" "$KV")

if [[ -z "$BIN" ]]; then
  ( cd "$ROOT" && cargo build --release -p crabinfer-server --no-default-features --features "$FEATURES" )
  BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/crabinfer-server"
fi
[[ -x "$BIN" ]] || { echo "server binary not executable: $BIN" >&2; exit 2; }

WORK=$(mktemp -d)
SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

start_server() {
  local log="$1"; shift
  "$BIN" --model "$MODEL" --serving --port "$PORT" "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then return 0; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  echo "server failed to start ($*)"; tail -30 "$log"; exit 1
}

stop_server() {
  local pid="$SERVER_PID"
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  SERVER_PID=""
  if kill -0 "$pid" 2>/dev/null; then echo "server $pid did not exit"; exit 1; fi
}

# write_request REPS MAX_TOKENS OUT: deterministic prompt of REPS numbered
# copies of the README head (repo text), greedy, logprobs with top-2.
write_request() {
  python3 - "$ROOT/README.md" "$1" "$2" "$3" <<'EOF'
import json, sys
readme, reps, max_tokens, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
para = "".join(open(readme, encoding="utf-8").read().splitlines(True)[:40])
body = "".join(f"Section {i}.\n{para}\n" for i in range(reps))
prompt = body + "\nSummarize the sections above in one sentence."
json.dump({"model": "x", "messages": [{"role": "user", "content": prompt}],
           "max_tokens": max_tokens, "temperature": 0, "logprobs": True, "top_logprobs": 2},
          open(out, "w"))
EOF
}

# post REQ OUT: prints the HTTP status, response body in OUT.
post() {
  curl -s -o "$2" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' -d @"$1"
}

prompt_tokens() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens"])' "$1"; }

# metric NAME: value of an unlabelled /metrics sample (empty if absent).
metric() {
  curl -sf "http://127.0.0.1:$PORT/metrics" | awk -v n="$1" '$1 == n { print $NF; exit }'
}

# fa2_calls: crabinfer_attention_fa2_varlen_calls_total (0 if absent).
fa2_calls() { local v; v=$(metric crabinfer_attention_fa2_varlen_calls_total); echo "${v:-0}"; }

# expect_fa2_rose ARM BEFORE LOG: with --expect-fa2, the counter must have
# risen since BEFORE and the server log must show the one-time FA2 line.
FA2_REPORT=""
expect_fa2_rose() {
  (( EXPECT_FA2 )) || return 0
  local after; after=$(fa2_calls)
  local logged=no; grep -q "FA2 varlen prefill active" "$3" && logged=yes
  FA2_REPORT+="  arm $1: fa2_varlen_calls $2 -> $after, log line: $logged"$'\n'
  if ! python3 -c 'import sys; sys.exit(0 if float(sys.argv[2]) > float(sys.argv[1]) else 1)' "$2" "$after" || [[ $logged != yes ]]; then
    printf "%s" "$FA2_REPORT"; echo "VERDICT: FAIL (FA2 expected but not observed in arm $1)"; exit 1
  fi
}

check_chunked() {
  # Prefix caching off: the sizing probes share the prompt, and a prefix hit
  # would turn arm B into "cached prefix + short suffix" instead of a
  # single-shot prefill.
  local common=(--dtype "$MODEL_DTYPE" --kv "$KV" --max-model-len 8192 --enforce-eager --disable-prefix-cache
                --gpu-memory-utilization "$CHUNKED_GPU_UTIL")
  echo "== chunked check: --kv $KV, --dtype $MODEL_DTYPE, required identical prefix $MIN_PREFIX/$TOKENS"
  local lo=7600 hi=8100

  echo "== arm B (--max-num-batched-tokens 8192): sizing the prompt to [$lo, $hi] tokens"
  start_server "$WORK/b.log" "${common[@]}" --max-num-batched-tokens 8192
  local reps=12 n=0 code
  for _ in $(seq 1 8); do
    write_request "$reps" 1 "$WORK/probe.json"
    code=$(post "$WORK/probe.json" "$WORK/probe.out")
    [[ "$code" == 200 ]] || { echo "probe HTTP $code: $(head -c 300 "$WORK/probe.out")"; tail -20 "$WORK/b.log"; nvidia-smi; exit 1; }
    n=$(prompt_tokens "$WORK/probe.out")
    echo "  reps=$reps prompt_tokens=$n"
    (( n >= lo && n <= hi )) && break
    reps=$(python3 -c "import sys; r,n=int(sys.argv[1]),int(sys.argv[2]); print(max(1, int(r * 7850 / n)))" "$reps" "$n")
  done
  (( n >= lo && n <= hi )) || { echo "could not size prompt into [$lo, $hi] (last $n)"; exit 1; }
  write_request "$reps" "$TOKENS" "$WORK/req.json"
  local f0; f0=$(fa2_calls)
  local code_b; code_b=$(post "$WORK/req.json" "$WORK/b.out")
  expect_fa2_rose B "$f0" "$WORK/b.log"
  stop_server

  echo "== arm A (--max-num-batched-tokens 512)"
  start_server "$WORK/a.log" "${common[@]}" --max-num-batched-tokens 512
  f0=$(fa2_calls)
  local code_a; code_a=$(post "$WORK/req.json" "$WORK/a.out")
  expect_fa2_rose A "$f0" "$WORK/a.log"
  stop_server
  if [[ -n "$FA2_REPORT" ]]; then printf "FA2:\n%s" "$FA2_REPORT"; fi

  python3 - "$WORK/a.out" "$code_a" "$WORK/b.out" "$code_b" "$TOKENS" "$MIN_PREFIX" <<'EOF'
import hashlib, json, sys
a_path, a_code, b_path, b_code, tokens, min_prefix = sys.argv[1:7]
tokens, min_prefix = int(tokens), int(min_prefix)
arms = []
for name, bt, path, code in (("A", 512, a_path, a_code), ("B", 8192, b_path, b_code)):
    if code != "200":
        print(f"arm {name}: HTTP {code}: {open(path).read()[:300]}")
        print("VERDICT: FAIL (non-200)")
        sys.exit(1)
    r = json.load(open(path))
    ch = r["choices"][0]
    text = ch["message"].get("content") or ""
    lp = (ch.get("logprobs") or {}).get("content") or []
    arms.append(dict(name=name, bt=bt, text=text, lp=lp, usage=r.get("usage", {})))
a, b = arms
ta, tb = [x["token"] for x in a["lp"]], [x["token"] for x in b["lp"]]
prefix = 0
while prefix < min(len(ta), len(tb)) and ta[prefix] == tb[prefix]:
    prefix += 1
identical = a["text"] == b["text"]
print(f"\n{'arm':<4} {'batched_tokens':<15} {'prompt_tokens':<14} {'completion_tokens':<18} {'sha256(text)':<18} identical_prefix")
for x in arms:
    u = x["usage"]
    print(f"{x['name']:<4} {x['bt']:<15} {u.get('prompt_tokens','?'):<14} {u.get('completion_tokens','?'):<18} "
          f"{hashlib.sha256(x['text'].encode()).hexdigest()[:16]:<18} {prefix}/{len(x['lp'])} (max_tokens {tokens})")
print(f"\ntext (A): {a['text'][:200]!r}")
if not identical:
    print(f"text (B): {b['text'][:200]!r}")
    for x in arms:
        if prefix < len(x["lp"]):
            e = x["lp"][prefix]
            top = e.get("top_logprobs") or []
            margin = (top[0]["logprob"] - top[1]["logprob"]) if len(top) >= 2 else float("nan")
            print(f"arm {x['name']} @ token {prefix}: chose {e['token']!r} lp={e['logprob']:.4f} "
                  f"top={[(t['token'], round(t['logprob'], 4)) for t in top]} top1-top2 margin={margin:.4f}")
if identical:
    print("VERDICT: PASS (identical)")
    sys.exit(0)
if prefix >= min_prefix:
    print(f"VERDICT: PASS (prefix {prefix}/{tokens})")
    sys.exit(0)
print(f"VERDICT: FAIL (prefix {prefix}/{tokens} < {min_prefix})")
sys.exit(1)
EOF
}

# one_completion OUT: one short greedy chat completion; prints the HTTP code.
one_completion() {
  python3 -c 'import json,sys; json.dump({"model":"x","messages":[{"role":"user","content":"Name three colors."}],"max_tokens":16,"temperature":0}, open(sys.argv[1],"w"))' "$WORK/one.json"
  post "$WORK/one.json" "$1"
}

# completion_len OUT: characters of the completion text (0 on any error).
completion_len() {
  python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["choices"][0]["message"].get("content") or ""))' "$1" 2>/dev/null || echo 0
}

check_blocks() {
  local common=(--dtype "$MODEL_DTYPE" --gpu-memory-utilization 0.5 --max-model-len 8192 --enforce-eager)
  local min_ratio
  case "$KV" in
    int8) min_ratio=1.85;;
    k8v4) min_ratio=2.3;;
    *) echo "--check blocks needs --kv int8|k8v4" >&2; exit 2;;
  esac
  local arm blocks alloc budget bpb code len ok=1
  local -A B
  printf "%-6s %-8s %-16s %-16s %-16s %s\n" arm blocks bytes_per_block allocated_bytes budget_bytes completion > "$WORK/blocks.tbl"
  for arm in fp16 "$KV"; do
    start_server "$WORK/blocks-$arm.log" "${common[@]}" --kv "$arm"
    blocks=$(metric crabinfer_kv_cache_blocks_total)
    alloc=$(metric crabinfer_kv_allocated_bytes)
    budget=$(metric crabinfer_kv_budget_bytes)
    bpb=$(metric crabinfer_kv_bytes_per_block)
    code=$(one_completion "$WORK/blocks-$arm.out")
    stop_server
    len=$(completion_len "$WORK/blocks-$arm.out")
    printf "%-6s %-8s %-16s %-16s %-16s HTTP %s, %s chars\n" "$arm" "$blocks" "$bpb" "$alloc" "$budget" "$code" "$len" >> "$WORK/blocks.tbl"
    [[ "$code" == 200 && "$len" -gt 0 ]] || { echo "arm $arm: completion failed (HTTP $code)"; ok=0; }
    python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$alloc" "$budget" \
      || { echo "arm $arm: allocated $alloc > budget $budget"; ok=0; }
    B[$arm]=$blocks
  done
  echo; cat "$WORK/blocks.tbl"
  local ratio
  ratio=$(python3 -c 'import sys; print(f"{int(sys.argv[2]) / int(sys.argv[1]):.4f}")' "${B[fp16]}" "${B[$KV]}")
  echo "blocks ratio $KV/fp16 = $ratio (required >= $min_ratio)"
  if (( ok )) && python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$ratio" "$min_ratio"; then
    echo "VERDICT: PASS"
  else
    echo "VERDICT: FAIL"; exit 1
  fi
}

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

check_vram() {
  local common=(--dtype "$MODEL_DTYPE" --max-model-len 8192 --enforce-eager)
  local bytes=$((1 << 30))
  case "$KV" in int8|k8v4) ;; *) echo "--check vram needs --kv int8|k8v4" >&2; exit 2;; esac
  # Arm fp16: n blocks at 1 GiB.
  start_server "$WORK/vram-fp16.log" "${common[@]}" --kv fp16 --kv-cache-memory-bytes "$bytes"
  sleep 3
  local used16 n bpb16 code16
  used16=$(vram_used)
  n=$(metric crabinfer_kv_cache_blocks_total)
  bpb16=$(metric crabinfer_kv_bytes_per_block)
  code16=$(one_completion "$WORK/vram-fp16.out")
  stop_server
  # Probe the quantized bytes per block, then pin MODE to exactly n blocks.
  start_server "$WORK/vram-probe.log" "${common[@]}" --kv "$KV" --kv-cache-memory-bytes "$bytes"
  local bpbq; bpbq=$(metric crabinfer_kv_bytes_per_block)
  stop_server
  start_server "$WORK/vram-$KV.log" "${common[@]}" --kv "$KV" --kv-cache-memory-bytes "$((n * bpbq))"
  sleep 3
  local usedq nq codeq
  usedq=$(vram_used)
  nq=$(metric crabinfer_kv_cache_blocks_total)
  codeq=$(one_completion "$WORK/vram-$KV.out")
  stop_server
  python3 - "$n" "$nq" "$bpb16" "$bpbq" "$used16" "$usedq" "$code16" "$codeq" \
    "$(completion_len "$WORK/vram-fp16.out")" "$(completion_len "$WORK/vram-$KV.out")" "$KV" <<'PYEOF'
import sys
n, nq, bpb16, bpbq, used16, usedq = (int(float(x)) for x in sys.argv[1:7])
code16, codeq, len16, lenq, kv = sys.argv[7:12]
exp = n * (bpb16 - bpbq)
meas = (used16 - usedq) * (1 << 20)
print(f"\n{'arm':<6} {'blocks':<8} {'bytes_per_block':<16} {'kv_bytes':<12} {'used_MiB':<9} completion")
print(f"{'fp16':<6} {n:<8} {bpb16:<16} {n * bpb16:<12} {used16:<9} HTTP {code16}, {len16} chars")
print(f"{kv:<6} {nq:<8} {bpbq:<16} {nq * bpbq:<12} {usedq:<9} HTTP {codeq}, {lenq} chars")
print(f"expected KV drop {exp / 2**20:.1f} MiB ({exp / (n * bpb16):.1%} of fp16 KV); "
      f"measured {meas / 2**20:.1f} MiB = {meas / max(exp, 1):.1%} of expected (required >= 85%)")
ok = nq == n and code16 == codeq == "200" and int(len16) > 0 and int(lenq) > 0 and meas >= 0.85 * exp
if nq != n:
    print(f"block count mismatch: {kv} has {nq}, fp16 has {n}")
print("VERDICT: PASS" if ok else "VERDICT: FAIL")
sys.exit(0 if ok else 1)
PYEOF
}

case "$CHECK" in
  chunked) check_chunked;;
  blocks) check_blocks;;
  vram) check_vram;;
  *) echo "unknown check: $CHECK" >&2; exit 2;;
esac
