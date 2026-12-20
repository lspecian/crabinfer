#!/usr/bin/env bash
# 12-08 Task 3: DeepSeek-V2-Lite-Chat (bf16, 31.4 GB) real-checkpoint check on
# an H100 (>= 40 GB) box. Same protocol as scripts/moe_real_e2e.sh:
#
#   1. download deepseek-ai/DeepSeek-V2-Lite-Chat into $WORK/models (curl, HF API)
#   2. HF transformers 5.27.1 reference in bf16 on the GPU (CUDA torch through uv):
#      3 prompts x 32 positions, teacher forcing defined on text
#      (scripts/moe_real_golden.py; the server's encode = add_special_tokens false)
#   3. crabinfer-server --serving (default dtype auto = BF16, no executor override),
#      every position via /v1/completions max_tokens 1 temperature 0; positions
#      whose /v1/tokenize ids differ from the HF ids are skipped and counted
#   4. gates: agreement >= 90%, executor fused_half > 0 with grouped == per_token == 0,
#      crabinfer_moe_host_syncs_total == 0, crabinfer_moe_nonfinite_total == 0
#   5. logs the YaRN mscale / softmax scale and the RouterConfig from server startup
#
# The HF reference process exits before the server starts (both need ~32 GB VRAM).
# Usage:
#   scripts/h100-moe-validate.sh [--bin PATH] [--skip-build] [--keep] [--dry-run]
# Env: WORK (default ./validation-results/h100-moe), MODEL, PORT (18320),
#      TORCH_INDEX (default https://download.pytorch.org/whl/cu128),
#      HEALTH_TIMEOUT (1800), GPU_LOCK (used only if the file exists), MIN_AGREE (0.90)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V2-Lite-Chat}"
WORK="${WORK:-$REPO_DIR/validation-results/h100-moe}"
PORT="${PORT:-18320}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"
GPU_LOCK="${GPU_LOCK:-/tmp/crabinfer-gpu.lock}"
MIN_AGREE="${MIN_AGREE:-0.90}"
BIN="$REPO_DIR/target/release/crabinfer-server"
GOLDEN_PY="$REPO_DIR/scripts/moe_real_golden.py"
SKIP_BUILD=0
KEEP=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; SKIP_BUILD=1; shift 2;;
    --skip-build) SKIP_BUILD=1; shift;;
    --keep) KEEP=1; shift;;
    --dry-run) DRY=1; shift;;
    -h|--help) sed -n 2,22p "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

log() { echo "[h100-moe] $*" >&2; }

# TORCH_VERSION / UV_PYTHON: torch 2.16.0 wheels are cu132-only (driver >= 580); on a
# driver-570 box use TORCH_VERSION=2.11.0+cu128 UV_PYTHON=3.12 (transformers 5.27.1 needs py>=3.11)
TORCH_VERSION="${TORCH_VERSION:-2.16.0}"
UV_RUN=(uv run ${UV_PYTHON:+--python "$UV_PYTHON"} --index-url https://pypi.org/simple --extra-index-url "$TORCH_INDEX"
        --index-strategy unsafe-best-match
        --with "torch==$TORCH_VERSION" --with "transformers==5.27.1"
        --with "safetensors==0.8.0" --with "tokenizers==0.23.3" python -I)

if [[ "$DRY" == 1 ]]; then
  log "dry run: $MODEL -> $WORK; HF bf16 on cuda via $TORCH_INDEX; server port $PORT; gate agreement >= $MIN_AGREE, fused_half"
  for c in uv curl python3 nvidia-smi; do command -v "$c" >/dev/null || log "missing command: $c"; done
  python3 "$GOLDEN_PY" --self-test >/dev/null && log "golden script self-test OK"
  exit 0
fi

mkdir -p "$WORK/models" "$WORK/logs"
MDIR="$WORK/models/${MODEL//\//--}"
GOLDEN="$WORK/golden.json"
RESULT="$WORK/result.json"
SLOG="$WORK/logs/server.log"

# ── 0. GPU + build ──
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$WORK/gpu.txt" >&2
total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc 0-9)"
(( total_mib >= 40000 )) || { log "needs a >= 40 GB GPU (have ${total_mib} MiB)"; exit 1; }
if [[ "$SKIP_BUILD" == 0 ]]; then
  log "building release server (cuda)"
  (cd "$REPO_DIR" && cargo build --release -p crabinfer-server --no-default-features --features cuda)
fi
[[ -x "$BIN" ]] || { log "missing server binary $BIN"; exit 1; }

# ── 1. download ──
listing="$(curl -sfL "https://huggingface.co/api/models/$MODEL/tree/main" | python3 -I -c '
import json, sys
want = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "model.safetensors.index.json")
for f in json.load(sys.stdin):
    p = f.get("path", "")
    if f.get("type") == "file" and (p in want or p.endswith(".safetensors")):
        print(p, f.get("size", 0))
')"
mkdir -p "$MDIR"
while read -r p sz; do
  if [[ -f "$MDIR/$p" && "$(stat -c %s "$MDIR/$p")" == "$sz" ]]; then continue; fi
  log "downloading $p ($((sz / 1000000)) MB)"
  curl -sfL --retry 3 -o "$MDIR/$p.part" "https://huggingface.co/$MODEL/resolve/main/$p"
  mv "$MDIR/$p.part" "$MDIR/$p"
done <<<"$listing"

# ── 2. HF reference (bf16, GPU) ──
if [[ -f "$GOLDEN" ]] && python3 "$GOLDEN_PY" --self-test --check "$GOLDEN" >/dev/null 2>&1; then
  log "reusing $GOLDEN"
else
  log "HF reference (bf16, cuda)"
  "${UV_RUN[@]}" "$GOLDEN_PY" --model-dir "$MDIR" --out "$GOLDEN" --dtype bfloat16 --device cuda \
    2>"$WORK/logs/hf.log" || { tail -30 "$WORK/logs/hf.log" >&2; exit 1; }
  tail -4 "$WORK/logs/hf.log" >&2
fi

# ── 3. server (whole lifetime under the GPU lock when one exists) ──
serve() {
  used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
  local base loaded pid rc=0 t0
  base="$(used)"
  env -u CRABINFER_MOE_EXECUTOR RUST_LOG="${RUST_LOG:-info}" \
    "$BIN" --model "$MDIR" --serving --port "$PORT" >"$SLOG" 2>&1 &
  pid=$!
  t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then log "server exited during load"; tail -30 "$SLOG" >&2; return 5; fi
    if (( $(date +%s) - t0 > HEALTH_TIMEOUT )); then log "health timeout"; kill "$pid"; return 6; fi
    sleep 2
  done
  loaded="$(used)"
  log "server healthy after $(( $(date +%s) - t0 ))s; VRAM ${base} -> ${loaded} MiB"
  python3 -I "$GOLDEN_PY" --check-server "http://127.0.0.1:$PORT" --golden "$GOLDEN" --result "$RESULT" || rc=$?
  kill "$pid"; wait "$pid" 2>/dev/null || true
  echo "{\"vram_base_mib\": $base, \"vram_loaded_mib\": $loaded, \"vram_after_mib\": $(used)}" >"$WORK/mem.json"
  return "$rc"
}
rc=0
if [[ -e "$GPU_LOCK" ]] && command -v flock >/dev/null; then
  exec 9>"$GPU_LOCK"; flock 9; serve || rc=$?; flock -u 9
else
  serve || rc=$?
fi
[[ "$rc" == 0 ]] || { log "server check failed rc=$rc (log $SLOG)"; exit 1; }

# ── 4. startup facts + gates ──
log "startup (YaRN mscale / softmax scale, RouterConfig, executor):"
grep -m1 "DeepSeek YaRN" "$SLOG" >&2 || log "WARNING: no 'DeepSeek YaRN' line in $SLOG"
grep -m1 "DeepSeek model loaded" "$SLOG" >&2 || log "WARNING: no 'DeepSeek model loaded' line in $SLOG"
grep -m1 "executor=" "$SLOG" >&2 || true
grep -m1 "Model weights VRAM" "$SLOG" >&2 || true

rc=0
python3 -I - "$RESULT" "$MIN_AGREE" "$WORK/summary.json" <<'PY' || rc=$?
import json, sys
r = json.load(open(sys.argv[1])); need = float(sys.argv[2]); m = r["metrics"]; c = m["executor_calls"]
fails = []
if r["agreement"] is None or r["agreement"] < need:
    fails.append(f"agreement {r['agreement']} < {need}")
if not (c.get("fused_half") or 0) > 0:
    fails.append(f"fused_half did not run: {c}")
for k in ("grouped", "per_token"):
    if c.get(k):
        fails.append(f"silent fallback: {k}={c[k]}")
if m.get("crabinfer_moe_host_syncs_total"):
    fails.append(f"host_syncs_total {m['crabinfer_moe_host_syncs_total']}")
if m.get("crabinfer_moe_nonfinite_total"):
    fails.append(f"nonfinite_total {m['crabinfer_moe_nonfinite_total']}")
s = {"agreement": r["agreement"], "compared": r["compared"], "skipped_retokenized": r["skipped_retokenized"],
     "low_margin_mismatches": r["low_margin_mismatches"], "executor_calls": c,
     "host_syncs": m.get("crabinfer_moe_host_syncs_total"), "nonfinite": m.get("crabinfer_moe_nonfinite_total"),
     "weights_vram_bytes": m.get("crabinfer_model_weights_vram_bytes"),
     "distinct_experts_per_step": m.get("crabinfer_moe_distinct_experts_per_step"),
     "decode_tok_s": r.get("decode_tok_s"), "fails": fails}
json.dump(s, open(sys.argv[3], "w"), indent=1)
a = "n/a" if r["agreement"] is None else f"{r['agreement'] * 100:.1f}%"
print(f"H100 MOE SUMMARY: DeepSeek-V2-Lite-Chat bf16 agreement={a} ({r['agree']}/{r['compared']}, "
      f"skipped {r['skipped_retokenized']}) fused_half={c.get('fused_half')} host_syncs={s['host_syncs']} "
      f"weights={(s['weights_vram_bytes'] or 0) / 2**30:.2f}GiB tok/s={s['decode_tok_s']} -> "
      + ("PASS" if not fails else "FAIL: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
PY
if [[ "$KEEP" == 0 ]]; then rm -rf -- "${MDIR:?}"; log "deleted $MDIR"; fi
exit "$rc"
