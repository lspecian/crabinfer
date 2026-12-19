#!/usr/bin/env bash
# 12-08: real MoE checkpoints on a small CUDA card (RTX 3060 6 GB).
#
# For each model: download -> HF teacher-forced reference (CPU, uv) ->
# server agreement over /v1/completions + /metrics -> delete the checkpoint.
#
#   qwen2  bayliner1980/Qwen2.5-0.5B-MoE-A0.3B                bf16, expect fused_half, >= 90%
#   qwen3  DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder-V1.2  bf16, expect fused_half, >= 90%
#   olmoe  shuyuej/OLMoE-1B-7B-0924-GPTQ                       GPTQ, expect indexed_w4a16,
#          weights VRAM < 1.3x on-disk size; agreement vs allenai/OLMoE-1B-7B-0924 (bf16)
#          only when OLMOE_REF=1 (>= 80% passes, lower is recorded as a finding)
#
# GPU lock: every server's WHOLE lifetime (start, health wait, requests,
# /metrics, shutdown, memory settle) runs inside one
# `flock /tmp/crabinfer-gpu.lock bash -c ...`. Downloads and the HF reference
# run outside it. Do NOT run this script itself under the lock.
#
# Disk: one checkpoint at a time. Before each download the free space after
# the download must stay >= MIN_FREE_GB (default 20), else the model is
# recorded as "skipped: disk". Checkpoints are deleted after use (--keep keeps).
#
# Usage:
#   scripts/moe_real_e2e.sh [--dry-run] [--only qwen2|qwen3|olmoe] [--keep] [--bin PATH]
# Env: MOE_WORK (default /tmp/crabinfer-moe), MIN_FREE_GB, PORT (18310),
#      OLMOE_REF=1, HEALTH_TIMEOUT (900), GPU_LOCK (/tmp/crabinfer-gpu.lock),
#      HF_THREADS (torch threads, default 0 = torch default)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${MOE_WORK:-/tmp/crabinfer-moe}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
PORT="${PORT:-18310}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
GPU_LOCK="${GPU_LOCK:-/tmp/crabinfer-gpu.lock}"
OLMOE_REF="${OLMOE_REF:-0}"
HF_THREADS="${HF_THREADS:-0}"
BIN="$REPO_DIR/target/release/crabinfer-server"
GOLDEN_PY="$REPO_DIR/scripts/moe_real_golden.py"
DRY=0
ONLY=""
KEEP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift;;
    --only) ONLY="$2"; shift 2;;
    --keep) KEEP=1; shift;;
    --bin) BIN="$2"; shift 2;;
    -h|--help) sed -n 2,27p "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
case "$ONLY" in ""|qwen2|qwen3|olmoe) ;; *) echo "--only must be qwen2|qwen3|olmoe" >&2; exit 2;; esac

# key | repo | expected executor | HF reference repo | HF dtype
MODELS=(
  "qwen2|bayliner1980/Qwen2.5-0.5B-MoE-A0.3B|fused_half|bayliner1980/Qwen2.5-0.5B-MoE-A0.3B|float32"
  "qwen3|DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder-V1.2|fused_half|DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder-V1.2|float32"
  "olmoe|shuyuej/OLMoE-1B-7B-0924-GPTQ|indexed_w4a16|allenai/OLMoE-1B-7B-0924|bfloat16"
)

UV_RUN=(uv run --index-url https://pypi.org/simple
        --extra-index-url https://download.pytorch.org/whl/cpu
        --with "torch==2.16.0" --with "transformers==5.27.1"
        --with "safetensors==0.8.0" --with "tokenizers==0.23.3" python -I)

log() { echo "[moe-real-e2e] $*" >&2; }

# ── Dry run: plan + prerequisites only (no downloads, no GPU) ──
prereq_ok=1
for f in "$BIN" "$GOLDEN_PY"; do
  if [[ ! -e "$f" ]]; then log "missing: $f"; prereq_ok=0; fi
done
for c in uv curl python3 nvidia-smi flock; do
  command -v "$c" >/dev/null || { log "missing command: $c"; prereq_ok=0; }
done
if [[ "$DRY" == 1 ]]; then
  log "dry run; work dir $WORK, lock $GPU_LOCK, port $PORT, min free ${MIN_FREE_GB} GB, OLMOE_REF=$OLMOE_REF"
  for m in "${MODELS[@]}"; do
    IFS='|' read -r key repo exe ref dtype <<<"$m"
    [[ -z "$ONLY" || "$ONLY" == "$key" ]] || continue
    if [[ "$key" == olmoe && "$ref" != "$repo" ]]; then
      if [[ "$OLMOE_REF" == 1 ]]; then
        log "$key: download $ref -> HF reference ($dtype) -> delete it"
      else
        log "$key: reference not run (set OLMOE_REF=1 to download $ref, 13.8 GB)"
      fi
    else
      log "$key: download $repo -> HF reference ($dtype)"
    fi
    log "$key: download $repo -> [lock] server, 3 prompts x 32 positions, /metrics (expect $exe) [unlock] -> delete"
  done
  [[ "$prereq_ok" == 1 ]] || { log "prerequisites missing"; exit 1; }
  python3 "$GOLDEN_PY" --self-test >/dev/null
  log "dry run OK"
  exit 0
fi
[[ "$prereq_ok" == 1 ]] || { log "prerequisites missing"; exit 1; }

mkdir -p "$WORK/models" "$WORK/goldens" "$WORK/results" "$WORK/logs"

free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

# Sum of the files we download (bytes), from the HF tree API.
repo_files() {  # repo -> lines "path size"
  curl -sfL "https://huggingface.co/api/models/$1/tree/main" | python3 -I -c '
import json, sys
want = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
        "chat_template.jinja", "model.safetensors.index.json")
for f in json.load(sys.stdin):
    p = f.get("path", "")
    if f.get("type") == "file" and (p in want or p.endswith(".safetensors")):
        print(p, f.get("size", 0))
'
}

model_dir() { echo "$WORK/models/${1//\//--}"; }

# download repo -> echoes the dir; returns 3 when skipped for disk.
download() {
  local repo="$1" dir; dir="$(model_dir "$repo")"
  local listing; listing="$(repo_files "$repo")" || { log "cannot list $repo"; return 1; }
  local need_b=0 have_b=0 p sz
  while read -r p sz; do
    need_b=$((need_b + sz))
    [[ -f "$dir/$p" ]] && have_b=$((have_b + $(stat -c %s "$dir/$p")))
  done <<<"$listing"
  local need_gb=$(( (need_b - have_b) / 1000000000 + 1 ))
  local free; free="$(free_gb)"
  if (( need_b > have_b )) && (( free - need_gb < MIN_FREE_GB )); then
    log "$repo: needs ~${need_gb} GB, ${free} GB free, floor ${MIN_FREE_GB} GB -> skipped: disk"
    return 3
  fi
  mkdir -p "$dir"
  while read -r p sz; do
    if [[ -f "$dir/$p" && "$(stat -c %s "$dir/$p")" == "$sz" ]]; then continue; fi
    log "$repo: downloading $p ($((sz / 1000000)) MB)"
    curl -sfL --retry 3 -o "$dir/$p.part" "https://huggingface.co/$repo/resolve/main/$p" \
      || { log "$repo: download of $p failed"; rm -f -- "${dir:?}/${p:?}.part"; return 1; }
    mv "$dir/$p.part" "$dir/$p" || return 1
  done <<<"$listing"
  echo "$dir"
}

delete_model() {
  local dir; dir="$(model_dir "$1")"
  if [[ "$KEEP" == 1 ]]; then log "keeping $dir"; return; fi
  # Only ever under our own work dir.
  case "$dir" in "$WORK"/models/*) rm -rf -- "${dir:?}"; log "deleted $dir";; esac
}

safetensors_bytes() { find "$1" -maxdepth 1 -name '*.safetensors' -printf '%s\n' | awk '{s+=$1} END {print s+0}'; }

golden_for() {  # key ref dtype -> 0 ok, 3 skipped (disk), 4 not run
  local key="$1" ref="$2" dtype="$3" out="$WORK/goldens/$1.json"
  if [[ -f "$out" ]] && python3 "$GOLDEN_PY" --self-test --check "$out" >/dev/null 2>&1; then
    log "$key: reusing golden $out"; return 0
  fi
  if [[ "$key" == olmoe && "$OLMOE_REF" != 1 ]]; then return 4; fi
  local dir rc=0
  dir="$(download "$ref")" || rc=$?
  [[ "$rc" == 0 ]] || return "$rc"
  log "$key: HF reference on CPU ($dtype) from $dir"
  "${UV_RUN[@]}" "$GOLDEN_PY" --model-dir "$dir" --out "$out" --dtype "$dtype" --threads "$HF_THREADS" \
    2>"$WORK/logs/$key.hf.log" || { log "$key: HF reference failed (log $WORK/logs/$key.hf.log)"; return 1; }
  tail -3 "$WORK/logs/$key.hf.log" >&2
  return 0
}

# One server lifetime under the GPU lock: baseline, start, health, checks,
# metrics, stop, settle. Writes $WORK/results/$key.server.json.
serve_check() {
  local key="$1" dir="$2"
  local res="$WORK/results/$key.json" slog="$WORK/logs/$key.server.log"
  local golden="$WORK/goldens/$key.json"
  [[ -f "$golden" ]] || golden=""
  log "$key: waiting for $GPU_LOCK"
  flock "$GPU_LOCK" env BIN="$BIN" DIR="$dir" PORT="$PORT" SLOG="$slog" RES="$res" GOLDEN="$golden" \
    GOLDEN_PY="$GOLDEN_PY" HEALTH_TIMEOUT="$HEALTH_TIMEOUT" MEM="$WORK/results/$key.mem" bash -c '
    set -euo pipefail
    used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
    base=$(used)
    "$BIN" --model "$DIR" --serving --port "$PORT" >"$SLOG" 2>&1 &
    pid=$!
    trap "kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true" EXIT
    t0=$(date +%s)
    until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
      if ! kill -0 $pid 2>/dev/null; then echo "server exited during load" >&2; tail -20 "$SLOG" >&2; exit 5; fi
      if (( $(date +%s) - t0 > HEALTH_TIMEOUT )); then echo "health timeout" >&2; exit 6; fi
      sleep 1
    done
    load_s=$(( $(date +%s) - t0 ))
    loaded=$(used)
    rc=0
    if [[ -n "$GOLDEN" ]]; then
      python3 -I "$GOLDEN_PY" --check-server "http://127.0.0.1:$PORT" --golden "$GOLDEN" --result "$RES" || rc=$?
    else
      curl -sf "http://127.0.0.1:$PORT/v1/completions" -H "content-type: application/json" \
        -d "{\"model\":\"x\",\"prompt\":\"Once upon a time,\",\"max_tokens\":32,\"temperature\":0}" >"$RES.completion" || rc=$?
      curl -sf "http://127.0.0.1:$PORT/metrics" >"$RES.metrics" || rc=$?
    fi
    kill $pid; wait $pid 2>/dev/null || true
    trap - EXIT
    after=$base
    for _ in $(seq 1 30); do after=$(used); (( after - base <= 64 )) && break; sleep 1; done
    echo "{\"vram_base_mib\": $base, \"vram_loaded_mib\": $loaded, \"vram_after_mib\": $after, \"load_seconds\": $load_s, \"check_rc\": $rc}" >"$MEM"
    exit $rc
  '
}

summary_rows=()
fail=0

for m in "${MODELS[@]}"; do
  IFS='|' read -r key repo exe ref dtype <<<"$m"
  [[ -z "$ONLY" || "$ONLY" == "$key" ]] || continue
  status_file="$WORK/results/$key.status"
  : >"$status_file"
  log "=== $key: $repo ==="

  # 1) HF reference (outside the lock; separate download for OLMoE bf16).
  rc=0; golden_for "$key" "$ref" "$dtype" || rc=$?
  case "$rc" in
    0) ;;
    3) echo "reference skipped: disk" >>"$status_file";;
    4) echo "reference not run (OLMOE_REF=0)" >>"$status_file";;
    *) echo "reference failed rc=$rc" >>"$status_file"; fail=1;;
  esac
  [[ "$ref" != "$repo" ]] && delete_model "$ref"

  # 2) served checkpoint
  rc=0; dir="$(download "$repo")" || rc=$?
  if [[ "$rc" == 3 ]]; then
    echo "skipped: disk" >>"$status_file"; summary_rows+=("$key|skipped: disk"); continue
  elif [[ "$rc" != 0 ]]; then
    echo "download failed" >>"$status_file"; fail=1; summary_rows+=("$key|download failed"); continue
  fi
  disk_b="$(safetensors_bytes "$dir")"
  rc=0; serve_check "$key" "$dir" || rc=$?
  [[ "$rc" == 0 ]] || { echo "server check failed rc=$rc (log $WORK/logs/$key.server.log)" >>"$status_file"; fail=1; }

  # 3) gates
  verdict="$(python3 -I - "$key" "$exe" "$disk_b" "$WORK/results" "$status_file" <<'PY'
import json, os, sys
key, exe, disk_b, rdir, status = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
res_p, mem_p = os.path.join(rdir, f"{key}.json"), os.path.join(rdir, f"{key}.mem")
mem = json.load(open(mem_p)) if os.path.exists(mem_p) else {}
fails, notes = [], [l.strip() for l in open(status) if l.strip()]
if os.path.exists(res_p):
    r = json.load(open(res_p)); met = r["metrics"]; agree = r["agreement"]
else:
    r, agree = None, None
    met = {}
    mp = res_p + ".metrics"
    if os.path.exists(mp):
        vals = {}
        for line in open(mp):
            if line and not line.startswith("#") and len(line.split()) >= 2:
                vals[line.split()[0]] = float(line.split()[-1])
        met = {k: vals.get(k) for k in ("crabinfer_moe_host_syncs_total", "crabinfer_moe_nonfinite_total",
                                         "crabinfer_model_weights_vram_bytes", "crabinfer_moe_distinct_experts_per_step")}
        met["executor_calls"] = {e: vals.get(f'crabinfer_moe_executor_calls_total{{executor="{e}"}}')
                                 for e in ("per_token", "grouped", "fused_half", "indexed_w4a16", "offloaded")}
calls = met.get("executor_calls", {})
if not met:
    fails.append("no metrics")
else:
    if not (calls.get(exe) or 0) > 0:
        fails.append(f"expected executor {exe} did not run ({calls})")
    if met.get("crabinfer_moe_host_syncs_total") not in (0, 0.0):
        fails.append(f"host_syncs_total {met.get('crabinfer_moe_host_syncs_total')}")
    if met.get("crabinfer_moe_nonfinite_total") not in (0, 0.0):
        fails.append(f"nonfinite_total {met.get('crabinfer_moe_nonfinite_total')}")
wv = met.get("crabinfer_model_weights_vram_bytes") or 0
ratio = wv / disk_b if disk_b else None
if key == "olmoe" and (ratio is None or ratio >= 1.3):
    fails.append(f"weights VRAM {wv:.0f} B = {ratio}x on-disk {disk_b} B (gate < 1.3x)")
if agree is not None:
    if key in ("qwen2", "qwen3") and agree < 0.90:
        fails.append(f"agreement {agree:.3f} < 0.90")
    if key == "olmoe" and agree < 0.80:
        notes.append(f"checkpoint quality finding: agreement {agree:.3f} < 0.80 (GPTQ vs bf16)")
elif key in ("qwen2", "qwen3"):
    fails.append("no agreement measured")
summary = {
    "key": key, "expected_executor": exe, "agreement": agree,
    "compared": r and r["compared"], "skipped_retokenized": r and r["skipped_retokenized"],
    "low_margin_mismatches": r and r["low_margin_mismatches"],
    "executor_calls": calls, "host_syncs": met.get("crabinfer_moe_host_syncs_total"),
    "nonfinite": met.get("crabinfer_moe_nonfinite_total"),
    "distinct_experts_per_step": met.get("crabinfer_moe_distinct_experts_per_step"),
    "weights_vram_bytes": wv, "disk_bytes": disk_b, "weights_over_disk": ratio,
    "decode_tok_s": r and r.get("decode_tok_s"), **mem, "notes": notes, "fails": fails,
}
json.dump(summary, open(os.path.join(rdir, f"{key}.summary.json"), "w"), indent=1)
a = "n/a" if agree is None else f"{agree * 100:.1f}%"
print(("FAIL " if fails else "PASS ") + f"agreement={a} executor={exe}:{calls.get(exe)} "
      f"weights={wv / 2**30:.2f}GiB ({ratio and round(ratio, 2)}x disk) "
      f"tok/s={summary['decode_tok_s']} {'; '.join(fails + notes)}")
PY
)" || verdict="FAIL gate evaluation error"
  log "$key: $verdict"
  [[ "$verdict" == PASS* ]] || fail=1
  summary_rows+=("$key|$verdict")
  delete_model "$repo"
done

echo
echo "=== moe_real_e2e summary ==="
for row in "${summary_rows[@]}"; do echo "  ${row%%|*}: ${row#*|}"; done
echo "results: $WORK/results"
exit "$fail"
