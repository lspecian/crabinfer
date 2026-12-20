#!/usr/bin/env bash
# Host KV tier acceptance on a real GPU (Phase 16, plan 16-07).
#
# Checks (--check NAME):
#   restore   Five distinct ~2000-token prompts A1..A5 on a pool of ~4096 tokens.
#             Per i: cold Ai (max_tokens 1, timed), Ai again (GPU-resident hit,
#             timed), flood Bi + Ci (evicts Ai to the host tier), restored Ai
#             (timed). Arms: tier ON (--host-kv-cache-mib MIB), tier OFF (0), and
#             REF (--disable-prefix-cache). PASS iff every ON restore moved
#             crabinfer_host_kv_restored_tokens_total, median TTFT(restored) <=
#             0.5 x median TTFT(cold), the restored A1 greedy text (max_tokens 32)
#             equals the cold A1 text equals the REF text, and OFF restored 0.
#             Restore bandwidth: bytes_i = delta copy_bytes{h2d} + delta
#             copy_bytes{d2h} of the restored request, time_i = max(TTFT_restored
#             - TTFT_gpu, 1 ms); restore_bw = median(bytes_i / time_i), compared
#             with the startup H2D probe from the server log.
#   int8      The same with --kv int8 (REF also --kv int8).
#   pin       Two chats with the same ~1000-token system prompt, a flood, then a
#             third chat. PASS iff pin_events >= 1, 0 < pinned_tokens <= 32768 and
#             the third chat's prefix-hit delta >= pinned tokens.
#   baseline  MemAvailable and GPU memory.used before; pinned bytes > 0 while the
#             tier holds blocks; after exit MemAvailable within 256 MiB and GPU
#             used within 64 MiB of the baseline (polled up to 20 s).
#   offload   Qwen3-30B-A3B-GPTQ-Int4 with --expert-offload and
#             --host-kv-cache-mib auto (only with --allow-offload on a quiet
#             machine; else SKIP).
#             3 chats sharing a system prompt (the auto-pin demotes it). PASS iff
#             reserved{expert_arena} > 0, reserved{host_kv} > 0 when the auto
#             budget is > 0 (== 0 otherwise) and available >= floor.
#   all       restore, int8, pin, baseline, offload.
#
# The caller holds the GPU lock:
#   flock /tmp/crabinfer-gpu.lock scripts/verify_host_kv.sh --check all
#
# Usage: verify_host_kv.sh --check restore|int8|pin|baseline|offload|all
#        [--model PATH] [--server-bin PATH] [--port 18095] [--host-kv-mib 2048]
#        [--kv-tokens 4096] [--max-num-batched-tokens N] [--allow-offload]
#   --allow-offload confirms the quiet window for the offload check (otherwise SKIP).
#   --server-args "ARGS" appends ARGS to every server start (e.g. "--dtype f32").
#   Without --server-bin, crabinfer-server is built (release, --no-default-features
#   --features cuda) into ${CARGO_TARGET_DIR:-target}/release.
set -euo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHECK=""
MODEL=""
BIN=""
PORT="18095"
HOST_KV_MIB="2048"
KV_TOKENS="4096"
MNBT=()
ALLOW_OFFLOAD=0
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --server-bin) BIN="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --host-kv-mib) HOST_KV_MIB="$2"; shift 2;;
    --kv-tokens) KV_TOKENS="$2"; shift 2;;
    --max-num-batched-tokens) MNBT=(--max-num-batched-tokens "$2"); shift 2;;
    --allow-offload) ALLOW_OFFLOAD=1; shift;;
    --server-args) read -r -a EXTRA_ARGS <<<"$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "unknown arg $1" >&2; usage >&2; exit 2;;
  esac
done
[[ -n "$CHECK" ]] || { usage >&2; exit 2; }
case "$CHECK" in restore|int8|pin|baseline|offload|all) ;; *) echo "unknown --check $CHECK" >&2; exit 2;; esac

if [[ -z "$MODEL" ]]; then
  MODEL="$HOME/.crabinfer/models/qwen2.5-1.5b-instruct"
  if [[ ! -e "$MODEL/model.safetensors" ]]; then
    MODEL="$HOME/.crabinfer/models/smollm2-360m-q8/SmolLM2-360M-Instruct-Q8_0.gguf"
    echo "model fallback: $MODEL (Qwen2.5-1.5B-Instruct not present)"
  fi
fi
[[ -e "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 2; }

if [[ -z "$BIN" ]]; then
  ( cd "$ROOT" && cargo build --release -p crabinfer-server --no-default-features --features cuda )
  BIN="${CARGO_TARGET_DIR:-$ROOT/target}/release/crabinfer-server"
fi
[[ -x "$BIN" ]] || { echo "server binary not executable: $BIN" >&2; exit 2; }
echo "server: $BIN"
echo "model: $MODEL"

WORK=$(mktemp -d)
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
  rm -rf "$WORK"
}
trap cleanup EXIT

start_server() {
  local log="$1"; shift
  "$BIN" --model "$MODEL" --serving --port "$PORT" ${MNBT[@]+"${MNBT[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then return 0; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  echo "server failed to start ($*)"; tail -30 "$log"; SERVER_PID=""; return 1
}

stop_server() {
  local pid="$SERVER_PID"
  [[ -n "$pid" ]] || return 0
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  SERVER_PID=""
}

metric() { curl -sf "http://127.0.0.1:$PORT/metrics" | awk -v n="$1" '$1 == n { print $2 }'; }

# ── python driver (requests, timing, statistics) ──
cat >"$WORK/hkv.py" <<'EOF'
import json, re, statistics, sys, time, urllib.request

def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        v = json.loads(r.read())
    return v, time.perf_counter() - t0

def scrape(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        k, v = line.rsplit(" ", 1)
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out

COLORS = ["red", "green", "blue", "amber", "violet", "silver", "orange", "teal", "olive", "coral"]

def doc(seed, lines):
    # Seed-specific first line so distinct prompts diverge in the first block.
    head = f"Inventory sheet {seed} (warehouse {seed * 37 % 1000}, shelf {seed * 11 % 97}).\n"
    body = "\n".join(
        f"Record {seed}-{i}: the box with label {(i * 7 + seed * 13) % 1009} is {COLORS[(i + seed) % len(COLORS)]}."
        for i in range(lines))
    return head + body + f"\nWhich color is the box in record {seed}-42? Answer briefly."

def complete(port, prompt, max_tokens):
    v, dt = post(port, "/v1/completions", {"model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0})
    return v["choices"][0]["text"], v["usage"]["prompt_tokens"], dt

RESTORED = "crabinfer_host_kv_restored_tokens_total"
H2D = 'crabinfer_host_kv_copy_bytes_total{dir="h2d"}'
D2H = 'crabinfer_host_kv_copy_bytes_total{dir="d2h"}'
HIT = "crabinfer_prefix_cache_hit_tokens_total"

def g(m, k):
    return m.get(k, 0.0)

def restore_run(port, a_lines, bc_lines, out):
    res = {"reps": []}
    _, wt, _ = complete(port, doc(900, 12), 4)  # warm-up (kernels, graphs, allocator)
    res["warmup_prompt_tokens"] = wt
    for i in range(1, 6):
        a = doc(i, a_lines)
        _, pt, t_cold = complete(port, a, 1)
        _, _, t_gpu = complete(port, a, 1)
        complete(port, doc(100 + i, bc_lines), 1)
        complete(port, doc(200 + i, bc_lines), 1)
        m0 = scrape(port)
        _, _, t_rest = complete(port, a, 1)
        m1 = scrape(port)
        h2d, d2h = g(m1, H2D) - g(m0, H2D), g(m1, D2H) - g(m0, D2H)
        rt = max(t_rest - t_gpu, 1e-3)
        res["reps"].append({
            "i": i, "prompt_tokens": pt, "ttft_cold": t_cold, "ttft_gpu": t_gpu, "ttft_restored": t_rest,
            "restored_tokens": g(m1, RESTORED) - g(m0, RESTORED), "hit_tokens": g(m1, HIT) - g(m0, HIT),
            "h2d_bytes": h2d, "d2h_bytes": d2h, "restore_time": rt, "bw": (h2d + d2h) / rt,
            "restore_seconds_counter": g(m1, "crabinfer_host_kv_restore_seconds_total") - g(m0, "crabinfer_host_kv_restore_seconds_total"),
        })
    # One more flood, then A1 restored with max_tokens 32.
    complete(port, doc(301, bc_lines), 1)
    complete(port, doc(302, bc_lines), 1)
    m0 = scrape(port)
    text, _, _ = complete(port, doc(1, a_lines), 32)
    m1 = scrape(port)
    res["a1_text"] = text
    res["a1_restored_tokens"] = g(m1, RESTORED) - g(m0, RESTORED)
    m = scrape(port)
    res["pinned_host_bytes"] = g(m, "crabinfer_pinned_host_bytes")
    res["host_kv_capacity_bytes"] = g(m, "crabinfer_host_kv_capacity_bytes")
    res["host_kv_bytes"] = g(m, "crabinfer_host_kv_bytes")
    res["demoted_blocks"] = g(m, "crabinfer_host_kv_demoted_blocks_total")
    res["skipped"] = {k: v for k, v in m.items() if k.startswith("crabinfer_host_kv_skipped_total")}
    json.dump(res, open(out, "w"), indent=1)

def text_run(port, a_lines, out):
    # Cold A1, then A1 again: a GPU-resident prefix hit (no host tier involved).
    text, pt, _ = complete(port, doc(1, a_lines), 32)
    m0 = scrape(port)
    gpu_text, _, _ = complete(port, doc(1, a_lines), 32)
    m1 = scrape(port)
    json.dump({"text": text, "prompt_tokens": pt, "gpu_hit_text": gpu_text,
               "gpu_hit_tokens": g(m1, HIT) - g(m0, HIT)}, open(out, "w"))

def calibrate(port, out):
    # Lines per prompt for ~2000 (A) and ~1800 (B, C) tokens.
    _, pt, _ = complete(port, doc(7, 40), 1)
    per_line = pt / 40.0
    json.dump({"a_lines": int(1990 / per_line), "bc_lines": int(1790 / per_line), "tokens_per_line": per_line},
              open(out, "w"))

def chat(port, system, user, max_tokens=4):
    v, dt = post(port, "/v1/chat/completions", {"model": "x", "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    return v["usage"]["prompt_tokens"], dt

def pin_run(port, sys_lines, bc_lines, out):
    system = "You are the inventory agent. Use these records as ground truth.\n" + doc(500, sys_lines)
    pt1, _ = chat(port, system, "Which boxes are red?")
    pt2, _ = chat(port, system, "Which boxes are blue?")
    m_pin = scrape(port)
    complete(port, doc(601, bc_lines), 1)
    complete(port, doc(602, bc_lines), 1)
    m0 = scrape(port)
    pt3, dt3 = chat(port, system, "Sub-agent: list the amber boxes.")
    m1 = scrape(port)
    json.dump({
        "prompt_tokens": [pt1, pt2, pt3],
        "pin_events": g(m1, "crabinfer_prefix_pin_events_total"),
        "pinned_tokens": g(m_pin, "crabinfer_prefix_pinned_tokens"),
        "pinned_tokens_end": g(m1, "crabinfer_prefix_pinned_tokens"),
        "hit_delta": g(m1, HIT) - g(m0, HIT),
        "restored_delta": g(m1, RESTORED) - g(m0, RESTORED),
        "third_wall": dt3,
    }, open(out, "w"), indent=1)

def short_chats(port, n, out):
    # A shared ~250-token system prompt: the second sighting auto-pins it, which
    # demotes its blocks eagerly, so the host tier reserves a chunk even
    # without GPU eviction.
    system = "You are terse. Use these records as ground truth.\n" + doc(700, 18)
    rs = []
    for i in range(n):
        v, dt = post(port, "/v1/chat/completions", {"model": "x", "max_tokens": 16, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": f"Say hello number {i}."}]})
        rs.append({"wall": dt, "prompt_tokens": v["usage"]["prompt_tokens"]})
    json.dump(rs, open(out, "w"))

def judge_restore(on, off, cold, ref, log, name):
    on, off, cold, ref = (json.load(open(p)) for p in (on, off, cold, ref))
    probe = None
    for line in open(log, errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        mm = re.search(r"H2D probe ([0-9.]+) GB/s", line)
        if mm:
            probe = float(mm.group(1)) * 1e9
    reps = on["reps"]
    med = lambda xs: statistics.median(xs)
    cold_med = med([r["ttft_cold"] for r in reps])
    rest_med = med([r["ttft_restored"] for r in reps])
    gpu_med = med([r["ttft_gpu"] for r in reps])
    bw = med([r["bw"] for r in reps])
    print(f"{name}: per-rep (prompt_tokens, ttft_cold, ttft_gpu, ttft_restored, restored_tokens, h2d_bytes, d2h_bytes, restore_time, bw GB/s):")
    for r in reps:
        print(f"  A{r['i']}: {r['prompt_tokens']} {r['ttft_cold']*1e3:.1f}ms {r['ttft_gpu']*1e3:.1f}ms {r['ttft_restored']*1e3:.1f}ms "
              f"{r['restored_tokens']:.0f} {r['h2d_bytes']:.0f} {r['d2h_bytes']:.0f} {r['restore_time']*1e3:.2f}ms {r['bw']/1e9:.2f}")
    print(f"  OFF restored per rep: {[r['restored_tokens'] for r in off['reps']]}; OFF ttft_restored median {med([r['ttft_restored'] for r in off['reps']])*1e3:.1f}ms")
    ratio = rest_med / cold_med
    print(f"  median ttft: cold {cold_med*1e3:.1f}ms gpu-hit {gpu_med*1e3:.1f}ms restored {rest_med*1e3:.1f}ms ratio {ratio:.3f} (need <= 0.5)")
    bw_ratio = (bw / probe) if probe else None
    print(f"  restore_bw_source=ttft_diff (crabinfer_host_kv_restore_seconds_total is enqueue time, unsynced)")
    print(f"  restore_bw median {bw/1e9:.2f} GB/s; probe {probe/1e9 if probe else float('nan'):.2f} GB/s; ratio {bw_ratio if bw_ratio is not None else float('nan'):.3f}")
    print(f"  pinned_host_bytes {on['pinned_host_bytes']:.0f}; capacity {on['host_kv_capacity_bytes']:.0f}; demoted {on['demoted_blocks']:.0f}; skipped {on['skipped']}")
    texts_eq = on["a1_text"] == cold["text"] == ref["text"]
    print(f"  A1 texts equal (restored == cold == no-prefix-cache): {texts_eq}; a1 restored {on['a1_restored_tokens']:.0f}")
    print(f"  diagnostic: restored == GPU-resident prefix hit: {on['a1_text'] == cold['gpu_hit_text']} "
          f"(gpu hit tokens {cold['gpu_hit_tokens']:.0f}); cold == no-prefix-cache: {cold['text'] == ref['text']}")
    if not texts_eq:
        def div(a, b):
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            return n
        print(f"    first differing char restored vs cold: {div(on['a1_text'], cold['text'])}")
        print(f"    restored: {on['a1_text']!r}\n    gpu-hit:  {cold['gpu_hit_text']!r}\n    cold:     {cold['text']!r}\n    ref:      {ref['text']!r}")
    ok = (all(r["restored_tokens"] > 0 for r in reps) and ratio <= 0.5 and texts_eq
          and all(r["restored_tokens"] == 0 for r in off["reps"]))
    print(f"RESULT {name} {'PASS' if ok else 'FAIL'} ttft_ratio={ratio:.3f} restore_bw={bw/1e9:.2f}GBps probe={probe/1e9 if probe else 0:.2f}GBps bw_ratio={bw_ratio if bw_ratio is not None else -1:.3f}")

if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "calibrate": calibrate(int(args[0]), args[1])
    elif cmd == "restore": restore_run(int(args[0]), int(args[1]), int(args[2]), args[3])
    elif cmd == "text": text_run(int(args[0]), int(args[1]), args[2])
    elif cmd == "pin": pin_run(int(args[0]), int(args[1]), int(args[2]), args[3])
    elif cmd == "short": short_chats(int(args[0]), int(args[1]), args[2])
    elif cmd == "pinjudge":
        r = json.load(open(args[0]))
        ok = r["pin_events"] >= 1 and 0 < r["pinned_tokens"] <= 32768 and r["hit_delta"] >= r["pinned_tokens"]
        print(f"{'PASS' if ok else 'FAIL'} pin_events={r['pin_events']:.0f} pinned_tokens={r['pinned_tokens']:.0f} "
              f"hit_delta={r['hit_delta']:.0f} restored_delta={r['restored_delta']:.0f} prompt_tokens={r['prompt_tokens']}")
    elif cmd == "judge": judge_restore(*args[:5], args[5])
    else: raise SystemExit(f"unknown {cmd}")
EOF
py() { python3 -I "$WORK/hkv.py" "$@"; }
jget() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

FAILS=0
result() { # NAME STATUS DETAIL
  echo "CHECK $1: $2${3:+ ($3)}"
  [[ "$2" == "FAIL" ]] && FAILS=$((FAILS + 1))
  return 0
}

# Sets KVB: a pool of ~KV_TOKENS tokens for KV mode args "$@" (measured bytes
# per block x blocks). Runs in the main shell so the cleanup trap owns the server.
KVB=""
kv_bytes_for() {
  local log="$WORK/probe.log"
  KVB=""
  start_server "$log" --kv-cache-memory-bytes $((64 << 20)) --max-model-len "$KV_TOKENS" --host-kv-cache-mib 0 "$@" || return 1
  local bpb; bpb=$(metric crabinfer_kv_bytes_per_block)
  if [[ ! -f "$WORK/cal.json" ]]; then py calibrate "$PORT" "$WORK/cal.json" || { stop_server; return 1; }; fi
  stop_server
  KVB=$(( ${bpb%.*} * (KV_TOKENS / 16) ))
}

run_restore_check() { # NAME [kv args...]
  local name="$1"; shift
  kv_bytes_for "$@" || { result "$name" FAIL "probe start failed"; return 0; }
  local kvb="$KVB"
  local al bl; al=$(jget "$WORK/cal.json" a_lines); bl=$(jget "$WORK/cal.json" bc_lines)
  echo "== $name: kv-cache-memory-bytes=$kvb (~$KV_TOKENS tokens), A lines=$al, B/C lines=$bl, host tier ${HOST_KV_MIB} MiB"
  local common=(--kv-cache-memory-bytes "$kvb" --max-model-len "$KV_TOKENS" "$@")
  start_server "$WORK/$name-on.log" "${common[@]}" --host-kv-cache-mib "$HOST_KV_MIB" || { result "$name" FAIL "ON start"; return 0; }
  grep -aE "host KV tier|H2D probe|KV cache:" "$WORK/$name-on.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -4
  py restore "$PORT" "$al" "$bl" "$WORK/$name-on.json"
  stop_server
  start_server "$WORK/$name-cold.log" "${common[@]}" --host-kv-cache-mib "$HOST_KV_MIB" || { result "$name" FAIL "cold start"; return 0; }
  py text "$PORT" "$al" "$WORK/$name-cold.json"
  stop_server
  start_server "$WORK/$name-off.log" "${common[@]}" --host-kv-cache-mib 0 || { result "$name" FAIL "OFF start"; return 0; }
  py restore "$PORT" "$al" "$bl" "$WORK/$name-off.json"
  stop_server
  start_server "$WORK/$name-ref.log" "${common[@]}" --host-kv-cache-mib 0 --disable-prefix-cache || { result "$name" FAIL "REF start"; return 0; }
  py text "$PORT" "$al" "$WORK/$name-ref.json"
  stop_server
  local out; out=$(py judge "$WORK/$name-on.json" "$WORK/$name-off.json" "$WORK/$name-cold.json" "$WORK/$name-ref.json" "$WORK/$name-on.log" "$name")
  echo "$out"
  local line; line=$(echo "$out" | grep '^RESULT ')
  local status; status=$(echo "$line" | awk '{print $3}')
  result "$name" "$status" "$(echo "$line" | cut -d' ' -f4-)"
}

check_restore() { run_restore_check restore; }

check_int8() {
  local log="$WORK/int8-try.log"
  if ! start_server "$log" --kv-cache-memory-bytes $((64 << 20)) --max-model-len "$KV_TOKENS" --host-kv-cache-mib 0 --kv int8; then
    result int8 SKIP "server refused --kv int8: $(grep -aiE 'error|refus' "$log" | tail -1)"
    return 0
  fi
  stop_server
  run_restore_check int8 --kv int8
}

check_pin() {
  kv_bytes_for || { result pin FAIL "probe start failed"; return 0; }
  local kvb="$KVB"
  local bl; bl=$(jget "$WORK/cal.json" bc_lines)
  local tpl; tpl=$(jget "$WORK/cal.json" tokens_per_line)
  local sl; sl=$(python3 -I -c "print(int(960 / $tpl))")
  start_server "$WORK/pin.log" --kv-cache-memory-bytes "$kvb" --max-model-len "$KV_TOKENS" --host-kv-cache-mib "$HOST_KV_MIB" \
    || { result pin FAIL "start"; return 0; }
  py pin "$PORT" "$sl" "$bl" "$WORK/pin.json"
  stop_server
  cat "$WORK/pin.json"; echo
  local line; line=$(py pinjudge "$WORK/pin.json")
  result pin "${line%% *}" "${line#* }"
}

mem_avail_mib() { awk '/^MemAvailable:/ { printf "%d", $2 / 1024 }' /proc/meminfo; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

check_baseline() {
  kv_bytes_for || { result baseline FAIL "probe start failed"; return 0; }
  local kvb="$KVB"
  local al bl; al=$(jget "$WORK/cal.json" a_lines); bl=$(jget "$WORK/cal.json" bc_lines)
  sleep 2
  local ram0 gpu0; ram0=$(mem_avail_mib); gpu0=$(gpu_used_mib)
  local pinned0=0
  start_server "$WORK/baseline.log" --kv-cache-memory-bytes "$kvb" --max-model-len "$KV_TOKENS" --host-kv-cache-mib "$HOST_KV_MIB" \
    || { result baseline FAIL "start"; return 0; }
  pinned0=$(metric crabinfer_pinned_host_bytes)
  python3 -I - "$WORK/hkv.py" "$PORT" "$al" "$bl" <<'EOF'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("hkv", sys.argv[1]); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
port, al, bl = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
h.complete(port, h.doc(1, al), 1); h.complete(port, h.doc(101, bl), 1); h.complete(port, h.doc(201, bl), 1)
EOF
  local pinned cap; pinned=$(metric crabinfer_pinned_host_bytes); cap=$(metric crabinfer_host_kv_capacity_bytes)
  local ram_live; ram_live=$(mem_avail_mib)
  stop_server
  local ok_ram=0 ok_gpu=0 ram1 gpu1
  for _ in $(seq 1 40); do
    ram1=$(mem_avail_mib); gpu1=$(gpu_used_mib)
    (( ram0 - ram1 <= 256 )) && ok_ram=1 || ok_ram=0
    (( gpu1 - gpu0 <= 64 )) && ok_gpu=1 || ok_gpu=0
    (( ok_ram && ok_gpu )) && break
    sleep 0.5
  done
  local detail="pinned_at_start=${pinned0} pinned_with_blocks=${pinned} capacity=${cap} MemAvailable MiB before=${ram0} live=${ram_live} after=${ram1} GPU used MiB before=${gpu0} after=${gpu1}"
  if [[ "${pinned%.*}" -gt 0 && $ok_ram -eq 1 && $ok_gpu -eq 1 ]]; then result baseline PASS "$detail"; else result baseline FAIL "$detail"; fi
}

check_offload() {
  local snap="" c
  for c in "$HOME"/.cache/crabinfer/models--Qwen--Qwen3-30B-A3B-GPTQ-Int4/snapshots/*/ \
           "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-GPTQ-Int4/snapshots/*/; do
    [[ -e "${c}model.safetensors" ]] && { snap="$c"; break; }
  done
  if (( ! ALLOW_OFFLOAD )); then
    result offload SKIP "needs the quiet window (owner decision: the 30B run pins ~15 GiB of RAM and runs only when no other agents or builds run); rerun with --allow-offload"
    return 0
  fi
  if ! "$BIN" --help | grep -q -- "--expert-offload"; then result offload SKIP "server has no --expert-offload"; return 0; fi
  if [[ -z "$snap" || ! -e "$ROOT/docs/validation/offload-qwen3-30b-3060.md" ]]; then result offload SKIP "Qwen3-30B-A3B-GPTQ-Int4 snapshot not found"; return 0; fi
  # Quiet-machine preflight (owner decision: the 30B run pins ~15 GiB of 30 GiB RAM).
  local avail; avail=$(mem_avail_mib)
  local busy; busy=$(pgrep -x -d, 'cargo|rustc|cc1plus|nvcc|ld' || true)
  local gpu_apps; gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | paste -sd, || true)
  if (( avail < 22528 )) || [[ -n "$busy" || -n "$gpu_apps" ]]; then
    result offload SKIP "machine not quiet: MemAvailable ${avail} MiB (need 22528), builds [${busy}], GPU apps [${gpu_apps}]"
    return 0
  fi
  local save_model="$MODEL"; MODEL="${snap%/}"
  local saved_mnbt=(${MNBT[@]+"${MNBT[@]}"}); MNBT=()
  if ! start_server "$WORK/offload.log" --expert-offload --expert-cache-mib auto --offload-max-batch 1 --max-model-len 8192 \
      --kv int8 --request-timeout-secs 1800 --expert-profile "$WORK/expert-profile.json" --expert-profile-save-secs 0 \
      --host-kv-cache-mib auto; then
    MODEL="$save_model"; MNBT=(${saved_mnbt[@]+"${saved_mnbt[@]}"})
    result offload FAIL "start failed"; return 0
  fi
  py short "$PORT" 3 "$WORK/offload-req.json"
  local arena hk avail_b floor_b budget
  arena=$(metric 'crabinfer_host_ram_reserved_bytes{consumer="expert_arena"}')
  hk=$(metric 'crabinfer_host_ram_reserved_bytes{consumer="host_kv"}')
  avail_b=$(metric crabinfer_host_ram_available_bytes); floor_b=$(metric crabinfer_host_ram_floor_bytes)
  budget=$(metric crabinfer_host_kv_budget_bytes)
  grep -aE "host KV tier" "$WORK/offload.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -2
  stop_server
  MODEL="$save_model"; MNBT=(${saved_mnbt[@]+"${saved_mnbt[@]}"})
  local detail="arena=${arena} host_kv=${hk} budget=${budget} available=${avail_b} floor=${floor_b}"
  local ok=1 note=""
  python3 -I -c "import sys; sys.exit(0 if float('$arena') > 0 else 1)" || ok=0
  python3 -I -c "import sys; sys.exit(0 if float('$avail_b') >= float('$floor_b') else 1)" || ok=0
  if python3 -I -c "import sys; sys.exit(0 if float('$budget') > 0 else 1)"; then
    python3 -I -c "import sys; sys.exit(0 if float('$hk') > 0 else 1)" || ok=0
  else
    python3 -I -c "import sys; sys.exit(0 if float('$hk') == 0 else 1)" || ok=0
    note="; auto budget 0: arena took the headroom"
  fi
  if (( ok )); then result offload PASS "$detail$note"; else result offload FAIL "$detail$note"; fi
}

case "$CHECK" in
  restore) check_restore;;
  int8) check_int8;;
  pin) check_pin;;
  baseline) check_baseline;;
  offload) check_offload;;
  all) check_restore; check_int8; check_pin; check_baseline; check_offload;;
esac

echo "== $FAILS check(s) failed"
(( FAILS == 0 ))
