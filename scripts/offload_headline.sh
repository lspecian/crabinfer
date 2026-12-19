#!/usr/bin/env bash
# OFFL-10 headline (plan 14-09): Qwen3-30B-A3B-GPTQ-Int4 with --expert-offload on the
# RTX 3060 Laptop 6 GB / 30 GiB RAM, plus the OFFL-06 (adaptive swaps) and OFFL-07
# (next-layer prefetch) A/Bs that decide those defaults.
#
# The run maps a 15.2 GiB pinned expert arena, so it OOMs or swaps if a parallel build
# or another agent runs (14-RESEARCH Pitfall 16). Every subcommand that starts a server
# runs the quiet-machine preflight first and then holds /tmp/crabinfer-gpu.lock for its
# whole duration.
#
# Usage:
#   scripts/offload_headline.sh preflight [--lock-held] [--seed-profile SRC=DST]...
#       quiet-machine checks (exit 0 only if every row passes):
#         a. no cargo/rustc/ld/ld.lld/ld.bfd/ld.gold/mold/cc1plus/ptxas/cicc (pgrep -x)
#            and no nvcc (pgrep -f) outside this script's own process tree
#         b. no GPU compute process (nvidia-smi --query-compute-apps) outside our tree
#         c. MemAvailable >= HEADLINE_MIN_AVAIL_GIB (default 22)
#         d. swap-in + swap-out < 10 MiB over a 10 s vmstat sample
#         e. /tmp/crabinfer-gpu.lock acquirable within 5 s ("held by this run" with
#            --lock-held, which is how the ab_bench pre-start hook calls it)
#       --seed-profile SRC=DST: after a PASS, copy SRC over DST (used by the A/B hook so
#       every server start begins from the same frozen expert profile)
#   scripts/offload_headline.sh fetch
#       HF download only (never starts a server): curl of the pinned revision into the
#       crabinfer hub cache (~/.cache/crabinfer/models--Qwen--Qwen3-30B-A3B-GPTQ-Int4/
#       snapshots/<rev>/, the layout hub_download.rs/hf-hub reads), size + sha256 checks
#   scripts/offload_headline.sh static [--batch 1|4]
#       batch 1 (default): warm pass (writes the seed expert profile and a real-model
#       --dump-routing trace), then the measured static-cache pass: "Paris" coherence,
#       3 decode-heavy (~32 tok prompt, 256 tok) + 1 prefill-heavy (~2K tok, 16 tok)
#       requests, /metrics before/after, nvidia-smi + MemAvailable sampler.
#       batch 4: --offload-max-batch 4, 4 concurrent decode-heavy requests.
#   scripts/offload_headline.sh replay [--slots LIST]
#       replay the warm-pass routing trace with scripts/replay_cache_policy.py (no GPU)
#   scripts/offload_headline.sh ab-adapt | ab-prefetch | ab-both [--vs adapt|prefetch]
#       ab_bench.py ABBA with an A-vs-A' noise arm, 3 rounds x 6 requests x 128 tokens,
#       prompts file, expert counters, preflight before every server start
#   scripts/offload_headline.sh report     concatenate the fragments into report.md
#   scripts/offload_headline.sh --self-test
#       offline checks of the parsers, then the preflight (shown, not gating), then a short
#       static plumbing run against a small local dense model (no offload, no arena)
#
# Outputs: $HEADLINE_OUT (default /tmp/crabinfer-offload-headline/): per run a directory
# with server.log, metrics-{before,after}.txt, sampler.csv, measure.json, summary.json
# and fragment.md; preflight-*.txt; ab-*/ (ab_bench JSON + server logs + fragment.md).
#
# Env: HEADLINE_BIN (target/release/crabinfer-server), HEADLINE_OUT, HEADLINE_PORT (18490),
#   HEADLINE_KV (int8; "auto" = fp16 KV), HEADLINE_MIN_AVAIL_GIB (22),
#   HEADLINE_HEALTH_TIMEOUT (900), HEADLINE_LOCK_WAIT (seconds to wait for the GPU lock in
#   --self-test only; default 1800), HEADLINE_CACHE (~/.cache/crabinfer), SELFTEST_MODEL.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$REPO_DIR/scripts/offload_headline.sh"
BIN="${HEADLINE_BIN:-$REPO_DIR/target/release/crabinfer-server}"
OUT="${HEADLINE_OUT:-/tmp/crabinfer-offload-headline}"
PORT="${HEADLINE_PORT:-18490}"
LOCK="/tmp/crabinfer-gpu.lock"
MIN_AVAIL_GIB="${HEADLINE_MIN_AVAIL_GIB:-22}"
SWAP_MAX_KIB=$((10 * 1024))
HEALTH_TIMEOUT="${HEADLINE_HEALTH_TIMEOUT:-900}"
RAM_TOL_MIB=512
REQ_TIMEOUT="${HEADLINE_REQUEST_TIMEOUT:-1800}"

MODEL_REPO="Qwen/Qwen3-30B-A3B-GPTQ-Int4"
MODEL_REV="9b534e4318b7ebc3c961a839f13eb18b1833f441"
MODEL_ST_BYTES=16933256392
MODEL_ST_SHA="1ad50ff713f7be134a479990e9d70472f5c8ab12e0745d824e25d22f389c8495"
CACHE_ROOT="${HEADLINE_CACHE:-$HOME/.cache/crabinfer}"
MODEL_HUB_DIR="$CACHE_ROOT/models--${MODEL_REPO//\//--}"
MODEL_DIR="$MODEL_HUB_DIR/snapshots/$MODEL_REV"
MODEL_FILES=(config.json generation_config.json quantize_config.json tokenizer.json
             tokenizer_config.json vocab.json merges.txt LICENSE model.safetensors)

PROMPTS_FILE="$REPO_DIR/scripts/offload_prompts.jsonl"
AB_METRICS="crabinfer_expert_hits_total,crabinfer_expert_misses_total,crabinfer_expert_swaps_total,crabinfer_expert_prefetch_used_total,crabinfer_expert_prefetch_issued_total,crabinfer_expert_pcie_bytes_total,crabinfer_expert_cpu_computed_total,crabinfer_expert_tokens_total"

# The outermost invocation owns the process tree that the preflight ignores.
export HEADLINE_ROOT_PID="${HEADLINE_ROOT_PID:-$$}"
export RUST_LOG="${RUST_LOG:-info}"

log() { echo "[offload-headline] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

kv_mode() { # chosen KV mode: HEADLINE_KV, else the static run's fallback decision, else int8
  if [[ -n "${HEADLINE_KV:-}" ]]; then echo "$HEADLINE_KV"
  elif [[ -s "$OUT/kv_mode" ]]; then cat "$OUT/kv_mode"
  else echo int8; fi
}

# base_flags BATCH -> the headline flags (exact strings go into every summary)
base_flags() {
  local batch="${1:-1}" kv len=8192
  kv="$(kv_mode)"
  # batch 4 keeps 8192 only with int8 KV (it passed the 13-06b gate); fp16 KV drops to 2048
  if [[ "$batch" != 1 && "$kv" != int8 ]]; then len=2048; fi
  # --request-timeout-secs: the default 120 s now returns 504 (no longer finish_reason
  # length), so a slow 30B request would be cut; 1800 s bounds a hung run instead.
  echo "--model $MODEL_DIR --serving --expert-offload --expert-cache-mib auto --offload-max-batch $batch --max-model-len $len --kv $kv --request-timeout-secs $REQ_TIMEOUT"
}

# ---------------------------------------------------------------- python helper
read -r -d '' PYHELPER <<'PY' || true
import json, os, re, statistics, sys, threading, time, urllib.request

def metric_sum(text, name):
    tot, seen = 0.0, False
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        head = line.split()[0]
        if head == name or head.startswith(name + "{"):
            try:
                tot += float(line.split()[-1]); seen = True
            except ValueError:
                pass
    return tot if seen else None

def metric_label(text, name, label):
    for line in text.splitlines():
        if line.startswith(name + "{") and label + '="' in line:
            return line.split(label + '="', 1)[1].split('"', 1)[0]
    return None

def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def stream_chat(port, prompt, max_tokens):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); first = last = None; usage = None; chunks = 0; text = []
    with post(port, "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                c = (ch.get("delta") or {}).get("content")
                if c:
                    now = time.time(); chunks += 1; text.append(c)
                    first = first or now; last = now
    t_end = time.time()
    pt = (usage or {}).get("prompt_tokens"); ct = (usage or {}).get("completion_tokens", chunks)
    ttft = (first - t0) if first else None
    dec = (ct - 1) / (last - first) if first and last and last > first and ct > 1 else None
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": ttft, "wall_s": t_end - t0,
            "t_start": t0, "t_end": t_end, "decode_tok_s": dec,
            "prompt_tok_s": (pt / ttft) if pt and ttft else None, "chunks": chunks,
            "text_head": "".join(text)[:160]}

DECODE_PROMPTS = [
    "Write a detailed story about an engineer who repairs an old lighthouse on a remote island and finds a hidden logbook.",
    "Explain step by step how a refrigerator moves heat from the inside to the outside, with an everyday analogy for each step.",
    "Describe a full day in the life of a medieval baker, from lighting the oven before dawn to the last customer at dusk.",
    "List and explain ten practical tips for writing clear technical documentation for a software library, with examples.",
]

def long_prompt(target_words=1500):
    topics = ["rivers", "glaciers", "markets", "bridges", "orchards", "harbors", "deserts", "libraries"]
    parts, i = [], 0
    while sum(len(p.split()) for p in parts) < target_words:
        t = topics[i % len(topics)]
        parts.append(f"Note {i + 1}: the survey team recorded that the {t} near station {i * 7 % 97} changed "
                     f"over {i % 12 + 2} seasons; measurements of width, depth and traffic were taken at "
                     f"{i % 5 + 3} points, and the team compared them with records kept since year {1900 + i * 3}.")
        i += 1
    return "\n".join(parts) + "\n\nSummarize the main trends in these notes in two sentences."

def cmd_measure(args):
    port, mode, out = int(args[0]), args[1], args[2]
    res = {"mode": mode, "requests": []}
    paris_n = 16
    with post(port, "/v1/completions", {"model": "m", "prompt": "The capital of France is",
                                        "max_tokens": paris_n, "temperature": 0}) as r:
        txt = json.load(r)["choices"][0].get("text", "")
    res["coherence"] = {"prompt": "The capital of France is", "text": txt, "pass": "Paris" in txt}
    if not res["coherence"]["pass"]:
        json.dump(res, open(out, "w"), indent=2); print("COHERENCE FAIL: " + repr(txt)); sys.exit(3)
    if mode == "warm":
        prompts = [json.loads(l)["prompt"] for l in open(args[3]) if l.strip()]
        for p in DECODE_PROMPTS + prompts:
            res["requests"].append({"kind": "warm", **stream_chat(port, p, 128)})
    elif mode in ("b1", "selftest"):
        n_dec, mt = (3, 256) if mode == "b1" else (2, 32)
        for p in DECODE_PROMPTS[:n_dec]:
            res["requests"].append({"kind": "decode", **stream_chat(port, p, mt)})
        res["requests"].append({"kind": "prefill", **stream_chat(port, long_prompt(1350 if mode == "b1" else 300), 16)})
    elif mode == "b4":
        stream_chat(port, DECODE_PROMPTS[3], 16)  # warmup at batch 1
        for rnd in range(2):
            got = [None] * 4
            def go(i):
                got[i] = stream_chat(port, DECODE_PROMPTS[i], 256)
            th = [threading.Thread(target=go, args=(i,)) for i in range(4)]
            [t.start() for t in th]; [t.join() for t in th]
            wall = max(g["t_end"] for g in got) - min(g["t_start"] for g in got)
            agg = sum(g["completion_tokens"] for g in got) / wall
            res["requests"] += [{"kind": f"b4r{rnd}", **g} for g in got]
            res.setdefault("batch4_aggregate_tok_s", []).append(agg)
    json.dump(res, open(out, "w"), indent=2)

def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None

def budget_table(log_text):
    lines = log_text.splitlines(); out = []
    for i, l in enumerate(lines):
        if "expert offload VRAM budget" in l:
            out = ["expert offload VRAM budget:"]
            for m in lines[i + 1:i + 40]:
                if m.startswith("  "):
                    out.append(m)
                else:
                    break
    return out

def cmd_summarize(args):
    d = args[0]
    meta = json.load(open(f"{d}/meta.json"))
    m = json.load(open(f"{d}/measure.json")) if os.path.exists(f"{d}/measure.json") else {}
    rd = lambda p: open(p, errors="replace").read() if os.path.exists(p) else ""
    before, after, logt = rd(f"{d}/metrics-before.txt"), rd(f"{d}/metrics-after.txt"), rd(f"{d}/server.log")
    def delta(n):
        a, b = metric_sum(before, n), metric_sum(after, n)
        return None if a is None or b is None else b - a
    g = lambda n: metric_sum(after, n)
    s = {"meta": meta, "coherence": m.get("coherence")}
    reqs = m.get("requests", [])
    dec = [r for r in reqs if r["kind"] == "decode" or r["kind"].startswith("b4")]
    pre = [r for r in reqs if r["kind"] == "prefill"]
    s["decode_tok_s_median"] = med([r["decode_tok_s"] for r in dec])
    s["decode_tok_s_all"] = [r["decode_tok_s"] for r in dec]
    s["prompt_tok_s_prefill"] = med([r["prompt_tok_s"] for r in pre])
    s["prefill_prompt_tokens"] = pre[0]["prompt_tokens"] if pre else None
    s["ttft_decode_median_s"] = med([r["ttft_s"] for r in dec])
    if "batch4_aggregate_tok_s" in m:
        s["batch4_aggregate_tok_s"] = m["batch4_aggregate_tok_s"]
    hits, miss = delta("crabinfer_expert_hits_total"), delta("crabinfer_expert_misses_total")
    s["hit_rate_window"] = (hits / (hits + miss)) if hits is not None and miss is not None and hits + miss > 0 else None
    hs, hc = delta("crabinfer_expert_request_hit_rate_sum"), delta("crabinfer_expert_request_hit_rate_count")
    s["request_hit_rate_mean"] = (hs / hc) if hs is not None and hc else None
    for k in ["swaps_total", "prefetch_issued_total", "prefetch_used_total", "pcie_bytes_total",
              "cpu_computed_total", "tokens_total", "hits_total", "misses_total", "offload_steps_total",
              "layers_overlapped_total"]:
        s["d_" + k] = delta("crabinfer_expert_" + k)
    # overlap (14-06): share of offloaded MoE layer calls (steps x 48 layers) whose GPU hits
    # were still running when the CPU misses started
    st, ov = s["d_offload_steps_total"], s["d_layers_overlapped_total"]
    s["overlap_frac"] = (ov / (st * 48)) if st and ov is not None else None
    for k in ["arena_bytes", "arena_pinned_bytes", "cache_slots", "cache_bytes", "cache_budget_bytes",
              "vram_floor_bytes", "h2d_gbps", "offload_tau", "profile_loaded", "adapt_enabled", "prefetch_enabled"]:
        s["expert_" + k] = g("crabinfer_expert_" + k)
    s["pinned_host_bytes"] = g("crabinfer_pinned_host_bytes")
    for k in ["kv_cache_blocks_total", "kv_bytes_per_block", "kv_allocated_bytes", "kv_budget_bytes"]:
        s[k] = g("crabinfer_" + k)
    s["kv_cache_dtype"] = metric_label(after, "crabinfer_kv_cache_dtype", "dtype")
    tok, cpu = s["d_tokens_total"], s["d_cpu_computed_total"]
    s["cpu_experts_per_token"] = (cpu / tok) if tok and cpu is not None else None
    w = [r for r in reqs if r.get("t_start")]
    if w and s["d_pcie_bytes_total"] is not None:
        span = max(r["t_end"] for r in w) - min(r["t_start"] for r in w)
        s["pcie_gbps_avg_window"] = s["d_pcie_bytes_total"] / span / 1e9 if span > 0 else None
    # sampler: ts,vram_used_mib,vram_total_mib,gen,width,gpu_util,memavail_kib,rss_kib
    rows = []
    for l in rd(f"{d}/sampler.csv").splitlines()[1:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) >= 8:
            rows.append(p)
    num = lambda x: float(x) if re.fullmatch(r"-?[0-9.]+", x or "") else None
    if rows:
        s["peak_vram_used_mib"] = max((num(r[1]) or 0) for r in rows)
        s["vram_total_mib"] = num(rows[-1][2])
        s["min_memavail_gib"] = min((num(r[6]) or 1e18) for r in rows) / 1048576
        s["peak_server_rss_gib"] = max((num(r[7]) or 0) for r in rows) / 1048576
        links = {}
        for r in rows:
            if (num(r[5]) or 0) > 0:
                links[f"gen{r[3]} x{r[4]}"] = links.get(f"gen{r[3]} x{r[4]}", 0) + 1
        s["pcie_link_under_load"] = max(links, key=links.get) if links else None
    s["free_vram_after_fill_mib"] = meta.get("free_vram_after_fill_mib")
    s["budget_table"] = budget_table(logt)
    s["offload_log"] = [l for l in logt.splitlines() if "expert offload:" in l][:12]
    s["settle"] = meta.get("settle")
    json.dump(s, open(f"{d}/summary.json", "w"), indent=2)
    f = lambda x, fmt="{:.2f}": "n/a" if x is None else fmt.format(x)
    gib = lambda b: "n/a" if b is None else f"{b / 2**30:.2f}"
    md = [f"### {meta['name']} ({meta.get('when', '')})", "",
          f"- commit `{meta.get('commit')}`, binary `{meta.get('bin')}`",
          f"- flags: `{meta.get('flags')}`",
          f"- coherence: {'PASS' if (s['coherence'] or {}).get('pass') else 'FAIL'} "
          f"(\"The capital of France is\" -> {json.dumps((s['coherence'] or {}).get('text', ''))})", "",
          "| decode tok/s (median) | prompt tok/s (~2K) | hit rate (window) | request hit rate (mean) | CPU experts/token | H2D GB/s (probe) | PCIe GB/s (avg) | tau | pinned GiB | arena GiB | cache slots | free VRAM after fill MiB | peak VRAM MiB | min MemAvailable GiB | peak RSS GiB | link |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
          f"| {f(s['decode_tok_s_median'])} | {f(s['prompt_tok_s_prefill'], '{:.0f}')} | {f(s['hit_rate_window'], '{:.3f}')} | "
          f"{f(s['request_hit_rate_mean'], '{:.3f}')} | {f(s['cpu_experts_per_token'])} | {f(s['expert_h2d_gbps'])} | "
          f"{f(s.get('pcie_gbps_avg_window'), '{:.3f}')} | {f(s['expert_offload_tau'], '{:.0f}')} | {gib(s['pinned_host_bytes'])} | "
          f"{gib(s['expert_arena_bytes'])} | {f(s['expert_cache_slots'], '{:.0f}')} | {f(s['free_vram_after_fill_mib'], '{:.0f}')} | "
          f"{f(s.get('peak_vram_used_mib'), '{:.0f}')} | {f(s.get('min_memavail_gib'))} | {f(s.get('peak_server_rss_gib'))} | {s.get('pcie_link_under_load')} |", ""]
    if "batch4_aggregate_tok_s" in s:
        md.append(f"- batch-4 aggregate tok/s per round: {[round(x, 2) for x in s['batch4_aggregate_tok_s']]}")
    kvb, bpb = s["kv_cache_blocks_total"], s["kv_bytes_per_block"]
    md.append(f"- KV/cache split: KV {f(kvb, '{:.0f}')} blocks x {f(bpb, '{:.0f}')} B = "
              f"{'n/a' if kvb is None or bpb is None else f'{kvb * bpb / 2**20:.1f} MiB'} ({s['kv_cache_dtype']}); "
              f"expert cache {f(s['expert_cache_slots'], '{:.0f}')} slots / {gib(s['expert_cache_bytes'])} GiB "
              f"(budget {gib(s['expert_cache_budget_bytes'])} GiB)")
    md.append(f"- counters over the window: swaps {s['d_swaps_total']}, prefetch issued/used "
              f"{s['d_prefetch_issued_total']}/{s['d_prefetch_used_total']}, PCIe bytes {s['d_pcie_bytes_total']}")
    md.append(f"- settle after exit: {json.dumps(s['settle'])}")
    if s["budget_table"]:
        md += ["", "```", *s["budget_table"], "```"]
    open(f"{d}/fragment.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

def cmd_ab_fragment(args):
    j, name, out = json.load(open(args[0])), args[1], args[2]
    sm = j.get("summaries", {}); mt = j.get("metrics", {})
    md = [f"### A/B {name}", "", f"- arm A: `{args[3]}`", f"- arm B: `{args[4]}`", "",
          "| arm | median tok/s | min | max | round medians | hit rate | swaps | prefetch issued/used | PCIe bytes |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a in ["A", "B", "A'"]:
        if a not in sm:
            continue
        x = sm[a]; d = (mt.get(a) or {}).get("deltas", {})
        hr = (mt.get(a) or {}).get("hit_rate")
        md.append(f"| {a} | {x['median']:.2f} | {x['min']:.2f} | {x['max']:.2f} | "
                  f"{[round(v, 2) for v in x['round_medians']]} | {'n/a' if hr is None else f'{hr:.3f}'} | "
                  f"{d.get('crabinfer_expert_swaps_total')} | {d.get('crabinfer_expert_prefetch_issued_total')}/"
                  f"{d.get('crabinfer_expert_prefetch_used_total')} | {d.get('crabinfer_expert_pcie_bytes_total')} |")
    noise = j.get("noise_pct")
    md += ["", f"- delta B vs A: {j.get('delta_pct', 0):+.2f}%, A-vs-A' noise band: "
               f"{'n/a' if noise is None else f'{noise:.2f}%'} -> **{j.get('verdict')}**",
           f"- baseline/leak errors: {j.get('errors') or 'none'}",
           f"- flip rule (plan 14-09): default ON only if delta > 0 and delta > noise and no errors -> "
           f"**{'FLIP' if (not j.get('errors')) and noise is not None and j.get('delta_pct', 0) > noise and j.get('delta_pct', 0) > 0 else 'KEEP OFF'}**"]
    if j.get("aborted"):
        md.append(f"- ABORTED: {j['aborted']}")
    open(out, "w").write("\n".join(md) + "\n"); print("\n".join(md))

def cmd_better(args):  # better single feature from two ab JSONs (B median relative to its own A)
    best, bv = None, None
    for name, p in zip(["adapt", "prefetch"], args):
        try:
            j = json.load(open(p))
        except OSError:
            continue
        v = j.get("delta_pct")
        if v is not None and (bv is None or v > bv):
            best, bv = name, v
    print(best or "")

def cmd_selftest(_):
    t = "# HELP x\ncrabinfer_expert_hits_total 30\ncrabinfer_expert_misses_total{layer=\"1\"} 5\n" \
        "crabinfer_expert_misses_total{layer=\"2\"} 5\ncrabinfer_kv_cache_dtype{dtype=\"int8\"} 1\n"
    assert metric_sum(t, "crabinfer_expert_hits_total") == 30
    assert metric_sum(t, "crabinfer_expert_misses_total") == 10
    assert metric_sum(t, "crabinfer_expert_hits") is None
    assert metric_label(t, "crabinfer_kv_cache_dtype", "dtype") == "int8"
    lp = long_prompt(1500); assert 1500 <= len(lp.split()) < 1700, len(lp.split())
    log = "2026 INFO x: expert offload VRAM budget:\n  total VRAM   5804.3 MiB\n  KV  4.0 MiB\nnext line\n"
    assert budget_table(log) == ["expert offload VRAM budget:", "  total VRAM   5804.3 MiB", "  KV  4.0 MiB"], budget_table(log)
    print("python helper self-test OK")

{"measure": cmd_measure, "summarize": cmd_summarize, "ab-fragment": cmd_ab_fragment,
 "better": cmd_better, "selftest": cmd_selftest}[sys.argv[1]](sys.argv[2:])
PY
py() { python3 -I -c "$PYHELPER" "$@"; }

# ---------------------------------------------------------------- process-tree helpers
ppid_of() { awk '/^PPid:/{print $2}' "/proc/$1/status" 2>/dev/null || true; }
is_ours() { # pid -> 0 if pid is this script, or descends from it or from HEADLINE_ROOT_PID
  local p="$1" n=0
  while [[ -n "$p" && "$p" -gt 1 && "$n" -lt 128 ]]; do
    [[ "$p" == "$$" || "$p" == "$HEADLINE_ROOT_PID" ]] && return 0
    p="$(ppid_of "$p")"; n=$((n + 1))
  done
  return 1
}
cmdline_of() { tr '\0' ' ' <"/proc/$1/cmdline" 2>/dev/null | cut -c1-90 || true; }

# vmstat_swap_kib: reads `vmstat 1 N` text on stdin, sums si+so (KiB/s, 1 s samples)
# over every sample except the first (the since-boot average)
vmstat_swap_kib() {
  awk 'NR==2 { for (i = 1; i <= NF; i++) { if ($i == "si") si = i; if ($i == "so") so = i } next }
       NR>2 && si { n++; if (n > 1) tot += $si + $so }
       END { if (!si) { print "ERR"; exit } print tot + 0 }'
}

# ---------------------------------------------------------------- preflight
preflight() {
  local lock_held=0 seeds=() fails=() a
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --lock-held) lock_held=1; shift;;
      --seed-profile) seeds+=("$2"); shift 2;;
      *) die "preflight: unknown arg $1";;
    esac
  done
  mkdir -p "$OUT"
  local report="$OUT/preflight-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt"
  local rows=()
  row() { rows+=("$(printf '%-3s %-52s %-5s %s' "$1" "$2" "$3" "$4")"); [[ "$3" == FAIL ]] && fails+=("$1 $2: $4"); return 0; }

  # a. builds
  local hits=() name pid
  for name in cargo rustc ld ld.lld ld.bfd ld.gold mold cc1plus ptxas cicc; do
    for pid in $(pgrep -x "$name" 2>/dev/null || true); do
      is_ours "$pid" && continue
      hits+=("$pid($name)")
    done
  done
  for pid in $(pgrep -f nvcc 2>/dev/null || true); do
    [[ -d /proc/$pid ]] || continue
    is_ours "$pid" && continue
    hits+=("$pid(nvcc: $(cmdline_of "$pid" | cut -c1-40))")
  done
  if [[ ${#hits[@]} -eq 0 ]]; then row a "no cargo/rustc/ld/mold/cc1plus/ptxas/cicc/nvcc" PASS "none running"
  else row a "no cargo/rustc/ld/mold/cc1plus/ptxas/cicc/nvcc" FAIL "${#hits[@]} running: ${hits[*]:0:8}"; fi

  # b. GPU compute processes
  local apps others=()
  if apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)"; then
    while IFS= read -r a; do
      [[ -z "${a// /}" ]] && continue
      pid="${a%%,*}"; pid="${pid// /}"
      is_ours "$pid" && continue
      others+=("$a")
    done <<<"$apps"
    if [[ ${#others[@]} -eq 0 ]]; then row b "no other GPU compute processes" PASS "nvidia-smi compute apps: none"
    else row b "no other GPU compute processes" FAIL "${others[*]}"; fi
  else
    row b "no other GPU compute processes" FAIL "nvidia-smi failed: ${apps:0:80}"
  fi

  # c. MemAvailable
  local avail_kib
  avail_kib="$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"
  local avail_gib
  avail_gib="$(awk -v k="$avail_kib" 'BEGIN{printf "%.2f", k/1048576}')"
  if awk -v k="$avail_kib" -v m="$MIN_AVAIL_GIB" 'BEGIN{exit !(k >= m*1048576)}'; then
    row c "MemAvailable >= ${MIN_AVAIL_GIB} GiB" PASS "${avail_gib} GiB"
  else row c "MemAvailable >= ${MIN_AVAIL_GIB} GiB" FAIL "${avail_gib} GiB"; fi

  # d. swap activity over 10 s. After a 17 GiB server exits, other processes page
  # their swapped-out memory back in for a while (one 16 MiB si burst aborted an A/B),
  # so up to HEADLINE_SWAP_TRIES samples are taken (default 4: about 40 s); the row
  # passes on the first quiet 10 s window and reports every sample. Sustained
  # swapping (a competing job) still fails every sample.
  local sw tries=0 samples=()
  while :; do
    tries=$((tries + 1))
    sw="$(vmstat 1 11 2>/dev/null | vmstat_swap_kib || echo ERR)"
    samples+=("$sw")
    [[ "$sw" == ERR || -z "$sw" ]] && break
    [[ "$sw" -lt "$SWAP_MAX_KIB" ]] && break
    [[ "$tries" -ge "${HEADLINE_SWAP_TRIES:-4}" ]] && break
  done
  local swd="${sw} KiB"
  [[ "${#samples[@]}" -gt 1 ]] && swd="${sw} KiB (samples: ${samples[*]} KiB)"
  if [[ "$sw" == ERR || -z "$sw" ]]; then row d "swap in+out < 10 MiB over 10 s (vmstat)" FAIL "vmstat unreadable"
  elif [[ "$sw" -lt "$SWAP_MAX_KIB" ]]; then row d "swap in+out < 10 MiB over 10 s (vmstat)" PASS "$swd"
  else row d "swap in+out < 10 MiB over 10 s (vmstat)" FAIL "$swd"; fi

  # e. GPU lock
  if [[ "$lock_held" -eq 1 ]]; then row e "GPU lock $LOCK acquirable in 5 s" PASS "held by this run"
  elif flock -w 5 "$LOCK" true 2>/dev/null; then row e "GPU lock $LOCK acquirable in 5 s" PASS "acquired and released"
  else
    local holders
    holders="$(fuser "$LOCK" 2>/dev/null | tr -s ' ' || true)"
    row e "GPU lock $LOCK acquirable in 5 s" FAIL "busy${holders:+ (fds held by pids:$holders)}"
  fi

  # informational rows (never gating)
  local gpu
  gpu="$(nvidia-smi --query-gpu=memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader 2>/dev/null | head -1 || echo n/a)"
  row i "GPU memory used/total, link (idle)" INFO "$gpu"
  row i "load average" INFO "$(cut -d' ' -f1-3 /proc/loadavg)"
  row i "swap used" INFO "$(free -m | awk '/^Swap:/{print $3" MiB of "$2" MiB"}')"
  row i "RLIMIT_MEMLOCK" INFO "$(ulimit -l) KiB (cuMemHostRegister pins via the driver; pageable fallback exists)"
  row i "disk free (cache)" INFO "$(df -h "$CACHE_ROOT" 2>/dev/null | awk 'NR==2{print $4}')"

  {
    echo "offload headline preflight $(date -u +%FT%TZ) (pid $$, root ${HEADLINE_ROOT_PID})"
    printf '%-3s %-52s %-5s %s\n' "" "check" "state" "detail"
    printf '%s\n' "${rows[@]}"
    if [[ ${#fails[@]} -eq 0 ]]; then echo "PREFLIGHT PASS"
    else echo "PREFLIGHT FAIL (${#fails[@]}): $(IFS=';'; echo "${fails[*]}")"; fi
  } | tee "$report"
  [[ ${#fails[@]} -eq 0 ]] || return 1
  local s
  for s in "${seeds[@]}"; do
    [[ -f "${s%%=*}" ]] || die "seed profile missing: ${s%%=*}"
    cp -f "${s%%=*}" "${s#*=}"
  done
  return 0
}

# ---------------------------------------------------------------- fetch
fetch() {
  command -v curl >/dev/null || die "curl not found"
  mkdir -p "$MODEL_DIR" "$MODEL_HUB_DIR/refs"
  local auth=()
  [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  local listing
  listing="$(curl -sfL "${auth[@]}" "https://huggingface.co/api/models/$MODEL_REPO/tree/$MODEL_REV" | python3 -I -c '
import json, sys
for f in json.load(sys.stdin):
    if f.get("type") == "file":
        print(f["path"], f.get("size", 0), (f.get("lfs") or {}).get("oid", "-"))
')" || die "cannot list $MODEL_REPO@$MODEL_REV"
  local need avail
  need=$((MODEL_ST_BYTES + (1 << 30)))
  avail="$(df -B1 --output=avail "$CACHE_ROOT" | tail -1 | tr -d ' ')"
  local have=0
  [[ -f "$MODEL_DIR/model.safetensors" ]] && have="$(stat -c %s "$MODEL_DIR/model.safetensors")"
  [[ -f "$MODEL_DIR/model.safetensors.part" ]] && have="$(stat -c %s "$MODEL_DIR/model.safetensors.part")"
  (( avail + have >= need )) || die "not enough disk: $avail bytes free, need $((need - have)) more"
  local f p sz oid
  for f in "${MODEL_FILES[@]}"; do
    read -r p sz oid < <(awk -v f="$f" '$1 == f' <<<"$listing") || die "$f not in the $MODEL_REV listing"
    if [[ -f "$MODEL_DIR/$f" && "$(stat -c %s "$MODEL_DIR/$f")" == "$sz" ]]; then
      log "have $f ($sz bytes)"; continue
    fi
    log "downloading $f ($((sz / 1000000)) MB) @ $MODEL_REV"
    curl -fL --retry 5 --retry-delay 5 -C - "${auth[@]}" -sS -o "$MODEL_DIR/$f.part" \
      "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$f" || die "download failed: $f"
    [[ "$(stat -c %s "$MODEL_DIR/$f.part")" == "$sz" ]] || die "$f: size $(stat -c %s "$MODEL_DIR/$f.part") != $sz"
    mv "$MODEL_DIR/$f.part" "$MODEL_DIR/$f"
  done
  # hf-hub (hub_download.rs) resolves `--model Qwen/...` via refs/main -> snapshots/<rev>
  if [[ ! -s "$MODEL_HUB_DIR/refs/main" ]]; then printf '%s' "$MODEL_REV" >"$MODEL_HUB_DIR/refs/main"; fi
  [[ "$(cat "$MODEL_HUB_DIR/refs/main")" == "$MODEL_REV" ]] \
    || log "note: refs/main is $(cat "$MODEL_HUB_DIR/refs/main"), not $MODEL_REV; the script passes the snapshot dir"
  # verification: exact size, LFS sha256 (cached in a marker), required files
  local st="$MODEL_DIR/model.safetensors"
  [[ "$(stat -c %s "$st")" == "$MODEL_ST_BYTES" ]] || die "model.safetensors is $(stat -c %s "$st") bytes, expected $MODEL_ST_BYTES"
  for f in config.json quantize_config.json tokenizer.json tokenizer_config.json; do
    [[ -s "$MODEL_DIR/$f" ]] || die "missing $f"
  done
  local marker="$MODEL_DIR/.crabinfer-sha256-verified"
  if [[ "$(cat "$marker" 2>/dev/null)" != "$MODEL_ST_SHA $(stat -c %Y "$st")" ]]; then
    log "sha256 model.safetensors (17 GB, about 1-2 min)"
    local got
    got="$(sha256sum "$st" | cut -d' ' -f1)"
    [[ "$got" == "$MODEL_ST_SHA" ]] || die "model.safetensors sha256 $got != $MODEL_ST_SHA"
    echo "$MODEL_ST_SHA $(stat -c %Y "$st")" >"$marker"
  fi
  local tok_sha
  tok_sha="$(awk '$1 == "tokenizer.json" {print $3}' <<<"$listing")"
  [[ "$(sha256sum "$MODEL_DIR/tokenizer.json" | cut -d' ' -f1)" == "$tok_sha" ]] || die "tokenizer.json sha256 mismatch"
  log "model OK: $MODEL_DIR"
  log "  model.safetensors $MODEL_ST_BYTES bytes, sha256 $MODEL_ST_SHA (verified)"
  du -sh --apparent-size "$MODEL_DIR" >&2
}

# ---------------------------------------------------------------- server lifecycle
SERVER_PID=""
SAMPLER_PID=""
stop_sampler() {
  if [[ -n "$SAMPLER_PID" ]]; then kill "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" 2>/dev/null || true; SAMPLER_PID=""; fi
}
stop_server() {
  stop_sampler
  if [[ -n "$SERVER_PID" ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    local i
    for i in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT INT TERM

vram_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
vram_total_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
memavail_kib() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }

start_sampler() { # csv path, server pid
  local csv="$1" spid="$2"
  echo "ts,vram_used_mib,vram_total_mib,pcie_gen,pcie_width,gpu_util,memavail_kib,server_rss_kib" >"$csv"
  (
    while kill -0 "$spid" 2>/dev/null; do
      g="$(nvidia-smi --query-gpu=memory.used,memory.total,pcie.link.gen.current,pcie.link.width.current,utilization.gpu \
           --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo ',,,,')"
      rss="$(awk '/^VmRSS:/{print $2}' "/proc/$spid/status" 2>/dev/null || echo 0)"
      echo "$(date +%s.%N | cut -c1-14),$g,$(memavail_kib),${rss:-0}" >>"$csv"
      sleep 1
    done
  ) &
  SAMPLER_PID=$!
}

# run_server NAME DIR FLAGS... : start, wait for /health, sampler on; sets SERVER_PID
run_server() {
  local name="$1" dir="$2"; shift 2
  mkdir -p "$dir"
  log "$name: starting $BIN $* --port $PORT"
  "$BIN" "$@" --port "$PORT" >"$dir/server.log" 2>&1 &
  SERVER_PID=$!
  start_sampler "$dir/sampler.csv" "$SERVER_PID"
  local t0 waited=0
  t0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "$name: server exited early (see $dir/server.log)"; SERVER_PID=""; return 1
    fi
    sleep 2; waited=$(( $(date +%s) - t0 ))
    if [[ "$waited" -ge "$HEALTH_TIMEOUT" ]]; then log "$name: health timeout after ${waited}s"; return 1; fi
  done
  echo "$(( $(date +%s) - t0 ))" >"$dir/load_seconds"
  log "$name: healthy after $(cat "$dir/load_seconds") s"
}

capture_failure() { # dir
  local dir="$1"
  {
    echo "== server.log tail"; tail -n 80 "$dir/server.log" 2>/dev/null || true
    echo "== budget / arena lines"; grep -E "expert offload|budget|arena|pinned|OOM|out of memory" "$dir/server.log" 2>/dev/null | tail -n 40 || true
    echo "== dmesg (oom)"; (dmesg 2>/dev/null || journalctl -k --no-pager -n 400 2>/dev/null || true) | grep -iE "oom|killed process|out of memory" | tail -n 20 || true
    echo "== free -b"; free -b
  } >"$dir/failure.txt" 2>&1
  log "failure details: $dir/failure.txt"
}

# settle DIR VRAM_BASE AVAIL_BASE : wait up to 60 s for VRAM and MemAvailable to return
settle_check() {
  local dir="$1" vb="$2" ab="$3" i v a ok=false
  for i in $(seq 1 60); do
    v="$(vram_used_mib)"; a="$(memavail_kib)"
    if [[ -n "$v" && "$v" -le $((vb + 64)) && "$a" -ge $((ab - RAM_TOL_MIB * 1024)) ]]; then ok=true; break; fi
    sleep 1
  done
  echo "{\"ok\": $ok, \"vram_base_mib\": $vb, \"vram_after_mib\": ${v:-null}, \"memavail_base_kib\": $ab, \"memavail_after_kib\": $a, \"ram_tol_mib\": $RAM_TOL_MIB, \"seconds\": $i}" >"$dir/settle.json"
  log "settle: ok=$ok vram ${v} MiB (base $vb), MemAvailable $((a / 1024)) MiB (base $((ab / 1024)))"
  $ok
}

hold_gpu_lock() { # wait seconds
  exec 9>"$LOCK"
  flock -w "$1" 9 || die "GPU lock $LOCK busy"
}

write_meta() { # dir name flags
  local dir="$1" name="$2" flags="$3" free_mib="${4:-null}"
  python3 -I -c '
import json, sys
d, name, flags, commit, binp, free, settle = sys.argv[1:8]
s = None
try:
    s = json.load(open(settle))
except OSError:
    pass
json.dump({"name": name, "flags": flags, "commit": commit, "bin": binp, "when": sys.argv[8],
           "free_vram_after_fill_mib": None if free == "null" else float(free), "settle": s},
          open(d + "/meta.json", "w"), indent=2)
' "$dir" "$name" "$flags" "$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    "$BIN" "$free_mib" "$dir/settle.json" "$(date -u +%FT%TZ)"
}

# one measured server run: NAME MODE FLAGS-STRING
measured_run() {
  local name="$1" mode="$2" flags="$3" dir="$OUT/$1"
  rm -rf "$dir"; mkdir -p "$dir"
  local vb ab
  vb="$(vram_used_mib)"; ab="$(memavail_kib)"
  # shellcheck disable=SC2086
  if ! run_server "$name" "$dir" $flags; then capture_failure "$dir"; stop_server; return 2; fi
  local free_mib
  free_mib=$(( $(vram_total_mib) - $(vram_used_mib) ))
  curl -sf "http://127.0.0.1:$PORT/metrics" >"$dir/metrics-before.txt" || true
  local rc=0
  if [[ "$mode" == warm ]]; then
    py measure "$PORT" warm "$dir/measure.json" "$PROMPTS_FILE" || rc=$?
  else
    py measure "$PORT" "$mode" "$dir/measure.json" || rc=$?
  fi
  curl -sf "http://127.0.0.1:$PORT/metrics" >"$dir/metrics-after.txt" || true
  free -b >"$dir/free-during-load.txt"
  stop_server
  if ! settle_check "$dir" "$vb" "$ab" && [[ "$rc" -eq 0 ]]; then rc=4; fi
  write_meta "$dir" "$name" "$BIN $flags --port $PORT" "$free_mib"
  py summarize "$dir" >/dev/null || log "summarize failed for $dir"
  [[ "$rc" -eq 3 ]] && { log "$name: COHERENCE FAIL ($(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["coherence"]["text"])' "$dir/measure.json" 2>/dev/null))"; capture_failure "$dir"; }
  return "$rc"
}

gate() { # preflight then hold the lock for the rest of the process
  preflight || die "preflight failed; not starting a server (see the table above)"
  hold_gpu_lock 5
  log "holding $LOCK for the whole run"
}

need_model() {
  [[ -x "$BIN" ]] || die "server binary not found: $BIN (cargo build --release -p crabinfer-server --no-default-features --features cuda)"
  [[ -s "$MODEL_DIR/model.safetensors" && "$(stat -c %s "$MODEL_DIR/model.safetensors")" == "$MODEL_ST_BYTES" ]] \
    || die "model missing or incomplete at $MODEL_DIR (run: $SELF fetch)"
}

# ---------------------------------------------------------------- static
static_cmd() {
  local batch=1
  while [[ $# -gt 0 ]]; do case "$1" in --batch) batch="$2"; shift 2;; *) die "static: unknown arg $1";; esac; done
  need_model; mkdir -p "$OUT"; gate
  local seed="$OUT/profile-seed.json" rc
  if [[ "$batch" == 1 ]]; then
    # warm pass: seed profile + real-model routing trace for the replay (14-10)
    local kv
    kv="$(kv_mode)"
    rm -f "$seed" "$OUT/routing.jsonl"
    rc=0
    measured_run warm-b1 warm "$(base_flags 1) --expert-profile $seed --expert-profile-save-secs 0 --dump-routing $OUT/routing.jsonl" || rc=$?
    if [[ "$rc" -eq 3 && "$kv" == int8 && -z "${HEADLINE_KV:-}" ]]; then
      log "int8 KV failed coherence on Qwen3-30B-A3B; retrying the warm pass with --kv auto (fp16)"
      echo auto >"$OUT/kv_mode"; rm -f "$seed" "$OUT/routing.jsonl"; rc=0
      measured_run warm-b1-kvauto warm "$(base_flags 1) --expert-profile $seed --expert-profile-save-secs 0 --dump-routing $OUT/routing.jsonl" || rc=$?
    fi
    [[ "$rc" -eq 0 || "$rc" -eq 4 ]] || die "warm pass failed (rc $rc); see $OUT/warm-b1*/failure.txt. Do NOT start the A/Bs."
    [[ -n "${HEADLINE_KV:-}" || -s "$OUT/kv_mode" ]] || echo "$kv" >"$OUT/kv_mode"
    [[ -s "$seed" ]] || die "warm pass wrote no expert profile at $seed"
    cp -f "$seed" "$OUT/profile-static-b1.json"
    rc=0
    measured_run static-b1 b1 "$(base_flags 1) --expert-profile $OUT/profile-static-b1.json --expert-profile-save-secs 0" || rc=$?
    cat "$OUT/static-b1/fragment.md" 2>/dev/null || true
    return "$rc"
  else
    [[ -s "$seed" ]] || die "run '$SELF static' (batch 1) first: it writes the seed profile"
    cp -f "$seed" "$OUT/profile-static-b$batch.json"
    rc=0
    measured_run "static-b$batch" b4 "$(base_flags "$batch") --expert-profile $OUT/profile-static-b$batch.json --expert-profile-save-secs 0" || rc=$?
    cat "$OUT/static-b$batch/fragment.md" 2>/dev/null || true
    return "$rc"
  fi
}

# ---------------------------------------------------------------- replay
replay_cmd() {
  local slots=""
  while [[ $# -gt 0 ]]; do case "$1" in --slots) slots="$2"; shift 2;; *) die "replay: unknown arg $1";; esac; done
  [[ -s "$OUT/routing.jsonl" ]] || die "no trace at $OUT/routing.jsonl (run static first)"
  if [[ -z "$slots" ]]; then
    local total per
    total="$(python3 -I -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["expert_cache_slots"] or 0))' "$OUT/static-b1/summary.json" 2>/dev/null || echo 0)"
    per=$(( total / 48 ))
    slots="$(( per > 8 ? per - 8 : 4 )),$per,$(( per + 8 )),$(( per + 16 ))"
  fi
  local probe=()
  [[ -s /tmp/crabinfer-offload-probe.json ]] && probe=(--probe-json /tmp/crabinfer-offload-probe.json)
  python3 "$REPO_DIR/scripts/replay_cache_policy.py" "$OUT/routing.jsonl" --slots "$slots" "${probe[@]}" \
    --json "$OUT/replay.json" | tee "$OUT/replay.txt"
}

# ---------------------------------------------------------------- A/B
ab_cmd() { # name extra-B-flags [A-extra]
  local name="$1" bextra="$2" aextra="${3:-}"
  need_model
  local seed="$OUT/profile-seed.json"
  [[ -s "$seed" ]] || die "run '$SELF static' first: the A/B arms start from its seed profile"
  gate
  local dir="$OUT/ab-$name"
  rm -rf "$dir"; mkdir -p "$dir"
  local pa="$dir/profile-A.json" pb="$dir/profile-B.json"
  cp -f "$seed" "$pa"; cp -f "$seed" "$pb"
  local base arm_a arm_b
  base="$BIN $(base_flags 1) --expert-profile-save-secs 0 --port {port}"
  arm_a="$base --expert-profile $pa${aextra:+ $aextra}"
  arm_b="$base --expert-profile $pb $bextra"
  local marker="$dir/.start"; touch "$marker"
  local rc
  set +e
  python3 "$REPO_DIR/scripts/ab_bench.py" --arm-a "$arm_a" --arm-b "$arm_b" --noise-arm --rounds 3 --requests 6 \
    --max-tokens 128 --port "$PORT" --prompts-file "$PROMPTS_FILE" --metrics "$AB_METRICS" \
    --health-timeout "$HEALTH_TIMEOUT" --settle-timeout 60 --ram-tol-mib "$RAM_TOL_MIB" \
    --pre-start-cmd "$SELF preflight --lock-held --seed-profile $seed=$pa --seed-profile $seed=$pb" \
    --json-out "$dir/ab.json" 2>&1 | tee "$dir/ab_bench.txt"
  rc=${PIPESTATUS[0]}
  set -e
  mkdir -p "$dir/logs"
  find /tmp -maxdepth 1 -name 'ab_bench_*.log' -newer "$marker" -exec mv {} "$dir/logs/" \; 2>/dev/null || true
  [[ -s "$dir/ab.json" ]] && py ab-fragment "$dir/ab.json" "$name" "$dir/fragment.md" "$arm_a" "$arm_b"
  log "ab-$name: ab_bench exit $rc ($dir)"
  return "$rc"
}

report_cmd() {
  local f
  {
    echo "# offload headline fragments ($(date -u +%FT%TZ))"; echo
    for f in "$OUT"/static-b*/fragment.md "$OUT"/ab-*/fragment.md; do [[ -s "$f" ]] && { cat "$f"; echo; }; done
    [[ -s "$OUT/replay.txt" ]] && { echo "### replay"; echo '```'; cat "$OUT/replay.txt"; echo '```'; }
  } >"$OUT/report.md"
  cat "$OUT/report.md"
}

# ---------------------------------------------------------------- self-test
self_test() {
  local tmp
  tmp="$(mktemp -d)"
  bash -n "$SELF" || die "bash -n failed"
  # vmstat parser: first sample (since boot) is excluded
  local v
  v="$(printf '%s\n' "procs -----------memory---------- ---swap--" \
        " r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu" \
        " 1  0 100 200 300 400 9999 9999 0 0 0 0 0 0 100 0 0 0" \
        " 1  0 100 200 300 400 3 4 0 0 0 0 0 0 100 0 0 0" \
        " 1  0 100 200 300 400 0 10 0 0 0 0 0 0 100 0 0 0" | vmstat_swap_kib)"
  [[ "$v" == 17 ]] || die "vmstat_swap_kib self-test: got $v, want 17"
  is_ours $$ || die "is_ours(self) false"
  is_ours 1 && die "is_ours(1) true"
  sleep 30 & local child=$!
  is_ours "$child" || die "is_ours(child) false"
  kill "$child" 2>/dev/null; wait "$child" 2>/dev/null || true
  py selftest
  # flags are built from the pinned snapshot dir
  [[ "$(HEADLINE_KV=int8 base_flags 4)" == *"--offload-max-batch 4 --max-model-len 8192 --kv int8 --request-timeout-secs $REQ_TIMEOUT" ]] || die "base_flags int8"
  [[ "$(HEADLINE_KV=auto base_flags 4)" == *"--max-model-len 2048 --kv auto --request-timeout-secs $REQ_TIMEOUT" ]] || die "base_flags auto"
  [[ "$(HEADLINE_KV=int8 base_flags 1)" == "--model $MODEL_DIR --serving --expert-offload"* ]] || die "base_flags b1"
  log "offline checks OK"

  log "preflight (shown, not gating for the self-test plumbing run):"
  preflight || log "preflight did not pass (expected while other agents are active)"

  # plumbing run against a small dense model: no --expert-offload, no arena
  local m="${SELFTEST_MODEL:-}"
  if [[ -z "$m" ]]; then
    for c in "$CACHE_ROOT"/models--Qwen--Qwen2.5-0.5B-Instruct-GPTQ-Int4/snapshots/* "$CACHE_ROOT"/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*; do
      [[ -s "$c/config.json" ]] && { m="$c"; break; }
    done
  fi
  if [[ -z "$m" || ! -x "$BIN" ]]; then
    log "SELF-TEST OK (offline only: no small model or no binary for the plumbing run)"; rm -rf "$tmp"; return 0
  fi
  local saved_out="$OUT"
  OUT="$OUT/selftest"; mkdir -p "$OUT"
  hold_gpu_lock "${HEADLINE_LOCK_WAIT:-1800}"
  local rc=0
  measured_run selftest selftest "--model $m --serving --max-model-len 2048 --gpu-memory-utilization 0.3" || rc=$?
  exec 9>&-
  [[ -s "$OUT/selftest/summary.json" && -s "$OUT/selftest/fragment.md" ]] || die "plumbing run wrote no summary ($OUT/selftest)"
  cat "$OUT/selftest/fragment.md"
  OUT="$saved_out"; rm -rf "$tmp"
  [[ "$rc" -eq 0 ]] || die "plumbing run rc $rc"
  log "SELF-TEST OK (offline checks + plumbing run on $m)"
}

# ---------------------------------------------------------------- main
cmd="${1:-help}"; [[ $# -gt 0 ]] && shift
case "$cmd" in
  preflight) preflight "$@";;
  fetch) fetch "$@";;
  static) static_cmd "$@";;
  replay) replay_cmd "$@";;
  ab-adapt) ab_cmd adapt "--expert-adapt on";;
  ab-prefetch) ab_cmd prefetch "--expert-prefetch on";;
  ab-both)
    vs=""
    [[ "${1:-}" == --vs ]] && vs="$2"
    [[ -n "$vs" ]] || vs="$(py better "$OUT/ab-adapt/ab.json" "$OUT/ab-prefetch/ab.json")"
    case "$vs" in
      adapt) ab_cmd both-vs-adapt "--expert-adapt on --expert-prefetch on" "--expert-adapt on";;
      prefetch) ab_cmd both-vs-prefetch "--expert-adapt on --expert-prefetch on" "--expert-prefetch on";;
      *) die "ab-both: --vs adapt|prefetch (no single-feature A/B JSON found)";;
    esac;;
  report) report_cmd;;
  --self-test|self-test) self_test;;
  -h|--help|help) sed -n 2,52p "$SELF";;
  *) die "unknown subcommand: $cmd (see --help)";;
esac
