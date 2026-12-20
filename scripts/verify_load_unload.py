#!/usr/bin/env python3
"""Out-of-process load/unload verification for the CrabInfer serving server (17-05, OPS-02/OPS-03).

Starts a real server with `--serving --lazy --idle-unload N`, checks that the
lazy start created no CUDA context (PID absent from nvidia-smi compute-apps,
crabinfer_cuda_context_active 0), then runs N API cycles (POST /load, one chat,
POST /unload) and one idle cycle (one chat, wait for the idle unload). After
every unload it samples GPU memory.used, this PID's compute-apps VRAM, RssAnon,
MemAvailable, the pinned gauge and the CUDA context gauge, and evaluates the
release gate in force:

  Gate A (context_inactive): ctx 0, PID absent from compute-apps (<= 16 MiB
    counts as absent) and memory.used <= B0 + 64 MiB after every unload.
  Gate B (fallback, OPS-02 partial): per-process VRAM <= B_ctx + 64 MiB
    (B_ctx = cycle 1) and least-squares slope < 16 MiB/cycle over cycles 2..N.
  Both: pinned gauge == its post-start value, RssAnon <= R1 + 256 MiB with
    slope < 16 MiB/cycle over cycles 2..N (R1 = cycle 1), MemAvailable no more
    than AB_RAM_TOL_MIB below B0 (same knob as ab_bench / h100-validate.sh).

evaluate_gate() mirrors crabinfer_core::serving::lifecycle::evaluate_gate
(same rules and tolerances; --self-test runs the Rust unit-test cases).

The script itself writes the verdict block (between `<!-- verdict:begin -->`
and `<!-- verdict:end -->`) into --doc and the evidence JSON to
--evidence-out: commit, tree_clean (no changes under crabinfer-core,
crabinfer-server, crabinfer-cli), gate, every sample, verdict.

Exit: 0 PASS, 1 FAIL, 2 environment problem (GPU busy, gate mismatch, server
did not start).

Usage:
    flock /tmp/crabinfer-gpu.lock python3 -I scripts/verify_load_unload.py \\
        --bin target/release/crabinfer-server --model Qwen/Qwen2.5-0.5B-Instruct \\
        --cycles 10 --expect-gate A \\
        --doc docs/validation/load-unload-3060.md \\
        --evidence-out docs/validation/load-unload-3060.evidence.json

    python3 -I scripts/verify_load_unload.py --self-test

Stdlib only.
"""

import argparse
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

GATE_NAMES = {"A": "context_inactive", "B": "fallback"}
GATE_B_VRAM_TOL_MIB = 64
GATE_B_MAX_SLOPE_MIB = 16.0
GATE_A_GPU_TOL_MIB = 64
PID_ABSENT_MIB = 16
RSS_TOL_MIB = 256
RSS_MAX_SLOPE_MIB = 16.0
DEFAULT_RAM_TOL_MIB = float(os.environ.get("AB_RAM_TOL_MIB", "256"))
BEGIN, END = "<!-- verdict:begin -->", "<!-- verdict:end -->"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ─── Gate mirror (crabinfer_core::serving::lifecycle::evaluate_gate) ────────

def ls_slope(pts):
    """Least-squares slope of [(x, y)] (0 for fewer than two points)."""
    if len(pts) < 2:
        return 0.0
    n = float(len(pts))
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx


def evaluate_gate(gate, b0_pinned, samples):
    """samples: dicts with cycle, ctx_active (bool|None), proc_vram_mib (int|None), pinned_bytes.
    Returns {"ok", "partial", "reasons"} exactly like the Rust evaluate_gate."""
    reasons = []
    if not samples:
        reasons.append("no samples")
    for s in samples:
        if s["pinned_bytes"] != b0_pinned:
            reasons.append(f"cycle {s['cycle']}: pinned {s['pinned_bytes']} != baseline {b0_pinned}")
    if gate == "A":
        for s in samples:
            if s["ctx_active"] is not False:
                reasons.append(f"cycle {s['cycle']}: CUDA context active = {s['ctx_active']}")
            if s["proc_vram_mib"] is not None:
                reasons.append(f"cycle {s['cycle']}: process still listed by nvidia-smi ({s['proc_vram_mib']} MiB)")
    elif gate == "B":
        if samples:
            b_ctx = samples[0]["proc_vram_mib"] or 0
            rest = samples[1:]
            for s in rest:
                v = s["proc_vram_mib"] or 0
                if v > b_ctx + GATE_B_VRAM_TOL_MIB:
                    reasons.append(
                        f"cycle {s['cycle']}: per-process VRAM {v} MiB > B_ctx {b_ctx} + {GATE_B_VRAM_TOL_MIB} MiB")
            slope = ls_slope([(s["cycle"], s["proc_vram_mib"] or 0) for s in rest])
            if slope >= GATE_B_MAX_SLOPE_MIB:
                reasons.append(
                    f"per-process VRAM slope {slope:.1f} MiB/cycle >= {GATE_B_MAX_SLOPE_MIB} over cycles 2..N")
    else:
        raise ValueError(f"unknown gate {gate!r}")
    return {"ok": not reasons, "partial": gate == "B", "reasons": reasons}


# ─── Readers (injectable) ───────────────────────────────────────────────────

class SystemReaders:
    """Real readers: nvidia-smi and /proc."""

    def gpu_used_mib(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, check=True).stdout
            return sum(float(x) for x in out.split() if x.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def compute_apps(self):
        """{pid: used MiB} from nvidia-smi --query-compute-apps; None without nvidia-smi."""
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        apps = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                try:
                    apps[int(parts[0])] = int(float(parts[1]))
                except ValueError:
                    apps[int(parts[0])] = 0
        return apps

    def rss_anon_mib(self, pid):
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("RssAnon:"):
                        return int(line.split()[1]) / 1024.0
        except (OSError, ValueError):
            pass
        return None

    def mem_avail_mib(self):
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024.0
        except (OSError, ValueError):
            pass
        return None


# ─── HTTP ───────────────────────────────────────────────────────────────────

def http(method, url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = Request(url, data=data, method=method)
    if method == "POST":
        req.add_header("Content-Type", "application/json")
    try:
        with urlopen(req, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
            status = r.status
    except HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        status = e.code
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text


def parse_metrics(text):
    """{series: value} for every sample line (series includes labels)."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head, _, val = line.rpartition(" ")
        try:
            out[head] = float(val)
        except ValueError:
            pass
    return out


def metrics(base):
    status, text = http("GET", base + "/metrics", timeout=30)
    if status != 200:
        raise RuntimeError(f"/metrics {status}")
    return parse_metrics(text)


def gate_from_metrics(m):
    for letter, name in GATE_NAMES.items():
        if m.get(f'crabinfer_release_gate{{gate="{name}"}}') == 1.0:
            return letter
    return None


# ─── Server lifecycle ───────────────────────────────────────────────────────

def launch_server(cfg):
    cmd = shlex.split(cfg["bin"]) + [
        "--model", cfg["model"], "--serving", "--lazy", "--idle-unload", str(cfg["idle_unload"]),
        "--host", "127.0.0.1", "--port", str(cfg["port"]),
    ] + shlex.split(cfg.get("extra_args") or "")
    log = tempfile.NamedTemporaryFile(prefix="verify_load_unload_", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return proc, log.name, cmd


def stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def wait_health(proc, base, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            if http("GET", base + "/health", timeout=3)[0] == 200:
                return True
        except (URLError, OSError):
            pass
        time.sleep(0.3)
    return False


# ─── The run ────────────────────────────────────────────────────────────────

def git_facts():
    def run(*a):
        return subprocess.run(["git", "-C", REPO] + list(a), capture_output=True, text=True).stdout.strip()
    commit = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain", "--", "crabinfer-core", "crabinfer-server", "crabinfer-cli")
    return commit, dirty == ""


def sample_after_unload(cfg, rd, base, pid, gate, b0_gpu, cycle):
    """Settle, then one post-unload sample."""
    deadline = time.time() + cfg["settle_timeout"]
    prev = None
    while True:
        apps = rd.compute_apps() or {}
        raw = apps.get(pid)
        gpu = rd.gpu_used_mib()
        if gate == "A":
            settled = (raw is None or raw <= PID_ABSENT_MIB) and (gpu is None or b0_gpu is None or gpu <= b0_gpu + GATE_A_GPU_TOL_MIB)
        else:
            settled = prev is not None and prev == (raw, gpu)
        if settled or time.time() >= deadline:
            break
        prev = (raw, gpu)
        time.sleep(0.5)
    m = metrics(base)
    ctx = m.get("crabinfer_cuda_context_active")
    return {
        "cycle": cycle,
        "gpu_used_mib": gpu,
        "proc_vram_raw_mib": raw,
        # <= 16 MiB counts as absent (the plan's Gate A allowance).
        "proc_vram_mib": None if raw is None or raw <= PID_ABSENT_MIB else raw,
        "ctx_active": None if ctx is None else ctx != 0.0,
        "pinned_bytes": int(m.get("crabinfer_pinned_host_bytes", -1)),
        "rss_anon_mib": rd.rss_anon_mib(pid),
        "mem_avail_mib": rd.mem_avail_mib(),
        "engines_live": m.get("crabinfer_engines_live"),
        "model_loaded": m.get("crabinfer_model_loaded"),
    }


def chat(base, cycle, max_tokens):
    status, v = http("POST", base + "/v1/chat/completions", {
        "model": "local", "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": f"Cycle {cycle}: name a prime number."}],
    })
    toks = v.get("usage", {}).get("completion_tokens", 0) if isinstance(v, dict) else 0
    return status, toks, v


def run(cfg, rd=None, launch=launch_server, out=print):
    """Returns (exit_code, evidence)."""
    rd = rd or SystemReaders()
    gate = cfg["expect_gate"]
    base = f"http://127.0.0.1:{cfg['port']}"
    errors = []
    env_problem = None

    # Baseline: the GPU must be free of compute processes.
    deadline = time.time() + cfg["busy_wait"]
    apps = rd.compute_apps()
    while apps and time.time() < deadline:
        time.sleep(2)
        apps = rd.compute_apps()
    if apps:
        return 2, {"env_error": f"GPU busy before B0: compute-apps {apps}"}
    b0 = {"gpu_used_mib": rd.gpu_used_mib(), "mem_avail_mib": rd.mem_avail_mib(),
          "compute_apps": apps, "at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    out(f"B0: memory.used {b0['gpu_used_mib']} MiB, MemAvailable {b0['mem_avail_mib']} MiB")

    proc, log, cmd = launch(cfg)
    samples, idle_cycle, start = [], None, {}
    try:
        if not wait_health(proc, base, cfg["health_timeout"]):
            return 2, {"env_error": f"server did not become healthy (log: {log})", "cmd": cmd}
        m = metrics(base)
        seen_gate = gate_from_metrics(m)
        if seen_gate != gate:
            return 2, {"env_error": f"release gate mismatch: server {seen_gate}, expected {gate}", "cmd": cmd}
        pid = proc.pid
        apps = rd.compute_apps() or {}
        start = {
            "pid": pid,
            "ctx_active": m.get("crabinfer_cuda_context_active"),
            "listed_in_compute_apps": pid in apps,
            "proc_vram_mib": apps.get(pid),
            "model_loads_total": m.get("crabinfer_model_loads_total"),
            "pinned_bytes": int(m.get("crabinfer_pinned_host_bytes", -1)),
            "rss_anon_mib": rd.rss_anon_mib(pid),
        }
        out(f"lazy start: {start}")
        if start["ctx_active"] != 0.0:
            errors.append(f"lazy start: crabinfer_cuda_context_active = {start['ctx_active']}")
        if pid in apps and apps[pid] > PID_ABSENT_MIB:
            errors.append(f"lazy start: PID listed in compute-apps ({apps[pid]} MiB)")
        if start["model_loads_total"] not in (0.0, None):
            errors.append(f"lazy start: model_loads_total = {start['model_loads_total']}")
        b0_pinned = start["pinned_bytes"]

        for cycle in range(1, cfg["cycles"] + 1):
            st, lv = http("POST", base + "/load", {})
            if st != 200:
                errors.append(f"cycle {cycle}: /load {st} {lv}")
                break
            loaded_apps = rd.compute_apps() or {}
            st, toks, cv = chat(base, cycle, cfg["max_tokens"])
            if st != 200 or toks <= 0:
                errors.append(f"cycle {cycle}: chat {st} tokens={toks} {str(cv)[:200]}")
            rss_loaded = rd.rss_anon_mib(pid)
            st, uv = http("POST", base + "/unload", {})
            if st != 200:
                errors.append(f"cycle {cycle}: /unload {st} {uv}")
                break
            s = sample_after_unload(cfg, rd, base, pid, gate, b0["gpu_used_mib"], cycle)
            s.update({
                "load_seconds": lv.get("load_seconds") if isinstance(lv, dict) else None,
                "teardown_seconds": uv.get("teardown_seconds"),
                "gate_ok": uv.get("gate_ok"),
                "unload_cuda_context_active": uv.get("cuda_context_active"),
                "proc_vram_loaded_mib": loaded_apps.get(pid),
                "rss_anon_loaded_mib": rss_loaded,
                "completion_tokens": toks,
            })
            if s["gate_ok"] is not True:
                errors.append(f"cycle {cycle}: /unload gate_ok = {s['gate_ok']}")
            if s["engines_live"] not in (0.0, None):
                errors.append(f"cycle {cycle}: engines_live = {s['engines_live']}")
            out(f"cycle {cycle}: {json.dumps(s)}")
            samples.append(s)

        # Idle cycle: one chat (auto-load), then wait for the idle unload.
        m0 = metrics(base)
        idle0 = m0.get('crabinfer_model_unloads_total{reason="idle"}', 0.0)
        st, toks, cv = chat(base, "idle", cfg["max_tokens"])
        t_done = time.time()
        if st != 200 or toks <= 0:
            errors.append(f"idle cycle: chat {st} tokens={toks} {str(cv)[:200]}")
        loaded_apps = rd.compute_apps() or {}
        idle_seen = None
        limit = t_done + cfg["idle_unload"] + 3
        while time.time() < limit:
            m = metrics(base)
            if m.get('crabinfer_model_unloads_total{reason="idle"}', 0.0) > idle0 and m.get("crabinfer_model_loaded") == 0.0:
                idle_seen = time.time() - t_done
                break
            time.sleep(0.2)
        if idle_seen is None:
            errors.append(f"idle cycle: no idle unload within idle {cfg['idle_unload']} s + 3 s")
        s = sample_after_unload(cfg, rd, base, pid, gate, b0["gpu_used_mib"], cfg["cycles"] + 1)
        s.update({"idle_unload_after_s": idle_seen, "proc_vram_loaded_mib": loaded_apps.get(pid),
                  "completion_tokens": toks})
        idle_cycle = s
        out(f"idle cycle: {json.dumps(s)}")
    finally:
        stop(proc)

    # Host RAM after the server exited (ab_bench rule): back within ram_tol of B0.
    post_exit = rd.mem_avail_mib()
    t_end = time.time() + cfg["settle_timeout"]
    while post_exit is not None and b0["mem_avail_mib"] is not None and \
            b0["mem_avail_mib"] - post_exit > cfg["ram_tol_mib"] and time.time() < t_end:
        time.sleep(0.5)
        post_exit = rd.mem_avail_mib()
    b0["post_exit_mem_avail_mib"] = post_exit
    ev = evaluate(cfg, gate, b0, b0_pinned, samples, idle_cycle, errors)
    ev.update({"start": start, "cmd": cmd, "server_log": log})
    return (0 if ev["verdict"] == "PASS" else 1), ev


def evaluate(cfg, gate, b0, b0_pinned, samples, idle_cycle, errors):
    reasons = list(errors)
    if len(samples) < cfg["cycles"]:
        reasons.append(f"only {len(samples)} of {cfg['cycles']} cycles ran")
    all_s = samples + ([idle_cycle] if idle_cycle else [])
    g = evaluate_gate(gate, b0_pinned, all_s)
    reasons += g["reasons"]
    if gate == "A" and b0["gpu_used_mib"] is not None:
        for s in all_s:
            if s["gpu_used_mib"] is not None and s["gpu_used_mib"] > b0["gpu_used_mib"] + GATE_A_GPU_TOL_MIB:
                reasons.append(f"cycle {s['cycle']}: memory.used {s['gpu_used_mib']:.0f} MiB > B0 "
                               f"{b0['gpu_used_mib']:.0f} + {GATE_A_GPU_TOL_MIB} MiB")
    r1 = samples[0]["rss_anon_mib"] if samples else None
    b_ctx = (samples[0]["proc_vram_raw_mib"] or 0) if samples else None
    if r1 is not None:
        for s in all_s:
            if s["rss_anon_mib"] is not None and s["rss_anon_mib"] > r1 + RSS_TOL_MIB:
                reasons.append(f"cycle {s['cycle']}: RssAnon {s['rss_anon_mib']:.0f} MiB > R1 {r1:.0f} + {RSS_TOL_MIB} MiB")
        slope = ls_slope([(s["cycle"], s["rss_anon_mib"]) for s in samples[1:] if s["rss_anon_mib"] is not None])
        if slope >= RSS_MAX_SLOPE_MIB:
            reasons.append(f"RssAnon slope {slope:.1f} MiB/cycle >= {RSS_MAX_SLOPE_MIB} over cycles 2..N")
    else:
        slope = None
    # MemAvailable: while the server runs, its own resident baseline is part of
    # the reading, so cycles are compared with cycle 1 (drift); after it exits,
    # the reading must return within ram_tol of B0 (as in ab_bench).
    ma1 = samples[0]["mem_avail_mib"] if samples else None
    if ma1 is not None:
        for s in all_s:
            if s["mem_avail_mib"] is not None and ma1 - s["mem_avail_mib"] > cfg["ram_tol_mib"]:
                reasons.append(f"cycle {s['cycle']}: MemAvailable {s['mem_avail_mib']:.0f} MiB is more than "
                               f"{cfg['ram_tol_mib']:.0f} MiB below cycle 1 ({ma1:.0f})")
    pe = b0.get("post_exit_mem_avail_mib")
    if pe is not None and b0["mem_avail_mib"] is not None and b0["mem_avail_mib"] - pe > cfg["ram_tol_mib"]:
        reasons.append(f"after exit: MemAvailable {pe:.0f} MiB is more than {cfg['ram_tol_mib']:.0f} MiB below B0 "
                       f"{b0['mem_avail_mib']:.0f}")
    commit, clean = git_facts()
    verdict = "PASS" if not reasons else "FAIL"
    return {
        "commit": commit, "tree_clean": clean, "gate": gate, "gate_name": GATE_NAMES[gate],
        "model": cfg["model"], "cycles": cfg["cycles"], "idle_unload_s": cfg["idle_unload"],
        "b0": b0, "b0_pinned": b0_pinned, "b_ctx": b_ctx, "r1": r1, "rss_slope_mib_per_cycle": slope,
        "ram_tol_mib": cfg["ram_tol_mib"], "samples": samples, "idle_cycle": idle_cycle,
        "gate_eval": g, "verdict": verdict, "partial": gate == "B", "reasons": reasons,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


# ─── Outputs ────────────────────────────────────────────────────────────────

def verdict_line(ev):
    if ev.get("verdict") == "PASS":
        return "VERDICT: PASS (gate A)" if ev["gate"] == "A" else "VERDICT: PASS (gate B, OPS-02 partial)"
    reason = "; ".join(ev.get("reasons") or [ev.get("env_error", "unknown")])[:300]
    return f"VERDICT: FAIL ({reason})"


def fmt(v, nd=0):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def verdict_block(ev):
    b0 = ev.get("b0", {})
    lines = [BEGIN, "",
             f"Written by `scripts/verify_load_unload.py` at {ev.get('finished_at', '-')}.", "",
             f"- commit: `{ev.get('commit')}` (tree_clean: {fmt(ev.get('tree_clean'))})",
             f"- model: `{ev.get('model')}`; gate: {ev.get('gate')} (`{ev.get('gate_name')}`)",
             f"- B0: memory.used {fmt(b0.get('gpu_used_mib'))} MiB, MemAvailable {fmt(b0.get('mem_avail_mib'))} MiB; "
             f"pinned after start {fmt(ev.get('b0_pinned'))} B; R1 (RssAnon, cycle 1) {fmt(ev.get('r1'))} MiB; "
             f"RssAnon slope (cycles 2..N) {fmt(ev.get('rss_slope_mib_per_cycle'), 2)} MiB/cycle; MemAvailable tol {fmt(ev.get('ram_tol_mib'))} MiB "
             f"(cycles vs cycle 1; after exit vs B0: {fmt(b0.get('post_exit_mem_avail_mib'))} MiB)",
             f"- lazy start: {json.dumps(ev.get('start', {}))}", "",
             "| cycle | load s | teardown s | PID VRAM loaded MiB | PID VRAM after MiB | memory.used MiB | ctx | pinned B | RssAnon MiB | MemAvailable MiB | gate_ok |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = list(ev.get("samples") or [])
    if ev.get("idle_cycle"):
        rows.append(dict(ev["idle_cycle"], cycle=f"idle ({fmt(ev['idle_cycle'].get('idle_unload_after_s'), 1)} s)"))
    for s in rows:
        lines.append("| " + " | ".join([
            str(s["cycle"]), fmt(s.get("load_seconds"), 2), fmt(s.get("teardown_seconds"), 3),
            fmt(s.get("proc_vram_loaded_mib")), fmt(s.get("proc_vram_raw_mib")) if s.get("proc_vram_raw_mib") is not None else "absent",
            fmt(s.get("gpu_used_mib")), fmt(s.get("ctx_active")), fmt(s.get("pinned_bytes")),
            fmt(s.get("rss_anon_mib")), fmt(s.get("mem_avail_mib")), fmt(s.get("gate_ok")),
        ]) + " |")
    if ev.get("reasons"):
        lines += ["", "Reasons:"] + [f"- {r}" for r in ev["reasons"]]
    lines += ["", verdict_line(ev), "", END]
    return "\n".join(lines)


def write_doc(path, ev):
    block = verdict_block(ev)
    try:
        with open(path) as f:
            text = f.read()
    except FileNotFoundError:
        text = "# Load/unload validation\n\n"
    if BEGIN in text and END in text:
        pre, rest = text.split(BEGIN, 1)
        _, post = rest.split(END, 1)
        text = pre + block + post
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    with open(path, "w") as f:
        f.write(text)


def write_evidence(path, ev):
    with open(path, "w") as f:
        json.dump(ev, f, indent=2, sort_keys=True)
        f.write("\n")


# ─── Self-test ──────────────────────────────────────────────────────────────

class Stub:
    """In-process fake server + fake readers driven by one scenario."""

    def __init__(self, gate_name, leak_mib=0, ctx_after=False, resid_mib=None, resid_step=0, idle_s=1, ram_drop=0):
        self.gate_name, self.leak, self.ctx_after, self.ram_drop = gate_name, leak_mib, ctx_after, ram_drop
        self.resid, self.resid_step, self.idle_s = resid_mib, resid_step, idle_s
        self.loaded, self.unloads, self.idle_unloads, self.loads = False, 0, 0, 0
        self.lock = threading.Lock()
        self.timer = None
        self.proc = None

    # readers
    def gpu_used_mib(self):
        with self.lock:
            return 100.0 + (500.0 if self.loaded else 0.0) + self.leak * self.unloads

    def compute_apps(self):
        with self.lock:
            if self.proc is None:
                return {}
            pid = self.proc.pid
            if self.loaded:
                return {pid: 500}
            if self.resid is not None and self.unloads > 0:
                return {pid: self.resid + self.resid_step * self.unloads}
            if self.leak and self.unloads > 0:
                return {pid: self.leak * self.unloads}
            return {}

    def rss_anon_mib(self, pid):
        return 300.0 + (200.0 if self.loaded else 0.0)

    def mem_avail_mib(self):
        # 400 MiB below B0 while the "server" runs (its own baseline), back after exit.
        running = self.proc is not None and self.proc.poll() is None
        return 8000.0 - (400.0 if running else 0.0) - self.ram_drop * self.unloads

    def ctx(self):
        return 1 if self.loaded or (self.unloads > 0 and self.ctx_after) else 0

    def do_unload(self, reason):
        with self.lock:
            if not self.loaded:
                return
            self.loaded = False
            self.unloads += 1
            if reason == "idle":
                self.idle_unloads += 1

    def handler(self):
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj, ctype="application/json"):
                b = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {"status": "ok", "loaded": stub.loaded})
                elif self.path == "/metrics":
                    other = "fallback" if stub.gate_name == "context_inactive" else "context_inactive"
                    t = (f'crabinfer_release_gate{{gate="{stub.gate_name}"}} 1\n'
                         f'crabinfer_release_gate{{gate="{other}"}} 0\n'
                         f"crabinfer_cuda_context_active {stub.ctx()}\n"
                         f"crabinfer_model_loaded {1 if stub.loaded else 0}\n"
                         f"crabinfer_model_loads_total {stub.loads}\n"
                         f'crabinfer_model_unloads_total{{reason="idle"}} {stub.idle_unloads}\n'
                         f"crabinfer_engines_live {1 if stub.loaded else 0}\n"
                         "crabinfer_pinned_host_bytes 0\n")
                    self._send(200, t, "text/plain")
                else:
                    self._send(404, {})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path in ("/load", "/unload") and stub.timer:
                    stub.timer.cancel()
                if self.path == "/load":
                    with stub.lock:
                        stub.loaded, stub.loads = True, stub.loads + 1
                    self._send(200, {"status": "loaded", "load_seconds": 0.01})
                elif self.path == "/unload":
                    stub.do_unload("api")
                    self._send(200, {"status": "unloaded", "teardown_seconds": 0.01,
                                     "gate_ok": stub.gate_name == "fallback" or not stub.ctx_after,
                                     "cuda_context_active": stub.ctx_after})
                elif self.path == "/v1/chat/completions":
                    with stub.lock:
                        if not stub.loaded:
                            stub.loaded, stub.loads = True, stub.loads + 1
                    if stub.timer:
                        stub.timer.cancel()
                    stub.timer = threading.Timer(stub.idle_s, stub.do_unload, args=("idle",))
                    stub.timer.start()
                    self._send(200, {"usage": {"completion_tokens": 4}})
                else:
                    self._send(404, {})
        return H

    def launch(self, cfg):
        srv = ThreadingHTTPServer(("127.0.0.1", cfg["port"]), self.handler())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.srv = srv
        self.proc = subprocess.Popen([sys.executable, "-I", "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_DFL); time.sleep(120)"],
                                     start_new_session=True)
        return self.proc, "(stub)", ["stub"]

    def close(self):
        if self.timer:
            self.timer.cancel()
        self.srv.shutdown()
        self.srv.server_close()


def self_test():
    # 1. Gate mirror: the Rust lifecycle::tests cases.
    def s(c, ctx, v, p):
        return {"cycle": c, "ctx_active": ctx, "proc_vram_mib": v, "pinned_bytes": p}
    g = evaluate_gate("A", 0, [s(1, False, None, 0), s(2, False, None, 0)])
    assert g["ok"] and not g["partial"], g
    g = evaluate_gate("A", 0, [s(1, False, None, 0), s(2, True, 300, 0)])
    assert not g["ok"] and any("context active" in r for r in g["reasons"]), g
    assert not evaluate_gate("A", 0, [s(1, None, None, 0)])["ok"]
    g = evaluate_gate("B", 0, [s(1, True, 310, 0), s(2, True, 320, 0), s(3, True, 318, 0), s(4, True, 322, 0)])
    assert g["ok"] and g["partial"], g
    g = evaluate_gate("B", 0, [s(1, True, 300, 0), s(2, True, 300, 0), s(3, True, 365, 0)])
    assert not g["ok"] and any("> B_ctx" in r for r in g["reasons"]), g
    assert evaluate_gate("B", 0, [s(1, True, 300, 0), s(2, True, 364, 0), s(3, True, 364, 0)])["ok"]
    g = evaluate_gate("B", 0, [s(1, True, 300, 0), s(2, True, 300, 0), s(3, True, 320, 0), s(4, True, 340, 0)])
    assert not g["ok"] and any("slope" in r for r in g["reasons"]), g
    a = evaluate_gate("A", 0, [s(1, False, None, 4096)])
    b = evaluate_gate("B", 0, [s(1, True, 300, 0), s(2, True, 300, 4096)])
    assert not a["ok"] and not b["ok"]
    assert all("pinned" in r for r in a["reasons"] + b["reasons"]), (a, b)
    assert not evaluate_gate("B", 0, [])["ok"]

    # 2. End to end against the in-process stub.
    tmp = tempfile.mkdtemp(prefix="vlu_selftest_")
    port = 19300 + (os.getpid() % 400)

    def case(name, stub, expect_gate, cycles=4):
        nonlocal port
        port += 1
        cfg = {"bin": "stub", "model": "stub/model", "port": port, "cycles": cycles, "idle_unload": 1,
               "expect_gate": expect_gate, "extra_args": "", "max_tokens": 4, "health_timeout": 10,
               "settle_timeout": 0.6, "busy_wait": 0, "ram_tol_mib": 256}
        try:
            code, ev = run(cfg, rd=stub, launch=stub.launch, out=lambda *_: None)
        finally:
            stop(stub.proc)
            stub.close()
        doc = os.path.join(tmp, f"{name}.md")
        with open(doc, "w") as f:
            f.write(f"# {name}\n\nhand-written intro\n\n{BEGIN}\nold\n{END}\n\ntrailer\n")
        if "env_error" not in ev:
            write_doc(doc, ev)
            write_evidence(os.path.join(tmp, f"{name}.json"), ev)
        return code, ev, doc

    code, ev, doc = case("a_clean", Stub("context_inactive"), "A")
    assert code == 0 and ev["verdict"] == "PASS" and not ev["partial"], ev.get("reasons")
    assert len(ev["samples"]) == 4 and ev["idle_cycle"]["idle_unload_after_s"] is not None, ev
    text = open(doc).read()
    assert text.count("VERDICT: PASS (gate A)") == 1 and "hand-written intro" in text and "trailer" in text, text
    assert "\nold\n" not in text, text
    e = json.load(open(os.path.join(tmp, "a_clean.json")))
    for k in ("commit", "tree_clean", "gate", "model", "b0", "b_ctx", "r1", "samples", "idle_cycle", "verdict", "partial"):
        assert k in e, k
    assert e["gate"] == "A" and e["verdict"] == "PASS"

    code, ev, doc = case("a_leak", Stub("context_inactive", leak_mib=100, ctx_after=True), "A")
    assert code == 1 and ev["verdict"] == "FAIL", ev
    assert any("memory.used" in r for r in ev["reasons"]) and any("context active" in r for r in ev["reasons"]), ev["reasons"]
    assert "VERDICT: FAIL (" in open(doc).read()

    code, ev, doc = case("b_ok", Stub("fallback", ctx_after=True, resid_mib=300, resid_step=1), "B")
    assert code == 0 and ev["verdict"] == "PASS" and ev["partial"], ev.get("reasons")
    assert "VERDICT: PASS (gate B, OPS-02 partial)" in open(doc).read()
    assert ev["b_ctx"] == 301, ev["b_ctx"]

    code, ev, _ = case("b_slope", Stub("fallback", ctx_after=True, resid_mib=300, resid_step=20), "B", cycles=6)
    assert code == 1 and any("slope" in r for r in ev["reasons"]), ev.get("reasons")

    code, ev, _ = case("ram_drift", Stub("context_inactive", ram_drop=150), "A")
    assert code == 1 and any("below cycle 1" in r for r in ev["reasons"]), ev.get("reasons")
    assert any("after exit" in r for r in ev["reasons"]), ev.get("reasons")

    code, ev, _ = case("mismatch", Stub("context_inactive"), "B")
    assert code == 2 and "mismatch" in ev["env_error"], ev

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("verify_load_unload self-test: OK (gate mirror, A clean, A leak, B partial, B slope, RAM drift, gate mismatch)")
    return 0


# ─── CLI ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bin", help="server binary (crabinfer-server)")
    ap.add_argument("--model")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--idle-unload", type=int, default=3)
    ap.add_argument("--expect-gate", choices=["A", "B"])
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--doc")
    ap.add_argument("--evidence-out")
    ap.add_argument("--health-timeout", type=float, default=600)
    ap.add_argument("--settle-timeout", type=float, default=15)
    ap.add_argument("--busy-wait", type=float, default=120,
                    help="seconds to wait for nvidia-smi compute-apps to be empty before B0")
    ap.add_argument("--ram-tol-mib", type=float, default=DEFAULT_RAM_TOL_MIB,
                    help="MemAvailable tolerance below B0 (default $AB_RAM_TOL_MIB or 256)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not (args.bin and args.model and args.expect_gate):
        ap.error("--bin, --model and --expect-gate are required")
    cfg = {"bin": args.bin, "model": args.model, "port": args.port, "cycles": args.cycles,
           "idle_unload": args.idle_unload, "expect_gate": args.expect_gate, "extra_args": args.extra_args,
           "max_tokens": args.max_tokens, "health_timeout": args.health_timeout,
           "settle_timeout": args.settle_timeout, "busy_wait": args.busy_wait, "ram_tol_mib": args.ram_tol_mib}
    code, ev = run(cfg)
    if code == 2:
        print(f"ENVIRONMENT: {ev.get('env_error')}", file=sys.stderr)
        return 2
    if args.doc:
        write_doc(args.doc, ev)
    if args.evidence_out:
        write_evidence(args.evidence_out, ev)
    print(verdict_line(ev))
    for r in ev["reasons"]:
        print(f"  - {r}")
    return code


if __name__ == "__main__":
    sys.exit(main())
