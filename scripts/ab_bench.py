#!/usr/bin/env python3
"""Interleaved A/B benchmark for CrabInfer servers with leak detection.

Runs two (optionally three, with --noise-arm = A-vs-A') server command lines in
alternating order (A,B,B,A,...), measures median tok/s per arm, and fails
(exit 1) if GPU memory (nvidia-smi) or host MemAvailable does not return to
baseline after a server exits, or if crabinfer_pinned_host_bytes is missing or
negative.

Usage:
    python3 scripts/ab_bench.py \
        --arm-a "target/release/crabinfer-server --model M --serving --port {port}" \
        --arm-b "target/release/crabinfer-server --model M --serving --port {port} --enforce-eager" \
        --noise-arm --rounds 2 --requests 5 --max-tokens 64

    python3 scripts/ab_bench.py --self-test

Stdlib only (no pip deps).
"""

import argparse
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError
from urllib.request import Request, urlopen

PINNED_METRIC = "crabinfer_pinned_host_bytes"


# ─── Ordering ────────────────────────────────────────────────────────────────

def arm_order(arms, rounds):
    """ABBA ordering: even rounds go forward, odd rounds reversed."""
    order = []
    for r in range(rounds):
        names = list(arms) if r % 2 == 0 else list(reversed(arms))
        order.extend((r, n) for n in names)
    return order


# ─── Memory readers ─────────────────────────────────────────────────────────

def read_vram_mib():
    """Sum of GPU memory.used in MiB across GPUs, or None without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
        return sum(float(x) for x in out.split() if x.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def read_ram_avail_mib():
    """MemAvailable in MiB from /proc/meminfo, or None."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return None


# ─── HTTP helpers ───────────────────────────────────────────────────────────

def http_get(url, timeout=5):
    with urlopen(Request(url), timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def chat_request(port, prompt, max_tokens, timeout=300):
    """One chat completion; returns (completion_tokens, wall_seconds)."""
    body = json.dumps({
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    dt = time.perf_counter() - t0
    return int(data["usage"]["completion_tokens"]), dt


def parse_pinned(metrics_text):
    for line in metrics_text.splitlines():
        if line.startswith(PINNED_METRIC) and not line.startswith("#"):
            return float(line.split()[-1])
    return None


# ─── Server lifecycle ───────────────────────────────────────────────────────

def start_server(cmd, port):
    log = tempfile.NamedTemporaryFile(prefix="ab_bench_", suffix=".log", delete=False)
    proc = subprocess.Popen(
        shlex.split(cmd.replace("{port}", str(port))),
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    return proc, log.name


def wait_healthy(proc, port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            status, _ = http_get(f"http://127.0.0.1:{port}/health", timeout=2)
            if status == 200:
                return True
        except (URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def stop_server(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def settle(reader, baseline, tol, timeout):
    """Poll until reader() is within tol of baseline. Returns (ok, last_value)."""
    if baseline is None:
        return True, None
    deadline = time.time() + timeout
    val = reader()
    while True:
        if val is None:
            return True, None
        # Only growth beyond baseline is a leak for VRAM; for RAM, a drop in
        # MemAvailable is the leak. Caller passes sign via wrapper readers.
        if val - baseline <= tol:
            return True, val
        if time.time() >= deadline:
            return False, val
        time.sleep(0.5)
        val = reader()


# ─── Reporting ──────────────────────────────────────────────────────────────

def summarize_arm(rounds):
    """rounds: list of lists of tok/s per request. Returns dict."""
    all_rates = [x for r in rounds for x in r]
    round_medians = [statistics.median(r) for r in rounds if r]
    return {
        "median": statistics.median(all_rates) if all_rates else 0.0,
        "min": min(all_rates) if all_rates else 0.0,
        "max": max(all_rates) if all_rates else 0.0,
        "round_medians": round_medians,
        "round_spread": (max(round_medians) - min(round_medians)) if round_medians else 0.0,
    }


def noise_verdict(a, b, a2):
    """Return (delta_pct, noise_pct_or_None, verdict string)."""
    if not a["median"]:
        return 0.0, None, "no data"
    delta = (b["median"] - a["median"]) / a["median"] * 100.0
    if a2 is None:
        return delta, None, "noise arm unavailable (use --noise-arm)"
    noise = max(
        abs(a2["median"] - a["median"]),
        a["round_spread"], a2["round_spread"],
    ) / a["median"] * 100.0
    if abs(delta) <= noise:
        return delta, noise, "within noise"
    return delta, noise, "B faster" if delta > 0 else "B slower"


def format_report(summaries, pinned, delta, noise, verdict):
    lines = ["", "=== A/B report ==="]
    for name, s in summaries.items():
        lines.append(
            f"arm {name}: median {s['median']:.1f} tok/s  "
            f"(req min {s['min']:.1f} max {s['max']:.1f}; "
            f"round medians {', '.join(f'{x:.1f}' for x in s['round_medians'])})  "
            f"pinned_bytes_seen={pinned.get(name, [])}"
        )
    noise_s = f"{noise:.1f}%" if noise is not None else "n/a"
    lines.append(f"A vs B: delta {delta:+.1f}%  (A-vs-A' noise {noise_s})  -> {verdict}")
    return "\n".join(lines)


# ─── Core run ───────────────────────────────────────────────────────────────

def run(cfg, vram_reader=read_vram_mib, ram_reader=read_ram_avail_mib, out=print):
    arms = {"A": cfg["arm_a"], "B": cfg["arm_b"]}
    if cfg.get("noise_arm"):
        arms["A'"] = cfg["arm_a"]
    order = arm_order(list(arms), cfg["rounds"])
    out("order: " + ",".join(f"{n}{r}" for r, n in order))

    vram_base = vram_reader()
    ram_base = ram_reader()
    rates = {n: [[] for _ in range(cfg["rounds"])] for n in arms}
    pinned = {n: [] for n in arms}
    errors = []

    for r, name in order:
        tag = f"arm {name} round {r}"
        proc, logpath = start_server(arms[name], cfg["port"])
        try:
            if not wait_healthy(proc, cfg["port"], cfg["health_timeout"]):
                errors.append(f"{tag}: server not healthy (log {logpath})")
                continue
            try:
                chat_request(cfg["port"], cfg["prompt"], cfg["max_tokens"])  # warmup
                for _ in range(cfg["requests"]):
                    toks, dt = chat_request(cfg["port"], cfg["prompt"], cfg["max_tokens"])
                    rates[name][r].append(toks / dt if dt > 0 else 0.0)
                _, mtext = http_get(f"http://127.0.0.1:{cfg['port']}/metrics")
            except (URLError, OSError, KeyError, ValueError) as e:
                errors.append(f"{tag}: request failed: {e} (log {logpath})")
                continue
            p = parse_pinned(mtext)
            if p is None:
                errors.append(f"{tag}: {PINNED_METRIC} missing from /metrics")
            elif p < 0:
                errors.append(f"{tag}: {PINNED_METRIC} negative ({p})")
            else:
                pinned[name].append(int(p))
        finally:
            stop_server(proc)
        # baseline checks after exit
        ok, val = settle(vram_reader, vram_base, cfg["vram_tol_mib"], cfg["settle_timeout"])
        if not ok:
            errors.append(
                f"LEAK {tag}: GPU memory.used {val:.0f} MiB vs baseline {vram_base:.0f} MiB "
                f"(tol {cfg['vram_tol_mib']})"
            )
        # MemAvailable: leak = drop below baseline
        ok, val = settle(
            lambda: (None if ram_reader() is None else ram_base - ram_reader()),
            0.0 if ram_base is not None else None,
            cfg["ram_tol_mib"], cfg["settle_timeout"],
        )
        if not ok:
            errors.append(
                f"LEAK {tag}: host MemAvailable dropped {val:.0f} MiB below baseline "
                f"(tol {cfg['ram_tol_mib']})"
            )

    summaries = {n: summarize_arm(rates[n]) for n in arms}
    delta, noise, verdict = noise_verdict(summaries["A"], summaries["B"], summaries.get("A'"))
    report = format_report(summaries, pinned, delta, noise, verdict)
    out(report)
    if vram_base is None:
        out("note: nvidia-smi unavailable; VRAM baseline not checked")
    for e in errors:
        out("ERROR: " + e)
    if cfg.get("json_out"):
        with open(cfg["json_out"], "w") as f:
            json.dump({
                "rates": rates, "pinned": pinned, "errors": errors,
                "summaries": summaries, "delta_pct": delta,
                "noise_pct": noise, "verdict": verdict,
            }, f, indent=2)
    return (1 if errors else 0), errors, report


# ─── Stub server + self-test ────────────────────────────────────────────────

def stub_server(port, delay):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, '{"status":"ok"}')
            elif self.path == "/metrics":
                self._send(200, f"# TYPE {PINNED_METRIC} gauge\n{PINNED_METRIC} 0\n", "text/plain")
            else:
                self._send(404, "{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            self.rfile.read(n)
            time.sleep(delay)
            self._send(200, json.dumps({"usage": {"completion_tokens": 10}}))

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def self_test():
    # 1. ordering
    assert [n for _, n in arm_order(["A", "B"], 2)] == ["A", "B", "B", "A"], "ABBA"
    assert [n for _, n in arm_order(["A", "B", "A'"], 2)] == ["A", "B", "A'", "A'", "B", "A"]

    # 2. noise verdict (deterministic numbers)
    a = summarize_arm([[100.0, 101.0], [99.0, 100.0]])
    b_close = summarize_arm([[100.2, 100.4], [100.1, 100.3]])
    a2 = summarize_arm([[98.0, 99.0], [102.0, 101.0]])
    _, noise, verdict = noise_verdict(a, b_close, a2)
    assert verdict == "within noise", (verdict, noise)
    b_fast = summarize_arm([[150.0], [150.0]])
    _, _, verdict = noise_verdict(a, b_fast, a2)
    assert verdict == "B faster", verdict

    # 3. end-to-end with stub servers
    me = os.path.abspath(__file__)
    stub = f"{sys.executable} {me} --stub-server --port {{port}} --stub-delay"
    port = 18900 + (os.getpid() % 500)
    cfg = {
        "arm_a": f"{stub} 0.01", "arm_b": f"{stub} 0.02", "noise_arm": True,
        "rounds": 2, "port": port, "requests": 3, "max_tokens": 10,
        "prompt": "hi", "vram_tol_mib": 64, "ram_tol_mib": 256,
        "health_timeout": 20, "settle_timeout": 1,
    }
    lines = []
    code, errs, report = run(cfg, vram_reader=lambda: 1000.0, ram_reader=lambda: 8000.0,
                             out=lines.append)
    assert code == 0 and not errs, (code, errs)
    assert "arm A:" in report and "arm B:" in report and "tok/s" in report, report
    assert any(l.startswith("order: A0,B0,A'0,A'1,B1,A1") for l in lines), lines

    # 4. leak path: VRAM stays +200 MiB after the first server exits
    calls = {"n": 0}

    def leaky():
        calls["n"] += 1
        return 1000.0 if calls["n"] == 1 else 1200.0

    cfg2 = dict(cfg, noise_arm=False, rounds=1)
    lines = []
    code, errs, _ = run(cfg2, vram_reader=leaky, ram_reader=lambda: 8000.0, out=lines.append)
    assert code == 1, "leak must fail"
    assert any("LEAK arm A round 0" in e for e in errs), errs

    # 5. missing pinned gauge fails
    assert parse_pinned("foo 1\n") is None
    assert parse_pinned(f"# TYPE {PINNED_METRIC} gauge\n{PINNED_METRIC} 4096\n") == 4096.0

    print("SELF-TEST OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--arm-a")
    ap.add_argument("--arm-b")
    ap.add_argument("--noise-arm", action="store_true", help="add an A-vs-A' arm to measure noise")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--requests", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--prompt", default="Explain the theory of relativity in simple terms.")
    ap.add_argument("--vram-tol-mib", type=float, default=64)
    ap.add_argument("--ram-tol-mib", type=float, default=256)
    ap.add_argument("--health-timeout", type=float, default=300)
    ap.add_argument("--settle-timeout", type=float, default=10)
    ap.add_argument("--json-out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stub-server", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--stub-delay", type=float, default=0.01, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.stub_server:
        stub_server(args.port, args.stub_delay)
        return 0
    if args.self_test:
        return self_test()
    if not args.arm_a or not args.arm_b:
        ap.error("--arm-a and --arm-b are required")
    cfg = {
        "arm_a": args.arm_a, "arm_b": args.arm_b, "noise_arm": args.noise_arm,
        "rounds": args.rounds, "port": args.port, "requests": args.requests,
        "max_tokens": args.max_tokens, "prompt": args.prompt,
        "vram_tol_mib": args.vram_tol_mib, "ram_tol_mib": args.ram_tol_mib,
        "health_timeout": args.health_timeout, "settle_timeout": args.settle_timeout,
        "json_out": args.json_out,
    }
    code, _, _ = run(cfg)
    return code


if __name__ == "__main__":
    sys.exit(main())
