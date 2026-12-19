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

Optional (Phase 14, additive; behavior is unchanged without them):
    --prompts-file F     JSONL {"prompt": ...} or plain lines; request j of round r uses
                         prompt (r * requests + j) % N, identical for every arm
    --metrics A,B        /metrics counters scraped after warmup and after the requests;
                         per-arm deltas (and hit_rate = X_hits_total / (hits + misses)
                         for X_hits_total/X_misses_total pairs) in the report and --json-out
    --pre-start-cmd CMD  run before EVERY server start; a non-zero exit aborts the run
                         (exit 1, arm marked aborted)

Optional (12-08, additive; behavior is unchanged at the default 1):
    --concurrency N      each measured request becomes N concurrent requests (same
                         prompt); the recorded rate is the aggregate tok/s of the batch
                         (sum of completion tokens / batch wall time)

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


def concurrent_request(cfg, prompt):
    """`concurrency` simultaneous chat requests; returns (total tokens, batch wall s).
    With concurrency 1 this is exactly one chat_request."""
    n = int(cfg.get("concurrency") or 1)
    if n <= 1:
        return chat_request(cfg["port"], prompt, cfg["max_tokens"])
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(lambda _: chat_request(cfg["port"], prompt, cfg["max_tokens"]), range(n)))
    return sum(t for t, _ in results), time.perf_counter() - t0


def parse_metric(metrics_text, name):
    """Sum of every sample of `name` (any label set), or None if absent."""
    total, seen = 0.0, False
    for line in metrics_text.splitlines():
        if not line or line.startswith("#"):
            continue
        head = line.split()[0]
        if head == name or head.startswith(name + "{"):
            try:
                total += float(line.split()[-1])
                seen = True
            except ValueError:
                pass
    return total if seen else None


def derived_hit_rates(deltas):
    """{prefix_hit_rate: hits / (hits + misses)} for each X_hits_total/X_misses_total pair."""
    out = {}
    for name, hits in deltas.items():
        if not name.endswith("_hits_total") or hits is None:
            continue
        prefix = name[: -len("_hits_total")]
        misses = deltas.get(prefix + "_misses_total")
        if misses is None or hits + misses <= 0:
            continue
        key = "hit_rate" if prefix == "crabinfer_expert" else prefix + "_hit_rate"
        out[key] = hits / (hits + misses)
    return out


def load_prompts(path):
    """JSONL {"prompt": "..."} lines or plain text lines (blank lines skipped)."""
    prompts = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                obj = None
            if isinstance(obj, dict) and isinstance(obj.get("prompt"), str):
                prompts.append(obj["prompt"])
            else:
                prompts.append(line)
    if not prompts:
        raise ValueError(f"no prompts in {path}")
    return prompts


def prompt_for(cfg, rnd, j):
    """Prompt for request j (-1 = warmup) of round rnd; same for every arm."""
    prompts = cfg.get("prompts")
    if not prompts:
        return cfg["prompt"]
    j = max(j, 0)
    return prompts[(rnd * cfg["requests"] + j) % len(prompts)]


def run_pre_start(cmd):
    """Run the pre-start hook. Returns (ok, detail)."""
    try:
        r = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"could not run: {e}"
    if r.returncode != 0:
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        return False, f"exit {r.returncode}" + (f": {' | '.join(tail)}" if tail else "")
    return True, "ok"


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
    metric_names = list(cfg.get("metrics") or [])
    metric_rounds = {n: [] for n in arms}
    pre_start = cfg.get("pre_start_cmd")
    aborted = None

    for r, name in order:
        tag = f"arm {name} round {r}"
        if pre_start:
            ok, detail = run_pre_start(pre_start)
            if not ok:
                aborted = {"arm": name, "round": r, "cmd": pre_start, "detail": detail}
                errors.append(f"ABORTED {tag}: pre-start command {pre_start!r} failed ({detail})")
                out(f"ABORT: pre-start command {pre_start!r} failed before {tag} ({detail})")
                break
        proc, logpath = start_server(arms[name], cfg["port"])
        try:
            if not wait_healthy(proc, cfg["port"], cfg["health_timeout"]):
                errors.append(f"{tag}: server not healthy (log {logpath})")
                continue
            try:
                chat_request(cfg["port"], prompt_for(cfg, r, -1), cfg["max_tokens"])  # warmup
                if metric_names:
                    _, before_text = http_get(f"http://127.0.0.1:{cfg['port']}/metrics")
                for j in range(cfg["requests"]):
                    toks, dt = concurrent_request(cfg, prompt_for(cfg, r, j))
                    rates[name][r].append(toks / dt if dt > 0 else 0.0)
                _, mtext = http_get(f"http://127.0.0.1:{cfg['port']}/metrics")
            except (URLError, OSError, KeyError, ValueError) as e:
                errors.append(f"{tag}: request failed: {e} (log {logpath})")
                continue
            if metric_names:
                deltas = {}
                for m in metric_names:
                    a, b = parse_metric(before_text, m), parse_metric(mtext, m)
                    deltas[m] = None if a is None or b is None else b - a
                    if deltas[m] is None:
                        out(f"note: {tag}: metric {m} missing from /metrics")
                metric_rounds[name].append({"round": r, "deltas": deltas})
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
    metrics_summary = None
    if metric_names:
        metrics_summary = {}
        for n in arms:
            tot = {}
            for m in metric_names:
                vals = [x["deltas"][m] for x in metric_rounds[n] if x["deltas"][m] is not None]
                tot[m] = sum(vals) if vals else None
            metrics_summary[n] = {"deltas": tot, "per_round": metric_rounds[n], **derived_hit_rates(tot)}
            parts = [f"{m}={'n/a' if v is None else f'{v:g}'}" for m, v in tot.items()]
            parts += [f"{k}={v:.3f}" for k, v in derived_hit_rates(tot).items()]
            out(f"metrics arm {n}: " + "  ".join(parts))
    if vram_base is None:
        out("note: nvidia-smi unavailable; VRAM baseline not checked")
    for e in errors:
        out("ERROR: " + e)
    if cfg.get("json_out"):
        doc = {
            "rates": rates, "pinned": pinned, "errors": errors,
            "summaries": summaries, "delta_pct": delta,
            "noise_pct": noise, "verdict": verdict,
        }
        if metrics_summary is not None:
            doc["metrics"] = metrics_summary
        if cfg.get("prompts"):
            doc["prompts"] = {"file": cfg.get("prompts_file"), "count": len(cfg["prompts"])}
        if aborted is not None:
            doc["aborted"] = aborted
        if cfg.get("concurrency"):
            doc["concurrency"] = cfg["concurrency"]
        with open(cfg["json_out"], "w") as f:
            json.dump(doc, f, indent=2)
    return (1 if errors else 0), errors, report


# ─── Stub server + self-test ────────────────────────────────────────────────

def stub_server(port, delay, log_path=None):
    state = {"posts": 0}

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
                n = state["posts"]
                body = (
                    f"# TYPE {PINNED_METRIC} gauge\n{PINNED_METRIC} 0\n"
                    "# TYPE crabinfer_expert_hits_total counter\n"
                    f'crabinfer_expert_hits_total{{phase="decode"}} {2 * n}\n'
                    f'crabinfer_expert_hits_total{{phase="prefill"}} {n}\n'
                    "# TYPE crabinfer_expert_misses_total counter\n"
                    f"crabinfer_expert_misses_total {n}\n"
                )
                self._send(200, body, "text/plain")
            else:
                self._send(404, "{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n)
            state["posts"] += 1
            if log_path:
                try:
                    prompt = json.loads(raw)["messages"][0]["content"]
                except (ValueError, KeyError, IndexError):
                    prompt = None
                with open(log_path, "a") as f:
                    f.write(json.dumps({"pid": os.getpid(), "prompt": prompt}) + "\n")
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

    # 3b. concurrency: 4 parallel requests against the threaded stub count 4x tokens
    cfgc = dict(cfg, noise_arm=False, rounds=1, requests=1, concurrency=4)
    code, errs, _ = run(cfgc, vram_reader=lambda: 1000.0, ram_reader=lambda: 8000.0,
                        out=lambda *_: None)
    assert code == 0 and not errs, (code, errs)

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

    # 6. new flags (Phase 14): prompts file, metric capture, pre-start hook
    with tempfile.TemporaryDirectory() as d:
        pf = os.path.join(d, "prompts.jsonl")
        with open(pf, "w") as f:
            f.write('{"prompt": "p0"}\n\nplain p1\n{"prompt": "p2"}\n')
        assert load_prompts(pf) == ["p0", "plain p1", "p2"]
        slog = os.path.join(d, "stub.log")
        counter = os.path.join(d, "starts")
        hook = f"{sys.executable} -c \"open({counter!r}, 'a').write('x')\""
        stub_l = f"{stub} 0.01 --stub-log {slog}"
        cfg3 = dict(cfg, arm_a=stub_l, arm_b=stub_l, noise_arm=True, rounds=2, requests=2,
                    prompts=load_prompts(pf), prompts_file=pf,
                    metrics=["crabinfer_expert_hits_total", "crabinfer_expert_misses_total"],
                    pre_start_cmd=hook, json_out=os.path.join(d, "out.json"))
        lines = []
        code, errs, _ = run(cfg3, vram_reader=lambda: 1000.0, ram_reader=lambda: 8000.0,
                            out=lines.append)
        assert code == 0 and not errs, (code, errs, lines)
        # Hook ran before every server start (3 arms x 2 rounds).
        with open(counter) as f:
            assert f.read() == "x" * 6
        # Prompt order per server run: warmup + 2 requests, identical across arms per round.
        runs = {}
        with open(slog) as f:
            for line in f:
                rec = json.loads(line)
                runs.setdefault(rec["pid"], []).append(rec["prompt"])
        seqs = list(runs.values())
        assert len(seqs) == 6, seqs
        r0 = ["p0", "p0", "plain p1"]  # round 0: warmup = request 0's prompt
        r1 = ["p2", "p2", "p0"]        # round 1 continues the cycle (offset 2)
        assert seqs == [r0, r0, r0, r1, r1, r1], seqs
        # Metric deltas exclude warmup: 2 requests x (2 + 1) hits, 2 x 1 misses per run.
        with open(cfg3["json_out"]) as f:
            j = json.load(f)
        for arm in ("A", "B", "A'"):
            m = j["metrics"][arm]
            assert m["deltas"] == {"crabinfer_expert_hits_total": 12.0,
                                   "crabinfer_expert_misses_total": 4.0}, m
            assert abs(m["hit_rate"] - 0.75) < 1e-12, m
            assert [x["deltas"]["crabinfer_expert_hits_total"] for x in m["per_round"]] == [6.0, 6.0]
        assert j["prompts"]["count"] == 3 and "aborted" not in j
        assert any(l.startswith("metrics arm A: ") and "hit_rate=0.750" in l for l in lines), lines

        # Failing hook: abort before the first server start, non-zero exit.
        os.remove(counter)
        fail = f"{sys.executable} -c \"import sys; sys.exit(3)\""
        cfg4 = dict(cfg, pre_start_cmd=fail, json_out=os.path.join(d, "abort.json"))
        before = sum(1 for _ in open(slog))
        lines = []
        code, errs, _ = run(cfg4, vram_reader=lambda: 1000.0, ram_reader=lambda: 8000.0,
                            out=lines.append)
        assert code == 1, code
        assert any("ABORTED arm A round 0" in e and "sys.exit(3)" in e and "exit 3" in e
                   for e in errs), errs
        assert any(l.startswith("ABORT: pre-start command") for l in lines), lines
        assert sum(1 for _ in open(slog)) == before  # no server was started or queried
        with open(cfg4["json_out"]) as f:
            ab = json.load(f)
        assert ab["aborted"]["arm"] == "A" and ab["aborted"]["round"] == 0, ab
        # The literal `false` / `true` commands behave as documented.
        assert run_pre_start("false")[0] is False and run_pre_start("true")[0] is True

        # Without the new flags the JSON keeps exactly the old keys.
        cfg5 = dict(cfg, noise_arm=False, rounds=1, json_out=os.path.join(d, "compat.json"))
        code, errs, _ = run(cfg5, vram_reader=lambda: 1000.0, ram_reader=lambda: 8000.0,
                            out=lambda *_: None)
        assert code == 0, errs
        with open(cfg5["json_out"]) as f:
            assert sorted(json.load(f)) == sorted([
                "rates", "pinned", "errors", "summaries", "delta_pct", "noise_pct", "verdict"])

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
    ap.add_argument("--prompts-file",
                    help="JSONL {\"prompt\": ...} or plain lines, cycled in a fixed order for every arm")
    ap.add_argument("--metrics",
                    help="comma list of /metrics names; per-arm deltas over the measured requests")
    ap.add_argument("--pre-start-cmd",
                    help="command run before EVERY server start; non-zero exit aborts the run")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="concurrent requests per measured request (aggregate tok/s)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stub-server", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--stub-delay", type=float, default=0.01, help=argparse.SUPPRESS)
    ap.add_argument("--stub-log", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.stub_server:
        stub_server(args.port, args.stub_delay, args.stub_log)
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
    if args.concurrency > 1:
        cfg["concurrency"] = args.concurrency
    if args.prompts_file:
        cfg["prompts"] = load_prompts(args.prompts_file)
        cfg["prompts_file"] = args.prompts_file
    if args.metrics:
        cfg["metrics"] = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if args.pre_start_cmd:
        cfg["pre_start_cmd"] = args.pre_start_cmd
    code, _, _ = run(cfg)
    return code


if __name__ == "__main__":
    sys.exit(main())
