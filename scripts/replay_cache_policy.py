#!/usr/bin/env python3
"""Replay MoE routing traces against expert-cache policies (Phase 14, OFFL-06/07).

Input: the `--dump-routing` JSONL written by the server (14-06), one object per
(step, MoE layer), in step order then layer order:

    {"step": int, "layer": int, "phase": "decode"|"prefill", "ids": [[e, ...k], ...T]}

Only decode records drive the cache simulations; prefill records are counted and
reported separately (prefill never admits into the decode cache, Pattern 5).
The first --warmup-frac of decode steps trains the static profile and warms the
stateful policies; hit rates are measured on the remaining decode steps.

Policies (per MoE layer, `slots` VRAM slots each):
  static-profile     top-`slots` experts by warmup count (ties: lower id)
  lru                admit every miss after the step, evict least recently used
  lfu-h{H}           decayed counts (half-life H steps), cache = top-`slots` after each step
  adapt-b{B}         mirrors adapt.rs: starts from static-profile; per-layer decayed counts
                     (half-life 32), hysteresis 1.25, min dwell 8 steps, at most B swaps
                     per step across layers, applied between steps
  prefetch-oracle-p{P}  static-profile + the true non-resident experts of the step
                     (top P by token count) land in a transient ring: an upper bound

Hits are counted per (token, expert) assignment against the cache state at the
start of the step.

Usage:
    python3 scripts/replay_cache_policy.py routing.jsonl --slots 8,16,24,32 [--json out.json]
    python3 scripts/replay_cache_policy.py --self-test

Stdlib only.
"""

import argparse
import json
import math
import os
import sys
import tempfile
from collections import OrderedDict

DEFAULT_PROBE = "/tmp/crabinfer-offload-probe.json"
ADAPT_HALF_LIFE = 32.0
ADAPT_HYSTERESIS = 1.25
ADAPT_MIN_DWELL = 8
LFU_HALF_LIFE = 32.0


# ─── Trace loading ──────────────────────────────────────────────────────────

def _validate(obj):
    if not isinstance(obj, dict):
        return "not an object"
    for key, typ in (("step", int), ("layer", int), ("phase", str), ("ids", list)):
        if key not in obj:
            return f"missing '{key}'"
        if not isinstance(obj[key], typ) or (typ is int and isinstance(obj[key], bool)):
            return f"'{key}' has the wrong type"
    if obj["phase"] not in ("decode", "prefill"):
        return f"unknown phase {obj['phase']!r}"
    if obj["layer"] < 0:
        return "negative layer"
    for row in obj["ids"]:
        if not isinstance(row, list):
            return "'ids' must be a list of lists"
        for e in row:
            if not isinstance(e, int) or isinstance(e, bool) or e < 0:
                return f"bad expert id {e!r}"
    return None


def load_trace(lines):
    """Parse JSONL lines. Returns dict with decode steps, prefill stats, malformed list."""
    malformed = []
    decode = OrderedDict()  # step -> {layer: ids}
    prefill_records = 0
    prefill_tokens = 0
    layers = set()
    max_id = -1
    for lineno, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            malformed.append((lineno, f"invalid JSON: {e}"))
            continue
        err = _validate(obj)
        if err:
            malformed.append((lineno, err))
            continue
        for row in obj["ids"]:
            for e in row:
                max_id = max(max_id, e)
        layers.add(obj["layer"])
        if obj["phase"] == "prefill":
            prefill_records += 1
            prefill_tokens += len(obj["ids"])
            continue
        step = decode.setdefault(obj["step"], {})
        step.setdefault(obj["layer"], []).extend(obj["ids"])
    return {
        "steps": [(s, layers_ids) for s, layers_ids in decode.items()],
        "layers": sorted(layers),
        "num_experts": max_id + 1,
        "prefill_records": prefill_records,
        "prefill_tokens": prefill_tokens,
        "decode_records": sum(len(l) for l in decode.values()),
        "malformed": malformed,
    }


def flat(ids):
    return [e for row in ids for e in row]


def counts_of(ids):
    c = {}
    for e in flat(ids):
        c[e] = c.get(e, 0) + 1
    return c


def top_by(scores, n):
    """Top-n keys by score desc, id asc; only keys with score > 0."""
    keys = [k for k, v in scores.items() if v > 0]
    keys.sort(key=lambda k: (-scores[k], k))
    return keys[:n]


# ─── Policies ───────────────────────────────────────────────────────────────
# Each simulator returns a list (one per measured step) of (hits, assignments)
# plus an optional dict of extra stats.

def profile_counts(warm, layers):
    prof = {l: {} for l in layers}
    for _, by_layer in warm:
        for l, ids in by_layer.items():
            for e, c in counts_of(ids).items():
                prof[l][e] = prof[l].get(e, 0) + c
    return prof


def static_cache(warm, layers, slots):
    prof = profile_counts(warm, layers)
    return {l: set(top_by(prof[l], slots)) for l in layers}


def score_step(cache, by_layer):
    hits = n = 0
    for l, ids in by_layer.items():
        c = cache.get(l, set())
        for e in flat(ids):
            n += 1
            hits += e in c
    return hits, n


def sim_static(warm, meas, layers, slots):
    cache = static_cache(warm, layers, slots)
    return [score_step(cache, bl) for _, bl in meas], {}


def sim_lru(warm, meas, layers, slots):
    lru = {l: OrderedDict() for l in layers}

    def update(by_layer):
        for l, ids in by_layer.items():
            d = lru.setdefault(l, OrderedDict())
            for e in flat(ids):
                if e in d:
                    d.move_to_end(e)
                else:
                    d[e] = True
                    if len(d) > slots:
                        d.popitem(last=False)

    for _, bl in warm:
        update(bl)
    out = []
    for _, bl in meas:
        out.append(score_step({l: set(d) for l, d in lru.items()}, bl))
        update(bl)
    return out, {}


def sim_lfu(warm, meas, layers, slots, half_life):
    decay = 0.5 ** (1.0 / half_life)
    scores = {l: {} for l in layers}
    cache = {l: set() for l in layers}

    def update(by_layer):
        for l in layers:
            s = scores[l]
            for e in s:
                s[e] *= decay
            for e, c in counts_of(by_layer.get(l, [])).items():
                s[e] = s.get(e, 0.0) + c
            cache[l] = set(top_by(s, slots))

    for _, bl in warm:
        update(bl)
    out = []
    for _, bl in meas:
        out.append(score_step(cache, bl))
        update(bl)
    return out, {}


def plan_swaps(counts, cache, installed_at, step, budget,
               hysteresis=ADAPT_HYSTERESIS, min_dwell=ADAPT_MIN_DWELL):
    """Mirror of adapt.rs plan_swaps. Returns [(layer, evict, admit)], at most `budget`,
    largest gain first; ties by (layer, admit, evict)."""
    if budget <= 0:
        return []
    pairs = []
    for l in sorted(cache):
        c = counts[l]
        res = [e for e in cache[l] if step - installed_at[l].get(e, -10**9) >= min_dwell]
        res.sort(key=lambda e: (c.get(e, 0.0), e))
        cand = [e for e, v in c.items() if v > 0 and e not in cache[l]]
        cand.sort(key=lambda e: (-c[e], e))
        for new, old in zip(cand, res):
            if c[new] > hysteresis * c.get(old, 0.0):
                pairs.append((c[new] - c.get(old, 0.0), l, new, old))
            else:
                break
    pairs.sort(key=lambda p: (-p[0], p[1], p[2], p[3]))
    return [(l, old, new) for _, l, new, old in pairs[:budget]]


def sim_adapt(warm, meas, layers, slots, budget, half_life=ADAPT_HALF_LIFE):
    decay = 0.5 ** (1.0 / half_life)
    counts = {l: {} for l in layers}

    def observe(by_layer):
        for l in layers:
            c = counts[l]
            for e in c:
                c[e] *= decay
            for e, n in counts_of(by_layer.get(l, [])).items():
                c[e] = c.get(e, 0.0) + n

    for _, bl in warm:
        observe(bl)
    cache = static_cache(warm, layers, slots)
    installed_at = {l: {} for l in layers}
    out = []
    swaps = 0
    for i, (_, bl) in enumerate(meas):
        out.append(score_step(cache, bl))
        observe(bl)
        for l, old, new in plan_swaps(counts, cache, installed_at, i, budget):
            cache[l].discard(old)
            cache[l].add(new)
            installed_at[l][new] = i
            swaps += 1
    return out, {"swaps": swaps, "swaps_per_step": swaps / len(meas) if meas else 0.0}


def sim_prefetch_oracle(warm, meas, layers, slots, per_layer):
    cache = static_cache(warm, layers, slots)
    out = []
    fetched = 0
    for _, bl in meas:
        hits = n = 0
        for l, ids in bl.items():
            c = cache.get(l, set())
            cnt = counts_of(ids)
            miss = [e for e in cnt if e not in c]
            miss.sort(key=lambda e: (-cnt[e], e))
            ring = set(miss[:per_layer])
            fetched += len(ring)
            for e in flat(ids):
                n += 1
                hits += (e in c) or (e in ring)
        out.append((hits, n))
    return out, {"prefetched_per_step": fetched / len(meas) if meas else 0.0}


# ─── Driver ─────────────────────────────────────────────────────────────────

def split_warmup(steps, warmup_frac):
    w = int(math.floor(len(steps) * warmup_frac))
    return steps[:w], steps[w:]


def rate(per_step):
    h = sum(x[0] for x in per_step)
    n = sum(x[1] for x in per_step)
    return h / n if n else 0.0


def policies(adapt_budgets, prefetch_ps, lfu_half_life):
    p = [("static-profile", lambda w, m, L, s: sim_static(w, m, L, s)),
         ("lru", lambda w, m, L, s: sim_lru(w, m, L, s)),
         (f"lfu-h{lfu_half_life:g}", lambda w, m, L, s: sim_lfu(w, m, L, s, lfu_half_life))]
    for b in adapt_budgets:
        p.append((f"adapt-b{b}", lambda w, m, L, s, b=b: sim_adapt(w, m, L, s, b)))
    for q in prefetch_ps:
        p.append((f"prefetch-oracle-p{q}", lambda w, m, L, s, q=q: sim_prefetch_oracle(w, m, L, s, q)))
    return p


def replay(trace, slots_list, warmup_frac=0.2, adapt_budgets=(1, 2, 4, 8),
           prefetch_ps=(1, 2), lfu_half_life=LFU_HALF_LIFE, expert_h2d_us=None):
    warm, meas = split_warmup(trace["steps"], warmup_frac)
    layers = trace["layers"]
    E = max(trace["num_experts"], 1)
    distinct = [len(set(flat(ids))) for _, bl in meas for ids in bl.values()]
    result = {
        "layers": len(layers),
        "num_experts": trace["num_experts"],
        "decode_steps": len(trace["steps"]),
        "decode_records": trace["decode_records"],
        "warmup_steps": len(warm),
        "measured_steps": len(meas),
        "prefill_records": trace["prefill_records"],
        "prefill_tokens": trace["prefill_tokens"],
        "malformed": [{"line": n, "error": e} for n, e in trace["malformed"]],
        "mean_distinct_experts_per_layer_step": (sum(distinct) / len(distinct)) if distinct else 0.0,
        "slots": [min(s, E) for s in slots_list],
        "hit_rate": {},
        "extra": {},
        "per_step": {},
        "expert_h2d_us": expert_h2d_us,
    }
    for name, fn in policies(adapt_budgets, prefetch_ps, lfu_half_life):
        result["hit_rate"][name] = {}
        result["extra"][name] = {}
        result["per_step"][name] = {}
        for s in slots_list:
            s_eff = min(s, E)
            per_step, extra = fn(warm, meas, layers, s_eff)
            if expert_h2d_us is not None:
                moved = extra.get("swaps_per_step", extra.get("prefetched_per_step"))
                if moved is not None:
                    extra["pcie_ms_per_step"] = moved * expert_h2d_us / 1000.0
            result["hit_rate"][name][str(s)] = rate(per_step)
            result["extra"][name][str(s)] = extra
            result["per_step"][name][str(s)] = per_step
    return result


def format_table(res):
    slots = [str(s) for s in res["slots"]]
    keys = list(res["hit_rate"])
    w = max(len(k) for k in keys) if keys else 10
    lines = [
        f"decode steps {res['decode_steps']} (warmup {res['warmup_steps']}, measured "
        f"{res['measured_steps']}), {res['layers']} MoE layers, {res['num_experts']} experts; "
        f"prefill records {res['prefill_records']} ({res['prefill_tokens']} tokens, not simulated)",
        f"mean distinct experts per layer per step: {res['mean_distinct_experts_per_layer_step']:.2f}",
        "",
        "decode hit rate by slots per layer:",
        f"{'policy':<{w}}  " + "  ".join(f"{s:>7}" for s in slots),
    ]
    raw_slots = list(res["hit_rate"][keys[0]]) if keys else []
    for k in keys:
        row = "  ".join(f"{res['hit_rate'][k][s] * 100:6.1f}%" for s in raw_slots)
        lines.append(f"{k:<{w}}  {row}")
    extra_lines = []
    for k in keys:
        for s in raw_slots:
            ex = res["extra"][k][s]
            if not ex:
                continue
            bits = []
            if "swaps_per_step" in ex:
                bits.append(f"swaps/step {ex['swaps_per_step']:.2f}")
            if "prefetched_per_step" in ex:
                bits.append(f"prefetched/step {ex['prefetched_per_step']:.2f}")
            if "pcie_ms_per_step" in ex:
                bits.append(f"PCIe {ex['pcie_ms_per_step']:.2f} ms/step")
            extra_lines.append(f"  {k} @ {s} slots: " + ", ".join(bits))
    if extra_lines:
        h2d = res.get("expert_h2d_us")
        lines += ["", "PCIe traffic" + (f" (expert H2D {h2d:.0f} us)" if h2d else "") + ":"] + extra_lines
    if res["malformed"]:
        lines += ["", f"malformed lines skipped: {len(res['malformed'])}"]
        lines += [f"  line {m['line']}: {m['error']}" for m in res["malformed"][:20]]
    return "\n".join(lines)


def probe_h2d_us(path):
    """Expert H2D time (us) from the 14-01 offload probe JSON, or None."""
    try:
        with open(path) as f:
            d = json.load(f)
        v = d.get("derived", {}).get("expert_h2d_us")
        return float(v) if v else None
    except (OSError, ValueError, AttributeError):
        return None


# ─── Self-test ──────────────────────────────────────────────────────────────

def synthetic_lines():
    """3 layers x 16 experts, T=1, k=2, 100 decode steps.
    Phase A (decode ordinals 0-49): ids [[i % 4, 4 + i % 2]]  (experts 4,5 hot)
    Phase B (50-99):                ids [[8 + i % 4, 12 + i % 2]]
    Plus prefill records hammering experts 8..15 (must not leak into the profile)
    and two malformed lines."""
    lines = []
    for l in range(3):
        lines.append(json.dumps({"step": 0, "layer": l, "phase": "prefill",
                                 "ids": [[8 + t % 8, 15] for t in range(16)]}))
    lines.append("this is not json")
    for i in range(100):
        step = i + 1
        ids = [[i % 4, 4 + i % 2]] if i < 50 else [[8 + i % 4, 12 + i % 2]]
        for l in range(3):
            lines.append(json.dumps({"step": step, "layer": l, "phase": "decode", "ids": ids}))
        if i == 10:
            lines.append(json.dumps({"step": step, "layer": 0}))
    return lines


def self_test():
    lines = synthetic_lines()
    tr = load_trace(lines)
    # Malformed lines are reported with their line numbers and skipped.
    bad = dict(tr["malformed"])
    assert sorted(bad) == [4, 4 + 33 + 1], tr["malformed"]
    assert "invalid JSON" in bad[4] and "missing" in bad[38], bad
    # Prefill counted separately, decode drives the sim.
    assert tr["prefill_records"] == 3 and tr["prefill_tokens"] == 48, tr
    assert tr["decode_records"] == 300 and len(tr["steps"]) == 100
    assert tr["num_experts"] == 16 and tr["layers"] == [0, 1, 2]

    res = replay(tr, [4, 8], warmup_frac=0.2)
    hr = res["hit_rate"]
    # Hand-computed static hit rate at 4 slots:
    #   warmup = decode ordinals 0-19: experts 4,5 seen 10x, 0..3 seen 5x -> cache {4,5,0,1}
    #   measured ordinals 20-99 = 80 steps x 2 assignments = 160 per layer
    #   phase A part (20-49, 30 steps): 30 hits from {4,5} + 16 steps with i%4 in {0,1}
    #   phase B (50-99): 0 hits   -> 46 / 160 = 0.2875 (same for all 3 layers)
    assert abs(hr["static-profile"]["4"] - 46 / 160) < 1e-12, hr["static-profile"]
    # If prefill leaked into the profile, 15 and 8..15 would be cached and phase B would hit.

    # LRU beats static after the phase shift (measured ordinals 50-99 -> per-step index 30+).
    def window(name, s, lo):
        return rate(res["per_step"][name][s][lo:])
    assert window("lru", "4", 30) >= window("static-profile", "4", 30), res["per_step"]["lru"]
    assert window("static-profile", "4", 30) == 0.0
    assert window("lru", "4", 30) > 0.4

    # Adaptive with budget 0 is exactly static; with budget it adapts after the shift.
    warm, meas = split_warmup(tr["steps"], 0.2)
    for s in (4, 8):
        a0, ex0 = sim_adapt(warm, meas, tr["layers"], s, 0)
        st, _ = sim_static(warm, meas, tr["layers"], s)
        assert a0 == st and ex0["swaps"] == 0, (s, ex0)
    assert window("adapt-b8", "4", 30) > window("static-profile", "4", 30)
    assert res["extra"]["adapt-b8"]["4"]["swaps"] > 0

    # plan_swaps mirrors adapt.rs (14-08 plan_swaps_hysteresis / budget / min_dwell).
    counts = {0: {0: 1.0, 1: 0.2, 2: 0.24, 3: 0.9}}
    cache = {0: {0, 1}}
    assert plan_swaps(counts, cache, {0: {}}, 100, 4) == [(0, 1, 3)]
    assert plan_swaps(counts, cache, {0: {1: 95}}, 100, 4) == []  # dwell 5 < 8
    counts = {l: {0: 0.1, 1: 0.2, 10 + l: float(l + 1)} for l in range(5)}
    cache = {l: {0, 1} for l in range(5)}
    got = plan_swaps(counts, cache, {l: {} for l in range(5)}, 100, 2)
    assert got == [(4, 0, 14), (3, 0, 13)], got

    # Prefetch oracle is an upper bound over static.
    for s in ("4", "8"):
        assert hr["prefetch-oracle-p1"][s] >= hr["static-profile"][s]
        assert hr["prefetch-oracle-p2"][s] >= hr["prefetch-oracle-p1"][s]
    assert hr["prefetch-oracle-p2"]["4"] == 1.0  # k=2 -> both always available

    # Distinct experts per layer per step: k=2 distinct ids each record.
    assert res["mean_distinct_experts_per_layer_step"] == 2.0

    # End-to-end through the CLI path (table + JSON).
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "trace.jsonl")
        out = os.path.join(d, "out.json")
        with open(src, "w") as f:
            f.write("\n".join(lines) + "\n")
        buf = []
        code = main([src, "--slots", "4,8", "--json", out, "--probe-json", os.path.join(d, "none")],
                    out=buf.append)
        assert code == 0
        text = "\n".join(buf)
        for k in ("static-profile", "lru", "lfu-h32", "adapt-b1", "adapt-b2", "adapt-b4",
                  "adapt-b8", "prefetch-oracle-p1", "prefetch-oracle-p2", f"{46 / 160 * 100:6.1f}%",
                  "line 4", "line 38"):
            assert k in text, (k, text)
        with open(out) as f:
            j = json.load(f)
        assert j["hit_rate"]["static-profile"]["4"] == 46 / 160
        assert "per_step" not in j and j["prefill_records"] == 3
        # Probe defaults: expert H2D time adds PCIe ms per step.
        probe = os.path.join(d, "probe.json")
        with open(probe, "w") as f:
            json.dump({"derived": {"expert_h2d_us": 400.0}}, f)
        buf = []
        assert main([src, "--slots", "4", "--probe-json", probe], out=buf.append) == 0
        assert "PCIe" in "\n".join(buf) and "expert H2D 400 us" in "\n".join(buf)
    print("SELF-TEST OK")
    return 0


# ─── CLI ────────────────────────────────────────────────────────────────────

def parse_ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None, out=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("trace", nargs="?", help="--dump-routing JSONL file ('-' for stdin)")
    ap.add_argument("--slots", default="8,16,24,32", help="VRAM slots per layer (comma list)")
    ap.add_argument("--warmup-frac", type=float, default=0.2,
                    help="fraction of decode steps that trains the static profile")
    ap.add_argument("--adapt-budgets", default="1,2,4,8", help="swaps per step to simulate")
    ap.add_argument("--prefetch", default="1,2", help="prefetch-oracle experts per layer")
    ap.add_argument("--lfu-half-life", type=float, default=LFU_HALF_LIFE)
    ap.add_argument("--probe-json", default=DEFAULT_PROBE,
                    help="offload_probe JSON for the expert H2D time (default %(default)s, if present)")
    ap.add_argument("--expert-h2d-us", type=float, help="override the expert H2D time (us)")
    ap.add_argument("--json", help="write results as JSON")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.trace:
        ap.error("a trace file is required (or --self-test)")
    if not 0.0 <= args.warmup_frac < 1.0:
        ap.error("--warmup-frac must be in [0, 1)")
    if args.trace == "-":
        trace = load_trace(sys.stdin)
    else:
        with open(args.trace) as f:
            trace = load_trace(f)
    if not trace["steps"]:
        out("no decode records in the trace")
        return 1
    h2d = args.expert_h2d_us if args.expert_h2d_us is not None else probe_h2d_us(args.probe_json)
    res = replay(trace, parse_ints(args.slots), args.warmup_frac, parse_ints(args.adapt_budgets),
                 parse_ints(args.prefetch), args.lfu_half_life, h2d)
    out(format_table(res))
    if args.json:
        dump = {k: v for k, v in res.items() if k != "per_step"}
        with open(args.json, "w") as f:
            json.dump(dump, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
