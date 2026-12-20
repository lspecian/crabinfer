#!/usr/bin/env python3
"""Needle-in-a-haystack test through a running CrabInfer server (phase 13, KVQ-02/04).

For each (length, seed) the filler is a slice of the deterministic corpus (the
repo's own .rs/.md files, see docs/validation/kv-quality.md), sized so the chat
prompt is about LENGTH tokens as counted by the server. The sentence
"The secret passphrase is NNNNNN." is inserted at each depth (percent of the
filler, at a line boundary) and the model is asked for it via
/v1/chat/completions (temperature 0, max_tokens 16). A case passes iff the reply
contains NNNNNN. NNNNNN is a synthetic number derived from (seed, length, depth).

Usage:
    python3 scripts/kv_needle.py --url http://127.0.0.1:18095 --corpus /tmp/crabinfer-kvq/corpus.txt \
        --lengths 7800,15800 --depths 10,50,90 --seeds 1,2,3 --out needle.json
    python3 scripts/kv_needle.py --write-corpus /tmp/crabinfer-kvq/corpus.txt

Stdlib only. Exit code 0 when the run completed (pass/fail is in the JSON),
1 on HTTP or sizing errors.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
QUESTION = "What is the secret passphrase? Reply with the number only."


def build_corpus(root=ROOT):
    """git ls-files '*.rs' '*.md' ':!:.planning', sorted, newline after each file."""
    out = subprocess.run(
        ["git", "-C", root, "ls-files", "-z", "--", "*.rs", "*.md", ":!:.planning"],
        capture_output=True, check=True,
    ).stdout
    files = sorted(f.decode("utf-8", "replace") for f in out.split(b"\0") if f)
    parts = []
    for f in files:
        try:
            with open(os.path.join(root, f), encoding="utf-8") as fh:
                parts.append(fh.read() + "\n")
        except (OSError, UnicodeDecodeError):
            continue
    return "".join(parts)


def post(url, path, body, timeout=600):
    req = Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                  headers={"content-type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")[:500]}


def chat_body(content, max_tokens):
    return {"model": "x", "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0}


def make_prompt(filler, needle_line, depth_pct):
    if needle_line is None:
        body = filler
    else:
        cut = int(len(filler) * depth_pct / 100)
        nl = filler.rfind("\n", 0, cut)
        cut = nl + 1 if nl >= 0 else cut
        body = filler[:cut] + needle_line + "\n" + filler[cut:]
    return body + "\n\n" + QUESTION


def prompt_tokens(url, content):
    code, r = post(url, "/v1/chat/completions", chat_body(content, 1))
    if code != 200:
        raise RuntimeError(f"probe HTTP {code}: {r}")
    if not r.get("usage", {}).get("completion_tokens"):
        raise RuntimeError("probe generated no tokens (server timeout?)")
    return int(r["usage"]["prompt_tokens"])


def size_filler(url, corpus, length, seed, tol=0.015):
    """Corpus slice (offset from the seed) whose no-needle prompt is ~length tokens."""
    lines_start = [0]
    for i, ch in enumerate(corpus):
        if ch == "\n":
            lines_start.append(i + 1)
        if len(lines_start) > 400000:
            break
    rng = random.Random(f"filler-{seed}")
    # Start somewhere in the first half so every seed gets a different haystack.
    start = lines_start[rng.randrange(0, max(1, len(lines_start) // 2))]
    chars = int(length * 2.5)  # under-estimate first: never probe past max-model-len
    tokens = None
    for _ in range(8):
        filler = corpus[start:start + chars]
        filler = filler[: filler.rfind("\n") + 1] or filler
        # The needle line adds ~10 tokens; size the haystack for that.
        tokens = prompt_tokens(url, make_prompt(filler, "The secret passphrase is 000000.", 50))
        slack = max(tol * length, 16)
        if abs(tokens - length) <= slack:
            return filler, tokens
        chars = max(256, int(chars * length / max(tokens, 1)))
        if start + chars > len(corpus):
            raise RuntimeError(f"corpus too short for {length} tokens from offset {start}")
    raise RuntimeError(f"could not size filler to {length} tokens (last {tokens})")


def needle_number(seed, length, depth):
    return random.Random(f"needle-{seed}-{length}-{depth}").randint(100000, 999999)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18095")
    ap.add_argument("--corpus", help="corpus file (default: built from git ls-files)")
    ap.add_argument("--write-corpus", help="write the deterministic corpus to this path and exit")
    ap.add_argument("--lengths", default="7800,15800")
    ap.add_argument("--depths", default="10,50,90")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--label", default="", help="free-form label stored in the JSON (e.g. model/mode)")
    ap.add_argument("--out", help="JSON output path")
    a = ap.parse_args()

    if a.write_corpus:
        text = build_corpus()
        with open(a.write_corpus, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {len(text)} chars to {a.write_corpus}")
        return 0

    corpus = open(a.corpus, encoding="utf-8").read() if a.corpus else build_corpus()
    lengths = [int(x) for x in a.lengths.split(",") if x]
    depths = [int(x) for x in a.depths.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]

    cases = []
    t0 = time.time()
    try:
        for length in lengths:
            for seed in seeds:
                filler, probe_tokens = size_filler(a.url, corpus, length, seed)
                for depth in depths:
                    num = needle_number(seed, length, depth)
                    prompt = make_prompt(filler, f"The secret passphrase is {num}.", depth)
                    code, r = post(a.url, "/v1/chat/completions", chat_body(prompt, a.max_tokens))
                    if code != 200:
                        raise RuntimeError(f"length {length} seed {seed} depth {depth}: HTTP {code}: {r}")
                    reply = r["choices"][0]["message"].get("content") or ""
                    if not r.get("usage", {}).get("completion_tokens"):
                        # The server answers a timed-out request with 200 and no tokens.
                        raise RuntimeError(f"length {length} seed {seed} depth {depth}: no tokens generated")
                    case = {"length": length, "depth": depth, "seed": seed, "expected": str(num),
                            "reply": reply, "pass": str(num) in reply,
                            "prompt_tokens": r.get("usage", {}).get("prompt_tokens")}
                    cases.append(case)
                    print(f"len {length:>6} seed {seed} depth {depth:>3}% tokens {case['prompt_tokens']:>6} "
                          f"{'PASS' if case['pass'] else 'FAIL'}  reply={reply[:60]!r}", flush=True)
    except (RuntimeError, URLError, OSError) as e:
        print(f"kv_needle: {e}", file=sys.stderr)
        return 1

    per_length = {}
    for c in cases:
        p = per_length.setdefault(str(c["length"]), {"pass": 0, "total": 0})
        p["total"] += 1
        p["pass"] += int(c["pass"])
    result = {"label": a.label, "url": a.url,
              "corpus_sha16": hashlib.sha256(corpus.encode("utf-8")).hexdigest()[:16], "max_tokens": a.max_tokens, "cases": cases,
              "pass_count": sum(int(c["pass"]) for c in cases), "total": len(cases),
              "per_length": per_length, "elapsed_s": round(time.time() - t0, 1)}
    print(f"\n{'length':>8} {'pass':>6}")
    for k, v in per_length.items():
        print(f"{k:>8} {v['pass']:>3}/{v['total']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
