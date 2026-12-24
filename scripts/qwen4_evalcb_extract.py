#!/usr/bin/env python3
"""Summarise a llama.cpp `llama-eval-callback` dump as JSON.

Python 3 standard library only. Run with `python3 -I`.

A dump has one block per graph node:

    common_debug_cb_eval:   <name> = (<type>) <OP>(<srcs>) = {ne0, ne1, ne2, ne3}
        [
            [
                [  h0, h1, h2, ..., t0, t1, t2 ],      <- one printed row (dim 1)
                ...,                                   <- rows elided
                [ ... ],
            ],
            ...,                                       <- dim-2 slices elided
        ]
        sum = <float>

Every printed row holds the first and last 3 values of dim 0 (all of them
if ne0 <= 6). Rows and dim-2 slices are elided the same way, so each
printed row gets its real (i3, i2, i1) index in the output.

Output:

    {
      "source": "<input path as given>",
      "llama_build": "<llama-cli --version line, or null>",
      "names_regex": "<regex used>",
      "nodes": [
        {"name", "occurrence", "type", "op", "shape": [ne0..ne3], "sum",
         "rows": [[[head...], [tail...]], ...],
         "row_index": [[i3, i2, i1], ...]}
      ]
    }

`rows[k]` is `[head, tail]` for printed row k; `tail` is empty when the
row was printed in full. `occurrence` counts repeats of the same name
(llama.cpp reuses some names, e.g. hc_mixed-N for the attention and FFN
mixes of layer N). Non-finite values (masks) are written as the strings
"inf", "-inf" and "nan" so the JSON stays strict.

Nodes whose name carries a suffix such as "(reshaped)", "(view)",
"(cont)", "(permuted)", "(transposed)" or "(copy ...)" are skipped: they
duplicate a named node.

Usage:
    python3 -I scripts/qwen4_evalcb_extract.py --in evalcb.txt --out summary.json \
        [--names REGEX] [--llama-build "version: ..."]
"""

import argparse
import json
import math
import re
import subprocess
import sys

DEFAULT_NAMES = (
    r"^(ple_embd|model\.input_embed|hc_norm|hc_gate|hc_mixed|hc_inject|hc_combine|l_last"
    r"|linear_attn_qkvz|conv_output_silu|q_conv_predelta|beta_sigmoid|a_softplus"
    r"|final_output|linear_attn_out|Qcur_normed|Kcur|gate_sigmoid|attn_output"
    r"|indexer_[a-z_]+|kq_mask_qsa|ffn_moe_[a-z_]+|shared_expert_gate_sigmoid"
    r"|result_norm|result_output)(-\d+)?$"
)

HEADER = re.compile(
    r"^common_debug_cb_eval:\s+(?P<name>.+?) = \((?P<type>[a-z0-9_]+)\)\s+"
    r"(?P<op>[A-Z0-9_]+)\(.*\) = \{(?P<shape>[0-9, ]+)\}\s*$"
)
SUM = re.compile(r"^\s+sum = (?P<sum>\S+)\s*$")
ROW = re.compile(r"^\s+\[(?P<vals>[^\[\]]*)\],?\s*$")
OPEN = re.compile(r"^\s+\[\s*$")
CLOSE = re.compile(r"^\s+\],?\s*$")
ELIDE = re.compile(r"^\s+\.\.\.,\s*$")


def num(tok):
    tok = tok.strip()
    v = float(tok)
    if math.isfinite(v):
        return v
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


def parse_row(vals):
    parts = [p.strip() for p in vals.split(",")]
    parts = [p for p in parts if p != ""]
    if "..." in parts:
        k = parts.index("...")
        return [[num(p) for p in parts[:k]], [num(p) for p in parts[k + 1:]]]
    return [[num(p) for p in parts], []]


def assign(items, n):
    """items: list of entries or the marker None (elision). Returns the
    real indices of the entries along a dimension of size n."""
    if None not in items:
        return list(range(len(items)))
    k = items.index(None)
    before = items[:k]
    after = [x for x in items[k + 1:] if x is not None]
    return list(range(len(before))) + list(range(n - len(after), n))


def parse_body(lines, shape):
    """Parse the bracket block of one node into rows and their indices."""
    ne0, ne1, ne2, ne3 = shape
    # Build a nested structure: level-1 = i3 blocks, level-2 = i2 blocks,
    # level-3 = rows (i1). None marks an elision at that level.
    stack = [[]]
    for ln in lines:
        if OPEN.match(ln):
            new = []
            stack[-1].append(new)
            stack.append(new)
        elif CLOSE.match(ln):
            if len(stack) > 1:
                stack.pop()
        elif ELIDE.match(ln):
            stack[-1].append(None)
        else:
            m = ROW.match(ln)
            if m:
                stack[-1].append(("row", parse_row(m.group("vals"))))
    top = stack[0]
    rows, index = [], []
    b3 = [x for x in top]
    i3s = assign(b3, ne3)
    for i3, blk3 in zip(i3s, [x for x in b3 if x is not None]):
        b2 = blk3
        i2s = assign(b2, ne2)
        for i2, blk2 in zip(i2s, [x for x in b2 if x is not None]):
            if isinstance(blk2, tuple):  # defensive: row directly under i3
                rows.append(blk2[1])
                index.append([i3, 0, i2])
                continue
            i1s = assign(blk2, ne1)
            for i1, r in zip(i1s, [x for x in blk2 if x is not None]):
                if isinstance(r, tuple):
                    rows.append(r[1])
                    index.append([i3, i2, i1])
    return rows, index


def llama_build():
    try:
        out = subprocess.run(
            ["llama-cli", "--version"], capture_output=True, text=True, timeout=30
        )
        for ln in (out.stdout + out.stderr).splitlines():
            if ln.startswith("version:"):
                return ln.strip()
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default=DEFAULT_NAMES)
    ap.add_argument("--llama-build", default=None,
                    help="build line to record (default: llama-cli --version)")
    a = ap.parse_args()

    names = re.compile(a.names)
    with open(a.inp, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    nodes, seen = [], {}
    i, n = 0, len(lines)
    while i < n:
        m = HEADER.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group("name").strip()
        j = i + 1
        body = []
        s = None
        while j < n and not lines[j].startswith("common_debug_cb_eval:"):
            sm = SUM.match(lines[j])
            if sm:
                s = num(sm.group("sum"))
                j += 1
                break
            body.append(lines[j])
            j += 1
        i = j
        if "(" in name or not names.search(name):
            continue
        shape = [int(x) for x in m.group("shape").replace(" ", "").split(",") if x]
        while len(shape) < 4:
            shape.append(1)
        rows, index = parse_body(body, shape)
        occ = seen.get(name, 0)
        seen[name] = occ + 1
        nodes.append({
            "name": name,
            "occurrence": occ,
            "type": m.group("type"),
            "op": m.group("op"),
            "shape": shape,
            "sum": s,
            "rows": rows,
            "row_index": index,
        })

    if not nodes:
        sys.exit("qwen4_evalcb_extract: no node matched %r in %s" % (a.names, a.inp))

    out = {
        "source": a.inp,
        "llama_build": a.llama_build if a.llama_build else llama_build(),
        "names_regex": a.names,
        "nodes": nodes,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print("%d nodes -> %s" % (len(nodes), a.out))


if __name__ == "__main__":
    main()
