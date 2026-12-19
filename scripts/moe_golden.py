#!/usr/bin/env python3
"""HF-transformers golden logits for the CrabInfer Phase 12 MoE fixtures.

Pinned reference stack: transformers==5.27.1, torch==2.16.0 (CPU wheel),
safetensors==0.8.0, tokenizers==0.23.3. Every golden JSON records the
transformers version it was produced with.

Torch and transformers are NOT installed globally; run through uv (CPU torch
wheel, ~1 GB cache). Note the index order: uv gives --extra-index-url priority,
so the CPU index must be the extra one or uv pulls the multi-GB CUDA wheel.

  CRABINFER_FIXTURE_OUT=/tmp/crabinfer-moe/moe_fixtures cargo test -p crabinfer-core \
    --no-default-features --features cpu-only,providers,test-fixtures \
    --lib testing::golden::dump_moe_fixtures -- --ignored

  UV_CACHE_DIR=/tmp/crabinfer-moe/uv-cache uv run --no-project \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
    --with "torch==2.16.0" --with "transformers==5.27.1" --with "safetensors==0.8.0" \
    --with "tokenizers==0.23.3" \
    python scripts/moe_golden.py --fixtures /tmp/crabinfer-moe/moe_fixtures [--check]

Modes:
  (default)    regenerate crabinfer-core/src/serving/testing/golden/{fixture}.json
  --check      recompute and diff against the committed JSONs (non-zero exit on drift)
  --self-test  validate the committed JSONs only; imports no torch/transformers,
               runs under the system python3

Golden protocol: input_ids = tokenizer(prompt_text) with no special tokens
(num_prompt ids) + 4 greedy continuation tokens (teacher forced); logits holds
one row per position from a single full forward over all ids; margins[i] is
top1 - top2 of row i. Floats are rounded to 6 significant digits.
"""

import argparse
import hashlib
import json
import math
import os
import sys

TRANSFORMERS_PIN = "5.27.1"
PROMPT_TEXT = "the capital is "
NUM_DECODE = 4
VOCAB = 128
FIXTURES = [
    "ds_v2_yarn",
    "ds_v2_group",
    "ds_v3",
    "qwen2_moe",
    "qwen3_moe",
    "olmoe",
    "qwen3_moe_gptq_dense_twin",
    "qwen3_moe_skewed",
]
EXPECTED_CLASS = {
    "ds_v2_yarn": "DeepseekV2ForCausalLM",
    "ds_v2_group": "DeepseekV2ForCausalLM",
    "ds_v3": "DeepseekV3ForCausalLM",
    "qwen2_moe": "Qwen2MoeForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "olmoe": "OlmoeForCausalLM",
    "qwen3_moe_gptq_dense_twin": "Qwen3MoeForCausalLM",
    "qwen3_moe_skewed": "Qwen3MoeForCausalLM",
}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_DIR = os.path.join(REPO, "crabinfer-core", "src", "serving", "testing", "golden")


def r6(x):
    return float(f"{x:.6g}")


def margin(row):
    a, b = sorted(row, reverse=True)[:2]
    return r6(a - b)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate(fixture_dir, name):
    """Run HF on one fixture dir; returns the golden dict."""
    import torch  # lazy: --self-test must not need torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    if transformers.__version__ != TRANSFORMERS_PIN:
        sys.exit(f"transformers {transformers.__version__} != pinned {TRANSFORMERS_PIN}")
    torch.manual_seed(0)
    model, info = AutoModelForCausalLM.from_pretrained(
        fixture_dir,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    bad = {k: v for k, v in info.items() if v}
    if bad:
        sys.exit(f"{name}: HF loading problems (writer must match HF on-disk keys): {bad}")
    cls = type(model).__name__
    if cls != EXPECTED_CLASS[name]:
        sys.exit(f"{name}: loaded {cls}, expected {EXPECTED_CLASS[name]}")
    model.eval()

    if name.startswith("ds_"):
        attn = model.model.layers[0].self_attn
        rot = model.model.rotary_emb
        print(
            f"  {name}: softmax_scale={attn.scaling:.6f} "
            f"(qk_head_dim**-0.5={attn.qk_head_dim ** -0.5:.6f}), "
            f"rope attention_scaling(mscale)={rot.attention_scaling}, rope_type={rot.rope_type}"
        )

    tok = Tokenizer.from_file(os.path.join(fixture_dir, "tokenizer.json"))
    ids = tok.encode(PROMPT_TEXT, add_special_tokens=False).ids
    num_prompt = len(ids)
    with torch.no_grad():
        for _ in range(NUM_DECODE):
            out = model(torch.tensor([ids]), use_cache=False)
            ids.append(int(out.logits[0, -1].argmax()))
        logits = model(torch.tensor([ids]), use_cache=False).logits[0]
    if not torch.isfinite(logits).all():
        sys.exit(f"{name}: non-finite HF logits")
    if name.endswith("_skewed"):
        check_skew(model, tok, torch, name)
    rows = [[r6(v) for v in row] for row in logits.tolist()]
    return {
        "fixture": name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "safetensors_sha256": sha256_file(os.path.join(fixture_dir, "model.safetensors")),
        "prompt_text": PROMPT_TEXT,
        "num_prompt": num_prompt,
        "input_ids": ids,
        "margins": [margin(r) for r in rows],
        "logits": rows,
    }


SKEW_HOT = (0, 1, 2)
SKEW_COLD = 15


def check_skew(model, tok, torch, name):
    """The skewed fixture must send >= 90% of slots to {0,1,2} in EVERY MoE
    layer of the real forward and never select expert 15 (Phase 14 relies on it)."""
    g = torch.Generator().manual_seed(0)
    prompt = tok.encode(PROMPT_TEXT, add_special_tokens=False).ids
    ids = torch.cat([torch.tensor([prompt]), torch.randint(8, 72, (1, 64), generator=g)], 1)
    with torch.no_grad():
        out = model(ids, output_router_logits=True, use_cache=False)
    k = model.config.num_experts_per_tok
    for i, rl in enumerate(out.router_logits):
        c = torch.bincount(rl.topk(k, dim=-1).indices.flatten(), minlength=rl.shape[-1])
        hot = float(c[list(SKEW_HOT)].sum() / c.sum())
        print(f"  {name}: layer {i} hot fraction {hot:.3f} counts {c.tolist()}")
        if hot < 0.90 or int(c[SKEW_COLD]) != 0:
            sys.exit(f"{name}: layer {i} skew property violated")


def dump(g):
    """Stable, diff-friendly JSON: one logits row per line."""
    head = {k: v for k, v in g.items() if k != "logits"}
    lines = json.dumps(head, indent=1)[:-2]
    rows = ",\n  ".join(json.dumps(r, separators=(",", ":")) for r in g["logits"])
    return lines + ',\n "logits": [\n  ' + rows + "\n ]\n}\n"


def validate(g, name):
    errs = []
    for k in ("fixture", "transformers_version", "safetensors_sha256", "prompt_text",
              "num_prompt", "input_ids", "logits", "margins"):
        if k not in g:
            errs.append(f"missing {k}")
    if errs:
        return errs
    n = len(g["input_ids"])
    if g["fixture"] != name:
        errs.append(f"fixture {g['fixture']} != {name}")
    if g["transformers_version"] != TRANSFORMERS_PIN:
        errs.append(f"transformers_version {g['transformers_version']} != {TRANSFORMERS_PIN}")
    if len(g["safetensors_sha256"]) != 64:
        errs.append("bad sha256")
    if g["prompt_text"] != PROMPT_TEXT or g["num_prompt"] != len(PROMPT_TEXT):
        errs.append("prompt mismatch")
    if n != g["num_prompt"] + NUM_DECODE:
        errs.append(f"{n} ids != num_prompt + {NUM_DECODE}")
    if len(g["logits"]) != n or len(g["margins"]) != n:
        errs.append("logits/margins must have one row per input id")
    for i, row in enumerate(g["logits"]):
        if len(row) != VOCAB or not all(math.isfinite(v) for v in row):
            errs.append(f"row {i}: bad length or non-finite")
            continue
        if abs(margin(row) - g["margins"][i]) > 1e-4:
            errs.append(f"row {i}: margin {g['margins'][i]} != {margin(row)}")
        if g["num_prompt"] - 1 <= i < n - 1:
            am = max(range(VOCAB), key=lambda j: row[j])
            if am != g["input_ids"][i + 1]:
                errs.append(f"row {i}: argmax {am} != next id {g['input_ids'][i + 1]}")
    return errs


def self_test():
    ok = True
    for name in FIXTURES:
        path = os.path.join(GOLDEN_DIR, f"{name}.json")
        if not os.path.exists(path):
            print(f"FAIL {name}: missing {path}")
            ok = False
            continue
        with open(path) as f:
            g = json.load(f)
        errs = validate(g, name)
        low = sum(1 for m in g.get("margins", []) if m < 0.25)
        print(f"{'ok  ' if not errs else 'FAIL'} {name}: {len(g.get('input_ids', []))} rows, "
              f"min margin {min(g.get('margins', [0])):.4f}, {low} rows < 0.25" + "".join(f"\n  {e}" for e in errs))
        ok &= not errs
    return ok


def compare(new, old, name):
    errs = []
    for k in ("safetensors_sha256", "input_ids", "num_prompt", "transformers_version"):
        if new[k] != old[k]:
            errs.append(f"{k}: {new[k]!r} != committed {old[k]!r}")
    if not errs:
        worst = 0.0
        for a, b in zip(new["logits"], old["logits"]):
            scale = max(abs(v) for v in b)
            worst = max(worst, max(abs(x - y) for x, y in zip(a, b)) / scale)
        if worst > 1e-4:
            errs.append(f"logits rel max_abs {worst:.3e} > 1e-4")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", help="dir written by dump_moe_fixtures (one subdir per fixture)")
    ap.add_argument("--out", default=GOLDEN_DIR)
    ap.add_argument("--only", nargs="*", help="subset of fixture names")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if not a.fixtures:
        ap.error("--fixtures is required unless --self-test")
    names = a.only or FIXTURES
    failed = False
    for name in names:
        fdir = os.path.join(a.fixtures, name)
        print(f"{name}: {fdir}")
        g = generate(fdir, name)
        print(f"  ids={g['input_ids']} margins={g['margins']}")
        path = os.path.join(a.out, f"{name}.json")
        if a.check:
            with open(path) as f:
                old = json.load(f)
            errs = compare(g, old, name)
            print("  check: " + ("ok" if not errs else "DRIFT\n    " + "\n    ".join(errs)))
            failed |= bool(errs)
        else:
            errs = validate(g, name)
            if errs:
                sys.exit(f"{name}: generated golden fails validation: {errs}")
            with open(path, "w") as f:
                f.write(dump(g))
            print(f"  wrote {path}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
