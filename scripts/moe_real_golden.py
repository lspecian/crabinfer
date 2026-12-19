#!/usr/bin/env python3
"""HF-transformers teacher-forced references for REAL MoE checkpoints (12-08).

For each of 3 fixed prompts (factual, code, narrative) HF greedy-generates
N (default 32) tokens. Teacher forcing is then defined on TEXT, because
/v1/completions only accepts a string prompt:

    text_i = prompt + decode(continuation[:i])        for i in 0..N
    ids_i  = encode(text_i, add_special_tokens=False)  (the server's encode)
    hf_next_i = argmax HF(ids_i)[-1]                    (full forward, no cache)

A position is marked `retokenized_mismatch` when ids_i != prompt_ids +
continuation[:i] (BPE merge drift). It is still a valid comparison point,
because hf_next_i was computed on exactly the ids the server will see.
The server (crabinfer /v1/completions) encodes with the model's
tokenizer.json and add_special_tokens = false, which this script mirrors with
the `tokenizers` library on the same file.

Pinned reference stack (same as scripts/moe_golden.py): transformers==5.27.1,
torch==2.16.0 CPU wheel. Run through uv, never installed globally:

    uv run --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --with "torch==2.16.0" --with "transformers==5.27.1" \
        --with "safetensors==0.8.0" --with "tokenizers==0.23.3" \
        python -I scripts/moe_real_golden.py --model-dir DIR --out OUT.json [--dtype float32|bfloat16]

  --self-test [--check OUT.json]  argument checks + JSON schema validation of an
                                  existing output; imports no torch/transformers.

  --check-server URL --golden OUT.json --result RES.json
        stdlib only (no torch). For every position: POST /v1/tokenize with text_i
        (positions whose server ids != ids_i are skipped and counted), then POST
        /v1/completions {prompt: text_i, max_tokens 1, temperature 0} and compare
        the returned text with hf_next_text (the HF argmax decoded with
        skip_special_tokens, as the server decodes). Then reads /metrics and times
        one 128-token decode. Writes agreement, skips, mismatches and metrics.

Output JSON: {model_dir, model_id, transformers_version, torch_version,
dtype, add_special_tokens, n_positions, prompts: [{name, prompt, prompt_ids,
continuation, eos_cut, positions: [{i, text, ids, hf_next, hf_next_text,
margin, retokenized_mismatch}]}]}
"""

import argparse
import json
import os
import sys
import time

PROMPTS = [
    ("factual", "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is"),
    ("code", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("narrative", "Once upon a time, in a small village by the sea, there lived an old fisherman who"),
]

N_POSITIONS = 32

POS_KEYS = {"i", "text", "ids", "hf_next", "hf_next_text", "margin", "retokenized_mismatch"}


def validate(doc):
    """Schema check of an output document. Returns a list of problems."""
    errs = []
    for k in ("model_dir", "transformers_version", "dtype", "add_special_tokens", "n_positions", "prompts"):
        if k not in doc:
            errs.append(f"missing top-level key {k}")
    if errs:
        return errs
    if doc["add_special_tokens"] is not False:
        errs.append("add_special_tokens must be false (server encode)")
    names = [p.get("name") for p in doc["prompts"]]
    if names != [n for n, _ in PROMPTS]:
        errs.append(f"prompt names {names} != {[n for n, _ in PROMPTS]}")
    for p in doc["prompts"]:
        cont = p.get("continuation", [])
        pos = p.get("positions", [])
        if len(pos) != len(cont):
            errs.append(f"{p.get('name')}: {len(pos)} positions vs {len(cont)} continuation ids")
        if len(cont) > doc["n_positions"]:
            errs.append(f"{p.get('name')}: continuation longer than n_positions")
        for j, q in enumerate(pos):
            missing = POS_KEYS - set(q)
            if missing:
                errs.append(f"{p.get('name')} pos {j}: missing {sorted(missing)}")
                continue
            if q["i"] != j:
                errs.append(f"{p.get('name')} pos {j}: i = {q['i']}")
            if not q["text"].startswith(p["prompt"]):
                errs.append(f"{p.get('name')} pos {j}: text does not start with the prompt")
            if not q["ids"]:
                errs.append(f"{p.get('name')} pos {j}: empty ids")
    return errs


def self_test(check_path):
    # Argument-level checks that need no model.
    assert len(PROMPTS) == 3 and len({n for n, _ in PROMPTS}) == 3
    good = {
        "model_dir": "/x", "model_id": "m", "transformers_version": "5.27.1", "torch_version": "t",
        "dtype": "float32", "add_special_tokens": False, "n_positions": 2,
        "prompts": [
            {"name": n, "prompt": t, "prompt_ids": [1], "continuation": [5, 6], "eos_cut": False,
             "positions": [
                 {"i": 0, "text": t, "ids": [1], "hf_next": 5, "hf_next_text": "a", "margin": 1.0,
                  "retokenized_mismatch": False},
                 {"i": 1, "text": t + "a", "ids": [1, 5], "hf_next": 6, "hf_next_text": "b", "margin": 0.5,
                  "retokenized_mismatch": False},
             ]}
            for n, t in PROMPTS
        ],
    }
    assert validate(good) == [], validate(good)
    bad = json.loads(json.dumps(good))
    bad["add_special_tokens"] = True
    bad["prompts"][0]["positions"][1]["i"] = 7
    del bad["prompts"][2]["positions"][0]["hf_next"]
    assert len(validate(bad)) == 3, validate(bad)
    m = parse_metrics(
        "# HELP x\ncrabinfer_moe_host_syncs_total 0\n"
        'crabinfer_moe_executor_calls_total{executor="fused_half"} 48\n'
        "crabinfer_model_weights_vram_bytes 123\n"
    )
    assert m["crabinfer_moe_host_syncs_total"] == 0.0 and m["crabinfer_model_weights_vram_bytes"] == 123.0
    assert m["executor_calls"]["fused_half"] == 48.0 and m["executor_calls"]["grouped"] is None
    if check_path:
        with open(check_path) as f:
            doc = json.load(f)
        errs = validate(doc)
        if errs:
            for e in errs:
                print("ERROR:", e)
            return 1
        n = sum(len(p["positions"]) for p in doc["prompts"])
        drift = sum(q["retokenized_mismatch"] for p in doc["prompts"] for q in p["positions"])
        print(f"{check_path}: OK ({n} positions, {drift} retokenized)")
    print("self-test OK")
    return 0


def generate(model_dir, dtype_name, n_positions, threads, device="cpu"):
    import torch  # lazy: --self-test must not need torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    if threads:
        torch.set_num_threads(threads)
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, low_cpu_mem_usage=True)
    model.to(device)
    model.eval()
    print(f"loaded {model_dir} as {dtype_name} in {time.time() - t0:.1f}s", file=sys.stderr)

    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    eos = cfg.get("eos_token_id")
    eos_ids = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def last_logits(ids):
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)
        return out.logits[0, -1].float()

    prompts = []
    for name, prompt in PROMPTS:
        t1 = time.time()
        prompt_ids = encode(prompt)
        # HF greedy continuation (KV-cached generate, stops early only at EOS).
        with torch.no_grad():
            gen = model.generate(
                input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=device),
                attention_mask=torch.ones(1, len(prompt_ids), dtype=torch.long, device=device),
                max_new_tokens=n_positions, do_sample=False, num_beams=1,
                pad_token_id=next(iter(eos_ids)) if eos_ids else 0,
            )
        cont = gen[0, len(prompt_ids):].tolist()
        eos_cut = False
        for j, t in enumerate(cont):
            if t in eos_ids:
                cont, eos_cut = cont[:j], True
                break
        positions = []
        for i in range(len(cont)):
            text = prompt + tok.decode(cont[:i], skip_special_tokens=False)
            ids = encode(text)
            logits = last_logits(ids)
            top2 = torch.topk(logits, 2)
            nxt = int(top2.indices[0])
            positions.append({
                "i": i,
                "text": text,
                "ids": ids,
                "hf_next": nxt,
                "hf_next_text": tok.decode([nxt], skip_special_tokens=True),
                "margin": float(top2.values[0] - top2.values[1]),
                "retokenized_mismatch": ids != prompt_ids + cont[:i],
            })
        drift = sum(p["retokenized_mismatch"] for p in positions)
        self_cons = sum(p["hf_next"] == c for p, c in zip(positions, cont))
        print(
            f"{name}: {len(cont)} positions ({drift} retokenized, eos_cut={eos_cut}); "
            f"uncached argmax == cached greedy on {self_cons}/{len(cont)}; {time.time() - t1:.1f}s",
            file=sys.stderr,
        )
        prompts.append({
            "name": name, "prompt": prompt, "prompt_ids": prompt_ids,
            "continuation": cont, "eos_cut": eos_cut, "positions": positions,
        })

    return {
        "model_dir": os.path.abspath(model_dir),
        "model_id": cfg.get("_name_or_path") or os.path.basename(os.path.abspath(model_dir)),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": dtype_name,
        "device": device,
        "add_special_tokens": False,
        "n_positions": n_positions,
        "prompts": prompts,
    }


# ─── Server check (stdlib only) ──────────────────────────────────────────────

METRIC_NAMES = [
    "crabinfer_moe_steps_total",
    "crabinfer_moe_distinct_experts_per_step",
    "crabinfer_moe_distinct_experts_max",
    "crabinfer_moe_nonfinite_total",
    "crabinfer_moe_host_syncs_total",
    "crabinfer_model_weights_vram_bytes",
    "crabinfer_kv_allocated_bytes",
]
EXECUTORS = ["per_token", "grouped", "fused_half", "indexed_w4a16", "offloaded"]


def _post(url, body, timeout=300):
    from urllib.request import Request, urlopen
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_metrics(text):
    vals = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                vals[parts[0]] = float(parts[-1])
            except ValueError:
                pass
    out = {m: vals.get(m) for m in METRIC_NAMES}
    out["executor_calls"] = {
        e: vals.get(f'crabinfer_moe_executor_calls_total{{executor="{e}"}}') for e in EXECUTORS
    }
    return out


def check_server(base, golden_path, result_path):
    from urllib.request import urlopen
    with open(golden_path) as f:
        g = json.load(f)
    errs = validate(g)
    if errs:
        raise SystemExit(f"{golden_path}: invalid golden: {errs}")
    per_prompt, mismatches = [], []
    total_cmp = total_ok = total_skip = 0
    t0 = time.time()
    for p in g["prompts"]:
        cmp_n = ok_n = skip_n = 0
        for q in p["positions"]:
            server_ids = _post(f"{base}/v1/tokenize", {"model": "x", "prompt": q["text"]})["tokens"]
            if server_ids != q["ids"]:
                skip_n += 1
                continue
            r = _post(f"{base}/v1/completions",
                      {"model": "x", "prompt": q["text"], "max_tokens": 1, "temperature": 0})
            got = r["choices"][0]["text"]
            fin = r["choices"][0].get("finish_reason")
            if fin == "error":
                raise SystemExit(f"{p['name']} pos {q['i']}: server returned finish_reason error")
            cmp_n += 1
            if got == q["hf_next_text"]:
                ok_n += 1
            else:
                mismatches.append({"prompt": p["name"], "i": q["i"], "server": got,
                                   "hf": q["hf_next_text"], "hf_id": q["hf_next"],
                                   "margin": q["margin"], "finish": fin})
        per_prompt.append({"name": p["name"], "compared": cmp_n, "agree": ok_n, "skipped": skip_n})
        total_cmp += cmp_n
        total_ok += ok_n
        total_skip += skip_n
    check_s = time.time() - t0

    # One 128-token greedy decode for a rough single-stream tok/s.
    t1 = time.time()
    r = _post(f"{base}/v1/completions",
              {"model": "x", "prompt": g["prompts"][2]["prompt"], "max_tokens": 128, "temperature": 0})
    dt = time.time() - t1
    ntok = int(r["usage"]["completion_tokens"])

    with urlopen(f"{base}/metrics", timeout=30) as resp:
        metrics = parse_metrics(resp.read().decode("utf-8", "replace"))
    doc = {
        "golden": os.path.abspath(golden_path),
        "compared": total_cmp,
        "agree": total_ok,
        "skipped_retokenized": total_skip,
        "agreement": (total_ok / total_cmp) if total_cmp else None,
        "per_prompt": per_prompt,
        "mismatches": mismatches,
        "low_margin_mismatches": sum(m["margin"] < 0.25 for m in mismatches),
        "check_seconds": round(check_s, 1),
        "decode_tokens": ntok,
        "decode_seconds": round(dt, 3),
        "decode_tok_s": round(ntok / dt, 2) if dt > 0 else None,
        "metrics": metrics,
    }
    with open(result_path, "w") as f:
        json.dump(doc, f, indent=1)
    a = doc["agreement"]
    print(f"agreement {total_ok}/{total_cmp} = {a if a is None else round(a * 100, 1)}% "
          f"(skipped {total_skip}); decode {doc['decode_tok_s']} tok/s; "
          f"executors {metrics['executor_calls']}; host_syncs {metrics['crabinfer_moe_host_syncs_total']}; "
          f"weights_vram {metrics['crabinfer_model_weights_vram_bytes']}", file=sys.stderr)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--out")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--positions", type=int, default=N_POSITIONS)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="torch device for the reference (cuda on the H100 box)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check", help="with --self-test: validate this existing output JSON")
    ap.add_argument("--check-server", metavar="URL", help="compare a running server against --golden")
    ap.add_argument("--golden")
    ap.add_argument("--result")
    a = ap.parse_args()
    if a.self_test:
        return self_test(a.check)
    if a.check_server:
        if not a.golden or not a.result:
            ap.error("--check-server needs --golden and --result")
        return check_server(a.check_server.rstrip("/"), a.golden, a.result)
    if not a.model_dir or not a.out:
        ap.error("--model-dir and --out are required (or --self-test)")
    for f in ("config.json", "tokenizer.json"):
        if not os.path.isfile(os.path.join(a.model_dir, f)):
            ap.error(f"{a.model_dir}: missing {f}")
    if a.positions < 1:
        ap.error("--positions must be >= 1")
    doc = generate(a.model_dir, a.dtype, a.positions, a.threads, a.device)
    errs = validate(doc)
    if errs:
        for e in errs:
            print("ERROR:", e, file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
