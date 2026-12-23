#!/usr/bin/env bash
# llama.cpp goldens for the tiny synthetic qwen4exp fixtures (plan 23-03).
#
#   bash scripts/qwen4-fixture-golden.sh
#
# 1. Writes the fixtures with the ignored test `qwen4_dump_fixtures`
#    (crabinfer-core/src/serving/testing/tiny_qwen4_gguf.rs) into $WORK
#    (default: a fresh temp dir; *.gguf is never committed).
# 2. For dense_f32 and qsa_f32: llama-eval-callback (-ngl 0, one step),
#    llama-simple (-ngl 0, 16 greedy tokens) and llama-tokenize on the fixture.
# 3. Writes crabinfer-core/src/serving/testing/golden/qwen4/fixture_{dense,qsa}.json:
#    {fixture, fixture_sha256, llama_build, prompt, prompt_ids, greedy_text,
#     greedy_ids, n_nodes, nodes} (nodes: scripts/qwen4_evalcb_extract.py schema,
#    every named node). If llama.cpp refuses a fixture the file carries
#    "llama_refused": "<error line>" and no nodes.
#
# The fixture tokenizer is byte-level (ids 0..255 = bytes, 256..263 = specials),
# so greedy_ids are recovered exactly from llama-simple's raw stdout bytes.
# Deterministic: rerunning gives the same sha256 and the same nodes.
# bash 3.2 compatible (macOS /bin/bash).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GOLDEN="$ROOT/crabinfer-core/src/serving/testing/golden/qwen4"
if [ -z "${WORK:-}" ]; then
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/qwen4-fixture.XXXXXX")"
    trap 'rm -rf "$WORK"' EXIT  # our own temp dir only; a caller's WORK is kept
fi
THREADS="${THREADS:-4}"

# <|endoftext|> (the PLE reset token) near the end: the printed last rows of
# ple_embd cover the EOS itself and the two tokens whose window it cuts.
DENSE_PROMPT="The cat sat on a mat.<|endoftext|>Hi"
QSA_PROMPT="A lighthouse keeper counted ships until the dawn"

for b in llama-eval-callback llama-simple llama-tokenize llama-cli python3 shasum; do
    command -v "$b" >/dev/null 2>&1 || { echo "missing $b" >&2; exit 1; }
done

mkdir -p "$WORK"
echo "work_dir=$WORK"
(cd "$ROOT" && CRABINFER_QWEN4_FIXTURE_OUT="$WORK" cargo test -p crabinfer-core \
    --no-default-features --features cpu-only,providers,test-fixtures --locked \
    --lib qwen4_dump_fixtures -- --ignored --nocapture) > "$WORK/writer.log" 2>&1 \
    || { tail -20 "$WORK/writer.log" >&2; exit 1; }

LLAMA_BUILD="$(llama-cli --version 2>&1 | grep '^version:' | head -1 || true)"
echo "llama_build=$LLAMA_BUILD"

run_one() {
    local fixture="$1" prompt="$2" out="$3"
    local d="$WORK/$fixture" m="$WORK/$fixture/model.gguf"
    local sha refused=""
    sha="$(shasum -a 256 "$m" | cut -d' ' -f1)"
    if ! llama-eval-callback -m "$m" -p "$prompt" -n 1 -ngl 0 -c 256 -t "$THREADS" --seed 1 \
        > "$d/evalcb.txt" 2>&1; then
        refused="$(grep -iE 'error|failed|exception' "$d/evalcb.txt" | head -1 || true)"
        refused="${refused:-llama-eval-callback exited non-zero}"
    fi
    if [ -z "$refused" ]; then
        llama-simple -m "$m" -ngl 0 -n 16 "$prompt" > "$d/simple.out" 2> "$d/simple.err" \
            || refused="$(grep -iE 'error|failed' "$d/simple.err" | head -1 || echo 'llama-simple exited non-zero')"
    fi
    if [ -z "$refused" ]; then
        llama-tokenize -m "$m" -p "$prompt" --ids --log-disable > "$d/prompt_ids.txt" 2> "$d/tokenize.err" \
            || refused="llama-tokenize exited non-zero"
    fi
    if [ -z "$refused" ]; then
        python3 -I "$ROOT/scripts/qwen4_evalcb_extract.py" --in "$d/evalcb.txt" --out "$d/nodes.json" \
            --names '.*' --llama-build "$LLAMA_BUILD"
    fi
    python3 -I - "$fixture" "$sha" "$LLAMA_BUILD" "$prompt" "$d" "$out" "$refused" <<'PY'
import json, re, sys
fixture, sha, build, prompt, d, out, refused = sys.argv[1:8]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
g = {"fixture": fixture, "fixture_sha256": sha, "llama_build": build or None, "prompt": prompt}
if refused:
    g["llama_refused"] = refused
    g["nodes"] = []
else:
    ids_txt = open(d + "/prompt_ids.txt").read()
    m = re.search(r"\[([0-9,\s]*)\]", ids_txt)
    g["prompt_ids"] = [int(x) for x in m.group(1).split(",") if x.strip()]
    raw = open(d + "/simple.out", "rb").read()
    p = prompt.encode("utf-8")
    if not raw.startswith(p):
        sys.exit("llama-simple stdout does not start with the prompt")
    gen = raw[len(p):]
    if gen.endswith(b"\n"):
        gen = gen[:-1]  # llama-simple prints one newline after the last piece
    ids, i = [], 0
    while i < len(gen):
        for k, s in enumerate(SPECIALS):
            sb = s.encode()
            if gen.startswith(sb, i):
                ids.append(256 + k)
                i += len(sb)
                break
        else:
            ids.append(gen[i])
            i += 1
    g["greedy_text"] = gen.decode("utf-8", errors="replace")
    g["greedy_ids"] = ids
    nodes = json.load(open(d + "/nodes.json"))["nodes"]
    g["n_nodes"] = len(nodes)
    g["nodes"] = nodes
# one top-level key per line and one node per line: small and diffable
nodes = g.pop("nodes")
with open(out, "w") as f:
    f.write("{\n")
    for k, v in g.items():
        f.write(" %s: %s,\n" % (json.dumps(k), json.dumps(v, ensure_ascii=True)))
    f.write(' "nodes": [\n')
    f.write(",\n".join("  " + json.dumps(n, separators=(",", ":")) for n in nodes))
    f.write("\n ]\n}\n")
g["nodes"] = nodes
print("%s nodes=%d greedy_ids=%d refused=%s" % (fixture, len(g["nodes"]), len(g.get("greedy_ids", [])), refused or "no"))
PY
}

run_one dense_f32 "$DENSE_PROMPT" "$GOLDEN/fixture_dense.json"
run_one qsa_f32 "$QSA_PROMPT" "$GOLDEN/fixture_qsa.json"
echo "golden_dir=$GOLDEN"
