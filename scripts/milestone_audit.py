#!/usr/bin/env python3
"""v1.1 milestone acceptance audit (17-09).

Maps every v1.1 requirement ID in REQUIREMENTS.md to evidence of the right class:

  (a) runtime: an HTTP-level test in crabinfer-server/tests or crabinfer-cli/tests
  (b) CLI:     a CLI integration test in crabinfer-cli/tests
  (c) artifact: a named doc / script check

A test is found through a `// covers: ID[, ID...]` line immediately above its
`#[test]` / `#[tokio::test]` attribute (up to 3 attribute lines between the tag
and the `fn`). A tagged test counts for an ID only when all of these hold:

  * the (ID, test fn) pair is named by a VALIDATION.md row of phases 11-17
    (the row names the fn, or names the file and no fn); else `tag_unmapped`
  * its brace-matched body (comments stripped) has an observable assertion
    (metric read, /metrics scrape, status assert, nvidia-smi, PinnedAccountant,
    cuda_primary_ctx_active, or an output-text assert); else `no_observable_assert`
  * with --run, its own `--exact` run prints exactly one
    `test result: ok. 1 passed; 0 failed; 0 ignored` line (`pass`); `running 0
    tests` is `not_run`, a `SKIPPED` line is `skipped`, anything else is `fail`

GPU evidence JSON files (commit an ancestor of HEAD, tree_clean, verdict equal
to the doc's verdict block) back OPS-02, OPS-06, OPS-07 and OPS-08.

GPU lock: with --cuda every CUDA cargo command is prefixed with
`flock -w 1800 <lock>`. Never wrap this script itself in flock: the startup probe
refuses to run (exit 2) when the lock is already held.

Exit codes: 0 every row green (pass / human_pending), 1 any row non-green,
2 usage or environment error.

Usage:
  python3 -I scripts/milestone_audit.py --self-test
  python3 -I scripts/milestone_audit.py --repo . --expect-ids 47 \
      [--run [--cuda]] [--report out.md] [--json out.json]
"""

import argparse
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

PLANNING = "/home/ubuntu/Development/crabinfer/.planning"
DEFAULT_REQUIREMENTS = PLANNING + "/REQUIREMENTS.md"
DEFAULT_VALIDATION_GLOB = PLANNING + "/phases/1[1-7]-*/*-VALIDATION.md"
DEFAULT_LOCK = "/tmp/crabinfer-gpu.lock"
LOCK_WAIT_S = 1800
TEST_TIMEOUT_S = 900
BUILD_TIMEOUT_S = 5400

GREEN = ("pass", "human_pending")
STATUSES = ("pass", "gap_no_test", "gap_no_http", "tag_unmapped", "no_observable_assert",
            "not_run", "skipped", "fail", "evidence_invalid", "human_pending", "partial")
GAP_STATUSES = ("gap_no_test", "gap_no_http", "tag_unmapped", "no_observable_assert")

HTTP_CRATES = ("crabinfer-server", "crabinfer-cli")


class AuditError(Exception):
    """Usage / environment error: exit code 2."""


# ─── Configuration ──────────────────────────────────────────────────────────


def default_config():
    """The v1.1 class table, evidence files, artifact checks and owner decisions."""
    a_ids = (["FOUND-01", "FOUND-02", "FOUND-03", "PNORM-01"]
             + ["MOE-0%d" % i for i in range(1, 8)] + ["KVQ-01", "KVQ-03"]
             + ["OFFL-0%d" % i for i in range(1, 10)] + ["DRAFT-0%d" % i for i in range(1, 7)]
             + ["HKV-0%d" % i for i in range(1, 6)]
             + ["OPS-01", "OPS-02", "OPS-03", "OPS-04", "OPS-06", "OPS-08"])
    classes = {i: "a" for i in a_ids}
    classes.update({"OPS-05": "b", "OPS-07": "b"})
    classes.update({i: "c" for i in ("FOUND-04", "FOUND-05", "FOUND-06", "KVQ-02", "KVQ-04", "OFFL-10")})
    v = "docs/validation/"
    evidence = [
        {"ids": ["OPS-02"], "json": v + "load-unload-3060.evidence.json", "doc": v + "load-unload-3060.md",
         "verdict_re": r"^VERDICT: PASS \(gate (A|B, OPS-02 partial)\)$", "partial_re": r"gate B"},
        {"ids": ["OPS-08"], "json": v + "codex-cli-3060.evidence.json", "doc": v + "codex-cli-3060.md",
         "verdict_re": r"^CODEX_SMOKE: PASS"},
        {"ids": ["OPS-06"], "json": v + "autofit-3060.evidence.json", "doc": v + "autofit-3060.md",
         "verdict_re": r"^AUTOFIT: PASS"},
        {"ids": ["OPS-07", "OPS-08"], "json": v + "codex-from-connect-3060.evidence.json",
         "doc": v + "codex-from-connect-3060.md", "verdict_re": r"^CODEX_SMOKE\(from-connect\): PASS"},
    ]
    artifacts = {
        "FOUND-04": {"kind": "cmd", "cmd": [sys.executable, "-I", "scripts/ab_bench.py", "--self-test"],
                     "what": "scripts/ab_bench.py --self-test"},
        "FOUND-05": {"kind": "files_and_absent",
                     "files": [PLANNING + "/phases/01-model-loading-and-quantization/01-VERIFICATION.md",
                               PLANNING + "/phases/04-production-infrastructure/04-VERIFICATION.md"],
                     "absent": {"pattern": "update_guided_cache_stats", "dir": "crabinfer-server/src"},
                     "what": "01/04 VERIFICATION.md present; no update_guided_cache_stats in crabinfer-server/src"},
        "FOUND-06": {"kind": "human", "plan": "11-07", "doc": "docs/validation/h100-v1.1.md",
                     "what": "11-07 H100 validation record"},
        "KVQ-02": {"kind": "verdict_doc", "doc": v + "kv-quality-int8.md", "pass_re": r"^Verdict: PASS\b",
                   "partial_re": r"partial", "what": "int8 gate result of record (last `Verdict:` line)"},
        "KVQ-04": {"kind": "verdict_doc", "doc": v + "kv-quality-k8v4.md", "pass_re": r"^Verdict: PASS\b",
                   "partial_re": r"partial", "what": "k8v4 gate result of record (last `Verdict:` line)"},
        "OFFL-10": {"kind": "headline_doc", "doc": v + "offload-qwen3-30b-3060.md",
                    "must": [r"tok/s", r"(?i)verdict"],
                    "what": "Qwen3-30B-A3B offload headline doc (tok/s + A/B verdicts)"},
    }
    # human_pending is allowed only for these IDs, only while the owning plan's
    # SUMMARY is absent or says the human run is pending.
    human_pending = {"FOUND-06": ["11-07"], "DRAFT-03": ["15-07", "15-08"]}
    owner_decisions = {
        "KVQ-04": ("partial", "owner decision 2026-12-19: k8v4 ships experimental; the k8v4 gate FAILs "
                   "on the v1 chunked check; requirement stays Partial (accepted deferral)"),
    }
    pending_quiet_gpu = [
        {"ids": ["HKV-03"], "plan": "16-07",
         "what": "Qwen3-30B host-KV + expert-arena offload check "
                 "(`scripts/verify_host_kv.sh --check offload --allow-offload`)"},
        {"ids": ["OPS-02"], "plan": "17-05", "what": "30B offload rows of the 3060 load/unload loop"},
        {"ids": ["OPS-06"], "plan": "17-07", "what": "30B offload row of the 3060 auto-fit check"},
        {"ids": ["KVQ-02"], "plan": "13-07", "what": "int8 KV quality gate re-run at HEAD"},
    ]
    pending_h100 = [
        {"ids": ["FOUND-06"], "plan": "11-07", "what": "H100 runtime validation run (paid rental, human-gated)"},
        {"ids": ["MOE-02"], "plan": "12-08", "what": "real DeepSeek-V2-Lite-Chat check on the H100 (Task 3)"},
        {"ids": ["DRAFT-03"], "plan": "15-08", "what": "H100 MiMo-7B-RL bf16 MTP run (Task 2)"},
    ]
    return {
        "pending_h100": pending_h100,
        "classes": classes, "evidence": evidence, "artifacts": artifacts,
        "human_pending": human_pending, "owner_decisions": owner_decisions,
        "pending_quiet_gpu": pending_quiet_gpu, "planning": PLANNING,
        "phases_glob": PLANNING + "/phases/1[1-7]-*",
        "orphan_structs": [("crabinfer-server/src/lib.rs", "ServerConfig"),
                           ("crabinfer-server/src/config.rs", "CrabInferConfig")],
        "orphan_exclude": ("config.rs", "main.rs", "cmd_serve.rs"),
        "base_ref": "main",
    }


# ─── Requirements ───────────────────────────────────────────────────────────

REQ_LINE = re.compile(r"^\s*- \[( |x|X)\] \*\*([A-Z]+-\d{2})\*\*:\s*(.*)$")
TRACE_LINE = re.compile(r"^\|\s*([A-Z]+-\d{2})\s*\|\s*Phase\s+([\d.]+)\s*\|\s*(.*?)\s*\|\s*$")


def parse_requirements(path):
    if not os.path.isfile(path):
        raise AuditError("requirements file not found: %s" % path)
    reqs, seen, trace = [], set(), {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = REQ_LINE.match(line)
            if m and m.group(2) not in seen:
                seen.add(m.group(2))
                reqs.append({"id": m.group(2), "checked": m.group(1) != " ", "text": m.group(3).strip()})
            t = TRACE_LINE.match(line.strip())
            if t:
                trace[t.group(1)] = {"phase": t.group(2), "status": t.group(3)}
    return reqs, trace


# ─── Rust lexing: comments stripped, string contents masked ─────────────────

RAW_STR = re.compile(r'b?r(#*)"')


def lex_rust(src):
    """Returns (nocomment, skeleton): same length as src. nocomment has comments
    blanked; skeleton also blanks string / char literal contents."""
    n = len(src)
    nc, sk = list(src), list(src)

    def blank(arr, a, b):
        for k in range(a, min(b, n)):
            if arr[k] != "\n":
                arr[k] = " "

    i = 0
    while i < n:
        c = src[i]
        if c == "/" and src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(nc, i, j)
            blank(sk, i, j)
            i = j
            continue
        if c == "/" and src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(nc, i, j)
            blank(sk, i, j)
            i = j
            continue
        if c in "rb" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            m = RAW_STR.match(src, i)
            if m:
                close = '"' + m.group(1)
                end = src.find(close, m.end())
                end = n if end < 0 else end
                blank(sk, m.end(), end)
                i = end + len(close)
                continue
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank(sk, i + 1, j)
            i = j + 1
            continue
        if c == "'":
            if i + 1 < n and src[i + 1] == "\\":
                k = src.find("'", i + 3)
                k = n if k < 0 else k
                blank(sk, i + 1, k)
                i = k + 1
                continue
            if i + 2 < n and src[i + 2] == "'" and src[i + 1] != "\n":
                blank(sk, i + 1, i + 2)
                i += 3
                continue
            i += 1  # lifetime
            continue
        i += 1
    return "".join(nc), "".join(sk)


def match_close(sk, open_idx, o="{", c="}"):
    depth = 0
    for k in range(open_idx, len(sk)):
        if sk[k] == o:
            depth += 1
        elif sk[k] == c:
            depth -= 1
            if depth == 0:
                return k
    return -1


def fn_body(src, fn_line_offset):
    """Brace-matched body text (comments stripped) of the fn starting at offset."""
    nc, sk = lex_rust(src)
    paren = 0
    for k in range(fn_line_offset, len(sk)):
        ch = sk[k]
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == ";" and paren == 0:
            return ""
        elif ch == "{" and paren == 0:
            end = match_close(sk, k)
            if end < 0:
                return nc[k:]
            return nc[k:end + 1]
    return ""


BODY_RES = [re.compile(p) for p in (r"metric\w*\(", r"/metrics", r"nvidia.smi", r"PinnedAccountant",
                                     r"cuda_primary_ctx_active")]
ASSERT_RES = [re.compile(p) for p in (r"assert(_eq|_ne)?!\(.*(status|StatusCode)",
                                       r"assert(_eq|_ne)?!\(.*(text|content|output|delta|choices|max_model_len|loaded)",
                                       r"assert!\(.*contains\(")]
ASSERT_START = re.compile(r"\bassert(_eq|_ne)?!\s*\(")


def observable_assert(body):
    """Returns the first matching rule (str) or None."""
    for r in BODY_RES:
        if r.search(body):
            return r.pattern
    _, sk = lex_rust(body)
    for m in ASSERT_START.finditer(sk):
        open_idx = m.end() - 1
        end = match_close(sk, open_idx, "(", ")")
        if end < 0:
            continue
        call = "assert%s!(%s)" % (m.group(1) or "", " ".join(body[open_idx + 1:end].split()))
        for r in ASSERT_RES:
            if r.search(call):
                return r.pattern
    return None


# ─── Tag scan ───────────────────────────────────────────────────────────────

TAG_RE = re.compile(r"^\s*//\s*covers:\s*(.+?)\s*$")
FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)")
TEST_ATTR = re.compile(r"#\[\s*(?:[\w:]+::)?test\b")
ID_TOKEN = re.compile(r"\b([A-Z]{2,6}-\d{2})\b")
MOD_RE = re.compile(r"\bmod\s+([A-Za-z_]\w*)\s*\{")


def is_cuda_cfg(text):
    return bool(re.search(r'cfg\((?:all\()?[^\n]*feature\s*=\s*"cuda"', text)) and "not(feature = \"cuda\")" not in text


def file_is_cuda_only(src):
    for line in src.splitlines()[:60]:
        s = line.strip()
        if s.startswith("#![cfg(") and is_cuda_cfg(s):
            return True
    return False


def classify_path(rel):
    """(crate, kind, stem) for a .rs path relative to the repo, or None."""
    parts = rel.split("/")
    if len(parts) < 3 or not parts[0].startswith("crabinfer-"):
        return None
    crate = parts[0]
    if parts[1] == "tests" and len(parts) == 3 and parts[2].endswith(".rs"):
        return crate, "integration", parts[2][:-3]
    if parts[1] == "src":
        kind = "bin" if crate == "crabinfer-cli" else "lib"
        return crate, kind, None
    return None


def src_module_path(rel):
    parts = rel.split("/")[2:]
    parts[-1] = parts[-1][:-3]
    if parts[-1] in ("mod", "lib", "main"):
        parts = parts[:-1]
    return parts


def inline_mods(sk, offset):
    out = []
    for m in MOD_RE.finditer(sk, 0, offset):
        open_idx = m.end() - 1
        end = match_close(sk, open_idx)
        if end < 0 or end > offset:
            out.append(m.group(1))
    return out


def scan_tags(repo, known_ids):
    """All tagged tests. Returns list of test dicts and a list of tag notes."""
    tests, notes = [], []
    REPO_FOR_HELPERS[0] = repo
    for crate in sorted(glob.glob(os.path.join(repo, "crabinfer-*"))):
        for root, dirs, files in os.walk(crate):
            dirs[:] = [d for d in dirs if d not in ("target", "fixtures", "node_modules")]
            for fname in files:
                if not fname.endswith(".rs"):
                    continue
                path = os.path.join(root, fname)
                rel = os.path.relpath(path, repo)
                cls = classify_path(rel)
                if cls is None:
                    continue
                src = open(path, encoding="utf-8", errors="replace").read()
                if "covers:" not in src:
                    continue
                tests.extend(tags_in_source(src, rel, cls, known_ids, notes))
    return tests, notes


def tags_in_source(src, rel, cls, known_ids, notes):
    crate, kind, stem = cls
    lines = src.splitlines(keepends=True)
    offsets, acc = [], 0
    for ln in lines:
        offsets.append(acc)
        acc += len(ln)
    file_cuda = file_is_cuda_only(src)
    _, sk = lex_rust(src)
    helpers = helper_bodies(src, rel)
    out = []
    for i, ln in enumerate(lines):
        m = TAG_RE.match(ln)
        if not m:
            continue
        ids = [x for x in ID_TOKEN.findall(m.group(1))]
        unknown = [x for x in ids if known_ids is not None and x not in known_ids]
        if unknown:
            notes.append("%s:%d: unknown ID(s) in tag: %s" % (rel, i + 1, ", ".join(unknown)))
        ids = [x for x in ids if known_ids is None or x in known_ids]
        j, attrs = i + 1, []
        while j < len(lines) and lines[j].strip().startswith("#[") and len(attrs) <= 3:
            attrs.append(lines[j].strip())
            j += 1
        fm = FN_RE.match(lines[j]) if j < len(lines) else None
        if len(attrs) > 3 or not attrs or not any(TEST_ATTR.search(a) for a in attrs) or not fm:
            notes.append("%s:%d: covers: tag not attached to a test fn" % (rel, i + 1))
            continue
        name = fm.group(1)
        mods = inline_mods(sk, offsets[j])
        path = (src_module_path(rel) if kind != "integration" else []) + mods + [name]
        out.append({
            "file": rel, "crate": crate, "kind": kind, "stem": stem, "name": name,
            "fn": "::".join(path), "line": j + 1, "ids": ids,
            "cuda": file_cuda or any(is_cuda_cfg(a) for a in attrs),
            "body": fn_body(src, offsets[j]),
            "helpers": helpers,
        })
    return out


HELPER_DEF = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)", re.M)


def helper_bodies(src, rel):
    """fn name -> body for every fn in the file, plus tests/common/*.rs of the same crate."""
    out = {}
    srcs = [src]
    parts = rel.split("/")
    if len(parts) == 3 and parts[1] == "tests":
        common = os.path.join(REPO_FOR_HELPERS[0], parts[0], "tests", "common")
        for p in sorted(glob.glob(os.path.join(common, "*.rs"))):
            srcs.append(open(p, encoding="utf-8", errors="replace").read())
    for s in srcs:
        for m in HELPER_DEF.finditer(s):
            out.setdefault(m.group(1), fn_body(s, m.start()))
    return out


REPO_FOR_HELPERS = ["."]
CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:::<[^>]*>)?\(")


def observable_assert_deep(body, helpers, name=None, depth=2):
    """observable_assert on the body, then on same-file / tests/common helpers it calls (2 levels)."""
    rule = observable_assert(body)
    if rule or not helpers:
        return rule
    seen, frontier = {name}, [body]
    for _ in range(depth):
        nxt = []
        for b in frontier:
            _, sk = lex_rust(b)
            for m in CALL_RE.finditer(sk):
                h = m.group(1)
                if h in helpers and h not in seen:
                    if m.start() > 0 and sk[m.start() - 1] == "!":
                        continue
                    seen.add(h)
                    r = observable_assert(helpers[h])
                    if r:
                        return "via helper %s(): %s" % (h, r)
                    nxt.append(helpers[h])
        frontier = nxt
    return None


# ─── VALIDATION rows ────────────────────────────────────────────────────────

FILE_TEST_RE = re.compile(r"--test\s+([a-z0-9_]+)((?:\s+(?:--\s+)?[A-Za-z0-9_:]+)*)")
FILE_PATH_RE = re.compile(r"\btests/([a-z0-9_]+)\.rs\b")
BARE_FILE_RE = re.compile(r"(?<![/\w])([a-z0-9_]+)\.rs\b")
CONT_RE = re.compile(r"\s*(\.\.|/|,)\s*(?:([A-Z]{2,6})-)?(\d{2})\b")
ID_HEAD_RE = re.compile(r"\b([A-Z]{2,6})-(\d{2})\b")


def expand_ids(text, known):
    """IDs named in a row: `MOE-01..04`, `OFFL-01, 04, 09`, `HKV-01/02/05`, `OPS-01 / OPS-04`."""
    ids = []
    for m in ID_HEAD_RE.finditer(text):
        pre, num = m.group(1), int(m.group(2))
        ids.append("%s-%02d" % (pre, num))
        pos = m.end()
        while True:
            c = CONT_RE.match(text, pos)
            if not c:
                break
            sep, p2, n2 = c.group(1), c.group(2) or pre, int(c.group(3))
            if sep == ".." and p2 == pre and n2 > num:
                ids.extend("%s-%02d" % (pre, k) for k in range(num + 1, n2 + 1))
            else:
                ids.append("%s-%02d" % (p2, n2))
            pre, num, pos = p2, n2, c.end()
    seen, out = set(), []
    for x in ids:
        if (known is None or x in known) and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_validation(paths, known, known_stems):
    rows = []
    for path in paths:
        try:
            text = open(path, encoding="utf-8").read()
        except OSError as e:
            raise AuditError("cannot read VALIDATION file %s: %s" % (path, e))
        n_rows = 0
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if not s.startswith("|") or re.match(r"^\|[\s:|-]+\|?$", s):
                continue
            ids = expand_ids(s, known)
            if not ids:
                continue
            n_rows += 1
            files = {}
            for m in FILE_TEST_RE.finditer(s):
                filt = [t for t in m.group(2).split() if t != "--"]
                files.setdefault(m.group(1), []).append(filt)
            for m in FILE_PATH_RE.finditer(s):
                files.setdefault(m.group(1), []).append([])
            for m in BARE_FILE_RE.finditer(s):
                if m.group(1) in known_stems and m.group(1) not in files:
                    files.setdefault(m.group(1), []).append([])
            for m in re.finditer(r"`([a-z0-9_]+)`", s):
                if m.group(1) in known_stems and m.group(1) not in files:
                    files.setdefault(m.group(1), []).append([])
            rows.append({"path": path, "line": lineno, "ids": ids, "files": files, "text": s})
        if n_rows == 0:
            raise AuditError("unparseable VALIDATION file (no requirement rows): %s" % path)
    return rows


def row_maps(row, rid, test, fns_by_stem):
    if rid not in row["ids"]:
        return False
    if re.search(r"(?<![\w])%s(?![\w])" % re.escape(test["name"]), row["text"]):
        return True
    stem = test["stem"]
    if stem is None or stem not in row["files"]:
        return False
    occ = row["files"][stem]
    for filt in occ:
        if filt and any(f in test["fn"] for f in filt):
            return True
    if any(not f for f in occ):
        others = [f for f in fns_by_stem.get(stem, ()) if f != test["name"]]
        names_other = any(re.search(r"(?<![\w])%s(?![\w])" % re.escape(f), row["text"]) for f in others)
        any_filters = any(f for f in occ)
        return not names_other and not any_filters
    return False


def find_row(rows, rid, test, fns_by_stem):
    for r in rows:
        if row_maps(r, rid, test, fns_by_stem):
            return r
    return None


# ─── Runner ─────────────────────────────────────────────────────────────────


def features_for(crate, cuda):
    base = "cuda" if cuda else "cpu-only"
    return base + ",providers,test-fixtures" if crate == "crabinfer-core" else base


def target_args(t):
    if t["kind"] == "integration":
        return ["--test", t["stem"]]
    if t["kind"] == "bin":
        return ["--bin", "crabinfer"]
    return ["--lib"]


def cmd_for(t, cuda, lock=DEFAULT_LOCK, wait=LOCK_WAIT_S):
    cmd = ["cargo", "test", "-p", t["crate"], "--no-default-features", "--features",
           features_for(t["crate"], cuda)] + target_args(t)
    cmd += ["--", t["fn"], "--exact", "--show-output"]
    if cuda:
        cmd.append("--test-threads=1")
        cmd = ["flock", "-w", str(wait), lock] + cmd
    return cmd


RESULT_LINE = re.compile(r"^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored;", re.M)
PASS_LINE = re.compile(r"^test result: ok\. 1 passed; 0 failed; 0 ignored;", re.M)


def parse_result(out, rc=0, timed_out=False):
    if timed_out:
        return "fail"
    if rc != 0:
        return "fail"
    if re.search(r"^SKIPPED", out, re.M):
        return "skipped"
    results = RESULT_LINE.findall(out)
    if not results or re.search(r"^running 0 tests", out, re.M) and all(r[1] == "0" for r in results):
        return "not_run"
    if len(PASS_LINE.findall(out)) == 1 and len(results) == 1:
        return "pass"
    if all(r[1] == "0" and r[2] == "0" for r in results):
        return "not_run"
    return "fail"


def gpu_lock_busy(lock):
    """True when another process holds the GPU lock (flock -n -E 75 ... true -> 75)."""
    r = subprocess.run(["flock", "-n", "-E", "75", lock, "true"], capture_output=True)
    return r.returncode == 75


def gate_env():
    """Child env: CRABINFER_EXPECT_GATE from the 17-01-SUMMARY `GATE:` line when unset
    (ops_lifecycle_cuda reads it)."""
    env = dict(os.environ)
    if not env.get("CRABINFER_EXPECT_GATE"):
        p = PLANNING + "/phases/17-ops-ux/17-01-SUMMARY.md"
        try:
            m = re.search(r"^GATE: (A|B)\b", open(p, encoding="utf-8").read(), re.M)
        except OSError:
            m = None
        if m:
            env["CRABINFER_EXPECT_GATE"] = m.group(1)
    return env


def run_tests(repo, tests, cuda_enabled, lock, log=print):
    """Runs each unique test once; returns {key: {status, cmd, tail}}."""
    env = gate_env()
    results, uniq = {}, {}
    for t in tests:
        uniq.setdefault(test_key(t), t)
    order = sorted(uniq.values(), key=lambda t: (t["cuda"], t["crate"], t["stem"] or "", t["fn"]))
    # Pre-build each (crate, features) once so per-test timeouts measure the test, not the build.
    built = set()
    for t in order:
        if t["cuda"] and not cuda_enabled:
            continue
        key = (t["crate"], t["cuda"])
        if key in built:
            continue
        built.add(key)
        cmd = ["cargo", "test", "-p", t["crate"], "--no-default-features", "--features",
               features_for(t["crate"], t["cuda"]), "--tests", "--no-run"]
        if t["cuda"]:
            cmd = ["flock", "-w", str(LOCK_WAIT_S), lock] + cmd
        log("[audit] build: %s" % " ".join(cmd))
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=BUILD_TIMEOUT_S, env=env)
        if r.returncode != 0:
            log("[audit] build failed (tests of this crate will fail):\n" + "\n".join(r.stderr.splitlines()[-20:]))
    for idx, t in enumerate(order, 1):
        cmd = cmd_for(t, t["cuda"], lock)
        k = test_key(t)
        if t["cuda"] and not cuda_enabled:
            results[k] = {"status": "not_run", "cmd": " ".join(cmd), "tail": "CUDA test: run with --cuda"}
            continue
        t0 = time.time()
        timeout = TEST_TIMEOUT_S + (LOCK_WAIT_S if t["cuda"] else 0)
        try:
            r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=timeout, env=env)
            out, rc, to = r.stdout + "\n" + r.stderr, r.returncode, False
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            rc, to = -1, True
        status = parse_result(out, rc, to)
        dt = time.time() - t0
        tail = ""
        if status != "pass":
            if t["cuda"] and rc == 1 and dt >= LOCK_WAIT_S - 5 and "test result" not in out:
                tail = "fail (gpu lock timeout)"
            else:
                tail = "\n".join(out.strip().splitlines()[-20:])
        results[k] = {"status": status, "cmd": " ".join(cmd), "tail": tail, "seconds": round(dt, 1)}
        log("[audit] %d/%d %-8s %s::%s (%.1fs)" % (idx, len(order), status, t["file"], t["fn"], dt))
    return results


def test_key(t):
    return "%s|%s|%s|%s" % (t["crate"], t["kind"], t["stem"] or "", t["fn"])


# ─── Evidence and artifacts ─────────────────────────────────────────────────

VERDICT_ANY = re.compile(r"^(VERDICT|CODEX_SMOKE(\([^)]*\))?|AUTOFIT):")


def git(repo, *args):
    return subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True)


def check_evidence(repo, json_rel, doc_rel, verdict_re, partial_re=None):
    """Returns (ok: bool, partial: bool, detail: str)."""
    jp, dp = os.path.join(repo, json_rel), os.path.join(repo, doc_rel)
    try:
        ev = json.load(open(jp))
    except (OSError, ValueError) as e:
        return False, False, "%s: %s" % (json_rel, e)
    commit = ev.get("commit")
    if not commit or git(repo, "merge-base", "--is-ancestor", str(commit), "HEAD").returncode != 0:
        return False, False, "%s: commit %s is not an ancestor of HEAD" % (json_rel, commit)
    if ev.get("tree_clean") is not True:
        return False, False, "%s: tree_clean is not true" % json_rel
    try:
        doc = open(dp, encoding="utf-8").read()
    except OSError as e:
        return False, False, "%s: %s" % (doc_rel, e)
    b, e_ = "<!-- verdict:begin -->", "<!-- verdict:end -->"
    if doc.count(b) != 1 or doc.count(e_) != 1 or doc.index(b) > doc.index(e_):
        return False, False, "%s: missing or duplicate verdict block" % doc_rel
    block = doc.split(b, 1)[1].split(e_, 1)[0]
    vlines = [ln.strip() for ln in block.splitlines() if VERDICT_ANY.match(ln.strip())]
    if len(vlines) != 1:
        return False, False, "%s: verdict block holds %d verdict lines" % (doc_rel, len(vlines))
    line = vlines[0]
    if not re.search(verdict_re, line):
        return False, False, "%s: verdict `%s` does not match `%s`" % (doc_rel, line, verdict_re)
    if commit not in block:
        return False, False, "%s: verdict block does not name commit %s" % (doc_rel, commit[:12])
    jv = str(ev.get("verdict", ""))
    if ("PASS" in line) != jv.startswith("PASS"):
        return False, False, "%s: JSON verdict %r disagrees with doc `%s`" % (json_rel, jv, line)
    partial = bool(partial_re and re.search(partial_re, line))
    return True, partial, "%s @ %s: `%s`" % (doc_rel, commit[:12], line)


def summary_pending(phases_glob, plan):
    """True when the plan's SUMMARY is absent or says its human run is pending."""
    phase = plan.split("-")[0]
    hits = glob.glob(os.path.join(phases_glob.replace("1[1-7]", phase), "%s-SUMMARY.md" % plan))
    if not hits:
        return True, "%s-SUMMARY.md absent" % plan
    text = open(hits[0], encoding="utf-8").read()
    m = re.search(r"^.*pending.*(human|H100|paid).*$|^.*(human|H100|paid).*pending.*$", text, re.M | re.I)
    if m:
        return True, "%s-SUMMARY: %s" % (plan, m.group(0).strip()[:160])
    return False, "%s-SUMMARY present, not pending" % plan


def check_artifact(repo, cfg, rid, spec):
    """Returns (status, evidence, notes)."""
    kind = spec["kind"]
    if kind == "cmd":
        try:
            r = subprocess.run(spec["cmd"], cwd=repo, capture_output=True, text=True, timeout=600)
            ok = r.returncode == 0
            tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
        except (OSError, subprocess.TimeoutExpired) as e:
            ok, tail = False, [str(e)]
        return ("pass" if ok else "fail"), "%s: %s" % (spec["what"], "exit 0" if ok else "FAILED"), tail[0][:160]
    if kind == "files_and_absent":
        missing = [p for p in spec["files"] if not os.path.isfile(p if os.path.isabs(p) else os.path.join(repo, p))]
        hits = []
        d = os.path.join(repo, spec["absent"]["dir"])
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.endswith(".rs"):
                    p = os.path.join(root, fn)
                    if spec["absent"]["pattern"] in open(p, encoding="utf-8", errors="replace").read():
                        hits.append(os.path.relpath(p, repo))
        if missing or hits:
            return "fail", spec["what"], "missing: %s; still present in: %s" % (missing, hits)
        return "pass", spec["what"], ""
    if kind == "human":
        pending, why = summary_pending(cfg["phases_glob"], spec["plan"])
        if pending and rid in cfg["human_pending"]:
            return "human_pending", spec["what"], why
        doc = os.path.join(repo, spec["doc"])
        return ("pass" if os.path.isfile(doc) else "fail"), spec["what"], why
    if kind in ("verdict_doc", "headline_doc"):
        p = os.path.join(repo, spec["doc"])
        if not os.path.isfile(p):
            return "fail", "%s missing" % spec["doc"], ""
        text = open(p, encoding="utf-8").read()
        if kind == "headline_doc":
            miss = [r for r in spec["must"] if not re.search(r, text)]
            return ("fail" if miss else "pass"), spec["doc"], ("missing: %s" % miss if miss else "")
        vlines = [ln.strip() for ln in text.splitlines() if re.match(r"^Verdict:", ln.strip())]
        if not vlines:
            return "fail", "%s: no `Verdict:` line" % spec["doc"], ""
        last = vlines[-1]
        ev = "%s: `%s` (result of record)" % (spec["doc"], last)
        if re.search(spec["pass_re"], last):
            if spec.get("partial_re") and re.search(spec["partial_re"], last, re.I):
                return "partial", ev, "gate passed partially"
            return "pass", ev, ""
        return "fail", ev, ""
    raise AuditError("unknown artifact kind %r for %s" % (kind, rid))


# ─── Orphans ────────────────────────────────────────────────────────────────

FIELD_RE = re.compile(r"^\s*pub\s+([a-z_][a-z0-9_]*)\s*:", re.M)


def struct_fields(src, name):
    if src is None:
        return []
    m = re.search(r"\bstruct\s+%s\b[^{;]*\{" % re.escape(name), src)
    if not m:
        return []
    _, sk = lex_rust(src)
    end = match_close(sk, m.end() - 1)
    body = sk[m.end():end if end > 0 else len(sk)]
    # only depth-0 fields of this struct
    out, depth = [], 0
    for line in body.splitlines():
        if depth == 0:
            fm = FIELD_RE.match(line)
            if fm:
                out.append(fm.group(1))
        depth += line.count("{") + line.count("(") - line.count("}") - line.count(")")
        depth = max(depth, 0)
    return out


def orphan_scan(repo, cfg):
    orphans = []
    excl = cfg["orphan_exclude"]
    srcs = []
    for crate in glob.glob(os.path.join(repo, "crabinfer-*")):
        for root, dirs, files in os.walk(os.path.join(crate, "src")):
            for fn in files:
                if fn.endswith(".rs") and fn not in excl and not fn.endswith("_tests.rs") and fn != "tests.rs":
                    p = os.path.join(root, fn)
                    srcs.append((os.path.relpath(p, repo), open(p, encoding="utf-8", errors="replace").read()))
    stripped = []
    for rel, s in srcs:
        nc, _ = lex_rust(s)
        # drop #[cfg(test)] mod blocks
        nc = re.sub(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{", "\x00", nc)
        if "\x00" in nc:
            nc = nc.split("\x00")[0]
        stripped.append((rel, nc))
    new_server_fields = {}
    for rel, struct in cfg["orphan_structs"]:
        cur_path = os.path.join(repo, rel)
        cur = open(cur_path, encoding="utf-8").read() if os.path.isfile(cur_path) else None
        base = git(repo, "show", "%s:%s" % (cfg["base_ref"], rel))
        old = base.stdout if base.returncode == 0 else ""
        added = [f for f in struct_fields(cur, struct) if f not in set(struct_fields(old, struct))]
        for f in added:
            pat = re.compile(r"\.%s\b" % re.escape(f))
            readers = sorted({rel2 for rel2, nc in stripped if pat.search(nc)})
            if struct == "ServerConfig":
                new_server_fields[f] = readers
            elif f in new_server_fields:
                # A TOML field with a same-named ServerConfig field is read through it.
                readers = readers or new_server_fields[f]
            if not readers:
                orphans.append({"struct": struct, "file": rel, "field": f,
                                "excluded_reads": excluded_reads(repo, excl, pat)})
    return orphans


def excluded_reads(repo, excl, pat):
    """file:line of `.field` reads in the excluded files (outside #[cfg(test)] mods), so a
    reviewer can see whether config.rs hands the value on (e.g. into a core config)."""
    out = []
    for crate in sorted(glob.glob(os.path.join(repo, "crabinfer-*"))):
        for root, _, files in os.walk(os.path.join(crate, "src")):
            for fn in sorted(files):
                if fn not in excl:
                    continue
                p = os.path.join(root, fn)
                nc, _ = lex_rust(open(p, encoding="utf-8", errors="replace").read())
                cut = re.search(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{", nc)
                if cut:
                    nc = nc[:cut.start()]
                for i, line in enumerate(nc.splitlines(), 1):
                    if pat.search(line) and not re.search(r"\b(overrides|cli|self)\.", line):
                        out.append("%s:%d" % (os.path.relpath(p, repo), i))
    return out[:6]


# ─── Audit ──────────────────────────────────────────────────────────────────


def owning_phase(rid, trace, rows):
    plans = sorted({p for r in rows if rid in r["ids"] for p in re.findall(r"\b(1[1-7]-\d{2}b?)\b", r["text"])})
    phase = trace.get(rid, {}).get("phase", "?")
    return "Phase %s%s" % (phase, (" (" + ", ".join(plans[-3:]) + ")") if plans else "")


FOLLOW_UP = {
    "gap_no_test": "add an HTTP-level acceptance test (gap-closure plan in the owning phase)",
    "gap_no_http": "add an HTTP-level test; only core/unit tests carry the tag",
    "tag_unmapped": "add a VALIDATION.md row naming the test (or re-tag the row's test)",
    "no_observable_assert": "assert an observable effect (metric, status, text) in the test body",
    "not_run": "run the audit with --run (and --cuda for CUDA tests)",
    "skipped": "run where the test's precondition holds (GPU / model)",
    "fail": "fix the failing test or the feature",
    "evidence_invalid": "re-run the GPU check from a clean tree at a commit on HEAD's history",
    "partial": "accepted deferral (owner decision) or a gap-closure plan",
}


def audit(repo, requirements, validation_paths, cfg, run=False, cuda=False, lock=DEFAULT_LOCK,
          expect_ids=None, log=print):
    repo = os.path.abspath(repo)
    REPO_FOR_HELPERS[0] = repo
    reqs, trace = parse_requirements(requirements)
    if expect_ids is not None and len(reqs) != expect_ids:
        raise AuditError("%s yields %d requirement IDs, expected %d" % (requirements, len(reqs), expect_ids))
    known = {r["id"] for r in reqs}
    tests, tag_notes = scan_tags(repo, known)
    stems = {t["stem"] for t in tests if t["stem"]}
    for p in glob.glob(os.path.join(repo, "crabinfer-*", "tests", "*.rs")):
        stems.add(os.path.basename(p)[:-3])
    rows = parse_validation(validation_paths, known, stems)
    fns_by_stem = {}
    for t in tests:
        if t["stem"]:
            fns_by_stem.setdefault(t["stem"], set()).add(t["name"])
    for p in glob.glob(os.path.join(repo, "crabinfer-*", "tests", "*.rs")):
        s = os.path.basename(p)[:-3]
        fns_by_stem.setdefault(s, set()).update(
            re.findall(r"#\[\s*(?:[\w:]+::)?test\b[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)",
                       open(p, encoding="utf-8", errors="replace").read()))

    # Candidate tests: tagged, in a counted location for the ID's class.
    results = {}
    if run:
        cand = []
        for t in tests:
            if t["crate"] in HTTP_CRATES and t["kind"] == "integration" and t["ids"]:
                for rid in t["ids"]:
                    if cfg["classes"].get(rid) in ("a", "b") and find_row(rows, rid, t, fns_by_stem) \
                            and observable_assert_deep(t["body"], t["helpers"], t["name"]):
                        cand.append(t)
                        break
        results = run_tests(repo, cand, cuda, lock, log=log)

    out_rows = []
    for req in reqs:
        rid = req["id"]
        cls = cfg["classes"].get(rid, "a")
        row = {"id": rid, "class": cls, "status": None, "tests": [], "evidence": [], "notes": [],
               "owner": owning_phase(rid, trace, rows), "checked": req["checked"],
               "traceability": trace.get(rid, {}).get("status", "")}
        if cls == "c":
            st, ev, note = check_artifact(repo, cfg, rid, cfg["artifacts"][rid])
            row["status"], row["evidence"] = st, [ev]
            if note:
                row["notes"].append(note)
        else:
            tagged = [t for t in tests if rid in t["ids"]]
            counted_loc = [t for t in tagged if t["crate"] in HTTP_CRATES and t["kind"] == "integration"
                           and (cls == "a" or t["crate"] == "crabinfer-cli")]
            mapped, counted = [], []
            for t in counted_loc:
                r = find_row(rows, rid, t, fns_by_stem)
                rule = observable_assert_deep(t["body"], t["helpers"], t["name"])
                k = test_key(t)
                res = results.get(k, {"status": "not_run", "cmd": " ".join(cmd_for(t, t["cuda"], lock)), "tail": ""})
                tstatus = res["status"]
                if not r:
                    tstatus = "tag_unmapped"
                elif not rule:
                    tstatus = "no_observable_assert"
                entry = {"file": t["file"], "fn": t["fn"], "status": tstatus, "cmd": res["cmd"], "cuda": t["cuda"],
                         "validation_row": ("%s:%d" % (os.path.basename(r["path"]), r["line"])) if r else None,
                         "assert_rule": rule}
                if res.get("tail") and tstatus not in ("pass", "tag_unmapped", "no_observable_assert"):
                    entry["tail"] = res["tail"]
                row["tests"].append(entry)
                if r:
                    mapped.append(entry)
                    if rule:
                        counted.append(entry)
            if not tagged:
                st = "gap_no_test"
            elif not counted_loc:
                st = "gap_no_http"
            elif not mapped:
                st = "tag_unmapped"
            elif not counted:
                st = "no_observable_assert"
            else:
                sts = [e["status"] for e in counted]
                if "fail" in sts:
                    st = "fail"
                elif "pass" in sts:
                    st = "pass"
                elif "skipped" in sts:
                    st = "skipped"
                else:
                    st = "not_run"
            if tagged and not counted_loc:
                row["notes"].append("tagged only outside server/cli tests: %s"
                                    % ", ".join("%s::%s" % (t["file"], t["fn"]) for t in tagged))
            row["status"] = st
            # human_pending: only for the IDs listed, only after the 3060 part passed.
            if rid in cfg["human_pending"] and st == "pass":
                for plan in cfg["human_pending"][rid]:
                    pending, why = summary_pending(cfg["phases_glob"], plan)
                    if pending:
                        row["status"] = "human_pending"
                        row["notes"].append("H100/MiMo leg pending: %s" % why)
                        break
        # GPU evidence files.
        for spec in cfg["evidence"]:
            if rid in spec["ids"]:
                ok, partial, detail = check_evidence(repo, spec["json"], spec["doc"], spec["verdict_re"],
                                                     spec.get("partial_re"))
                row["evidence"].append(("ok: " if ok else "INVALID: ") + detail)
                if not ok and row["status"] in GREEN:
                    row["status"] = "evidence_invalid"
                if ok and partial:
                    row["notes"].append("gate B: OPS-02 partial (green, flagged)")
                    row["partial_flag"] = True
        if rid in cfg["owner_decisions"] and row["status"] not in GREEN:
            st, why = cfg["owner_decisions"][rid]
            row["status"] = st
            row["notes"].append(why)
        if row["status"] == "partial":
            row["partial_flag"] = True
        for p in cfg["pending_quiet_gpu"]:
            if rid in p["ids"]:
                row["notes"].append("pending quiet-GPU window (%s): %s" % (p["plan"], p["what"]))
        for p in cfg.get("pending_h100", []):
            if rid in p["ids"]:
                row["notes"].append("pending H100 (%s): %s" % (p["plan"], p["what"]))
        if row["status"] == "human_pending" and rid not in cfg["human_pending"]:
            row["status"] = "fail"
        out_rows.append(row)

    orphans = orphan_scan(repo, cfg)
    open_plans = find_open_plans(cfg)
    head = git(repo, "rev-parse", "HEAD").stdout.strip()
    return {
        "commit": head, "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "mode": "run+cuda" if run and cuda else ("run" if run else "dry"),
        "rows": out_rows, "orphans": orphans, "open_plans": open_plans,
        "pending_quiet_gpu": cfg["pending_quiet_gpu"], "pending_h100": cfg.get("pending_h100", []),
        "tag_notes": tag_notes,
        "validation_files": [os.path.basename(p) for p in validation_paths],
    }


def find_open_plans(cfg):
    out = []
    for d in sorted(glob.glob(cfg["phases_glob"])):
        for p in sorted(glob.glob(os.path.join(d, "*-PLAN.md"))):
            plan = os.path.basename(p)[:-len("-PLAN.md")]
            s = os.path.join(d, plan + "-SUMMARY.md")
            if not os.path.isfile(s):
                out.append({"plan": plan, "state": "no SUMMARY"})
                continue
            text = open(s, encoding="utf-8").read()
            st = re.search(r"^status:\s*(skipped|partial|blocked)\b.*$", text, re.M | re.I)
            m = re.search(r"^\s*tasks:\s*\"?([^\n\"]*pending[^\n\"]*)", text, re.M | re.I)
            h = re.search(r"^#+ .*(?:H100|human).*PENDING.*$|^#+ .*PENDING.*(?:H100|human).*$", text, re.M | re.I)
            if st:
                out.append({"plan": plan, "state": "status: " + st.group(1)})
            elif m:
                out.append({"plan": plan, "state": m.group(1).strip()})
            elif h:
                out.append({"plan": plan, "state": "SUMMARY heading: " + h.group(0).lstrip("# ").strip()})
    return out


def totals(data):
    rows = data["rows"]
    green = sum(r["status"] in GREEN for r in rows)
    gap = sum(r["status"] not in GREEN for r in rows)
    hp = sum(r["status"] == "human_pending" for r in rows)
    partial = sum(bool(r.get("partial_flag")) for r in rows)
    return "TOTALS: green=%d gap=%d human_pending=%d partial=%d" % (green, gap, hp, partial)


def render_report(data):
    rows = data["rows"]
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    L = ["# v1.1 Milestone Acceptance Audit", "",
         "- commit: `%s`" % data["commit"], "- date: %s" % data["date"], "- mode: %s" % data["mode"],
         "- requirement IDs: %d" % len(rows),
         "- status counts: %s" % ", ".join("%s=%d" % (k, counts[k]) for k in sorted(counts)), "",
         totals(data), "",
         "Green statuses: `pass`, `human_pending`. Class (a) runtime = HTTP-level test in crabinfer-server/tests "
         "or crabinfer-cli/tests; (b) CLI = crabinfer-cli/tests; (c) artifact = named doc / script check.", "",
         "## Per-requirement status", "",
         "| ID | class | status | tests (counted / tagged) | evidence | notes |", "|---|---|---|---|---|---|"]
    for r in rows:
        tagged = r["tests"]
        counted = [t for t in tagged if t["status"] not in ("tag_unmapped", "no_observable_assert")]
        npass = sum(t["status"] == "pass" for t in counted)
        tcell = "-" if r["class"] == "c" else "%d pass / %d counted / %d tagged" % (npass, len(counted), len(tagged))
        ev = "<br>".join(x.replace("|", "\\|") for x in r["evidence"]) or "-"
        notes = "<br>".join(x.replace("|", "\\|") for x in r["notes"]) or ""
        L.append("| %s | %s | %s | %s | %s | %s |" % (r["id"], r["class"], r["status"], tcell, ev, notes))
    L += ["", "## GAPS", ""]
    gaps = [r for r in rows if r["status"] not in GREEN]
    if not gaps:
        L.append("None.")
    else:
        L += ["| ID | status | owner (phase / plans) | follow-up |", "|---|---|---|---|"]
        for r in gaps:
            fu = FOLLOW_UP.get(r["status"], "")
            bad = [t for t in r["tests"] if t["status"] != "pass"]
            if r["status"] in ("tag_unmapped", "no_observable_assert", "fail", "skipped", "not_run") and bad:
                fu += " — " + ", ".join("`%s::%s` (%s)" % (os.path.basename(t["file"]), t["fn"], t["status"])
                                       for t in bad[:6])
                if len(bad) > 6:
                    fu += ", +%d more" % (len(bad) - 6)
            if r["status"] == "partial":
                fu = "; ".join(r["notes"][:1]) or fu
            L.append("| %s | %s | %s | %s |" % (r["id"], r["status"], r["owner"], fu.replace("|", "\\|")))
    L += ["", "## Flagged green (partial)", ""]
    flagged = [r for r in rows if r.get("partial_flag") and r["status"] in GREEN]
    L += ["- %s: %s" % (r["id"], "; ".join(r["notes"])) for r in flagged] or ["None."]
    L += ["", "## PENDING (quiet-GPU window; not run by this audit, do not fail it)", ""]
    L += ["- %s (%s): %s" % (", ".join(p["ids"]), p["plan"], p["what"]) for p in data["pending_quiet_gpu"]] or ["None."]
    L += ["", "## PENDING (H100, human-gated)", ""]
    L += ["- %s (%s): %s" % (", ".join(p["ids"]), p["plan"], p["what"]) for p in data.get("pending_h100", [])] or ["None."]
    L += ["", "## Open cross-phase plans", ""]
    L += ["- %s: %s" % (p["plan"], p["state"]) for p in data["open_plans"]] or ["None."]
    L += ["", "## ORPHANS (informational; never change the exit code)", "",
          "v1.1 fields of ServerConfig / CrabInferConfig not read outside config.rs, main.rs, cmd_serve.rs "
          "and tests (a TOML field counts as read when the same-named ServerConfig field is read).", ""]
    L += ["- `%s.%s` (%s)%s" % (o["struct"], o["field"], o["file"],
                                 ("; reads only in excluded files: " + ", ".join(o["excluded_reads"]))
                                 if o.get("excluded_reads") else "; no reads anywhere")
          for o in data["orphans"]] or ["None."]
    if data["tag_notes"]:
        L += ["", "## Tag notes", ""] + ["- %s" % n for n in data["tag_notes"]]
    L += ["", "## Test detail", ""]
    for r in rows:
        for t in r["tests"]:
            line = "- %s `%s::%s` -> %s" % (r["id"], t["file"], t["fn"], t["status"])
            if t.get("validation_row"):
                line += " (row %s)" % t["validation_row"]
            L.append(line)
            if t.get("tail") and t["status"] in ("fail",):
                L.append("  ```\n  " + "\n  ".join(t["tail"].splitlines()[-8:]) + "\n  ```")
    return "\n".join(L) + "\n"


def exit_code(data):
    return 0 if all(r["status"] in GREEN for r in data["rows"]) else 1


# ─── Self-test ──────────────────────────────────────────────────────────────


def _w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _git(repo, *a):
    r = subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
                       + list(a), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def self_test():
    checks = []

    def ok(cond, what):
        checks.append(what)
        if not cond:
            raise AssertionError("self-test failed: " + what)

    tmp = tempfile.mkdtemp(prefix="milestone-audit-selftest.")
    try:
        repo = os.path.join(tmp, "repo")
        os.makedirs(repo)
        _git(repo, "init", "-q", "-b", "main")
        _w(os.path.join(repo, "crabinfer-server/src/lib.rs"), "pub struct ServerConfig {\n    pub port: u16,\n}\n")
        _w(os.path.join(repo, "crabinfer-server/src/config.rs"), "pub struct CrabInferConfig {\n    pub port: u16,\n}\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base")
        base_commit = _git(repo, "rev-parse", "HEAD")
        _git(repo, "checkout", "-q", "-b", "v11")
        # v1.1 fields: `lazy` read in lib.rs (not an orphan); `idle_x` read only in main.rs (orphan).
        _w(os.path.join(repo, "crabinfer-server/src/lib.rs"),
           "pub struct ServerConfig {\n    pub port: u16,\n    pub lazy: bool,\n    pub idle_x: u64,\n}\n"
           "fn f(c: &ServerConfig) -> bool { c.lazy }\n")
        _w(os.path.join(repo, "crabinfer-server/src/main.rs"), "fn main() { let _ = cfg.idle_x; }\n")
        _w(os.path.join(repo, "crabinfer-server/src/config.rs"),
           "pub struct CrabInferConfig {\n    pub port: u16,\n    pub lazy: Option<bool>,\n    pub toml_only: u8,\n}\n"
           "fn r(c: &CrabInferConfig) { let _ = c.toml_only; }\n")
        server_tests = r'''use x::y;

// covers: AAA-01
#[tokio::test]
async fn http_ok() {
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

// covers: AAA-01
#[tokio::test]
async fn http_no_assert() {
    let _ = app.oneshot(req).await;
    let s = "}{ not a brace";
    if true { let _ = 'x'; }
    // assert_eq!(resp.status(), StatusCode::OK);
}

// covers: AAA-01
#[test]
fn untracked_fn() {
    assert!(body.contains("x"));
}

// covers: BBB-01
#[cfg(feature = "cuda")]
#[ignore = "gpu"]
#[test]
fn stacked_three() {
    let m = metrics_text();
}

// covers: CCC-01
#[test]


fn too_far() {}

async fn checks_status(x: u8) {
    let r = get(x).await;
    assert_eq!(r.status(), StatusCode::OK);
}

fn quiet_helper() {
    let _ = 1;
}

// covers: AAA-01
#[tokio::test]
async fn via_helper() {
    checks_status(1).await;
}

// covers: AAA-01
#[tokio::test]
async fn via_quiet_helper() {
    quiet_helper();
}

// covers: CCC-01
#[test]
fn nested_ok() {
    let raw = r#"{ "a": "}" }"#;
    for i in 0..3 { if i > 1 { let v = vec![1]; } }
    assert_eq!(out.text, "hello");
}
'''
        _w(os.path.join(repo, "crabinfer-server/tests/fake_e2e.rs"), server_tests)
        _w(os.path.join(repo, "crabinfer-core/src/thing.rs"),
           "#[cfg(test)]\nmod tests {\n    // covers: DDD-01\n    #[test]\n    fn core_only() { assert_eq!(a.status, 1); }\n}\n")
        _w(os.path.join(repo, "docs/v/ev.json"), "{}")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "v1.1")
        head = _git(repo, "rev-parse", "HEAD")

        req = os.path.join(tmp, "REQUIREMENTS.md")
        _w(req, "## v1.1\n- [x] **AAA-01**: http thing\n- [ ] **BBB-01**: cuda thing\n"
                "- [x] **DDD-01**: core only\n- [ ] **EEE-01**: no test\n\n## Traceability\n"
                "| Requirement | Phase | Status |\n|---|---|---|\n| AAA-01 | Phase 11 | Complete |\n")
        val = os.path.join(tmp, "phases", "11-x", "11-VALIDATION.md")
        _w(val, "| Req | What | Cmd |\n|---|---|---|\n"
                "| AAA-01 | http | `cargo test -p crabinfer-server --test fake_e2e -- http_ok http_no_assert via_` |\n"
                "| BBB-01..02 | cuda file-level | `--test fake_e2e` |\n"
                "| CCC-01 | names other fn | `--test fake_e2e` and `stacked_three` |\n"
                "| DDD-01 | core | `--lib thing` |\n")
        cfg = default_config()
        cfg.update({"classes": {"AAA-01": "a", "BBB-01": "a", "DDD-01": "a", "EEE-01": "a", "CCC-01": "a"},
                    "evidence": [], "artifacts": {}, "human_pending": {"FOUND-06": ["11-07"]},
                    "owner_decisions": {}, "pending_quiet_gpu": [], "phases_glob": os.path.join(tmp, "phases", "1[1-7]-*")})

        # parse
        reqs, trace = parse_requirements(req)
        ok([r["id"] for r in reqs] == ["AAA-01", "BBB-01", "DDD-01", "EEE-01"], "parse: 4 IDs, checked + unchecked")
        ok(reqs[1]["checked"] is False and reqs[0]["checked"] is True, "parse: checkbox state")
        ok(trace["AAA-01"]["phase"] == "11", "parse: traceability phase")

        # tags
        known = {"AAA-01", "BBB-01", "CCC-01", "DDD-01", "EEE-01"}
        tests, notes = scan_tags(repo, known)
        names = {t["name"]: t for t in tests}
        ok("http_ok" in names and "http_no_assert" in names, "tags: above async fn")
        ok("stacked_three" in names and names["stacked_three"]["cuda"], "tags: 3 stacked attributes, cuda attr")
        ok("too_far" not in names and any("not attached" in n for n in notes), "tags: tag 5 lines above not attached")
        ok("nested_ok" in names, "tags: plain fn")
        ok(names["core_only"]["kind"] == "lib" and names["core_only"]["fn"] == "thing::tests::core_only",
           "tags: core lib test path")

        # assertion + brace matching
        ok(observable_assert(names["http_ok"]["body"]) is not None, "assert: status assert counts")
        ok(observable_assert(names["http_no_assert"]["body"]) is None, "assert: oneshot only -> none (comment stripped)")
        ok(names["http_no_assert"]["body"].rstrip().endswith("}") and "not a brace" in names["http_no_assert"]["body"],
           "brace: braces inside string literal")
        ok("assert_eq!(out.text" in names["nested_ok"]["body"], "brace: nested blocks + raw string")
        ok(observable_assert(names["nested_ok"]["body"]) is not None, "assert: output-text assert counts")
        ok(observable_assert("{ assert!(x.contains(\"y\")); }") is not None, "assert: contains")
        ok(observable_assert("{ assert_eq!(\n  resp\n  .status(),\n  200); }") is not None, "assert: multi-line assert")
        ok(observable_assert("{ let n = 1; assert!(n > 0); }") is None, "assert: bare numeric assert does not count")
        ok(observable_assert_deep(names["via_helper"]["body"], names["via_helper"]["helpers"], "via_helper")
           is not None, "assert: same-file helper with a status assert counts")
        ok(observable_assert_deep(names["via_quiet_helper"]["body"], names["via_quiet_helper"]["helpers"],
                                  "via_quiet_helper") is None, "assert: helper without an assert does not count")

        # cross-check
        stems = {"fake_e2e"}
        rows = parse_validation([val], known, stems)
        ok(rows[1]["ids"] == ["BBB-01"], "validation: range expansion filtered to known IDs")
        ok(expand_ids("| OFFL-01, 04, 09 | MOE-01..03 | HKV-01/02 |", None)
           == ["OFFL-01", "OFFL-04", "OFFL-09", "MOE-01", "MOE-02", "MOE-03", "HKV-01", "HKV-02"], "validation: id lists")
        fbs = {"fake_e2e": {"http_ok", "http_no_assert", "untracked_fn", "stacked_three", "nested_ok"}}
        ok(find_row(rows, "AAA-01", names["http_ok"], fbs) is not None, "cross-check: (ID, fn) in a row counts")
        ok(find_row(rows, "AAA-01", names["untracked_fn"], fbs) is None, "cross-check: no row -> unmapped")
        ok(find_row(rows, "BBB-01", names["stacked_three"], fbs) is not None, "cross-check: file-only row counts")
        ok(find_row(rows, "CCC-01", names["nested_ok"], fbs) is None,
           "cross-check: row naming the file and another fn does not count")
        bad_val = os.path.join(tmp, "bad-VALIDATION.md")
        _w(bad_val, "no table here\n")
        try:
            parse_validation([bad_val], known, stems)
            ok(False, "validation: unparseable file raises")
        except AuditError:
            ok(True, "validation: unparseable file raises")

        # parse_result
        ok(parse_result("running 1 test\ntest x ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 0.1s\n") == "pass", "parse_result: pass")
        ok(parse_result("running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n") == "not_run", "parse_result: running 0 -> not_run")
        ok(parse_result("running 1 test\n---- x stdout ----\nSKIPPED: no gpu\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n") == "skipped", "parse_result: SKIPPED -> skipped")
        ok(parse_result("test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured\n") == "fail", "parse_result: 2 passed -> fail")
        ok(parse_result("running 1 test\ntest result: ok. 0 passed; 0 failed; 1 ignored; 0 measured\n") in ("not_run", "fail"), "parse_result: ignored is not pass")
        ok(parse_result("test x ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored;\n", rc=101) == "fail", "parse_result: FAILED")
        ok(parse_result("", rc=0, timed_out=True) == "fail", "parse_result: timeout")

        # cmd_for / flock
        c = cmd_for(names["stacked_three"], True, "/tmp/x.lock")
        ok(c[:5] == ["flock", "-w", str(LOCK_WAIT_S), "/tmp/x.lock", "cargo"], "flock: cuda prefix")
        ok("--test-threads=1" in c[c.index("--"):], "flock: --test-threads=1 after --")
        for t in tests:
            for cu in (False, True):
                cc = cmd_for(t, cu)
                tail = cc[cc.index("--"):]
                ok("--exact" in tail and "--show-output" in tail, "cmd: --exact/--show-output after --")
                ok(("flock" in cc) == cu, "cmd: flock only for CUDA")
        ok(cmd_for(names["core_only"], False)[cmd_for(names["core_only"], False).index("--features") + 1]
           == "cpu-only,providers,test-fixtures", "cmd: core features")
        lockp = os.path.join(tmp, "gpu.lock")
        holder = subprocess.Popen(["flock", lockp, "sleep", "30"], start_new_session=True)
        try:
            for _ in range(50):
                if gpu_lock_busy(lockp):
                    break
                time.sleep(0.1)
            r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--repo", repo, "--requirements", req,
                                "--validation-glob", val, "--cuda", "--gpu-lock", lockp],
                               capture_output=True, text=True)
            ok(r.returncode == 2 and "GPU lock busy" in r.stderr, "flock: busy lock at startup -> exit 2")
        finally:
            os.killpg(holder.pid, 9)
            holder.wait()
        ok(not gpu_lock_busy(lockp), "flock: free lock probe")

        # evidence
        evd = os.path.join(repo, "docs/v")
        def write_ev(commit, clean, verdict, block_line, name="e"):
            _w(os.path.join(evd, name + ".json"), json.dumps({"commit": commit, "tree_clean": clean, "verdict": verdict}))
            _w(os.path.join(evd, name + ".md"), "# x\n<!-- verdict:begin -->\n- commit: `%s`\n\n%s\n<!-- verdict:end -->\n"
               % (commit, block_line) if block_line is not None else "# no block\n")
        vre = r"^VERDICT: PASS \(gate (A|B, OPS-02 partial)\)$"
        write_ev(base_commit, True, "PASS", "VERDICT: PASS (gate A)")
        r = check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre, "gate B")
        ok(r[0] and not r[1], "evidence: valid")
        write_ev(base_commit, True, "PASS", "VERDICT: PASS (gate B, OPS-02 partial)")
        r = check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre, "gate B")
        ok(r[0] and r[1], "evidence: gate B ok + partial")
        write_ev("0" * 40, True, "PASS", "VERDICT: PASS (gate A)")
        ok(not check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre)[0], "evidence: non-ancestor commit")
        write_ev(base_commit, False, "PASS", "VERDICT: PASS (gate A)")
        ok(not check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre)[0], "evidence: tree_clean false")
        write_ev(base_commit, True, "FAIL", "VERDICT: FAIL (x)")
        ok(not check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre)[0], "evidence: verdict mismatch")
        write_ev(base_commit, True, "FAIL", "VERDICT: PASS (gate A)")
        ok(not check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre)[0], "evidence: JSON vs doc mismatch")
        write_ev(base_commit, True, "PASS", None)
        ok(not check_evidence(repo, "docs/v/e.json", "docs/v/e.md", vre)[0], "evidence: missing verdict block")

        # human_pending
        cfg_h = dict(cfg)
        st = check_artifact(repo, cfg_h, "FOUND-06", {"kind": "human", "plan": "11-07", "doc": "docs/none.md", "what": "h"})
        ok(st[0] == "human_pending", "human_pending: FOUND-06 with no 11-07 SUMMARY")
        _w(os.path.join(tmp, "phases", "11-x", "11-07-SUMMARY.md"), "---\ntasks: 2/2\n---\ndone\n")
        st = check_artifact(repo, cfg_h, "FOUND-06", {"kind": "human", "plan": "11-07", "doc": "docs/none.md", "what": "h"})
        ok(st[0] == "fail", "human_pending: SUMMARY done but no doc -> fail")
        os.remove(os.path.join(tmp, "phases", "11-x", "11-07-SUMMARY.md"))
        cfg_ops = dict(cfg)
        cfg_ops["human_pending"] = {"OPS-01": ["11-07"]}
        st = check_artifact(repo, cfg_ops, "X", {"kind": "human", "plan": "11-07", "doc": "d", "what": "h"})
        ok(st[0] != "human_pending", "human_pending: an ID outside the allowed list never is")

        # full audit (dry) + statuses + orphans + exit codes
        cfg["classes"]["EEE-01"] = "a"
        data = audit(repo, req, [val], cfg, expect_ids=4, log=lambda *_: None)
        by = {r["id"]: r for r in data["rows"]}
        ok(sorted(by) == ["AAA-01", "BBB-01", "DDD-01", "EEE-01"] and len(data["rows"]) == 4, "report: 4 rows once each")
        ok(by["EEE-01"]["status"] == "gap_no_test", "classes: no test -> gap_no_test")
        ok(by["DDD-01"]["status"] == "gap_no_http", "classes: core lib only -> gap_no_http")
        ok(by["AAA-01"]["status"] == "not_run", "dry: mapped tests not_run")
        ok(by["BBB-01"]["status"] == "no_observable_assert" or by["BBB-01"]["status"] == "not_run",
           "dry: cuda file-row")
        st_tests = {t["fn"]: t["status"] for t in by["AAA-01"]["tests"]}
        ok(st_tests["untracked_fn"] == "tag_unmapped" and st_tests["http_no_assert"] == "no_observable_assert",
           "statuses: tag_unmapped / no_observable_assert per test")
        orph = {(o["struct"], o["field"]) for o in data["orphans"]}
        ok(("ServerConfig", "idle_x") in orph, "orphans: field read only in main.rs listed")
        ok(("ServerConfig", "lazy") not in orph and ("CrabInferConfig", "lazy") not in orph,
           "orphans: field read in lib.rs (and same-named TOML field) not listed")
        ok(("CrabInferConfig", "toml_only") in orph, "orphans: TOML field read only in config.rs listed")
        ok(exit_code(data) == 1, "exit: non-green -> 1")
        data_green = {"rows": [{"status": "pass"}, {"status": "human_pending"}], "orphans": [{"x": 1}]}
        ok(exit_code(data_green) == 0, "exit: all green -> 0 (orphans do not change it)")
        rep = render_report(data)
        ok(rep.count("| AAA-01 |") >= 1 and "TOTALS: " in rep and "## GAPS" in rep and "## ORPHANS" in rep,
           "report: sections")
        try:
            audit(repo, req, [val], cfg, expect_ids=47, log=lambda *_: None)
            ok(False, "exit: --expect-ids mismatch raises")
        except AuditError:
            ok(True, "exit: --expect-ids mismatch raises")
        try:
            audit(repo, os.path.join(tmp, "missing.md"), [val], cfg, log=lambda *_: None)
            ok(False, "exit: missing REQUIREMENTS raises")
        except AuditError:
            ok(True, "exit: missing REQUIREMENTS raises")
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--repo", repo, "--requirements",
                            os.path.join(tmp, "missing.md"), "--validation-glob", val], capture_output=True, text=True)
        ok(r.returncode == 2, "exit: CLI missing REQUIREMENTS -> 2")
        ok(head != base_commit, "fake git history")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("milestone_audit self-test: PASS (%d checks)" % len(checks))
    return 0


# ─── CLI ────────────────────────────────────────────────────────────────────


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--requirements", default=DEFAULT_REQUIREMENTS)
    ap.add_argument("--validation-glob", default=DEFAULT_VALIDATION_GLOB)
    ap.add_argument("--expect-ids", type=int)
    ap.add_argument("--gpu-lock", default=DEFAULT_LOCK)
    ap.add_argument("--run", action="store_true", help="run every candidate test (--exact)")
    ap.add_argument("--cuda", action="store_true", help="also run CUDA tests (each under flock -w)")
    ap.add_argument("--report")
    ap.add_argument("--json")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.cuda and gpu_lock_busy(a.gpu_lock):
        print("GPU lock busy: do not wrap milestone_audit.py in flock (or wait for the other GPU job)",
              file=sys.stderr)
        return 2
    try:
        paths = sorted(glob.glob(a.validation_glob))
        if not paths:
            raise AuditError("no VALIDATION files match %s" % a.validation_glob)
        data = audit(a.repo, a.requirements, paths, default_config() if a.repo else None, run=a.run, cuda=a.cuda,
                     lock=a.gpu_lock, expect_ids=a.expect_ids,
                     log=lambda m: print(m, file=sys.stderr, flush=True))
    except AuditError as e:
        print("milestone_audit: %s" % e, file=sys.stderr)
        return 2
    rep = render_report(data)
    if a.report:
        with open(a.report, "w") as f:
            f.write(rep)
    if a.json:
        slim = json.loads(json.dumps(data))
        with open(a.json, "w") as f:
            json.dump(slim, f, indent=2)
            f.write("\n")
    print(totals(data))
    return exit_code(data)


if __name__ == "__main__":
    sys.exit(main())
