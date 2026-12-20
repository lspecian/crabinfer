#!/usr/bin/env python3
"""Turn raw Codex CLI captures into synthetic, leak-checked fixtures (17-03).

Usage:
  python3 -I scripts/redact_codex_capture.py <capture_dir> <out_first.json> <out_tool_output.json>
  python3 -I scripts/redact_codex_capture.py --self-test

<capture_dir> holds the files written by scripts/codex_capture_stub.py
({method, path, headers, body}). The script picks the first POST /v1/responses
body and the first one with a function_call_output item, and writes redacted
copies.

Redaction uses a whitelist. Structure is kept: keys, item order, item and tool
types, roles, tool names, JSON-schema property names/types/required/enum, and
the shell command "ls" the stub asked for. Every other string becomes synthetic
filler of similar length (capped at FILLER_CAP chars). That covers instructions,
message text, environment context, descriptions, tool output and free argument
values. Leading/trailing XML-ish wrapper tags such as <environment_context> are
kept so the shape stays recognisable. Ids, call ids, prompt_cache_key and
client_metadata values become synthetic values, with call ids mapped
consistently across items.

After writing, a leak check runs over both outputs and the script exits 1 on
any hit: home/tmp paths, the username, the hostname, any "sk-" other than the
dummy key, "openai", e-mail-like strings and UUIDs. A failing output is deleted
so it can't be committed by mistake.

It also prints an inventory (top-level keys, item types, tool kinds) for the
SUMMARY.
"""

import getpass
import json
import os
import re
import socket
import sys

FILLER_CAP = 1200
DUMMY_KEY = "sk-crabinfer-test-dummy"

# String values under these keys are structural and kept verbatim.
KEEP_KEYS = {
    "type", "role", "name", "model", "tool_choice", "status", "effort", "summary",
    "verbosity", "syntax", "service_tier", "truncation", "phase",
}
# Lists of strings under these keys are structural.
KEEP_LIST_KEYS = {"required", "enum", "include"}
# Keys whose string values get synthetic ids.
ID_KEYS = {"id", "call_id", "item_id", "previous_response_id"}
# Shell argument keys whose value "ls" (the stub's own command) is kept.
COMMAND_KEYS = {"cmd", "command"}

FILLERS = {
    "developer": "Synthetic instruction text. ",
    "system": "Synthetic instruction text. ",
    "user": "Synthetic user text. ",
    "assistant": "Synthetic assistant text. ",
    "description": "Synthetic description. ",
    "output": "Synthetic tool output. ",
    "default": "Synthetic text. ",
}

TAG_RE = re.compile(r"^<([a-z_]{1,40})>")


def filler(orig, kind="default"):
    phrase = FILLERS.get(kind, FILLERS["default"])
    n = max(8, min(len(orig), FILLER_CAP))
    return (phrase * (n // len(phrase) + 1))[:n].rstrip() or phrase.strip()


def filler_text(orig, kind):
    """Filler that keeps a wrapping <tag>...</tag> if the original had one."""
    m = TAG_RE.match(orig)
    if m:
        tag = m.group(1)
        close = f"</{tag}>"
        body = filler(orig, kind)
        if orig.rstrip().endswith(close):
            return f"<{tag}>{body}{close}"
        return f"<{tag}>{body}"
    return filler(orig, kind)


class Redactor:
    def __init__(self):
        self.ids = {}
        self.counters = {}

    def synth_id(self, value):
        if value in self.ids:
            return self.ids[value]
        prefix = value.split("_", 1)[0] if "_" in value and len(value.split("_", 1)[0]) <= 5 else "id"
        if not re.fullmatch(r"[a-z]{1,5}", prefix):
            prefix = "id"
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        new = f"{prefix}_synthetic_{self.counters[prefix]:04d}"
        self.ids[value] = new
        return new

    def arguments(self, s):
        try:
            args = json.loads(s)
        except (json.JSONDecodeError, TypeError):
            return filler(s or "", "default")
        if not isinstance(args, dict):
            return json.dumps(filler(json.dumps(args)))
        out = {}
        for k, v in args.items():
            if k in COMMAND_KEYS and v in ("ls", ["ls"]):
                out[k] = v
            else:
                out[k] = self.generic(v, k, "default")
        return json.dumps(out)

    def generic(self, v, key=None, kind="default"):
        """Redact arbitrary JSON; `key` is the key the value sits under."""
        if isinstance(v, dict):
            return {k: self.value_for(k, x, kind) for k, x in v.items()}
        if isinstance(v, list):
            if key in KEEP_LIST_KEYS:
                return [x if not isinstance(x, str) else x for x in v] if all(
                    isinstance(x, (str, int, float, bool)) or x is None for x in v
                ) else [self.generic(x, None, kind) for x in v]
            return [self.generic(x, None, kind) for x in v]
        if isinstance(v, str):
            if key in KEEP_KEYS:
                return v
            if key in ID_KEYS:
                return self.synth_id(v)
            return filler_text(v, kind)
        return v  # numbers, bools, null

    def value_for(self, k, x, kind):
        if k == "description" and isinstance(x, str):
            return filler(x, "description")
        if k == "properties" and isinstance(x, dict):
            # property names are schema structure; recurse into each schema
            return {pk: self.generic(pv, None, kind) for pk, pv in x.items()}
        return self.generic(x, k, kind)

    def item(self, it):
        if not isinstance(it, dict):
            return self.generic(it)
        ty = it.get("type")
        role = it.get("role")
        out = {}
        for k, v in it.items():
            if k == "content":
                kind = role if role in FILLERS else "default"
                if isinstance(v, str):
                    out[k] = filler_text(v, kind)
                else:
                    out[k] = [self.generic(p, None, kind) for p in v] if isinstance(v, list) else self.generic(v)
            elif k == "arguments" and isinstance(v, str):
                out[k] = self.arguments(v)
            elif k == "input" and ty == "custom_tool_call" and isinstance(v, str):
                out[k] = filler(v, "default")
            elif k == "output":
                out[k] = filler(v, "output") if isinstance(v, str) else self.generic(v, None, "output")
            elif k == "encrypted_content" and isinstance(v, str):
                out[k] = "synthetic-encrypted-content"
            else:
                out[k] = self.generic(v, k)
        return out

    def body(self, b):
        out = {}
        for k, v in b.items():
            if k == "input":
                out[k] = [self.item(i) for i in v] if isinstance(v, list) else filler(v, "user")
            elif k == "instructions" and isinstance(v, str):
                out[k] = filler(v, "developer")
            elif k == "tools":
                out[k] = [self.generic(t) for t in v] if isinstance(v, list) else v
            elif k == "prompt_cache_key" and isinstance(v, str):
                out[k] = "synthetic-prompt-cache-key"
            elif k == "client_metadata" and isinstance(v, dict):
                out[k] = {mk: "synthetic" for mk in v}
            elif k == "model":
                out[k] = "crabinfer-stub"
            else:
                out[k] = self.generic(v, k)
        return out


# ─── Leak check ─────────────────────────────────────────────────────────────


def leak_patterns():
    pats = [
        ("home path", re.compile(r"/home/")),
        ("tmp path", re.compile(r"/tmp/|/var/tmp")),
        ("root path", re.compile(r"/root\b")),
        ("openai", re.compile(r"openai", re.I)),
        ("email-like", re.compile(r"[A-Za-z0-9._%+-]*@[A-Za-z0-9-]+\.[A-Za-z]{2,}")),
        ("uuid", re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)),
        ("sk- key", re.compile(r"sk-(?!crabinfer-test-dummy)")),
    ]
    user = getpass.getuser()
    if user:
        pats.append(("username", re.compile(re.escape(user), re.I)))
    host = socket.gethostname()
    if host:
        pats.append(("hostname", re.compile(re.escape(host), re.I)))
    home = os.path.expanduser("~")
    if home and home != "/":
        pats.append(("home dir", re.compile(re.escape(home))))
    return pats


def leak_check(text):
    return [(name, m.group(0)) for name, p in leak_patterns() for m in [p.search(text)] if m]


# ─── Inventory ──────────────────────────────────────────────────────────────


def tool_inventory(tools, prefix=""):
    out = []
    for t in tools or []:
        kind = t.get("type")
        name = t.get("name")
        out.append(f"{prefix}{kind}:{name}" if name else f"{prefix}{kind}")
        if kind == "namespace":
            out += tool_inventory(t.get("tools"), prefix=f"{prefix}{name}/")
    return out


def inventory(label, body):
    items = body.get("input") if isinstance(body.get("input"), list) else []
    lines = [f"[{label}]"]
    lines.append("  top-level keys: " + ", ".join(sorted(body.keys())))
    lines.append("  instructions field: " + ("present" if "instructions" in body else "absent"))
    lines.append(
        "  item sequence: "
        + ", ".join(f"{i.get('type', '<none>')}" + (f"/{i['role']}" if i.get("role") else "") for i in items)
    )
    lines.append("  item types: " + ", ".join(sorted({str(i.get("type")) for i in items})))
    lines.append("  tool kinds: " + ", ".join(sorted({str(t.get("type")) for t in body.get("tools") or []})))
    lines.append("  tools: " + ", ".join(tool_inventory(body.get("tools"))))
    return "\n".join(lines)


# ─── Main ───────────────────────────────────────────────────────────────────


def load_captures(capture_dir):
    recs = []
    for f in sorted(os.listdir(capture_dir)):
        if f.endswith(".json"):
            with open(os.path.join(capture_dir, f)) as fh:
                recs.append(json.load(fh))
    return recs


def has_fco(body):
    return isinstance(body.get("input"), list) and any(
        isinstance(i, dict) and i.get("type") == "function_call_output" for i in body["input"]
    )


def run(capture_dir, out_first, out_tool):
    recs = load_captures(capture_dir)
    paths = sorted({f"{r.get('method')} {r.get('path')}" for r in recs})
    print("paths called: " + ", ".join(paths))
    bodies = [
        r["body"]
        for r in recs
        if r.get("method") == "POST" and (r.get("path") or "").split("?")[0] == "/v1/responses" and isinstance(r.get("body"), dict)
    ]
    if not bodies:
        print("redact: no POST /v1/responses body captured", file=sys.stderr)
        return 1
    first = bodies[0]
    tool = next((b for b in bodies if has_fco(b)), None)
    if tool is None:
        print("redact: no request with a function_call_output item captured", file=sys.stderr)
        return 1
    # One redactor so ids map consistently across both fixtures.
    red = Redactor()
    outs = [(out_first, red.body(first), "first turn"), (out_tool, red.body(tool), "after tool call")]
    rc = 0
    for path, body, label in outs:
        text = json.dumps(body, indent=2, ensure_ascii=True) + "\n"
        hits = leak_check(text)
        if hits:
            print(f"LEAK CHECK FAILED for {label}: {hits}", file=sys.stderr)
            rc = 1
            continue
        with open(path, "w") as fh:
            fh.write(text)
        print(inventory(label, body))
    if rc:
        for path, _, _ in outs:
            if os.path.exists(path):
                os.unlink(path)
    else:
        print("leak check: PASS")
    return rc


def self_test():
    import tempfile

    d = tempfile.mkdtemp(prefix="codex-redact-selftest-")
    uuid = "01a28d2b-ff67-7fe3-b657-be782b8f285a"
    home = os.path.expanduser("~")
    base = {
        "model": "real-model",
        "stream": True,
        "input": [
            {"type": "message", "role": "developer", "id": "m1",
             "content": [{"type": "input_text", "text": "secret instructions " + home}]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "<environment_context>\n<cwd>" + home + "/x</cwd>\n</environment_context>"}]},
        ],
        "tools": [{"type": "function", "name": "exec_command", "description": "runs " + home,
                   "strict": False, "parameters": {"type": "object", "properties": {
                       "cmd": {"type": "string", "description": "the command"},
                       "mode": {"type": "string", "enum": ["a", "b"], "default": home}},
                       "required": ["cmd"]}}],
        "prompt_cache_key": uuid,
        "client_metadata": {"x-codex-installation-id": uuid},
    }
    second = json.loads(json.dumps(base))
    second["input"] += [
        {"type": "function_call", "id": "fc_1", "name": "exec_command",
         "arguments": json.dumps({"cmd": "ls", "workdir": home}), "call_id": "call_abc"},
        {"type": "function_call_output", "call_id": "call_abc", "output": "file in " + home},
    ]
    for i, b in enumerate([base, second], 1):
        with open(os.path.join(d, f"{i:04d}.json"), "w") as fh:
            json.dump({"method": "POST", "path": "/v1/responses", "headers": {}, "body": b}, fh)
    o1, o2 = os.path.join(d, "o1.json"), os.path.join(d, "o2.json")
    try:
        assert run(d, o1, o2) == 0
        a, b = json.load(open(o1)), json.load(open(o2))
        txt = open(o1).read() + open(o2).read()
        assert home not in txt and uuid not in txt and "secret" not in txt
        assert a["tools"][0]["name"] == "exec_command"
        assert a["tools"][0]["parameters"]["required"] == ["cmd"]
        assert a["tools"][0]["parameters"]["properties"]["mode"]["enum"] == ["a", "b"]
        assert a["input"][1]["content"][0]["text"].startswith("<environment_context>")
        fc, fco = b["input"][2], b["input"][3]
        assert fc["call_id"] == fco["call_id"] == "call_synthetic_0001", (fc, fco)
        assert json.loads(fc["arguments"])["cmd"] == "ls"
        assert leak_check("x /home/someone y") and leak_check("sk-live-123") and not leak_check(DUMMY_KEY)
    finally:
        for f in os.listdir(d):
            os.unlink(os.path.join(d, f))
        os.rmdir(d)
    print("redact_codex_capture self-test: PASS")
    return 0


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    return run(argv[1], argv[2], argv[3])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
