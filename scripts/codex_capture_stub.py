#!/usr/bin/env python3
"""Stub OpenAI Responses server that records Codex CLI requests (17-03).

Stdlib only, safe to run with ``python3 -I``. It binds 127.0.0.1 only.

Every request is logged as ``NNNN.json`` in ``--out-dir`` with
``{method, path, headers, body}``. The Authorization header value is replaced
by ``"<redacted>"``. The out-dir must live outside the repository (the smoke
script uses its tempdir); raw captures are never committed, only the output of
``scripts/redact_codex_capture.py``.

Routes:
  GET  /v1/models     one model, ``crabinfer-stub``
  POST /v1/responses  SSE. First turn (no ``function_call_output`` item):
                      one ``function_call`` for the first function tool whose
                      name contains "shell" or "exec", arguments built from its
                      JSON schema. Later turns: an assistant message "done".
  anything else       404 (logged)

Usage:
  python3 -I scripts/codex_capture_stub.py --port 18190 --out-dir /var/tmp/x/capture
  python3 -I scripts/codex_capture_stub.py --self-test
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = "crabinfer-stub"


# ─── Tool selection / argument synthesis ────────────────────────────────────


def _iter_function_tools(tools):
    """Yield function tools, descending into namespace tools."""
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        kind = t.get("type")
        if kind == "function":
            yield t
        elif kind == "namespace":
            yield from _iter_function_tools(t.get("tools"))


def pick_shell_tool(tools):
    for t in _iter_function_tools(tools):
        name = (t.get("name") or "").lower()
        if "shell" in name or "exec" in name:
            return t
    return None


def build_arguments(tool):
    """Arguments for `ls` from the tool's JSON schema."""
    params = tool.get("parameters") or {}
    props = params.get("properties") or {}
    required = set(params.get("required") or [])
    args = {}
    for key in ("command", "cmd"):
        if key in props:
            ty = props[key].get("type")
            args[key] = ["ls"] if ty == "array" else "ls"
            break
    else:
        # Fall back to the first required string/array property.
        for key in params.get("required") or []:
            ty = (props.get(key) or {}).get("type")
            if ty in ("array", "string"):
                args[key] = ["ls"] if ty == "array" else "ls"
                break
    if "workdir" in required:
        args["workdir"] = "."
    return args


def has_function_call_output(body):
    items = body.get("input")
    if not isinstance(items, list):
        return False
    return any(
        isinstance(i, dict) and i.get("type") in ("function_call_output", "custom_tool_call_output")
        for i in items
    )


# ─── SSE construction ───────────────────────────────────────────────────────


class Seq:
    def __init__(self):
        self.n = 0
        self.chunks = []

    def ev(self, name, body):
        body = dict(body)
        body["type"] = name
        body["sequence_number"] = self.n
        self.n += 1
        self.chunks.append(f"event: {name}\ndata: {json.dumps(body)}\n\n")


_counter = [0]
_counter_lock = threading.Lock()


def _id(prefix):
    with _counter_lock:
        _counter[0] += 1
        n = _counter[0]
    return f"{prefix}_stub{int(time.time())}{n:06d}"


def build_sse(body):
    """Return (sse_text, output_items) for a /v1/responses request body."""
    resp_id = _id("resp")
    created = int(time.time())
    s = Seq()
    base = {
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "in_progress",
        "model": body.get("model") or MODEL_ID,
        "output": [],
        "usage": None,
    }
    s.ev("response.created", {"response": base})
    s.ev("response.in_progress", {"response": base})

    output = []
    tool = None if has_function_call_output(body) else pick_shell_tool(body.get("tools"))
    if tool is not None:
        fc_id, call_id = _id("fc"), _id("call")
        args = json.dumps(build_arguments(tool))
        item = {
            "id": fc_id,
            "type": "function_call",
            "call_id": call_id,
            "name": tool["name"],
            "arguments": "",
            "status": "in_progress",
        }
        s.ev("response.output_item.added", {"output_index": 0, "item": item})
        s.ev(
            "response.function_call_arguments.delta",
            {"item_id": fc_id, "output_index": 0, "delta": args},
        )
        s.ev(
            "response.function_call_arguments.done",
            {"item_id": fc_id, "output_index": 0, "arguments": args},
        )
        done = dict(item, arguments=args, status="completed")
        s.ev("response.output_item.done", {"output_index": 0, "item": done})
        output.append(done)
    else:
        msg_id = _id("msg")
        text = "done"
        item = {"id": msg_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []}
        s.ev("response.output_item.added", {"output_index": 0, "item": item})
        part = {"type": "output_text", "text": "", "annotations": []}
        s.ev(
            "response.content_part.added",
            {"item_id": msg_id, "output_index": 0, "content_index": 0, "part": part},
        )
        s.ev(
            "response.output_text.delta",
            {"item_id": msg_id, "output_index": 0, "content_index": 0, "delta": text, "logprobs": []},
        )
        s.ev(
            "response.output_text.done",
            {"item_id": msg_id, "output_index": 0, "content_index": 0, "text": text},
        )
        fpart = {"type": "output_text", "text": text, "annotations": []}
        s.ev(
            "response.content_part.done",
            {"item_id": msg_id, "output_index": 0, "content_index": 0, "part": fpart},
        )
        done = dict(item, status="completed", content=[fpart])
        s.ev("response.output_item.done", {"output_index": 0, "item": done})
        output.append(done)

    final = dict(base, status="completed", output=output)
    final["usage"] = {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 5,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 15,
    }
    s.ev("response.completed", {"response": final})
    return "".join(s.chunks), output


# ─── Server ─────────────────────────────────────────────────────────────────


def make_handler(out_dir):
    lock = threading.Lock()
    counter = [0]

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep stderr quiet
            pass

        def _record(self, body_bytes):
            headers = {}
            for k, v in self.headers.items():
                headers[k] = "<redacted>" if k.lower() in ("authorization", "cookie") else v
            try:
                body = json.loads(body_bytes.decode("utf-8")) if body_bytes else None
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {"_non_json_bytes": len(body_bytes)}
            rec = {"method": self.command, "path": self.path, "headers": headers, "body": body}
            with lock:
                counter[0] += 1
                n = counter[0]
            with open(os.path.join(out_dir, f"{n:04d}.json"), "w") as f:
                json.dump(rec, f, indent=2)
            return body

        def _read_body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n > 0 else b""

        def _send(self, code, ctype, payload):
            data = payload.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._record(b"")
            path = self.path.split("?", 1)[0]
            if path == "/v1/models":
                self._send(
                    200,
                    "application/json",
                    json.dumps(
                        {
                            "object": "list",
                            "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "crabinfer"}],
                        }
                    ),
                )
            else:
                self._send(404, "application/json", json.dumps({"error": {"message": "not found"}}))

        def do_POST(self):
            body = self._record(self._read_body())
            path = self.path.split("?", 1)[0]
            if path == "/v1/responses" and isinstance(body, dict):
                sse, _ = build_sse(body)
                self._send(200, "text/event-stream", sse)
            else:
                self._send(404, "application/json", json.dumps({"error": {"message": "not found"}}))

        def do_DELETE(self):
            self._record(self._read_body())
            self._send(404, "application/json", json.dumps({"error": {"message": "not found"}}))

    return H


def serve(port, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(out_dir))
    return srv


# ─── Self-test ──────────────────────────────────────────────────────────────


def _parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        name = lines[0][len("event: "):]
        data = json.loads(lines[1][len("data: "):])
        events.append((name, data))
    return events


def self_test():
    import tempfile

    out_dir = tempfile.mkdtemp(prefix="codex-stub-selftest-")
    srv = serve(0, out_dir)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    def post(body):
        req = urllib.request.Request(
            base + "/v1/responses",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer sk-crabinfer-test-dummy"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.headers.get("Content-Type") == "text/event-stream"
            return _parse_sse(r.read().decode())

    def check_stream(events):
        seqs = [d["sequence_number"] for _, d in events]
        assert seqs == list(range(len(seqs))), seqs
        for name, d in events:
            assert d["type"] == name, (name, d["type"])
        assert events[0][0] == "response.created"
        last_name, last = events[-1]
        assert last_name == "response.completed"
        assert last["response"]["id"].startswith("resp_")
        u = last["response"]["usage"]
        assert u["total_tokens"] == u["input_tokens"] + u["output_tokens"]
        return last["response"]["output"]

    try:
        tools = [
            {"type": "function", "name": "update_plan", "parameters": {"type": "object", "properties": {}}},
            {
                "type": "function",
                "name": "shell_command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}, "workdir": {"type": "string"}},
                    "required": ["command", "workdir"],
                },
            },
        ]
        first = post({"model": "m", "input": [{"type": "message", "role": "user", "content": "hi"}], "tools": tools})
        out = check_stream(first)
        assert out[0]["type"] == "function_call" and out[0]["name"] == "shell_command", out
        args = json.loads(out[0]["arguments"])
        assert args == {"command": "ls", "workdir": "."}, args

        # array-typed command inside a namespace
        ns_tools = [
            {
                "type": "namespace",
                "name": "ns",
                "tools": [
                    {
                        "type": "function",
                        "name": "exec",
                        "parameters": {"type": "object", "properties": {"command": {"type": "array"}}},
                    }
                ],
            }
        ]
        out = check_stream(post({"input": [], "tools": ns_tools}))
        assert json.loads(out[0]["arguments"]) == {"command": ["ls"]}

        second = post(
            {
                "model": "m",
                "input": [
                    {"type": "function_call", "name": "shell_command", "arguments": "{}", "call_id": "c1"},
                    {"type": "function_call_output", "call_id": "c1", "output": "hello.txt"},
                ],
                "tools": tools,
            }
        )
        out = check_stream(second)
        assert out[0]["type"] == "message" and out[0]["content"][0]["text"] == "done", out

        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            assert json.loads(r.read())["data"][0]["id"] == MODEL_ID
        try:
            urllib.request.urlopen(base + "/v1/other", timeout=10)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404

        recs = sorted(os.listdir(out_dir))
        assert len(recs) == 5, recs
        rec = json.load(open(os.path.join(out_dir, recs[0])))
        assert rec["headers"].get("Authorization") == "<redacted>", rec["headers"]
        assert rec["path"] == "/v1/responses"
    finally:
        srv.shutdown()
        for f in os.listdir(out_dir):
            os.unlink(os.path.join(out_dir, f))
        os.rmdir(out_dir)
    print("codex_capture_stub self-test: PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--out-dir")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.out_dir:
        ap.error("--out-dir is required")
    srv = serve(args.port, args.out_dir)
    print(f"codex_capture_stub listening on 127.0.0.1:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
