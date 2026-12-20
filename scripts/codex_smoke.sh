#!/usr/bin/env bash
# Isolated Codex CLI runner for CrabInfer (17-03; --server in 17-06, --from-connect in 17-09).
#
# Safety rules (mandatory):
#  1. Codex is installed ONLY into the local prefix /tmp/crabinfer-codex at the
#     pinned CODEX_VERSION, with npm_config_cache / npm_config_userconfig pointed
#     away from ~/.npm and ~/.npmrc. Never a global install, never a bare npx.
#  2. Every run uses a fresh mktemp -d root T (under /var/tmp: Codex refuses to
#     create its helper aliases when CODEX_HOME sits under /tmp) with HOME,
#     CODEX_HOME, XDG_CONFIG_HOME and CLAUDE_CONFIG_DIR inside T, launched under
#     `env -i`, so no real key, config or memory (~/.codex, ~/.claude,
#     ~/.config/opencode) can be read. guard_isolated refuses any of the four
#     variables at or below the real home (from getent, not $HOME).
#  3. Codex talks only to 127.0.0.1. This script writes $CODEX_HOME/config.toml
#     itself. 0.179.0 needs no key for a custom provider (checked), so no
#     env_key is set; if one is ever needed, use env_key = "CRABINFER_API_KEY"
#     with DUMMY_KEY set only inside env -i. Never log in.
#  4. Raw captures stay in $T/capture and are deleted with T. Only the output of
#     scripts/redact_codex_capture.py (leak-checked) reaches the repo.
#
# Usage:
#   scripts/codex_smoke.sh --self-test
#   scripts/codex_smoke.sh --capture            # stub capture -> redacted fixtures
#   scripts/codex_smoke.sh --server <url> [--model <id>] [--turns N] [--expect-tool]
#        [--allow-model-limited] [--doc <md>] [--evidence-out <json>]       # 17-06
#   scripts/codex_smoke.sh --from-connect --server <url> [--model <id>] [--crabinfer-bin <path>]
#        [--expect-tool] [--doc <md>] [--evidence-out <json>]               # 17-09
#
# --from-connect: the Codex config is NOT written by this script. A fresh root
# T=$(mktemp -d /var/tmp/crabinfer-17-09.XXXXXX) gets HOME, CLAUDE_CONFIG_DIR,
# CODEX_HOME, XDG_CONFIG_HOME and CRABINFER_CONNECT_WRITE_ROOT inside it, and
# `crabinfer connect codex --url <url> --write` runs under `env -i`. Every path
# connect reports must be under T (else the run stops). The script then adds
# only privacy keys (update check, analytics, feedback, otel off) around the
# connect-written provider table, and runs the pinned Codex with
# `--strict-config --profile crabinfer` (the connect-written profile). The same
# turn and tool checks as --server apply; the verdict line is
# `CODEX_SMOKE(from-connect): PASS|FAIL (<reason>)`.
#
# --server: <url> must be http://127.0.0.1:<port>. Runs up to 2 `codex exec`
# turns in $T/work (which holds hello.txt): "list the files in this
# directory" and "what is in hello.txt?". A turn passes with exit code 0 and
# a non-empty final message. --expect-tool also needs a tool round trip, read
# from the server's /metrics (never from request bodies):
# crabinfer_responses_tool_calls_total and crabinfer_responses_tool_outputs_total
# must both rise. --allow-model-limited records a missing round trip as
# "model-limited" instead of failing. --doc rewrites the block between
# <!-- verdict:begin --> and <!-- verdict:end -->; --evidence-out writes the
# same fields as JSON. Exactly one line `CODEX_SMOKE: PASS` or
# `CODEX_SMOKE: FAIL (<reason>)` is printed and written.
set -euo pipefail

CODEX_VERSION=0.179.0
# How Codex is launched: the npm JS launcher works on /usr/bin/node v18.19.1, so
# no native-binary or nvm fallback is needed (checked 2026-12-19).
CODEX_LAUNCH=node18
CODEX_PREFIX=/tmp/crabinfer-codex
NVM_NODE_BIN=/home/ubuntu/.nvm/versions/node/v24.11.0/bin
DUMMY_KEY=sk-crabinfer-test-dummy

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FIXTURE_DIR="$REPO_DIR/crabinfer-server/tests/fixtures"
FIXTURE_FIRST="$FIXTURE_DIR/codex_responses_request.redacted.json"
FIXTURE_TOOL="$FIXTURE_DIR/codex_responses_request_tool_output.redacted.json"

REAL_HOME="$(getent passwd "$(id -u)" | cut -d: -f6)"
T=""
STUB_PID=""

log() { printf '[codex_smoke] %s\n' "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

cleanup() {
  if [[ -n "$STUB_PID" ]]; then kill "$STUB_PID" 2>/dev/null || true; wait "$STUB_PID" 2>/dev/null || true; fi
  if [[ -n "$T" && -d "$T" ]]; then
    case "$T" in
      /var/tmp/crabinfer-codex-run.*|/var/tmp/crabinfer-17-09.*) rm -rf -- "$T" ;;
      *) log "refusing to delete unexpected T=$T" ;;
    esac
  fi
}
trap cleanup EXIT

# ─── Launcher ───────────────────────────────────────────────────────────────

launch_path() {
  case "$CODEX_LAUNCH" in
    node18)   echo "$CODEX_PREFIX/node_modules/.bin:/usr/bin:/bin" ;;
    nvm-node) echo "$NVM_NODE_BIN:$CODEX_PREFIX/node_modules/.bin:/usr/bin:/bin" ;;
    native)   echo "/usr/bin:/bin" ;;
    *) die "unknown CODEX_LAUNCH=$CODEX_LAUNCH" ;;
  esac
}

codex_bin() {
  case "$CODEX_LAUNCH" in
    native) find "$CODEX_PREFIX/node_modules/@openai" -type f -name codex -perm -u+x 2>/dev/null | head -n1 ;;
    *) echo "$CODEX_PREFIX/node_modules/.bin/codex" ;;
  esac
}

codex_version_ok() {
  local bin probe out
  bin="$(codex_bin)"
  [[ -n "$bin" && -x "$bin" ]] || return 1
  probe="$(mktemp -d /var/tmp/crabinfer-codex-run.XXXXXX)"
  mkdir -p "$probe/home" "$probe/codex"
  out="$(env -i PATH="$(launch_path)" HOME="$probe/home" CODEX_HOME="$probe/codex" TERM=dumb \
          "$bin" --version 2>/dev/null || true)"
  rm -rf -- "$probe"
  [[ "$out" == "codex-cli $CODEX_VERSION" ]]
}

ensure_codex() {
  if codex_version_ok; then return 0; fi
  log "installing @openai/codex@$CODEX_VERSION into $CODEX_PREFIX (local prefix only)"
  mkdir -p "$CODEX_PREFIX"
  ( cd "$CODEX_PREFIX" && \
    npm_config_cache=/tmp/crabinfer-codex/.npm-cache npm_config_userconfig=/dev/null \
    npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false \
    npm i --prefix /tmp/crabinfer-codex "@openai/codex@$CODEX_VERSION" >&2 )
  codex_version_ok || die "codex $CODEX_VERSION does not run with CODEX_LAUNCH=$CODEX_LAUNCH; try native or nvm-node"
}

# ─── Isolation ──────────────────────────────────────────────────────────────

# Fails if a path is the real home or sits below it.
path_is_isolated() {
  local p real
  p="$(realpath -m -- "$1")"
  real="$(realpath -m -- "$REAL_HOME")"
  [[ -n "$p" ]] || return 1
  [[ "$p" == "$real" || "$p" == "$real"/* ]] && return 1
  return 0
}

guard_isolated() {
  local name
  for name in HOME CODEX_HOME XDG_CONFIG_HOME CLAUDE_CONFIG_DIR; do
    local val="${!name:-}"
    [[ -n "$val" ]] || die "guard: $name is unset"
    path_is_isolated "$val" || die "guard: $name=$val is at or under the real home; refusing"
  done
}

make_isolated_env() {
  local port="$1" model="$2" ctx="${3:-}"
  T="$(mktemp -d /var/tmp/crabinfer-codex-run.XXXXXX)"
  mkdir -p "$T/home" "$T/codex" "$T/xdg" "$T/claude" "$T/work" "$T/capture"
  echo "hello from the codex smoke test" > "$T/work/hello.txt"
  # Telemetry/update keys were checked against 0.179.0 with --strict-config,
  # which rejects unknown fields.
  cat > "$T/codex/config.toml" <<EOF
model = "$model"
model_provider = "crabinfer"
check_for_update_on_startup = false

[analytics]
enabled = false

[feedback]
enabled = false

[otel]
exporter = "none"

[model_providers.crabinfer]
name = "CrabInfer (local)"
base_url = "http://127.0.0.1:$port/v1"
wire_api = "responses"
stream_idle_timeout_ms = 600000

[model_providers.crabinfer.capabilities]
remote_compaction = "unsupported"
EOF
  # Top-level key: must precede the first [table], so it is inserted after line 3.
  if [[ -n "$ctx" ]]; then sed -i "3a model_context_window = $ctx" "$T/codex/config.toml"; fi
  ISO_HOME="$T/home"; ISO_CODEX_HOME="$T/codex"; ISO_XDG="$T/xdg"; ISO_CLAUDE="$T/claude"
  HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
    guard_isolated
}

# run_codex <prompt> [last-message-file]: codex exec flags were checked
# against `codex exec --help` (0.179.0).
run_codex() {
  local prompt="$1" last="${2:-}"
  local extra=(${CODEX_EXTRA_ARGS[@]+"${CODEX_EXTRA_ARGS[@]}"})
  if [[ -n "$last" ]]; then extra+=(-o "$last"); fi
  HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
    guard_isolated
  ( cd "$T/work" && timeout 300 env -i \
      PATH="$(launch_path)" \
      HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
      TERM=dumb \
      "$(codex_bin)" exec --strict-config --skip-git-repo-check --ephemeral --color never \
        -C "$T/work" --sandbox read-only ${extra[@]+"${extra[@]}"} "$prompt" < /dev/null )
}

free_port() {
  python3 -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()'
}

wait_port() {
  local port="$1" i
  for i in $(seq 1 50); do
    if python3 -I -c 'import socket,sys;s=socket.create_connection(("127.0.0.1",int(sys.argv[1])),0.2)' "$port" 2>/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  return 1
}

# ─── --server (17-06) ───────────────────────────────────────────────────────

# metric_value <metrics text file> <series>: the sample value, 0 when absent.
metric_value() {
  python3 -I -c '
import sys
want = sys.argv[2]
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    k, _, v = line.rstrip("\n").rpartition(" ")
    if k == want:
        print(int(float(v)))
        break
else:
    print(0)
' "$1" "$2"
}

# fetch <url> <out>: loopback only, no proxies.
fetch() {
  python3 -I -c '
import sys, urllib.request
u = sys.argv[1]
assert u.startswith("http://127.0.0.1:"), u
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
open(sys.argv[2], "wb").write(opener.open(u, timeout=30).read())
' "$1" "$2"
}

# write_verdict <fields.json> <doc or ""> <evidence or "">: prints the verdict
# line, rewrites the doc's verdict block and writes the evidence JSON.
write_verdict() {
  python3 -I -c '
import json, sys
fields = json.load(open(sys.argv[1]))
doc, ev = sys.argv[2], sys.argv[3]
label = "CODEX_SMOKE(from-connect)" if fields.get("mode") == "from-connect" else "CODEX_SMOKE"
if fields["verdict"] == "PASS":
    line = label + ": PASS"
else:
    line = label + ": FAIL (%s)" % (fields.get("reason") or "unknown")
if doc:
    text = open(doc).read()
    b, e = "<!-- verdict:begin -->", "<!-- verdict:end -->"
    if text.count(b) != 1 or text.count(e) != 1 or text.index(b) > text.index(e):
        sys.exit("write_verdict: %s needs exactly one verdict block" % doc)
    rows = [
        "| Field | Value |", "|---|---|",
        "| commit | `%s` |" % fields["commit"],
        "| tree_clean | %s |" % str(fields["tree_clean"]).lower(),
        "| codex version | `%s` |" % fields["codex_version"],
        "| CODEX_LAUNCH | `%s` |" % fields["codex_launch"],
        "| model | `%s` (max_model_len %s) |" % (fields["model"], fields["max_model_len"]),
        "| tool round trip | %s (tool calls +%s, tool outputs +%s) |"
        % (fields["tool_round_trip"], fields["tool_calls_delta"], fields["tool_outputs_delta"]),
        "| responses requests | +%s |" % fields["responses_requests_delta"],
    ]
    if fields.get("mode") == "from-connect":
        rows.append("| config source | `crabinfer connect codex --write` (%s); Codex run with `--strict-config --profile crabinfer` |"
                    % ", ".join("`%s`" % f for f in fields.get("connect_files", [])))
        rows.append("| added by the smoke script | privacy keys only: %s |" % ", ".join("`%s`" % k for k in fields.get("privacy_keys", [])))
        rows.append("| provider table | %s |" % fields.get("provider_check", ""))
    for t in fields["turns"]:
        rows.append("| turn %d | `%s`: exit %d, %.1f s, final message %d chars |"
                    % (t["turn"], t["prompt"], t["exit_code"], t["latency_s"], t["final_message_chars"]))
    block = b + "\n" + "\n".join(rows) + "\n\n" + line + "\n" + e
    pre, rest = text.split(b, 1)
    post = rest.split(e, 1)[1]
    open(doc, "w").write(pre + block + post)
if ev:
    with open(ev, "w") as f:
        json.dump(fields, f, indent=2, sort_keys=True)
        f.write("\n")
print(line)
' "$@"
}

# build_fields <out> <turns json> <commit> <tree_clean> <version> <model> <ctx>
#              <d_calls> <d_outs> <d_req> <warnings file>
build_fields() {
  python3 -I -c '
import json, sys
(out, turns, commit, clean, version, launch, model, ctx, d_calls, d_outs, d_req, expect, allow, warn) = sys.argv[1:]
turns = json.loads(turns)
d_calls, d_outs, d_req = int(d_calls), int(d_outs), int(d_req)
if d_calls >= 1 and d_outs >= 1:
    tool = "yes"
else:
    tool = "model-limited" if allow == "1" else "no"
bad = [t for t in turns if t["exit_code"] != 0 or t["final_message_chars"] == 0]
reason = None
if not turns:
    reason = "no turns ran"
elif bad:
    reason = "turn %d: exit %d, final message %d chars" % (bad[0]["turn"], bad[0]["exit_code"], bad[0]["final_message_chars"])
elif d_req < len(turns):
    reason = "server saw %d responses requests for %d turns" % (d_req, len(turns))
elif expect == "1" and tool == "no":
    reason = "no tool round trip (tool calls +%d, tool outputs +%d)" % (d_calls, d_outs)
warnings = sorted(set(l.strip() for l in open(warn) if l.strip()))
json.dump({
    "commit": commit, "tree_clean": clean == "true", "codex_version": version, "codex_launch": launch,
    "model": model, "max_model_len": int(ctx or 0), "turns": turns, "tool_round_trip": tool,
    "tool_calls_delta": d_calls, "tool_outputs_delta": d_outs, "responses_requests_delta": d_req,
    "expect_tool": expect == "1", "codex_warnings": warnings[:20],
    "verdict": "PASS" if reason is None else "FAIL", "reason": reason,
}, open(out, "w"), indent=2)
' "$@"
}

mode_server() {
  [[ "$SERVER_URL" =~ ^http://127\.0\.0\.1:([0-9]+)/?$ ]] || die "--server must be http://127.0.0.1:<port> (got $SERVER_URL)"
  local port="${BASH_REMATCH[1]}"
  local base="http://127.0.0.1:$port"
  ensure_codex
  local pre; pre="$(mktemp -d /var/tmp/crabinfer-codex-run.XXXXXX)"
  fetch "$base/v1/models" "$pre/models.json" || { rm -rf -- "$pre"; die "server not reachable at $base"; }
  local served_id ctx
  served_id="$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["data"][0]["id"])' "$pre/models.json")"
  ctx="$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["data"][0].get("max_model_len") or "")' "$pre/models.json")"
  [[ -n "$MODEL" ]] || MODEL="$served_id"
  log "server model: $served_id (max_model_len ${ctx:-unknown}); codex model: $MODEL"
  fetch "$base/metrics" "$pre/m0.txt"
  make_isolated_env "$port" "$MODEL" "$ctx"
  mv "$pre/models.json" "$pre/m0.txt" "$T/capture/"
  rmdir "$pre"
  run_turns_and_verdict "$base" "$ctx" ""
}

# run_turns_and_verdict <base url> <ctx> <extra fields json file or "">: needs
# T (with work/, capture/m0.txt), ISO_* and MODEL. Prints the verdict line.
run_turns_and_verdict() {
  local base="$1" ctx="$2" extra_fields="$3"
  local prompts=("list the files in this directory" "what is in hello.txt?")
  local warn_file="$T/capture/warnings.txt" turns_json="[" i rc t0 t1 chars
  : > "$warn_file"
  for ((i = 0; i < TURNS && i < ${#prompts[@]}; i++)); do
    log "turn $((i + 1)): ${prompts[$i]}"
    t0="$(date +%s.%N)"
    set +e
    run_codex "${prompts[$i]}" "$T/capture/last$i.txt" > "$T/capture/out$i.txt" 2> "$T/capture/err$i.txt"
    rc=$?
    set -e
    t1="$(date +%s.%N)"
    chars=0
    if [[ -s "$T/capture/last$i.txt" ]]; then chars="$(tr -d '[:space:]' < "$T/capture/last$i.txt" | wc -c)"; fi
    # Only warning/error lines are kept (temp root masked); raw output dies with T.
    grep -iE 'warn|error|not found|fallback|denied' "$T/capture/err$i.txt" | sed "s#$T#<T>#g" | cut -c1-200 >> "$warn_file" || true
    log "turn $((i + 1)): exit $rc, final message $chars chars"
    if [[ "$SHOW_FINAL" == 1 && -s "$T/capture/last$i.txt" ]]; then
      sed "s#$T#<T>#g" "$T/capture/last$i.txt" | sed 's/^/  | /' >&2
    fi
    if [[ "$i" -gt 0 ]]; then turns_json+=","; fi
    turns_json+="$(python3 -I -c 'import json,sys;a=sys.argv;print(json.dumps({"turn":int(a[1]),"prompt":a[2],"exit_code":int(a[3]),"latency_s":round(float(a[5])-float(a[4]),2),"final_message_chars":int(a[6])}))' \
      "$((i + 1))" "${prompts[$i]}" "$rc" "$t0" "$t1" "$chars")"
  done
  turns_json+="]"
  fetch "$base/metrics" "$T/capture/m1.txt"
  local m0="$T/capture/m0.txt" m1="$T/capture/m1.txt"
  local s_true='crabinfer_responses_requests_total{stream="true"}' s_false='crabinfer_responses_requests_total{stream="false"}'
  local d_calls d_outs d_req
  d_calls=$(( $(metric_value "$m1" crabinfer_responses_tool_calls_total) - $(metric_value "$m0" crabinfer_responses_tool_calls_total) ))
  d_outs=$(( $(metric_value "$m1" crabinfer_responses_tool_outputs_total) - $(metric_value "$m0" crabinfer_responses_tool_outputs_total) ))
  d_req=$(( $(metric_value "$m1" "$s_true") + $(metric_value "$m1" "$s_false") - $(metric_value "$m0" "$s_true") - $(metric_value "$m0" "$s_false") ))

  # tree_clean ignores only the two files this run writes.
  local commit tree_clean=true doc_rel="" ev_rel=""
  commit="$(git -C "$REPO_DIR" rev-parse HEAD)"
  if [[ -n "$DOC" ]]; then doc_rel="$(realpath -m --relative-to="$REPO_DIR" "$DOC")"; fi
  if [[ -n "$EVIDENCE" ]]; then ev_rel="$(realpath -m --relative-to="$REPO_DIR" "$EVIDENCE")"; fi
  if git -C "$REPO_DIR" status --porcelain --untracked-files=all | cut -c4- | grep -vxF -e "${doc_rel:-//}" -e "${ev_rel:-//}" | grep -q .; then
    tree_clean=false
  fi
  local version
  version="$(env -i PATH="$(launch_path)" HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" TERM=dumb "$(codex_bin)" --version 2>/dev/null || true)"
  build_fields "$T/capture/fields.json" "$turns_json" "$commit" "$tree_clean" "$version" "$CODEX_LAUNCH" "$MODEL" "$ctx" \
    "$d_calls" "$d_outs" "$d_req" "$EXPECT_TOOL" "$ALLOW_MODEL_LIMITED" "$warn_file"
  if [[ -n "$extra_fields" ]]; then merge_fields "$T/capture/fields.json" "$extra_fields"; fi
  if [[ -s "$warn_file" ]]; then log "codex warnings:"; sed 's/^/  /' "$warn_file" >&2; fi
  local line
  line="$(write_verdict "$T/capture/fields.json" "$DOC" "$EVIDENCE")"
  echo "$line"
  [[ "$line" == *": PASS" ]]
}

# merge_fields <fields.json> <extra.json>: extra keys win; a FAIL in extra wins.
merge_fields() {
  python3 -I -c '
import json, sys
f = json.load(open(sys.argv[1])); x = json.load(open(sys.argv[2]))
reason = x.pop("fail_reason", None)
f.update(x)
if reason and f["verdict"] == "PASS":
    f["verdict"], f["reason"] = "FAIL", reason
json.dump(f, open(sys.argv[1], "w"), indent=2)
' "$1" "$2"
}

# ─── --from-connect (17-09) ─────────────────────────────────────────────────

# The from-connect root must be a fresh dir under /tmp or /var/tmp, never the
# real home or anything below it.
from_connect_root_ok() {
  local p; p="$(realpath -m -- "$1")"
  path_is_isolated "$p" || return 1
  [[ "$p" == /tmp/* || "$p" == /var/tmp/* ]] || return 1
  return 0
}

# real_home_stamp: size+mtime of the client config files connect could touch
# (stat only; contents are never read).
real_home_stamp() {
  local f
  for f in "$REAL_HOME/.claude/settings.json" "$REAL_HOME/.claude/crabinfer.settings.json" \
           "$REAL_HOME/.codex/config.toml" "$REAL_HOME/.codex/crabinfer.config.toml" \
           "$REAL_HOME/.config/opencode/opencode.json" "$REAL_HOME/.config/opencode/opencode.jsonc"; do
    stat -c '%n %s %Y' -- "$f" 2>/dev/null || echo "$f absent"
  done
}

mode_from_connect() {
  [[ "$SERVER_URL" =~ ^http://127\.0\.0\.1:([0-9]+)/?$ ]] || die "--server must be http://127.0.0.1:<port> (got $SERVER_URL)"
  local port="${BASH_REMATCH[1]}"
  local base="http://127.0.0.1:$port"
  if [[ -z "$CRABINFER_BIN" ]]; then
    for CRABINFER_BIN in "$REPO_DIR/target/release/crabinfer" "$REPO_DIR/target/debug/crabinfer"; do
      [[ -x "$CRABINFER_BIN" ]] && break
    done
  fi
  [[ -x "$CRABINFER_BIN" ]] || die "crabinfer binary not found (use --crabinfer-bin)"
  ensure_codex
  T="$(mktemp -d /var/tmp/crabinfer-17-09.XXXXXX)"
  from_connect_root_ok "$T" || die "from-connect root $T is not isolated"
  mkdir -p "$T/home" "$T/work" "$T/capture"
  echo "hello from the codex smoke test" > "$T/work/hello.txt"
  ISO_HOME="$T/home"; ISO_CODEX_HOME="$T/.codex"; ISO_XDG="$T/.config"; ISO_CLAUDE="$T/.claude"
  HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
    guard_isolated
  fetch "$base/v1/models" "$T/capture/models.json" || die "server not reachable at $base"
  local served_id ctx
  served_id="$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["data"][0]["id"])' "$T/capture/models.json")"
  ctx="$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["data"][0].get("max_model_len") or "")' "$T/capture/models.json")"
  [[ -n "$MODEL" ]] || MODEL="$served_id"
  local stamp0; stamp0="$(real_home_stamp)"

  local model_arg=()
  [[ "$MODEL" == "$served_id" ]] || model_arg=(--model "$MODEL")
  log "crabinfer connect codex --url $base --write (root $T)"
  local rc=0
  env -i PATH=/usr/bin:/bin HOME="$ISO_HOME" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" CODEX_HOME="$ISO_CODEX_HOME" \
    XDG_CONFIG_HOME="$ISO_XDG" CRABINFER_CONNECT_WRITE_ROOT="$T" \
    "$CRABINFER_BIN" connect codex --url "$base" ${model_arg[@]+"${model_arg[@]}"} --write \
    > "$T/capture/connect.out" 2> "$T/capture/connect.err" || rc=$?
  sed "s#$T#<T>#g" "$T/capture/connect.out" >&2
  [[ "$rc" == 0 ]] || { sed "s#$T#<T>#g" "$T/capture/connect.err" >&2; die "crabinfer connect exited $rc"; }
  # Every path connect reports must be under T.
  local p
  while read -r p; do
    [[ -n "$p" ]] || continue
    [[ "$(realpath -m -- "$p")" == "$T"/* ]] || die "connect reported a path outside the root: $p"
  done < <(grep -oE '(wrote|unchanged|backup): /[^ ]+' "$T/capture/connect.out" | sed -E 's/^[a-z]+: //')
  [[ "$(real_home_stamp)" == "$stamp0" ]] || die "a real-home client config changed during connect"
  local cfg="$ISO_CODEX_HOME/config.toml" prof="$ISO_CODEX_HOME/crabinfer.config.toml"
  [[ -s "$cfg" && -s "$prof" ]] || die "connect did not write config.toml and crabinfer.config.toml"
  # Files outside .codex must not exist (connect codex writes only there).
  if find "$T" -type f ! -path "$T/.codex/*" ! -path "$T/work/*" ! -path "$T/capture/*" | grep -q .; then
    die "connect wrote files outside \$CODEX_HOME: $(find "$T" -type f ! -path "$T/.codex/*" ! -path "$T/work/*" ! -path "$T/capture/*" | sed "s#$T#<T>#g" | tr '\n' ' ')"
  fi
  # Parse both files, check the provider/profile fields, then add privacy keys.
  python3 -I - "$cfg" "$prof" "$port" "$MODEL" "$ctx" "$T/capture/extra.json" <<'PY'
import hashlib, json, sys, tomllib
cfg, prof, port, model, ctx, out = sys.argv[1:]
c_text, p_text = open(cfg).read(), open(prof).read()
c, p = tomllib.loads(c_text), tomllib.loads(p_text)
cr = c["model_providers"]["crabinfer"]
problems = []
if cr.get("base_url") != "http://127.0.0.1:%s/v1" % port: problems.append("base_url %r" % cr.get("base_url"))
if cr.get("wire_api") != "responses": problems.append("wire_api %r" % cr.get("wire_api"))
if p.get("model_provider") != "crabinfer": problems.append("profile model_provider %r" % p.get("model_provider"))
if p.get("model") != model: problems.append("profile model %r" % p.get("model"))
if ctx and p.get("model_context_window") != int(ctx): problems.append("profile model_context_window %r" % p.get("model_context_window"))
if "model_provider" in c or "model" in c: problems.append("config.toml has a top-level default (no --set-default given)")
for k in ("analytics", "feedback", "otel", "check_for_update_on_startup"):
    if k in c: problems.append("connect wrote %s unexpectedly" % k)
digest = hashlib.sha256(c_text.encode()).hexdigest()[:16]
# Privacy keys: top-level key first (before any table), tables appended.
new = ("check_for_update_on_startup = false\n" + c_text.rstrip("\n")
       + '\n\n[analytics]\nenabled = false\n\n[feedback]\nenabled = false\n\n[otel]\nexporter = "none"\n')
again = tomllib.loads(new)
assert again["model_providers"]["crabinfer"] == cr, "privacy keys changed the provider table"
open(cfg, "w").write(new)
extra = {
    "mode": "from-connect",
    "connect_files": ["$CODEX_HOME/config.toml", "$CODEX_HOME/crabinfer.config.toml"],
    "connect_config_sha256_16": digest,
    "profile": {k: p.get(k) for k in ("model", "model_provider", "model_context_window")},
    "privacy_keys": ["check_for_update_on_startup = false", "analytics.enabled = false",
                     "feedback.enabled = false", 'otel.exporter = "none"'],
    "provider_check": "base_url, wire_api, profile model/provider/context: %s" % ("ok" if not problems else "; ".join(problems)),
}
if problems:
    extra["fail_reason"] = "connect config: " + "; ".join(problems)
json.dump(extra, open(out, "w"))
PY
  CODEX_EXTRA_ARGS=(--profile crabinfer)
  fetch "$base/metrics" "$T/capture/m0.txt"
  run_turns_and_verdict "$base" "$ctx" "$T/capture/extra.json"
}

self_test_writer() {
  local d; d="$(mktemp -d /var/tmp/crabinfer-codex-run.XXXXXX)"
  printf '# head\n<!-- verdict:begin -->\nold\n<!-- verdict:end -->\ntail\n' > "$d/doc.md"
  printf '{"turn":1,"prompt":"p","exit_code":0,"latency_s":1.5,"final_message_chars":3}' > "$d/turn.json"
  : > "$d/warn.txt"
  build_fields "$d/f.json" "[$(cat "$d/turn.json")]" abc true "codex-cli 0.179.0" node18 m 4096 1 1 2 1 0 "$d/warn.txt"
  [[ "$(write_verdict "$d/f.json" "$d/doc.md" "$d/ev.json")" == "CODEX_SMOKE: PASS" ]] || die "self-test: writer line"
  [[ "$(grep -c '^CODEX_SMOKE: ' "$d/doc.md")" == 1 ]] && grep -qx 'CODEX_SMOKE: PASS' "$d/doc.md" || die "self-test: doc verdict"
  grep -qx '# head' "$d/doc.md" && grep -qx 'tail' "$d/doc.md" && ! grep -qx 'old' "$d/doc.md" || die "self-test: doc block"
  python3 -I -c 'import json,sys;d=json.load(open(sys.argv[1]));assert d["verdict"]=="PASS" and d["tree_clean"] is True and d["tool_round_trip"]=="yes"' "$d/ev.json" \
    || die "self-test: evidence json"
  # No tool round trip: FAIL with --expect-tool, model-limited PASS with --allow-model-limited.
  build_fields "$d/f.json" "[$(cat "$d/turn.json")]" abc true v node18 m 4096 0 0 2 1 0 "$d/warn.txt"
  [[ "$(write_verdict "$d/f.json" "$d/doc.md" "")" == "CODEX_SMOKE: FAIL (no tool round trip (tool calls +0, tool outputs +0))" ]] \
    || die "self-test: fail line"
  [[ "$(grep -c '^CODEX_SMOKE: ' "$d/doc.md")" == 1 ]] && grep -q '^CODEX_SMOKE: FAIL' "$d/doc.md" || die "self-test: fail in doc"
  build_fields "$d/f.json" "[$(cat "$d/turn.json")]" abc true v node18 m 4096 0 0 2 1 1 "$d/warn.txt"
  [[ "$(write_verdict "$d/f.json" "" "$d/ev.json")" == "CODEX_SMOKE: PASS" ]] || die "self-test: model-limited"
  python3 -I -c 'import json,sys;assert json.load(open(sys.argv[1]))["tool_round_trip"]=="model-limited"' "$d/ev.json" || die "self-test: model-limited json"
  # A failed turn fails the run.
  build_fields "$d/f.json" '[{"turn":1,"prompt":"p","exit_code":1,"latency_s":1,"final_message_chars":0}]' abc true v node18 m 1 1 1 1 0 0 "$d/warn.txt"
  [[ "$(write_verdict "$d/f.json" "" "")" == "CODEX_SMOKE: FAIL (turn 1: exit 1, final message 0 chars)" ]] || die "self-test: failed turn"
  printf 'no markers\n' > "$d/bad.md"
  if write_verdict "$d/f.json" "$d/bad.md" "" >/dev/null 2>&1; then die "self-test: writer accepted a doc without markers"; fi
  printf '# HELP x\ncrabinfer_responses_requests_total{stream="true"} 4\ncrabinfer_responses_tool_calls_total 2\n' > "$d/m.txt"
  [[ "$(metric_value "$d/m.txt" 'crabinfer_responses_requests_total{stream="true"}')" == 4 ]] || die "self-test: metric"
  [[ "$(metric_value "$d/m.txt" crabinfer_responses_tool_outputs_total)" == 0 ]] || die "self-test: missing metric"
  if ( SERVER_URL=http://10.0.0.1:8080; mode_server ) >/dev/null 2>&1; then die "self-test: non-loopback server accepted"; fi
  if ( SERVER_URL=http://localhost:8080; mode_server ) >/dev/null 2>&1; then die "self-test: non-numeric host accepted"; fi
  # The verdict block is replaced idempotently (same fields -> same doc).
  build_fields "$d/f.json" "[$(cat "$d/turn.json")]" abc true "codex-cli 0.179.0" node18 m 4096 1 1 2 1 0 "$d/warn.txt"
  printf '{"mode":"from-connect","connect_files":["c"],"privacy_keys":["k"],"provider_check":"ok"}' > "$d/x.json"
  merge_fields "$d/f.json" "$d/x.json"
  [[ "$(write_verdict "$d/f.json" "$d/doc.md" "$d/ev.json")" == "CODEX_SMOKE(from-connect): PASS" ]] || die "self-test: from-connect line"
  cp "$d/doc.md" "$d/doc1.md"
  write_verdict "$d/f.json" "$d/doc.md" "" >/dev/null
  cmp -s "$d/doc.md" "$d/doc1.md" || die "self-test: verdict block not idempotent"
  [[ "$(grep -c '^CODEX_SMOKE' "$d/doc.md")" == 1 ]] && grep -qx '# head' "$d/doc.md" || die "self-test: from-connect doc"
  printf '{"fail_reason":"connect config: x"}' > "$d/x.json"
  merge_fields "$d/f.json" "$d/x.json"
  [[ "$(write_verdict "$d/f.json" "" "")" == "CODEX_SMOKE(from-connect): FAIL (connect config: x)" ]] || die "self-test: from-connect fail"
  # from-connect root guard: never the real home or below it, only /tmp or /var/tmp.
  if from_connect_root_ok "$REAL_HOME"; then die "self-test: from-connect root accepted the real home"; fi
  if from_connect_root_ok "$REAL_HOME/tmp/crabinfer-17-09.x"; then die "self-test: from-connect root accepted a dir under the real home"; fi
  if from_connect_root_ok "/opt/crabinfer-17-09.x"; then die "self-test: from-connect root accepted a dir outside /tmp"; fi
  from_connect_root_ok /var/tmp/crabinfer-17-09.x && from_connect_root_ok /tmp/crabinfer-17-09.x || die "self-test: from-connect root refused /tmp"
  if ( SERVER_URL=http://10.0.0.1:8080; mode_from_connect ) >/dev/null 2>&1; then die "self-test: from-connect non-loopback accepted"; fi
  rm -rf -- "$d"
  log "verdict writer: PASS"
}

# ─── Modes ──────────────────────────────────────────────────────────────────

mode_capture() {
  ensure_codex
  local port; port="$(free_port)"
  make_isolated_env "$port" "crabinfer-stub"
  python3 -I "$SCRIPT_DIR/codex_capture_stub.py" --port "$port" --out-dir "$T/capture" >&2 &
  STUB_PID=$!
  wait_port "$port" || die "stub did not start on port $port"
  log "running codex exec against the stub on 127.0.0.1:$port"
  run_codex "list the files in this directory" >&2 || log "codex exited non-zero (capture may still be usable)"
  kill "$STUB_PID" 2>/dev/null || true; wait "$STUB_PID" 2>/dev/null || true; STUB_PID=""
  log "captured $(ls "$T/capture" | wc -l) request(s); redacting"
  python3 -I "$SCRIPT_DIR/redact_codex_capture.py" "$T/capture" "$FIXTURE_FIRST" "$FIXTURE_TOOL"
  log "fixtures written: $FIXTURE_FIRST, $FIXTURE_TOOL (raw capture deleted with T)"
}

mode_self_test() {
  # guard: a real-home path must be refused, a /var/tmp path accepted
  if ( HOME="$REAL_HOME" CODEX_HOME=/var/tmp/x XDG_CONFIG_HOME=/var/tmp/x CLAUDE_CONFIG_DIR=/var/tmp/x guard_isolated ) 2>/dev/null; then
    die "self-test: guard accepted HOME=<real home>"
  fi
  if ( HOME=/var/tmp/x CODEX_HOME="$REAL_HOME/.codex" XDG_CONFIG_HOME=/var/tmp/x CLAUDE_CONFIG_DIR=/var/tmp/x guard_isolated ) 2>/dev/null; then
    die "self-test: guard accepted CODEX_HOME under the real home"
  fi
  if ( HOME=/var/tmp/x CODEX_HOME=/var/tmp/x XDG_CONFIG_HOME="$REAL_HOME/./.config/../.config" CLAUDE_CONFIG_DIR=/var/tmp/x guard_isolated ) 2>/dev/null; then
    die "self-test: guard accepted a non-normalised XDG_CONFIG_HOME under the real home"
  fi
  if ( HOME=/var/tmp/x CODEX_HOME=/var/tmp/x XDG_CONFIG_HOME=/var/tmp/x CLAUDE_CONFIG_DIR="" guard_isolated ) 2>/dev/null; then
    die "self-test: guard accepted an empty CLAUDE_CONFIG_DIR"
  fi
  ( HOME=/var/tmp/a CODEX_HOME=/var/tmp/b XDG_CONFIG_HOME=/var/tmp/c CLAUDE_CONFIG_DIR=/var/tmp/d guard_isolated ) \
    || die "self-test: guard refused isolated paths"
  # make_isolated_env yields guarded dirs and a loopback-only config
  make_isolated_env 1 "selftest-model"
  grep -q 'base_url = "http://127.0.0.1:1/v1"' "$T/codex/config.toml" || die "self-test: config base_url"
  grep -q 'wire_api = "responses"' "$T/codex/config.toml" || die "self-test: wire_api"
  rm -rf -- "$T"; T=""
  log "guard_isolated: PASS"
  python3 -I "$SCRIPT_DIR/codex_capture_stub.py" --self-test
  python3 -I "$SCRIPT_DIR/redact_codex_capture.py" --self-test
  self_test_writer
  echo "codex_smoke self-test: PASS"
}

CODEX_EXTRA_ARGS=(); CRABINFER_BIN=""
MODE=""; SERVER_URL=""; MODEL=""; EXPECT_TOOL=0; SHOW_FINAL=0; ALLOW_MODEL_LIMITED=0; TURNS=2; DOC=""; EVIDENCE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test) MODE=self-test ;;
    --capture) MODE=capture ;;
    --server) [[ "$MODE" == from-connect ]] || MODE=server; SERVER_URL="${2:-}"; shift ;;
    --from-connect) MODE=from-connect ;;  # may come before or after --server
    --url) SERVER_URL="${2:-}"; shift ;;
    --model) MODEL="${2:-}"; shift ;;
    --crabinfer-bin) CRABINFER_BIN="${2:-}"; shift ;;
    --expect-tool) EXPECT_TOOL=1 ;;
    --allow-model-limited) ALLOW_MODEL_LIMITED=1 ;;
    --show-final) SHOW_FINAL=1 ;;   # debug: final messages to stderr (never to --doc)
    --turns) TURNS="${2:-}"; shift ;;
    --doc) DOC="${2:-}"; shift ;;
    --evidence-out) EVIDENCE="${2:-}"; shift ;;
    -h|--help) sed -n '2,52p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

case "$MODE" in
  self-test) mode_self_test ;;
  capture) mode_capture ;;
  server) mode_server ;;
  from-connect) mode_from_connect ;;
  *) die "pick a mode: --self-test | --capture | --server <url> | --from-connect" ;;
esac
