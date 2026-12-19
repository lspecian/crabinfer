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
#   scripts/codex_smoke.sh --server <url> [--model <id>] [--expect-tool]   # 17-06
#   scripts/codex_smoke.sh --from-connect                                  # 17-09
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
      /var/tmp/crabinfer-codex-run.*) rm -rf -- "$T" ;;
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
  local port="$1" model="$2"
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
  ISO_HOME="$T/home"; ISO_CODEX_HOME="$T/codex"; ISO_XDG="$T/xdg"; ISO_CLAUDE="$T/claude"
  HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
    guard_isolated
}

# run_codex <prompt>: codex exec flags were checked against `codex exec --help` (0.179.0).
run_codex() {
  local prompt="$1"
  HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
    guard_isolated
  ( cd "$T/work" && timeout 300 env -i \
      PATH="$(launch_path)" \
      HOME="$ISO_HOME" CODEX_HOME="$ISO_CODEX_HOME" XDG_CONFIG_HOME="$ISO_XDG" CLAUDE_CONFIG_DIR="$ISO_CLAUDE" \
      TERM=dumb \
      "$(codex_bin)" exec --strict-config --skip-git-repo-check --ephemeral --color never \
        -C "$T/work" --sandbox read-only "$prompt" < /dev/null )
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
  echo "codex_smoke self-test: PASS"
}

MODE=""; SERVER_URL=""; MODEL=""; EXPECT_TOOL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test) MODE=self-test ;;
    --capture) MODE=capture ;;
    --server) MODE=server; SERVER_URL="${2:-}"; shift ;;
    --from-connect) MODE=from-connect ;;
    --model) MODEL="${2:-}"; shift ;;
    --expect-tool) EXPECT_TOOL=1 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

case "$MODE" in
  self-test) mode_self_test ;;
  capture) mode_capture ;;
  server) echo "--server is implemented in 17-06 (url=$SERVER_URL model=$MODEL expect_tool=$EXPECT_TOOL)"; exit 3 ;;
  from-connect) echo "--from-connect is implemented in 17-09"; exit 3 ;;
  *) die "pick a mode: --self-test | --capture | --server <url> | --from-connect" ;;
esac
