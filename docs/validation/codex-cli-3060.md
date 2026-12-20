# Codex CLI against `/v1/responses` on the RTX 3060 (17-06, OPS-08)

A real, pinned Codex CLI drives the local CrabInfer server through the
stateless `POST /v1/responses` endpoint. It runs isolated, with no key, and
talks only to 127.0.0.1. The verdict block at the end is written by
`scripts/codex_smoke.sh --doc`. The script also writes
`codex-cli-3060.evidence.json`.

## Setup

- **Codex:** `codex-cli 0.179.0`, installed only into a local npm prefix:
  `npm_config_cache=/tmp/crabinfer-codex/.npm-cache npm_config_userconfig=/dev/null npm i --prefix /tmp/crabinfer-codex @openai/codex@0.179.0`.
  There is no global install. The launcher is `CODEX_LAUNCH=node18`: the npm JS launcher on `/usr/bin/node` v18.
- **Isolation:**
  - Every run uses a fresh `mktemp -d /var/tmp/crabinfer-codex-run.XXXXXX` root T. `HOME`, `CODEX_HOME`, `XDG_CONFIG_HOME` and `CLAUDE_CONFIG_DIR` all point inside T, and Codex runs under `env -i` with only `PATH` and `TERM` added.
  - `guard_isolated` refuses any of the four variables at or under the real home.
  - The script writes `config.toml` itself. It never logs in, and no key or `env_key` is set.
  - T, which holds every raw output, is deleted at exit. Only the verdict fields below are kept.
- **Codex config** (accepted by `--strict-config`):
  - `model = <server id>`, `model_provider = "crabinfer"`, `model_context_window = <max_model_len from GET /v1/models>`
  - `[model_providers.crabinfer]` with `base_url = "http://127.0.0.1:18091/v1"`, `wire_api = "responses"` and `stream_idle_timeout_ms = 600000`
  - `[model_providers.crabinfer.capabilities] remote_compaction = "unsupported"`
  - analytics, feedback, otel and the update check are off
- **Flags:** `codex exec --strict-config --skip-git-repo-check --ephemeral --color never -C $T/work --sandbox read-only -o $T/capture/lastN.txt "<prompt>" < /dev/null`
- **Server:**
  - Command: `target/release/crabinfer-server --serving --model Qwen/Qwen2.5-1.5B-Instruct --host 127.0.0.1 --port 18091 --max-model-len 32768`
  - Build: CUDA, `--no-default-features --features cuda`. Weights are bf16 and the process uses about 4.8 GB of VRAM.
  - The whole server lifetime ran under `flock /tmp/crabinfer-gpu.lock`.
- **Turns:** both run in `$T/work`, which holds `hello.txt`:
  1. "list the files in this directory"
  2. "what is in hello.txt?"

## What happened

- **Requests:** Codex called only `POST /v1/responses`, with `stream: true`, and every request succeeded (`crabinfer_requests_error 0`). The recorded run made 5 requests over the 2 turns.
  - The model answered with `<tool_call>` blocks for `exec_command`, which the server streamed as `function_call` items: `crabinfer_responses_tool_calls_total` +3.
  - Codex ran each tool and resent the history with the `function_call_output` items in its next request: `crabinfer_responses_tool_outputs_total` +6. The counter counts every output item in each request's input, and Codex resends the whole history on every call, so it grows faster than the call count.
  - The model then ended each turn with a final text message.
- **Tool output is a sandbox denial, not a file listing.** On this host, Codex's read-only sandbox (bubblewrap) cannot create user namespaces ("bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted"). So the `exec_command` result Codex sent back was "Command denied by sandbox", and the model reported that error in its final message.
  - The protocol round trip still completed: function_call, then function_call_output in the next request, then a final message.
  - The sandbox was not loosened on purpose. `danger-full-access` would let a local model run commands as the real user.
- **Codex warnings:**
  - "Model metadata for `Qwen/Qwen2.5-1.5B-Instruct` not found. Defaulting to fallback metadata". This is expected for a local model id (17-RESEARCH Pitfall 12).
  - "Codex's Linux sandbox uses bubblewrap and needs access to create user namespaces."
  - "This thread is configured to ask a human for approval. `codex exec` ... immediately rejects approval requests". This is the default on-request approval policy.
  - In the recorded run, one model call passed `justification` without `sandbox_permissions`. Codex's tool router rejected it ("`justification` requires an explicit `sandbox_permissions`") and returned that error as the tool output. That is model quality, not protocol: the item reached Codex as a proper `function_call`.

## Runs and the bug they found

There were 7 runs on 2026-12-20, all with the same server command and Qwen2.5-1.5B-Instruct. The first try already worked, so no larger model was needed.

| Runs | Build | Result |
|---|---|---|
| 1, 2 (2 turns each) | c20b261 | PASS, with a tool round trip each time |
| 3 | c20b261 | FAIL: no tool call reached Codex |
| 4 (2 turns), 5 (4x 1 turn) | c20b261 | 4 PASS, 1 FAIL |
| 6 (5x 1 turn) | 1e33e8d | 5/5 PASS, 5 tool calls |
| 7, recorded below (2 turns) | 1e33e8d | PASS |

**Bug found and fixed (1e33e8d).**
- **What happened:** In the failing runs, the model's final message was the raw tool call, `<tool_call>\n{"name": "exec_command", "arguments": {"cmd": "ls -l", ...}}`, with no closing `</tool_call>`. Qwen2.5 sometimes stops at EOS right after the call's JSON.
- **Why:** The strict parser shared with chat needs the closing tag, so the call went to Codex as text.
- **Fix:** `/v1/responses` now uses `parse_tool_calls_lenient`, which treats the end of the output as the closing tag, but only when the JSON parses. Chat keeps the strict parser. `responses_e2e::stream_tool_call` forces the unclosed form and checks that it becomes a `function_call` item.

The failing final message was seen with `codex_smoke.sh --show-final`, a debug flag that prints to the terminal only. No transcript was kept.

## Verdict

<!-- verdict:begin -->
| Field | Value |
|---|---|
| commit | `1e33e8d6ecedc467af4b6204d0ed05af3b355189` |
| tree_clean | true |
| codex version | `codex-cli 0.179.0` |
| CODEX_LAUNCH | `node18` |
| model | `Qwen/Qwen2.5-1.5B-Instruct` (max_model_len 32768) |
| tool round trip | yes (tool calls +3, tool outputs +6) |
| responses requests | +5 |
| turn 1 | `list the files in this directory`: exit 0, 58.0 s, final message 305 chars |
| turn 2 | `what is in hello.txt?`: exit 0, 8.7 s, final message 159 chars |

CODEX_SMOKE: PASS
<!-- verdict:end -->
