# Codex CLI from the `crabinfer connect`-generated config on the RTX 3060 (17-09, OPS-07 / OPS-08)

This check ties two Phase 17 features together. `crabinfer connect codex --write`
generates the Codex configuration. The real, pinned Codex CLI then uses that
configuration, unedited, to drive the local CrabInfer server through
`POST /v1/responses`. `scripts/codex_smoke.sh --from-connect` writes the verdict
block below and the evidence JSON
(`docs/validation/codex-from-connect-3060.evidence.json`).

## Setup

- **Codex:** `codex-cli 0.179.0`, installed only into the local npm prefix `/tmp/crabinfer-codex`
  (`npm_config_cache=/tmp/crabinfer-codex/.npm-cache npm_config_userconfig=/dev/null`), launched as
  `CODEX_LAUNCH=node18`. No key, no login, no `env_key`.
- **Isolation:**
  - Each run gets a fresh root `T=$(mktemp -d /var/tmp/crabinfer-17-09.XXXXXX)`. The root is under `/var/tmp`
    and not `/tmp` because Codex refuses to create its helper aliases when `CODEX_HOME` is under `/tmp`
    (found in 17-03). The script refuses any root that is the real home, sits under it, or is outside `/tmp` / `/var/tmp`.
  - `crabinfer connect codex --url http://127.0.0.1:<port> --write` runs under `env -i` with `HOME`, `CLAUDE_CONFIG_DIR`,
    `CODEX_HOME`, `XDG_CONFIG_HOME` and `CRABINFER_CONNECT_WRITE_ROOT` all inside T.
  - The run stops if connect reports a path outside T, writes a file outside `$CODEX_HOME`, or changes the size or
    mtime of a real-home client config (`stat` only; contents never read).
  - Codex runs under `env -i` with only `PATH`, `HOME`, `CODEX_HOME`, `XDG_CONFIG_HOME`, `CLAUDE_CONFIG_DIR` and `TERM`,
    with `--strict-config --profile crabinfer --sandbox read-only --ephemeral`, and talks only to 127.0.0.1.
  - T, which holds the raw outputs, is deleted at exit. Only the counts and fields below are kept. No request
    or response bodies are recorded.
- **What the script adds to the connect output:** only privacy keys around the connect-written provider table:
  `check_for_update_on_startup = false`, `[analytics] enabled = false`, `[feedback] enabled = false`,
  `[otel] exporter = "none"`. It checks that the provider table parses to the same values before and after.
  The provider table (`[model_providers.crabinfer]`) and the profile (`$CODEX_HOME/crabinfer.config.toml`:
  `model`, `model_provider`, `model_context_window`) are used exactly as connect wrote them.
- **Checks (the same as `--server`, 17-06):** every turn exits 0 with a non-empty final message; the server sees
  at least one `/v1/responses` request per turn; with `--expect-tool`, `crabinfer_responses_tool_calls_total`
  and `crabinfer_responses_tool_outputs_total` both rise (read from `/metrics`).
- **Strict config:** Codex 0.179.0 with `--strict-config` rejects unknown keys. Passing turns show that it accepts
  the connect-written `crabinfer.config.toml` profile, including the `model_context_window` key that 17-08 left unverified.

## Result

<!-- verdict:begin -->
| Field | Value |
|---|---|
| commit | `6d5188130e3c5d329a060eb5362d4c4a2eab4421` |
| tree_clean | true |
| codex version | `codex-cli 0.179.0` |
| CODEX_LAUNCH | `node18` |
| model | `Qwen/Qwen2.5-1.5B-Instruct` (max_model_len 32768) |
| tool round trip | yes (tool calls +1, tool outputs +1) |
| responses requests | +3 |
| config source | `crabinfer connect codex --write` (`$CODEX_HOME/config.toml`, `$CODEX_HOME/crabinfer.config.toml`); Codex run with `--strict-config --profile crabinfer` |
| added by the smoke script | privacy keys only: `check_for_update_on_startup = false`, `analytics.enabled = false`, `feedback.enabled = false`, `otel.exporter = "none"` |
| provider table | base_url, wire_api, profile model/provider/context: ok |
| turn 1 | `list the files in this directory`: exit 0, 23.3 s, final message 291 chars |
| turn 2 | `what is in hello.txt?`: exit 0, 11.8 s, final message 224 chars |

CODEX_SMOKE(from-connect): PASS
<!-- verdict:end -->
