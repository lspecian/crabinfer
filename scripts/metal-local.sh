#!/usr/bin/env bash
# Runs the local-only Metal GPU tests (ignored in CI). Needs a real Apple GPU.
# Convention: such tests are named metal_* and marked #[ignore = "metal-gpu: ..."].
set -euo pipefail
cd "$(dirname "$0")/.."
CRABINFER_REQUIRE_METAL=1 cargo test -p crabinfer-core --features metal,providers --tests -- --ignored metal_
echo "Metal local-only tests passed"
# Phase 15 speculative suites re-run on Metal (22-03, MSPEC-01).
bash scripts/metal-spec-suite.sh
