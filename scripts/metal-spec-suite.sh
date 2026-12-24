#!/usr/bin/env bash
# Re-runs the Phase 15 speculative engine suites (draft::, safetensors_loader::)
# on Metal (22-03, MSPEC-01). One process-wide Metal device, serial tests.
#   F32: the gate. Spec-on == spec-off must be exact; prints
#        "metal-spec-suite F32: PASS" or "metal-spec-suite F32: FAIL" (exit 1).
#   F16: informational only; prints the failure count.
# No --skip flags: cuda_graph_tests is not compiled without the cuda feature,
# and the CUDA real-model probes are #[ignore].
set -uo pipefail
cd "$(dirname "$0")/.."

LOG_DIR="${TMPDIR:-/tmp}"
run() {
  CRABINFER_TEST_DEVICE=metal CRABINFER_REQUIRE_METAL=1 "$@" \
    cargo test -p crabinfer-core --features metal,providers --locked --lib -- \
    draft:: safetensors_loader:: --test-threads=1
}

f32_log="$LOG_DIR/metal-spec-suite-f32.log"
run env 2>&1 | tee "$f32_log"
f32_rc=${PIPESTATUS[0]}
f32_res=$(grep -E '^test result:' "$f32_log" | tail -1)
echo "metal-spec-suite F32 summary: ${f32_res:-none}"
if [ "$f32_rc" -eq 0 ] && grep -q '^test result: ok' "$f32_log"; then
  echo "metal-spec-suite F32: PASS"
else
  echo "metal-spec-suite F32: FAIL"
  exit 1
fi

f16_log="$LOG_DIR/metal-spec-suite-f16.log"
run env CRABINFER_TEST_DTYPE=f16 >"$f16_log" 2>&1 || true
f16_failed=$(grep -E '^test result:' "$f16_log" | tail -1 | sed -nE 's/.* ([0-9]+) failed.*/\1/p')
echo "metal-spec-suite F16 (informational): ${f16_failed:-?} failed"
grep -E '^test result:' "$f16_log" | tail -1 || true
grep -E '^    serving::' "$f16_log" | sed 's/^/  F16 failed: /' || true
