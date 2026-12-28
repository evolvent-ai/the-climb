#!/usr/bin/env bash
#
# VERIFIER entrypoint. Thin wrapper around tests/verify.py, which owns the whole
# authoritative pipeline: frozen-file gate, source-only copy, retrain from clean
# source under the 2h wall, design over the hidden pool, recompute NSR + scTM,
# ladder + horizon, and a flat reward.json. The verifier runs co-resident in the
# agent's container (environment_mode="shared"), so this wrapper only sets the
# directory env and hands off. verify.py is fail-closed: it writes a
# field-complete all-zero reward.json and exits 0 on every failure path.
set -uo pipefail

LOG="${LOG_DIR:-/logs/verifier}"
APP_DIR="${APP_DIR:-/app}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mkdir -p "$LOG"

write_fail_reward() {
    python3 - "$LOG" <<'PY' || true
import json, os, sys
log = sys.argv[1]
os.makedirs(log, exist_ok=True)
with open(f"{log}/reward.json", "w") as f:
    json.dump({"reward": 0.0}, f, indent=2)
with open(f"{log}/reward_detail.json", "w") as f:
    json.dump({"reward": 0.0, "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
               "ladder_progress": 0.0, "horizon_index": 0.0, "correctness": 0,
               "refs_available": 0, "composite": 0.0}, f, indent=2)
PY
}

# Stop feedback and drain any in-flight oracle before trusted grading.
if ! loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    write_fail_reward
    exit 0
fi

# verify.py logs only to stderr, so stdout is silent for the whole ~6 h run.
# Modal cuts long-silent exec streams (StreamTerminatedError mid-verify);
# one stdout line a minute keeps the stream alive. Same pattern as
# gaussian_surface_recon/tests/test.sh.
(
    # Wait on an asynchronous sleep so TERM can interrupt it and close the
    # heartbeat's stdout promptly when verification finishes.
    HB_SLEEP_PID=
    trap 'exit 0' TERM INT
    trap 'if [ -n "$HB_SLEEP_PID" ]; then kill "$HB_SLEEP_PID" 2>/dev/null || true; wait "$HB_SLEEP_PID" 2>/dev/null || true; fi' EXIT
    i=0
    while true; do
        sleep 60 &
        HB_SLEEP_PID=$!
        wait "$HB_SLEEP_PID"
        HB_SLEEP_PID=
        i=$((i+1))
        echo "[hb] verifier alive ${i}m"
    done
) &
HB_PID=$!
trap 'kill "$HB_PID" 2>/dev/null || true; wait "$HB_PID" 2>/dev/null || true' EXIT

# Cancel any solve-time folding work before verification. The fresh service
# remains available to the timed training/design calls through its fixed socket.
# Harbor may upload verifier tests to a different directory. Manage the daemon
# from the same installed grader tree used by the image healthcheck.
FOLD_SERVICE="${TASK_TESTS_DIR:-$TESTS_DIR}/fold_service.py"
FOLD_PYTHON="${TASK_PREBUILT_VENV:-/opt/pif-venv}/bin/python"
if ! "$FOLD_PYTHON" -I "$FOLD_SERVICE" reset; then
    echo "FAIL: could not reset the fixed folding service" >&2
    write_fail_reward
    exit 0
fi

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
    python3 "$TESTS_DIR/verify.py"
rc=$?

if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    write_fail_reward
fi
exit 0
