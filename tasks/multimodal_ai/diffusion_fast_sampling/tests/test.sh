#!/bin/bash
#
# VERIFIER entrypoint (Harbor discovers and runs tests/test.sh) -- the thin wrapper around
# tests/verify.py, which owns the whole authoritative pipeline (loop-test drain, APP_DIR fallback,
# fail-closed all-zero rewards included) and always exits 0 with a reward.json written.
# environment_mode="shared": runs co-resident in the agent's own container, after the agent stops.
set -uo pipefail

# Every trusted child, including the loop-test client shebang, uses protected Python.
PY="${TASK_REFERENCE_PYTHON:-/opt/diffusion-grader-venv/bin/python3}"
export PATH="${PY%/*}:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONPATH=

LOG="${LOG_DIR:-/logs/verifier}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mkdir -p "$LOG"

# The jail binds /logs read-write, so a pre-created reward file must never survive into scoring.
rm -f "$LOG/reward.json" "$LOG/reward_detail.json"

LOG_DIR="$LOG" TESTS_DIR="$TESTS_DIR" "$PY" -I "$TESTS_DIR/verify.py"
rc=$?

# verify.py always writes reward.json and exits 0. If it could not even start (e.g. interpreter
# missing), emit the minimal zero reward so Harbor never sees a missing file.
if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    printf '{\n  "reward": 0.0\n}\n' > "$LOG/reward.json"
fi
exit 0
