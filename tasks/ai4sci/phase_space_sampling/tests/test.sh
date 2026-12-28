#!/usr/bin/env bash
#
# VERIFIER entrypoint. Thin wrapper around tests/verify.py, which owns the whole
# authoritative pipeline: frozen-file gate, source-only copy, retrain from clean
# source under the 2 h wall, sample with the fresh model, matrix-element
# evaluation + correctness checks + eps_0.001, ladder + horizon, and a flat
# reward.json. The verifier runs co-resident in the agent's container
# (environment_mode="shared"), so this wrapper only sets the directory env and
# hands off. verify.py is fail-closed: it writes a field-complete all-zero
# reward.json and exits 0 on every failure path.
set -uo pipefail

# No writable interpreter or candidate startup hook runs in the trusted parent.
export PATH=/opt/task/venv/bin:/usr/local/bin:/usr/bin:/bin:/opt/task/pepper/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1

LOG="${LOG_DIR:-/logs/verifier}"
APP_DIR="${APP_DIR:-/app}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mkdir -p "$LOG"

write_fail_reward() {
    /opt/task/venv/bin/python -I - "$LOG" <<'PY' || true
import json, os, sys
log = sys.argv[1]
os.makedirs(log, exist_ok=True)
with open(f"{log}/reward.json", "w") as f:
    json.dump({"reward": 0.0}, f, indent=2)
with open(f"{log}/reward_detail.json", "w") as f:
    json.dump({"reward": 0.0, "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
               "ladder_progress": 0.0, "horizon_index": 0.0, "correctness": 0,
               "refs_available": 0, "eps_0001": 0.0}, f, indent=2)
PY
}

# Stop feedback and drain any in-flight oracle before trusted grading.
if ! loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    write_fail_reward
    exit 0
fi

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
    /opt/task/venv/bin/python -I "$TESTS_DIR/verify.py"
rc=$?

if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    write_fail_reward
fi
exit 0
