#!/usr/bin/env bash
#
# VERIFIER entrypoint (Harbor discovers and runs tests/test.sh). Thin wrapper around
# tests/verify.py, which owns the whole authoritative pipeline INCLUDING the loop-test drain and the
# /logs/artifacts/app APP_DIR fallback, and is fail-closed: it writes an all-zero reward and exits
# 0 on every failure path. What stays HERE is only what verify.py cannot do for itself.
#
# environment_mode="shared": this runs CO-RESIDENT in the AGENT's own container, AFTER the agent
# stops (the jail is bwrap --die-with-parent, so the agent's pid namespace is already gone). The
# grader is baked root:0700 at /opt/task_grader; the image ENV points ORIG_DIR/HANDOUT_DIR there.
set -uo pipefail

LOG="${LOG_DIR:-/logs/verifier}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mkdir -p "$LOG"

# Remove previous verifier outputs: only a reward from this invocation's
# verify.py (or the fail stub below) may reach Harbor.
rm -f "$LOG/reward.json" "$LOG/reward_detail.json"

# Last-resort all-zero reward for when verify.py cannot even start (e.g. interpreter missing) --
# verify.py itself fail-closes on every path it can reach.
write_fail_reward() {
    /usr/bin/python3 -I - "$LOG" <<'PY' || true
import json, os, sys
log = sys.argv[1]
detail = {
    "reward": 0.0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0, "horizon_index": 0.0,
    "correctness": 0,
    "agent_metric": 20.0,
    "reference_failed": 0,
}
os.makedirs(log, exist_ok=True)
with open(os.path.join(log, "reward.json"), "w") as f:
    json.dump({"reward": 0.0}, f, indent=2)
with open(os.path.join(log, "reward_detail.json"), "w") as f:
    json.dump(detail, f, indent=2)
PY
}

# Evaluation dependencies are immutable even when the candidate adds packages.
PY="/opt/task_eval_venv/bin/python3"

# Modal cuts long-silent exec streams (StreamTerminatedError mid-verify, observed 2026-07-24 on
# this task); one stdout line a minute keeps the stream alive.
( i=0; while true; do sleep 60; i=$((i+1)); echo "[hb] verifier alive ${i}m"; done ) &
HB_PID=$!
trap 'kill "$HB_PID" 2>/dev/null' EXIT

LOG_DIR="$LOG" TESTS_DIR="$TESTS_DIR" "$PY" -I "$TESTS_DIR/verify.py"
rc=$?
kill "$HB_PID" 2>/dev/null || true

# verify.py always writes reward.json and exits 0. If it somehow did not, emit the all-zero
# reward so Harbor never sees a missing file.
if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    write_fail_reward
fi
exit 0
