#!/usr/bin/env bash
#
# VERIFIER entrypoint (Harbor discovers and runs tests/test.sh). Thin wrapper around
# tests/verify.py, which owns the whole authoritative pipeline: gate the submission, restore
# the fixed files, RE-RUN the agent's functional over the graded 146-entry pool through the
# frozen SCF protocol, map the per-subset errors onto the signed reference scale, and write
# reward.json + reward_detail.json. verify.py is fail-closed: it writes an all-zero reward and
# exits 0 on every failure path, so this wrapper just resolves the directory env and hands off.
#
# environment_mode="shared": this runs CO-RESIDENT in the AGENT's own container, AFTER the
# agent stops. The grader -- the graded pool (assets/hidden), the measured anchors
# (assets/anchors), the handout mirror (_handout) -- is baked root:0700 at /opt/task_grader.
set -uo pipefail

# Root-side Python must never start the writable candidate venv or import from
# the agent's cwd/user site. candidate_exec starts that venv after isolation.
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/local/cuda/bin
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP

LOG="${LOG_DIR:-/logs/verifier}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

APP_DIR="${APP_DIR:-/app}"
if [ ! -f "$APP_DIR/metagga_functional.py" ] && [ -f /logs/artifacts/app/metagga_functional.py ]; then
    APP_DIR="/logs/artifacts/app"
fi

# Trusted grader dirs. In shared mode the image ENV points these at the baked /opt/task_grader;
# verify.py re-resolves each (existing env -> tests_dir mirror -> these legacy defaults).
HANDOUT_DIR="${HANDOUT_DIR:-/handout}"
ORIG_DIR="${ORIG_DIR:-/orig}"
ANCHOR_DIR="${ANCHOR_DIR:-$TESTS_DIR/assets/anchors}"
mkdir -p "$LOG"
# Clear any previous verifier output before this evaluation.
rm -f "$LOG/reward.json" "$LOG/reward_detail.json"

write_fail_reward() {
    /usr/bin/python3 -I - "$LOG" <<'PY' || true
import json, os, sys
log = sys.argv[1]
os.makedirs(log, exist_ok=True)
with open(os.path.join(log, "reward.json"), "w") as f:
    json.dump({"reward": 0.0}, f, indent=2)
with open(os.path.join(log, "reward_detail.json"), "w") as f:
    json.dump({"reward": 0.0, "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
               "ladder_progress": 0.0, "horizon_index": 0.0, "correctness": 0,
               "agent_metric": 0.0, "reference_failed": 0}, f, indent=2)
PY
}

# Stop feedback and wait for any in-flight oracle before trusted grading (daemon-side
# authoritative kill+reap of a submit whose client died with the agent). Fail-closed.
if ! loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    write_fail_reward
    exit 0
fi

# ---- GPU reclaim ------------------------------------------------------------------------
# The jail is launched with bwrap --die-with-parent, so the agent's own processes are already
# gone, and `loop-test drain` above reaped the daemon's in-flight oracle. What can still survive
# is a CUDA context stranded by a scoring worker that was killed mid-SCF. This task's sweep
# needs the whole card, and a stranded context pins enough memory to OOM it.
#
# Scan on TWO axes, because either alone misses cases: known grader script patterns (the
# root-owned oracle children), and whatever nvidia-smi still reports. Under gVisor every
# GPU process reports as pid 1, so pid enumeration alone is not reliable -- hence the
# pattern kills, which are always safe here: the verifier's own scorer has not started yet.
pkill -9 -f "pipeline/step_3_scorer.py" 2>/dev/null || true
pkill -9 -f "loop_test_cli.py" 2>/dev/null || true
pkill -9 -f "interface.py evaluate" 2>/dev/null || true
if command -v nvidia-smi >/dev/null 2>&1; then
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        { [ "$pid" = "$$" ] || [ "$pid" = "1" ]; } && continue
        kill -9 "$pid" 2>/dev/null || true
    done
fi
# Fixed settle time: the driver frees a context asynchronously, and on the gVisor path the
# memory query may not reflect it promptly enough to poll on.
sleep 10

PY=/usr/bin/python3

# ---- Heartbeat -------------------------------------------------------------------------
# The verifier runs one 287-point SCF sweep and prints NOTHING for 30-60 minutes (the
# per-point progress line is deliberately off in grader mode). A silent exec stream that
# long gets terminated by the runtime, which fails the trial with a stream error and makes
# harbor re-run the WHOLE verifier -- burning another GPU-hour per retry. One line a minute
# keeps the stream alive. Killed as soon as verify.py returns; trap covers every exit path.
( while true; do sleep 60; echo "[heartbeat] verifier running ($(date -u +%H:%M:%S)Z)"; done ) &
HB=$!
trap 'kill "$HB" 2>/dev/null || true' EXIT

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
HANDOUT_DIR="$HANDOUT_DIR" ORIG_DIR="$ORIG_DIR" \
ANCHOR_DIR="$ANCHOR_DIR" \
    "$PY" -I "$TESTS_DIR/verify.py"
rc=$?
kill "$HB" 2>/dev/null || true

if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    write_fail_reward
fi
exit 0
