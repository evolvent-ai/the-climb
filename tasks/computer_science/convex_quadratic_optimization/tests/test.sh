#!/usr/bin/env bash
#
# VERIFIER entrypoint. Thin wrapper around tests/verify.py, which owns
# the whole authoritative pipeline: source-only gate (size cap + py_compile),
# fixed held-out reconstruction and certificate validation, jailed checkpoint-stream re-run,
# source-bound precomputed ladder anchors, independent target-AUC scoring,
# ladder + horizon,
# and a flat reward.json. In this task
# the verifier runs co-resident IN the agent's container (environment_mode="shared"),
# so this wrapper just sets the directory env and hands off. verify.py is
# fail-closed: it writes a field-complete all-zero reward.json and exits 0 on
# every failure path.
set -uo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export NPY_DISABLE_CPU_FEATURES=AVX,AVX2,AVX512CD,AVX512F,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_KNL,AVX512_KNM,AVX512_SKX,AVX512_SPR,F16C,FMA3,POPCNT,SSE41,SSE42,SSSE3

LOG="${LOG_DIR:-/logs/verifier}"
APP_DIR="${APP_DIR:-/app}"
# Fallback for a separate-mode harness that uploads collected artifacts under
# /logs/artifacts; in shared mode APP_DIR=/app is already correct.
if [ ! -f "$APP_DIR/solver.py" ] && [ -f /logs/artifacts/app/solver.py ]; then
    APP_DIR="/logs/artifacts/app"
fi
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
# Ladder anchors are loaded from one source-bound fixed-panel signing receipt.
mkdir -p "$LOG"

# Last-resort all-zero reward if verify.py cannot even start (e.g. interpreter
# missing). verify.py itself fail-closes on every internal error path.
write_fail_reward() {
    /opt/conda/bin/python3 -I - "$LOG" <<'PY' || true
import json, sys
log = sys.argv[1]
reward = {
    "reward": 0.0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0,
    "horizon_index": 0.0,
    "dynamics_train_wall_sec": 0.0, "dynamics_steps": 0,
    "dynamics_tokens": 0, "dynamics_infer_wall_sec": 0.0,
    "correctness": 0,
    "regression": 0,
    "refs_available": 0,
    "refs_monotonic": 0,
    "refs_signed": 0,
    "release_blocked": 1,
}
reward = {k: v for k, v in reward.items() if isinstance(v, (int, float))}
import os
os.makedirs(log, exist_ok=True)
with open(f"{log}/reward.json", "w") as f:
    json.dump({"reward": 0.0}, f, indent=2)
with open(f"{log}/reward_detail.json", "w") as f:
    json.dump(reward, f, indent=2)
PY
}

# Stop feedback and wait for any in-flight oracle process before trusted grading.
if ! /opt/conda/bin/python3 -I /usr/local/bin/loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    write_fail_reward
    exit 0
fi

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
    /opt/conda/bin/python3 -I "$TESTS_DIR/verify.py"
rc=$?

# verify.py always writes reward.json and exits 0. If it somehow did not, emit
# the all-zero reward so Harbor never sees a missing file.
if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    write_fail_reward
fi
exit 0
