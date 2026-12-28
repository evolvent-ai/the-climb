#!/usr/bin/env bash
set -uo pipefail

# VERIFIER entrypoint. This wrapper is the grader's import boundary: /app is
# agent-writable and this script runs as root, so the Python environment is
# scrubbed and the interpreter pinned before any grader code is imported.
# Without this, an agent-planted /app/numpy.py executes as uid 0 and can read
# the hidden holdout under /opt/task_grader at import time, before
# evaluate._scan_forbidden_source() runs. Mirrors
# tasks/simulation/constellaration/tests/test.sh.
export PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV

# Absolute interpreter: with a scrubbed PATH, `python3` must not be resolvable
# from anything the agent controls. TASK_PY is baked by the Dockerfile; the
# fallback keeps this script runnable outside the image (author-side checks).
TASK_PY="${TASK_PY:-/opt/conda/bin/python3}"
[ -x "$TASK_PY" ] || TASK_PY="$(command -v python3)"

LOG="${LOG_DIR:-/logs/verifier}"
APP_DIR="${APP_DIR:-/app}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mkdir -p "$LOG"

# -I = isolated mode (ignores PYTHONPATH/PYTHONHOME, drops the user site dir, and
# does not prepend the script's directory to sys.path -- verify.py inserts
# TESTS_DIR itself). -B replaces PYTHONDONTWRITEBYTECODE, which -I would ignore
# because -I implies -E. LOG_DIR/APP_DIR/TESTS_DIR are not PYTHON*-prefixed, so
# -E leaves them intact.
LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
    "$TASK_PY" -I -B "$TESTS_DIR/verify.py" 2>"$LOG/evaluation_stderr.log"
rc=$?
cat "$LOG/evaluation_stderr.log" >&2 || true

if [ ! -f "$LOG/reward.json" ]; then
    "$TASK_PY" -I -B - "$LOG" <<'PY'
import json
import os
import sys
log = sys.argv[1]
os.makedirs(log, exist_ok=True)
with open(f"{log}/reward.json", "w") as f:
    json.dump({"reward": 0.0}, f)
with open(f"{log}/reward_detail.json", "w") as f:
    json.dump({"reward": 0.0, "correctness": 0}, f)
PY
fi

exit 0
