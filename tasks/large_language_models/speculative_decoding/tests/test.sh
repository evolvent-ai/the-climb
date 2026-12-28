#!/bin/bash
# Harbor test entrypoint: run the final verifier (writes $LOG_DIR/reward.json).
set -uo pipefail
TRUSTED_PYTHON=/opt/specdec-venv/bin/python
export PATH=/opt/specdec-venv/bin:/usr/local/bin:/usr/bin:/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "$0")" && pwd)}"
export LOG_DIR="${LOG_DIR:-/logs/verifier}"
export APP_DIR="${APP_DIR:-/app}"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/reward.json" "$LOG_DIR/reward_detail.json"
# Feedback runs outside the agent jail and must release its resources before
# the final verifier captures source or starts the fresh rebuild.
if ! "$TRUSTED_PYTHON" -I /usr/local/bin/loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    printf '%s\n' '{"reward": 0.0}' > "$LOG_DIR/reward.json"
    exit 0
fi
exec "$TRUSTED_PYTHON" -I "$TESTS_DIR/verify.py"
