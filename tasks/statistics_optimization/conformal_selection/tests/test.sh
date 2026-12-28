#!/usr/bin/env bash
set -uo pipefail

LOG="${LOG_DIR:-/logs/verifier}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
APP_DIR="${APP_DIR:-/app}"
mkdir -p "$LOG"
rm -f "$LOG/reward.json" "$LOG/reward_detail.json" \
      "$LOG/evaluation_receipt.json" "$LOG/ladder_receipt.json"

if ! APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" LOG_DIR="$LOG" \
    "${TASK_GRADER_PYTHON:-python3}" -I "$TESTS_DIR/verify.py"; then
    "${TASK_GRADER_PYTHON:-python3}" -I - "$LOG" <<'PY'
import json, os, sys
os.makedirs(sys.argv[1], exist_ok=True)
with open(os.path.join(sys.argv[1], "reward.json"), "w") as handle:
    json.dump({"reward": 0.0}, handle)
PY
    exit 0
fi
