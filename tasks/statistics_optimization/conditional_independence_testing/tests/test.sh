#!/usr/bin/env bash
set -uo pipefail

LOG="${LOG_DIR:-/logs/verifier}"
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
APP_DIR="${APP_DIR:-/app}"
mkdir -p "$LOG"
rm -f "$LOG/reward.json" "$LOG/reward_detail.json"

if ! drain_err="$(loop-test drain 2>&1)"; then
    printf '%s\n' "$drain_err" >&2
    "${TASK_GRADER_PYTHON:-python3}" -I - "$LOG" "$drain_err" <<'PY'
import json, os, sys
os.makedirs(sys.argv[1], exist_ok=True)
err = sys.argv[2].strip()
msg = (f"loop-test drain failed: {err}" if err else "loop-test drain failed")[:2000]
with open(os.path.join(sys.argv[1], "reward.json"), "w", encoding="utf-8") as handle:
    json.dump({"reward": 0.0}, handle)
with open(os.path.join(sys.argv[1], "reward_detail.json"), "w", encoding="utf-8") as handle:
    json.dump(
        {
            "reward": 0.0,
            "evaluation_completed": False,
            "infra_error": msg,
            "submission_error": None,
        },
        handle,
        indent=2,
        sort_keys=True,
    )
PY
    exit 0
fi

APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" LOG_DIR="$LOG" \
    "${TASK_GRADER_PYTHON:-python3}" -I "$TESTS_DIR/verify.py"
