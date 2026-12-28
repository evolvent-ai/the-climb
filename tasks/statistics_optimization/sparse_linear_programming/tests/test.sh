#!/usr/bin/env bash
set -uo pipefail

LOG="${LOG_DIR:-/logs/verifier}"
APP="${APP_DIR:-/app}"
TESTS="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mkdir -p "$LOG"
rm -f "$LOG/reward.json" "$LOG/reward_detail.json"
# A killed verifier cannot leave a previous successful reward behind.
printf '%s\n' '{"reward": 0.0}' > "$LOG/reward.json"

if ! loop-test drain; then
  printf '%s\n' '{"reward": 0.0}' > "$LOG/reward.json"
  exit 0
fi

LOG_DIR="$LOG" APP_DIR="$APP" TESTS_DIR="$TESTS" /usr/bin/python3 -I "$TESTS/verify.py"
