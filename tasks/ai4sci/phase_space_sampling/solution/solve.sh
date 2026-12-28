#!/usr/bin/env bash
# `harbor run -a oracle` entry: install a reference rung as the submission.
#
# Defaults to L3 (the strongest rung) so the oracle sanity run exercises the whole
# path: retrain under the wall, sample without the matrix element, grader-side
# scoring. Override with:  TASK_SOLVE_RUNG=L1 solution/solve.sh
set -euo pipefail
RUNG="${TASK_SOLVE_RUNG:-L3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/$RUNG"
APP="${APP_DIR:-/app}"
[ -d "$SRC" ] || { echo "no such rung: $RUNG" >&2; exit 1; }
for f in "$SRC"/*.py "$SRC"/config.yaml; do
    cp "$f" "$APP/$(basename "$f")"
done
echo "[solve] installed $RUNG into $APP: $(ls "$SRC" | tr '\n' ' ')"
