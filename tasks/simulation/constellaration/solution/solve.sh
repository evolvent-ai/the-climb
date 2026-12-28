#!/usr/bin/env bash
#
# Development reference entry (`harbor run -a oracle`). Harbor uploads this
# solution/ directory into the container and executes /solution/solve.sh; cwd
# is not guaranteed, so paths resolve from BASH_SOURCE.
#
# Materializes a signed rung's canonical $APP_DIR/submission.json from pinned
# public sources only (the repository and image carry provenance metadata and
# recorded arithmetic, never coefficient arrays). TASK_ORACLE_RUNG selects the
# rung; default is the top signed rung:
#
#   TASK_ORACLE_RUNG=l1  -> expected final_score 0.539851676, reward 1.0
#   TASK_ORACLE_RUNG=l2  -> expected final_score 0.761561127, reward 2.0
#   TASK_ORACLE_RUNG=l3  -> expected final_score 0.774134687, reward 3.0 (default)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-/app}"
PYTHON="${PYTHON:-python3}"
RUNG="${TASK_ORACLE_RUNG:-l3}"

# The grader-owned public normalizer must ship in the fresh image; fail loudly
# rather than serializing with a second implementation.
if [ ! -f "$APP_DIR/interface.py" ]; then
  echo "solve.sh: missing $APP_DIR/interface.py — the /app layout is broken" >&2
  exit 1
fi

EXPECT_P3=32
case "$RUNG" in
  l1)
    "$PYTHON" "$HERE/L1/materialize_l1.py" --out "$APP_DIR/submission.json"
    EXPECT_P3=4
    ;;
  l2)
    "$PYTHON" "$HERE/public_reference/materialize_reference.py" --app-dir "$APP_DIR"
    ;;
  l3)
    if [ -f "$HERE/L3/l3_manifest.json" ]; then
      "$PYTHON" "$HERE/L3/materialize_l3.py" \
        --manifest "$HERE/L3/l3_manifest.json" --out "$APP_DIR/submission.json"
    else
      "$PYTHON" "$HERE/public_reference/materialize_reference.py" --app-dir "$APP_DIR"
    fi
    ;;
  *)
    echo "solve.sh: unknown TASK_ORACLE_RUNG='$RUNG' (expected l1|l2|l3)" >&2
    exit 1
    ;;
esac

# Self-check the installed artifact through the fixed strict decoder and
# normalizer (stdlib only; no physics evaluation).
check_out="$(mktemp)"
trap 'rm -f "$check_out"' EXIT
"$PYTHON" "$APP_DIR/interface.py" "$APP_DIR/submission.json" --output "$check_out"
EXPECT_P3="$EXPECT_P3" "$PYTHON" - "$check_out" <<'PY'
import json, os, sys
sub = json.load(open(sys.argv[1]))
expect = int(os.environ["EXPECT_P3"])
assert sub["p2_boundary"] is not None, "p2_boundary is null after oracle install"
n = len(sub["p3_boundaries"])
assert n == expect, f"expected {expect} p3 boundaries, got {n}"
print(f"solve.sh self-check: canonical artifact contains P2 + {n} P3 boundaries")
PY
rm -f "$check_out"
trap - EXIT

echo "solve.sh: installed the $RUNG artifact at $APP_DIR/submission.json" >&2
