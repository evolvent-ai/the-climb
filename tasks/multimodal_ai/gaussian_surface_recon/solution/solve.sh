#!/usr/bin/env bash
# Install a frozen reference for Harbor oracle validation. The verifier refits it
# from source and independently evaluates the resulting meshes and renders.
# TASK_ORACLE_RUNG selects L1/L2/L3 (default L3); calibration.json records the
# measured distributions against which this independent replay is checked.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="${APP_DIR:-/app}"
RUNG="${TASK_ORACLE_RUNG:-L3}"

case "$RUNG" in
  L1|L2|L3) ;;
  *) echo "solve.sh: unknown TASK_ORACLE_RUNG='$RUNG' (expected L1|L2|L3)" >&2; exit 1 ;;
esac

# The fixed interface must ship in the image; fail loudly rather than staging a rung into a broken
# layout and letting the verifier report a low score for the wrong reason.
if [ ! -f "$APP/interface.py" ]; then
  echo "solve.sh: missing $APP/interface.py -- the /app layout is broken" >&2
  exit 1
fi
if [ ! -f "$HERE/$RUNG/install.sh" ]; then
  echo "solve.sh: missing $HERE/$RUNG/install.sh -- solution/ was not uploaded intact" >&2
  exit 1
fi

# Use the agent's venv EXPLICITLY: harbor priv-drops through a login shell that resets PATH.
PY="/app/.venv/bin/python3"; [ -x "$PY" ] || PY=python3

echo "[solve] staging reference rung $RUNG into $APP (install.sh: stage + CUDA ext build)"
PY="$PY" bash "$HERE/$RUNG/install.sh" "$APP"

# Self-check the staged submission the same way the grader will reach it: the method package must
# import, and config.yaml must be present and parseable. This turns a staging failure into an
# immediate loud error instead of a mysterious zero eight hours later.
echo "[solve] self-check in the agent venv:"
(cd "$APP" && "$PY" - <<'PY'
import importlib, os, sys
import method
cfg = os.path.join(os.getcwd(), "config.yaml")
assert os.path.isfile(cfg), "config.yaml missing from /app after staging"
try:
    import yaml
    with open(cfg) as fh:
        loaded = yaml.safe_load(fh)
    assert isinstance(loaded, dict) and loaded, "config.yaml did not parse to a non-empty mapping"
    print(f"[solve] self-check: method package OK ({method.__name__}); config.yaml has "
          f"{len(loaded)} top-level key(s)")
except ImportError:
    print(f"[solve] self-check: method package OK ({method.__name__}); config.yaml present "
          "(yaml unavailable, not parsed)")
PY
)

# Status is free. TASK_ORACLE_SUBMIT=1 exercises a complete feedback call before
# final verification; this requires an additional full-protocol measurement.
if [ "${TASK_ORACLE_SUBMIT:-0}" = "1" ]; then
    command -v loop-test >/dev/null
    test -S "${TASK_SOCK:-/run/task/loop-test.sock}"
    echo "[solve] loop-test status:"; loop-test status
    echo "[solve] loop-test submit (re-runs the staged method over the full hidden protocol):"
    loop-test submit
elif command -v loop-test >/dev/null 2>&1 && [ -S "${TASK_SOCK:-/run/task/loop-test.sock}" ]; then
    echo "[solve] loop-test status:"; loop-test status
fi
echo "[solve] installed the $RUNG rung at $APP -- the verifier now re-runs it over the full hidden protocol."
