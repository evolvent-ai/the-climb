#!/usr/bin/env bash
#
# Development reference entry (`harbor run -a oracle`). Harbor uploads this solution/ directory
# into the container and executes /solution/solve.sh; cwd is not guaranteed, so paths resolve from
# BASH_SOURCE.
#
# Stages a signed rung's training-free sampler as the /app submission. The verifier then re-runs
# that source through the counted teacher, so an oracle run is the sanity gate on the verifier's
# own metric: if the measured FID does not land on the rung's signed anchor, either the rung or
# the metric is wrong. TASK_ORACLE_RUNG selects the rung; default is the top signed rung:
#
#   TASK_ORACLE_RUNG=L1  -> UniPC,  expected FID@6 8.75,   reward 1.0
#   TASK_ORACLE_RUNG=L2  -> DSS,    expected FID@6 6.99,   reward 2.0
#   TASK_ORACLE_RUNG=L3  -> AB2/AM2 PEC multistep, expected FID@6 6.3774, reward 3.0 (default)
#
# The metric is lower-is-better, so a rung PASSES by landing at or below its anchor. Every rung is
# a deterministic fixed-seed sampler, so unlike a task with re-fitting there is no run-to-run noise
# floor to allow for -- a visible gap means a real regression, not sampling variance.
#
# ladder_mode=precomputed: the verifier reads the SIGNED rung constants from
# tests/ladder/l*/meta.yaml and only re-runs the AGENT. This script is what puts a known rung IN
# the agent slot, which is what makes the oracle run interpretable at all.
#
# Offline reproduction of the SEARCHED coefficients themselves lives in scripts/multimodal_ai/diffusion_fast_sampling/ladder_src/
# (run against the released SiT-XL/2 checkpoint); this script only RUNS an already-searched rung.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="${APP_DIR:-/app}"
RUNG="${TASK_ORACLE_RUNG:-L3}"

case "$RUNG" in
  L1|L2|L3) ;;
  *) echo "solve.sh: unknown TASK_ORACLE_RUNG='$RUNG' (expected L1|L2|L3)" >&2; exit 1 ;;
esac

# The fixed interface must ship in the image; fail loudly rather than staging a rung into a broken
# layout and letting the verifier report a bad FID for the wrong reason.
if [ ! -f "$APP/interface.py" ]; then
  echo "solve.sh: missing $APP/interface.py -- the /app layout is broken" >&2
  exit 1
fi
if [ ! -f "$HERE/$RUNG/generator.py" ]; then
  echo "solve.sh: missing $HERE/$RUNG/generator.py -- solution/ was not uploaded intact" >&2
  exit 1
fi

# Stage the rung's generator.py plus every .py sidecar it imports. The sidecar set differs by rung
# (L1 carries only the solver module; L3 also carries its searched coefficients), so copy the whole
# .py surface rather than naming files per rung and drifting when a rung gains one. No rung holds
# network weights -- each reaches the frozen teacher only through the verifier-owned, call-counted
# net_fn.
echo "[solve] staging reference rung $RUNG into $APP"
cp "$HERE/$RUNG"/*.py "$APP/"

# Use the agent's venv EXPLICITLY: harbor 0.15.0 priv-drops the agent through a login shell that
# resets PATH (dropping the image's venv-first PATH), so a bare `python3` would miss numpy/torch.
PY="/app/.venv/bin/python3"; [ -x "$PY" ] || PY=python3

# Self-check through the FIXED interface, the same entry the grader uses: a light proxy-FID smoke
# plus the NFE-budget check over the frozen teacher. Kept light (n=512 @ nfe 6) so the oracle
# finishes well inside the agent timeout. The AUTHORITATIVE de-biased FID@6 against the hidden
# ImageNet-256 reference is produced by the VERIFIER; this proxy only tracks it, and catches a
# staging or import failure immediately instead of hours later. Use `--nfes 4,6,8 --n 5000` for a
# full local sweep.
echo "[solve] self-check through the fixed interface (proxy FID smoke + NFE budget):"
"$PY" "$APP/interface.py" --nfes 6 --n 512

# Co-resident loop-test probe: status is free; a submit re-runs this generator at the FULL verifier N
# (loop-test has no cheaper subset -- it scores exactly what the verifier scores), so it costs a
# complete graded run and spends one of the max_tests checks. Opt-in via TASK_ORACLE_SUBMIT=1.
if command -v loop-test >/dev/null 2>&1 && [ -S "${TASK_SOCK:-/run/task/loop-test.sock}" ]; then
    echo "[solve] === co-resident loop-test probe ==="
    echo "[solve] loop-test status:"; loop-test status || true
    if [ "${TASK_ORACLE_SUBMIT:-0}" = "1" ]; then
        echo "[solve] loop-test submit (full verifier N; returns {fid, valid, nfe_ok, memorization_ok}):"
        loop-test submit || true
    fi
fi
echo "[solve] installed the $RUNG rung at $APP -- the verifier now re-runs it at the full N."
