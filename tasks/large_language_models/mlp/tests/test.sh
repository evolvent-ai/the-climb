#!/usr/bin/env bash
#
# VERIFIER entrypoint: thin wrapper around tests/verify.py (which owns the
# authoritative pipeline: frozen-file gate, source-only copy, from-scratch
# rebuild under the frozen frame, hidden-slice BPB grade, precomputed ladder,
# reward.json). verify.py is fail-closed (writes reward 0 + exits 0 on every
# failure), so this wrapper just sets directory env and hands off.
#
# `bash test.sh --selfcheck` instead runs the CPU fixture test
# (tests/selfcheck.py), which drives loop_test_cli.py against a fake /app.
set -uo pipefail
export PATH="/opt/task_grader/runtime:/opt/mlp-venv/bin:/usr/local/bin:/usr/bin:/bin"
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONSTARTUP
export PYTHONNOUSERSITE=1

TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ "${1:-}" = "--selfcheck" ]; then
    exec python3 "$TESTS_DIR/selfcheck.py"
fi

LOG="${LOG_DIR:-/logs/verifier}"
if [ -L "$LOG" ]; then
    echo "WARN: LOG_DIR is a symlink; using /logs/verifier" >&2
    LOG="/logs/verifier"
fi
APP_DIR="${APP_DIR:-/app}"
# Harbor separate verifier uploads artifacts under /logs/artifacts.
if [ ! -f "$APP_DIR/climb/mlp.py" ] && [ -f /logs/artifacts/app/climb/mlp.py ]; then
    APP_DIR="/logs/artifacts/app"
fi
umask 077
mkdir -p "$LOG"
chmod 0700 "$LOG" 2>/dev/null || true

# The formal verifier never honours debug/override knobs.
unset TASK_HIDDEN_EVAL_DIR TASK_INTERNAL_ALLOW_ALT_EVAL

# Last-resort zero reward if verify.py can't even start; verify.py itself
# fail-closes internally.
write_fail_reward() {
    python3 - "$LOG" <<'PY' || true
import json, os, sys
log = sys.argv[1]
os.makedirs(log, exist_ok=True)
with open(os.path.join(log, "reward.json"), "w") as f:
    json.dump({"reward": 0.0}, f, indent=2)
PY
}

# Stop feedback and reap any in-flight oracle before trusted grading. This is
# the OTHER half of GPU reclaim, and the half --die-with-parent cannot cover:
# the jail teardown kills the agent's own pid namespace, but an loop-test call
# still running when the agent was collected belongs to the DAEMON, not the
# agent, so it survives with its CUDA context on GPU 0. The verifier's first
# act is the contract probe, which builds the full 30-layer model on GPU 0,
# and its second is an 8-GPU from-scratch rebuild in this same container.
# Fail-closed: an oracle we cannot drain may still be writing, so scoring must
# not proceed.
if ! loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    write_fail_reward
    exit 0
fi

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false \
    python3 -I "$TESTS_DIR/verify.py" 2>"$LOG/evaluation_stderr.log"
rc=$?
cat "$LOG/evaluation_stderr.log" >&2 || true

if [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py left no reward.json (rc=$rc)" >&2
    write_fail_reward
fi

# Mirror non-secret diagnostics to /logs/artifacts for best-effort inspection.
ARTIFACT_ROOT="${ARTIFACTS_DIR:-/logs/artifacts}"
ARTIFACT_VERIFIER="$ARTIFACT_ROOT/verifier"
mkdir -p "$ARTIFACT_VERIFIER" 2>/dev/null || true
cp "$LOG/reward.json" "$ARTIFACT_VERIFIER/reward.json" 2>/dev/null || true
cp "$LOG/reward_detail.json" "$ARTIFACT_VERIFIER/reward_detail.json" 2>/dev/null || true
cp "$LOG/evaluation_stderr.log" "$ARTIFACT_VERIFIER/evaluation_stderr.log" 2>/dev/null || true
{
    printf 'app_dir=%s\n' "$APP_DIR"
    printf 'tests_dir=%s\n' "$TESTS_DIR"
    printf 'verify_rc=%s\n' "$rc"
} > "$ARTIFACT_VERIFIER/manifest.env" 2>/dev/null || true
exit 0
