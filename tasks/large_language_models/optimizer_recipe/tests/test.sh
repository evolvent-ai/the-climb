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

TRUSTED_PYTHON=/opt/optrec-venv/bin/python
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [ "${1:-}" = "--selfcheck" ]; then
    exec "$TRUSTED_PYTHON" -I "$TESTS_DIR/selfcheck.py"
fi

LOG="${LOG_DIR:-/logs/verifier}"
if [ -L "$LOG" ]; then
    echo "WARN: LOG_DIR is a symlink; using /logs/verifier" >&2
    LOG="/logs/verifier"
fi
APP_DIR="${APP_DIR:-/app}"
# Harbor separate verifier uploads artifacts under /logs/artifacts.
if [ ! -f "$APP_DIR/climb/optimizer.py" ] && [ -f /logs/artifacts/app/climb/optimizer.py ]; then
    APP_DIR="/logs/artifacts/app"
fi
umask 077
mkdir -p "$LOG"
chmod 0700 "$LOG" 2>/dev/null || true
rm -f "$LOG/reward.json" "$LOG/reward_detail.json"

# The formal verifier never honours debug/override knobs.
unset TASK_HIDDEN_EVAL_DIR TASK_INTERNAL_ALLOW_ALT_EVAL

# Last-resort zero reward if verify.py can't even start; verify.py itself
# fail-closes internally.
write_fail_reward() {
    printf '%s\n' '{"reward": 0.0}' > "$LOG/reward.json" || true
}

# Stop feedback and reap any in-flight oracle before trusted grading. This is
# the OTHER half of GPU reclaim, and the half --die-with-parent cannot cover:
# the jail teardown kills the agent's own pid namespace, but an loop-test call
# still running when the agent was collected belongs to the DAEMON, not the
# agent, so it survives with its CUDA context. Here that context holds a
# checkpoint's worth of BPB-eval memory, and the verifier's next act is an
# 8-GPU from-scratch rebuild in this same container. Fail-closed: an oracle we
# cannot drain may still be writing, so scoring must not proceed.
if ! "$TRUSTED_PYTHON" -I /usr/local/bin/loop-test drain; then
    echo "FAIL: could not drain the loop-test oracle" >&2
    write_fail_reward
    exit 0
fi

# ---- Heartbeat -------------------------------------------------------------
# The rebuild is a multi-hour 8-GPU pretraining run whose progress goes to the
# stderr file below, so this stream can sit silent for an hour at a time. A
# stream silent that long gets terminated by the runtime, which fails the trial
# and makes harbor re-run the WHOLE verifier -- another 8-GPU-hour per retry.
# One line a minute keeps it alive. Killed as soon as verify.py returns; the
# trap covers every exit path. Copied from dfa_optimization/tests/test.sh:89.
( while true; do sleep 60; echo "[heartbeat] verifier running ($(date -u +%H:%M:%S)Z)"; done ) &
HB=$!
trap 'kill "$HB" 2>/dev/null || true' EXIT

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false \
    "$TRUSTED_PYTHON" -I "$TESTS_DIR/verify.py" 2>"$LOG/evaluation_stderr.log"
rc=$?
kill "$HB" 2>/dev/null || true
cat "$LOG/evaluation_stderr.log" >&2 || true

if [ "$rc" -ne 0 ] || [ ! -f "$LOG/reward.json" ]; then
    echo "FAIL: verify.py failed or left no reward.json (rc=$rc)" >&2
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
