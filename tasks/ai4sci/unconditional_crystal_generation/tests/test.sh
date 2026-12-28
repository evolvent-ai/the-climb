#!/usr/bin/env bash
#
# Thin entrypoint for the authoritative clean-train verifier.
set -uo pipefail

LOG="${LOG_DIR:-/logs/verifier}"
if [ -L "$LOG" ]; then
    echo "WARN: LOG_DIR is a symlink; using /logs/verifier" >&2
    LOG="/logs/verifier"
fi
APP_DIR="${APP_DIR:-/app}"
# When the submission is staged under /logs/artifacts/app, score that copy.
if [ ! -f "$APP_DIR/generator.py" ] && [ -f /logs/artifacts/app/generator.py ]; then
    APP_DIR="/logs/artifacts/app"
fi
TESTS_DIR="${TESTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
INPUTS_DIR="${TASK_INPUTS_DIR:-/inputs}"
REFERENCE_POOL="${TASK_REFERENCE_POOL:-$INPUTS_DIR/reference_pool}"
umask 077
mkdir -p "$LOG"
chmod 0700 "$LOG" 2>/dev/null || true
rm -f "$LOG/reward.json" "$LOG/reward_detail.json" \
  "$LOG/infrastructure_error.json" "$LOG/evaluation_stderr.log"

# Formal verification never accepts local subset/debug overrides.
unset TASK_DEBUG_ALLOW_SUBSET
unset TASK_RETRAIN_BUDGET_OVERRIDE_SEC TASK_SAMPLES_OVERRIDE
unset TASK_HEADLINE_SEEDS_OVERRIDE TEST_N_SAMPLES
unset FIXED_FILES_JSON HANDOUT_DIR
unset TASK_INTERNAL_FIXED_FILES_JSON TASK_INTERNAL_HANDOUT_DIR
unset TASK_RETRAIN_DATA_DIR TASK_RELAXER_PATH TASK_FRAMEWORK_ROOT TASK_PREBUILT_VENV
unset PROJECT_ROOT HIDDEN_DIR HIDDEN_SEED

write_infrastructure_failure() {
    python3 -I - "$LOG" "${1:-verifier process produced no result}" <<'PY' || true
import json, os, sys
log, error = sys.argv[1], sys.argv[2]
detail = {
    "infrastructure_error": True,
    "error": error,
}
os.makedirs(log, exist_ok=True)
with open(f"{log}/infrastructure_error.json", "w") as f:
    json.dump(detail, f, indent=2)
PY
}

# Infrastructure failures fail closed like every shell fallback: a single-key
# reward.json with zero reward and flat zero diagnostics. The error message
# stays in infrastructure_error.json.
write_fail_reward() {
    python3 -I - "$LOG" <<'PY' || true
import json, os, sys
log = sys.argv[1]
os.makedirs(log, exist_ok=True)
with open(os.path.join(log, "reward.json"), "w") as f:
    json.dump({"reward": 0.0}, f)
with open(os.path.join(log, "reward_detail.json"), "w") as f:
    json.dump({"reward": 0.0, "sun_score": 0.0, "l1_clear": 0, "l2_clear": 0,
               "l3_clear": 0, "ladder_progress": 0.0, "horizon_index": 0.0,
               "correctness": 0, "infrastructure_error": 1}, f, indent=2)
PY
    mkdir -p "${ARTIFACTS_DIR:-/logs/artifacts}" 2>/dev/null || true
    cp "$LOG/infrastructure_error.json" \
        "${ARTIFACTS_DIR:-/logs/artifacts}/infrastructure_error.json" 2>/dev/null || true
}

# The daemon's drain SIGKILLs only the in-flight oracle's process group. The
# supervised loop-test worker and its scoring workers run in their own sessions,
# so they would keep all four GPUs busy through the clean retrain. Kill them by
# their root-owned grader script paths, then remove the scratch trees they can
# no longer clean up. No scored work of this verifier has started yet.
reap_stale_loop-test_work() {
    python3 -I - <<'PY' || true
import os, shutil, signal, stat, tempfile, time

GRADER_SCRIPTS = {"/opt/task_grader/loop_test_cli.py", "/opt/task_grader/score_worker.py"}

def grader_processes():
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == os.getpid():
            continue
        try:
            with open(f"/proc/{name}/cmdline", "rb") as handle:
                argv = handle.read().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        if GRADER_SCRIPTS.intersection(argv):
            found.append(int(name))
    return found

victims = grader_processes()
for pid in victims:
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
deadline = time.monotonic() + 30
while victims and grader_processes() and time.monotonic() < deadline:
    time.sleep(0.1)
if victims:
    # The driver releases a killed process's CUDA context asynchronously.
    time.sleep(10)
if os.geteuid() == 0 and not grader_processes():
    # Match loop_test_cli's abandoned scratch set. Executor staging starts as
    # root, then belongs to candidate UID 65534; the other trees stay root-owned.
    temp = tempfile.gettempdir()
    for parent, prefix, owners in (("/models", "loop_test_crystalgen_", (0,)),
                                   ("/models", "loop_test_executor_probe_", (0,)),
                                   (temp, "task_sun_mlff_", (0,)),
                                   ("/tmp", "task_sun_mlff_", (0,)),
                                   (temp, "task_candidate_output_", (0, 65534)),
                                   ("/tmp", "task_candidate_output_", (0, 65534))):
        try:
            names = os.listdir(parent)
        except OSError:
            continue
        for name in names:
            path = os.path.join(parent, name)
            try:
                info = os.lstat(path)
            except OSError:
                continue
            if (name.startswith(prefix) and stat.S_ISDIR(info.st_mode)
                    and info.st_uid in owners):
                shutil.rmtree(path, ignore_errors=True)
PY
}

# Stop loop-test feedback before trusted grading. Fail closed: an unreachable
# daemon could leave an oracle running beside the clean retrain.
if ! loop-test drain >&2; then
    echo "FAIL: could not drain the loop-test service" >&2
    write_infrastructure_failure "could not drain the loop-test service"
    write_fail_reward
    exit 0
fi
reap_stale_loop-test_work

# Keep long-running remote exec streams active. A Python sleeper has no child
# process that could retain stdout after the heartbeat is stopped.
python3 -I -u - <<'PY' &
import time

started = time.monotonic()
print("[verifier] running", flush=True)
while True:
    time.sleep(60)
    print(f"[verifier] alive elapsed={int(time.monotonic() - started)}s", flush=True)
PY
HEARTBEAT_PID=$!
VERIFIER_PID=""
stop_child_bounded() {
    local child="$1" attempt
    kill "$child" 2>/dev/null || true
    # The Python supervisor gets its TERM/KILL/reap grace. Never wait forever
    # if the interpreter itself cannot respond (e.g. an uninterruptible I/O).
    for attempt in {1..150}; do
        if ! kill -0 "$child" 2>/dev/null; then
            wait "$child" 2>/dev/null || true
            return
        fi
        sleep 0.1
    done
    kill -KILL "$child" 2>/dev/null || true
    for attempt in {1..10}; do
        if ! kill -0 "$child" 2>/dev/null; then
            wait "$child" 2>/dev/null || true
            return
        fi
        sleep 0.1
    done
}
cleanup_heartbeat() {
    if [ -n "${HEARTBEAT_PID:-}" ]; then
        stop_child_bounded "$HEARTBEAT_PID"
        HEARTBEAT_PID=""
    fi
}
cleanup_verifier() {
    cleanup_heartbeat
    if [ -n "${VERIFIER_PID:-}" ]; then
        stop_child_bounded "$VERIFIER_PID"
        VERIFIER_PID=""
    fi
}
trap cleanup_verifier EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

LOG_DIR="$LOG" APP_DIR="$APP_DIR" TESTS_DIR="$TESTS_DIR" \
TASK_INPUTS_DIR="$INPUTS_DIR" TASK_REFERENCE_POOL="$REFERENCE_POOL" \
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false \
    python3 -I "$TESTS_DIR/verify.py" 2>"$LOG/evaluation_stderr.log" &
VERIFIER_PID=$!
# Waiting on a background child lets INT/TERM run the cleanup trap promptly.
wait "$VERIFIER_PID"
rc=$?
VERIFIER_PID=""
cleanup_heartbeat
cat "$LOG/evaluation_stderr.log" >&2 || true

if [ ! -f "$LOG/reward.json" ] && [ ! -f "$LOG/infrastructure_error.json" ]; then
    echo "FAIL: verify.py left no result (rc=$rc)" >&2
    write_infrastructure_failure
fi

if [ -f "$LOG/infrastructure_error.json" ]; then
    write_fail_reward
fi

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
