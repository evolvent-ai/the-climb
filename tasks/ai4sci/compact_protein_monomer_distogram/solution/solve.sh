#!/usr/bin/env bash
#
# Harbor `-a oracle` compatibility entry and maintainer helper.
#
# Default oracle behavior:
#   install one source-only, config-bearing reference rung (L3 by default: the
#   strongest signed rung) as the agent submission. The normal Harbor verifier
#   then retrains through the standard interface -> runner -> scorer path
#   against that /app.
#
# Maintainer behavior:
#   set TASK_SOLVE_RUN_VERIFY=1 to run the official verifier path from this script.
#   TASK_SOLVE_RUNG may be L1, L2, L3, or all; TASK_SOLVE_REPEAT controls repeats.
#
# This does not make the task "solved": L1/L2/L3 score.value fields and the L4
# horizon are signed by tests/sign_ladder.py on the pinned hidden registry.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-/app}"
RUNG="${TASK_SOLVE_RUNG:-L3}"

install_rung() {
    local rung="$1"
    case "$rung" in
        L1|L2|L3) ;;
        *) echo "solve.sh: TASK_SOLVE_RUNG must be L1, L2, L3, or all; got '$rung'" >&2; exit 2 ;;
    esac
    # SOURCE ONLY. Under kind=train_eval the verifier rebuilds a source-only /app
    # and retrains from it, so any checkpoint here would be ignored. The rung's
    # own train.py is what makes the oracle reproducible.
    cp "$HERE/$rung/model.py" "$APP_DIR/model.py"
    cp "$HERE/$rung/train.py" "$APP_DIR/train.py"
    cp "$HERE/$rung/config.yaml" "$APP_DIR/config.yaml"
    if [ "$rung" = "L2" ]; then
        cp "$HERE/rung_trainer.py" "$APP_DIR/rung_trainer.py"
    else
        rm -f -- "$APP_DIR/rung_trainer.py"
    fi
    echo "solve.sh: installed $rung reference source with config.yaml into $APP_DIR" >&2
}

run_verifier_once() {
    local rung="$1"
    local run_id="$2"
    local tests_dir="${TASK_TESTS_DIR:-/tests}"
    local log_root="${TASK_SOLVE_LOG_DIR:-/tmp/task_solve_logs}"
    local log_dir="$log_root/$rung/run_$run_id"
    if [ ! -x "$tests_dir/test.sh" ] && [ ! -f "$tests_dir/test.sh" ]; then
        echo "solve.sh: TASK_SOLVE_RUN_VERIFY=1 but $tests_dir/test.sh is missing" >&2
        exit 2
    fi
    mkdir -p "$log_dir"
    APP_DIR="$APP_DIR" TESTS_DIR="$tests_dir" LOG_DIR="$log_dir" bash "$tests_dir/test.sh"
    echo "solve.sh: verifier run logged under $log_dir" >&2
}

run_rung() {
    local rung="$1"
    install_rung "$rung"
    if [ "${TASK_SOLVE_RUN_VERIFY:-0}" = "1" ]; then
        local repeat="${TASK_SOLVE_REPEAT:-1}"
        local i=1
        while [ "$i" -le "$repeat" ]; do
            run_verifier_once "$rung" "$i"
            i=$((i + 1))
        done
    fi
}

if [ "$RUNG" = "all" ]; then
    run_rung L1
    run_rung L2
    run_rung L3
else
    run_rung "$RUNG"
fi
