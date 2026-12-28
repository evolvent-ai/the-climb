#!/usr/bin/env bash
set -euo pipefail

test -x /usr/local/bin/task_build_candidate
test -f /app/evaluate.py
test -x /app/bin/cupdlpx_candidate
test -f /app/data/public/suite.json
test -f /opt/task_grader/private/evaluation_suite_v3.json
test -f /opt/task_grader/private/development_feedback_suite_v3.json
python3 -c 'import highspy, numpy, scipy'
nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null
/opt/task_infra/healthcheck.sh
