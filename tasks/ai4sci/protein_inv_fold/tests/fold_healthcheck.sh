#!/usr/bin/env bash
set -euo pipefail
/usr/local/bin/task_healthcheck.sh
exec /opt/pif-venv/bin/python -I /opt/task_grader/fold_service.py ensure
