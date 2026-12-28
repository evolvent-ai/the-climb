#!/bin/bash
set -euo pipefail

# Scope the isolated interpreter to the trusted control chain.
export PATH=/opt/task_grader/runtime:/usr/local/bin:/usr/bin:/bin
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONSTARTUP
exec /bin/bash /opt/task_infra/healthcheck.sh "$@"
