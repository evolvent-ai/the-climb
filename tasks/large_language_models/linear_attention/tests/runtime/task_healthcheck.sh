#!/bin/bash
set -euo pipefail

# Scope the isolated interpreter shim to this trusted control chain. Candidate
# shells and training retain their own interpreter and explicit source imports.
export PATH=/opt/task_grader/runtime:/usr/local/bin:/usr/bin:/bin
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONSTARTUP
exec /bin/bash /opt/task_infra/healthcheck.sh "$@"
