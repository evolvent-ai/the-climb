#!/bin/bash
set -euo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONSTARTUP PYTHONHOME VIRTUAL_ENV
# Harbor 0.15 parses reward files even when the script exits nonzero.
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/reward_detail.json
printf '%s\n' '{"reward":0.0}' > /logs/verifier/reward.json
printf '%s\n' '{"reward":0.0,"evaluation_completed":false,"budget_failure":"final_entry_not_completed"}' > /logs/verifier/reward_detail.json
exec /usr/bin/python3 -I /opt/task_grader/noc/tests/research_budget.py final
