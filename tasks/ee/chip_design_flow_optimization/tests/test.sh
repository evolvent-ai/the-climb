#!/bin/bash
set -euo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV
rm -f /logs/verifier/reward.json /logs/verifier/reward_detail.json /logs/verifier/run_receipt.json
/usr/local/bin/python3 -I /opt/task_grader/verify.py
