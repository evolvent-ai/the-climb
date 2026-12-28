#!/bin/bash
#
# VERIFIER entrypoint — the narrow trusted wrapper required by the
# grader import-boundary contract: reset PATH to system directories,
# scrub the Python environment, and execute the image-baked root-owned
# verifier with isolated-mode system Python. All other verifier logic
# (loop-test drain, APP_DIR fallback, fail-closed rewards) lives in
# /opt/task_grader/verify.py.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV
/usr/local/bin/python3 -I /opt/task_grader/verify.py
