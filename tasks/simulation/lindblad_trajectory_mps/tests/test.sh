#!/bin/bash
#
# VERIFIER entrypoint — the narrow trusted wrapper required by the grader
# import boundary: reset PATH to system directories, scrub the Python
# environment, and execute the image-baked root-owned verifier with
# isolated-mode system Python.
#
# Why it has to be this narrow. The agent image puts /app/.venv/bin first on
# PATH so the AGENT's own tools resolve, and /app plus that venv are both
# agent-writable. A verifier that inherits them runs as root with an
# agent-controlled directory ahead of the system binaries on PATH, and ahead of
# the standard library on sys.path for anything that sets PYTHONPATH. `-I` drops
# PYTHONPATH and the script directory, the explicit PATH drops /app/.venv/bin,
# and the unsets close the rest. The image no longer sets PYTHONPATH=/app at
# all; this wrapper is the second lock, not the only one.
#
# `-B` is separate and load-bearing: `-I` implies `-E`, so the image's
# PYTHONDONTWRITEBYTECODE stops being honoured and only the flag keeps
# __pycache__ out of the root-owned grader tree.
#
# Everything else — loop-test drain, APP_DIR fallback, fail-closed rewards — lives
# in /opt/task_grader/verify.py, which is root-owned 0700 inside the
# digest-pinned image.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV
/usr/local/bin/python3 -I -B /opt/task_grader/verify.py
