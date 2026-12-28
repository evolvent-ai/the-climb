#!/usr/bin/env bash
set -euo pipefail
# Restore only the public task trees after the shared launcher masks /opt,
# while preserving non-/opt harness binds (TASK_BIND_RO / TASK_BIND_RW).
for name in ${!HC_@}; do unset "$name"; done
export TASK_TESTS_DIR=/opt

_allow_bind() {
  case "$1" in
    /|/opt|/opt/*) return 1 ;;
  esac
  local resolved
  resolved="$(realpath -m -- "$1" 2>/dev/null || python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$1" 2>/dev/null)" || return 1
  case "$resolved" in
    /|/opt|/opt/*) return 1 ;;
    *) return 0 ;;
  esac
}

ro='/opt/task-build-inputs /opt/task-runtime /opt/task-tools /opt/task-data'
for p in ${TASK_BIND_RO:-}; do
  if _allow_bind "$p"; then ro="$ro $p"; fi
done
rw=''
for p in ${TASK_BIND_RW:-}; do
  if _allow_bind "$p"; then rw="${rw:+$rw }$p"; fi
done
export TASK_BIND_RO="$ro"
if [ -n "$rw" ]; then export TASK_BIND_RW="$rw"; else unset TASK_BIND_RW; fi
exec /opt/task_infra/bwrap_launch.sh "$@"
