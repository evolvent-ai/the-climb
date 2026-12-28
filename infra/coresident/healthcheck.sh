#!/usr/bin/env bash
# healthcheck.sh — ensure the loop-test oracle daemon is up. Runs as root, starts
# loop_test_server.py, and blocks until its unix socket answers a status probe (so
# the agent never races a missing or stale feedback channel). Idempotent: returns
# immediately when the existing daemon answers successfully.
#
# This is the native [environment.healthcheck] command: harbor 0.15.0 runs it as
# root during trial _prepare(), BEFORE agent setup and well before the agent's
# main process (and the bwrap launch wrapper) runs. All retries must pass before
# agent setup begins, so the daemon and its socket are guaranteed up before the
# agent — the launch wrapper no longer starts it.
#
# Config (env, all optional, defaults match loop_test_server.py): TASK_SOCK
# (/run/task/loop-test.sock), TASK_TESTS_DIR, TASK_APP_DIR, TASK_MAX_TESTS, TASK_SERVER (path
# to loop_test_server.py, default alongside this script), TASK_WAIT_SEC (60).
set -uo pipefail

TASK_SOCK="${TASK_SOCK:-/run/task/loop-test.sock}"
TASK_WAIT_SEC="${TASK_WAIT_SEC:-60}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_SERVER="${TASK_SERVER:-$HERE/loop_test_server.py}"
TASK_LOG="${TASK_LOG:-/var/log/loop-test.log}"
TASK_PIDFILE="${TASK_PIDFILE:-$TASK_SOCK.pid}"
TASK_ORACLE_PIDFILE="${TASK_ORACLE_PIDFILE:-$TASK_PIDFILE.oracle}"
TASK_DRAIN_TIMEOUT_SEC="${TASK_DRAIN_TIMEOUT_SEC:-30}"

mkdir -p "$(dirname "$TASK_SOCK")" "$(dirname "$TASK_LOG")" 2>/dev/null || true

probe_status() {
  TASK_SOCK="$TASK_SOCK" python3 - <<'PY'
import json, os, socket
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(1)
s.connect(os.environ["TASK_SOCK"])
s.sendall(b'{"action":"status"}\n')
reply = json.loads(s.makefile().readline())
raise SystemExit(0 if reply.get("ok") is True else 1)
PY
}

if [ -S "$TASK_SOCK" ]; then
  if probe_status 2>/dev/null; then
    echo "healthcheck: loop-test daemon healthy at $TASK_SOCK"
    exit 0
  fi
  # Never unlink an endpoint that may still belong to a live daemon. Only stop
  # the pidfile owner after verifying it is this server, then let that instance
  # remove its own bound socket (or leave a genuinely stale inode for bind).
  owner="$(cat "$TASK_PIDFILE" 2>/dev/null || true)"
  if [[ "$owner" =~ ^[0-9]+$ ]] && [ -r "/proc/$owner/cmdline" ] && \
     tr '\0' '\n' <"/proc/$owner/cmdline" | grep -Fxq -- "$TASK_SERVER"; then
    echo "healthcheck: stopping unresponsive loop-test daemon pid=$owner"
    kill -TERM "$owner" 2>/dev/null || true
    deadline="$(python3 -c 'import sys,time; print(time.monotonic()+float(sys.argv[1]))' \
      "$TASK_DRAIN_TIMEOUT_SEC")"
    while kill -0 "$owner" 2>/dev/null && python3 -c \
      'import sys,time; raise SystemExit(time.monotonic() >= float(sys.argv[1]))' "$deadline"; do
      sleep 0.1
    done
    if kill -0 "$owner" 2>/dev/null; then
      kill -KILL "$owner" 2>/dev/null || true
    fi
    # SIGSTOP or SIGKILL prevents daemon cleanup; reap its recorded in-flight
    # process group before allowing a replacement daemon to become healthy.
    oracle_pgid="$(cat "$TASK_ORACLE_PIDFILE" 2>/dev/null || true)"
    if [[ "$oracle_pgid" =~ ^[0-9]+$ ]]; then
      kill -KILL -- "-$oracle_pgid" 2>/dev/null || true
      while kill -0 -- "-$oracle_pgid" 2>/dev/null && python3 -c \
        'import sys,time; raise SystemExit(time.monotonic() >= float(sys.argv[1]))' "$deadline"; do
        sleep 0.1
      done
      if kill -0 -- "-$oracle_pgid" 2>/dev/null; then
        echo "healthcheck: oracle pgid=$oracle_pgid did not exit" >&2
        exit 1
      fi
      rm -f "$TASK_ORACLE_PIDFILE"
    fi
  fi
fi

if [ ! -f "$TASK_SERVER" ]; then
  echo "healthcheck: loop_test_server.py not found at $TASK_SERVER" >&2
  exit 1
fi

echo "healthcheck: starting loop-test daemon (sock=$TASK_SOCK)"
TASK_SOCK="$TASK_SOCK" nohup python3 "$TASK_SERVER" >>"$TASK_LOG" 2>&1 &
daemon_pid=$!

# Block until the new daemon answers, not merely until bind() creates a socket.
deadline=$(( $(date +%s) + TASK_WAIT_SEC ))
while ! { [ -S "$TASK_SOCK" ] && probe_status 2>/dev/null; }; do
  if ! kill -0 "$daemon_pid" 2>/dev/null; then
    echo "healthcheck: daemon exited early; see $TASK_LOG" >&2
    exit 1
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "healthcheck: timed out after ${TASK_WAIT_SEC}s waiting for healthy $TASK_SOCK" >&2
    kill "$daemon_pid" 2>/dev/null || true
    wait "$daemon_pid" 2>/dev/null || true
    exit 1
  fi
  sleep 0.25
done

echo "healthcheck: loop-test daemon ready (pid=$daemon_pid, sock=$TASK_SOCK)"
exit 0
