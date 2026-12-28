#!/usr/bin/env python3
"""loop-test — black-box feedback client.

Usage:
  loop-test [submit]   # score the current /app; prints a coarse per-domain
                       # {"scores": {<domain>: <num>, ...}} map (default action)
  loop-test cancel     # abort an in-flight scoring request (frees resources)
  loop-test status     # calls left; how long the in-flight call has been running
  loop-test drain      # stop feedback and wait for an in-flight request

`drain` is the verifier control-plane action. It is irreversible for the
lifetime of the daemon and fails closed if the daemon cannot be reached.

Prints one JSON line to stdout; exits 0 on ok, nonzero on
error/budget_exhausted/connection failure so shells can branch on it.
"""
# Dev notes (not shown by --help): thin client to the co-resident root daemon
# (loop_test_server.py) over a unix socket; carries NO secret, grader logic, or
# budget — one request, one coarse response.
from __future__ import annotations

import json
import os
import socket
import sys

_VALID = ("submit", "cancel", "status", "drain")


def _sock_path() -> str:
    val = os.environ.get("TASK_SOCK")
    return val if val else "/run/task/loop-test.sock"


def _request(action: str) -> dict:
    path = _sock_path()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    # Submit remains unbounded client-side: the daemon owns its per-task hard
    # timeout and eval-heavy oracles legitimately run for hours. Drain should
    # complete promptly after killing/reaping that oracle, so bound it against
    # a wedged or non-conforming daemon.
    if action == "drain":
        try:
            server_timeout = max(
                0.1, float(os.environ.get("TASK_DRAIN_TIMEOUT_SEC", "30")))
        except ValueError:
            server_timeout = 30.0
        try:
            drain_timeout = max(
                server_timeout + 1.0,
                float(os.environ.get(
                    "TASK_DRAIN_CLIENT_TIMEOUT_SEC", str(server_timeout + 3.0))),
            )
        except ValueError:
            drain_timeout = server_timeout + 3.0
        s.settimeout(drain_timeout)
    s.connect(path)
    try:
        s.sendall((json.dumps({"action": action}) + "\n").encode("utf-8"))
        buf = bytearray()
        while b"\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf.extend(chunk)
        line = bytes(buf).split(b"\n", 1)[0]
        return json.loads(line.decode("utf-8", "replace") or "{}")
    finally:
        s.close()


def _status_line(resp: dict) -> str:
    """One human line for `status`: how long the in-flight call has run, so a
    slow call is not mistaken for a stuck one and cancelled (a cancelled call
    still spends budget)."""
    if resp.get("running"):
        elapsed = int(resp.get("elapsed_sec", 0))
        return f"running for {elapsed // 60}m {elapsed % 60:02d}s"
    return f"idle; {resp.get('tests_left')} call(s) left"


def main(argv: list[str]) -> int:
    args = argv[1:]
    # Help anywhere wins, and never reaches the daemon: `loop-test submit --help`
    # must print usage, not spend a budgeted submit.
    if any(a in ("-h", "--help") for a in args):
        sys.stderr.write(__doc__ or "")
        return 0
    action = args[0] if args else "submit"
    if action not in _VALID:
        sys.stderr.write(f"loop-test: unknown action {action!r}; use one of {', '.join(_VALID)}\n")
        return 2
    # Fail closed on anything trailing the action: submit spends budget, so
    # arguments we don't understand must abort instead of being dropped.
    if len(args) > 1:
        sys.stderr.write(
            f"loop-test: unexpected argument(s) {' '.join(args[1:])!r} after {action!r}; "
            "actions take no arguments\n")
        return 2

    try:
        resp = _request(action)
    except (FileNotFoundError, ConnectionRefusedError):
        sys.stderr.write(f"loop-test: feedback service not reachable at {_sock_path()}\n")
        return 3
    except (socket.timeout, OSError) as exc:
        sys.stderr.write(f"loop-test: transport error: {exc}\n")
        return 3

    # Print the coarse response verbatim for the agent / trajectory log; the
    # human line goes to stderr so stdout stays one JSON line.
    print(json.dumps(resp))
    if action == "status" and resp.get("ok"):
        sys.stderr.write(_status_line(resp) + "\n")
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
