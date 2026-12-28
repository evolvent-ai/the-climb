"""Guest Python 3.10: supervise panes and confirm whole-agent termination."""

from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid


SPEC = importlib.util.spec_from_file_location(
    "task_research_budget", "/opt/task_grader/noc/tests/research_budget.py",
)
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)
PANES = Path("/opt/task_grader/noc/task_runtime/panes")
COMMAND = ["/usr/local/bin/bwrap_launch.sh", "bash", "--login"]


@contextmanager
def phase_lock():
    if os.geteuid() != 0:
        raise PermissionError("Root session controller required")
    PANES.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (PANES / "phase.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def phase():
    started = budget.read_start()
    state = budget.protected_read(budget.STATE)
    return {"started_monotonic": started, "boot_id": state["boot_id"]}


class SupervisorSignal(BaseException):
    def __init__(self, number):
        self.number = number


def agent(command):
    if list(command) != COMMAND:
        raise ValueError("Expected the fixed jailed interactive shell")
    pane_id = uuid.uuid4().hex
    with phase_lock():
        current = phase()
        if current["started_monotonic"] + budget.BODY_SECONDS - time.monotonic() <= 0:
            raise RuntimeError("Agent body deadline already expired")
        if budget.TERMINAL.exists():
            raise RuntimeError("Whole-agent termination has already been published")
        budget.protected_write(PANES / (pane_id + ".start.json"), {
            "phase": current, "pane_id": pane_id, "supervisor_pid": os.getpid(),
        })
    watched = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    previous = {number: signal.getsignal(number) for number in watched}

    def interrupted(number, frame):
        if number == signal.SIGINT:
            # Bash owns its foreground command group in this same controlling
            # session. Ctrl+C must not tear down the trusted supervisor.
            return
        for item in watched:
            signal.signal(item, signal.SIG_IGN)
        raise SupervisorSignal(number)

    for number in watched:
        signal.signal(number, interrupted)
    child = None
    code = 125
    try:
        # Keep the tmux controlling session. Starting a new session here makes
        # Ctrl+C target the Python supervisor instead of bash's foreground job.
        try:
            child = subprocess.Popen(command)
            allowance = current["started_monotonic"] + budget.BODY_SECONDS - time.monotonic()
            code = child.wait(timeout=max(0, allowance))
        except subprocess.TimeoutExpired:
            code = 124
        except SupervisorSignal as error:
            code = 128 + error.number
        finally:
            for number in watched:
                signal.signal(number, signal.SIG_IGN)
            # This exact child execs bwrap. The existing --die-with-parent PID
            # namespace contract kills descendants when bwrap/its parent dies.
            if child is not None:
                if child.poll() is None:
                    child.kill()
                child.wait()
                with phase_lock():
                    if phase() != current:
                        raise RuntimeError("Research identity changed during this pane")
                    budget.protected_write(PANES / (pane_id + ".terminal.json"), {
                        "phase": current, "pane_id": pane_id, "child_pid": child.pid,
                        "return_code": code, "reaped": True,
                    })
        return code
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def terminal():
    with phase_lock():
        current = phase()
        starts = sorted(PANES.glob("*.start.json"))
        if not starts:
            raise RuntimeError("Research has no registered pane")
        panes = {}
        for path in starts:
            start = budget.protected_read(path)
            pane_id = path.name.removesuffix(".start.json")
            end_path = PANES / (pane_id + ".terminal.json")
            end = budget.protected_read(end_path)
            if (start["phase"] != current or end["phase"] != current
                or start["pane_id"] != pane_id or end["pane_id"] != pane_id
                or end.get("reaped") is not True or type(end.get("child_pid")) is not int):
                raise RuntimeError("Missing exact reaped-pane identity")
            panes[pane_id] = hashlib.sha256(end_path.read_bytes()).hexdigest()
        record = {"started_monotonic": current["started_monotonic"],
                  "boot_id": current["boot_id"], "panes": panes}
        if budget.TERMINAL.exists():
            if budget.protected_read(budget.TERMINAL) != record:
                raise RuntimeError("Whole-agent terminal identity changed")
        else:
            # Registration and publication share the lock: a restarted pane
            # cannot race a snapshot of earlier generations into admission.
            budget.protected_write(budget.TERMINAL, record)
        return record


if __name__ == "__main__":
    if sys.argv[1:3] == ["agent", "--"]:
        raise SystemExit(agent(sys.argv[3:]))
    if sys.argv[1:] == ["terminal"]:
        print(json.dumps(terminal()))
    else:
        raise SystemExit("Expected agent -- COMMAND or terminal")
