"""Bound the trusted entrypoint even when a thread or native call never returns.

The CLI parent is a dedicated Linux subreaper. All work runs in its child;
only that child's descendants can be signalled. New sessions and double forks
remain descendants. pidfds prevent a recycled PID from targeting another job.
Child output uses files, so an inherited pipe cannot keep the caller waiting.
The child receives SIGKILL when the parent dies, even if the parent itself was
SIGKILLed and could not clean up.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import traceback
from typing import Callable


_PHASE_FD: int | None = None
CANDIDATE_PHASES = frozenset({"preparation", "training", "generation", "scoring"})


def phase(name: str) -> None:
    """Report trusted phase transitions; the CLOEXEC pipe never reaches a job."""
    if _PHASE_FD is not None:
        os.write(_PHASE_FD, (name + "\n").encode("ascii"))


def _children(pid: int) -> set[int]:
    found: set[int] = set()
    try:
        tasks = list(Path(f"/proc/{pid}/task").iterdir())
    except FileNotFoundError:
        return found
    for task in tasks:
        try:
            found.update(map(int, (task / "children").read_text().split()))
        except FileNotFoundError:
            pass
    return found


def _identity(pid: int) -> tuple[str, str] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19], fields[0]  # kernel start time, state
    except FileNotFoundError:
        return None


def _reap() -> None:
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _cleanup(term_sec: float, kill_sec: float) -> list[int]:
    """Reap owned children within a fixed grace, including adopted orphans."""
    owned: dict[int, tuple[tuple[str, str], int]] = {}

    def discover() -> None:
        pending = list(_children(os.getpid()))
        visited: set[int] = set()
        while pending:
            pid = pending.pop()
            if pid in visited:
                continue
            visited.add(pid)
            pending.extend(_children(pid))
            if pid in owned:
                continue
            before = _identity(pid)
            if before is None:
                continue
            try:
                fd = os.pidfd_open(pid)
            except (ProcessLookupError, FileNotFoundError):
                # gVisor lists a child's non-leader threads in the parent's
                # /proc/<pid>/task/<tid>/children; pidfd_open rejects those
                # TIDs with ENOENT. Its thread-group leader is listed as well.
                continue
            after = _identity(pid)
            if after is None or before[0] != after[0]:
                os.close(fd)
                continue
            owned[pid] = (before, fd)

    try:
        for sig, grace in ((signal.SIGTERM, term_sec), (signal.SIGKILL, kill_sec)):
            until = time.monotonic() + grace
            signalled: set[int] = set()
            while True:
                discover()
                for pid, (_info, fd) in owned.items():
                    if fd not in signalled:
                        try:
                            signal.pidfd_send_signal(fd, sig)
                        except ProcessLookupError:
                            pass
                        signalled.add(fd)
                _reap()
                if not _children(os.getpid()):
                    return []
                if time.monotonic() >= until:
                    break
                time.sleep(min(0.025, max(0.0, until - time.monotonic())))
        _reap()
        return sorted(_children(os.getpid()))
    finally:
        for _info, fd in owned.values():
            os.close(fd)


@dataclass(frozen=True)
class Outcome:
    status: str
    phase: str
    returncode: int | None
    signal_number: int | None
    elapsed_sec: float
    remaining_pids: list[int]
    stdout: str


def run(
    entrypoint: Callable[[float], int | None],
    *,
    work_sec: float,
    term_sec: float = 5.0,
    kill_sec: float = 5.0,
    heartbeat_sec: float | None = None,
) -> Outcome:
    """Run in a dedicated, single-threaded parent with no preexisting children.

    Tests pass short budgets to this API; production budgets come only from
    the trusted entrypoints. Unexpected parent failures also kill/reap work.
    """
    global _PHASE_FD
    if work_sec <= 0 or term_sec < 0 or kill_sec <= 0:
        raise ValueError("invalid supervisor budget")
    if _children(os.getpid()):
        raise RuntimeError("supervisor requires a dedicated parent without children")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Linux pidfds are required for safe timeout cleanup")
    libc = ctypes.CDLL(None, use_errno=True)
    previous_subreaper = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(previous_subreaper), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot read child subreaper state")
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot become child subreaper")
    read_fd, write_fd = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    cancelled: list[int] = []
    for sig in old_handlers:
        signal.signal(sig, lambda number, _frame: cancelled.append(number))
    started = time.monotonic()
    deadline = started + work_sec
    status, current_phase, returncode = "timeout", "setup", None
    remaining: list[int] = []
    cleaned = False
    buffer = b""
    try:
        # Do not let a child retaining stdout/stderr retain the daemon's pipe.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            sys.stdout.flush()
            sys.stderr.flush()
            parent_pid = os.getpid()
            pid = os.fork()
            if pid == 0:
                try:
                    os.close(read_fd)
                    _PHASE_FD = write_fd
                    for sig in old_handlers:
                        signal.signal(sig, signal.SIG_DFL)
                    os.setsid()
                    os.dup2(output.fileno(), 1)
                    os.dup2(errors.fileno(), 2)
                    # A cancelled feedback call SIGKILLs this parent's process
                    # group, which the new session has left. Die with the
                    # parent instead of holding the GPUs without supervision.
                    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
                        print("[supervisor] parent-death signal unavailable", file=sys.stderr)
                    if os.getppid() != parent_pid:
                        os._exit(75)
                    try:
                        result = entrypoint(deadline)
                        code = 0 if result is None else int(result)
                    except SystemExit as exc:
                        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                    except BaseException:
                        traceback.print_exc()
                        code = 75
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(code if "code" in locals() else 75)
            os.close(write_fd)
            write_fd = -1
            last_heartbeat = started
            while True:
                try:
                    buffer += os.read(read_fd, 4096)
                except BlockingIOError:
                    pass
                while b"\n" in buffer:
                    name, buffer = buffer.split(b"\n", 1)
                    current_phase = name.decode("ascii")
                done, child_status = os.waitpid(pid, os.WNOHANG)
                if done:
                    status, returncode = "exited", os.waitstatus_to_exitcode(child_status)
                    break
                if cancelled:
                    status = "cancelled"
                    break
                now = time.monotonic()
                if now >= deadline:
                    break
                if heartbeat_sec is not None and now - last_heartbeat >= heartbeat_sec:
                    print(f"[supervisor] phase={current_phase} elapsed={int(now - started)}s", file=sys.stderr, flush=True)
                    last_heartbeat = now
                time.sleep(min(0.05, deadline - now))
            remaining = _cleanup(term_sec, kill_sec)
            cleaned = True
            # Keep diagnostics bounded; scientific output is a small JSON object.
            end = errors.seek(0, os.SEEK_END)
            errors.seek(max(0, end - 65536))
            sys.stderr.write(errors.read(65536).decode("utf-8", "replace"))
            output.seek(0)
            stdout = output.read(65536).decode("utf-8", "replace")
    finally:
        if not cleaned:
            _cleanup(term_sec, kill_sec)
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        libc.prctl(36, previous_subreaper.value, 0, 0, 0)
    return Outcome(
        "cleanup_failed" if remaining else status, current_phase, returncode,
        cancelled[0] if cancelled else None, time.monotonic() - started,
        remaining, stdout if status == "exited" and not remaining else "",
    )
