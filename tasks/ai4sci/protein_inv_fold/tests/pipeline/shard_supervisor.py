"""Run one trusted shard and reap its USalign children before acknowledging exit.

Stay in the backend's process group: loop-test cancel/drain SIGKILLs that group.
On backend death alone, Linux sends this wrapper SIGTERM so it can stop and reap
its subtree. A dedicated subreaper also adopts children of an exited shard.
"""
from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.argtypes = (ctypes.c_long,)
_libc.syscall.restype = ctypes.c_long


def _pidfd_open(pid: int) -> int:
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # The production CPython lacks these bindings; its Linux x86_64 kernel
    # supplies the same pidfd operations through syscall(2).
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise OSError(errno.ENOSYS, "pidfd fallback requires Linux x86_64")
    fd = _libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if fd == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


def _pidfd_send_signal(fd: int, sig: int) -> None:
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, sig)
        return
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise OSError(errno.ENOSYS, "pidfd fallback requires Linux x86_64")
    result = _libc.syscall(ctypes.c_long(424), ctypes.c_int(fd), ctypes.c_int(sig),
                           ctypes.c_void_p(None), ctypes.c_uint(0))
    if result == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _children() -> list[int]:
    # This wrapper is single-threaded and has no children other than its shard
    # and adopted descendants. No process outside that tree is ever signalled.
    pid = os.getpid()
    return list(map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))


def _reap() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _cleanup() -> bool:
    # Stop parents, then collect and stop their adopted children. A direct
    # child's PID cannot be reused before this single-threaded wrapper reaps it;
    # pidfds pin the signal target as well. Never use a job-wide killpg here.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        deadline = time.monotonic() + 2.0
        while True:
            for pid in _children():
                try:
                    fd = _pidfd_open(pid)
                except (ProcessLookupError, FileNotFoundError):
                    continue
                try:
                    try:
                        _pidfd_send_signal(fd, sig)
                    except ProcessLookupError:
                        pass
                finally:
                    os.close(fd)
            _reap()
            if not _children():
                return True
            if time.monotonic() >= deadline:
                break
            time.sleep(0.025)
    return False


def main() -> int:
    owner, active, *command = sys.argv[1:]
    cancelled: list[int] = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, _frame: cancelled.append(number))
    # Probe the Linux signal primitive before any worker can be launched.
    fd = _pidfd_open(os.getpid())
    try:
        _pidfd_send_signal(fd, 0)
    finally:
        os.close(fd)
    if _libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot supervise scoring descendants")
    if _libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "cannot bind scoring owner lifetime")
    # Close the owner-exited-before-prctl race, before starting any work.
    if os.getppid() != int(owner):
        cancelled.append(signal.SIGTERM)
    code = 125
    try:
        if not cancelled:
            child = subprocess.Popen(command)
            while not cancelled:
                result = child.poll()
                if result is not None:
                    code = result if result >= 0 else 128 - result
                    break
                time.sleep(0.025)
    finally:
        if _cleanup():
            # The backend retains this marker until it has also reaped us.
            # A partial/missing acknowledgement must keep scratch intact.
            Path(active).write_text("reaped\n")
        else:
            print("scoring descendants did not exit after kill; retaining scratch",
                  file=sys.stderr)
            code = 125
    return 128 + cancelled[0] if cancelled else code


if __name__ == "__main__":
    raise SystemExit(main())
