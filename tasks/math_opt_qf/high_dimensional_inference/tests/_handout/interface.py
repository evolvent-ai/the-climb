#!/usr/bin/env python3
"""Fixed JSONL endpoint with a fresh process and cleared scratch per case."""

from __future__ import annotations

import ctypes
import errno
import importlib
import json
import os
import shutil
import signal
import socket
import sys
from pathlib import Path

import numpy as _numpy  # noqa: F401 - preload numeric libraries before per-case forks
import scipy.linalg as _scipy_linalg  # noqa: F401 - share imports across case forks
import scipy.optimize as _scipy_optimize  # noqa: F401 - share imports across case forks

from contract import normalize_output, validate_instance

MAX_INTERNAL_MESSAGE_BYTES = 16 * 1024 * 1024
_PR_SET_CHILD_SUBREAPER = 36
_MAX_DESCENDANT_DRAIN_PASSES = 64


def _enable_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _direct_child_pids() -> tuple[int, ...]:
    value = Path(f"/proc/self/task/{os.getpid()}/children").read_text(encoding="ascii")
    return tuple(int(item) for item in value.split())


def _clear_sysv_ipc() -> None:
    root = Path("/proc/sysvipc")
    if not root.is_dir():
        return
    libc = ctypes.CDLL(None, use_errno=True)
    for table, id_column in (
        ("shm", "shmid"),
        ("msg", "msqid"),
        ("sem", "semid"),
    ):
        rows = (root / table).read_text(encoding="ascii").splitlines()
        if not rows:
            continue
        identifier_index = rows[0].split().index(id_column)
        for row in rows[1:]:
            fields = row.split()
            if not fields:
                continue
            identifier = int(fields[identifier_index])
            ctypes.set_errno(0)
            if table == "shm":
                result = libc.shmctl(identifier, 0, None)
            elif table == "msg":
                result = libc.msgctl(identifier, 0, None)
            else:
                result = libc.semctl(identifier, 0, 0)
            error = ctypes.get_errno()
            if result != 0 and error not in (errno.EINVAL, errno.EIDRM):
                raise OSError(error, os.strerror(error))


def _drain_case_descendants() -> None:
    for _ in range(_MAX_DESCENDANT_DRAIN_PASSES):
        children = _direct_child_pids()
        if not children:
            return
        for child in children:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for child in children:
            try:
                os.waitpid(child, 0)
            except ChildProcessError:
                pass
    os._exit(70)


def _read_outer() -> dict:
    line = sys.stdin.buffer.readline()
    if not line:
        raise EOFError("protocol input closed")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("protocol message must be an object")
    return value


def _write_outer(value: dict) -> None:
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    os.write(1, payload + b"\n")


def _send_internal(stream, value: dict) -> None:
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > MAX_INTERNAL_MESSAGE_BYTES:
        raise ValueError("internal response is too large")
    stream.write(payload + b"\n")
    stream.flush()


def _read_internal(stream) -> dict:
    line = stream.readline(MAX_INTERNAL_MESSAGE_BYTES + 1)
    if not line or len(line) > MAX_INTERNAL_MESSAGE_BYTES:
        raise RuntimeError("candidate child closed or exceeded the protocol")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("candidate child response must be an object")
    return value


def _close_candidate_fds(keep: int) -> None:
    try:
        descriptors = [int(name) for name in os.listdir("/proc/self/fd")]
    except OSError:
        descriptors = list(range(3, 512))
    for descriptor in descriptors:
        if descriptor > 2 and descriptor != keep:
            try:
                os.close(descriptor)
            except OSError:
                pass
    devnull = os.open(os.devnull, os.O_RDWR)
    try:
        for descriptor in (0, 1, 2):
            os.dup2(devnull, descriptor)
    finally:
        if devnull > 2 and devnull != keep:
            os.close(devnull)


def _candidate_child(request: dict, config: dict, descriptor: int) -> None:
    try:
        os.setsid()
    except OSError:
        pass
    _close_candidate_fds(descriptor)
    os.environ.update({"HOME": "/tmp", "TMPDIR": "/tmp"})
    os.environ.pop("PYTHONSTARTUP", None)
    sys.argv = ["candidate.py"]
    stream = os.fdopen(descriptor, "r+b", buffering=0)
    try:
        candidate = importlib.import_module("candidate")
        raw = candidate.solve(
            request["instance"], int(request.get("seed", 0)), dict(config)
        )
        output = normalize_output(request["instance"], raw)
    except BaseException as exc:
        output = {"status": "error", "error_type": type(exc).__name__}
    try:
        _send_internal(stream, {"output": output})
    except BaseException:
        pass
    try:
        stream.close()
    except OSError:
        pass
    os._exit(0)


def _kill_case_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _clear_ephemeral() -> None:
    if os.environ.get("TASK_JAILED_CASE_ISOLATION") != "1":
        return
    _clear_sysv_ipc()
    for root in (
        Path("/tmp"),
        Path("/output"),
        Path("/dev/shm"),
        Path("/dev/mqueue"),
    ):
        if not root.is_dir():
            continue
        for path in root.iterdir():
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                pass


def _run_case(request: dict, config: dict) -> dict:
    validate_instance(request["instance"])
    _clear_ephemeral()
    parent_socket, child_socket = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        parent_socket.close()
        _candidate_child(request, config, child_socket.detach())
    child_socket.close()
    stream = parent_socket.makefile("rwb", buffering=0)
    result: dict | None = None
    try:
        result = _read_internal(stream)
    finally:
        try:
            stream.close()
        except OSError:
            pass
        try:
            _, status = os.waitpid(pid, 0)
        except ChildProcessError:
            status = 1
        _kill_case_group(pid)
        _drain_case_descendants()
        _clear_ephemeral()
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or result is None:
        raise RuntimeError("candidate child failed")
    output = result.get("output")
    return output if isinstance(output, dict) else {"status": "error"}


def main() -> int:
    _enable_child_subreaper()
    with Path(__file__).with_name("config.yaml").open(encoding="utf-8") as handle:
        config = json.load(handle)
    while True:
        request = _read_outer()
        if request.get("op") == "stop":
            return 0
        case_id = request.get("case_id")
        try:
            if request.get("op") != "case" or isinstance(case_id, bool):
                raise ValueError("expected a case message")
            output = _run_case(request, config)
        except BaseException as exc:
            output = {"status": "error", "error_type": type(exc).__name__}
        _write_outer({"op": "result", "case_id": case_id, "output": output})


if __name__ == "__main__":
    raise SystemExit(main())
