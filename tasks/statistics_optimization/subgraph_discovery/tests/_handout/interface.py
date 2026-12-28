#!/usr/bin/env python3
"""Streaming endpoint with per-case isolation and a metered calibration RPC."""

from __future__ import annotations

import ctypes
import errno
import gc
import importlib
import json
import os
import shutil
import signal
import socket
import sys
from pathlib import Path

import numpy as _numpy  # noqa: F401 - preload numeric libraries before forks
import scipy.linalg as _scipy_linalg  # noqa: F401
import scipy.sparse.linalg as _scipy_sparse_linalg  # noqa: F401
import scipy.stats as _scipy_stats  # noqa: F401

from contract import normalize_output, validate_instance
from search_api import CalibrationService

MAX_INTERNAL_MESSAGE_BYTES = 16 * 1024 * 1024
_PR_SET_CHILD_SUBREAPER = 36
_MAX_DESCENDANT_DRAIN_PASSES = 64
_CALIBRATION_FIELDS = (
    "calibration_edges",
    "calibration_background_edges",
    "inference_edges",
    "inference_mask_seed",
    "calibration_seed",
)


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
        raise ValueError("internal message is too large")
    stream.write(payload + b"\n")
    stream.flush()


def _read_internal(stream) -> dict:
    line = stream.readline(MAX_INTERNAL_MESSAGE_BYTES + 1)
    if not line or len(line) > MAX_INTERNAL_MESSAGE_BYTES:
        raise RuntimeError("candidate child closed or exceeded the protocol")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("candidate child message must be an object")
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
    for name in tuple(os.environ):
        if name.startswith("TASK_") or name in {
            "APP_DIR",
            "HANDOUT_DIR",
            "LOG_DIR",
            "TESTS_DIR",
        }:
            os.environ.pop(name, None)
    os.environ.update({"HOME": "/tmp", "TMPDIR": "/tmp"})
    os.environ.pop("PYTHONSTARTUP", None)
    sys.argv = ["candidate.py"]
    stream = os.fdopen(descriptor, "r+b", buffering=0)

    def evaluate_candidate(supports) -> dict:
        _send_internal(stream, {"type": "query", "supports": supports})
        response = _read_internal(stream)
        if response.get("type") != "query_result":
            raise RuntimeError(response.get("error_type", "CalibrationProtocolError"))
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("CalibrationProtocolError")
        return result

    try:
        candidate = importlib.import_module("candidate")
        raw = candidate.solve(
            request["instance"],
            int(request.get("seed", 0)),
            dict(config),
            evaluate_candidate,
        )
        output = normalize_output(request["instance"], raw)
    except BaseException as exc:
        output = {"status": "error", "error_type": type(exc).__name__}
    try:
        _send_internal(stream, {"type": "output", "output": output})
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


def _stash_calibration_edges(request: dict) -> int | None:
    """Remove every grader-only graph before fork and store it anonymously."""
    instance = request["instance"]
    hidden = {
        field: instance.pop(field) for field in _CALIBRATION_FIELDS if field in instance
    }
    if not hidden:
        return None
    flags = getattr(os, "MFD_CLOEXEC", 0)
    descriptor = os.memfd_create("task-calibration-edges", flags)
    try:
        payload = json.dumps(hidden, separators=(",", ":")).encode("ascii")
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.lseek(descriptor, 0, os.SEEK_SET)
    except BaseException:
        os.close(descriptor)
        raise
    del hidden, payload, view
    gc.collect()
    return descriptor


def _restore_calibration_edges(request: dict, descriptor: int | None) -> dict:
    instance = dict(request["instance"])
    if descriptor is None:
        return instance
    chunks = []
    try:
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(descriptor)
    hidden = json.loads(b"".join(chunks))
    if not isinstance(hidden, dict):
        raise RuntimeError("invalid hidden calibration payload")
    instance.update(hidden)
    return instance


def _run_case(request: dict, config: dict) -> dict:
    validate_instance(request["instance"])
    _clear_ephemeral()
    calibration_descriptor = _stash_calibration_edges(request)
    parent_socket, child_socket = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        parent_socket.close()
        _candidate_child(request, config, child_socket.detach())
    child_socket.close()
    service_instance = _restore_calibration_edges(request, calibration_descriptor)
    service = CalibrationService(service_instance, int(request.get("seed", 0)))
    stream = parent_socket.makefile("rwb", buffering=0)
    output: dict | None = None
    try:
        while True:
            message = _read_internal(stream)
            message_type = message.get("type")
            if message_type == "query":
                try:
                    result = service.evaluate(message.get("supports"))
                    _send_internal(stream, {"type": "query_result", "result": result})
                except BaseException as exc:
                    _send_internal(
                        stream,
                        {"type": "query_error", "error_type": type(exc).__name__},
                    )
            elif message_type == "output":
                candidate_output = message.get("output")
                output = (
                    candidate_output
                    if isinstance(candidate_output, dict)
                    else {"status": "error"}
                )
                break
            else:
                raise RuntimeError("unknown candidate child message")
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
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0 or output is None:
        raise RuntimeError("candidate child failed")
    output["candidate_evaluations"] = service.calls
    output["candidate_evaluation_budget"] = service.budget
    if output.get("selected") and not service.any_rejected:
        return {"status": "error", "error_type": "UnconfirmedSelection", "candidate_evaluations": service.calls}
    return output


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
