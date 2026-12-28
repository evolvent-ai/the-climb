#!/usr/bin/env python3
"""Fixed fresh-process endpoint for per-dataset discovery procedures."""

from __future__ import annotations

import ctypes
import errno
import importlib
import importlib.util
import json
import marshal
import os
import shutil
import signal
import sys
from pathlib import Path

# Only the pinned, grader-owned environment starts this supervisor. No
# candidate module, dependency, or case data is loaded in the persistent parent.
import lightgbm as _lightgbm  # noqa: F401
import numpy as _numpy  # noqa: F401
import scipy.linalg as _scipy_linalg  # noqa: F401
import sklearn.ensemble as _ensemble  # noqa: F401
import sklearn.linear_model as _linear_model  # noqa: F401
import sklearn.metrics as _metrics  # noqa: F401
import sklearn.preprocessing as _preprocessing  # noqa: F401
import yaml

# The supervisor uses the isolated pinned runtime, never the editable candidate
# environment. Import this restored module by its exact path before adding any
# candidate directory to the child interpreter's search path.
_contract_spec = importlib.util.spec_from_file_location(
    "task_fixed_contract", Path(__file__).with_name("contract.py")
)
_contract = importlib.util.module_from_spec(_contract_spec)
_contract_spec.loader.exec_module(_contract)
normalize_output = _contract.normalize_output
validate_instance = _contract.validate_instance

MAX_INTERNAL_MESSAGE_BYTES = 16 * 1024 * 1024
_PR_SET_CHILD_SUBREAPER = 36
_PR_SET_DUMPABLE = 4
_MAX_DESCENDANT_DRAIN_PASSES = 64


def _enable_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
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
    header = sys.stdin.buffer.read(4)
    if len(header) != 4:
        raise EOFError("protocol input closed")
    length = int.from_bytes(header, "big")
    if not 0 < length <= MAX_INTERNAL_MESSAGE_BYTES:
        raise ValueError("invalid input message length")
    payload = sys.stdin.buffer.read(length)
    if len(payload) != length:
        raise EOFError("truncated protocol input")
    if payload == b"S":
        return {"op": "stop"}
    if len(payload) <= 9 or payload[:1] != b"C":
        raise ValueError("invalid input message tag")
    value = marshal.loads(payload[9:], allow_code=False)
    if not isinstance(value, dict) or set(value) != {"instance", "seed"}:
        raise TypeError("invalid case payload")
    return {"op": "case", "case_id": int.from_bytes(payload[1:9], "big"), **value}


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


def _candidate_child(config: dict) -> None:
    # The data-blind parent never reads the protocol. Each fresh child receives
    # just its own dataset, closes the input channel, and then imports candidate
    # code. Results also leave directly, without entering parent memory.
    try:
        os.setsid()
        request = _read_outer()
        if request.get("op") == "stop":
            os._exit(42)
        case_id = request.get("case_id")
        if request.get("op") != "case" or isinstance(case_id, bool) or not isinstance(case_id, int):
            raise ValueError("expected a case message")
        validate_instance(request["instance"])
        response_fd = os.dup(1)
        _close_candidate_fds(response_fd)
        os.environ.update({"HOME": "/tmp", "TMPDIR": "/tmp"})
        sys.argv = ["candidate.py"]
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            candidate = importlib.import_module("candidate")
            raw = candidate.solve(request["instance"], int(request["seed"]), dict(config))
            output = normalize_output(request["instance"], raw)
        except BaseException as exc:
            output = {"status": "error", "error_type": type(exc).__name__}
        payload = json.dumps({"op": "result", "case_id": case_id, "output": output},
                             separators=(",", ":"), allow_nan=False).encode() + b"\n"
        with os.fdopen(response_fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
        os._exit(0)
    except BaseException:
        os._exit(70)


def _kill_case_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _clear_ephemeral() -> None:
    if os.environ.get("TASK_JAILED_CASE_ISOLATION") != "1":
        return
    _clear_sysv_ipc()
    # All these mounts are private to this worker. The captured source is a
    # separate read-only mount under /tmp and must remain available.
    source = Path(__file__).resolve().parent
    for root in (
        Path("/tmp"),
        Path("/output"),
        Path("/dev/shm"),
        Path("/dev/mqueue"),
    ):
        if not root.is_dir():
            continue
        root.chmod(0o700)
        for path in root.iterdir():
            if path == source:
                continue
            if path.is_dir() and not path.is_symlink():
                path.chmod(0o700)
                # Descendants have already been drained, so permission repair
                # cannot race candidate code or follow newly swapped symlinks.
                for parent, directories, _ in os.walk(path, followlinks=False):
                    for name in directories:
                        directory = Path(parent) / name
                        if not directory.is_symlink():
                            directory.chmod(0o700)
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)


def main() -> int:
    if len(sys.argv) != 1:
        raise ValueError("unexpected interface arguments")
    _enable_child_subreaper()
    encoded = Path(__file__).with_name("config.yaml").read_bytes()
    if len(encoded) > 65_536:
        raise ValueError("config.yaml exceeds 64 KiB")
    config = yaml.safe_load(encoded)
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a mapping")
    while True:
        _clear_ephemeral()
        pid = os.fork()
        if pid == 0:
            _candidate_child(config)
        try:
            _, status = os.waitpid(pid, 0)
        finally:
            _kill_case_group(pid)
            _drain_case_descendants()
            _clear_ephemeral()
        if not os.WIFEXITED(status):
            return 70
        code = os.WEXITSTATUS(status)
        if code == 42:
            return 0
        if code != 0:
            return code


if __name__ == "__main__":
    raise SystemExit(main())
