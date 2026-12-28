#!/usr/bin/env python3
"""Fixed JSON-lines execution interface with per-case process isolation."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import multiprocessing
import os
import select
import shutil
import signal
import struct
import sys
import tempfile
from multiprocessing.connection import Connection
from pathlib import Path

for _thread_variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

# The controller starts with -I in the protected grader interpreter. Append
# the captured source after installed libraries so helpers cannot shadow its
# standard library or NumPy. A case worker starts separately in the candidate
# interpreter and receives exactly one already validated public case.
sys.path.append(str(Path(__file__).resolve().parent))
from conditional_generator import ConditionalGenerator  # noqa: E402
from contract import normalize_output, validate_instance  # noqa: E402

MAX_CASE_RESPONSE_BYTES = 16 * 1024 * 1024
# Parallelism is provided by four independent outer candidate jails. Keeping
# each interface sequential makes case-boundary scratch cleanup race-free.
MAX_CASE_WORKERS = 1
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


def _drain_case_descendants() -> None:
    # A candidate can call setsid() or double-fork to escape its original
    # process group. Subreaper adoption makes every such process our child.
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
    # Continuing would permit candidate state to survive into the next case.
    os._exit(70)


def _clear_scratch_directory(root: Path) -> None:
    # The read-only source mount may sit below /tmp. Retain that exact tree
    # and its ancestors, while cleaning writable siblings normally.
    source = Path(__file__).resolve().parent
    if root == source:
        return
    # All candidate descendants have exited; permissions cannot race cleanup.
    if not os.access(root, os.R_OK | os.W_OK | os.X_OK):
        root.chmod(0o1777)
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            _clear_scratch_directory(child)
            if not source.is_relative_to(child):
                child.rmdir()


def _clear_ephemeral() -> None:
    if os.environ.get("TASK_JAILED_CASE_ISOLATION") != "1":
        return
    # The executor denies System V IPC and POSIX message queues before this jail.
    for root in (Path("/tmp"), Path("/dev/shm"), Path("/dev/mqueue"), Path("/output")):
        if root.exists():
            _clear_scratch_directory(root)


def _close_candidate_fds(keep: set[int]) -> None:
    """Remove inherited control channels before importing untrusted code."""
    try:
        descriptors = [int(name) for name in os.listdir("/proc/self/fd")]
    except OSError:
        descriptors = list(range(3, 256))
    for descriptor in descriptors:
        if descriptor > 2 and descriptor not in keep:
            try:
                os.close(descriptor)
            except OSError:
                pass
    devnull = os.open(os.devnull, os.O_RDWR)
    try:
        for descriptor in (0, 1, 2):
            os.dup2(devnull, descriptor)
    finally:
        if devnull > 2 and devnull not in keep:
            os.close(devnull)


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        view = view[written:]


def _case_worker(input_fd: int, result_fd: int, meter_fd: int) -> None:
    with os.fdopen(input_fd, "r", encoding="utf-8") as source:
        value = json.load(source)
    request, config = value["request"], value["config"]
    sys.argv = ["candidate.py"]
    try:
        candidate = importlib.import_module("candidate")
        generator = ConditionalGenerator(
            request["instance"], int(request.get("seed", 0)), meter_fd
        )
        raw = candidate.solve(
            request["instance"],
            int(request.get("seed", 0)),
            dict(config),
            generator,
        )
        result = normalize_output(request["instance"], raw)
    except BaseException as exc:
        result = {"status": "error", "error_type": type(exc).__name__}
    try:
        payload = json.dumps(result, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        if len(payload) > MAX_CASE_RESPONSE_BYTES:
            payload = b'{"status":"error","error_type":"ResponseTooLarge"}'
        _write_all(result_fd, payload)
    except BaseException:
        pass
    finally:
        try:
            os.close(result_fd)
        except OSError:
            pass
        try:
            os.close(meter_fd)
        except OSError:
            pass
    os._exit(0)


def _candidate_child(
    request: dict,
    config: dict,
    result_fd: int,
    meter_fd: int,
    case_home: str,
    candidate_python: str,
) -> None:
    os.setsid()
    with tempfile.TemporaryFile() as case_input:
        case_input.write(
            json.dumps(
                {"request": request, "config": config},
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        )
        case_input.seek(0)
        descriptors = {case_input.fileno(), result_fd, meter_fd}
        _close_candidate_fds(descriptors)
        for descriptor in descriptors:
            os.set_inheritable(descriptor, True)
        environment = dict(os.environ, HOME=case_home, TMPDIR=case_home)
        environment.pop("PYTHONSTARTUP", None)
        os.execve(
            candidate_python,
            [
                candidate_python,
                "-I",
                str(Path(__file__).resolve()),
                "--case-worker",
                str(case_input.fileno()),
                str(result_fd),
                str(meter_fd),
            ],
            environment,
        )


def _protect_controller_memory() -> None:
    # Candidate packages and code cannot inspect the controller's other cases
    # through /proc/PID/mem, /proc/PID/fd, or process_vm_readv.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _kill_case_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _execute_case(
    request: dict, config: dict, control_fd: int, candidate_python: str
) -> dict:
    try:
        validate_instance(request["instance"])
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__}

    read_fd, write_fd = os.pipe()
    meter_read_fd, meter_write_fd = os.pipe()
    case_home = tempfile.mkdtemp(prefix="frontierstats_case_")
    pid = os.fork()
    if pid == 0:
        try:
            os.close(read_fd)
            os.close(meter_read_fd)
            if control_fd not in {write_fd, meter_write_fd}:
                os.close(control_fd)
            _candidate_child(
                request, config, write_fd, meter_write_fd, case_home, candidate_python
            )
        finally:
            os._exit(1)

    os.close(write_fd)
    os.close(meter_write_fd)
    payload = bytearray()
    meter_payload = bytearray()
    oversized = False
    status: int | None = None
    descendants_drained = False
    try:
        open_fds = {read_fd, meter_read_fd}
        while open_fds:
            ready, _, _ = select.select(list(open_fds), [], [], 0.1)
            for descriptor in ready:
                chunk = os.read(descriptor, 64 * 1024)
                if not chunk:
                    os.close(descriptor)
                    open_fds.remove(descriptor)
                    continue
                if descriptor == read_fd:
                    payload.extend(chunk)
                    oversized = len(payload) > MAX_CASE_RESPONSE_BYTES
                else:
                    meter_payload.extend(chunk)
                    oversized = len(meter_payload) > 4 * int(
                        request["instance"]["generator_budget"]
                    )
                if oversized:
                    _kill_case_group(pid)
                    break
            if oversized:
                break
            if status is None:
                waited_pid, candidate_status = os.waitpid(pid, os.WNOHANG)
                if waited_pid == pid:
                    status = candidate_status
                    _kill_case_group(pid)
                    _drain_case_descendants()
                    descendants_drained = True
    finally:
        for descriptor in (read_fd, meter_read_fd):
            try:
                os.close(descriptor)
            except OSError:
                pass
    if status is None:
        _, status = os.waitpid(pid, 0)
    _kill_case_group(pid)
    if not descendants_drained:
        _drain_case_descendants()
    shutil.rmtree(case_home, ignore_errors=True)
    if oversized or not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        return {"status": "error", "error_type": "CandidateProcessError"}
    try:
        result = json.loads(payload.decode("utf-8"))
    except (UnicodeError, ValueError, json.JSONDecodeError):
        return {"status": "error", "error_type": "CandidateProtocolError"}
    if not isinstance(result, dict) or len(meter_payload) % 4:
        return {"status": "error", "error_type": "CandidateProtocolError"}
    calls = sum(value[0] for value in struct.iter_unpack("!I", bytes(meter_payload)))
    if calls > int(request["instance"]["generator_budget"]):
        return {"status": "error", "error_type": "GeneratorBudgetExceeded"}
    result["generator_calls"] = calls
    return result


def _supervise(connection: Connection, config: dict, candidate_python: str) -> None:
    _enable_child_subreaper()
    try:
        while True:
            request = connection.recv()
            if request is None:
                return
            _clear_ephemeral()
            try:
                result = _execute_case(
                    request, config, connection.fileno(), candidate_python
                )
            finally:
                _clear_ephemeral()
            connection.send(result)
    except (EOFError, BrokenPipeError, OSError):
        return
    finally:
        connection.close()


def _start_supervisor(config: dict, candidate_python: str) -> tuple[Connection, int]:
    parent, child = multiprocessing.Pipe(duplex=True)
    pid = os.fork()
    if pid == 0:
        parent.close()
        try:
            _supervise(child, config, candidate_python)
        finally:
            os._exit(0)
    child.close()
    return parent, pid


def _stop_supervisor(connection: Connection, pid: int) -> None:
    try:
        connection.send(None)
    except (BrokenPipeError, EOFError, OSError):
        pass
    connection.close()
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


def _load_requests(path: str | None):
    if path is None:
        yield from sys.stdin
        return
    source = Path(path).open(encoding="utf-8")
    try:
        Path(path).unlink()
        yield from source
    finally:
        source.close()


def main() -> int:
    _protect_controller_memory()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--candidate-python", default=sys.executable)
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("--input and --output must be provided together")
    config_path = Path(__file__).with_name("config.yaml")
    if config_path.stat().st_size > 2_000_000:
        raise ValueError("config.yaml exceeds the source-file size limit")
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain one JSON object")

    worker_count = max(1, min(MAX_CASE_WORKERS, os.cpu_count() or 1))
    supervisors = [
        _start_supervisor(dict(config), args.candidate_python)
        for _ in range(worker_count)
    ]
    requests: list[dict | None] = []
    results: list[dict | None] = []
    try:
        for line in _load_requests(args.input):
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise TypeError("request must be an object")
                requests.append(request)
                results.append(None)
            except Exception as exc:
                requests.append(None)
                results.append({"status": "error", "error_type": type(exc).__name__})

        valid = [
            (index, request)
            for index, request in enumerate(requests)
            if request is not None
        ]
        for start in range(0, len(valid), worker_count):
            batch = valid[start : start + worker_count]
            for slot, (_, request) in enumerate(batch):
                supervisors[slot][0].send(request)
            for slot, (index, _) in enumerate(batch):
                try:
                    results[index] = supervisors[slot][0].recv()
                except (BrokenPipeError, EOFError, OSError) as exc:
                    results[index] = {
                        "status": "error",
                        "error_type": type(exc).__name__,
                    }
    finally:
        for connection, supervisor_pid in supervisors:
            _stop_supervisor(connection, supervisor_pid)

    destination = (
        Path(args.output).open("w", encoding="utf-8") if args.output else sys.stdout
    )
    try:
        for result in results:
            if result is None:
                result = {"status": "error", "error_type": "SupervisorError"}
            destination.write(
                json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
            )
        destination.flush()
    finally:
        if args.output:
            destination.close()
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--case-worker":
        _case_worker(*(int(value) for value in sys.argv[2:]))
    raise SystemExit(main())
