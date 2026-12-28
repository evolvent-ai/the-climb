#!/usr/bin/env python3
"""Fixed JSON-lines execution interface with per-case process isolation.

Implement solve(instance, seed, config, generator) in /app/candidate.py and
return {"p_value": value}, with a finite value in [0, 1]. The source and target
objects have aligned x, y, z lists; feature_types declares the variable types,
alpha the rejection level, and generator_budget the scalar-draw allowance.
The formal task has continuous X, Y and Z and identical population laws.
contract.py contains the exact input checks and p-value normalization;
problem_description.txt describes the scientific scope. config.yaml must
contain a JSON object. candidate.py must be a regular, non-symlink Python file
of at most 2,000,000 bytes; helpers may be added under /app.

The formal service call is generator.sample_x("exact", z, draws), returning
shape (draws, len(z)). z must be a two-dimensional array of the task covariate
width, and draws must be positive. Each call consumes draws * len(z) scalar
draws from generator_budget; generator.remaining exposes what remains. The
parent independently meters draws. conditional_generator.py implements the
known model-X route and all query checks.

instance["known_model_x"] exposes public ax coefficients and the nonlinear
flag. You may use these parameters to sample locally from the declared law;
conditional_generator.py specifies its mean, scale and Gaussian noise. The
quota counts only service-returned scalars. Local computation is subject to
the same wall-time limit, and finite Monte Carlo p-values from either source
must use (1 + exceedances) / (1 + draws).

The fixed interface, conditional_generator.py, contract.py, evaluate.py,
simulator.py, metrics.py and problem_description.txt are restored before
scoring. Execution uses the prepared /app/.venv, without network access or
package installation. Source and the venv are read-only; write temporary
files under /tmp. Every case starts a fresh candidate process and scratch is
cleared between cases. Do not rely on persistent state. Feedback runs the
current source with a 300-second runner limit inside the 420-second outer cap.
Final preparation may recover only the newest available loop-test submit-time
snapshot of top-level /app/*.py and config.yaml; recovery uses a temporary
working directory and the original /app/.venv, not captured dependencies.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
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


def _clear_ephemeral() -> None:
    if os.environ.get("TASK_JAILED_CASE_ISOLATION") != "1":
        return
    _clear_sysv_ipc()
    for root in (Path("/tmp"), Path("/dev/shm"), Path("/dev/mqueue"), Path("/output")):
        try:
            children = tuple(root.iterdir())
        except OSError:
            continue
        for child in children:
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            except OSError:
                pass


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


def _candidate_child(
    request: dict, config: dict, result_fd: int, meter_fd: int, case_home: str
) -> None:
    try:
        os.setsid()
    except OSError:
        pass
    _close_candidate_fds({result_fd, meter_fd})
    os.environ["HOME"] = case_home
    os.environ["TMPDIR"] = case_home
    os.environ.pop("PYTHONSTARTUP", None)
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


def _kill_case_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _execute_case(request: dict, config: dict, control_fd: int) -> dict:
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
            _candidate_child(request, config, write_fd, meter_write_fd, case_home)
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


def _supervise(connection: Connection, config: dict) -> None:
    _enable_child_subreaper()
    try:
        while True:
            request = connection.recv()
            if request is None:
                return
            _clear_ephemeral()
            try:
                result = _execute_case(request, config, connection.fileno())
            finally:
                _clear_ephemeral()
            connection.send(result)
    except (EOFError, BrokenPipeError, OSError):
        return
    finally:
        connection.close()


def _start_supervisor(config: dict) -> tuple[Connection, int]:
    parent, child = multiprocessing.Pipe(duplex=True)
    pid = os.fork()
    if pid == 0:
        parent.close()
        try:
            _supervise(child, config)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--output")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("--input and --output must be provided together")
    with Path(__file__).with_name("config.yaml").open(encoding="utf-8") as handle:
        config = json.load(handle)

    worker_count = max(1, min(MAX_CASE_WORKERS, os.cpu_count() or 1))
    supervisors = [_start_supervisor(dict(config)) for _ in range(worker_count)]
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
    raise SystemExit(main())
