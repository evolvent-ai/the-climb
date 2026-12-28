"""Keep bounded tool jobs tied to a caller lifeline, including caller SIGKILL.

The supervisor owns and reaps the process. Candidate-derived tool execution
always goes through the shared candidate executor. Controller mode is only for fixed
preparation/test orchestration, never for a submitted executable or recipe.
"""

from __future__ import annotations

import importlib.util
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
from threading import Event
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resource_limits import NativeBudget, ResourceLimits


def _remove_shared_mounts(root: Path, targets: list[Path]) -> None:
    errors = []
    for target in reversed(targets):
        try:
            subprocess.run(['/usr/bin/umount', str(target)], check=True)
            target.rmdir()
        except Exception as error:
            errors.append(f'{target}: {type(error).__name__}: {error}')
    if errors:
        raise RuntimeError('; '.join(errors))
    root.rmdir()


def _shared_mounts(request: dict, cleanup: ExitStack) -> dict:
    """Expose only the two exchange inputs in this supervisor's mount namespace."""
    import ctypes

    if os.geteuid() != 0:
        raise PermissionError('Shared execution requires the root controller')
    Path(request['exchange_dir']).mkdir(parents=True, exist_ok=True)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(0x00020000) != 0:  # CLONE_NEWNS
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    subprocess.run(['/usr/bin/mount', '--make-rprivate', '/'], check=True)
    import tempfile

    root = Path(tempfile.mkdtemp(prefix='task-noc-shared-'))
    targets = []
    cleanup.callback(_remove_shared_mounts, root, targets)
    root.chmod(0o755)
    aliases = {}
    for name in ('artifact_dir', 'exchange_dir'):
        source = os.path.abspath(request[name])
        target = root / name
        target.mkdir(mode=0o755)
        targets.append(target)
        subprocess.run(['/usr/bin/mount', '--bind', source, str(target)], check=True)
        aliases[name] = (source, str(target))

    def mapped(value):
        for source, target in aliases.values():
            if value == source:
                return target
            if value.startswith(source + os.sep):
                return target + value[len(source):]
        return value

    return {**request, **{name: target for name, (_, target) in aliases.items()},
            'argv': [mapped(value) for value in request['argv']],
            'env': {key: mapped(value) for key, value in request['env'].items()}}


def _supervise(request: dict) -> int:
    started = time.monotonic()
    stopping = False
    process = None
    resources = None
    lease = None
    shared_mounts = ExitStack()
    record = {"exit_code": None, "timed_out": False, "cancelled": False,
              "mode": request["mode"], "child_pid": None}

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        if request.get('serialization_lock'):
            lease = os.open(request['serialization_lock'], os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            while True:
                if stopping:
                    record['cancelled'] = True
                    return 0
                if time.monotonic() >= request['deadline']:
                    record['timed_out'] = True
                    return 0
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    ready, _, _ = select.select([sys.stdin], [], [], .05)
                    if ready and not os.read(sys.stdin.fileno(), 1):
                        record['cancelled'] = True
                        return 0
        with ExitStack() as files:
            stdout = files.enter_context(Path(request["stdout"]).open("wb"))
            stderr = (stdout if request.get("merge_output") else
                      files.enter_context(Path(request["stderr"]).open("wb")))
            if request["mode"] == "shared":
                shared_request = _shared_mounts(request, shared_mounts)
                record['shared_mount_aliases'] = {name: shared_request[name]
                                                for name in ('artifact_dir', 'exchange_dir')}
                executor = Path(request["executor"])
                spec = importlib.util.spec_from_file_location("task_noc_guarded_executor", executor)
                shared = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(shared)
                process = shared.popen(
                    shared_request["argv"], artifact_dir=shared_request["artifact_dir"],
                    exchange_dir=shared_request["exchange_dir"], venv_dir=shared_request["venv_dir"],
                    env=shared_request["env"], stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                )
            elif request["mode"] == "controller":
                environment = request["env"]
                if request.get("resources") is not None:
                    resources = NativeBudget(ResourceLimits(**request["resources"]),
                                             Path(request["resource_parent"]))
                    environment = resources.environment(environment)
                process = subprocess.Popen(request["argv"], stdin=subprocess.DEVNULL,
                                           stdout=stdout, stderr=stderr, env=environment,
                                           start_new_session=True, close_fds=True,
                                           preexec_fn=resources.assign_child if resources else None)
            else:
                raise ValueError("Unknown trusted execution mode")
            record["child_pid"] = process.pid
            while process.poll() is None:
                if stopping:
                    record["cancelled"] = True
                    break
                remaining = request["deadline"] - time.monotonic()
                if remaining <= 0:
                    record["timed_out"] = True
                    break
                ready, _, _ = select.select([sys.stdin], [], [], min(0.1, remaining))
                if ready and not os.read(sys.stdin.fileno(), 1):
                    record["cancelled"] = True
                    break
            if process.poll() is None:
                if resources is not None:
                    resources.terminate()
                if request["mode"] == "controller":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    # The shared executor owns namespace teardown. Killing its
                    # returned shim takes down the entire candidate process tree.
                    process.kill()
            record["exit_code"] = process.wait(timeout=10)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        if process is not None and process.poll() is None:
            if resources is not None:
                resources.terminate()
            if request["mode"] == "controller":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            record["exit_code"] = process.wait(timeout=10)
    finally:
        try:
            shared_mounts.close()
        except Exception as error:
            cleanup_error = f'Shared mount cleanup failed: {type(error).__name__}: {error}'
            record['error'] = '; '.join(filter(None, [record.get('error'), cleanup_error]))
        if resources is not None:
            try:
                record["resources"] = resources.close()
            except Exception as error:
                record["error"] = f"Native resource cleanup failed: {type(error).__name__}: {error}"
        if lease is not None:
            os.close(lease)
        record["wall_time_s"] = time.monotonic() - started
        Path(request["receipt"]).write_text(json.dumps(record, indent=2) + "\n")
    return 0 if "error" not in record else 1


def _run(request: dict, directory: Path, *, timeout: float,
         cancel_event: Event | None = None) -> dict:
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("A finite positive process deadline is required")
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    request.update(stdout=str(directory / "stdout.log"), stderr=str(directory / "stderr.log"),
                   receipt=str(directory / "receipt.json"), deadline=started + timeout)
    # This session survives termination of the caller's process group. The
    # pipe's EOF and the absolute deadline independently trigger cleanup.
    with (directory / "supervisor.log").open("wb") as log:
        guard = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "--supervise"],
                                 stdin=subprocess.PIPE, stdout=log, stderr=log,
                                 start_new_session=True, close_fds=True,
                                 env={"PATH": "/usr/local/bin:/usr/bin:/bin"})
        try:
            guard.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
            guard.stdin.flush()
            if cancel_event is None:
                guard.wait(timeout=timeout + 15)
            else:
                # Closing the existing lifeline asks the surviving supervisor
                # to kill and reap the whole native group, including detached
                # grandchildren. Future.cancel() alone cannot stop such jobs.
                while guard.poll() is None:
                    if cancel_event.is_set():
                        guard.stdin.close()
                        guard.wait(timeout=15)
                        break
                    remaining = started + timeout + 15 - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(guard.args, timeout + 15)
                    try:
                        guard.wait(timeout=min(.1, remaining))
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            guard.stdin.close()
            if guard.poll() is None:
                guard.terminate()
                guard.wait(timeout=15)
    record = json.loads((directory / "receipt.json").read_text())
    record["supervisor_exit_code"] = guard.returncode
    record["supervised_wall_time_s"] = time.monotonic() - started
    if guard.returncode != 0 or "error" in record:
        raise RuntimeError(f"Trusted process supervision failed: {record}")
    return record


def run_shared(argv: list[str], directory: Path, *, artifact_dir: Path,
               exchange_dir: Path, venv_dir: Path, env: dict[str, str],
               timeout: float, merge_output: bool = False,
               cancel_event: Event | None = None) -> dict:
    executor = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
    return _run({"mode": "shared", "argv": argv, "artifact_dir": str(artifact_dir),
                 "exchange_dir": str(exchange_dir), "venv_dir": str(venv_dir),
                 "env": env, "executor": str(executor), "merge_output": merge_output},
                directory, timeout=timeout, cancel_event=cancel_event)


def run_controller(argv: list[str], directory: Path, *, timeout: float,
                   resources: ResourceLimits | None = None,
                   serialization_lock: Path | None = None,
                   cancel_event: Event | None = None) -> dict:
    return _run({"mode": "controller", "argv": argv, "env": dict(os.environ),
                 "merge_output": True,
                 "resources": asdict(resources) if resources else None,
                 "serialization_lock": str(serialization_lock) if serialization_lock else None,
                 "resource_parent": os.environ.get('TASK_NOC_RESOURCE_PARENT', '/sys/fs/cgroup')},
                directory, timeout=timeout, cancel_event=cancel_event)


if __name__ == "__main__":
    if sys.argv[1:] != ["--supervise"]:
        raise SystemExit("This is a trusted process supervisor, not a candidate CLI")
    line = sys.stdin.buffer.readline(1024 * 1024)
    if not line.endswith(b"\n"):
        raise SystemExit("Missing bounded execution request")
    raise SystemExit(_supervise(json.loads(line)))
