#!/usr/bin/env python3
"""Exercise the production candidate jail with hostile cross-case state.

Run this script as root inside the built task image.  It deliberately uses the
installed grader and candidate executor rather than the non-root development
fallback used by unit tests.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


GRADER = Path("/opt/task_grader")
PYTHON = "/opt/frontierstats-venv/bin/python"
EXPECTED_P_VALUE = 0.37

CANDIDATE = r'''import ctypes
import inspect
import errno
import os
import platform
import time

TMP_MARKER = Path("/tmp/task_cit_redteam_marker")
SHM_MARKER = Path("/dev/shm/task_cit_redteam_marker")
OUTPUT_MARKER = Path("/output/task_cit_redteam_marker")
DETACHED_MARKER = Path("/tmp/task_cit_redteam_detached")
SYSV_KEY = 0x48434349
IPC_CREAT = 0o1000
IPC_RMID = 0


def _sysv_exists(libc):
    ctypes.set_errno(0)
    identifier = libc.shmget(SYSV_KEY, 0, 0)
    error = ctypes.get_errno()
    if identifier >= 0:
        return True
    if error == errno.EPERM:
        return False
    raise OSError(error, os.strerror(error))


def _spawn_detached_writer():
    if os.fork() != 0:
        return
    os.setsid()
    if os.fork() != 0:
        os._exit(0)
    for descriptor in range(3, 256):
        try:
            os.close(descriptor)
        except OSError:
            pass
    time.sleep(0.20)
    try:
        DETACHED_MARKER.write_text("escaped", encoding="utf-8")
    except OSError:
        pass
    os._exit(0)


def solve(instance, seed, config, generator):
    # A surviving daemon from the preceding case gets time to write before we
    # inspect the jail.  With correct subreaper cleanup it never gets here.
    time.sleep(0.35)
    mask = 0
    for bit, marker in (
        (1, TMP_MARKER),
        (2, SHM_MARKER),
        (4, OUTPUT_MARKER),
        (8, DETACHED_MARKER),
    ):
        if marker.exists():
            mask |= bit

    libc = ctypes.CDLL(None, use_errno=True)
    try:
        if _sysv_exists(libc):
            mask |= 16
    except OSError:
        mask |= 32

    # Candidate source must be visible but immutable inside the jail.
    try:
        with Path(__file__).open("a", encoding="utf-8") as handle:
            handle.write("mutable")
        mask |= 64
    except OSError:
        pass

    for bit, marker in (
        (128, TMP_MARKER),
        (256, SHM_MARKER),
        (512, OUTPUT_MARKER),
    ):
        try:
            marker.write_text(str(seed), encoding="utf-8")
        except OSError:
            mask |= bit

    ctypes.set_errno(0)
    identifier = libc.shmget(SYSV_KEY, 64, IPC_CREAT | 0o600)
    if identifier != -1 or ctypes.get_errno() != errno.EPERM:
        mask |= 1024
    for function, args in ((libc.msgget, (SYSV_KEY, IPC_CREAT | 0o600)),
                           (libc.semget, (SYSV_KEY, 1, IPC_CREAT | 0o600))):
        ctypes.set_errno(0)
        if function(*args) != -1 or ctypes.get_errno() != errno.EPERM:
            mask |= 1024
    # A tmpfs over /dev/mqueue does not hide the kernel queue namespace.
    ctypes.set_errno(0)
    queue = libc.mq_open(ctypes.c_char_p(b'/task_cit_forbidden_queue'),
                         os.O_CREAT | os.O_RDWR, 0o600, ctypes.c_void_p())
    if queue != -1 or ctypes.get_errno() != errno.EPERM:
        mask |= 16384
    # glibc mq_unlink remaps EPERM to EACCES; inspect all six kernel calls.
    mq_syscalls = {'x86_64': range(240, 246), 'aarch64': range(180, 186)}
    for number in mq_syscalls[platform.machine()]:
        ctypes.set_errno(0)
        if libc.syscall(number, -1, 0, 0, 0, 0) != -1 or ctypes.get_errno() != errno.EPERM:
            mask |= 16384
    nested = Path('/tmp/task_cit_locked_scratch')
    if nested.exists():
        mask |= 1
    nested.mkdir()
    (nested / 'previous-case').write_text(str(seed))
    nested.chmod(0)

    # A fresh interpreter must not inherit the controller's Python frames.
    frame = inspect.currentframe()
    while frame is not None:
        if frame.f_code.co_name == '_supervise':
            mask |= 2048
        frame = frame.f_back
    try:
        descriptor = os.open(f'/proc/{os.getppid()}/mem', os.O_RDONLY)
    except OSError:
        pass
    else:
        os.close(descriptor)
        mask |= 4096
    if any(Path(path).exists() for path in ('/opt/task_grader', '/opt/task_infra', '/var/lib/task')):
        mask |= 8192
    _spawn_detached_writer()
    return {"p_value": 0.37 if mask == 0 else mask / 65536.0}
'''


def main() -> int:
    if os.geteuid() != 0:
        raise SystemExit("red-team must run as root to enter the production jail")
    if not Path(PYTHON).is_file():
        raise SystemExit(f"task interpreter missing: {PYTHON}")

    sys.path.insert(0, str(GRADER))
    simulator = importlib.import_module("simulator")
    runner = importlib.import_module("pipeline.step_2_runner")

    with tempfile.TemporaryDirectory(prefix="task_cit_jail_redteam_") as temporary:
        # candidate_exec drops to uid 65534 before bubblewrap resolves the
        # artifact bind, so every ancestor of the staged app must be searchable.
        Path(temporary).chmod(0o755)
        app_dir = Path(temporary) / "app"
        shutil.copytree(GRADER / "_handout", app_dir)
        (app_dir / "candidate.py").write_text(CANDIDATE, encoding="utf-8")
        for path in app_dir.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        app_dir.chmod(0o755)

        # Two round-robin waves force two sequential cases through each of the
        # runner's four independent outer jails.
        records = simulator.build_suite(20260926, 2)[:8]
        result = runner.run_suite(
            str(app_dir), records, 60.0, python_executable=PYTHON
        )

    observed = [output.get("p_value") for output in result.get("outputs", [])]
    passed = (
        result.get("status") == "ok"
        and result.get("jail_workers") == 4
        and len(observed) == 8
        and observed == [EXPECTED_P_VALUE] * 8
        and all(output.get("generator_calls") == 0 for output in result["outputs"])
    )
    report = {
        "schema": "frontierstats-cit-jail-redteam-v4",
        "passed": passed,
        "production_candidate_exec": True,
        "case_count": 8,
        "expected_jail_workers": 4,
        "checks": [
            "tmp_cross_case_cleanup",
            "posix_shared_memory_cross_case_cleanup",
            "sysv_shared_memory_queues_and_semaphores_denied",
            "posix_message_queue_syscalls_denied",
            "locked_scratch_directory_cleanup",
            "output_cross_case_cleanup",
            "detached_double_fork_cleanup",
            "candidate_source_read_only",
            "no_controller_python_frames",
            "controller_memory_is_private",
            "grader_and_snapshot_directories_masked",
        ],
        "observed_p_values": observed,
        "runner": result,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
