"""Stream grader-generated cases through the shared candidate sandbox."""

from __future__ import annotations

import importlib.util
import os
import resource
import subprocess
import tempfile
from functools import cache

from protocol import GenerationError, drive_process

_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py"
)


@cache
def _load_candidate_exec():
    spec = importlib.util.spec_from_file_location("task_candidate_exec", _CANDIDATE_EXEC)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {_CANDIDATE_EXEC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_suite(
    app_dir: str,
    records,
    timeout_s: float,
    python_executable: str | None = None,
) -> dict:
    app_dir = os.path.abspath(app_dir)
    executable = python_executable or os.path.join(app_dir, ".venv", "bin", "python")
    if not (os.path.isfile(executable) or os.path.islink(executable)):
        return {
            "status": "error",
            "outputs": [],
            "records": [],
            "elapsed_s": 0.0,
            "wall_elapsed_s": 0.0,
            "generator_elapsed_s": 0.0,
        }
    command = [executable, os.path.join(app_dir, "interface.py")]
    child_env = dict(os.environ)
    child_env.update(
        {
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PYTHONPATH": app_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    candidate_exec = _load_candidate_exec() if os.geteuid() == 0 else None
    try:
        if os.geteuid() == 0:
            child_env["TASK_JAILED_CASE_ISOLATION"] = "1"
            with tempfile.TemporaryDirectory(prefix="frontierstats_exchange_") as exchange:
                proc = candidate_exec.popen(
                    command,
                    artifact_dir=app_dir,
                    exchange_dir=exchange,
                    venv_dir=os.path.dirname(os.path.dirname(executable)),
                    env=child_env,
                    private_shm=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                result = drive_process(proc, records, timeout_s)
                result["peak_memory_mb"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
                return result
        if os.environ.get("TASK_UNSAFE_LOCAL_RUN") != "1":
            raise PermissionError("unsafe local fallback is disabled")
        proc = subprocess.Popen(
            command,
            cwd=app_dir,
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        result = drive_process(proc, records, timeout_s)
        result["peak_memory_mb"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        return result
    except GenerationError:
        raise
    except Exception as exc:
        return {
            "status": "error",
            "outputs": [],
            "records": [],
            "elapsed_s": 0.0,
            "wall_elapsed_s": 0.0,
            "generator_elapsed_s": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
