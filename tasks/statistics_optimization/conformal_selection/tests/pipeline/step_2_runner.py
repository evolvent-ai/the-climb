"""Run the interactive worker through the shared candidate sandbox."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path

_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py"
)
_TRUSTED_PROTOCOL = Path(__file__).resolve().parents[1] / "_handout" / "protocol.py"


@cache
def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise OSError(f"trusted module unavailable: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_suite(
    app_dir: str,
    records,
    timeout_s: float,
    python_executable: str,
) -> dict:
    app_dir = os.path.abspath(app_dir)
    executable = python_executable
    if not (os.path.isfile(executable) or os.path.islink(executable)):
        return {"status": "error", "outputs": [], "records": [], "elapsed_s": 0.0}
    timeout = max(float(timeout_s), 0.1)
    protocol = _load(str(_TRUSTED_PROTOCOL), "task_frontierstats_protocol")
    command = [executable, "-I", "-B", os.path.join(app_dir, "interface.py")]
    child_env = dict(os.environ)
    child_env.update(
        {
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PYTHONPATH": app_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    child_env["TASK_JAILED_CASE_ISOLATION"] = "1"
    try:
        with tempfile.TemporaryDirectory(prefix="frontierstats_exchange_") as exchange:
            os.chmod(exchange, 0o755)
            with tempfile.TemporaryFile() as stderr:
                if os.geteuid() == 0:
                    proc = _load(_CANDIDATE_EXEC, "task_candidate_exec").popen(
                        command,
                        artifact_dir=app_dir,
                        exchange_dir=exchange,
                        venv_dir=os.path.dirname(os.path.dirname(executable)),
                        env=child_env,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=stderr,
                    )
                else:
                    raise PermissionError("scored candidate execution requires the shared root-owned jail")
                try:
                    result = protocol.drive_process(proc, records, timeout)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)
                stderr.seek(0, os.SEEK_END)
                size = stderr.tell()
                stderr.seek(max(0, size - 2000))
                result["stderr_tail"] = stderr.read().decode("utf-8", "replace")
                return result
    except Exception as exc:
        return {
            "status": "error",
            "outputs": [],
            "records": [],
            "elapsed_s": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
