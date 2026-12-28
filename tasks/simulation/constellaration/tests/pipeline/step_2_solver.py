#!/usr/bin/env python3
"""Execute the restored fixed interface inside the shared candidate sandbox.

After step_1 restores /app/interface.py, this module runs
    /opt/constellaration-venv/bin/python /app/interface.py --run --output <staged>
through candidate_exec ($TASK_INFRA_DIR/candidate_exec.py, default /opt/task_infra)
— the house pattern: fresh user+net namespace pair with no route out (private
loopback UP for intra-candidate use only), /app bound read-only, one writable /output seam
(copied back only on exit 0). interface.py imports the editable /app/solve.py
per /app/config.yaml and atomically writes the canonical document into
/output; because /app is read-only in the sandbox, this module then performs
the same all-or-nothing atomic install into /app/submission.json the interface
performed when it ran unjailed (root-side, dir-fd anchored O_EXCL temp +
rename + fsync via step_2_runner.install_submission). On ANY failure —
timeout, nonzero exit, missing/non-regular/oversized staged artifact — nothing
is installed and the previous /app/submission.json is untouched. Nothing the
candidate prints is trusted: the artifact bytes are re-captured and
physics-scored grader-side. Interpreter = read-only pinned grader venv, never
the agent-writable /app/.venv. No -I flag: the step executes candidate code by
design and needs /app importable for `from solve import solve`. Inside the
sandbox only /app (ro), the grader venv, and /output are visible: no network,
no /data, no /opt/constellaration-src — fetch during the agent phase, embed
under /app.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import stat
import subprocess
import tempfile
import time
from functools import cache

_VENV_DIR = "/opt/constellaration-venv"
_VENV_PY = _VENV_DIR + "/bin/python"
_STDERR_TAIL_BYTES = 4096
_PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py"
)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise OSError(f"module unavailable at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def _candidate_exec():
    """Shared executor (house pattern): netns shim + privilege-dropped sandbox chain."""
    return _load(_CANDIDATE_EXEC, "task_candidate_exec")


@cache
def _runner():
    """step_2_runner: shares the handout byte cap + anchored atomic write."""
    return _load(os.path.join(_PIPELINE_DIR, "step_2_runner.py"), "task_solver_runner")


def _stderr_tail(raw: bytes) -> str:
    lines = raw[-_STDERR_TAIL_BYTES:].decode("utf-8", "replace").strip().splitlines()
    return lines[-1] if lines else ""


def _read_staged(path: str, limit: int) -> bytes:
    """Bounded no-follow read of the staged artifact (root-side)."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("staged submission.json must be a regular file")
        if info.st_size > limit:
            raise OSError(f"staged submission.json exceeds the {limit}-byte public cap")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > limit:
                raise OSError(f"staged submission.json exceeds the {limit}-byte public cap")
            chunks.append(chunk)
    finally:
        os.close(fd)


def _install_submission(out_dir: str, app_dir: str) -> str:
    runner = _runner()
    source = os.path.join(out_dir, runner.CANONICAL_ARTIFACT)
    try:
        named = os.lstat(source)
    except OSError:
        return "interface produced no submission.json"
    if not stat.S_ISREG(named.st_mode):
        return "staged submission.json must be a regular file"
    try:
        raw = _read_staged(source, runner.submission_byte_limit())
        runner.install_submission(app_dir, raw)
    except OSError as exc:
        return f"submission install failed: {exc}"
    return ""


def run_interface(app_dir: str, timeout_sec: float) -> dict:
    """Run interface.py --run inside the candidate sandbox; never raises."""
    out = {"error": "", "elapsed_s": 0.0}
    app_dir = os.path.abspath(app_dir)
    interface_path = os.path.join(app_dir, "interface.py")
    if not os.access(_VENV_PY, os.X_OK):
        out["error"] = "pinned venv python unavailable"
        out["evaluation_error"] = "evaluation_failed"
        return out
    if not os.path.isfile(interface_path):
        out["error"] = "interface.py missing after restore"
        out["evaluation_error"] = "evaluation_failed"
        return out
    try:
        candidate_exec = _candidate_exec()
    except OSError as exc:
        out["error"] = f"candidate executor unavailable: {exc}"
        out["evaluation_error"] = "evaluation_failed"
        return out
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "PYTHONPATH": app_dir,
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    started = time.monotonic()
    # Root-private 0700 scratch (mkdtemp); candidate_exec stages a 65534-owned
    # copy as /output and copies back only on rc==0. Never honor a
    # candidate-controlled TMPDIR here.
    out_dir = tempfile.mkdtemp(prefix="task_constel_solve_", dir="/tmp")
    try:
        try:
            proc = candidate_exec.run(
                [_VENV_PY, interface_path, "--run", "--output",
                 os.path.join(out_dir, "submission.json")],
                artifact_dir=app_dir,
                output_dir=out_dir,
                venv_dir=_VENV_DIR,
                env=env,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            out["error"] = f"solve wall-clock timeout at {timeout_sec:.0f}s"
            return out
        except OSError as exc:
            out["error"] = f"could not start the interface: {exc}"
            out["evaluation_error"] = "evaluation_failed"
            return out
        if proc.returncode != 0:
            out["error"] = (
                f"interface exited {proc.returncode}: {_stderr_tail(proc.stderr or b'')}"
            )
            return out
        out["error"] = _install_submission(out_dir, app_dir)
        return out
    finally:
        out["elapsed_s"] = time.monotonic() - started
        shutil.rmtree(out_dir, ignore_errors=True)
