"""Prepare a fresh candidate environment without executing candidate build hooks.

The trusted stage exports a frozen lock, downloads hash-checked wheels, and
installs into an empty venv. Candidate Python only runs in the execution worker.
Source extensions may be compiled by the editable prepare/train implementation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from common import EvaluationError, digest, stable_bytes


def _run(argv, *, deadline: float, cwd: Path | None = None, env: dict | None = None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EvaluationError("prepare_timeout")
    try:
        result = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=remaining, check=False)
    except subprocess.TimeoutExpired as exc:
        raise EvaluationError("prepare_timeout") from exc
    if result.returncode:
        raise EvaluationError("dependency_preparation_failed")
    return result


def prepare_venv(source: Path, work: Path, config: dict, *, deadline: float) -> Path:
    uv = shutil.which("uv", path="/usr/local/bin:/usr/bin:/bin")
    if not uv:
        raise EvaluationError("uv_unavailable")
    runtime = config.get("runtime", {})
    extra = runtime.get("extra", "gpu")
    if extra is not None and (not isinstance(extra, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", extra)):
        raise EvaluationError("invalid_dependency_extra")
    work.mkdir(parents=True, exist_ok=True)
    # Config discovery is restricted to the submitted project and frozen lock.
    # Project code is not installed; editable modules are imported from source.
    args = [uv, "export", "--frozen", "--no-dev", "--no-emit-project", "--no-editable",
            "--format", "requirements.txt", "--emit-index-url", "--project", str(source)]
    if extra:
        args += ["--extra", extra]
    safe_env = {k: v for k, v in os.environ.items()
                if not k.startswith(("PYTHON", "PIP_", "UV_")) and k != "VIRTUAL_ENV"}
    safe_env.update({"UV_PYTHON_DOWNLOADS": "never", "UV_NO_PROGRESS": "1",
                     "PYTHONNOUSERSITE": "1"})
    exported = _run(args, deadline=deadline, env=safe_env).stdout
    text = exported.decode()
    # Wheel-only acquisition avoids evaluating an sdist/project build backend.
    # Local mutable paths would contradict the clean-source/asset contract.
    if re.search(r"(?m)^\s*(-e\s|--editable|/|\.{1,2}/)", text) or "file:" in text:
        raise EvaluationError("dependency_requires_local_path")
    req = work / "requirements.txt"
    req.write_bytes(exported)
    wheels = work / "wheels"
    wheels.mkdir()
    _run([sys.executable, "-I", "-m", "pip", "download", "--disable-pip-version-check",
          "--only-binary=:all:", "--require-hashes", "--dest", str(wheels), "-r", str(req)],
         deadline=deadline, env=safe_env)
    venv = work / "venv"
    _run([uv, "venv", "--python", sys.executable, str(venv)], deadline=deadline, env=safe_env)
    _run([uv, "pip", "install", "--python", str(venv / "bin/python"), "--no-index",
          "--find-links", str(wheels), "--require-hashes", "-r", str(req)],
         deadline=deadline, env=safe_env)
    # candidate_exec runs as an unprivileged user; only this fresh environment
    # is made traversable. No grader data directory permissions are changed.
    for directory, dirs, files in os.walk(venv):
        Path(directory).chmod(0o755)
        for name in files:
            path = Path(directory) / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | 0o044)
    work.chmod(0o755)
    return venv


def empty_asset_manifest(source: Path) -> dict:
    manifest = json.loads(stable_bytes(source / "assets.json", 1024 * 1024))
    if manifest != {"schema_version": 1, "assets": []}:
        raise EvaluationError("external_assets_not_allowed")
    return {}


def prepare_assets(source: Path, *, deadline: float) -> dict:
    return empty_asset_manifest(source)


def capture_assets(app: Path, source: Path) -> dict:
    return empty_asset_manifest(source)
