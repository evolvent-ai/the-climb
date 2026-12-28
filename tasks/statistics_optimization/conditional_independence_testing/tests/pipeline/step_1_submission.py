"""Restore fixed bytes and validate the editable source tree."""

from __future__ import annotations

import os
import hashlib
import py_compile
import shutil
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

FIXED_FILES = (
    "interface.py",
    "conditional_generator.py",
    "contract.py",
    "evaluate.py",
    "simulator.py",
    "metrics.py",
    "problem_description.txt",
)


def restore_fixed_files(app_dir: str, tests_dir: str) -> str:
    app = Path(app_dir).resolve()
    if not app.is_dir():
        raise ValueError("application directory is missing")
    handout = Path(os.environ.get("HANDOUT_DIR", Path(tests_dir) / "_handout"))
    for relative in FIXED_FILES:
        source = handout / relative
        target = app / relative
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"trusted handout missing {relative}")
        if target.exists() and target.is_symlink():
            target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    candidate = app / "candidate.py"
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError("candidate.py is missing or is a symlink")
    if candidate.stat().st_size > 2_000_000:
        raise ValueError("candidate.py exceeds the 2 MB source cap")
    py_compile.compile(str(candidate), doraise=True)
    return str(app)


@contextmanager
def capture_submission(app_dir: str, tests_dir: str):
    """Freeze one source version for every case in a scored evaluation."""
    app = Path(app_dir).resolve()
    if not app.is_dir():
        raise ValueError("application directory is missing")
    files = [
        p
        for p in app.glob("*.py")
        if ".venv" not in p.parts
        and "__pycache__" not in p.parts
        and p.relative_to(app).as_posix() not in FIXED_FILES
    ]
    files.append(app / "config.yaml")
    if len(files) > 256:
        raise ValueError("submission has more than 256 source files")
    with tempfile.TemporaryDirectory(prefix="frontierstats_submission_") as temporary:
        captured = Path(temporary)
        captured.chmod(0o755)
        total_bytes = 0
        hashes = {}
        for source in sorted(files):
            relative = source.relative_to(app)
            if any(parent.is_symlink() for parent in source.parents if parent != app):
                raise ValueError("submission source has a symlink parent")
            descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode) or before.st_size > 2_000_000:
                    raise ValueError("submission source is not a bounded regular file")
                with os.fdopen(descriptor, "rb", closefd=False) as handle:
                    content = handle.read(2_000_001)
                after = os.fstat(descriptor)
            finally:
                os.close(descriptor)
            if (
                len(content) != before.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns
            ):
                raise ValueError("submission source changed during capture")
            total_bytes += len(content)
            if total_bytes > 8_000_000:
                raise ValueError("submission exceeds the 8 MB source cap")
            target = captured / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            hashes[relative.as_posix()] = hashlib.sha256(content).hexdigest()
        restore_fixed_files(str(captured), tests_dir)
        yield {"path": str(captured), "files": hashes}
