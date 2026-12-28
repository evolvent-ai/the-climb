"""Restore fixed bytes and validate the editable source tree."""

from __future__ import annotations

import os
import py_compile
import shutil
from pathlib import Path

FIXED_FILES = (
    "interface.py",
    "contract.py",
    "evaluate.py",
    "simulator.py",
    "metrics.py",
    "protocol.py",
    "search_api.py",
    "problem_description.txt",
    "instance_schema.json",
    "solution_schema.json",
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
