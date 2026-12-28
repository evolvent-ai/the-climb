"""Restore fixed public files in place before scoring."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

DEFAULT_FIXED_FILES = ["interface.py"]


def _safe_rel(rel: str) -> Path:
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts or not rel or rel.endswith("/"):
        raise ValueError(f"unsafe fixed file path: {rel!r}")
    return path


def _fixed_files(tests_dir: Path) -> list[str]:
    raw = os.environ.get("FIXED_FILES_JSON") if os.environ.get("TASK_INTERNAL_FIXED_FILES_JSON") == "1" else None
    if raw:
        try:
            data = json.loads(raw)
            fixed = [str(item) for item in data if isinstance(item, str)]
            if fixed:
                return fixed
        except json.JSONDecodeError:
            pass
    manifest = tests_dir / "_handout" / "fixed_files.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            fixed = [str(item) for item in data if isinstance(item, str)]
            if fixed:
                return fixed
        except (OSError, json.JSONDecodeError):
            pass
    return list(DEFAULT_FIXED_FILES)


def _handout_dir(tests_dir: Path) -> Path:
    env = os.environ.get("HANDOUT_DIR") if os.environ.get("TASK_INTERNAL_HANDOUT_DIR") == "1" else None
    candidates = [Path(env)] if env else []
    candidates.extend([tests_dir / "_handout", tests_dir.parent / "environment", Path("/handout")])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError("no handout directory found")


def restore_fixed_files(app_dir: str | Path, tests_dir: str | Path) -> str:
    app = Path(app_dir).resolve()
    tests = Path(tests_dir).resolve()
    fixed = _fixed_files(tests)
    os.environ["FIXED_FILES_JSON"] = json.dumps(fixed)
    handout = _handout_dir(tests)
    for rel in fixed:
        safe = _safe_rel(rel)
        src = handout / safe
        dst = app / safe
        if not src.is_file():
            raise FileNotFoundError(f"fixed file missing from handout: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            os.unlink(dst)
        shutil.copy2(src, dst)
    return str(app)
