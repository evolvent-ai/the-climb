"""Frozen-file handling and source-only submission collection.

loop_test restores the fixed files before scoring the current checkpoint. The
final verifier checks those files, then collects Python sources plus root
config.yaml, pyproject.toml and uv.lock, restoring the fixed files from the
pristine tests/_handout tree. A missing frozen original fails closed.

Symlinks, checkpoints, caches and data directories are excluded. Collected
ordinary files are capped at 64,000 bytes each; each dependency manifest at
1,000,000 bytes; and the whole collected tree at 2,000,000 bytes. These limits
bound submission size, but cannot prevent a compact hard-coded lookup table.
Clean-source training, private native references and the verifier's NSR/C
heuristic provide separate controls; their limitations are in reference.md.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import tempfile

# Dependency manifests have a separate cap because generated locks exceed the
# ordinary source-file cap. They still count toward the whole-tree limit.
_MAX_FILE_BYTES = 64_000
_MAX_TREE_BYTES = 2_000_000
_MAX_MANIFEST_BYTES = 1_000_000
_MANIFEST_FILES = {"uv.lock", "pyproject.toml"}

_EXCLUDED_DIRS = {
    ".cache", ".git", ".venv", "__pycache__", "venv", "wandb",
}
_EXCLUDED_ROOT_DIRS = {"runs"}
_ALLOWED_ROOT_FILES = {"pyproject.toml", "uv.lock", "config.yaml"}


def handout_dir(tests_dir: str) -> str:
    return os.path.join(tests_dir, "_handout")


def fixed_relpaths(tests_dir: str) -> list[str]:
    """Read the fixed-file list and require a pristine copy of every entry.

    _handout also contains trusted scoring helpers whose public copies are
    editable, so directory membership alone does not define the frozen set.
    """
    root = handout_dir(tests_dir)
    path = os.path.join(root, "fixed_files.json")
    try:
        with open(path) as f:
            listed = (json.load(f) or {}).get("fixed")
    except Exception as exc:  # noqa: BLE001 - fail closed, never fall back
        raise RuntimeError(f"unreadable frozen manifest {path}: {exc}") from exc
    if not isinstance(listed, list) or not listed:
        raise RuntimeError(f"frozen manifest {path} lists no files")
    out: list[str] = []
    for rel in listed:
        if not isinstance(rel, str) or not rel:
            raise RuntimeError(f"frozen manifest {path} has a non-string entry")
        if os.path.normpath(rel) != rel.strip("/") or rel.startswith(".."):
            raise RuntimeError(f"frozen manifest {path}: unsafe path {rel!r}")
        if not os.path.isfile(os.path.join(root, rel)):
            raise RuntimeError(f"fixed file {rel!r} has no pristine original "
                               f"under {root}")
        out.append(rel)
    return sorted(out)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_frozen(app_dir: str, tests_dir: str) -> list[str]:
    """Relpaths whose submitted bytes differ from the pristine originals.
    Missing files and symlinks count as mismatches (fail closed)."""
    bad: list[str] = []
    root = handout_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        sub = os.path.join(app_dir, rel)
        if os.path.islink(sub) or not os.path.isfile(sub):
            bad.append(rel)
            continue
        if _sha256(sub) != _sha256(os.path.join(root, rel)):
            bad.append(rel)
    return bad


def restore_fixed_files(app_dir: str, tests_dir: str) -> str:
    """Put the pristine bytes back over /app in place."""
    root = handout_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        dst = os.path.join(app_dir, rel)
        if os.path.islink(dst) or os.path.exists(dst):
            os.unlink(dst)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(root, rel), dst)
    return app_dir


def collect_sources(app_dir: str, tests_dir: str) -> str:
    """Source-only copy for the retrain, with the frozen originals on top."""
    app = os.path.abspath(app_dir)
    if not os.path.isdir(app):
        raise RuntimeError(f"submission dir missing: {app}")
    dst = tempfile.mkdtemp(prefix="task_pif_src_")
    atexit.register(shutil.rmtree, dst, ignore_errors=True)

    total = 0
    for dirpath, dirs, files in os.walk(app):
        rel_root = os.path.relpath(dirpath, app)
        dirs[:] = [d for d in dirs
                   if d not in _EXCLUDED_DIRS and not d.startswith(".")
                   and (rel_root != "." or d not in _EXCLUDED_ROOT_DIRS)
                   and not os.path.islink(os.path.join(dirpath, d))]
        for name in files:
            src = os.path.join(dirpath, name)
            rel = name if rel_root == "." else os.path.join(rel_root, name)
            if os.path.islink(src) or not os.path.isfile(src):
                continue
            if not (name.endswith(".py") or rel in _ALLOWED_ROOT_FILES):
                continue
            size = os.path.getsize(src)
            cap = (_MAX_MANIFEST_BYTES if rel in _MANIFEST_FILES
                   else _MAX_FILE_BYTES)
            if size > cap:
                raise RuntimeError(
                    f"submission file too large: {rel} ({size} bytes > {cap})")
            total += size
            if total > _MAX_TREE_BYTES:
                raise RuntimeError(f"submission source tree too large ({total} bytes)")
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(src, target)

    root = handout_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        target = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(root, rel), target)
    # The candidate runs unprivileged and needs read access to this root-owned
    # source copy; mkdtemp's initial 0700 mode would prevent interpreter startup.
    os.chmod(dst, 0o755)
    for dirpath, dirs, files in os.walk(dst):
        for d in dirs:
            os.chmod(os.path.join(dirpath, d), 0o755)
        for f in files:
            os.chmod(os.path.join(dirpath, f), 0o644)
    return dst
