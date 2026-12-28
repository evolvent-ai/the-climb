"""Source capture and fixed-file restoration shared by both grading entrypoints.
Only source and declarations enter the fresh training run; checkpoints do not.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import tempfile

_MAX_FILE_BYTES = 200_000
_MAX_TREE_BYTES = 4_000_000
# Artifacts, caches, and data never enter the rebuild source copy.
_EXCLUDED_DIRS = {
    ".cache", ".git", ".test", ".venv", "__pycache__", "assets",
    "checkpoint", "checkpoints", "data", "datasets", "models", "outputs",
    "runs", "submission", "venv", "wandb",
}
_ALLOWED_ROOT_FILES = {"pyproject.toml", "uv.lock", "config.yaml"}


def originals_dir(tests_dir: str) -> str:
    return os.path.join(tests_dir, "_handout")


def fixed_relpaths(tests_dir: str) -> list[str]:
    """The frozen surface = exactly the manifest tests/_handout/fixed_files.json
    (mirrors task.toml [files].fixed); the vendored bytes under _handout/ are
    the check + restore source, so a listed file without vendored bytes cannot
    pass (fail closed)."""
    root = originals_dir(tests_dir)
    manifest = os.path.join(root, "fixed_files.json")
    with open(manifest, encoding="utf-8") as f:
        listed = json.load(f)
    if (not isinstance(listed, list) or not listed
            or not all(isinstance(x, str) and x for x in listed)):
        raise RuntimeError(f"bad fixed-files manifest: {manifest}")
    out = sorted(set(listed))
    for rel in out:
        path = os.path.join(root, rel)
        if (os.path.normpath(rel).startswith(("..", "/"))
                or os.path.islink(path) or not os.path.isfile(path)):
            raise RuntimeError(f"manifest entry without pristine bytes: {rel}")
    return out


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
    """Relpaths of frozen files whose submitted bytes differ from the pristine
    originals. Missing files and symlinks count as mismatches (fail closed)."""
    bad: list[str] = []
    root = originals_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        sub = os.path.join(app_dir, rel)
        if os.path.islink(sub) or not os.path.isfile(sub):
            bad.append(rel)
            continue
        if _sha256(sub) != _sha256(os.path.join(root, rel)):
            bad.append(rel)
    return bad


def collect_sources(app_dir: str, tests_dir: str) -> str:
    """Source-only copy for the rebuild: the agent's .py files (+ root
    manifests), then the frozen originals restored on top. Returns the temp
    copy path (removed at exit)."""
    app = os.path.abspath(app_dir)
    if not os.path.isdir(app):
        raise RuntimeError(f"submission dir missing: {app}")
    dst = tempfile.mkdtemp(prefix="task_resconn_src_")
    atexit.register(shutil.rmtree, dst, ignore_errors=True)

    total = 0
    for dirpath, dirs, files in os.walk(app):
        dirs[:] = [d for d in dirs
                   if d not in _EXCLUDED_DIRS and not d.startswith(".")
                   and not os.path.islink(os.path.join(dirpath, d))]
        rel_root = os.path.relpath(dirpath, app)
        for name in files:
            src = os.path.join(dirpath, name)
            rel = name if rel_root == "." else os.path.join(rel_root, name)
            if os.path.islink(src) or not os.path.isfile(src):
                continue
            if not (name.endswith(".py") or rel in _ALLOWED_ROOT_FILES):
                continue
            size = os.path.getsize(src)
            if size > _MAX_FILE_BYTES:
                raise RuntimeError(f"submission file too large: {rel} ({size} bytes)")
            total += size
            if total > _MAX_TREE_BYTES:
                raise RuntimeError(f"submission source tree too large ({total} bytes)")
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(src, target)

    root = originals_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        target = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(root, rel), target)

    # The rebuild runs inside the privilege-dropped candidate sandbox
    # (uid 65534): every directory must be traversable and every source file
    # readable from there. The copy holds only grader-restored + agent .py
    # sources — nothing secret — so 0755/0644 is safe.
    os.chmod(dst, 0o755)
    for dirpath, dirs, files in os.walk(dst):
        for d in dirs:
            os.chmod(os.path.join(dirpath, d), 0o755)
        for name in files:
            os.chmod(os.path.join(dirpath, name), 0o644)
    return dst
