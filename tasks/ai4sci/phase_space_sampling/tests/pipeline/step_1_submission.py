"""Step 1 - frozen-file gate + source-only submission copy.

Shared by both graders, at different depth:
  * loop_test_cli.py uses restore_fixed_files() only - the tamper gate before it
    scores the checkpoint the agent left behind (no retrain).
  * verify.py uses check_frozen() + collect_sources(): a source-only copy of /app
    for the from-scratch retrain, with every [files].fixed path restored from the
    pristine bytes vendored under tests/_handout/.

Contract:
  * fail closed - a missing/empty _handout tree raises; callers turn that into
    reward 0, never a pass;
  * symlinks never enter the copy;
  * only .py files plus three whitelisted root files are copied, under per-file
    and total size caps. This is the STRUCTURAL half of two controls: the retrain
    can only start from source, so a submitted checkpoint, a saved adaptive grid,
    a sample cache or a copy of the matrix-element library never reaches the
    scored run (the other half is step_2_runner's freshness floor on the model
    directory). The caps are generous for code - the largest reference rung is
    ~45 kB across three files - and tight against data: the process tables
    Pepper needs are 73 MB and the PDF grid 27 MB.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import tempfile

_MAX_FILE_BYTES = 256_000
_MAX_TREE_BYTES = 2_000_000
_MAX_MANIFEST_BYTES = 1_000_000
_MANIFEST_FILES = {"uv.lock", "pyproject.toml"}

_EXCLUDED_DIRS = {
    ".cache", ".git", ".venv", "__pycache__", "pepper_cache", "venv", "wandb",
}
_EXCLUDED_ROOT_DIRS = {"runs"}
_ALLOWED_ROOT_FILES = {"pyproject.toml", "uv.lock", "config.yaml"}


def handout_dir(tests_dir: str) -> str:
    return os.path.join(tests_dir, "_handout")


def fixed_relpaths(tests_dir: str) -> list[str]:
    """The frozen surface, read from _handout/fixed_files.json (mirrors
    task.toml [files].fixed). A listed file with no vendored original is an
    error, never a silently unchecked file."""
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
            raise RuntimeError(f"fixed file {rel!r} has no pristine original under {root}")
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
    dst = tempfile.mkdtemp(prefix="task_cnf_src_")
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
            cap = _MAX_MANIFEST_BYTES if rel in _MANIFEST_FILES else _MAX_FILE_BYTES
            if size > cap:
                raise RuntimeError(f"submission file too large: {rel} ({size} bytes > {cap})")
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
    # The candidate executes as an UNPRIVILEGED uid (65534 outside its user namespace),
    # so the source copy must be world-readable: mkdtemp() makes a 0700 root-owned
    # directory, which the sandboxed interpreter cannot even open. Root-owned and
    # read-only for everyone else is exactly the boundary wanted (measured 2026-09-07:
    # "can't open file .../interface.py: Permission denied" under a uid-dropping executor).
    os.chmod(dst, 0o755)
    for dirpath, dirs, files in os.walk(dst):
        for d in dirs:
            os.chmod(os.path.join(dirpath, d), 0o755)
        for f in files:
            os.chmod(os.path.join(dirpath, f), 0o644)
    return dst
