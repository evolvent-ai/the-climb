"""Step 1 — frozen-file gate + source-only submission copy.

The frozen surface is task.toml [files].fixed = every file under deepspec/,
interface.py and the eval prompts; the pristine bytes are vendored under
tests/_handout/ (listed in tests/_handout/fixed_files.json). The ONLY thing a
submission contributes is /app/draft_algo/ (Python files, any helper modules).

  * loop_test_cli.py uses check_frozen() before scoring the submitted checkpoint;
  * verify.py uses check_frozen() + collect_sources(): a temp source tree =
    the pristine frozen files + the agent's draft_algo/, for the retrain.
Fail closed: a missing handout raises; symlinks never enter the copy; per-file
and total size caps bound the package.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import stat
import tempfile

_MAX_FILE_BYTES = 400_000
_MAX_PKG_BYTES = 4_000_000
_MAX_PKG_FILES = 4096
_MAX_PATH_BYTES = 4096
_PACKAGE_DIR = "draft_algo"


def handout_dir(tests_dir: str) -> str:
    return os.path.join(tests_dir, "_handout")


def fixed_relpaths(tests_dir: str) -> list[str]:
    p = os.path.join(handout_dir(tests_dir), "fixed_files.json")
    with open(p, encoding="utf-8") as f:
        rels = json.load(f)
    if not isinstance(rels, list) or not rels:
        raise RuntimeError("tests/_handout/fixed_files.json is empty")
    for rel in rels:
        if not os.path.isfile(os.path.join(handout_dir(tests_dir), rel)):
            raise RuntimeError(f"pristine handout file missing: {rel}")
    return sorted(rels)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen(app_dir: str, tests_dir: str) -> list[str]:
    """Relpaths of frozen files whose submitted bytes differ from the handout
    (missing files and symlinks count as mismatches)."""
    bad = []
    root = handout_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        sub = os.path.join(app_dir, rel)
        if os.path.islink(sub) or not os.path.isfile(sub):
            bad.append(rel)
            continue
        if _sha256(sub) != _sha256(os.path.join(root, rel)):
            bad.append(rel)
    return bad


def package_files(app_dir: str) -> list[str]:
    """Relative paths of the submission's package files (.py only, no symlinks)."""
    pkg = os.path.join(app_dir, _PACKAGE_DIR)
    if os.path.islink(pkg) or not os.path.isdir(pkg):
        raise RuntimeError(f"submission package missing: {pkg}")
    out, total = [], 0
    for dirpath, dirs, files in os.walk(pkg):
        dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")
                   and not os.path.islink(os.path.join(dirpath, d))]
        for name in sorted(files):
            src = os.path.join(dirpath, name)
            if os.path.islink(src) or not os.path.isfile(src) or not name.endswith(".py"):
                continue
            size = os.path.getsize(src)
            if size > _MAX_FILE_BYTES:
                raise RuntimeError(f"package file too large: {name} ({size} bytes)")
            rel = os.path.relpath(src, app_dir)
            path_size = len(rel.encode('utf-8'))
            if path_size > _MAX_PATH_BYTES or len(out) >= _MAX_PKG_FILES:
                raise RuntimeError('package path/count outside bound')
            total += size + path_size
            if total > _MAX_PKG_BYTES:
                raise RuntimeError(f"package too large ({total} bytes)")
            out.append(rel)
    for required in ("modeling.py", "loss.py", "draft_ops.py", "config.py"):
        if os.path.join(_PACKAGE_DIR, required) not in out:
            raise RuntimeError(f"draft_algo/{required} missing")
    return out


def _capture_source(app_dir, rel):
    """Read a stable bounded source file without traversing a symlink parent."""
    directory = os.open(app_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = rel.split(os.sep)
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, 'rb') as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_FILE_BYTES:
                raise RuntimeError('source file type/size outside bound')
            content = source.read(_MAX_FILE_BYTES + 1)
            after = os.fstat(source.fileno())
            current = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
            identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            if (len(content) != before.st_size or len(content) > _MAX_FILE_BYTES
                    or identity(before) != identity(after) or identity(after) != identity(current)):
                raise RuntimeError('source changed during capture')
            return content
    finally:
        os.close(directory)


def collect_sources(app_dir: str, tests_dir: str) -> str:
    """Temp source tree for the rebuild: pristine frozen files + the agent's
    package. Nothing else from /app carries (no data, no checkpoints)."""
    dst = tempfile.mkdtemp(prefix="task_specdec_src_")
    atexit.register(shutil.rmtree, dst, ignore_errors=True)
    root = handout_dir(tests_dir)
    for rel in fixed_relpaths(tests_dir):
        target = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(root, rel), target)
    total = 0
    for rel in package_files(app_dir):
        content = _capture_source(app_dir, rel)
        total += len(content) + len(rel.encode('utf-8'))
        if total > _MAX_PKG_BYTES:
            raise RuntimeError('captured package exceeds byte bound')
        target = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, 'wb') as output:
            output.write(content)
    for directory, _, names in os.walk(dst):
        os.chmod(directory, 0o755)
        for name in names:
            os.chmod(os.path.join(directory, name), 0o644)
    return dst
