"""Restore fixed bytes and validate the editable source tree."""

from __future__ import annotations

import os
import hashlib
import json
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

FIXED_FILES = (
    "interface.py",
    "contract.py",
    "evaluate.py",
    "simulator.py",
    "metrics.py",
    "protocol.py",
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
        with tempfile.NamedTemporaryFile(dir=app, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(source.read_bytes())
            os.fchmod(handle.fileno(), 0o644)
        os.replace(temporary, target)
    return str(app)


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_regular(parent_fd: int, name: str) -> bytes:
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 16 * 1024**2:
            raise ValueError("source file must be regular and at most 16 MiB")
        blocks, size = [], 0
        while block := os.read(descriptor, 1024**2):
            size += len(block)
            if size > 16 * 1024**2:
                raise ValueError("source file changed or exceeded size cap")
            blocks.append(block)
        after = os.fstat(descriptor)
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if _identity(before) != _identity(after) or _identity(after) != _identity(current):
            raise ValueError("source changed during capture")
        return b"".join(blocks)
    finally:
        os.close(descriptor)


@contextmanager
def capture_submission(app_dir: str, tests_dir: str):
    """Capture regular source through no-follow directory descriptors.

    Holding each directory open prevents an ancestor-symlink swap from making
    the privileged grader read outside the application tree.
    """
    app = Path(restore_fixed_files(app_dir, tests_dir))
    with tempfile.TemporaryDirectory(prefix="task_conformal_source_") as directory:
        destination = Path(directory)
        destination.chmod(0o755)
        manifest, total = {}, 0

        def store_file(member: Path, encoded: bytes):
            nonlocal total
            total += len(encoded)
            if total > 64 * 1024**2 or len(manifest) >= 4096:
                raise ValueError("source tree exceeds 64 MiB or 4096 files")
            target = destination / member
            target.write_bytes(encoded)
            target.chmod(0o644)
            manifest[member.as_posix()] = hashlib.sha256(encoded).hexdigest()

        def copy_directory(descriptor: int, relative: Path):
            for name in sorted(os.listdir(descriptor)):
                if name in {".venv", ".git", "__pycache__", ".pytest_cache"}:
                    continue
                if not relative.parts and name in FIXED_FILES:
                    continue
                info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                member = relative / name
                target = destination / member
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
                    try:
                        target.mkdir(mode=0o755)
                        copy_directory(child, member)
                    finally:
                        os.close(child)
                    continue
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("source members must be regular files or directories")
                if member.suffix in {".pyc", ".pyo"}:
                    continue
                store_file(member, _read_regular(descriptor, name))

        root_fd = os.open(app, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            copy_directory(root_fd, Path())
        finally:
            os.close(root_fd)
        # The live application may be edited during loop-test. Fixed executable
        # bytes come directly from the protected handout into the snapshot;
        # reading them back from /app would reopen the restore/capture race.
        handout = Path(os.environ.get("HANDOUT_DIR", Path(tests_dir) / "_handout"))
        for name in FIXED_FILES:
            store_file(Path(name), (handout / name).read_bytes())
        candidate = (destination / "candidate.py").read_bytes()
        config = (destination / "config.yaml").read_bytes()
        if len(candidate) > 2_000_000 or len(config) > 65_536:
            raise ValueError("candidate.py or config.yaml exceeds its byte cap")
        compile(candidate, "candidate.py", "exec")
        fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        yield {"path": str(destination), "source_sha256": fingerprint,
               "files": manifest, "source_bytes": total}
