"""Capture the submitted source and installed environment before a fresh search."""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
_IGNORED_PARTS = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"})
_GENERATED_FLOW_DIRS = frozenset({"logs", "reports", "results", "objects"})
_SYSTEM_LINK_ROOTS = ("/usr/", "/lib/", "/lib64/", "/bin/")
_FIXED_FILES = ("interface.py", "parameter_domain.json")


class CaptureError(ValueError):
    """The submitted bytes could not be captured stably within their public bounds."""


@dataclass(frozen=True)
class CaptureLimits:
    source_bytes: int = 2 * 1024**3
    venv_bytes: int = 8 * 1024**3
    max_files: int = 150_000
    max_file_bytes: int = 1024**3


@dataclass(frozen=True)
class _Entry:
    signature: tuple[int, int, int, int, int, int]
    link: str | None


@dataclass
class CapturedSubmission:
    root: Path
    source_dir: Path
    venv_dir: Path
    receipt: dict

    def close(self) -> None:
        shutil.rmtree(self.root)

    def __enter__(self) -> CapturedSubmission:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _signature(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise CaptureError("submission capture exceeded the evaluation deadline")


def _open_directory_component(name: str | Path, *, dir_fd: int | None = None) -> int:
    """Bind a non-link directory entry to the actual descriptor we will use."""
    before = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    if not stat.S_ISDIR(before.st_mode):
        raise CaptureError("submitted directory component is not a real directory")
    descriptor = os.open(name, _DIRECTORY_FLAGS, dir_fd=dir_fd)
    try:
        opened = os.fstat(descriptor)
        after = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        expected = before.st_dev, before.st_ino
        if any(not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != expected
               for info in (opened, after)):
            raise CaptureError("submitted directory changed while opening")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _open_root_directory(root: Path) -> int:
    # Check ancestors as well as the root before restoring fixed files. Do not
    # rely only on O_NOFOLLOW, whose directory behavior differs across runtimes.
    path = Path(os.path.abspath(root))
    descriptor = _open_directory_component(Path(path.anchor))
    try:
        for part in path.parts[1:]:
            child = _open_directory_component(part, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _skip(relative: Path, source: bool) -> bool:
    if not source:
        return "__pycache__" in relative.parts
    if len(relative.parts) == 1 and relative.name in _FIXED_FILES:
        return True
    if any(part in _IGNORED_PARTS for part in relative.parts):
        return True
    parts = relative.parts
    return any(parts[i] == "flow" and parts[i + 1] in _GENERATED_FLOW_DIRS for i in range(len(parts) - 1))


def _link_target(root: Path, relative: Path, target: str, *, source: bool) -> str:
    resolved = os.path.normpath(os.path.join(str(root / relative.parent), target))
    if resolved == str(root) or resolved.startswith(str(root) + os.sep):
        return os.path.relpath(resolved, str(root / relative.parent))
    if not source and os.path.isabs(target) and resolved.startswith(_SYSTEM_LINK_ROOTS):
        return resolved
    raise CaptureError(f"link escapes the submitted tree: {relative}")


def _inventory(root: Path, *, source: bool, limits: CaptureLimits, deadline: float) -> dict[Path, _Entry]:
    entries: dict[Path, _Entry] = {}
    total = 0

    def visit(directory_fd: int, parent: Path) -> None:
        nonlocal total
        for name in sorted(os.listdir(directory_fd)):
            _check_deadline(deadline)
            relative = parent / name
            if _skip(relative, source):
                continue
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child_fd = _open_directory_component(name, dir_fd=directory_fd)
                try:
                    if (os.fstat(child_fd).st_dev, os.fstat(child_fd).st_ino) != (info.st_dev, info.st_ino):
                        raise CaptureError(f"directory changed during capture: {relative}")
                    visit(child_fd, relative)
                finally:
                    os.close(child_fd)
                continue
            if stat.S_ISLNK(info.st_mode):
                target = os.readlink(name, dir_fd=directory_fd)
                link = _link_target(root, relative, target, source=source)
            elif stat.S_ISREG(info.st_mode):
                if info.st_size > limits.max_file_bytes:
                    raise CaptureError(f"submitted file exceeds the byte cap: {relative}")
                link = None
                total += info.st_size
            else:
                raise CaptureError(f"submitted path is not a regular file or safe link: {relative}")
            entries[relative] = _Entry(_signature(info), link)
            if len(entries) > limits.max_files or total > (limits.source_bytes if source else limits.venv_bytes):
                raise CaptureError("submitted tree exceeds the file-count or byte cap")

    root_fd = _open_root_directory(root)
    try:
        visit(root_fd, Path())
    finally:
        os.close(root_fd)
    return entries


def _open_relative(root_fd: int, relative: Path) -> int:
    directory_fd = os.dup(root_fd)
    try:
        for part in relative.parts[:-1]:
            next_fd = _open_directory_component(part, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        return os.open(relative.name, _FILE_FLAGS, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)


def _capture_tree(root: Path, destination: Path, *, source: bool, limits: CaptureLimits,
                  deadline: float, fixed: dict[str, bytes] | None = None) -> dict:
    root_info = os.stat(root, follow_symlinks=False)
    if not stat.S_ISDIR(root_info.st_mode):
        raise CaptureError("submitted root is not a real directory")
    root_identity = root_info.st_dev, root_info.st_ino
    entries = _inventory(root, source=source, limits=limits, deadline=deadline)
    digest = hashlib.sha256()
    total = 0
    destination.mkdir(mode=0o755)
    root_fd = _open_root_directory(root)
    try:
        if _signature(os.fstat(root_fd))[:2] != root_identity:
            raise CaptureError("submitted root was replaced before capture")
        for relative, entry in entries.items():
            _check_deadline(deadline)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
            digest.update(str(relative).encode() + b"\0")
            if entry.link is not None:
                target.symlink_to(entry.link)
                digest.update(b"link\0" + entry.link.encode() + b"\0")
                continue
            source_fd = _open_relative(root_fd, relative)
            file_digest = hashlib.sha256()
            try:
                if _signature(os.fstat(source_fd)) != entry.signature:
                    raise CaptureError(f"submitted file changed before capture: {relative}")
                with target.open("xb") as output:
                    while chunk := os.read(source_fd, 1024 * 1024):
                        _check_deadline(deadline)
                        output.write(chunk)
                        file_digest.update(chunk)
                        total += len(chunk)
                        if total > (limits.source_bytes if source else limits.venv_bytes):
                            raise CaptureError("submitted tree grew past its byte cap")
                if _signature(os.fstat(source_fd)) != entry.signature:
                    raise CaptureError(f"submitted file changed while reading: {relative}")
            finally:
                os.close(source_fd)
            target.chmod(0o555 if entry.signature[2] & 0o111 else 0o444)
            digest.update(b"file\0" + file_digest.digest())
        if _inventory(root, source=source, limits=limits, deadline=deadline) != entries:
            raise CaptureError("submitted tree changed during capture")
        if _signature(os.stat(root, follow_symlinks=False))[:2] != root_identity:
            raise CaptureError("submitted root was replaced during capture")
    finally:
        os.close(root_fd)
    for name, raw in sorted((fixed or {}).items()):
        (destination / name).write_bytes(raw)
        (destination / name).chmod(0o444)
        digest.update(name.encode() + b"\0file\0" + hashlib.sha256(raw).digest())
        total += len(raw)
    if total > (limits.source_bytes if source else limits.venv_bytes) or len(entries) + len(fixed or {}) > limits.max_files:
        raise CaptureError("captured tree exceeds its declared byte or file-count cap")
    return {"sha256": digest.hexdigest(), "bytes": total, "files": len(entries) + len(fixed or {})}


def _restore_file(app: Path, handout: Path, name: str) -> bytes:
    raw = (handout / name).read_bytes()
    if not raw:
        raise CaptureError(f"fixed {name} is empty")
    directory_fd = _open_root_directory(app)
    temporary = f".{name}.{os.urandom(12).hex()}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory_fd)
        with os.fdopen(descriptor, "wb") as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        os.close(directory_fd)
    return raw


def capture_submission(app_dir: str | Path, tests_dir: str | Path, *, deadline: float,
                       venv_dir: str | Path | None = None, staging_parent: str | Path = "/tmp",
                       limits: CaptureLimits = CaptureLimits()) -> CapturedSubmission:
    """Return independent readable source/venv snapshots; callers must close the result.

    The already-installed candidate environment is copied as data, never imported or
    rebuilt by the trusted grader. Safe internal links and fixed system interpreter
    links are preserved. All source/config choices are frozen before the search.
    """
    app = Path(os.path.abspath(app_dir))
    handout = Path(tests_dir) / "_handout"
    installed_venv = Path(os.path.abspath(venv_dir or app / ".venv"))
    fixed = {name: _restore_file(app, handout, name) for name in _FIXED_FILES}
    root = Path(tempfile.mkdtemp(prefix="openroad_submission_", dir=staging_parent))
    root.chmod(0o711)
    try:
        source_receipt = _capture_tree(app, root / "source", source=True, limits=limits, deadline=deadline, fixed=fixed)
        venv_receipt = _capture_tree(installed_venv, root / "venv", source=False, limits=limits, deadline=deadline)
        if not (root / "source" / "config.yaml").is_file():
            raise CaptureError("config.yaml is missing from the submission")
        if not (root / "venv" / "bin" / "python").is_file():
            raise CaptureError("candidate environment has no readable bin/python")
        return CapturedSubmission(root, root / "source", root / "venv", {
            "source": source_receipt, "venv": venv_receipt,
            "fixed_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in fixed.items()},
        })
    except BaseException:
        shutil.rmtree(root)
        raise
