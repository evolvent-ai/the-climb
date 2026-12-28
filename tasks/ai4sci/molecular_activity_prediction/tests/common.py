"""Trusted file handling shared by the grader stages."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

GRADER_DIR = Path(__file__).resolve().parent


class EvaluationError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_bytes(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise EvaluationError("invalid_file")
        blocks, size = [], 0
        while True:
            block = os.read(fd, min(1024 * 1024, limit - size + 1))
            if not block:
                break
            blocks.append(block)
            size += len(block)
            if size > limit:
                raise EvaluationError("file_too_large")
        after = os.fstat(fd)
        signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if signature(before) != signature(after) or size != before.st_size:
            raise EvaluationError("file_changed")
        return b"".join(blocks)
    finally:
        os.close(fd)


def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def tree_files(root: Path, *, excluded: frozenset[str] = frozenset(),
               excluded_paths: frozenset[Path] = frozenset()) -> list[Path]:
    if root.is_symlink() or not root.is_dir():
        raise EvaluationError("invalid_directory")
    result = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in excluded
                         and (Path(directory) / d).relative_to(root) not in excluded_paths)
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise EvaluationError("symlink_in_artifact")
        for name in sorted(files):
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                raise EvaluationError("invalid_artifact_file")
            result.append(path)
    return result


def capture_tree(source: Path, destination: Path, *, total_limit: int,
                 file_limit: int, excluded: frozenset[str] = frozenset(),
                 excluded_paths: frozenset[Path] = frozenset(),
                 suffixes: frozenset[str] | None = None) -> dict[str, str]:
    files = tree_files(source, excluded=excluded, excluded_paths=excluded_paths)
    selected = [p for p in files if suffixes is None or p.suffix in suffixes or p.name == "LICENSE"]
    stamps = {p: (p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in selected}
    destination.mkdir(parents=True, exist_ok=True)
    total, hashes = 0, {}
    for path in selected:
        content = stable_bytes(path, min(file_limit, total_limit - total))
        total += len(content)
        rel = path.relative_to(source)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        target.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)
        hashes[rel.as_posix()] = digest(content)
    # Catch concurrent edits across the whole capture, including earlier files.
    if any((p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) != stamp
           for p, stamp in stamps.items()):
        raise EvaluationError("submission_changed_during_capture")
    after = [p for p in tree_files(source, excluded=excluded, excluded_paths=excluded_paths)
             if suffixes is None or p.suffix in suffixes or p.name == "LICENSE"]
    if selected != after:
        raise EvaluationError("submission_changed_during_capture")
    return hashes


def manifest_digest(files: dict[str, str]) -> str:
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
