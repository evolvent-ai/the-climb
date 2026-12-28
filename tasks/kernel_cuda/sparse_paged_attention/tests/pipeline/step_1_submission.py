"""Restore the fixed public files, then pack the candidate with the fixed packer."""
from __future__ import annotations

import importlib.util
import json
import os
import secrets
import stat
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1]
HANDOUT = TESTS_DIR / "_handout"


def _open_directory(name: str | Path, parent_fd: int | None = None) -> int:
    before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError("fixed-file parents must be real directories")
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        opened = os.fstat(fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if any(not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino)
               != (before.st_dev, before.st_ino) for info in (opened, after)):
            raise ValueError("fixed-file parent changed while opening")
        return fd
    except BaseException:
        os.close(fd)
        raise


def restore_fixed_files(app_dir: Path) -> None:
    """Restore fixed files without following candidate-controlled parent links."""
    absolute = Path(os.path.abspath(app_dir))
    root_fd = _open_directory(absolute.anchor)
    try:
        for part in absolute.parts[1:]:
            child = _open_directory(part, root_fd)
            os.close(root_fd)
            root_fd = child
        for relative in json.loads((HANDOUT / "fixed_files.json").read_text(encoding="utf-8")):
            rel = Path(relative)
            if rel.is_absolute() or ".." in rel.parts or not rel.name:
                raise ValueError(f"unsafe fixed path: {relative}")
            parent_fd = os.dup(root_fd)
            temporary = ".task-fixed-" + secrets.token_hex(16)
            try:
                for part in rel.parts[:-1]:
                    try:
                        os.mkdir(part, mode=0o755, dir_fd=parent_fd)
                    except FileExistsError:
                        pass
                    child = _open_directory(part, parent_fd)
                    os.close(parent_fd)
                    parent_fd = child
                source = HANDOUT / rel
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=parent_fd)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(source.read_bytes())
                    stream.flush()
                    os.fchmod(stream.fileno(), stat.S_IMODE(source.stat().st_mode))
                os.replace(temporary, rel.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            finally:
                try:
                    os.unlink(temporary, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                os.close(parent_fd)
    finally:
        os.close(root_fd)


def pack_candidate(app_dir: Path):
    """Pack /app/solution into a Solution with the handout copy of pack_solution.py."""
    spec = importlib.util.spec_from_file_location(
        "task_pack_solution", HANDOUT / "scripts" / "pack_solution.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack_solution(app_dir)


def prepare(app_dir: Path):
    restore_fixed_files(app_dir)
    return pack_candidate(app_dir)
