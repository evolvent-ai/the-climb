"""Restore the public interface into /app before grading.

The authoritative simulator is staged independently by step_2_runner from the
grader-owned handout. This step only restores the public executable contract.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

FIXED_FILE = "interface.py"


def default_handout_dir(tests_dir: str | None = None) -> str:
    env = os.environ.get("HANDOUT_DIR")
    if env:
        return env
    if tests_dir:
        handout = Path(tests_dir).resolve() / "_handout"
        if handout.is_dir():
            return str(handout)
        repo_env = Path(tests_dir).resolve().parent / "environment"
        if repo_env.is_dir():
            return str(repo_env)
    return "/handout"


def restore_fixed_files(app_dir: str | None = None, tests_dir: str | None = None) -> str:
    """Atomically restore interface.py without following its destination."""
    app = Path(app_dir or os.environ.get("APP_DIR", "/app")).resolve()
    handout = Path(default_handout_dir(tests_dir)).resolve()
    source = handout / FIXED_FILE
    try:
        if not source.is_file():
            raise OSError(f"fixed interface unavailable: {source}")
        raw = source.read_bytes()
    except OSError as exc:
        raise OSError(f"fixed interface unavailable: {source}") from exc
    if not raw:
        raise OSError(f"fixed interface unavailable or empty: {source}")

    dir_flags = os.O_RDONLY
    dir_flags |= getattr(os, "O_CLOEXEC", 0)
    dir_flags |= getattr(os, "O_DIRECTORY", 0)
    dir_flags |= getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    file_flags |= getattr(os, "O_CLOEXEC", 0)
    file_flags |= getattr(os, "O_NOFOLLOW", 0)
    temp_name = f".{FIXED_FILE}.{secrets.token_hex(12)}.tmp"
    dir_fd: int | None = None
    file_fd: int | None = None
    try:
        dir_fd = os.open(app, dir_flags)
        file_fd = os.open(temp_name, file_flags, 0o644, dir_fd=dir_fd)
        remaining = memoryview(raw)
        while remaining:
            written = os.write(file_fd, remaining)
            if written <= 0:
                raise OSError("failed to write restored interface")
            remaining = remaining[written:]
        os.fchmod(file_fd, 0o644)
        os.fsync(file_fd)
        os.close(file_fd)
        file_fd = None
        os.replace(
            temp_name,
            FIXED_FILE,
            src_dir_fd=dir_fd,
            dst_dir_fd=dir_fd,
        )
        os.fsync(dir_fd)
    except BaseException:
        if dir_fd is not None:
            try:
                os.unlink(temp_name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if dir_fd is not None:
            os.close(dir_fd)
    return str(app)
