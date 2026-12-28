#!/usr/bin/env python3
"""Restore the fixed public helper, then declare the live artifact root.

The scientific submission remains the single live ``/app/submission.json``;
there is no source copying or historical-artifact recovery.  Before loop-test or
final scoring, the root-owned handout copy of ``interface.py`` is atomically
restored at the declared fixed path.  The restored copy is then executed by
the solve step (``interface.py --run``); the scorer itself still loads its
own handout copy directly to gate the captured artifact.
"""
from __future__ import annotations

import os
import secrets
import stat
from pathlib import Path

FIXED_FILE = "interface.py"
_TESTS_DIR = Path(__file__).resolve().parents[1]


def resolve_app_dir(app_dir: str | None = None) -> str:
    """Return the absolute live artifact root without following it here.

    Shared-mode default is the live /app. The one fallback covers a
    separate-mode harness that uploads collected artifacts under
    /logs/artifacts instead.
    """
    resolved = os.path.abspath(app_dir or os.environ.get("APP_DIR", "/app"))
    if (
        resolved == "/app"
        and not os.path.isfile("/app/submission.json")
        and os.path.isfile("/logs/artifacts/app/submission.json")
    ):
        return "/logs/artifacts/app"
    return resolved


def _open_directory(path: str) -> int:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(path, flags)
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"not a directory: {path}")
    return fd


def restore_fixed_files(
    app_dir: str | None = None,
    tests_dir: str | None = None,
) -> str:
    """Atomically restore the one ``[files].fixed`` entry without following it."""
    app = resolve_app_dir(app_dir)
    handout = Path(tests_dir).resolve() if tests_dir else _TESTS_DIR
    source = handout / "_handout" / FIXED_FILE
    raw = source.read_bytes()
    if not raw or not source.is_file():
        raise OSError(f"fixed handout file unavailable: {source}")

    dir_fd: int | None = None
    file_fd: int | None = None
    temp_name = f".{FIXED_FILE}.{secrets.token_hex(12)}.tmp"
    try:
        dir_fd = _open_directory(app)
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        file_fd = os.open(temp_name, flags, 0o644, dir_fd=dir_fd)
        view = memoryview(raw)
        while view:
            written = os.write(file_fd, view)
            if written <= 0:
                raise OSError("short write while restoring fixed interface")
            view = view[written:]
        os.fsync(file_fd)
        os.close(file_fd)
        file_fd = None
        os.replace(temp_name, FIXED_FILE, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
    except Exception:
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
    return app
