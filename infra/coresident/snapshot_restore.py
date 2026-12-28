#!/usr/bin/env python3
"""Verifier-side fallback to the newest submit-time source snapshot.

loop_test_server.py archives TASK_SNAPSHOT_PATHS on every `submit` — the agent's
own declaration "this version runs", frozen outside the jail. When the agent
is killed mid-edit (agent timeout), /app may no longer run at all, and the
shared-mode verifier would score the wreckage; a task's verify.py can instead
fall back to the newest declaration via restore_latest().

THE BOUNDARY — runnability, never score (canonical statement; everything else
points here). The caller's runnability gate must test only whether the
verification entry point can run at all (file present, compiles, manifest
intact), and restore_latest() may be called ONLY after that gate failed. A
tree that runs but scores poorly is the agent's submitted result and MUST NOT
be swapped out: falling back on score would silently grade an older, better
submission.

This file rides the _task/coresident staging into /opt/task_infra; verify.py
importlib-loads it from there and simply never falls back when it is absent.
"""
from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
from pathlib import PurePosixPath
from typing import Callable

DEFAULT_SNAPSHOT_DIR = "/var/lib/task/snapshots"
LATEST_NAME = "latest.tar"


def latest_snapshot(snapshot_dir: str | None = None) -> str | None:
    """Path of the newest snapshot archive, or None when nothing was frozen."""
    base = snapshot_dir or os.environ.get("TASK_SNAPSHOT_DIR") or DEFAULT_SNAPSHOT_DIR
    path = os.path.join(base, LATEST_NAME)
    return path if os.path.isfile(path) else None  # isfile follows the symlink


def _extract(tar_path: str, dest: str) -> None:
    # The daemon archives regular files, dirs and in-app symlinks; here only
    # regular files/dirs under relative paths are restored — symlink members
    # are dropped (fail-closed: worst case the tree misses a link and the
    # runnability gate rejects it), so a corrupted archive cannot write
    # outside dest or plant symlinks. filter="data" is belt-and-braces on top
    # (and the explicit choice shields us from the 3.14 default flip).
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            parts = PurePosixPath(member.name).parts
            if member.name.startswith("/") or ".." in parts:
                continue
            if not (member.isreg() or member.isdir()):
                continue
            tar.extract(member, dest, filter="data")


def _make_candidate_readable(dest: str) -> None:
    """Make only the restored artifact read-only and traversable by uid 65534."""
    for root, dirs, files in os.walk(dest):
        os.chmod(root, 0o555)
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o555)
        for name in files:
            os.chmod(os.path.join(root, name), 0o444)


def restore_latest(
    is_runnable: Callable[[str], bool],
    snapshot_dir: str | None = None,
) -> str | None:
    """Extract the newest snapshot into a fresh temp dir; return it iff
    is_runnable() accepts it, else None (caller keeps /app and fails closed
    exactly as without snapshots).

    Call ONLY after the submitted tree failed the caller's runnability gate —
    see the module docstring for the boundary. A returned temp dir is not
    cleaned up: the verifier is one-shot and dies with its container.
    """
    tar_path = latest_snapshot(snapshot_dir)
    if tar_path is None:
        return None
    dest = tempfile.mkdtemp(prefix="task_snapshot_app_")
    try:
        _extract(tar_path, dest)
        if is_runnable(dest):
            _make_candidate_readable(dest)
            return dest
    except (OSError, tarfile.TarError):
        pass
    shutil.rmtree(dest, ignore_errors=True)
    return None
