#!/usr/bin/env python3
"""Safely capture the single ConStellaration candidate artifact.

This capture module executes no candidate program; the preceding solve step
(step_2_solver) already ran the fixed interface.  loop-test and the final
verifier both call ``capture_submission`` to copy the bytes of
``/app/submission.json`` into a root-owned private scratch directory.  The source directory and file are
opened with anchored descriptors, the final component is never followed as a
symlink, and one fixed public byte cap is enforced before and during the read.
Pre/post ``fstat`` metadata plus a second anchored lookup reject a file that is
mutated or replaced while being captured.

This module deliberately does not parse JSON.  The grader-side scorer reads the
private captured file, loads the root-owned ``tests/_handout/interface.py``,
reapplies its all-or-nothing structural normalization, and only then starts the
pinned physics evaluator.  Candidate-reported metrics are never consulted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import secrets
import stat
import sys
import time
from functools import cache
from pathlib import Path

CANONICAL_ARTIFACT = "submission.json"
_READ_CHUNK_BYTES = 1024 * 1024
_TRUSTED_INTERFACE_PATH = (
    Path(__file__).resolve().parents[1] / "_handout" / "interface.py"
)


@cache
def _trusted_interface():
    """Load the public artifact limit from the root-owned handout copy."""
    spec = importlib.util.spec_from_file_location(
        "_task_constellaration_capture_contract", _TRUSTED_INTERFACE_PATH
    )
    if spec is None or spec.loader is None:
        raise OSError(f"trusted interface unavailable at {_TRUSTED_INTERFACE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def submission_byte_limit() -> int:
    """Return the fixed, grader-owned logical byte cap."""
    limit = int(_trusted_interface().MAX_SUBMISSION_BYTES)
    if limit < 1:
        raise OSError("trusted submission byte cap is invalid")
    return limit


def _open_directory(path: str) -> int:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(path, flags)
    opened = os.fstat(fd)
    if not stat.S_ISDIR(opened.st_mode):
        os.close(fd)
        raise OSError(f"not a directory: {path}")
    return fd


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    """Metadata that changes on replacement, resizing, writing, or unlinking."""
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read_stable_file(app_dir: str, name: str, limit: int | None = None) -> bytes:
    """Read one regular file through anchored fds, rejecting mutation."""
    dir_fd: int | None = None
    file_fd: int | None = None
    confirm_fd: int | None = None
    try:
        dir_fd = _open_directory(app_dir)
        flags = (os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
                 | getattr(os, "O_NOFOLLOW", 0))
        named = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if not stat.S_ISREG(named.st_mode):
            raise OSError(
                f"{name} must be a regular file (symlinks are rejected)"
            )
        file_fd = os.open(name, flags, dir_fd=dir_fd)
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise OSError(f"{name} must be a regular file")
        if (named.st_dev, named.st_ino) != (before.st_dev, before.st_ino):
            raise OSError(f"{name} changed before capture began")
        if limit is not None and before.st_size > limit:
            raise OSError(
                f"{name} exceeds the {limit}-byte public cap"
            )

        chunks: list[bytes] = []
        total = 0
        while True:
            remaining = _READ_CHUNK_BYTES if limit is None else limit + 1 - total
            chunk = os.read(file_fd, min(_READ_CHUNK_BYTES, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if limit is not None and total > limit:
                raise OSError(
                    f"{name} exceeds the {limit}-byte public cap"
                )

        after = os.fstat(file_fd)
        if _file_identity(after) != _file_identity(before) or total != before.st_size:
            raise OSError(f"{name} changed while being captured")

        # The opened fd is already stable, but confirm that the anchored name
        # still denotes that same regular file at the end of the capture.
        confirm_fd = os.open(name, flags, dir_fd=dir_fd)
        current = os.fstat(confirm_fd)
        if not stat.S_ISREG(current.st_mode) or _file_identity(current) != _file_identity(before):
            raise OSError(f"{name} was replaced while being captured")
        return b"".join(chunks)
    finally:
        for fd in (confirm_fd, file_fd, dir_fd):
            if fd is not None:
                os.close(fd)


def _read_stable_artifact(app_dir: str) -> bytes:
    return _read_stable_file(app_dir, CANONICAL_ARTIFACT, submission_byte_limit())


def _write_private_capture(output_dir: str, raw: bytes, mode: int = 0o600,
                           name: str = CANONICAL_ARTIFACT) -> str:
    """Atomically write captured bytes inside a caller-owned private directory."""
    dir_fd: int | None = None
    file_fd: int | None = None
    temp_name = f".{name}.{secrets.token_hex(12)}.tmp"
    try:
        dir_fd = _open_directory(output_dir)
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        file_fd = os.open(temp_name, flags, mode, dir_fd=dir_fd)
        os.fchmod(file_fd, mode)  # deterministic: os.open's mode is umask-masked
        view = memoryview(raw)
        while view:
            written = os.write(file_fd, view)
            if written <= 0:
                raise OSError("short write while saving captured submission")
            view = view[written:]
        os.fsync(file_fd)
        os.close(file_fd)
        file_fd = None
        os.rename(temp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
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
    return os.path.join(os.path.abspath(output_dir), name)


def install_submission(directory: str, raw: bytes) -> str:
    """Atomically install ``raw`` as ``directory/submission.json``.

    Public write primitive shared with step_2_solver: after a successful
    sandboxed re-run it installs the validated /output artifact back at the
    canonical /app path with the same all-or-nothing semantics the fixed
    interface's ``_atomic_write`` provided when the re-run was unjailed
    (dir-fd anchored O_EXCL temp + rename + directory fsync, O_NOFOLLOW,
    never reopening an existing file). Unlike the private grader capture
    (0600), the canonical artifact is a public /app file: subsequent
    sandboxed re-runs load it back as the unprivileged sandbox uid, so it
    must land world-readable or every re-run after the first fails EACCES.
    """
    return _write_private_capture(directory, raw, mode=0o644)


def preserve_entrypoints(app_dir: str, evidence_dir: str) -> dict:
    """Final-only source observations; arbitrary helpers remain in Harbor's /app archive."""
    files = {}
    for name in ("solve.py", "config.yaml", "interface.py"):
        try:
            raw = _read_stable_file(app_dir, name)
            _write_private_capture(evidence_dir, raw, mode=0o644, name=name)
            files[name] = {"status": "captured", "bytes": len(raw),
                           "sha256": hashlib.sha256(raw).hexdigest()}
        except OSError as exc:
            files[name] = {"status": "failed", "error": str(exc)}
    return files


def capture_submission(app_dir: str, output_dir: str, *,
                       evidence_dir: str | None = None) -> dict:
    """Capture ``app_dir/submission.json`` into private grader scratch.

    Returns a stable result dictionary and never raises for candidate-caused
    failures.  ``submission_path`` is non-empty only after a complete capture.
    """
    result = {"error": "", "elapsed_s": 0.0, "submission_path": ""}
    started = time.perf_counter()
    try:
        raw = _read_stable_artifact(os.path.abspath(app_dir))
        result["submission_path"] = _write_private_capture(output_dir, raw)
    except Exception as exc:  # fail closed at the task boundary
        result["error"] = f"artifact capture failed: {exc}"
    result["elapsed_s"] = time.perf_counter() - started
    if result["submission_path"] and evidence_dir is not None:
        # Save and hash the SAME captured bytes used by the scorer, never reopen
        # /app after checking it. Evidence I/O must not change scientific scoring.
        evidence = {"status": "captured", "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()}
        try:
            _write_private_capture(evidence_dir, raw, mode=0o644)
        except OSError as exc:
            evidence.update(status="failed", error=str(exc))
        result["evidence"] = evidence
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: step_2_runner.py <app_dir> <private_output_dir>")
    import json

    print(json.dumps(capture_submission(sys.argv[1], sys.argv[2]), indent=2))
