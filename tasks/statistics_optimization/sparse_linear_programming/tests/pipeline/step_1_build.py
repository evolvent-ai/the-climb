#!/usr/bin/env python3
"""Validate and compile one solver-core submission inside candidate_exec."""

from __future__ import annotations

import hashlib
import importlib.util
import errno
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


DEFAULT_CANDIDATE_EXEC = Path(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")
) / "candidate_exec.py"
DEFAULT_BUILD_INPUTS = Path("/opt/task-build-inputs")
DEFAULT_RUNTIME_VENV = Path("/opt/task-runtime/venv")


@dataclass(frozen=True)
class BuildResult:
    binary: Path
    source_tree_sha256: str
    binary_sha256: str
    source_archive_sha256: str | None = None


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise OSError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _tree_sha256(root: Path, relatives: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in sorted(relatives):
        payload = (root / relative).read_bytes()
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _open_source_entry(path: Path | str, *, directory: bool, dir_fd: int | None = None) -> int:
    """Check entry type and inode even on filesystems that ignore O_NOFOLLOW."""
    matches_type = stat.S_ISDIR if directory else stat.S_ISREG
    before = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    if not matches_type(before.st_mode):
        raise OSError(errno.ELOOP, "source entry has an invalid type", str(path))
    flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if directory else os.O_NONBLOCK)
    descriptor = os.open(path, flags, dir_fd=dir_fd)
    try:
        opened = os.fstat(descriptor)
        after = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        identity = (before.st_dev, before.st_ino)
        if (not matches_type(opened.st_mode) or not matches_type(after.st_mode)
                or (opened.st_dev, opened.st_ino) != identity
                or (after.st_dev, after.st_ino) != identity):
            raise OSError(errno.ESTALE, "source entry changed during capture", str(path))
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _snapshot_source(source: Path, destination: Path, builder: ModuleType) -> str:
    """Bind a directory inode and copy regular files without following links."""

    root_fd = _open_source_entry(source, directory=True)
    try:
        stable_root = Path(f"/proc/self/fd/{root_fd}")
        relatives = [path.relative_to(stable_root)
                     for path in builder.submitted_files(stable_root)]
        total = 0
        for relative in relatives:
            directory_fd = os.dup(root_fd)
            try:
                for component in relative.parts[:-1]:
                    nested_fd = _open_source_entry(component, directory=True, dir_fd=directory_fd)
                    os.close(directory_fd)
                    directory_fd = nested_fd
                descriptor = _open_source_entry(relative.name, directory=False, dir_fd=directory_fd)
                with os.fdopen(descriptor, "rb") as stream:
                    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                        raise ValueError("submitted source must contain regular files")
                    payload = stream.read(builder.MAX_SOURCE_BYTES - total + 1)
                total += len(payload)
                if total > builder.MAX_SOURCE_BYTES:
                    raise ValueError("solver-core submission exceeds its source limit")
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            finally:
                os.close(directory_fd)
        return _tree_sha256(destination, [path.as_posix() for path in relatives])
    finally:
        os.close(root_fd)


def build_submission(
    source_dir: Path,
    output_binary: Path,
    *,
    candidate_exec_path: Path = DEFAULT_CANDIDATE_EXEC,
    build_inputs_dir: Path = DEFAULT_BUILD_INPUTS,
    runtime_venv: Path = DEFAULT_RUNTIME_VENV,
    timeout_seconds: float = 300.0,
    source_archive_path: Path | None = None,
) -> BuildResult:
    """Build only allowlisted source in an offline, unprivileged namespace."""

    # Validate the submitted root before resolving it. Otherwise a symlink
    # such as /app/source -> a grader-owned reference tree would make the
    # privileged parent compile hidden reference bytes on the agent's behalf.
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise ValueError("submission source root must be a real directory")
    source_dir = source_dir.absolute()
    candidate_exec_path = candidate_exec_path.resolve(strict=True)
    build_inputs_dir = build_inputs_dir.resolve(strict=True)
    runtime_venv = runtime_venv.resolve(strict=True)
    builder_path = build_inputs_dir / "build_candidate.py"
    builder = _load(builder_path, "task_cupdlpx_fixed_builder")
    executor = _load(candidate_exec_path, "task_candidate_exec")

    with tempfile.TemporaryDirectory(prefix="task_cupdlpx_build_") as temporary:
        exchange = Path(temporary)
        staged_source = exchange / "source"
        source_tree_sha256 = _snapshot_source(source_dir, staged_source, builder)
        source_archive_sha256 = None
        if source_archive_path is not None:
            source_archive_path.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(source_archive_path, "x:gz") as archive:
                archive.add(staged_source, arcname="source")
            source_archive_sha256 = hashlib.sha256(source_archive_path.read_bytes()).hexdigest()
        staged_binary = exchange / "bin" / "cupdlpx_candidate"
        command = [
            "/usr/bin/python3",
            str(builder_path),
            "--source",
            str(staged_source),
            "--base",
            str(build_inputs_dir / "cupdlpx-base"),
            "--work",
            str(exchange / "work"),
            "--output",
            str(staged_binary),
            "--adapter",
            str(build_inputs_dir / "task_candidate_adapter.c"),
            "--pslp-source",
            str(build_inputs_dir / "cupdlpx-base" / "pslp"),
            "--zlib-root",
            str(build_inputs_dir / "task-zlib"),
        ]
        try:
            process = executor.run(
                command,
                artifact_dir=str(build_inputs_dir),
                output_dir=str(exchange),
                venv_dir=str(runtime_venv),
                env=dict(os.environ),
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("candidate build exceeded its wall-clock limit") from exc
        if process.returncode != 0:
            diagnostic = (process.stderr or process.stdout or b"").decode(
                "utf-8", "replace"
            )
            raise RuntimeError(
                f"candidate build failed with status {process.returncode}: "
                f"{diagnostic[-2000:]}"
            )
        metadata = staged_binary.lstat()
        if not stat.S_ISREG(metadata.st_mode) or staged_binary.is_symlink():
            raise RuntimeError("candidate build did not emit a regular binary")
        if metadata.st_size <= 0 or metadata.st_size > 256 * 1024 * 1024:
            raise RuntimeError("candidate binary size is outside the accepted range")
        binary_sha256 = hashlib.sha256(staged_binary.read_bytes()).hexdigest()
        output_binary = output_binary.resolve()
        output_binary.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged_binary, output_binary)
        output_binary.chmod(0o500)
    return BuildResult(
        binary=output_binary,
        source_tree_sha256=source_tree_sha256,
        binary_sha256=binary_sha256,
        source_archive_sha256=source_archive_sha256,
    )
