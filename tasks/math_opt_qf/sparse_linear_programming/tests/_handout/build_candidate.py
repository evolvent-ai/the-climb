#!/usr/bin/env python3
"""Compose a clean pinned cuPDLPx tree with the solver-core submission."""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path


EXACT_EDITABLE = {
    "src/solver.cu",
    "src/utils.cu",
    "src/preconditioner.cu",
    "src/spmv_backend.cu",
    "src/feasibility_polish.cu",
    "internal/solver.h",
    "internal/utils.h",
    "internal/preconditioner.h",
    "internal/feasibility_polish.h",
    "internal/internal_types.h",
}
PATTERN_EDITABLE = ("src/agent_*.c", "src/agent_*.cu", "internal/agent_*.h")
MAX_SOURCE_BYTES = 4 * 1024 * 1024


def make_scratch_tree_writable(root: Path) -> None:
    """Restore owner write/search bits on a private copy of immutable inputs."""
    for current, directories, filenames in os.walk(root):
        current_path = Path(current)
        current_path.chmod(current_path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        for name in directories:
            path = current_path / name
            path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        for name in filenames:
            path = current_path / name
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def allowed(relative: str) -> bool:
    return relative in EXACT_EDITABLE or any(
        fnmatch.fnmatchcase(relative, pattern) for pattern in PATTERN_EDITABLE
    )


def submitted_files(source: Path) -> list[Path]:
    files: list[Path] = []
    total = 0
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"submission may not contain symlinks: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(source).as_posix()
        if not allowed(relative):
            raise ValueError(f"submission file is outside the solver-core allowlist: {relative}")
        total += path.stat().st_size
        files.append(path)
    if total > MAX_SOURCE_BYTES:
        raise ValueError("solver-core submission exceeds the 4 MiB source limit")
    missing = sorted(EXACT_EDITABLE - {path.relative_to(source).as_posix() for path in files})
    if missing:
        raise ValueError(f"submission is missing required source files: {missing}")
    return files


def publish_binary(source: Path, destination: Path) -> None:
    """Copy a built executable to a sibling temp file and atomically replace destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".cupdlpx.", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            with source.open("rb") as src:
                shutil.copyfileobj(src, handle)
        tmp_path.chmod(0o755)
        os.replace(tmp_path, destination)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("/app/source"))
    parser.add_argument(
        "--base", type=Path, default=Path("/opt/task-build-inputs/cupdlpx-base")
    )
    parser.add_argument("--work", type=Path, default=Path("/app/.candidate-build"))
    parser.add_argument("--output", type=Path, default=Path("/app/bin/cupdlpx_candidate"))
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("/opt/task-build-inputs/task_candidate_adapter.c"),
    )
    parser.add_argument(
        "--pslp-source",
        type=Path,
        default=Path("/opt/task-build-inputs/cupdlpx-base/pslp"),
    )
    parser.add_argument(
        "--zlib-root", type=Path, default=Path("/opt/task-build-inputs/task-zlib")
    )
    args = parser.parse_args()
    files = submitted_files(args.source.resolve())
    work = args.work.resolve()
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(args.base.resolve(), work, symlinks=False)
    # The immutable image deliberately makes /opt/task-build-inputs read-only.
    # copytree preserves those modes, so restore owner write/search bits only
    # on this candidate-owned scratch copy before overlaying submitted files.
    make_scratch_tree_writable(work)
    for path in files:
        destination = work / path.relative_to(args.source.resolve())
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    shutil.copyfile(args.adapter.resolve(), work / "src" / "cli.c")
    build = work / "build"
    subprocess.run(
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            str(work),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=90",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCUPDLPX_BUILD_STATIC_LIB=ON",
            "-DCUPDLPX_BUILD_SHARED_LIB=OFF",
            "-DCUPDLPX_BUILD_CLI=ON",
            "-DCUPDLPX_BUILD_PYTHON=OFF",
            "-DCUPDLPX_BUILD_TESTS=OFF",
            f"-DFETCHCONTENT_SOURCE_DIR_PSLP={args.pslp_source.resolve()}",
            f"-DZLIB_ROOT={args.zlib_root.resolve()}",
        ],
        check=True,
    )
    subprocess.run(["ninja", "-j", "8", "-C", str(build), "cupdlpx_cli"], check=True)
    publish_binary(build / "cupdlpx", args.output)


if __name__ == "__main__":
    main()
