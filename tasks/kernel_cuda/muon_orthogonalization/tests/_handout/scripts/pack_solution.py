#!/usr/bin/env python3
"""Pack the editable source tree into a strictly validated FIB Solution."""
from __future__ import annotations

import argparse
import os
import re
import secrets
import stat
import tempfile
import tomllib
from pathlib import Path

from flashinfer_bench import BuildSpec
from flashinfer_bench.agents import pack_solution_from_files


ROOT = Path(__file__).resolve().parents[1]
DEFINITION = "muon_ns_orthogonalize_bf16"
LANGUAGES = {"python", "triton", "cuda", "cpp"}
SOURCE_EXTENSIONS = {".py", ".cu", ".cuh", ".cpp", ".c", ".h", ".hpp", ".cc", ".cxx"}
ENTRY_RE = re.compile(r"^[A-Za-z0-9_./-]+\.(?:py|cu|cc|cpp)::[A-Za-z_][A-Za-z0-9_]*$")


def _open_directory(name: str | Path, parent_fd: int | None = None) -> int:
    before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError("source and output parents must be real directories")
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        opened = os.fstat(fd)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if any(not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino)
               != (before.st_dev, before.st_ino) for info in (opened, after)):
            raise ValueError("directory changed while opening")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_root(root: Path) -> int:
    absolute = Path(os.path.abspath(root))
    fd = _open_directory(absolute.anchor)
    try:
        for part in absolute.parts[1:]:
            child = _open_directory(part, fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_below(root_fd: int, relative: Path) -> int:
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("path must stay below the application root")
    fd = os.dup(root_fd)
    try:
        for part in relative.parts:
            child = _open_directory(part, fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_file(parent_fd: int, name: str) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("solution inputs must be regular files with one link")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(4_000_001)
        after = os.fstat(fd)
        signature = lambda info: (info.st_dev, info.st_ino, info.st_size,
                                  info.st_mtime_ns, info.st_ctime_ns)
        if len(raw) > 4_000_000 or signature(before) != signature(after):
            raise ValueError("solution input exceeds the source limit or changed during capture")
        return raw
    finally:
        os.close(fd)


def _capture_sources(source_fd: int, destination: Path) -> None:
    total_bytes = 0
    files = 0
    directories = 0

    def capture(directory_fd: int, depth: int) -> None:
        nonlocal total_bytes, files, directories
        directories += 1
        if directories > 128 or depth > 12:
            raise ValueError("solution directory limit exceeded")
        for name in sorted(os.listdir(directory_fd)):
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = _open_directory(name, directory_fd)
                try:
                    capture(child, depth + 1)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode):
                # FIB packs only immediate files; nested entries are checked for
                # unsafe links but do not become candidate sources.
                if depth == 0 and Path(name).suffix in SOURCE_EXTENSIONS:
                    raw = _read_file(directory_fd, name)
                    files += 1
                    total_bytes += len(raw)
                    if files > 64 or total_bytes > 4_000_000:
                        raise ValueError("solution exceeds the 64-file / 4 MB source limit")
                    (destination / name).write_bytes(raw)
            else:
                raise ValueError("symlinks and special solution files are not allowed")

    capture(source_fd, 0)


def _publish(root_fd: int, relative: Path, text: str) -> None:
    parent_fd = _open_below(root_fd, relative.parent)
    temporary = ".task-solution-" + secrets.token_hex(16)
    try:
        try:
            previous = os.stat(relative.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(previous.st_mode) or previous.st_nlink != 1:
                raise ValueError("output must be a regular file with one link")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=parent_fd)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
        os.replace(temporary, relative.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        os.close(parent_fd)


def pack_solution(root: Path = ROOT, output: Path | None = None):
    root = Path(os.path.abspath(root))
    destination = output or root / "solution.json"
    if not destination.is_absolute():
        destination = root / destination
    relative_output = destination.relative_to(root)
    if ".." in relative_output.parts or not relative_output.name:
        raise ValueError("output must stay below the application root")
    root_fd = _open_root(root)
    try:
        return _pack_solution(root_fd, relative_output)
    finally:
        os.close(root_fd)


def _pack_solution(root_fd: int, output: Path):
    config = tomllib.loads(_read_file(root_fd, "config.toml").decode("utf-8"))
    solution_cfg = config["solution"]
    build = config["build"]
    if solution_cfg.get("definition") != DEFINITION:
        raise ValueError(f"definition must remain {DEFINITION}")
    language = str(build["language"])
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language: {language}")
    source_name = str(build.get("source_dir", language))
    source_rel = Path(source_name)
    if source_rel.is_absolute() or ".." in source_rel.parts:
        raise ValueError("source_dir must be a safe path below solution/")
    entry = str(build["entry_point"])
    if not ENTRY_RE.fullmatch(entry):
        raise ValueError("entry_point must be '<relative-source>::<symbol>'")
    binding = build.get("binding")
    if binding not in (None, "torch", "tvm-ffi"):
        raise ValueError("binding must be torch or tvm-ffi")
    spec = BuildSpec(
        language=language,
        target_hardware=["cuda"],
        entry_point=entry,
        dependencies=[],
        destination_passing_style=bool(build.get("destination_passing_style", True)),
        binding=binding,
    )
    source_fd = _open_below(root_fd, Path("solution") / source_rel)
    try:
        with tempfile.TemporaryDirectory(prefix="task-pack-") as temporary:
            _capture_sources(source_fd, Path(temporary))
            packed = pack_solution_from_files(
                path=temporary,
                spec=spec,
                # Fixed, never taken from the editable config.toml: the grader keys
                # every metric by solution name, so a candidate free to name itself
                # could collide with another artifact in the same run.
                name="muon-candidate",
                definition=DEFINITION,
                author="agent",
            )
    finally:
        os.close(source_fd)
    total_bytes = sum(len(item.content.encode("utf-8")) for item in packed.sources)
    if len(packed.sources) > 64 or total_bytes > 4_000_000:
        raise ValueError("solution exceeds the 64-file / 4 MB source limit")
    _publish(root_fd, output, packed.model_dump_json(indent=2) + "\n")
    return packed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    solution = pack_solution(args.root, args.output)
    print(f"packed {solution.name}: {len(solution.sources)} files, {solution.spec.language}")


if __name__ == "__main__":
    main()
