#!/usr/bin/env python3
"""Validate, hash, and install one live reference source bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


SCHEMA_VERSION = 1
MANIFEST_NAME = "bundle.json"
MAX_FILES = 128
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
_RUNGS = {"L1", "L2", "L3"}


@dataclass(frozen=True)
class BundleFile:
    scope: str
    relative: Path
    source: Path


def _safe_relative(value: object) -> Path:
    if not isinstance(value, str):
        raise ValueError("bundle paths must be strings")
    pure = PurePosixPath(value)
    if (
        not value
        or value.endswith("/")
        or pure.is_absolute()
        or ".." in pure.parts
        or any(part in ("", ".") for part in pure.parts)
    ):
        raise ValueError("bundle contains an unsafe path")
    return Path(*pure.parts)


def _regular_source(base: Path, relative: Path) -> Path:
    current = base
    for part in relative.parts[:-1]:
        current = current / part
        info = current.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"bundle parent is not a directory: {relative}")
    source = base / relative
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"bundle member is not a regular file: {relative}")
    if info.st_size > MAX_FILE_BYTES:
        raise ValueError(f"bundle member exceeds size cap: {relative}")
    return source


def load_bundle(solution_root: Path, rung: str) -> tuple[bytes, list[BundleFile]]:
    root = solution_root.resolve()
    if rung not in _RUNGS:
        raise ValueError(f"unknown reference rung: {rung}")
    rung_root = root / rung
    if not stat.S_ISDIR(rung_root.lstat().st_mode):
        raise ValueError("reference rung root must be a real directory")
    manifest_path = rung_root / MANIFEST_NAME
    info = manifest_path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024:
        raise ValueError("reference bundle manifest is not one bounded regular file")
    raw = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("reference bundle manifest is malformed") from exc
    if not isinstance(manifest, dict) or set(manifest) != {
        "files",
        "schema_version",
        "shared_files",
    }:
        raise ValueError("reference bundle manifest has an unknown schema")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("reference bundle manifest version mismatch")

    entries: list[BundleFile] = []
    targets: set[Path] = set()
    total_bytes = 0
    for scope, base, key in (
        ("rung", rung_root, "files"),
        ("shared", root, "shared_files"),
    ):
        values = manifest[key]
        if (
            not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or values != sorted(values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"{key} must be a sorted list of unique paths")
        for value in values:
            relative = _safe_relative(value)
            if relative == Path(MANIFEST_NAME) or relative in targets:
                raise ValueError("reference bundle contains a duplicate target")
            source = _regular_source(base, relative)
            total_bytes += source.stat().st_size
            entries.append(BundleFile(scope, relative, source))
            targets.add(relative)

    if not manifest["files"] or not entries or len(entries) > MAX_FILES:
        raise ValueError("reference bundle has an invalid file count")
    if total_bytes > MAX_TOTAL_BYTES:
        raise ValueError("reference bundle exceeds total size cap")
    entries.sort(key=lambda entry: (entry.relative.as_posix(), entry.scope))
    return raw, entries


def bundle_sha256(solution_root: Path, rung: str) -> str:
    raw, entries = load_bundle(solution_root, rung)
    domain_path = Path(__file__).with_name("reference_domain.json")
    if not domain_path.exists() and Path(__file__).parent.name == "solution":
        domain_path = Path(__file__).parent.parent / "tests/_solution/reference_domain.json"
    if not domain_path.exists():
        domain_path = Path("/opt/task_grader/_solution/reference_domain.json")
    domain_raw = domain_path.read_bytes()
    if hashlib.sha256(domain_raw).hexdigest() != "b096632d945bd3269b0040847756745a993d3646bd0c5ede062c676336279042":
        raise ValueError("reference hash domain differs from its original preimage")
    digest = hashlib.sha256(json.loads(domain_raw)["domain"].encode("ascii"))
    records = [("manifest:bundle.json", raw)] + [
        (f"{entry.scope}:{entry.relative.as_posix()}", entry.source.read_bytes())
        for entry in entries
    ]
    for label, payload in records:
        encoded = label.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def validate_provenance(
    solution_root: Path, rung: str, calibration_sha256: str
) -> None:
    """Bind a recorded source to exact installed bytes; keep raw hashes distinct."""
    installed = bundle_sha256(solution_root, rung)
    if calibration_sha256 == installed:
        return
    path = _regular_source(solution_root.resolve(), Path("reference_installation.json"))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "a655bf9b62c8dfd25d9ad4c46174a38f4bf1151da0007fe2891bf18a54868911":
        raise ValueError("reference installation binding differs from its reviewed bytes")
    binding = json.loads(raw)
    if (
        rung != binding["rung"]
        or calibration_sha256 != binding["calibration_bundle_sha256"]
        or installed != binding["installed_bundle_sha256"]
    ):
        raise ValueError("reference bundle does not match its recorded source or installation")


def materialize_bundle(solution_root: Path, rung: str, destination: Path) -> str:
    _, entries = load_bundle(solution_root, rung)
    target_root = destination.absolute()
    if not stat.S_ISDIR(target_root.lstat().st_mode):
        raise ValueError("bundle destination must be a real directory")
    for entry in entries:
        target = target_root / entry.relative
        parent = target_root
        for part in entry.relative.parts[:-1]:
            parent = parent / part
            try:
                info = parent.lstat()
            except FileNotFoundError:
                parent.mkdir(mode=0o755)
            else:
                if not stat.S_ISDIR(info.st_mode):
                    raise ValueError("bundle destination parent is not a directory")
            # mkdir's mode is filtered by the caller's private umask.
            parent.chmod(0o755)
        try:
            info = target.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("bundle destination member is not a regular file")
            target.unlink()
        descriptor = os.open(
            target,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as handle:
                handle.write(entry.source.read_bytes())
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(descriptor)
        target.chmod(0o644)
    return bundle_sha256(solution_root, rung)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("hash", "install"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rung", choices=sorted(_RUNGS), required=True)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.command == "install":
        if args.destination is None:
            parser.error("install requires --destination")
        digest = materialize_bundle(args.root, args.rung, args.destination)
    else:
        if args.destination is not None:
            parser.error("hash does not accept --destination")
        digest = bundle_sha256(args.root, args.rung)
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
