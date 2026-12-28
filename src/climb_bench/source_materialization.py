"""Recognize explicit build-time source locks for optional Git checkouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def _relative(value: object) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("source lock paths must be normalized and relative")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError("source lock paths must be normalized and relative")
    return Path(value)


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _locked_file(path: Path, digest: object, root: Path) -> bool:
    return (
        _digest(digest) and path.is_file() and not path.is_symlink()
        and not any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(root))
        and path.stat().st_size <= 8_000_000
        and hashlib.sha256(path.read_bytes()).hexdigest() == digest
    )


def has_locked_materialization(
    task_dir: Path, submodule: Path, repository: str, manifest_path: str,
) -> bool:
    """Allow an empty checkout only with its complete pinned reconstruction.

    The Docker materializer verifies fetched input and patched output bytes.
    This static check recognizes that explicit contract; it never fetches,
    imports, or executes task sources and does not exempt other Git checkouts.
    """
    try:
        relative = _relative(manifest_path)
        if relative != Path("environment/build/upstreams.json"):
            return False
        manifest = task_dir / relative
        runner = manifest.with_name("materialize_upstream.py")
        if (
            not runner.is_file() or runner.is_symlink() or not manifest.is_file()
            or manifest.is_symlink() or manifest.stat().st_size > 2_000_000
            or any(parent.is_symlink() for parent in manifest.parents if parent.is_relative_to(task_dir))
        ):
            return False
        value = json.loads(manifest.read_text(encoding="utf-8"))
        entries = value["upstreams"]
        if not isinstance(entries, list):
            return False
        matches = [item for item in entries if isinstance(item, dict)
                   and task_dir / "environment" / _relative(item.get("submodule")) == submodule]
        if len(matches) != 1:
            return False
        item = matches[0]
        if (
            item.get("repository") != repository or _relative(item.get("name")).parts != (submodule.name,)
            or not isinstance(item.get("commit"), str)
            or re.fullmatch(r"[0-9a-f]{40}", item["commit"]) is None
        ):
            return False
        files = item.get("files")
        if not isinstance(files, dict) or not files:
            return False
        for installed, entry in files.items():
            _relative(installed)
            if not isinstance(entry, dict):
                return False
            _relative(entry.get("source"))
            if not _digest(entry.get("upstream_sha256")) or not _digest(entry.get("installed_sha256")):
                return False
        patch = manifest.parent / _relative(item.get("patch"))
        if not _locked_file(patch, item.get("patch_sha256"), manifest.parent):
            return False
        metadata = item.get("metadata")
        if not isinstance(metadata, dict) or not metadata:
            return False
        for installed, digest in metadata.items():
            path = manifest.parent / item["name"] / _relative(installed)
            if not _locked_file(path, digest, manifest.parent):
                return False
        return True
    except (KeyError, TypeError, ValueError, OSError):
        return False
