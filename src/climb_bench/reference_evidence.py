"""Stage immutable private archive objects into a prepared task context."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


MANIFEST = Path("tests/ladder/evidence_manifest.json")
ARCHIVE_REPOSITORY = "Jakumetsu/the-climb-bench-eval"
MAX_FILE_BYTES = 8_000_000
MAX_TOTAL_BYTES = 64_000_000
MAX_FILES = 128
MAX_MAINTENANCE_FILES = 512
DOWNLOAD_BUDGET_SEC = 300.0


@dataclass(frozen=True)
class EvidenceFile:
    sha256: str
    byte_count: int
    destination: Path


@dataclass(frozen=True)
class EvidenceManifest:
    revision: str
    files: tuple[EvidenceFile, ...]


def _relative_path(value: object, field: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"evidence {field} must be a normalized relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError(f"evidence {field} must be a normalized relative path")
    return Path(value)


def _no_symlinks(path: Path, root: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"evidence root contains a symlink: {root}")
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"evidence path contains a symlink: {current}")


def _read_bounded(path: Path, root: Path, limit: int) -> bytes:
    _no_symlinks(path, root)
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"evidence must be a bounded regular file: {path}")
    raw = path.read_bytes()
    if len(raw) > limit:
        raise ValueError(f"evidence file exceeds its size limit: {path}")
    return raw


def read_reference_evidence_manifest(
    task_dir: Path, repo_root: Path, grader_dir: Path, *, manifest_path: Path | None = None,
) -> EvidenceManifest | None:
    """Validate object pins and absent destinations without accessing the network."""
    task_dir, repo_root = task_dir.resolve(), repo_root.resolve()
    manifest = manifest_path.absolute() if manifest_path is not None else task_dir / MANIFEST
    if not manifest.exists() and not manifest.is_symlink():
        if manifest_path is not None:
            raise ValueError("explicit evidence manifest does not exist")
        return None
    _relative_path(manifest.relative_to(repo_root).as_posix(), "manifest_path")
    if manifest_path is None and len(task_dir.relative_to(repo_root / "tasks").parts) != 2:
        raise ValueError("evidence manifest requires tasks/<subset>/<task>")
    value = json.loads(_read_bounded(manifest, repo_root, 1_000_000))
    file_limit = MAX_MAINTENANCE_FILES if manifest_path is not None else MAX_FILES
    if (
        not isinstance(value, dict)
        or set(value) != {"schema_version", "repository", "revision", "files"}
        or type(value["schema_version"]) is not int or value["schema_version"] != 2
        or value["repository"] != ARCHIVE_REPOSITORY
        or not isinstance(value["revision"], str)
        or re.fullmatch(r"[0-9a-f]{40}", value["revision"]) is None
        or not isinstance(value["files"], list) or not 1 <= len(value["files"]) <= file_limit
    ):
        raise ValueError("evidence manifest requires schema_version=2, the private archive, a full revision, and bounded files")
    entries: list[EvidenceFile] = []
    destinations: list[Path] = []
    total = 0
    for item in value["files"]:
        if not isinstance(item, dict) or set(item) != {"path", "bytes", "sha256", "install_path"}:
            raise ValueError("evidence entry requires path, bytes, sha256, install_path")
        digest = item["sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("evidence sha256 must be a lowercase SHA256 digest")
        if item["path"] != f"archives/objects/{digest}":
            raise ValueError("evidence path must be its content-addressed archive object")
        size = item["bytes"]
        if type(size) is not int or not 0 <= size <= MAX_FILE_BYTES:
            raise ValueError("evidence bytes must be a bounded nonnegative integer")
        total += size
        if total > MAX_TOTAL_BYTES:
            raise ValueError("evidence manifest exceeds the total byte limit")
        install = _relative_path(item["install_path"], "install_path")
        destination = grader_dir / install
        _no_symlinks(destination, grader_dir)
        if destination.exists() or any(
            install == previous or install in previous.parents or previous in install.parents
            for previous in destinations
        ):
            raise ValueError(f"evidence install_path collides with grader files: {install}")
        if any(parent.is_file() for parent in destination.parents if parent.is_relative_to(grader_dir)):
            raise ValueError(f"evidence install_path has a file parent: {install}")
        destinations.append(install)
        entries.append(EvidenceFile(digest, size, destination))
    return EvidenceManifest(value["revision"], tuple(entries))


def _token_file(path: Path) -> str:
    if not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("private archive credential must be a bounded regular file")
    return path.read_text(encoding="utf-8").strip()


def _archive_token(explicit: str | None) -> str:
    token = os.environ.get("HF_TOKEN") if explicit is None else explicit
    if explicit is None and not token:
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        hub_home = Path(os.environ.get("HF_HOME", cache_home / "huggingface"))
        token_path = Path(os.environ.get("HF_TOKEN_PATH", hub_home / "token"))
        if token_path.is_file():
            token = _token_file(token_path)
    if not token or len(token) > 4096 or any(not "!" <= char <= "~" for char in token):
        raise ValueError("private archive requires a valid HF_TOKEN or Hugging Face credential file")
    return token


def token_from_build_secrets(secrets: list[str]) -> str | None:
    """Read only an explicitly selected hf_token credential for host-side staging."""
    selected: list[dict[str, str]] = []
    for secret in secrets:
        fields = dict(part.split("=", 1) for part in secret.split(",") if "=" in part)
        if fields.get("id") == "hf_token":
            selected.append(fields)
    if not selected:
        return None
    if len(selected) != 1:
        raise ValueError("private archive requires a single hf_token secret source")
    fields = selected[0]
    if set(fields) == {"id", "src"}:
        return _token_file(Path(fields["src"]))
    if set(fields) == {"id", "env"} and fields["env"] in os.environ:
        return os.environ[fields["env"]]
    raise ValueError("private archive hf_token secret requires src=<file> or env=<variable>")


class _ArchiveRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("private archive redirects must use HTTPS")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            redirected.remove_header("Authorization")
        return redirected


def _download_object(revision: str, entry: EvidenceFile, token: str, deadline: float) -> bytes:
    if time.monotonic() >= deadline:
        raise ValueError("private archive download exceeded its time budget")
    url = f"https://huggingface.co/datasets/{ARCHIVE_REPOSITORY}/resolve/{revision}/archives/objects/{entry.sha256}"
    request = Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with build_opener(_ArchiveRedirect()).open(request, timeout=30) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) != entry.byte_count:
                raise ValueError("private archive object differs from its pinned byte count")
            raw = bytearray()
            while len(raw) <= entry.byte_count:
                if time.monotonic() >= deadline:
                    raise ValueError("private archive download exceeded its time budget")
                chunk = response.read(min(65_536, entry.byte_count + 1 - len(raw)))
                if not chunk:
                    break
                raw.extend(chunk)
    except HTTPError as exc:
        raise ValueError(f"private archive download failed with HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError):
        raise ValueError("private archive download failed") from None
    data = bytes(raw)
    if len(data) != entry.byte_count:
        raise ValueError("private archive object differs from its pinned byte count")
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise ValueError("private archive object SHA256 mismatch")
    return data


def load_reference_evidence(
    task_dir: Path, repo_root: Path, grader_dir: Path, *, token: str | None = None,
    manifest_path: Path | None = None,
) -> list[tuple[Path, bytes]]:
    """Fetch selected exact objects; prepared contexts need no archive credentials.

    Every destination, size, and hash is checked before returning bytes to the
    caller. Credentials are used only for the fixed official archive endpoint.
    """
    manifest = read_reference_evidence_manifest(
        task_dir, repo_root, grader_dir, manifest_path=manifest_path,
    )
    if manifest is None:
        return []
    credential = _archive_token(token)
    deadline = time.monotonic() + DOWNLOAD_BUDGET_SEC
    return [
        (entry.destination, _download_object(manifest.revision, entry, credential, deadline))
        for entry in manifest.files
    ]
