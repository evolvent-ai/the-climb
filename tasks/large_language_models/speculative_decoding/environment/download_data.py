"""Materialize a task's revision-pinned HF data into its original source paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def checked_file(path: Path, record: dict) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != record["bytes"] or actual != record["sha256"]:
        raise ValueError("data length or SHA-256 mismatch: " + str(path))


def materialize(manifest: dict, output: Path, token: str, cache: Path) -> None:
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    for source in manifest["sources"]:
        revision = source["revision"]
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("HF data requires a full immutable commit revision")
        snapshot = Path(snapshot_download(
            repo_id=source["repo_id"], repo_type=source.get("repo_type", "dataset"), revision=revision,
            endpoint="https://huggingface.co", token=token,
            allow_patterns=[record["path"] for record in source["files"]],
            cache_dir=cache / "hub",
        ))
        for record in source["files"]:
            checked_file(snapshot / record["path"], record)
        for record in source["files"]:
            for name in record["destinations"]:
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("data destination must be source-relative")
                destination = output / relative
                if destination.exists():
                    checked_file(destination, record)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snapshot / record["path"], destination)
                checked_file(destination, record)
        print(f"Verified {len(source['files'])} files from {source['repo_id']}@{revision}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("hf-data.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    if not token:
        raise ValueError("HF token file is empty")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported HF data manifest schema")
    with tempfile.TemporaryDirectory(prefix="task-hf-", dir=args.cache_dir) as cache:
        materialize(manifest, args.output, token, Path(cache))


if __name__ == "__main__":
    main()
