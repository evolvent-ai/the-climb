#!/usr/bin/env python3
"""Fetch two pinned Protein archives; verify every byte, gzip payload and mode."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CHUNK = 1024 * 1024
REPOSITORIES = {"participant": "Jakumetsu/the-climb-bench-data", "grader": "Jakumetsu/the-climb-bench-eval"}
ROOTS = {"participant": ["cath/data/cath"], "grader": ["cath/hidden", "datesplit/hidden", "data_build_manifest.json",
         "accepted_evidence/ladder/datesplit_frozen.json", "accepted_evidence/contracts/inverse_folding.json"]}


def relative(value):
    path = PurePosixPath(value)
    if (not value or str(path) != value or path.is_absolute() or ".." in path.parts
            or "\\" in value or any(ord(c) < 32 for c in value)):
        raise ValueError("normalized relative path required")
    return path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(path, record):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError("file size or SHA256 mismatch: " + str(path))


def entries(manifest):
    group = manifest["group"]
    if manifest["schema_version"] != 1 or group not in ROOTS:
        raise ValueError("unsupported Protein content manifest")
    rows = {}
    for row in manifest["entries"]:
        name = str(relative(row["path"]))
        is_root = any(name == r or name.startswith(r + "/") for r in ROOTS[group])
        is_parent = row["kind"] == "directory" and any(r.startswith(name + "/") for r in ROOTS[group])
        if not (is_root or is_parent) or name in rows or row["kind"] not in ("directory", "file"):
            raise ValueError("content manifest crosses its visibility boundary or repeats a path")
        if type(row["mode"]) is not int or not 0 <= row["mode"] <= 0o777:
            raise ValueError("ordinary Unix modes required")
        if row["kind"] == "file":
            if type(row["bytes"]) is not int or row["bytes"] < 0 or not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
                raise ValueError("file byte pin required")
            if name.endswith(".cif.gz") and (type(row.get("decompressed_bytes")) is not int or
                    not re.fullmatch("[0-9a-f]{64}", row.get("decompressed_sha256", ""))):
                raise ValueError("decompressed CIF pin required")
        rows[name] = row
    if any(root not in rows for root in ROOTS[group]):
        raise ValueError("content manifest omits a required root")
    return rows


def no_symlinks(path, output):
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p.is_relative_to(output)):
        raise ValueError("materialization cannot traverse symlinks")


def verify_tree(manifest, output):
    rows = entries(manifest)
    for name, row in rows.items():
        path = output / name
        no_symlinks(path, output)
        if not path.exists() or path.stat().st_mode & 0o7777 != row["mode"]:
            raise ValueError("missing path or mode mismatch: " + name)
        if row["kind"] == "directory":
            if not path.is_dir():
                raise ValueError("directory expected")
        else:
            checked_file(path, row)
            if name.endswith(".cif.gz"):
                digest, size = hashlib.sha256(), 0
                with gzip.open(path, "rb") as stream:
                    while block := stream.read(CHUNK):
                        digest.update(block)
                        size += len(block)
                if size != row["decompressed_bytes"] or digest.hexdigest() != row["decompressed_sha256"]:
                    raise ValueError("decompressed CIF changed: " + name)
    for root in ROOTS[manifest["group"]]:
        path = output / root
        if path.is_dir():
            actual = {p.relative_to(output).as_posix() for p in path.rglob("*")}
            expected = {n for n in rows if n.startswith(root + "/")}
            if actual != expected:
                raise ValueError("missing or extra tree nodes: " + root)


def extract_checked(archive_path, manifest, output):
    rows, seen = entries(manifest), set()
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError("output root must not be a symlink")
    with tarfile.open(archive_path, mode="r|") as archive:
        for member in archive:
            name = str(relative(member.name.rstrip("/")))
            if name not in rows or name in seen:
                raise ValueError("archive member absent from manifest or duplicated")
            seen.add(name)
            row, path = rows[name], output / name
            no_symlinks(path, output)
            if member.mode != row["mode"] or member.uid != 0 or member.gid != 0 or member.mtime != 0:
                raise ValueError("archive mode or normalized outer metadata changed")
            if row["kind"] == "directory":
                if not member.isdir():
                    raise ValueError("archive directory expected")
                path.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile() or member.size != row["bytes"] or path.exists():
                raise ValueError("archive regular file expected at a fresh destination")
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, path.open("xb") as target:
                while block := source.read(CHUNK):
                    target.write(block)
            os.chmod(path, row["mode"])
            checked_file(path, row)
    if seen != set(rows):
        raise ValueError("archive omitted listed nodes")
    for name in sorted(rows, key=lambda n: len(PurePosixPath(n).parts), reverse=True):
        if rows[name]["kind"] == "directory":
            os.chmod(output / name, rows[name]["mode"])
    verify_tree(manifest, output)


class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("HF redirect requires HTTPS")
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and urlsplit(newurl).netloc != "huggingface.co":
            result.remove_header("Authorization")
        return result


def fetch(repo, revision, record, target, token):
    relative(record["path"])
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch("[0-9a-f]{64}", record["sha256"]):
        raise ValueError("full immutable HF revision and object SHA256 required")
    if type(record["bytes"]) is not int or record["bytes"] <= 0:
        raise ValueError("exact positive object byte size required")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/" + quote(record["path"], safe="/")
    request = Request(url, headers={"Authorization": "Bearer " + token, "User-Agent": "climb-protein-data/1"})
    try:
        with build_opener(SafeRedirect()).open(request, timeout=90) as response, target.open("xb") as output:
            total = 0
            while block := response.read(CHUNK):
                total += len(block)
                if total > record["bytes"]:
                    raise ValueError("HF response exceeds byte pin")
                output.write(block)
    except HTTPError as error:
        raise RuntimeError(f"HF object download HTTP {error.code}") from None
    checked_file(target, record)


def materialize(manifest, output, token, cache):
    if manifest.get("schema_version") != 1 or {s["group"] for s in manifest["sources"]} != set(REPOSITORIES) or len(manifest["sources"]) != 2:
        raise ValueError("exactly two Protein delivery sources required")
    for source in manifest["sources"]:
        group = source["group"]
        if source["repo_id"] != REPOSITORIES[group]:
            raise ValueError("Protein source repository differs from visibility contract")
        files = {row["role"]: row for row in source["files"]}
        if set(files) != {"content", "archive"} or len(source["files"]) != 2:
            raise ValueError("one content manifest and one archive required")
        with tempfile.TemporaryDirectory(dir=cache, prefix=group + "-") as temporary:
            temporary = Path(temporary)
            for role, row in files.items():
                fetch(source["repo_id"], source["revision"], row, temporary / role, token)
            content = json.loads((temporary / "content").read_bytes())
            if content["group"] != group or content["accepted_image"] != manifest["accepted_image"]:
                raise ValueError("content source identity differs from build pin")
            extract_checked(temporary / "archive", content, output)
            metadata = output / "content_manifests"
            metadata.mkdir(exist_ok=True)
            (metadata / (group + ".json")).write_bytes((temporary / "content").read_bytes())
        print("Verified Protein " + group + " delivery", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("hf-data.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    if not token:
        raise ValueError("HF token file is empty")
    materialize(json.loads(args.manifest.read_bytes()), args.output, token, args.cache_dir)


if __name__ == "__main__":
    main()
