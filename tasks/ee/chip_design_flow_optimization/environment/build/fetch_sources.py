#!/usr/bin/env python3
"""Fetch immutable public source archives during the remote image build."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import urllib.request
import uuid


SOURCES = {
    "uv": ("astral-sh/uv", "765a967236ffd71e6f82e794adf4165fedc2541f"),
    "orfs": ("The-OpenROAD-Project/OpenROAD-flow-scripts", "ce8d36a7fef0ab9c47d183bcf078bce0f60f5a54"),
    "openroad": ("The-OpenROAD-Project/OpenROAD", "4ee14b488230e046c2e52d9094df85ccf299ac80"),
    "opensta": ("The-OpenROAD-Project/OpenSTA", "b5f3a02b33b8ae1739ace8a329fde94434711dd6"),
    "yosys": ("The-OpenROAD-Project/yosys", "3e0dc2ff1ee0dfec10e96b7eaaa774231ba4a248"),
    "yosys_abc": ("YosysHQ/abc", "2188bc71228b0788569d83ad2b7e7b91ca5dcc09"),
    "openroad_abc": ("The-OpenROAD-Project/abc", "ef5389d31526003c2ebd7e6d6d6fe3848a20f0a2"),
    "ibex": ("lowRISC/ibex", "77d801001554cce8fe69e742e96539eecbe74425"),
    "sky130_hd": ("google/skywater-pdk-libs-sky130_fd_sc_hd", "ac7fb61f06e6470b94e8afdf7c25268f62fbd7b1"),
    "cudd": ("The-OpenROAD-Project/cudd", "d47718fedea39fa2ef7d4907432b92b032a8ff72"),
    "lemon": ("The-OpenROAD-Project/lemon-graph", "f871b10396270cfd09ffddc4b6ead07722e9c232"),
    "spdlog": ("gabime/spdlog", "cbe9448650176797739dbab13961ef4c07f4290f"),
    "or_tools": ("google/or-tools", "b39974ba209d9f5215bdc363bb8ad9625443d618"),
}
RELEASE_ARCHIVES = {
    "boost": {
        "version": "1.80.0",
        "url": "https://archives.boost.io/release/1.80.0/source/boost_1_80_0.tar.gz",
        "historical_recipe_url": "https://sourceforge.net/projects/boost/files/boost/1.80.0/boost_1_80_0.tar.gz",
        "archive": "boost_1_80_0.tar.gz",
        "recipe_md5": "077f074743ea7b0cb49c6ed43953ae95",
    },
    "klayout": {
        "version": "0.28.8",
        "url": "https://www.klayout.org/downloads/source/klayout-0.28.8.tar.gz",
        "archive": "klayout-0.28.8.tar.gz",
        "source_basis": "source URL named by installed Ubuntu 0.28.8-1 copyright notice",
    },
}
MAX_ARCHIVE_BYTES = 1024**3
EXCLUDED_ORFS_PATH = PurePosixPath("flow/designs/src/fifo")


def archive_identity(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return {"archive": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def filter_orfs_archive(original: Path) -> dict[str, object]:
    """Exclude only the separately unlicensed FIFO example before distribution."""
    filtered = original.with_name(original.name.replace(".tar.gz", "-redistributable.tar.gz"))
    excluded = []
    with tarfile.open(original, "r:gz") as source, filtered.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as output:
                for member in source:
                    parts = PurePosixPath(member.name).parts
                    relative = PurePosixPath(*parts[1:])
                    if relative == EXCLUDED_ORFS_PATH or EXCLUDED_ORFS_PATH in relative.parents:
                        excluded.append(str(relative))
                        continue
                    contents = source.extractfile(member) if member.isfile() else None
                    output.addfile(member, contents)
                    if contents is not None:
                        contents.close()
    if not excluded:
        raise ValueError("expected FIFO example is absent; review the redistribution filter")
    result = {
        **archive_identity(filtered),
        "excluded_path": str(EXCLUDED_ORFS_PATH),
        "excluded_members": excluded,
        "reason": "example LICENSE does not provide a redistribution grant",
        "filter_script_sha256": archive_identity(Path(__file__))["sha256"],
    }
    # This is a just-downloaded, explicitly identified build temporary. Its
    # upstream identity remains in the manifest; its excluded bytes do not ship.
    original.unlink()
    return result


def download(url: str, destination: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    total = 0
    started = last_progress = time.monotonic()
    request = urllib.request.Request(url, headers={"User-Agent": "OpenROAD-source-provenance/1"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES:
                raise ValueError(f"source archive exceeds its 1 GiB cap: {url}")
            digest.update(chunk)
            output.write(chunk)
            now = time.monotonic()
            if now - last_progress >= 60:
                print(json.dumps({
                    "event": "source_download_progress", "archive": destination.name,
                    "bytes": total, "elapsed_seconds": round(now - started, 1),
                }), flush=True)
                last_progress = now
    return {"url": url, "bytes": total, "sha256": digest.hexdigest(), "archive": destination.name}


def cached_download(url: str, destination: Path, cache: Path | None,
                    equivalent_urls: tuple[str, ...] = ()) -> dict[str, object]:
    if cache is None:
        return download(url, destination)
    cached = cache / destination.name
    receipt = cache / (destination.name + ".json")
    if cached.is_file() and receipt.is_file():
        recorded = json.loads(receipt.read_text())
        if (recorded["url"] not in (url, *equivalent_urls)
                or archive_identity(cached)["sha256"] != recorded["sha256"]):
            raise ValueError("download cache identity mismatch")
    else:
        pending = cache / (destination.name + ".partial-" + uuid.uuid4().hex)
        try:
            recorded = download(url, pending)
            if not tarfile.is_tarfile(pending):
                raise ValueError("downloaded source is not a tar archive")
            pending.replace(cached)
            recorded["archive"] = destination.name
            receipt.write_text(json.dumps(recorded, sort_keys=True) + "\n")
        finally:
            pending.unlink(missing_ok=True)
    shutil.copyfile(cached, destination)
    return {**recorded, "archive": destination.name}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--orfs-working-tree", type=Path, required=True)
    parser.add_argument("--download-cache", type=Path)
    args = parser.parse_args()
    args.source_root.mkdir(parents=True, exist_ok=False)
    if args.download_cache is not None:
        args.download_cache.mkdir(parents=True, exist_ok=True)

    def fetch_source(item: tuple[str, tuple[str, str]]) -> tuple[str, dict[str, object]]:
        name, (repository, commit) = item
        archive = args.source_root / f"{name}-{commit}.tar.gz"
        url = f"https://codeload.github.com/{repository}/tar.gz/{commit}"
        record = {"repository": repository, "commit": commit, **cached_download(url, archive, args.download_cache)}
        if name == "orfs":
            record = {
                "repository": repository, "commit": commit, "upstream_download": record,
                **filter_orfs_archive(archive),
            }
        print(json.dumps({"event": "source_fetched", "name": name, **record}), flush=True)
        return name, record

    def fetch_release(item: tuple[str, dict[str, str]]) -> tuple[str, dict[str, object]]:
        name, spec = item
        archive = args.source_root / spec["archive"]
        compatible = (spec["historical_recipe_url"],) if "historical_recipe_url" in spec else ()
        record = {**spec, **cached_download(spec["url"], archive, args.download_cache, compatible)}
        if "recipe_md5" in spec:
            check = hashlib.md5(usedforsecurity=False)
            with archive.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    check.update(chunk)
            if check.hexdigest() != spec["recipe_md5"]:
                raise ValueError("historical release archive checksum mismatch: " + name)
        print(json.dumps({"event": "source_fetched", "name": name, **record}), flush=True)
        return name, record

    # All independent archives share one bounded pool. Long ORFS transfers must
    # not postpone the remaining release archives until the end of the build.
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = [workers.submit(fetch_source, item) for item in SOURCES.items()]
        pending.extend(workers.submit(fetch_release, item) for item in RELEASE_ARCHIVES.items())
        manifest = dict(future.result() for future in pending)
    staging = args.source_root / "orfs-extract"
    staging.mkdir()
    with tarfile.open(args.source_root / manifest["orfs"]["archive"], "r:gz") as archive:
        archive.extractall(staging, filter="data")
    roots = list(staging.iterdir())
    if len(roots) != 1 or not (roots[0] / "flow/Makefile").is_file():
        raise ValueError("unexpected immutable ORFS archive layout")
    args.orfs_working_tree.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(roots[0], args.orfs_working_tree)
    staging.rmdir()
    (args.source_root / "source_archives.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
