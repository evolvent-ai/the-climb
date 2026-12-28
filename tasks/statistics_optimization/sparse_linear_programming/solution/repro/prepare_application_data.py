#!/usr/bin/env python3
"""Fetch pinned application inputs and reproduce their lossless MPS conversion.

"""
from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request


TASK = Path(__file__).resolve().parents[2]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked_fetch(record: dict, cache: Path) -> Path:
    path = cache / record["file"]
    if not path.exists():
        with urllib.request.urlopen(record["url"], timeout=120) as response:
            data = response.read()
        if digest(data) != record["sha256"]:
            raise ValueError("download differs from pinned source: " + record["file"])
        path.write_bytes(data)
    if digest(path.read_bytes()) != record["sha256"]:
        raise ValueError("cached file differs from pinned source: " + record["file"])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(TASK):
        parser.error("keep downloaded author data outside the task source directory")
    cache, inputs = output / "cache", output / "application_inputs"
    cache.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(exist_ok=True)
    manifest = json.loads((TASK / "environment/data/source_manifest.json").read_text())
    formal = json.loads((TASK / "tests/application_sources.json").read_text())["cases"]
    public = json.loads((TASK / "environment/data/public/suite.json").read_text())["real"]
    expected = {r["name"]: r["sha256"] for r in formal}
    expected.update({Path(r["case_path"]).name: r["case_sha256"] for r in public})
    decoder_source = checked_fetch(manifest["decoder"], cache)
    decoder = cache / "emps"
    subprocess.run(["cc", "-O2", str(decoder_source), "-o", str(decoder)], check=True)

    def install(name: str, data: bytes) -> None:
        if digest(data) != expected[name]:
            raise ValueError("materialized input differs from the frozen suite: " + name)
        (inputs / name).write_bytes(data)
        print(json.dumps({"file": name, "sha256": digest(data), "bytes": len(data)}), flush=True)

    for record in manifest["lp_sources"]:
        source = checked_fetch(record, cache)
        decoded = subprocess.run([str(decoder)], input=bz2.decompress(source.read_bytes()),
                                 capture_output=True, check=True).stdout
        if len(decoded) != record["mps_bytes"] or digest(decoded) != record["mps_sha256"]:
            raise ValueError("Netlib expansion differs from pinned MPS bytes: " + source.name)
        # Freeze the Linux gzip OS header across Python's gzip implementation changes.
        compressed = bytearray(gzip.compress(decoded, compresslevel=1, mtime=0))
        compressed[9] = 3
        install(record["mps_file"] + ".gz", bytes(compressed))

    for record in manifest["grids"]:
        install(record["file"], checked_fetch(record, cache).read_bytes())
    for record in public:
        name = Path(record["case_path"]).name
        if name.endswith(".m"):
            data = (TASK / "environment/data/public" / name).read_bytes()
            install(name, data)
    notes = checked_fetch(manifest["source_notes"], cache)
    shutil.copyfile(notes, output / notes.name)
    receipt = {"complete": True, "decoder_sha256": manifest["decoder"]["sha256"],
               "files": {p.name: digest(p.read_bytes()) for p in sorted(inputs.iterdir())}}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
