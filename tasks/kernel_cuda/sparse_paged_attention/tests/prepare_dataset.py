#!/usr/bin/env python3
"""Materialize the whole 23-replay DSA benchmark into /app/devset."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from fixed_set import DEFINITION


OP = "dsa_paged"


def _prune_source(source: Path) -> None:
    for root_name, operation in (("definitions", OP), ("workloads", OP)):
        root = source / root_name
        for child in root.iterdir():
            if child.name != operation:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    operation_root = source / "definitions" / OP
    for child in operation_root.iterdir():
        if child.name != f"{DEFINITION}.json":
            child.unlink()
    operation_root = source / "workloads" / OP
    for child in operation_root.iterdir():
        if child.name != f"{DEFINITION}.jsonl":
            child.unlink()
    solutions = source / "solutions"
    for category in solutions.iterdir():
        if category.name != "baseline":
            shutil.rmtree(category) if category.is_dir() else category.unlink()
    baseline = solutions / "baseline"
    for child in baseline.iterdir():
        if child.name != "dsa":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    baseline_operation = baseline / "dsa"
    for child in baseline_operation.iterdir():
        if child.name != DEFINITION:
            shutil.rmtree(child) if child.is_dir() else child.unlink()


def safe_source(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--visible", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    visible = args.visible.resolve()
    _prune_source(source)
    definition_src = source / "definitions" / OP / f"{DEFINITION}.json"
    workload_src = source / "workloads" / OP / f"{DEFINITION}.jsonl"
    records = [json.loads(line) for line in workload_src.read_text(encoding="utf-8").splitlines()]
    if len(records) != 23:
        raise RuntimeError(f"expected the 23-replay DSA benchmark, got {len(records)}")
    definition_dst = visible / "definitions" / OP / definition_src.name
    workload_dst = visible / "workloads" / OP / workload_src.name
    definition_dst.parent.mkdir(parents=True, exist_ok=True)
    workload_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(definition_src, definition_dst)
    workload_dst.write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records),
        encoding="utf-8",
    )
    baseline_src = source / "solutions" / "baseline" / "dsa" / DEFINITION
    baseline_dst = visible / "solutions" / "baseline" / "dsa" / DEFINITION
    shutil.copytree(baseline_src, baseline_dst, dirs_exist_ok=True)
    copied = set()
    for record in records:
        for spec in record["workload"]["inputs"].values():
            if spec.get("type") != "safetensors":
                continue
            relative = spec["path"].removeprefix("./")
            if relative in copied:
                continue
            src = safe_source(source, relative)
            dst = visible / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.add(relative)
    print(f"prepared all {len(records)} DSA benchmark workloads and {len(copied)} blobs")


if __name__ == "__main__":
    main()
