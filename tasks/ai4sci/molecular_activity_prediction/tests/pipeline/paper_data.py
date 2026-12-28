"""Trusted access to separately scored paper data and its public training view."""
from __future__ import annotations

import json
from pathlib import Path
import re

from common import EvaluationError, GRADER_DIR, digest, stable_bytes


def manifest(grader_dir: Path = GRADER_DIR) -> dict | None:
    core = json.loads(stable_bytes(grader_dir / "data/manifest.json", 2 * 1024**2))
    entry = core.get("paper_benchmarks")
    if entry is None:
        return None
    if entry.get("manifest_file") != "papers/manifest.json":
        raise EvaluationError("paper_manifest_path_mismatch")
    raw = stable_bytes(grader_dir / "data/papers/manifest.json", 2 * 1024**2)
    if digest(raw) != entry.get("manifest_sha256"):
        raise EvaluationError("paper_manifest_checksum_mismatch")
    result = json.loads(raw)
    if (result.get("schema_version") != 1 or not isinstance(result.get("papers"), dict)
            or any(not re.fullmatch(r"[a-z][a-z0-9_]{1,39}", name) for name in result["papers"])
            or result.get("public_manifest_sha256") != entry.get("public_manifest_sha256")):
        raise EvaluationError("invalid_paper_manifest")
    return result


def paper(name: str, grader_dir: Path = GRADER_DIR) -> dict:
    all_papers = manifest(grader_dir)
    if all_papers is None or not isinstance(name, str) or name not in all_papers["papers"]:
        raise EvaluationError("unknown_paper_benchmark")
    return all_papers["papers"][name]


def checked_data(name: str, split: str, grader_dir: Path = GRADER_DIR) -> bytes:
    if split not in {"train", "dev", "final_test"}:
        raise EvaluationError("unknown_split")
    entry = paper(name, grader_dir)
    filename = f"{split}.csv"
    raw = stable_bytes(grader_dir / "data/papers" / name / filename, 8 * 1024**2)
    if digest(raw) != entry["files"][filename]:
        raise EvaluationError("paper_data_checksum_mismatch")
    return raw


def stage_public(source: Path, grader_dir: Path = GRADER_DIR, *, selected: str | None = None) -> None:
    """Only train/dev and source cards enter candidate-visible data directories."""
    private = manifest(grader_dir)
    if private is None:
        if selected is not None:
            raise EvaluationError("unknown_paper_benchmark")
        return
    raw = stable_bytes(grader_dir / "data/papers/public_manifest.json", 2 * 1024**2)
    if digest(raw) != private["public_manifest_sha256"]:
        raise EvaluationError("paper_public_manifest_checksum_mismatch")
    public = json.loads(raw)
    if set(public.get("papers", {})) != set(private["papers"]):
        raise EvaluationError("paper_public_membership_mismatch")
    expected_files = {f"{name}/{file}" for name in private["papers"]
                      for file in ("train.csv", "dev.csv", "source.json")}
    if set(public.get("files", {})) != expected_files:
        raise EvaluationError("paper_public_file_boundary_mismatch")
    if selected is not None and selected not in private["papers"]:
        raise EvaluationError("unknown_paper_benchmark")
    data = source / "data"
    destination = data / "papers"
    destination.mkdir()
    (destination / "manifest.json").write_bytes(raw)
    for name in private["papers"]:
        folder = destination / name
        folder.mkdir()
        for filename in ("train.csv", "dev.csv", "source.json"):
            content = (stable_bytes(grader_dir / "data/papers" / name / filename, 256 * 1024)
                       if filename == "source.json" else checked_data(name, filename[:-4], grader_dir))
            if digest(content) != public["files"][f"{name}/{filename}"]:
                raise EvaluationError("paper_public_file_checksum_mismatch")
            (folder / filename).write_bytes(content)
    if selected is not None:
        # Existing methods receive the same fixed interface and CSV schema.
        for split in ("train", "dev"):
            (data / f"{split}.csv").write_bytes(checked_data(selected, split, grader_dir))
