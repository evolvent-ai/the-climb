"""Capture editable source, restore the fixed interface, stage authoritative data."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from common import (EvaluationError, GRADER_DIR, capture_tree, digest, json_write,
                    manifest_digest, stable_bytes)
from pipeline import blind_data

EXCLUDED = frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".cache",
                      "runs", "data", "assets", "checkpoints", "node_modules"})
SOURCE_SUFFIXES = frozenset({".py", ".pyi", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh",
                             ".rs", ".sh", ".toml", ".yaml", ".yml", ".json", ".txt", ".lock", ".md"})
MAX_SOURCE_BYTES = 64 * 1024**2
MAX_MODEL_BYTES = 20 * 1024**3


def output_directories(source: Path) -> frozenset[Path]:
    """Identify declared local artifact subtrees, never the submitted recipe root."""
    try:
        config = yaml.safe_load(stable_bytes(source / "config.yaml", 16 * 1024**2)) or {}
    except yaml.YAMLError as exc:
        raise EvaluationError("invalid_config") from exc
    if not isinstance(config, dict) or not isinstance(config.get("run", {}), dict):
        raise EvaluationError("invalid_config")
    root = Path(os.path.abspath(source))
    outputs: set[Path] = set()
    for key in ("prepared_dir", "out_dir", "ckpt_dir"):
        if key not in config.get("run", {}):
            continue
        value = config["run"][key]
        if not isinstance(value, str) or not value:
            raise EvaluationError("invalid_output_directory")
        path = Path(os.path.abspath(root / value))
        if path == root or path in root.parents:
            raise EvaluationError("output_directory_overlaps_source")
        if path.is_relative_to(root):
            relative = path.relative_to(root)
            if relative.as_posix() in {"solution.py", "interface.py", "config.yaml",
                                      "pyproject.toml", "uv.lock", "assets.json"}:
                raise EvaluationError("output_directory_overlaps_source")
            outputs.add(relative)
    return frozenset(outputs)


def collect(source: Path, destination: Path, grader_dir: Path = GRADER_DIR) -> dict:
    hashes = capture_tree(source, destination, total_limit=MAX_SOURCE_BYTES,
                          file_limit=16 * 1024**2, excluded=EXCLUDED,
                          excluded_paths=output_directories(source), suffixes=SOURCE_SUFFIXES)
    for name in ("solution.py", "config.yaml", "pyproject.toml", "uv.lock", "assets.json"):
        if name not in hashes:
            raise EvaluationError("submission_incomplete")
    original = stable_bytes(grader_dir / "_handout/interface.py", 256 * 1024)
    (destination / "interface.py").write_bytes(original)
    hashes["interface.py"] = digest(original)
    destination.chmod(0o755)
    return {"files": hashes, "source_sha256": manifest_digest(hashes)}


def data_manifest(grader_dir: Path = GRADER_DIR) -> dict:
    return json.loads(stable_bytes(grader_dir / "data/manifest.json", 2 * 1024**2))


def checked_data(name: str, grader_dir: Path = GRADER_DIR) -> bytes:
    if name not in {"train", "dev", "final_test"}:
        raise EvaluationError("unknown_split")
    filename = name + ".csv"
    raw = stable_bytes(grader_dir / "data" / filename, 8 * 1024**2)
    if digest(raw) != data_manifest(grader_dir)["files"][filename]:
        raise EvaluationError("data_checksum_mismatch")
    return raw


def stage_public_data(source: Path, grader_dir: Path = GRADER_DIR) -> None:
    blind_data.stage_public(source, grader_dir)


def capture_checkpoint(source: Path, destination: Path) -> dict:
    if not source.is_dir():
        raise EvaluationError("checkpoint_missing")
    hashes = capture_tree(source, destination, total_limit=MAX_MODEL_BYTES, file_limit=MAX_MODEL_BYTES)
    if not hashes or not any((destination / rel).stat().st_size for rel in hashes):
        raise EvaluationError("checkpoint_missing")
    return {"files": hashes, "model_sha256": manifest_digest(hashes)}
