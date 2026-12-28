#!/usr/bin/env python3
"""Assemble the L1 driver's P2/P3 outputs into the canonical task artifact.

The expensive optimizer writes each problem independently so an interrupted
P3 run cannot destroy a completed P2 result.  This helper combines whichever
parts are present, validates them with the task's public fixed interface, and
atomically writes one canonical ``submission.json``.  A missing P2 part is
represented by ``null`` and a missing P3 part by an empty list.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path


P2_PART = "p2_boundary.json"
P3_PART = "p3_boundaries.json"


def _default_interface_path() -> Path:
    candidates = [Path("/app/interface.py")]
    for parent in Path(__file__).resolve().parents:
        candidates.extend(
            (
                parent / "environment" / "interface.py",
                parent / "_handout" / "interface.py",
            )
        )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "cannot find the public ConStellaration interface.py; pass --interface"
    )


def _load_interface(path: str | os.PathLike[str] | None):
    interface_path = Path(path) if path is not None else _default_interface_path()
    spec = importlib.util.spec_from_file_location(
        "_task_constellaration_l1_interface", interface_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load public interface from {interface_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_part(path: Path, default, interface):
    if not path.exists():
        return default
    return interface.decode_submission_json(path.read_bytes())


def _atomic_write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def assemble_submission(
    parts_dir: str | os.PathLike[str],
    output: str | os.PathLike[str],
    interface_path: str | os.PathLike[str] | None = None,
) -> dict:
    """Validate available parts and atomically write the canonical artifact."""
    parts = Path(parts_dir)
    interface = _load_interface(interface_path)
    p2_boundary = _read_part(parts / P2_PART, None, interface)
    p3_boundaries = _read_part(parts / P3_PART, [], interface)
    normalized = interface.normalize_submission_values(p2_boundary, p3_boundaries)
    raw = interface.canonical_submission_bytes(normalized)
    output_path = Path(output)
    _atomic_write(output_path, raw)
    return {
        "output": str(output_path),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "p2_present": normalized["p2_boundary"] is not None,
        "p3_count": len(normalized["p3_boundaries"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts-dir",
        default="/app/submission",
        help="directory containing p2_boundary.json and/or p3_boundaries.json",
    )
    parser.add_argument(
        "--output",
        default="/app/submission.json",
        help="canonical artifact path (default: /app/submission.json)",
    )
    parser.add_argument(
        "--interface",
        help="public interface.py path (auto-detected in the task image/source tree)",
    )
    args = parser.parse_args()
    receipt = assemble_submission(args.parts_dir, args.output, args.interface)
    print(
        "[assemble] {output}: p2_present={p2_present} p3_count={p3_count} "
        "size={size_bytes} sha256={sha256}".format(**receipt)
    )


if __name__ == "__main__":
    main()
