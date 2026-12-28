"""Reject data that has not been encoded as one biological polymer instance."""
from __future__ import annotations

import json
from pathlib import Path

ENCODING_VERSION = "single_assembly_polymer_v2"


class DataUnavailable(RuntimeError):
    """The trusted data cannot support a scientific score."""


def require_valid_manifest(path: str | Path) -> dict:
    path = Path(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        encoding = manifest.get("encoding", {})
        valid = (encoding.get("version") == ENCODING_VERSION
                 and encoding.get("status") == "validated")
    except (OSError, ValueError, AttributeError) as exc:
        raise DataUnavailable(f"data manifest unreadable: {path}") from exc
    if not valid:
        raise DataUnavailable(f"data encoding is not validated: {path}")
    return manifest
